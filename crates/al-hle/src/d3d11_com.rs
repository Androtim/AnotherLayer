//! Pure-Rust, zero-crate Win64 `d3d11.dll` COM implementation backed by `al-rhi`'s
//! Vulkan 1.4 executor (`D3d12VkExecutor`) and `al-shader`'s DXBC-to-SPIR-V compiler.
//!
//! Phase 1 Foundation covers:
//! - `D3D11CreateDevice` and `D3D11CreateDeviceAndSwapChain` (`HARDWARE`, `UNKNOWN` + adapter, `WARP`)
//! - `ID3D11Device` / `ID3D11Device1` with `QueryInterface` to `IDXGIDevice`..`IDXGIDevice3`
//! - `ID3D11DeviceContext` / `ID3D11DeviceContext1` immediate context state, copies, map/unmap,
//!   clears, draws, instanced/indexed draws, compute dispatch, and `Flush`
//! - `ID3D11Buffer`, `ID3D11Texture2D`, RTV/SRV/DSV/UAV views, VS/PS/CS shaders (real DXBC via
//!   `al-shader`), input layout, sampler/rasterizer/blend/depth-stencil states, and `ID3D11Query`
//! - Shared `IDXGISwapChain` backbuffer interop (`GetBuffer(IID_ID3D11Texture2D)` + `Present`)
//!
//! Authored strictly from public Microsoft Direct3D 11 and DXGI SDK specifications.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d11/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d11_1/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dxgi/

use crate::d3d11on12_d2d::{
    IID_ID3D11_DEVICE, IID_ID3D11_DEVICE_CONTEXT, IID_ID3D11_RESOURCE, IID_ID3D11_TEXTURE2D,
    IID_IDXGI_DEVICE, IID_IDXGI_DEVICE1, IID_IDXGI_DEVICE2, IID_IDXGI_DEVICE3, IID_IDXGI_SURFACE,
    IID_IDXGI_SURFACE1, IID_IDXGI_SURFACE2,
};
use crate::d3d12_com::{
    valid_com_obj, D3D12ComBridge, DxgiSampleDesc, DxgiSwapChainDesc, GuestComObject, Guid,
    DXGI_FORMAT_UNKNOWN, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER,
    IID_IDXGI_ADAPTER, IID_IDXGI_ADAPTER1, IID_IDXGI_ADAPTER2, IID_IDXGI_ADAPTER3,
    IID_IDXGI_ADAPTER4, IID_IDXGI_OBJECT, IID_IUNKNOWN, S_OK,
};
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_rhi::{
    d3d12_vk_exec::{DS_SPIRV_BINDING_OFFSET, GS_SPIRV_BINDING_OFFSET, HS_SPIRV_BINDING_OFFSET},
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, GraphicsDevice,
    MemoryBudgetSnapshot, VulkanDevice, PS_SPIRV_BINDING_OFFSET,
};
use al_shader::{CompiledDxbcShader, DxbcBindingKind};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

const D3D11_COM_MAGIC: u64 = 0x414C_4433_4431_3100;
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const S_FALSE: i32 = 1;

pub const DXGI_ERROR_UNSUPPORTED: i32 = 0x887A_0004u32 as i32;
pub const DXGI_ERROR_INVALID_CALL: i32 = 0x887A_0001u32 as i32;
pub const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002u32 as i32;

pub const D3D_DRIVER_TYPE_UNKNOWN: u32 = 0;
pub const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
pub const D3D_DRIVER_TYPE_REFERENCE: u32 = 2;
pub const D3D_DRIVER_TYPE_NULL: u32 = 3;
pub const D3D_DRIVER_TYPE_SOFTWARE: u32 = 4;
pub const D3D_DRIVER_TYPE_WARP: u32 = 5;

pub const D3D_FEATURE_LEVEL_10_0: u32 = 0xA000;
pub const D3D_FEATURE_LEVEL_10_1: u32 = 0xA100;
pub const D3D_FEATURE_LEVEL_11_0: u32 = 0xB000;
pub const D3D_FEATURE_LEVEL_11_1: u32 = 0xB100;
pub const D3D_FEATURE_LEVEL_12_0: u32 = 0xC000;
pub const D3D_FEATURE_LEVEL_12_1: u32 = 0xC100;

pub const D3D11_USAGE_DEFAULT: u32 = 0;
pub const D3D11_USAGE_IMMUTABLE: u32 = 1;
pub const D3D11_USAGE_DYNAMIC: u32 = 2;
pub const D3D11_USAGE_STAGING: u32 = 3;

pub const D3D11_BIND_VERTEX_BUFFER: u32 = 0x01;
pub const D3D11_BIND_INDEX_BUFFER: u32 = 0x02;
pub const D3D11_BIND_CONSTANT_BUFFER: u32 = 0x04;
pub const D3D11_BIND_SHADER_RESOURCE: u32 = 0x08;
pub const D3D11_BIND_STREAM_OUTPUT: u32 = 0x10;
pub const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
pub const D3D11_BIND_DEPTH_STENCIL: u32 = 0x40;
pub const D3D11_BIND_UNORDERED_ACCESS: u32 = 0x80;

pub const D3D11_CPU_ACCESS_WRITE: u32 = 0x10000;
pub const D3D11_CPU_ACCESS_READ: u32 = 0x20000;

pub const D3D11_MAP_READ: u32 = 1;
pub const D3D11_MAP_WRITE: u32 = 2;
pub const D3D11_MAP_READ_WRITE: u32 = 3;
pub const D3D11_MAP_WRITE_DISCARD: u32 = 4;
pub const D3D11_MAP_WRITE_NO_OVERWRITE: u32 = 5;

pub const D3D11_RESOURCE_DIMENSION_BUFFER: u32 = 1;
pub const D3D11_RESOURCE_DIMENSION_TEXTURE1D: u32 = 2;
pub const D3D11_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
pub const D3D11_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;

pub const D3D11_APPEND_ALIGNED_ELEMENT: u32 = 0xFFFF_FFFF;
pub const D3D11_CLEAR_DEPTH: u32 = 0x1;
pub const D3D11_CLEAR_STENCIL: u32 = 0x2;
pub const D3D11_DEVICE_CONTEXT_IMMEDIATE: u32 = 0;
pub const D3D11_DEVICE_CONTEXT_DEFERRED: u32 = 1;
pub const D3D11_RESOURCE_MISC_GENERATE_MIPS: u32 = 0x1;

// D3D11 / DXGI interface GUIDs not already re-exported from d3d11on12_d2d.
pub const IID_ID3D11_DEVICE_CHILD: Guid = Guid::new(
    0x1841_e5c8,
    0x16b0,
    0x489b,
    [0xbc, 0xc8, 0x44, 0xcf, 0xb0, 0xd5, 0xde, 0xae],
);
pub const IID_ID3D11_DEVICE1: Guid = Guid::new(
    0xa04b_fb29,
    0x08ef,
    0x43d6,
    [0xa4, 0x9c, 0xa9, 0xbd, 0xbd, 0xcb, 0xe6, 0x86],
);
pub const IID_ID3D11_DEVICE2: Guid = Guid::new(
    0x9d06_dffa,
    0xd1e5,
    0x4d07,
    [0x83, 0xa8, 0x1b, 0xb1, 0x23, 0xf2, 0xf8, 0x41],
);
pub const IID_ID3D11_DEVICE3: Guid = Guid::new(
    0xa05c_8c37,
    0xd2c6,
    0x4732,
    [0xb3, 0xa0, 0x9c, 0xe0, 0xb0, 0xdc, 0x9a, 0xe6],
);
pub const IID_ID3D11_DEVICE4: Guid = Guid::new(
    0x8992_ab71,
    0x02e6,
    0x4b8d,
    [0xba, 0x48, 0xb0, 0x56, 0xdc, 0xda, 0x42, 0xc4],
);
pub const IID_ID3D11_DEVICE5: Guid = Guid::new(
    0x8ffd_e202,
    0xa0e7,
    0x45df,
    [0x9e, 0x01, 0xe8, 0x37, 0x80, 0x1b, 0x5e, 0xa0],
);
/// `ID3DUserDefinedAnnotation` (`b2daad8b-03d4-4dbf-95eb-32ab4b63d0ab`, `d3d11_1.h`).
pub const IID_ID3D_USER_DEFINED_ANNOTATION: Guid = Guid::new(
    0xb2da_ad8b,
    0x03d4,
    0x4dbf,
    [0x95, 0xeb, 0x32, 0xab, 0x4b, 0x63, 0xd0, 0xab],
);
pub const IID_ID3D11_DEVICE_CONTEXT1: Guid = Guid::new(
    0xbb2c_6faa,
    0xb5fb,
    0x4082,
    [0x8e, 0x6b, 0x38, 0x8b, 0x8c, 0xfa, 0x90, 0xe1],
);
pub const IID_IDXGI_DEVICE4: Guid = Guid::new(
    0x95b4_f95f,
    0xd8da,
    0x4ca4,
    [0x9e, 0xe6, 0x3b, 0x76, 0xd5, 0x96, 0x8a, 0x10],
);
pub const IID_IDXGI_DEVICE_SUB_OBJECT: Guid = Guid::new(
    0x3d3e_0379,
    0xf9de,
    0x4d58,
    [0xbb, 0x6c, 0x18, 0xd6, 0x29, 0x92, 0xf1, 0xa6],
);
pub const IID_ID3D11_BUFFER: Guid = Guid::new(
    0x4857_0b85,
    0xd1ee,
    0x4fcd,
    [0xa2, 0x50, 0xeb, 0x35, 0x07, 0x22, 0xb0, 0x37],
);
pub const IID_ID3D11_TEXTURE2D1: Guid = Guid::new(
    0x5121_8251,
    0x1e33,
    0x4617,
    [0x9c, 0xcb, 0x4d, 0x3a, 0x43, 0x67, 0xe7, 0xbb],
);
pub const IID_ID3D11_TEXTURE3D: Guid = Guid::new(
    0x037e_866e,
    0xf56d,
    0x4357,
    [0xa8, 0xaf, 0x9d, 0xab, 0xbe, 0x6e, 0x25, 0x0e],
);
pub const IID_ID3D11_VIEW: Guid = Guid::new(
    0x839d_1216,
    0xbb2e,
    0x412b,
    [0xb7, 0xf4, 0xa9, 0xdb, 0xeb, 0xe0, 0x8e, 0xd1],
);
pub const IID_ID3D11_RENDER_TARGET_VIEW: Guid = Guid::new(
    0xdfdb_a067,
    0x0b8d,
    0x4865,
    [0x87, 0x5b, 0xd7, 0xb4, 0x51, 0x6c, 0xc1, 0x64],
);
pub const IID_ID3D11_SHADER_RESOURCE_VIEW: Guid = Guid::new(
    0xb0e0_6fe0,
    0x8192,
    0x4e1a,
    [0xb1, 0xca, 0x36, 0xd7, 0x41, 0x47, 0x10, 0xb2],
);
pub const IID_ID3D11_DEPTH_STENCIL_VIEW: Guid = Guid::new(
    0x9fda_c92a,
    0x1876,
    0x48c3,
    [0xaf, 0xad, 0x25, 0xb9, 0x4f, 0x84, 0xa9, 0xb6],
);
pub const IID_ID3D11_UNORDERED_ACCESS_VIEW: Guid = Guid::new(
    0x28ac_f509,
    0x7f5c,
    0x48f6,
    [0x86, 0x11, 0xf3, 0x16, 0x01, 0x0a, 0x63, 0x80],
);
pub const IID_ID3D11_VERTEX_SHADER: Guid = Guid::new(
    0x3b30_1d64,
    0xd678,
    0x4289,
    [0x88, 0x97, 0x22, 0xf8, 0x92, 0x8b, 0x72, 0xf3],
);
pub const IID_ID3D11_PIXEL_SHADER: Guid = Guid::new(
    0xea82_e40d,
    0x51dc,
    0x4f33,
    [0x93, 0xd4, 0xdb, 0x7c, 0x91, 0x25, 0xae, 0x8c],
);
pub const IID_ID3D11_GEOMETRY_SHADER: Guid = Guid::new(
    0x3832_5b96,
    0xeffb,
    0x4022,
    [0xba, 0x02, 0x2e, 0x79, 0x5b, 0x70, 0x27, 0x5c],
);
pub const IID_ID3D11_HULL_SHADER: Guid = Guid::new(
    0x8e5c_6061,
    0x628a,
    0x4c8e,
    [0x82, 0x64, 0xbb, 0xe4, 0x5c, 0xb3, 0xd5, 0xdd],
);
pub const IID_ID3D11_DOMAIN_SHADER: Guid = Guid::new(
    0xf582_c508,
    0x0f36,
    0x490c,
    [0x99, 0x77, 0x31, 0xee, 0xce, 0x26, 0x8c, 0xfa],
);
pub const IID_ID3D11_COMPUTE_SHADER: Guid = Guid::new(
    0x4f5b_196e,
    0xc2bd,
    0x495e,
    [0xbd, 0x01, 0x1f, 0xde, 0xd3, 0x8e, 0x49, 0x69],
);
pub const IID_ID3D11_INPUT_LAYOUT: Guid = Guid::new(
    0xe481_9ddc,
    0x4cf0,
    0x4025,
    [0xbd, 0x26, 0x5d, 0xe8, 0x2a, 0x3e, 0x07, 0xb7],
);
pub const IID_ID3D11_SAMPLER_STATE: Guid = Guid::new(
    0xda6f_ea51,
    0x564c,
    0x4487,
    [0x98, 0x10, 0xf0, 0xd0, 0xf9, 0xb4, 0xe3, 0xa5],
);
pub const IID_ID3D11_RASTERIZER_STATE: Guid = Guid::new(
    0x9bb4_ab81,
    0xab1a,
    0x4d8f,
    [0xb5, 0x06, 0xfc, 0x04, 0x20, 0x0b, 0x6e, 0xe7],
);
pub const IID_ID3D11_BLEND_STATE: Guid = Guid::new(
    0x75b6_8faa,
    0x347d,
    0x4159,
    [0x8f, 0x45, 0xa0, 0x64, 0x0f, 0x01, 0xcd, 0x9a],
);
pub const IID_ID3D11_DEPTH_STENCIL_STATE: Guid = Guid::new(
    0x0382_3efb,
    0x8d8f,
    0x4e1c,
    [0x9a, 0xa2, 0xf6, 0x4b, 0xb2, 0xcb, 0xfd, 0xf1],
);
pub const IID_ID3D11_ASYNCHRONOUS: Guid = Guid::new(
    0x4b35_d0cd,
    0x1e15,
    0x4258,
    [0x9c, 0x98, 0x1b, 0x13, 0x33, 0xf6, 0xdd, 0x3b],
);
pub const IID_ID3D11_QUERY: Guid = Guid::new(
    0xd6c0_0747,
    0x87b7,
    0x425e,
    [0xb8, 0x4d, 0x44, 0xd1, 0x08, 0x56, 0x0a, 0xfd],
);
pub const IID_ID3D11_PREDICATE: Guid = Guid::new(
    0x9eb5_76dd,
    0x9f77,
    0x4d86,
    [0x81, 0xaa, 0x8b, 0xab, 0x5f, 0xe4, 0x90, 0xe2],
);
pub const IID_ID3D11_COMMAND_LIST: Guid = Guid::new(
    0xa24b_c4d1,
    0x769e,
    0x43f7,
    [0x80, 0x13, 0x98, 0xff, 0x56, 0x6c, 0x18, 0xe2],
);

// ---- Win64 C ABI structs ----

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11BufferDesc {
    pub byte_width: u32,
    pub usage: u32,
    pub bind_flags: u32,
    pub cpu_access_flags: u32,
    pub misc_flags: u32,
    pub structure_byte_stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11Texture2dDesc {
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub array_size: u32,
    pub format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub usage: u32,
    pub bind_flags: u32,
    pub cpu_access_flags: u32,
    pub misc_flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11Texture2dDesc1 {
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub array_size: u32,
    pub format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub usage: u32,
    pub bind_flags: u32,
    pub cpu_access_flags: u32,
    pub misc_flags: u32,
    pub texture_layout: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11Texture3dDesc {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub format: u32,
    pub usage: u32,
    pub bind_flags: u32,
    pub cpu_access_flags: u32,
    pub misc_flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d11SubresourceData {
    pub p_sys_mem: *const c_void,
    pub sys_mem_pitch: u32,
    pub sys_mem_slice_pitch: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d11MappedSubresource {
    pub p_data: *mut c_void,
    pub row_pitch: u32,
    pub depth_pitch: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11Viewport {
    pub top_left_x: f32,
    pub top_left_y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d11InputElementDesc {
    pub semantic_name: *const u8,
    pub semantic_index: u32,
    pub format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d11SamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: [f32; 4],
    pub min_lod: f32,
    pub max_lod: f32,
}

impl Default for D3d11SamplerDesc {
    fn default() -> Self {
        Self {
            filter: 0x15, // MIN_MAG_MIP_LINEAR
            address_u: 3, // CLAMP
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1, // NEVER
            border_color: [0.0; 4],
            min_lod: -f32::MAX,
            max_lod: f32::MAX,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d11RasterizerDesc {
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_counter_clockwise: i32,
    pub depth_bias: i32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
    pub depth_clip_enable: i32,
    pub scissor_enable: i32,
    pub multisample_enable: i32,
    pub antialiased_line_enable: i32,
}

impl Default for D3d11RasterizerDesc {
    fn default() -> Self {
        Self {
            fill_mode: 3, // SOLID
            cull_mode: 3, // BACK
            front_counter_clockwise: 0,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip_enable: 1,
            scissor_enable: 0,
            multisample_enable: 0,
            antialiased_line_enable: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d11RenderTargetBlendDesc {
    pub blend_enable: i32,
    pub src_blend: u32,
    pub dest_blend: u32,
    pub blend_op: u32,
    pub src_blend_alpha: u32,
    pub dest_blend_alpha: u32,
    pub blend_op_alpha: u32,
    pub render_target_write_mask: u8,
}

impl Default for D3d11RenderTargetBlendDesc {
    fn default() -> Self {
        Self {
            blend_enable: 0,
            src_blend: 2,       // ONE
            dest_blend: 1,      // ZERO
            blend_op: 1,        // ADD
            src_blend_alpha: 2, // ONE
            dest_blend_alpha: 1,
            blend_op_alpha: 1,
            render_target_write_mask: 0x0F,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11BlendDesc {
    pub alpha_to_coverage_enable: i32,
    pub independent_blend_enable: i32,
    pub render_target: [D3d11RenderTargetBlendDesc; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d11DepthStencilOpDesc {
    pub stencil_fail_op: u32,
    pub stencil_depth_fail_op: u32,
    pub stencil_pass_op: u32,
    pub stencil_func: u32,
}

impl Default for D3d11DepthStencilOpDesc {
    fn default() -> Self {
        Self {
            stencil_fail_op: 1,       // KEEP
            stencil_depth_fail_op: 1, // KEEP
            stencil_pass_op: 1,       // KEEP
            stencil_func: 8,          // ALWAYS
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d11DepthStencilDesc {
    pub depth_enable: i32,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: i32,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front_face: D3d11DepthStencilOpDesc,
    pub back_face: D3d11DepthStencilOpDesc,
}

impl Default for D3d11DepthStencilDesc {
    fn default() -> Self {
        Self {
            depth_enable: 1,
            depth_write_mask: 1, // ALL
            depth_func: 2,       // LESS
            stencil_enable: 0,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: D3d11DepthStencilOpDesc::default(),
            back_face: D3d11DepthStencilOpDesc::default(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11RenderTargetViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub data: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11ShaderResourceViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub data: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11DepthStencilViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub flags: u32,
    pub data: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11UnorderedAccessViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub data: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3d11QueryDesc {
    pub query: u32,
    pub misc_flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d11QueryDataTimestampDisjoint {
    pub frequency: u64,
    pub disjoint: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d11QueryDataPipelineStatistics {
    pub ia_vertices: u64,
    pub ia_primitives: u64,
    pub vs_invocations: u64,
    pub gs_invocations: u64,
    pub gs_primitives: u64,
    pub c_invocations: u64,
    pub c_primitives: u64,
    pub ps_invocations: u64,
    pub hs_invocations: u64,
    pub ds_invocations: u64,
    pub cs_invocations: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d11QueryDataSoStatistics {
    pub num_primitives_written: u64,
    pub primitives_storage_needed: u64,
}

const _: () = assert!(std::mem::size_of::<D3d11QueryDataTimestampDisjoint>() == 16);
const _: () = assert!(std::mem::size_of::<D3d11QueryDataPipelineStatistics>() == 88);
const _: () = assert!(std::mem::size_of::<D3d11QueryDataSoStatistics>() == 16);

pub const D3D11_QUERY_EVENT: u32 = 0;
pub const D3D11_QUERY_OCCLUSION: u32 = 1;
pub const D3D11_QUERY_TIMESTAMP: u32 = 2;
pub const D3D11_QUERY_TIMESTAMP_DISJOINT: u32 = 3;
pub const D3D11_QUERY_PIPELINE_STATISTICS: u32 = 4;
pub const D3D11_QUERY_OCCLUSION_PREDICATE: u32 = 5;
pub const D3D11_QUERY_SO_STATISTICS: u32 = 6;
pub const D3D11_QUERY_SO_OVERFLOW_PREDICATE: u32 = 7;
pub const D3D11_QUERY_SO_STATISTICS_STREAM0: u32 = 8;
pub const D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM0: u32 = 9;
pub const D3D11_QUERY_SO_STATISTICS_STREAM1: u32 = 10;
pub const D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM1: u32 = 11;
pub const D3D11_QUERY_SO_STATISTICS_STREAM2: u32 = 12;
pub const D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM2: u32 = 13;
pub const D3D11_QUERY_SO_STATISTICS_STREAM3: u32 = 14;
pub const D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM3: u32 = 15;
pub const D3D11_QUERY_MISC_PREDICATEHINT: u32 = 0x1;
pub const D3D11_ASYNC_GETDATA_DONOTFLUSH: u32 = 0x1;
const D3D11_TIMESTAMP_FREQUENCY_HZ: u64 = 1_000_000_000;

fn query_data_size(qtype: u32) -> u32 {
    match qtype {
        D3D11_QUERY_EVENT => 4,
        D3D11_QUERY_OCCLUSION => 8,
        D3D11_QUERY_TIMESTAMP => 8,
        D3D11_QUERY_TIMESTAMP_DISJOINT => {
            std::mem::size_of::<D3d11QueryDataTimestampDisjoint>() as u32
        }
        D3D11_QUERY_PIPELINE_STATISTICS => {
            std::mem::size_of::<D3d11QueryDataPipelineStatistics>() as u32
        }
        D3D11_QUERY_OCCLUSION_PREDICATE => 4,
        D3D11_QUERY_SO_STATISTICS
        | D3D11_QUERY_SO_STATISTICS_STREAM0
        | D3D11_QUERY_SO_STATISTICS_STREAM1
        | D3D11_QUERY_SO_STATISTICS_STREAM2
        | D3D11_QUERY_SO_STATISTICS_STREAM3 => {
            std::mem::size_of::<D3d11QueryDataSoStatistics>() as u32
        }
        D3D11_QUERY_SO_OVERFLOW_PREDICATE
        | D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM0
        | D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM1
        | D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM2
        | D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM3 => 4,
        _ => 0,
    }
}

fn is_predicate_query_type(qtype: u32) -> bool {
    matches!(
        qtype,
        D3D11_QUERY_OCCLUSION_PREDICATE | D3D11_QUERY_SO_OVERFLOW_PREDICATE
    )
}

fn is_so_overflow_predicate_type(qtype: u32) -> bool {
    matches!(
        qtype,
        D3D11_QUERY_SO_OVERFLOW_PREDICATE
            | D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM0
            | D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM1
            | D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM2
            | D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM3
    )
}

fn is_so_statistics_type(qtype: u32) -> bool {
    matches!(
        qtype,
        D3D11_QUERY_SO_STATISTICS
            | D3D11_QUERY_SO_STATISTICS_STREAM0
            | D3D11_QUERY_SO_STATISTICS_STREAM1
            | D3D11_QUERY_SO_STATISTICS_STREAM2
            | D3D11_QUERY_SO_STATISTICS_STREAM3
    )
}

fn primitive_count_for_topology(topology: u32, vertex_count: u32, instance_count: u32) -> u64 {
    let inst = u64::from(instance_count);
    let verts = u64::from(vertex_count);
    let per_inst = match topology {
        1 => verts,                                  // POINTLIST
        2 => verts / 2,                              // LINELIST
        3 => verts.saturating_sub(1),                // LINESTRIP
        4 => verts / 3,                              // TRIANGLELIST
        5 => verts.saturating_sub(2),                // TRIANGLESTRIP
        10 => verts / 2,                             // LINELIST_ADJ
        11 => verts.saturating_sub(3),               // LINESTRIP_ADJ
        12 => verts / 6,                             // TRIANGLELIST_ADJ
        13 => verts.saturating_sub(4) / 2,           // TRIANGLESTRIP_ADJ
        33..=64 => verts / u64::from(topology - 32), // PATCHLIST N control points
        _ => verts / 3,
    };
    per_inst.saturating_mul(inst)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DxgiSurfaceDesc {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub sample_desc: DxgiSampleDesc,
}

const _: () = assert!(std::mem::size_of::<D3d11BufferDesc>() == 24);
const _: () = assert!(std::mem::size_of::<D3d11Texture2dDesc>() == 44);
const _: () = assert!(std::mem::size_of::<D3d11SubresourceData>() == 16);
const _: () = assert!(std::mem::size_of::<D3d11MappedSubresource>() == 16);
const _: () = assert!(std::mem::size_of::<D3d11Box>() == 24);
const _: () = assert!(std::mem::size_of::<D3d11Viewport>() == 24);
const _: () = assert!(std::mem::size_of::<D3d11Rect>() == 16);
const _: () = assert!(std::mem::size_of::<D3d11InputElementDesc>() == 32);
const _: () = assert!(std::mem::size_of::<D3d11SamplerDesc>() == 52);
const _: () = assert!(std::mem::size_of::<D3d11RasterizerDesc>() == 40);
const _: () = assert!(std::mem::size_of::<D3d11RenderTargetBlendDesc>() == 32);
const _: () = assert!(std::mem::size_of::<D3d11BlendDesc>() == 264);
const _: () = assert!(std::mem::size_of::<D3d11DepthStencilOpDesc>() == 16);
const _: () = assert!(std::mem::size_of::<D3d11DepthStencilDesc>() == 52);
const _: () = assert!(std::mem::size_of::<D3d11RenderTargetViewDesc>() == 20);
const _: () = assert!(std::mem::size_of::<D3d11ShaderResourceViewDesc>() == 24);
const _: () = assert!(std::mem::size_of::<D3d11DepthStencilViewDesc>() == 24);
const _: () = assert!(std::mem::size_of::<D3d11UnorderedAccessViewDesc>() == 20);
const _: () = assert!(std::mem::size_of::<D3d11QueryDesc>() == 8);
const _: () = assert!(std::mem::size_of::<DxgiSurfaceDesc>() == 20);

macro_rules! d11p_abi_fn {
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty => $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret {
            $body($($arg),*)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) -> $ret {
            $body($($arg),*)
        }
    };
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) => $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) {
            $body($($arg),*)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) {
            $body($($arg),*)
        }
    };
}

#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    let addr = p as usize;
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    let addr = p as usize;
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

const MAX_D3D11_PRIVATE_DATA_BYTES: usize = 16 * 1024 * 1024;
const MAX_D3D11_BUFFER_BYTES: u32 = 256 * 1024 * 1024;
const MAX_D3D11_TEXTURE_DIM: u32 = 16_384;
const MAX_D3D11_TEXTURE3D_DIM: u32 = 2_048;
const MAX_D3D11_MIP_LEVELS: u32 = 15;
const MAX_D3D11_ARRAY_SIZE: u32 = 2_048;
const MAX_D3D11_TEXTURE_BYTES: usize = 256 * 1024 * 1024;
const MAX_D3D11_DXGI_FORMAT: u32 = 256;
const MAX_D3D11_INPUT_ELEMENTS: u32 = 32;
const MAX_D3D11_BYTECODE_BYTES: usize = 16 * 1024 * 1024;
const MAX_D3D11_SEMANTIC_BYTES: usize = 1024;

#[inline]
fn is_valid_slice_range<T>(ptr: *const T, count: usize) -> bool {
    if count == 0 {
        return true;
    }
    let addr = ptr as usize;
    if !(MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr) {
        return false;
    }
    let Some(byte_len) = count.checked_mul(std::mem::size_of::<T>()) else {
        return false;
    };
    if byte_len > isize::MAX as usize {
        return false;
    }
    let Some(last) = addr.checked_add(byte_len.saturating_sub(1)) else {
        return false;
    };
    last <= MAX_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_slice_range<T>(ptr: *mut T, count: usize) -> bool {
    is_valid_slice_range(ptr.cast_const(), count)
}

#[inline]
fn range_exceeds(off: usize, len: usize, cap: usize) -> bool {
    match off.checked_add(len) {
        Some(end) => end > cap,
        None => true,
    }
}

#[inline]
fn mip_dim(base: u32, mip: u32) -> u32 {
    if mip >= 32 {
        1
    } else {
        (base >> mip).max(1)
    }
}

#[inline]
fn same_device(a: &D3d11ComObject, b: &D3d11ComObject) -> bool {
    Arc::ptr_eq(a.payload.state(), b.payload.state())
}

fn add_ref_saturating(rc: &AtomicU32) -> u32 {
    let mut cur = rc.load(Ordering::Relaxed);
    loop {
        if cur == 0 {
            return 0;
        }
        if cur == u32::MAX {
            return u32::MAX;
        }
        let next = cur + 1;
        match rc.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(observed) => cur = observed,
        }
    }
}

fn try_alloc_zeroed(len: usize) -> Option<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).ok()?;
    buf.resize(len, 0);
    Some(buf)
}

unsafe fn read_cstr_bounded(ptr: *const u8, max_bytes: usize) -> String {
    if !is_valid_ptr(ptr) || max_bytes == 0 {
        return String::new();
    }
    let mut bytes = Vec::new();
    for i in 0..max_bytes {
        let p = ptr.add(i);
        if !is_valid_ptr(p) {
            break;
        }
        let b = ptr::read_unaligned(p);
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn dxgi_format_row_bytes(format: u32, width: u32) -> u32 {
    let w = width.max(1);
    match format {
        // BC1 / BC4: 8 bytes per 4x4 block
        70..=72 | 79..=81 => w.div_ceil(4).saturating_mul(8),
        // BC2 / BC3 / BC5 / BC6H / BC7: 16 bytes per 4x4 block
        73..=78 | 82..=84 | 94..=99 => w.div_ceil(4).saturating_mul(16),
        1..=4 => w.saturating_mul(16),
        6..=8 => w.saturating_mul(12),
        9..=18 => w.saturating_mul(8),
        49..=59 | 85..=86 => w.saturating_mul(2),
        60..=65 => w,
        _ => w.saturating_mul(4),
    }
}

fn dxgi_format_byte_size(format: u32) -> u32 {
    match format {
        1..=4 => 16,
        6..=8 => 12,
        9..=18 => 8,
        49..=59 | 85..=86 => 2,
        60..=65 => 1,
        _ => 4,
    }
}

fn dxgi_format_is_bc(format: u32) -> bool {
    matches!(format, 70..=84 | 94..=99)
}

fn dxgi_format_block_bytes(format: u32) -> u32 {
    match format {
        70..=72 | 79..=81 => 8,
        73..=78 | 82..=84 | 94..=99 => 16,
        _ => dxgi_format_byte_size(format),
    }
}

fn dxgi_format_is_typeless(format: u32) -> bool {
    matches!(
        format,
        1 | 5
            | 9
            | 15
            | 19
            | 23
            | 27
            | 33
            | 39
            | 44
            | 48
            | 53
            | 60
            | 70
            | 73
            | 76
            | 79
            | 82
            | 90
            | 94
            | 97
    )
}

fn dxgi_format_family(format: u32) -> u32 {
    match format {
        1..=4 => 1,         // R32G32B32A32
        5..=8 => 5,         // R32G32B32
        9..=14 => 9,        // R16G16B16A16
        15..=18 => 15,      // R32G32
        19..=22 => 19,      // R32G8X24
        23..=25 => 23,      // R10G10B10A2
        27..=32 => 27,      // R8G8B8A8
        33..=38 => 33,      // R16G16
        39..=43 => 39,      // R32
        44..=47 => 44,      // R24G8
        48..=52 => 48,      // R8G8
        53..=59 => 53,      // R16
        60..=65 => 60,      // R8
        87 | 90 | 91 => 90, // B8G8R8A8
        88 | 92 | 93 => 92, // B8G8R8X8
        other => other,
    }
}

fn dxgi_resolve_format_compatible(src_fmt: u32, dst_fmt: u32, resolve_fmt: u32) -> bool {
    if resolve_fmt == DXGI_FORMAT_UNKNOWN
        || dxgi_format_is_typeless(resolve_fmt)
        || dxgi_format_is_bc(resolve_fmt)
        || dxgi_format_is_bc(src_fmt)
        || dxgi_format_is_bc(dst_fmt)
    {
        return false;
    }
    let rfam = dxgi_format_family(resolve_fmt);
    if dxgi_format_family(src_fmt) != rfam || dxgi_format_family(dst_fmt) != rfam {
        return false;
    }
    let ok_pair = |tex_fmt: u32| -> bool {
        if tex_fmt == resolve_fmt || dxgi_format_is_typeless(tex_fmt) {
            return true;
        }
        matches!(
            (tex_fmt, resolve_fmt),
            (28, 29) | (29, 28) | (87, 91) | (91, 87) | (88, 93) | (93, 88)
        )
    };
    ok_pair(src_fmt) && ok_pair(dst_fmt)
}

fn srgb_to_linear_u8(v: u8) -> f32 {
    let c = f32::from(v) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(c: f32) -> u8 {
    let clamped = c.clamp(0.0, 1.0);
    let s = if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn generate_mips_cpu_texture2d(
    cpu_bytes: &mut [u8],
    desc: &D3d11Texture2dDesc,
    first_mip: u32,
    mip_count: u32,
    first_slice: u32,
    slice_count: u32,
) {
    let fmt = desc.format;
    let mips = desc.mip_levels.max(1);
    let bpp = dxgi_format_byte_size(fmt) as usize;
    if bpp == 0 || dxgi_format_is_bc(fmt) || is_depth_dxgi_format(fmt) {
        return;
    }
    let is_srgb = matches!(fmt, 29 | 91);
    let is_unorm8_rgba = matches!(fmt, 28 | 29 | 87 | 91);
    let is_unorm8_rg = fmt == 49;
    let is_unorm8_r = fmt == 61;
    let is_f32_rgba = fmt == 2;
    let is_f32_rg = fmt == 16;
    let is_f32_r = fmt == 41;

    for slice in first_slice..first_slice.saturating_add(slice_count) {
        if slice >= desc.array_size.max(1) {
            break;
        }
        for mip in first_mip.saturating_add(1)..first_mip.saturating_add(mip_count) {
            if mip >= mips {
                break;
            }
            let src_mip = mip - 1;
            let Some(src_sub) = slice.checked_mul(mips).and_then(|v| v.checked_add(src_mip)) else {
                break;
            };
            let Some(dst_sub) = slice.checked_mul(mips).and_then(|v| v.checked_add(mip)) else {
                break;
            };
            let (_, _, sw, sh) =
                resolve_subresource_dims(desc.width, desc.height, mips, fmt, src_sub);
            let (_, _, dw, dh) =
                resolve_subresource_dims(desc.width, desc.height, mips, fmt, dst_sub);
            let (src_off, src_rp, src_dp) =
                subresource_offset_and_pitch(desc.width, desc.height, mips, fmt, src_sub);
            let (dst_off, dst_rp, dst_dp) =
                subresource_offset_and_pitch(desc.width, desc.height, mips, fmt, dst_sub);
            let src_end = src_off.saturating_add(src_dp as usize);
            let dst_end = dst_off.saturating_add(dst_dp as usize);
            if src_end > cpu_bytes.len() || dst_end > cpu_bytes.len() {
                continue;
            }
            let src_copy = cpu_bytes[src_off..src_end].to_vec();
            let dst_slice = &mut cpu_bytes[dst_off..dst_end];
            let s_rp = src_rp as usize;
            let d_rp = dst_rp as usize;

            for dy in 0..dh as usize {
                let sy0 = (dy.saturating_mul(2)).min((sh as usize).saturating_sub(1));
                let sy1 =
                    (dy.saturating_mul(2).saturating_add(1)).min((sh as usize).saturating_sub(1));
                for dx in 0..dw as usize {
                    let sx0 = (dx.saturating_mul(2)).min((sw as usize).saturating_sub(1));
                    let sx1 = (dx.saturating_mul(2).saturating_add(1))
                        .min((sw as usize).saturating_sub(1));
                    let (Some(o00), Some(o10), Some(o01), Some(o11), Some(d_o)) = (
                        sy0.checked_mul(s_rp)
                            .and_then(|v| v.checked_add(sx0.checked_mul(bpp)?)),
                        sy0.checked_mul(s_rp)
                            .and_then(|v| v.checked_add(sx1.checked_mul(bpp)?)),
                        sy1.checked_mul(s_rp)
                            .and_then(|v| v.checked_add(sx0.checked_mul(bpp)?)),
                        sy1.checked_mul(s_rp)
                            .and_then(|v| v.checked_add(sx1.checked_mul(bpp)?)),
                        dy.checked_mul(d_rp)
                            .and_then(|v| v.checked_add(dx.checked_mul(bpp)?)),
                    ) else {
                        continue;
                    };
                    if range_exceeds(o11, bpp, src_copy.len())
                        || range_exceeds(o00, bpp, src_copy.len())
                        || range_exceeds(o10, bpp, src_copy.len())
                        || range_exceeds(o01, bpp, src_copy.len())
                        || range_exceeds(d_o, bpp, dst_slice.len())
                    {
                        continue;
                    }
                    if is_unorm8_rgba {
                        if is_srgb {
                            for ch in 0..3 {
                                let sum = srgb_to_linear_u8(src_copy[o00 + ch])
                                    + srgb_to_linear_u8(src_copy[o10 + ch])
                                    + srgb_to_linear_u8(src_copy[o01 + ch])
                                    + srgb_to_linear_u8(src_copy[o11 + ch]);
                                dst_slice[d_o + ch] = linear_to_srgb_u8(sum * 0.25);
                            }
                            let a_sum = u32::from(src_copy[o00 + 3])
                                + u32::from(src_copy[o10 + 3])
                                + u32::from(src_copy[o01 + 3])
                                + u32::from(src_copy[o11 + 3]);
                            dst_slice[d_o + 3] = ((a_sum + 2) / 4) as u8;
                        } else {
                            for ch in 0..4 {
                                let sum = u32::from(src_copy[o00 + ch])
                                    + u32::from(src_copy[o10 + ch])
                                    + u32::from(src_copy[o01 + ch])
                                    + u32::from(src_copy[o11 + ch]);
                                dst_slice[d_o + ch] = ((sum + 2) / 4) as u8;
                            }
                        }
                    } else if is_unorm8_rg {
                        for ch in 0..2 {
                            let sum = u32::from(src_copy[o00 + ch])
                                + u32::from(src_copy[o10 + ch])
                                + u32::from(src_copy[o01 + ch])
                                + u32::from(src_copy[o11 + ch]);
                            dst_slice[d_o + ch] = ((sum + 2) / 4) as u8;
                        }
                    } else if is_unorm8_r {
                        let sum = u32::from(src_copy[o00])
                            + u32::from(src_copy[o10])
                            + u32::from(src_copy[o01])
                            + u32::from(src_copy[o11]);
                        dst_slice[d_o] = ((sum + 2) / 4) as u8;
                    } else if is_f32_rgba || is_f32_rg || is_f32_r {
                        let lanes = if is_f32_rgba {
                            4
                        } else if is_f32_rg {
                            2
                        } else {
                            1
                        };
                        for ch in 0..lanes {
                            let co = ch * 4;
                            let read_f = |base: usize| -> f32 {
                                f32::from_le_bytes([
                                    src_copy[base + co],
                                    src_copy[base + co + 1],
                                    src_copy[base + co + 2],
                                    src_copy[base + co + 3],
                                ])
                            };
                            let avg =
                                (read_f(o00) + read_f(o10) + read_f(o01) + read_f(o11)) * 0.25;
                            dst_slice[d_o + co..d_o + co + 4].copy_from_slice(&avg.to_le_bytes());
                        }
                    } else {
                        dst_slice[d_o..d_o + bpp].copy_from_slice(&src_copy[o00..o00 + bpp]);
                    }
                }
            }
        }
    }
}

fn tex3d_subresource_offset_and_pitch(
    width: u32,
    height: u32,
    depth: u32,
    mip_levels: u32,
    format: u32,
    subresource: u32,
) -> (usize, u32, u32) {
    let mips = mip_levels.max(1);
    let target_mip = subresource.min(mips.saturating_sub(1));
    let mut off = 0usize;
    let mut target_rp = 0u32;
    let mut target_dp = 0u32;
    for m in 0..mips {
        let mw = mip_dim(width, m);
        let mh = mip_dim(height, m);
        let md = mip_dim(depth, m);
        let rp = dxgi_format_row_bytes(format, mw);
        let rows = dxgi_format_row_count(format, mh);
        let dp = rp.saturating_mul(rows);
        if m == target_mip {
            target_rp = rp;
            target_dp = dp;
            break;
        }
        off = off.saturating_add((dp as usize).saturating_mul(md as usize));
    }
    (off, target_rp, target_dp)
}

fn is_depth_dxgi_format(format: u32) -> bool {
    matches!(format, 19 | 20 | 39 | 40 | 44 | 45 | 53 | 55)
}

fn resolve_depth_format_for_dsv(format: u32) -> u32 {
    match format {
        19 => 20, // R32G8X24_TYPELESS -> D32_FLOAT_S8X24_UINT
        39 => 40, // R32_TYPELESS -> D32_FLOAT
        44 => 45, // R24G8_TYPELESS -> D24_UNORM_S8_UINT
        53 => 55, // R16_TYPELESS -> D16_UNORM
        other => other,
    }
}

fn dxgi_format_row_count(format: u32, height: u32) -> u32 {
    let h = height.max(1);
    match format {
        70..=84 | 94..=99 => h.div_ceil(4),
        _ => h,
    }
}

fn dxgi_format_row_offset(format: u32, y: u32) -> u32 {
    if y == 0 {
        0
    } else {
        match format {
            70..=84 | 94..=99 => y / 4,
            _ => y,
        }
    }
}

fn resolve_subresource_dims(
    width: u32,
    height: u32,
    mip_levels: u32,
    format: u32,
    subresource: u32,
) -> (u32, u32, u32, u32) {
    let mips = mip_levels.max(1);
    let mip = subresource % mips;
    let slice = subresource / mips;
    let mw = mip_dim(width, mip);
    let mh = mip_dim(height, mip);
    let _ = dxgi_format_row_count(format, mh);
    (mip, slice, mw, mh)
}

fn subresource_offset_and_pitch(
    width: u32,
    height: u32,
    mip_levels: u32,
    format: u32,
    subresource: u32,
) -> (usize, u32, u32) {
    let mips = mip_levels.max(1);
    let target_mip = subresource % mips;
    let target_slice = subresource / mips;
    let mut slice_total = 0usize;
    let mut target_off_in_slice = 0usize;
    let mut target_row_pitch = 0u32;
    let mut target_depth_pitch = 0u32;
    for m in 0..mips {
        let mw = mip_dim(width, m);
        let mh = mip_dim(height, m);
        let rp = dxgi_format_row_bytes(format, mw);
        let rows = dxgi_format_row_count(format, mh);
        let dp = rp.saturating_mul(rows);
        if m == target_mip {
            target_off_in_slice = slice_total;
            target_row_pitch = rp;
            target_depth_pitch = dp;
        }
        slice_total = slice_total.saturating_add(dp as usize);
    }
    let off = (target_slice as usize)
        .saturating_mul(slice_total)
        .saturating_add(target_off_in_slice);
    (off, target_row_pitch, target_depth_pitch)
}

fn total_texture_bytes_checked(
    width: u32,
    height: u32,
    mip_levels: u32,
    array_size: u32,
    format: u32,
) -> Option<usize> {
    let mips = mip_levels.max(1);
    let mut slice_bytes = 0usize;
    for m in 0..mips {
        let mw = mip_dim(width, m);
        let mh = mip_dim(height, m);
        let rp = dxgi_format_row_bytes(format, mw) as usize;
        let rows = dxgi_format_row_count(format, mh) as usize;
        let mip_bytes = rp.checked_mul(rows)?;
        slice_bytes = slice_bytes.checked_add(mip_bytes)?;
    }
    slice_bytes.checked_mul(array_size.max(1) as usize)
}

// ---- Fallback Vulkan bridge for standalone D3D11CreateDevice(NULL, ...) ----

static FALLBACK_D3D11_BRIDGE: OnceLock<Mutex<Option<Arc<D3D12ComBridge>>>> = OnceLock::new();

fn acquire_bridge_for_create(
    p_adapter: *mut c_void,
    driver_type: u32,
) -> Result<(Arc<D3D12ComBridge>, u64), i32> {
    if !p_adapter.is_null() {
        if driver_type != D3D_DRIVER_TYPE_UNKNOWN {
            return Err(E_INVALIDARG);
        }
        let Some(adapter_obj) = (unsafe { valid_com_obj(p_adapter.cast::<GuestComObject>()) })
        else {
            return Err(E_INVALIDARG);
        };
        return Ok((
            Arc::clone(adapter_obj.com_bridge()),
            adapter_obj.object_id(),
        ));
    }

    match driver_type {
        D3D_DRIVER_TYPE_HARDWARE => {}
        D3D_DRIVER_TYPE_WARP => {}
        D3D_DRIVER_TYPE_UNKNOWN => return Err(E_INVALIDARG),
        _ => return Err(DXGI_ERROR_UNSUPPORTED),
    }

    let adapter_id = if driver_type == D3D_DRIVER_TYPE_WARP {
        2
    } else {
        1
    };

    if let Some(active) = D3D12ComBridge::last_active_bridge() {
        if active.vk_device_available() {
            return Ok((active, adapter_id));
        }
    }

    let slot = FALLBACK_D3D11_BRIDGE.get_or_init(|| Mutex::new(None));
    let mut guard = slot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing) = guard.as_ref() {
        return Ok((Arc::clone(existing), adapter_id));
    }

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "hle-d3d11-com",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(_) => return Err(DXGI_ERROR_UNSUPPORTED),
    };
    let caps = vk_dev.capabilities().clone();
    let budget = vk_dev
        .query_memory_budget()
        .unwrap_or(MemoryBudgetSnapshot {
            used_bytes: 0,
            budget_bytes: 8 * 1024 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 0,
        });
    let Ok(bridge) = D3D12ComBridge::new(caps, budget, Some(vk_dev), None, recorder) else {
        return Err(DXGI_ERROR_UNSUPPORTED);
    };
    *guard = Some(Arc::clone(&bridge));
    Ok((bridge, adapter_id))
}

// ---- Internal Resource / View / Shader / State / Context Records ----

#[derive(Debug, Clone)]
enum D3d11ResourceMeta {
    Buffer { desc: D3d11BufferDesc },
    Texture2D { desc: D3d11Texture2dDesc },
    Texture3D { desc: D3d11Texture3dDesc },
}

#[derive(Debug)]
struct D3d11ResourceEntry {
    meta: D3d11ResourceMeta,
    spec: D3d12ExecResourceSpec,
    cpu_bytes: Vec<u8>,
    cpu_dirty: bool,
    gpu_dirty: bool,
    /// Subresources whose `cpu_bytes` already hold a fresh GPU readback since the last GPU write.
    readback_valid_subs: BTreeSet<u32>,
    eviction_priority: u32,
    mapped_mode: Option<u32>,
}

impl D3d11ResourceEntry {
    fn mark_gpu_dirty_all(&mut self) {
        self.gpu_dirty = true;
        self.readback_valid_subs.clear();
    }

    fn is_sub_readback_valid(&self, subresource: u32) -> bool {
        !self.gpu_dirty || self.readback_valid_subs.contains(&subresource)
    }

    fn mark_sub_readback_valid(&mut self, subresource: u32) {
        let total = match self.meta {
            D3d11ResourceMeta::Buffer { .. } => 1usize,
            D3d11ResourceMeta::Texture2D { desc } => {
                (desc.mip_levels.max(1) as usize).saturating_mul(desc.array_size.max(1) as usize)
            }
            D3d11ResourceMeta::Texture3D { desc } => desc.mip_levels.max(1) as usize,
        };
        self.readback_valid_subs.insert(subresource);
        if self.readback_valid_subs.len() >= total {
            self.gpu_dirty = false;
            self.readback_valid_subs.clear();
        }
    }

    fn is_buffer(&self) -> bool {
        matches!(self.meta, D3d11ResourceMeta::Buffer { .. })
    }

    fn is_upload_host_visible(&self) -> bool {
        matches!(
            self.spec.kind,
            D3d12ExecResourceKind::Buffer {
                is_upload: true,
                ..
            }
        )
    }

    fn is_readback_host_visible(&self) -> bool {
        matches!(
            self.spec.kind,
            D3d12ExecResourceKind::Buffer {
                is_readback: true,
                ..
            }
        )
    }

    fn texture_dims(&self) -> Option<(u32, u32, u32, u32, u32)> {
        match self.meta {
            D3d11ResourceMeta::Texture2D { desc } => Some((
                desc.width.max(1),
                desc.height.max(1),
                desc.mip_levels.max(1),
                desc.array_size.max(1),
                desc.format,
            )),
            D3d11ResourceMeta::Texture3D { desc } => Some((
                desc.width.max(1),
                desc.height.max(1),
                desc.mip_levels.max(1),
                1,
                desc.format,
            )),
            D3d11ResourceMeta::Buffer { .. } => None,
        }
    }

    fn buffer_byte_width(&self) -> Option<u32> {
        match self.meta {
            D3d11ResourceMeta::Buffer { desc } => Some(desc.byte_width),
            D3d11ResourceMeta::Texture2D { .. } | D3d11ResourceMeta::Texture3D { .. } => None,
        }
    }
}

#[derive(Debug, Clone)]
struct D3d11ViewEntry {
    resource_id: u64,
    kind: D3d11ViewKind,
}

#[derive(Debug, Clone)]
enum D3d11ViewKind {
    Rtv(D3d11RenderTargetViewDesc),
    Srv(D3d11ShaderResourceViewDesc),
    Dsv(D3d11DepthStencilViewDesc),
    Uav(D3d11UnorderedAccessViewDesc),
}

#[derive(Clone)]
struct D3d11ShaderEntry {
    compiled: Arc<CompiledDxbcShader>,
    shifted_ps_words: Option<Arc<Vec<u32>>>,
    shifted_ps_dual_src_words: Option<Arc<Vec<u32>>>,
    raw_bytecode: Option<Arc<[u8]>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
}

#[derive(Debug, Clone)]
struct D3d11InputLayoutEntry {
    elements: Vec<D3d12ExecInputElement>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct GfxPsoCacheKey {
    vs_id: u64,
    hs_id: u64,
    ds_id: u64,
    gs_id: u64,
    ps_id: u64,
    layout_id: u64,
    blend_id: u64,
    ds_id_state: u64,
    rs_id: u64,
    num_rts: u32,
    rtv_formats: [u32; 8],
    dsv_format: u32,
    sample_count: u32,
}

#[derive(Debug, Clone, Default)]
struct D3d11QueryEntry {
    desc: D3d11QueryDesc,
    is_predicate: bool,
    begun: bool,
    ended: bool,
    query_heap_id: u64,
    result_buf_id: u64,
    heap_created: bool,
    last_result: u64,
    has_gpu_result: bool,
    timestamp_value: u64,
    stats_start: D3d11QueryDataPipelineStatistics,
    stats_result: D3d11QueryDataPipelineStatistics,
    disjoint_result: D3d11QueryDataTimestampDisjoint,
}

#[derive(Default)]
struct PipelineStatsCounters {
    ia_vertices: AtomicU64,
    ia_primitives: AtomicU64,
    vs_invocations: AtomicU64,
    gs_invocations: AtomicU64,
    gs_primitives: AtomicU64,
    c_invocations: AtomicU64,
    c_primitives: AtomicU64,
    ps_invocations: AtomicU64,
    hs_invocations: AtomicU64,
    ds_invocations: AtomicU64,
    cs_invocations: AtomicU64,
}

impl PipelineStatsCounters {
    fn snapshot(&self) -> D3d11QueryDataPipelineStatistics {
        D3d11QueryDataPipelineStatistics {
            ia_vertices: self.ia_vertices.load(Ordering::Relaxed),
            ia_primitives: self.ia_primitives.load(Ordering::Relaxed),
            vs_invocations: self.vs_invocations.load(Ordering::Relaxed),
            gs_invocations: self.gs_invocations.load(Ordering::Relaxed),
            gs_primitives: self.gs_primitives.load(Ordering::Relaxed),
            c_invocations: self.c_invocations.load(Ordering::Relaxed),
            c_primitives: self.c_primitives.load(Ordering::Relaxed),
            ps_invocations: self.ps_invocations.load(Ordering::Relaxed),
            hs_invocations: self.hs_invocations.load(Ordering::Relaxed),
            ds_invocations: self.ds_invocations.load(Ordering::Relaxed),
            cs_invocations: self.cs_invocations.load(Ordering::Relaxed),
        }
    }

    fn delta_since(
        &self,
        start: D3d11QueryDataPipelineStatistics,
    ) -> D3d11QueryDataPipelineStatistics {
        let now = self.snapshot();
        D3d11QueryDataPipelineStatistics {
            ia_vertices: now.ia_vertices.saturating_sub(start.ia_vertices),
            ia_primitives: now.ia_primitives.saturating_sub(start.ia_primitives),
            vs_invocations: now.vs_invocations.saturating_sub(start.vs_invocations),
            gs_invocations: now.gs_invocations.saturating_sub(start.gs_invocations),
            gs_primitives: now.gs_primitives.saturating_sub(start.gs_primitives),
            c_invocations: now.c_invocations.saturating_sub(start.c_invocations),
            c_primitives: now.c_primitives.saturating_sub(start.c_primitives),
            ps_invocations: now.ps_invocations.saturating_sub(start.ps_invocations),
            hs_invocations: now.hs_invocations.saturating_sub(start.hs_invocations),
            ds_invocations: now.ds_invocations.saturating_sub(start.ds_invocations),
            cs_invocations: now.cs_invocations.saturating_sub(start.cs_invocations),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BoundBufferSlot {
    res_id: u64,
    first_constant: u32,
    num_constants: u32,
}

#[derive(Debug, Clone, Copy)]
struct BoundVertexBuffer {
    res_id: u64,
    stride: u32,
    offset: u32,
}

#[derive(Clone)]
struct ImmediateContextState {
    rtvs: [Option<u64>; 8],
    num_rtvs: usize,
    dsv: Option<u64>,
    viewports: Vec<D3d11Viewport>,
    scissors: Vec<D3d11Rect>,
    blend_state_id: Option<u64>,
    blend_factor: [f32; 4],
    sample_mask: u32,
    ds_state_id: Option<u64>,
    stencil_ref: u32,
    rs_state_id: Option<u64>,
    input_layout_id: Option<u64>,
    vertex_buffers: [Option<BoundVertexBuffer>; 32],
    index_buffer: Option<(u64, u32, u32)>, // (res_id, format, offset)
    topology: u32,
    vs_id: Option<u64>,
    hs_id: Option<u64>,
    ds_id: Option<u64>,
    gs_id: Option<u64>,
    ps_id: Option<u64>,
    cs_id: Option<u64>,
    vs_cbvs: [Option<BoundBufferSlot>; 14],
    hs_cbvs: [Option<BoundBufferSlot>; 14],
    ds_cbvs: [Option<BoundBufferSlot>; 14],
    gs_cbvs: [Option<BoundBufferSlot>; 14],
    ps_cbvs: [Option<BoundBufferSlot>; 14],
    cs_cbvs: [Option<BoundBufferSlot>; 14],
    vs_srvs: [Option<u64>; 128],
    hs_srvs: [Option<u64>; 128],
    ds_srvs: [Option<u64>; 128],
    gs_srvs: [Option<u64>; 128],
    ps_srvs: [Option<u64>; 128],
    cs_srvs: [Option<u64>; 128],
    vs_samplers: [Option<u64>; 16],
    hs_samplers: [Option<u64>; 16],
    ds_samplers: [Option<u64>; 16],
    gs_samplers: [Option<u64>; 16],
    ps_samplers: [Option<u64>; 16],
    cs_samplers: [Option<u64>; 16],
    cs_uavs: [Option<u64>; 64],
    om_uavs: [Option<u64>; 64],
    predicate_id: Option<u64>,
    predicate_value: bool,
}

impl Default for ImmediateContextState {
    fn default() -> Self {
        Self {
            rtvs: [None; 8],
            num_rtvs: 0,
            dsv: None,
            viewports: Vec::new(),
            scissors: Vec::new(),
            blend_state_id: None,
            blend_factor: [1.0, 1.0, 1.0, 1.0],
            sample_mask: u32::MAX,
            ds_state_id: None,
            stencil_ref: 0,
            rs_state_id: None,
            input_layout_id: None,
            vertex_buffers: [None; 32],
            index_buffer: None,
            topology: 4,
            vs_id: None,
            hs_id: None,
            ds_id: None,
            gs_id: None,
            ps_id: None,
            cs_id: None,
            vs_cbvs: [None; 14],
            hs_cbvs: [None; 14],
            ds_cbvs: [None; 14],
            gs_cbvs: [None; 14],
            ps_cbvs: [None; 14],
            cs_cbvs: [None; 14],
            vs_srvs: [None; 128],
            hs_srvs: [None; 128],
            ds_srvs: [None; 128],
            gs_srvs: [None; 128],
            ps_srvs: [None; 128],
            cs_srvs: [None; 128],
            vs_samplers: [None; 16],
            hs_samplers: [None; 16],
            ds_samplers: [None; 16],
            gs_samplers: [None; 16],
            ps_samplers: [None; 16],
            cs_samplers: [None; 16],
            cs_uavs: [None; 64],
            om_uavs: [None; 64],
            predicate_id: None,
            predicate_value: false,
        }
    }
}

fn guid_key(g: &Guid) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&g.data1.to_le_bytes());
    out[4..6].copy_from_slice(&g.data2.to_le_bytes());
    out[6..8].copy_from_slice(&g.data3.to_le_bytes());
    out[8..16].copy_from_slice(&g.data4);
    out
}

#[derive(Default, Clone)]
struct PendingBatch {
    commands: Vec<D3d12ExecCommand>,
    referenced_res_ids: BTreeSet<u64>,
    pending_gfx_psos: BTreeMap<u64, D3d12ExecGraphicsPsoSpec>,
    pending_gfx_pso_tess: BTreeMap<u64, (Vec<u32>, Vec<u32>, u32)>,
    pending_cmp_psos: BTreeMap<u64, D3d12ExecComputePsoSpec>,
    scratch_uploads: Vec<(u64, Vec<u8>, u64)>, // (scratch_buf_id, data, scratch_size)
    scratch_textures: Vec<D3d12ExecResourceSpec>, // temporary GPU textures (e.g. GenerateMips)
}

#[derive(Clone)]
struct DeferredMapEntry {
    row_pitch: u32,
    data: Vec<u8>,
}

#[derive(Default)]
struct DeferredContextInner {
    ctx: ImmediateContextState,
    pending: PendingBatch,
    dirty_gpu_res_ids: BTreeSet<u64>,
    pending_maps: BTreeMap<(u64, u32), DeferredMapEntry>,
    /// Preserves prior writes within the same command list across `Map(WRITE_DISCARD)` +
    /// `Unmap` + `Map(WRITE_NO_OVERWRITE)` sequences. Cleared in `FinishCommandList`.
    shadow_bytes: BTreeMap<(u64, u32), Vec<u8>>,
}

struct DeferredContextData {
    flags: u32,
    inner: Mutex<DeferredContextInner>,
}

struct D3d11CommandListData {
    id: u64,
    state: Arc<D3d11DeviceState>,
    flags: u32,
    pending: PendingBatch,
    dirty_gpu_res_ids: BTreeSet<u64>,
}

struct D3d11Inner {
    resources: BTreeMap<u64, D3d11ResourceEntry>,
    views: BTreeMap<u64, D3d11ViewEntry>,
    vs_shaders: BTreeMap<u64, D3d11ShaderEntry>,
    hs_shaders: BTreeMap<u64, D3d11ShaderEntry>,
    ds_shaders: BTreeMap<u64, D3d11ShaderEntry>,
    gs_shaders: BTreeMap<u64, D3d11ShaderEntry>,
    ps_shaders: BTreeMap<u64, D3d11ShaderEntry>,
    cs_shaders: BTreeMap<u64, D3d11ShaderEntry>,
    input_layouts: BTreeMap<u64, D3d11InputLayoutEntry>,
    samplers: BTreeMap<u64, D3d11SamplerDesc>,
    rasterizers: BTreeMap<u64, D3d11RasterizerDesc>,
    blends: BTreeMap<u64, D3d11BlendDesc>,
    depth_stencils: BTreeMap<u64, D3d11DepthStencilDesc>,
    queries: BTreeMap<u64, D3d11QueryEntry>,
    gfx_pso_cache: BTreeMap<GfxPsoCacheKey, u64>,
    gfx_pso_specs: BTreeMap<u64, D3d12ExecGraphicsPsoSpec>,
    gfx_pso_tess_specs: BTreeMap<u64, (Vec<u32>, Vec<u32>, u32)>,
    submitted_gfx_psos: BTreeSet<u64>,
    cmp_pso_cache: BTreeMap<u64, u64>,
    cmp_pso_specs: BTreeMap<u64, D3d12ExecComputePsoSpec>,
    submitted_cmp_psos: BTreeSet<u64>,
    gen_mips_pso_cache: BTreeMap<u32, (u64, u32, u32)>,
    private_data: BTreeMap<(u64, [u8; 16]), Vec<u8>>,
    ctx: ImmediateContextState,
    pending: PendingBatch,
    max_frame_latency: u32,
    gpu_thread_priority: i32,
    exception_mode: u32,
}

/// Shared state backing a live `ID3D11Device` / `ID3D11DeviceContext` / `IDXGIDevice` graph.
pub struct D3d11DeviceState {
    bridge: Arc<D3D12ComBridge>,
    adapter_id: u64,
    feature_level: u32,
    creation_flags: u32,
    driver_type: u32,
    inner: Mutex<D3d11Inner>,
    draws_recorded: AtomicU64,
    dispatches_recorded: AtomicU64,
    flushes_executed: AtomicU64,
    pipeline_stats: PipelineStatsCounters,
    timestamp_origin: Instant,
}

impl D3d11DeviceState {
    fn new(
        bridge: Arc<D3D12ComBridge>,
        adapter_id: u64,
        feature_level: u32,
        creation_flags: u32,
        driver_type: u32,
    ) -> Arc<Self> {
        let ctx = ImmediateContextState {
            sample_mask: u32::MAX,
            blend_factor: [1.0, 1.0, 1.0, 1.0],
            topology: 4, // D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST
            ..ImmediateContextState::default()
        };
        Arc::new(Self {
            bridge,
            adapter_id,
            feature_level,
            creation_flags,
            driver_type,
            inner: Mutex::new(D3d11Inner {
                resources: BTreeMap::new(),
                views: BTreeMap::new(),
                vs_shaders: BTreeMap::new(),
                hs_shaders: BTreeMap::new(),
                ds_shaders: BTreeMap::new(),
                gs_shaders: BTreeMap::new(),
                ps_shaders: BTreeMap::new(),
                cs_shaders: BTreeMap::new(),
                input_layouts: BTreeMap::new(),
                samplers: BTreeMap::new(),
                rasterizers: BTreeMap::new(),
                blends: BTreeMap::new(),
                depth_stencils: BTreeMap::new(),
                queries: BTreeMap::new(),
                gfx_pso_cache: BTreeMap::new(),
                gfx_pso_specs: BTreeMap::new(),
                gfx_pso_tess_specs: BTreeMap::new(),
                submitted_gfx_psos: BTreeSet::new(),
                cmp_pso_cache: BTreeMap::new(),
                cmp_pso_specs: BTreeMap::new(),
                submitted_cmp_psos: BTreeSet::new(),
                gen_mips_pso_cache: BTreeMap::new(),
                private_data: BTreeMap::new(),
                ctx,
                pending: PendingBatch::default(),
                max_frame_latency: 3,
                gpu_thread_priority: 0,
                exception_mode: 0,
            }),
            draws_recorded: AtomicU64::new(0),
            dispatches_recorded: AtomicU64::new(0),
            flushes_executed: AtomicU64::new(0),
            pipeline_stats: PipelineStatsCounters::default(),
            timestamp_origin: Instant::now(),
        })
    }

    fn alloc_id(&self) -> u64 {
        self.bridge.alloc_next_id()
    }

    fn record_call(&self, method: &str) {
        self.bridge
            .recorder
            .record_hle_call("d3d11.dll", method, HleCallDisposition::Handled);
    }

    fn ensure_resource_uploaded_into_batch(
        inner: &mut D3d11Inner,
        bridge: &D3D12ComBridge,
        res_id: u64,
        direct_uploads: &mut Vec<(u64, Vec<u8>)>,
        upload_cmds: &mut Vec<D3d12ExecCommand>,
    ) {
        inner.pending.referenced_res_ids.insert(res_id);
        let Some(res) = inner.resources.get_mut(&res_id) else {
            return;
        };
        if !res.cpu_dirty || res.cpu_bytes.is_empty() {
            return;
        }
        if res.is_buffer() {
            if res.is_upload_host_visible() {
                direct_uploads.push((res_id, res.cpu_bytes.clone()));
                res.cpu_dirty = false;
                return;
            }
            let bytes = res.cpu_bytes.clone();
            let byte_len = bytes.len() as u64;
            res.cpu_dirty = false;
            let scratch_id = bridge.alloc_next_id();
            inner
                .pending
                .scratch_uploads
                .push((scratch_id, bytes, byte_len));
            upload_cmds.push(D3d12ExecCommand::CopyBufferRegion {
                dst_id: res_id,
                dst_offset: 0,
                src_id: scratch_id,
                src_offset: 0,
                num_bytes: byte_len,
            });
        } else if let D3d11ResourceMeta::Texture3D { desc } = res.meta {
            let bytes = res.cpu_bytes.clone();
            let byte_len = bytes.len() as u64;
            res.cpu_dirty = false;
            let scratch_id = bridge.alloc_next_id();
            inner
                .pending
                .scratch_uploads
                .push((scratch_id, bytes, byte_len));
            let mips = desc.mip_levels.max(1);
            let mut off = 0usize;
            for mip in 0..mips {
                let mw = mip_dim(desc.width, mip);
                let mh = mip_dim(desc.height, mip);
                let md = mip_dim(desc.depth, mip);
                let rp = dxgi_format_row_bytes(desc.format, mw);
                let rows = dxgi_format_row_count(desc.format, mh);
                let mip_bytes = (rp as usize)
                    .saturating_mul(rows as usize)
                    .saturating_mul(md as usize);
                upload_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: res_id,
                    dst_mip: mip,
                    dst_array_slice: 0,
                    dst_x: 0,
                    dst_y: 0,
                    dst_z: 0,
                    src_buf_id: scratch_id,
                    src_offset: off as u64,
                    row_pitch: rp,
                    width: mw,
                    height: mh,
                    depth: md,
                });
                off = off.saturating_add(mip_bytes);
            }
        } else if let Some((w, h, mips, array_size, format)) = res.texture_dims() {
            let bytes = res.cpu_bytes.clone();
            let byte_len = bytes.len() as u64;
            res.cpu_dirty = false;
            let scratch_id = bridge.alloc_next_id();
            inner
                .pending
                .scratch_uploads
                .push((scratch_id, bytes, byte_len));
            for slice in 0..array_size {
                for mip in 0..mips {
                    let sub = slice.saturating_mul(mips).saturating_add(mip);
                    let (off, rp, _dp) = subresource_offset_and_pitch(w, h, mips, format, sub);
                    let mw = mip_dim(w, mip);
                    let mh = mip_dim(h, mip);
                    upload_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                        dst_tex_id: res_id,
                        dst_mip: mip,
                        dst_array_slice: slice,
                        dst_x: 0,
                        dst_y: 0,
                        dst_z: 0,
                        src_buf_id: scratch_id,
                        src_offset: off as u64,
                        row_pitch: rp,
                        width: mw,
                        height: mh,
                        depth: 1,
                    });
                }
            }
        }
    }

    /// Flushes all pending D3D11 immediate-context commands synchronously to `D3d12VkExecutor`.
    pub fn flush_immediate_context(&self) {
        self.flushes_executed.fetch_add(1, Ordering::Relaxed);
        let (resources, uploads, gfx_psos, gfx_pso_tess, cmp_psos, commands, scratch_ids) = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.pending.commands.is_empty() {
                return;
            }
            let mut direct_uploads: Vec<(u64, Vec<u8>)> = Vec::new();
            let mut upload_cmds: Vec<D3d12ExecCommand> = Vec::new();
            let ids_to_sync: Vec<u64> = inner.pending.referenced_res_ids.iter().copied().collect();
            for rid in ids_to_sync {
                Self::ensure_resource_uploaded_into_batch(
                    &mut inner,
                    &self.bridge,
                    rid,
                    &mut direct_uploads,
                    &mut upload_cmds,
                );
            }

            // Initial cpu_dirty uploads run before batch commands; explicit scratch uploads
            // (from deferred UpdateSubresource / Map(WRITE_DISCARD)) stay in command order.
            upload_cmds.extend(std::mem::take(&mut inner.pending.commands));

            let mut resources = Vec::with_capacity(
                inner.pending.referenced_res_ids.len()
                    + inner.pending.scratch_uploads.len()
                    + inner.pending.scratch_textures.len(),
            );
            for rid in &inner.pending.referenced_res_ids {
                if let Some(res) = inner.resources.get(rid) {
                    resources.push(res.spec.clone());
                }
            }
            let mut scratch_ids = Vec::with_capacity(
                inner.pending.scratch_uploads.len() + inner.pending.scratch_textures.len(),
            );
            for (sid, data, size) in std::mem::take(&mut inner.pending.scratch_uploads) {
                resources.push(D3d12ExecResourceSpec {
                    id: sid,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: size.max(16),
                        is_upload: true,
                        is_readback: false,
                    },
                    placed_heap: None,
                });
                direct_uploads.push((sid, data));
                scratch_ids.push(sid);
            }
            for tex_spec in std::mem::take(&mut inner.pending.scratch_textures) {
                scratch_ids.push(tex_spec.id);
                resources.push(tex_spec);
            }
            inner.pending.referenced_res_ids.clear();
            let gfx_psos: Vec<_> = std::mem::take(&mut inner.pending.pending_gfx_psos)
                .into_values()
                .collect();
            for pso in &gfx_psos {
                inner.submitted_gfx_psos.insert(pso.id);
            }
            let gfx_pso_tess: Vec<_> = std::mem::take(&mut inner.pending.pending_gfx_pso_tess)
                .into_iter()
                .collect();
            let cmp_psos: Vec<_> = std::mem::take(&mut inner.pending.pending_cmp_psos)
                .into_values()
                .collect();
            for pso in &cmp_psos {
                inner.submitted_cmp_psos.insert(pso.id);
            }
            (
                resources,
                direct_uploads,
                gfx_psos,
                gfx_pso_tess,
                cmp_psos,
                upload_cmds,
                scratch_ids,
            )
        };

        if !self.bridge.vk_device_available() {
            return;
        }
        for (pso_id, (hs_spv, ds_spv, patch_cp)) in gfx_pso_tess {
            self.bridge
                .set_d3d11_graphics_pso_tessellation(pso_id, hs_spv, ds_spv, patch_cp);
        }
        let upload_refs: Vec<(u64, &[u8])> = uploads
            .iter()
            .map(|(id, bytes)| (*id, bytes.as_slice()))
            .collect();
        if let Err(err) = self.bridge.execute_d3d11_batch(
            &resources,
            &upload_refs,
            &[],
            &gfx_psos,
            &cmp_psos,
            &commands,
        ) {
            self.bridge.recorder.record_runtime_error(
                false,
                "hle::d3d11_com",
                &format!("D3D11 Vulkan flush failed: {err}"),
            );
        }
        for sid in scratch_ids {
            self.bridge.destroy_exec_resource(sid);
        }
    }

    fn readback_resource_to_cpu(&self, res_id: u64, subresource: u32) {
        self.flush_immediate_context();
        if !self.bridge.vk_device_available() {
            return;
        }
        let (spec_opt, copy_info) = {
            let inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(res) = inner.resources.get(&res_id) else {
                return;
            };
            if res.is_sub_readback_valid(subresource) {
                return;
            }
            match res.meta {
                D3d11ResourceMeta::Buffer { desc } => (
                    Some(res.spec.clone()),
                    Some((
                        true,
                        desc.byte_width as usize,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        res.is_readback_host_visible(),
                    )),
                ),
                D3d11ResourceMeta::Texture3D { desc } => {
                    let mip = subresource.min(desc.mip_levels.max(1).saturating_sub(1));
                    let mw = mip_dim(desc.width, mip);
                    let mh = mip_dim(desc.height, mip);
                    let md = mip_dim(desc.depth, mip);
                    let rp = dxgi_format_row_bytes(desc.format, mw);
                    let dp = rp.saturating_mul(dxgi_format_row_count(desc.format, mh));
                    let total = (dp as usize).saturating_mul(md as usize);
                    (
                        Some(res.spec.clone()),
                        Some((false, total, mip, 0, mw, mh, rp, 0, false)),
                    )
                }
                D3d11ResourceMeta::Texture2D { desc } => {
                    let (mip, slice, mw, mh) = resolve_subresource_dims(
                        desc.width,
                        desc.height,
                        desc.mip_levels,
                        desc.format,
                        subresource,
                    );
                    let (off, rp, dp) = subresource_offset_and_pitch(
                        desc.width,
                        desc.height,
                        desc.mip_levels,
                        desc.format,
                        subresource,
                    );
                    (
                        Some(res.spec.clone()),
                        Some((false, dp as usize, mip, slice, mw, mh, rp, off, false)),
                    )
                }
            }
        };
        let (Some(src_spec), Some((is_buf, byte_len, mip, slice, mw, mh, rp, dst_off, direct_rb))) =
            (spec_opt, copy_info)
        else {
            return;
        };
        if byte_len == 0 {
            return;
        }

        let (resources, commands, rb_id, scratch_rb) = if is_buf && direct_rb {
            (vec![src_spec], Vec::new(), res_id, None)
        } else if is_buf {
            let sid = self.alloc_id();
            let rb_spec = D3d12ExecResourceSpec {
                id: sid,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: byte_len as u64,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            };
            let cmd = D3d12ExecCommand::CopyBufferRegion {
                dst_id: sid,
                dst_offset: 0,
                src_id: res_id,
                src_offset: 0,
                num_bytes: byte_len as u64,
            };
            (vec![src_spec, rb_spec], vec![cmd], sid, Some(sid))
        } else {
            let sid = self.alloc_id();
            let rb_spec = D3d12ExecResourceSpec {
                id: sid,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: (byte_len as u64).max(16),
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            };
            let cmd = D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: sid,
                dst_offset: 0,
                row_pitch: rp,
                width: mw,
                height: mh,
                src_tex_id: res_id,
                src_mip: mip,
                src_array_slice: slice,
            };
            (vec![src_spec, rb_spec], vec![cmd], sid, Some(sid))
        };

        let readback_result = self.bridge.execute_d3d11_batch(
            &resources,
            &[],
            &[(rb_id, byte_len)],
            &[],
            &[],
            &commands,
        );
        if let Some(sid) = scratch_rb {
            self.bridge.destroy_exec_resource(sid);
        }

        match readback_result {
            Ok(batch) => {
                if let Some((_, bytes)) = batch
                    .readback_buffers
                    .into_iter()
                    .find(|(id, _)| *id == rb_id)
                {
                    let mut inner = self
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(res) = inner.resources.get_mut(&res_id) {
                        if dst_off + bytes.len() <= res.cpu_bytes.len() {
                            res.cpu_bytes[dst_off..dst_off + bytes.len()].copy_from_slice(&bytes);
                        } else if dst_off < res.cpu_bytes.len() {
                            let avail = res.cpu_bytes.len() - dst_off;
                            res.cpu_bytes[dst_off..].copy_from_slice(&bytes[..avail]);
                        }
                        res.mark_sub_readback_valid(subresource);
                    }
                }
            }
            Err(err) => {
                self.bridge.recorder.record_runtime_error(
                    false,
                    "hle::d3d11_com",
                    &format!("D3D11 staging readback failed: {err}"),
                );
            }
        }
    }

    pub(crate) fn get_or_create_swapchain_texture2d(
        self: &Arc<Self>,
        res_id: u64,
        width: u32,
        height: u32,
        format: u32,
        iid: &Guid,
    ) -> *mut c_void {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.resources.entry(res_id).or_insert_with(|| {
            let desc = D3d11Texture2dDesc {
                width: width.max(1),
                height: height.max(1),
                mip_levels: 1,
                array_size: 1,
                format,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            D3d11ResourceEntry {
                meta: D3d11ResourceMeta::Texture2D { desc },
                spec: D3d12ExecResourceSpec {
                    id: res_id,
                    kind: D3d12ExecResourceKind::Texture2D {
                        width: desc.width,
                        height: desc.height,
                        mip_levels: 1,
                        dxgi_format: format,
                        is_depth: false,
                        is_rtv: true,
                    },
                    placed_heap: None,
                },
                cpu_bytes: Vec::new(),
                cpu_dirty: false,
                gpu_dirty: false,
                readback_valid_subs: BTreeSet::new(),
                eviction_priority: 0,
                mapped_mode: None,
            }
        });
        drop(inner);

        if *iid == IID_IDXGI_SURFACE || *iid == IID_IDXGI_SURFACE1 || *iid == IID_IDXGI_SURFACE2 {
            alloc_obj(D3d11Payload::DxgiSurface {
                state: Arc::clone(self),
                id: res_id,
            })
            .cast()
        } else {
            alloc_obj(D3d11Payload::Texture2D {
                state: Arc::clone(self),
                id: res_id,
            })
            .cast()
        }
    }

    pub(crate) fn on_swapchain_resize(
        &self,
        backbuffer_ids: &[u64],
        width: u32,
        height: u32,
        format: u32,
    ) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &rid in backbuffer_ids {
            if let Some(res) = inner.resources.get_mut(&rid) {
                if let D3d11ResourceMeta::Texture2D { ref mut desc } = res.meta {
                    desc.width = width.max(1);
                    desc.height = height.max(1);
                    desc.format = format;
                }
                res.spec.kind = D3d12ExecResourceKind::Texture2D {
                    width: width.max(1),
                    height: height.max(1),
                    mip_levels: 1,
                    dxgi_format: format,
                    is_depth: false,
                    is_rtv: true,
                };
            }
        }
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        (
            self.draws_recorded.load(Ordering::Relaxed),
            self.dispatches_recorded.load(Ordering::Relaxed),
            self.flushes_executed.load(Ordering::Relaxed),
        )
    }

    pub fn driver_type(&self) -> u32 {
        self.driver_type
    }
}

// ---- Binary Win64 COM Object ----

#[derive(Clone)]
enum D3d11Payload {
    Device(Arc<D3d11DeviceState>),
    DxgiDevice(Arc<D3d11DeviceState>),
    DeviceContext(Arc<D3d11DeviceState>),
    DeferredDeviceContext {
        state: Arc<D3d11DeviceState>,
        deferred: Arc<DeferredContextData>,
    },
    CommandList(Arc<D3d11CommandListData>),
    UserDefinedAnnotation(Arc<D3d11DeviceState>),
    Buffer {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    Texture2D {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    Texture3D {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    DxgiSurface {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    Rtv {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    Srv {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    Dsv {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    Uav {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    VertexShader {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    HullShader {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    DomainShader {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    GeometryShader {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    PixelShader {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    ComputeShader {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    InputLayout {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    SamplerState {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    RasterizerState {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    BlendState {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    DepthStencilState {
        state: Arc<D3d11DeviceState>,
        id: u64,
    },
    Query {
        state: Arc<D3d11DeviceState>,
        id: u64,
        is_predicate: bool,
    },
}

impl D3d11Payload {
    fn state(&self) -> &Arc<D3d11DeviceState> {
        match self {
            Self::Device(s)
            | Self::DxgiDevice(s)
            | Self::DeviceContext(s)
            | Self::UserDefinedAnnotation(s) => s,
            Self::DeferredDeviceContext { state, .. } => state,
            Self::CommandList(cl) => &cl.state,
            Self::Buffer { state, .. }
            | Self::Texture2D { state, .. }
            | Self::Texture3D { state, .. }
            | Self::DxgiSurface { state, .. }
            | Self::Rtv { state, .. }
            | Self::Srv { state, .. }
            | Self::Dsv { state, .. }
            | Self::Uav { state, .. }
            | Self::VertexShader { state, .. }
            | Self::HullShader { state, .. }
            | Self::DomainShader { state, .. }
            | Self::GeometryShader { state, .. }
            | Self::PixelShader { state, .. }
            | Self::ComputeShader { state, .. }
            | Self::InputLayout { state, .. }
            | Self::SamplerState { state, .. }
            | Self::RasterizerState { state, .. }
            | Self::BlendState { state, .. }
            | Self::DepthStencilState { state, .. }
            | Self::Query { state, .. } => state,
        }
    }

    fn object_id(&self) -> u64 {
        match self {
            Self::Device(_)
            | Self::DxgiDevice(_)
            | Self::DeviceContext(_)
            | Self::DeferredDeviceContext { .. }
            | Self::UserDefinedAnnotation(_) => 0,
            Self::CommandList(cl) => cl.id,
            Self::Buffer { id, .. }
            | Self::Texture2D { id, .. }
            | Self::Texture3D { id, .. }
            | Self::DxgiSurface { id, .. }
            | Self::Rtv { id, .. }
            | Self::Srv { id, .. }
            | Self::Dsv { id, .. }
            | Self::Uav { id, .. }
            | Self::VertexShader { id, .. }
            | Self::HullShader { id, .. }
            | Self::DomainShader { id, .. }
            | Self::GeometryShader { id, .. }
            | Self::PixelShader { id, .. }
            | Self::ComputeShader { id, .. }
            | Self::InputLayout { id, .. }
            | Self::SamplerState { id, .. }
            | Self::RasterizerState { id, .. }
            | Self::BlendState { id, .. }
            | Self::DepthStencilState { id, .. }
            | Self::Query { id, .. } => *id,
        }
    }

    fn resource_id(&self) -> Option<u64> {
        match self {
            Self::Buffer { id, .. }
            | Self::Texture2D { id, .. }
            | Self::Texture3D { id, .. }
            | Self::DxgiSurface { id, .. } => Some(*id),
            _ => None,
        }
    }
}

/// Binary Win64 COM wrapper for pure-Rust `d3d11.dll` objects.
#[repr(C)]
pub struct D3d11ComObject {
    pub lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    payload: D3d11Payload,
}

fn live_d3d11_objects() -> &'static Mutex<HashSet<usize>> {
    static REGISTRY: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Returns the number of live `D3d11ComObject` allocations currently tracked.
pub fn live_d3d11_com_object_count() -> usize {
    live_d3d11_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len()
}

fn alloc_obj(payload: D3d11Payload) -> *mut D3d11ComObject {
    let lp_vtbl = vtable_for(&payload);
    let ptr = Box::into_raw(Box::new(D3d11ComObject {
        lp_vtbl,
        magic: D3D11_COM_MAGIC,
        ref_count: AtomicU32::new(1),
        payload,
    }));
    live_d3d11_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(ptr as usize);
    ptr
}

unsafe fn valid_obj<'a>(ptr: *mut D3d11ComObject) -> Option<&'a D3d11ComObject> {
    if !is_valid_mut_ptr(ptr) || !ptr.is_aligned() {
        return None;
    }
    let is_live = live_d3d11_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&(ptr as usize));
    if !is_live {
        return None;
    }
    let magic = ptr::read_unaligned(ptr::addr_of!((*ptr).magic));
    if magic != D3D11_COM_MAGIC {
        return None;
    }
    Some(&*ptr)
}

/// Returns a `Weak<D3d11DeviceState>` if `ptr` is a pure-Rust `ID3D11Device` / `IDXGIDevice` created here.
pub(crate) fn weak_state_from_com_ptr(ptr: *mut c_void) -> Option<Weak<D3d11DeviceState>> {
    let obj = unsafe { valid_obj(ptr.cast::<D3d11ComObject>()) }?;
    match &obj.payload {
        D3d11Payload::Device(s) | D3d11Payload::DxgiDevice(s) => Some(Arc::downgrade(s)),
        _ => None,
    }
}

fn supports_iid(payload: &D3d11Payload, iid: &Guid) -> bool {
    if *iid == IID_IUNKNOWN {
        return true;
    }
    match payload {
        D3d11Payload::Device(_) => {
            *iid == IID_ID3D11_DEVICE
                || *iid == IID_ID3D11_DEVICE1
                || *iid == IID_ID3D11_DEVICE2
                || *iid == IID_ID3D11_DEVICE3
                || *iid == IID_ID3D11_DEVICE4
                || *iid == IID_ID3D11_DEVICE5
        }
        D3d11Payload::DxgiDevice(_) => {
            *iid == IID_IDXGI_OBJECT
                || *iid == IID_IDXGI_DEVICE
                || *iid == IID_IDXGI_DEVICE1
                || *iid == IID_IDXGI_DEVICE2
                || *iid == IID_IDXGI_DEVICE3
                || *iid == IID_IDXGI_DEVICE4
        }
        D3d11Payload::DeviceContext(_) | D3d11Payload::DeferredDeviceContext { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD
                || *iid == IID_ID3D11_DEVICE_CONTEXT
                || *iid == IID_ID3D11_DEVICE_CONTEXT1
        }
        D3d11Payload::CommandList(_) => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_COMMAND_LIST
        }
        D3d11Payload::UserDefinedAnnotation(_) => *iid == IID_ID3D_USER_DEFINED_ANNOTATION,
        D3d11Payload::Buffer { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD
                || *iid == IID_ID3D11_RESOURCE
                || *iid == IID_ID3D11_BUFFER
        }
        D3d11Payload::Texture2D { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD
                || *iid == IID_ID3D11_RESOURCE
                || *iid == IID_ID3D11_TEXTURE2D
                || *iid == IID_ID3D11_TEXTURE2D1
        }
        D3d11Payload::Texture3D { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD
                || *iid == IID_ID3D11_RESOURCE
                || *iid == IID_ID3D11_TEXTURE3D
        }
        D3d11Payload::DxgiSurface { .. } => {
            *iid == IID_IDXGI_OBJECT
                || *iid == IID_IDXGI_DEVICE_SUB_OBJECT
                || *iid == IID_IDXGI_SURFACE
                || *iid == IID_IDXGI_SURFACE1
                || *iid == IID_IDXGI_SURFACE2
        }
        D3d11Payload::Rtv { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD
                || *iid == IID_ID3D11_VIEW
                || *iid == IID_ID3D11_RENDER_TARGET_VIEW
        }
        D3d11Payload::Srv { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD
                || *iid == IID_ID3D11_VIEW
                || *iid == IID_ID3D11_SHADER_RESOURCE_VIEW
        }
        D3d11Payload::Dsv { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD
                || *iid == IID_ID3D11_VIEW
                || *iid == IID_ID3D11_DEPTH_STENCIL_VIEW
        }
        D3d11Payload::Uav { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD
                || *iid == IID_ID3D11_VIEW
                || *iid == IID_ID3D11_UNORDERED_ACCESS_VIEW
        }
        D3d11Payload::VertexShader { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_VERTEX_SHADER
        }
        D3d11Payload::HullShader { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_HULL_SHADER
        }
        D3d11Payload::DomainShader { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_DOMAIN_SHADER
        }
        D3d11Payload::GeometryShader { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_GEOMETRY_SHADER
        }
        D3d11Payload::PixelShader { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_PIXEL_SHADER
        }
        D3d11Payload::ComputeShader { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_COMPUTE_SHADER
        }
        D3d11Payload::InputLayout { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_INPUT_LAYOUT
        }
        D3d11Payload::SamplerState { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_SAMPLER_STATE
        }
        D3d11Payload::RasterizerState { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_RASTERIZER_STATE
        }
        D3d11Payload::BlendState { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_BLEND_STATE
        }
        D3d11Payload::DepthStencilState { .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD || *iid == IID_ID3D11_DEPTH_STENCIL_STATE
        }
        D3d11Payload::Query { is_predicate, .. } => {
            *iid == IID_ID3D11_DEVICE_CHILD
                || *iid == IID_ID3D11_ASYNCHRONOUS
                || *iid == IID_ID3D11_QUERY
                || (*is_predicate && *iid == IID_ID3D11_PREDICATE)
        }
    }
}

// ---- IUnknown & Common DeviceChild / PrivateData ----

unsafe fn qi_impl(this: *mut D3d11ComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    *ppv = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(riid) {
        return E_INVALIDARG;
    }
    let iid = ptr::read_unaligned(riid);
    if supports_iid(&obj.payload, &iid) {
        add_ref_saturating(&obj.ref_count);
        *ppv = this.cast();
        return S_OK;
    }

    let tear_off = match &obj.payload {
        D3d11Payload::Device(s) | D3d11Payload::DxgiDevice(s) => {
            if iid == IID_ID3D11_DEVICE
                || iid == IID_ID3D11_DEVICE1
                || iid == IID_ID3D11_DEVICE2
                || iid == IID_ID3D11_DEVICE3
                || iid == IID_ID3D11_DEVICE4
                || iid == IID_ID3D11_DEVICE5
            {
                Some(D3d11Payload::Device(Arc::clone(s)))
            } else if iid == IID_IDXGI_DEVICE
                || iid == IID_IDXGI_DEVICE1
                || iid == IID_IDXGI_DEVICE2
                || iid == IID_IDXGI_DEVICE3
                || iid == IID_IDXGI_DEVICE4
            {
                Some(D3d11Payload::DxgiDevice(Arc::clone(s)))
            } else if iid == IID_ID3D_USER_DEFINED_ANNOTATION {
                Some(D3d11Payload::UserDefinedAnnotation(Arc::clone(s)))
            } else {
                None
            }
        }
        D3d11Payload::DeviceContext(s) | D3d11Payload::DeferredDeviceContext { state: s, .. } => {
            if iid == IID_ID3D_USER_DEFINED_ANNOTATION {
                Some(D3d11Payload::UserDefinedAnnotation(Arc::clone(s)))
            } else {
                None
            }
        }
        D3d11Payload::UserDefinedAnnotation(s) => {
            if iid == IID_ID3D11_DEVICE_CHILD
                || iid == IID_ID3D11_DEVICE_CONTEXT
                || iid == IID_ID3D11_DEVICE_CONTEXT1
            {
                Some(D3d11Payload::DeviceContext(Arc::clone(s)))
            } else {
                None
            }
        }
        D3d11Payload::Texture2D { state, id } | D3d11Payload::DxgiSurface { state, id } => {
            if iid == IID_IDXGI_SURFACE || iid == IID_IDXGI_SURFACE1 || iid == IID_IDXGI_SURFACE2 {
                Some(D3d11Payload::DxgiSurface {
                    state: Arc::clone(state),
                    id: *id,
                })
            } else if iid == IID_ID3D11_RESOURCE
                || iid == IID_ID3D11_TEXTURE2D
                || iid == IID_ID3D11_TEXTURE2D1
            {
                Some(D3d11Payload::Texture2D {
                    state: Arc::clone(state),
                    id: *id,
                })
            } else {
                None
            }
        }
        _ => None,
    };

    if let Some(payload) = tear_off {
        *ppv = alloc_obj(payload).cast();
        return S_OK;
    }
    E_NOINTERFACE
}

unsafe fn add_ref_impl(this: *mut D3d11ComObject) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    add_ref_saturating(&obj.ref_count)
}

unsafe fn release_impl(this: *mut D3d11ComObject) -> u32 {
    let next = {
        let Some(obj) = valid_obj(this) else {
            return 0;
        };
        let mut cur = obj.ref_count.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return 0;
            }
            let next = cur - 1;
            match obj.ref_count.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break next,
                Err(observed) => cur = observed,
            }
        }
    };
    if next == 0 {
        let removed = live_d3d11_objects()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(this as usize));
        if removed {
            let mut boxed = Box::from_raw(this);
            boxed.magic = 0;
            drop(boxed);
        }
    }
    next
}

unsafe fn child_get_device_impl(this: *mut D3d11ComObject, pp_device: *mut *mut c_void) {
    if !is_valid_mut_ptr(pp_device) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        *pp_device = ptr::null_mut();
        return;
    };
    *pp_device = alloc_obj(D3d11Payload::Device(Arc::clone(obj.payload.state()))).cast();
}

unsafe fn get_private_data_impl(
    this: *mut D3d11ComObject,
    guid: *const Guid,
    p_data_size: *mut u32,
    p_data: *mut c_void,
) -> i32 {
    if !is_valid_ptr(guid) || !is_valid_mut_ptr(p_data_size) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let g = ptr::read_unaligned(guid);
    let inner = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(bytes) = inner
        .private_data
        .get(&(obj.payload.object_id(), guid_key(&g)))
    else {
        *p_data_size = 0;
        return DXGI_ERROR_NOT_FOUND;
    };
    let avail = *p_data_size as usize;
    *p_data_size = bytes.len() as u32;
    if !p_data.is_null() {
        if avail < bytes.len() {
            return DXGI_ERROR_INVALID_CALL;
        }
        if !is_valid_mut_slice_range(p_data.cast::<u8>(), bytes.len()) {
            return E_INVALIDARG;
        }
        ptr::copy_nonoverlapping(bytes.as_ptr(), p_data.cast::<u8>(), bytes.len());
    }
    S_OK
}

unsafe fn set_private_data_impl(
    this: *mut D3d11ComObject,
    guid: *const Guid,
    data_size: u32,
    p_data: *const c_void,
) -> i32 {
    if !is_valid_ptr(guid) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let g = ptr::read_unaligned(guid);
    let mut inner = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let key = (obj.payload.object_id(), guid_key(&g));
    if p_data.is_null() || data_size == 0 {
        inner.private_data.remove(&key);
    } else {
        let len = data_size as usize;
        if len > MAX_D3D11_PRIVATE_DATA_BYTES {
            return E_OUTOFMEMORY;
        }
        if !is_valid_slice_range(p_data.cast::<u8>(), len) {
            return E_INVALIDARG;
        }
        let slice = std::slice::from_raw_parts(p_data.cast::<u8>(), len);
        inner.private_data.insert(key, slice.to_vec());
    }
    S_OK
}

unsafe fn set_private_data_iface_impl(
    this: *mut D3d11ComObject,
    guid: *const Guid,
    _p_data: *const c_void,
) -> i32 {
    if !is_valid_ptr(guid) {
        return E_INVALIDARG;
    }
    let Some(_obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    S_OK
}

unsafe fn stub_hr_impl(_this: *mut D3d11ComObject) -> i32 {
    S_OK
}
unsafe fn stub_notimpl_impl(_this: *mut D3d11ComObject) -> i32 {
    E_NOTIMPL
}
unsafe fn stub_void_impl(_this: *mut D3d11ComObject) {}

// ---- IDXGIDevice / 1 / 2 / 3 ----

unsafe fn dxgi_dev_get_parent_impl(
    this: *mut D3d11ComObject,
    riid: *const Guid,
    pp_parent: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_parent) {
        return E_POINTER;
    }
    *pp_parent = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(riid) {
        return E_INVALIDARG;
    }
    let iid = ptr::read_unaligned(riid);
    if iid == IID_IUNKNOWN
        || iid == IID_IDXGI_OBJECT
        || iid == IID_IDXGI_ADAPTER
        || iid == IID_IDXGI_ADAPTER1
        || iid == IID_IDXGI_ADAPTER2
        || iid == IID_IDXGI_ADAPTER3
        || iid == IID_IDXGI_ADAPTER4
    {
        let s = obj.payload.state();
        *pp_parent = s.bridge.alloc_dxgi_adapter(s.adapter_id).cast();
        s.record_call("IDXGIDevice::GetParent");
        return S_OK;
    }
    E_NOINTERFACE
}

unsafe fn dxgi_dev_get_adapter_impl(
    this: *mut D3d11ComObject,
    pp_adapter: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_adapter) {
        return E_POINTER;
    }
    *pp_adapter = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = obj.payload.state();
    *pp_adapter = s.bridge.alloc_dxgi_adapter(s.adapter_id).cast();
    s.record_call("IDXGIDevice::GetAdapter");
    S_OK
}

unsafe fn dxgi_dev_set_max_latency_impl(this: *mut D3d11ComObject, max_latency: u32) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    obj.payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .max_frame_latency = max_latency.clamp(1, 16);
    S_OK
}

unsafe fn dxgi_dev_get_max_latency_impl(this: *mut D3d11ComObject, p_max: *mut u32) -> i32 {
    if !is_valid_mut_ptr(p_max) {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    *p_max = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .max_frame_latency;
    S_OK
}

unsafe fn dxgi_dev_set_priority_impl(this: *mut D3d11ComObject, priority: i32) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    obj.payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .gpu_thread_priority = priority.clamp(-7, 7);
    S_OK
}

unsafe fn dxgi_dev_get_priority_impl(this: *mut D3d11ComObject, p_priority: *mut i32) -> i32 {
    if !is_valid_mut_ptr(p_priority) {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    *p_priority = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .gpu_thread_priority;
    S_OK
}

unsafe fn dxgi_dev_trim_impl(this: *mut D3d11ComObject) {
    if let Some(obj) = valid_obj(this) {
        obj.payload.state().flush_immediate_context();
    }
}

// ---- ID3D11Resource / Buffer / Texture2D / IDXGISurface / Views / States / Queries ----

unsafe fn res_get_type_impl(this: *mut D3d11ComObject, p_dim: *mut u32) {
    if !is_valid_mut_ptr(p_dim) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    *p_dim = match obj.payload {
        D3d11Payload::Buffer { .. } => D3D11_RESOURCE_DIMENSION_BUFFER,
        D3d11Payload::Texture2D { .. } | D3d11Payload::DxgiSurface { .. } => {
            D3D11_RESOURCE_DIMENSION_TEXTURE2D
        }
        D3d11Payload::Texture3D { .. } => D3D11_RESOURCE_DIMENSION_TEXTURE3D,
        _ => 0,
    };
}

unsafe fn res_set_eviction_impl(this: *mut D3d11ComObject, prio: u32) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(rid) = obj.payload.resource_id() else {
        return;
    };
    if let Some(r) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .resources
        .get_mut(&rid)
    {
        r.eviction_priority = prio;
    }
}

unsafe fn res_get_eviction_impl(this: *mut D3d11ComObject) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    let Some(rid) = obj.payload.resource_id() else {
        return 0;
    };
    obj.payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .resources
        .get(&rid)
        .map_or(0, |r| r.eviction_priority)
}

unsafe fn buffer_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11BufferDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(rid) = obj.payload.resource_id() else {
        return;
    };
    if let Some(D3d11ResourceMeta::Buffer { desc }) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .resources
        .get(&rid)
        .map(|r| &r.meta)
    {
        ptr::write_unaligned(p_desc, *desc);
    }
}

unsafe fn tex2d_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11Texture2dDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(rid) = obj.payload.resource_id() else {
        return;
    };
    if let Some(D3d11ResourceMeta::Texture2D { desc }) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .resources
        .get(&rid)
        .map(|r| &r.meta)
    {
        ptr::write_unaligned(p_desc, *desc);
    }
}

unsafe fn tex3d_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11Texture3dDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(rid) = obj.payload.resource_id() else {
        return;
    };
    if let Some(D3d11ResourceMeta::Texture3D { desc }) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .resources
        .get(&rid)
        .map(|r| &r.meta)
    {
        ptr::write_unaligned(p_desc, *desc);
    }
}

unsafe fn tex2d_get_desc1_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11Texture2dDesc1) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(rid) = obj.payload.resource_id() else {
        return;
    };
    if let Some(D3d11ResourceMeta::Texture2D { desc }) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .resources
        .get(&rid)
        .map(|r| &r.meta)
    {
        ptr::write_unaligned(
            p_desc,
            D3d11Texture2dDesc1 {
                width: desc.width,
                height: desc.height,
                mip_levels: desc.mip_levels,
                array_size: desc.array_size,
                format: desc.format,
                sample_desc: desc.sample_desc,
                usage: desc.usage,
                bind_flags: desc.bind_flags,
                cpu_access_flags: desc.cpu_access_flags,
                misc_flags: desc.misc_flags,
                texture_layout: 0, // D3D11_TEXTURE_LAYOUT_UNDEFINED
            },
        );
    }
}

unsafe fn dxgi_surface_get_desc_impl(
    this: *mut D3d11ComObject,
    p_desc: *mut DxgiSurfaceDesc,
) -> i32 {
    if !is_valid_mut_ptr(p_desc) {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(rid) = obj.payload.resource_id() else {
        return E_INVALIDARG;
    };
    let inner = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(D3d11ResourceMeta::Texture2D { desc }) = inner.resources.get(&rid).map(|r| &r.meta)
    {
        ptr::write_unaligned(
            p_desc,
            DxgiSurfaceDesc {
                width: desc.width,
                height: desc.height,
                format: desc.format,
                sample_desc: desc.sample_desc,
            },
        );
        return S_OK;
    }
    E_INVALIDARG
}

unsafe fn dxgi_surface_get_device_impl(
    this: *mut D3d11ComObject,
    riid: *const Guid,
    pp_device: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_device) {
        return E_POINTER;
    }
    *pp_device = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let dev = alloc_obj(D3d11Payload::Device(s));
    let hr = if is_valid_ptr(riid) {
        qi_impl(dev, riid, pp_device)
    } else {
        *pp_device = dev.cast();
        return S_OK;
    };
    release_impl(dev);
    hr
}

unsafe fn view_get_resource_impl(this: *mut D3d11ComObject, pp_res: *mut *mut c_void) {
    if !is_valid_mut_ptr(pp_res) {
        return;
    }
    *pp_res = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let s = obj.payload.state();
    let vid = obj.payload.object_id();
    let inner = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(view) = inner.views.get(&vid) else {
        return;
    };
    let rid = view.resource_id;
    let is_buf = inner
        .resources
        .get(&rid)
        .is_some_and(D3d11ResourceEntry::is_buffer);
    drop(inner);
    *pp_res = if is_buf {
        alloc_obj(D3d11Payload::Buffer {
            state: Arc::clone(s),
            id: rid,
        })
        .cast()
    } else {
        alloc_obj(D3d11Payload::Texture2D {
            state: Arc::clone(s),
            id: rid,
        })
        .cast()
    };
}

unsafe fn rtv_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11RenderTargetViewDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if let Some(D3d11ViewKind::Rtv(d)) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .views
        .get(&obj.payload.object_id())
        .map(|v| &v.kind)
    {
        ptr::write_unaligned(p_desc, *d);
    }
}

unsafe fn srv_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11ShaderResourceViewDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if let Some(D3d11ViewKind::Srv(d)) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .views
        .get(&obj.payload.object_id())
        .map(|v| &v.kind)
    {
        ptr::write_unaligned(p_desc, *d);
    }
}

unsafe fn dsv_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11DepthStencilViewDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if let Some(D3d11ViewKind::Dsv(d)) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .views
        .get(&obj.payload.object_id())
        .map(|v| &v.kind)
    {
        ptr::write_unaligned(p_desc, *d);
    }
}

unsafe fn uav_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11UnorderedAccessViewDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if let Some(D3d11ViewKind::Uav(d)) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .views
        .get(&obj.payload.object_id())
        .map(|v| &v.kind)
    {
        ptr::write_unaligned(p_desc, *d);
    }
}

unsafe fn sampler_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11SamplerDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if let Some(d) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .samplers
        .get(&obj.payload.object_id())
    {
        ptr::write_unaligned(p_desc, *d);
    }
}

unsafe fn rs_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11RasterizerDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if let Some(d) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .rasterizers
        .get(&obj.payload.object_id())
    {
        ptr::write_unaligned(p_desc, *d);
    }
}

unsafe fn blend_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11BlendDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if let Some(d) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .blends
        .get(&obj.payload.object_id())
    {
        ptr::write_unaligned(p_desc, *d);
    }
}

unsafe fn ds_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11DepthStencilDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if let Some(d) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .depth_stencils
        .get(&obj.payload.object_id())
    {
        ptr::write_unaligned(p_desc, *d);
    }
}

unsafe fn query_get_data_size_impl(this: *mut D3d11ComObject) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    let qtype = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queries
        .get(&obj.payload.object_id())
        .map(|q| q.desc.query);
    qtype.map_or(0, query_data_size)
}

unsafe fn query_get_desc_impl(this: *mut D3d11ComObject, p_desc: *mut D3d11QueryDesc) {
    if !is_valid_mut_ptr(p_desc) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if let Some(q) = obj
        .payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queries
        .get(&obj.payload.object_id())
    {
        ptr::write_unaligned(p_desc, q.desc);
    }
}

// ---- ID3D11Device / ID3D11Device1 ----

unsafe fn dev_create_buffer_impl(
    this: *mut D3d11ComObject,
    p_desc: *const D3d11BufferDesc,
    p_init: *const D3d11SubresourceData,
    pp_buf: *mut *mut c_void,
) -> i32 {
    if !pp_buf.is_null() {
        if !is_valid_mut_ptr(pp_buf) {
            return E_POINTER;
        }
        *pp_buf = ptr::null_mut();
    }
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !p_init.is_null() && !is_valid_ptr(p_init) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let desc = ptr::read_unaligned(p_desc);
    if desc.byte_width == 0 {
        return E_INVALIDARG;
    }
    if desc.byte_width > MAX_D3D11_BUFFER_BYTES {
        return E_OUTOFMEMORY;
    }
    let s = Arc::clone(obj.payload.state());
    let id = s.alloc_id();
    let is_upload = desc.usage == D3D11_USAGE_DYNAMIC
        || desc.usage == D3D11_USAGE_STAGING
        || (desc.cpu_access_flags & D3D11_CPU_ACCESS_WRITE) != 0;
    let is_readback =
        desc.usage == D3D11_USAGE_STAGING || (desc.cpu_access_flags & D3D11_CPU_ACCESS_READ) != 0;

    let Some(mut cpu_bytes) = try_alloc_zeroed(desc.byte_width as usize) else {
        return E_OUTOFMEMORY;
    };
    let mut cpu_dirty = false;
    if is_valid_ptr(p_init) {
        let init = ptr::read_unaligned(p_init);
        if is_valid_slice_range(init.p_sys_mem.cast::<u8>(), desc.byte_width as usize)
            && !init.p_sys_mem.is_null()
        {
            let src =
                std::slice::from_raw_parts(init.p_sys_mem.cast::<u8>(), desc.byte_width as usize);
            cpu_bytes.copy_from_slice(src);
            cpu_dirty = true;
        }
    }

    let entry = D3d11ResourceEntry {
        meta: D3d11ResourceMeta::Buffer { desc },
        spec: D3d12ExecResourceSpec {
            id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(desc.byte_width),
                is_upload,
                is_readback,
            },
            placed_heap: None,
        },
        cpu_bytes,
        cpu_dirty,
        gpu_dirty: false,
        readback_valid_subs: BTreeSet::new(),
        eviction_priority: 0,
        mapped_mode: None,
    };

    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .resources
        .insert(id, entry);
    s.record_call("ID3D11Device::CreateBuffer");
    if is_valid_mut_ptr(pp_buf) {
        *pp_buf = alloc_obj(D3d11Payload::Buffer { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_texture2d_impl(
    this: *mut D3d11ComObject,
    p_desc: *const D3d11Texture2dDesc,
    p_init: *const D3d11SubresourceData,
    pp_tex: *mut *mut c_void,
) -> i32 {
    if !pp_tex.is_null() {
        if !is_valid_mut_ptr(pp_tex) {
            return E_POINTER;
        }
        *pp_tex = ptr::null_mut();
    }
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !p_init.is_null() && !is_valid_ptr(p_init) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let mut desc = ptr::read_unaligned(p_desc);
    if desc.width == 0
        || desc.height == 0
        || desc.width > MAX_D3D11_TEXTURE_DIM
        || desc.height > MAX_D3D11_TEXTURE_DIM
        || desc.format > MAX_D3D11_DXGI_FORMAT
    {
        return E_INVALIDARG;
    }
    if desc.array_size == 0 {
        desc.array_size = 1;
    } else if desc.array_size > MAX_D3D11_ARRAY_SIZE {
        return E_INVALIDARG;
    }
    let max_dim = desc.width.max(desc.height).max(1);
    let max_possible_mips = 32 - max_dim.leading_zeros();
    if desc.mip_levels == 0 {
        // Direct3D 11 specifies MipLevels == 0 creates a full mipmap chain down to 1x1.
        desc.mip_levels = max_possible_mips;
    } else if desc.mip_levels > max_possible_mips || desc.mip_levels > MAX_D3D11_MIP_LEVELS {
        return E_INVALIDARG;
    }
    if desc.sample_desc.count == 0 {
        desc.sample_desc.count = 1;
    } else if !matches!(desc.sample_desc.count, 1 | 2 | 4 | 8 | 16) {
        return E_INVALIDARG;
    }

    let Some(total) = total_texture_bytes_checked(
        desc.width,
        desc.height,
        desc.mip_levels,
        desc.array_size,
        desc.format,
    ) else {
        return E_OUTOFMEMORY;
    };
    if total > MAX_D3D11_TEXTURE_BYTES {
        return E_OUTOFMEMORY;
    }
    let Some(mut cpu_bytes) = try_alloc_zeroed(total) else {
        return E_OUTOFMEMORY;
    };
    let s = Arc::clone(obj.payload.state());
    let id = s.alloc_id();
    let mut cpu_dirty = false;
    if is_valid_ptr(p_init) {
        let Some(sub_count_u32) = desc.mip_levels.checked_mul(desc.array_size) else {
            return E_INVALIDARG;
        };
        let sub_count = sub_count_u32 as usize;
        if !is_valid_slice_range(p_init, sub_count) {
            return E_INVALIDARG;
        }
        for sub in 0..sub_count {
            let init = ptr::read_unaligned(p_init.add(sub));
            if !is_valid_ptr(init.p_sys_mem) {
                continue;
            }
            let (_mip, _slice, mw, mh) = resolve_subresource_dims(
                desc.width,
                desc.height,
                desc.mip_levels,
                desc.format,
                sub as u32,
            );
            let (dst_off, dst_rp, _dp) = subresource_offset_and_pitch(
                desc.width,
                desc.height,
                desc.mip_levels,
                desc.format,
                sub as u32,
            );
            let rows = dxgi_format_row_count(desc.format, mh) as usize;
            let src_rp = if init.sys_mem_pitch == 0 {
                dst_rp as usize
            } else {
                init.sys_mem_pitch as usize
            };
            let copy_row = (dst_rp as usize).min(src_rp);
            let row_width = dxgi_format_row_bytes(desc.format, mw) as usize;
            let copy_w = copy_row.min(row_width);
            for y in 0..rows {
                let Some(s_off) = y.checked_mul(src_rp) else {
                    break;
                };
                let Some(d_off) = y
                    .checked_mul(dst_rp as usize)
                    .and_then(|v| dst_off.checked_add(v))
                else {
                    break;
                };
                if range_exceeds(d_off, copy_w, cpu_bytes.len()) {
                    break;
                }
                let s_ptr = (init.p_sys_mem as usize).checked_add(s_off);
                let Some(s_addr) = s_ptr else {
                    break;
                };
                let sp = s_addr as *const u8;
                if !is_valid_slice_range(sp, copy_w) {
                    break;
                }
                ptr::copy_nonoverlapping(sp, cpu_bytes.as_mut_ptr().add(d_off), copy_w);
            }
            cpu_dirty = true;
        }
    }

    let is_depth =
        (desc.bind_flags & D3D11_BIND_DEPTH_STENCIL) != 0 || is_depth_dxgi_format(desc.format);
    let is_rtv = (desc.bind_flags & D3D11_BIND_RENDER_TARGET) != 0;
    let kind = if desc.sample_desc.count > 1 {
        D3d12ExecResourceKind::Texture2DMsaa {
            width: desc.width,
            height: desc.height,
            mip_levels: desc.mip_levels,
            sample_count: desc.sample_desc.count,
            dxgi_format: desc.format,
            is_depth,
            is_rtv,
        }
    } else if desc.array_size > 1 {
        D3d12ExecResourceKind::Texture {
            dimension: 3,
            width: desc.width,
            height: desc.height,
            depth_or_array_size: desc.array_size,
            mip_levels: desc.mip_levels,
            sample_count: 1,
            dxgi_format: desc.format,
            is_depth,
            is_rtv,
        }
    } else {
        D3d12ExecResourceKind::Texture2D {
            width: desc.width,
            height: desc.height,
            mip_levels: desc.mip_levels,
            dxgi_format: desc.format,
            is_depth,
            is_rtv,
        }
    };

    let entry = D3d11ResourceEntry {
        meta: D3d11ResourceMeta::Texture2D { desc },
        spec: D3d12ExecResourceSpec {
            id,
            kind,
            placed_heap: None,
        },
        cpu_bytes,
        cpu_dirty,
        gpu_dirty: false,
        readback_valid_subs: BTreeSet::new(),
        eviction_priority: 0,
        mapped_mode: None,
    };
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .resources
        .insert(id, entry);
    s.record_call("ID3D11Device::CreateTexture2D");
    if is_valid_mut_ptr(pp_tex) {
        *pp_tex = alloc_obj(D3d11Payload::Texture2D { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_texture3d_impl(
    this: *mut D3d11ComObject,
    p_desc: *const D3d11Texture3dDesc,
    p_init: *const D3d11SubresourceData,
    pp_tex: *mut *mut c_void,
) -> i32 {
    if !pp_tex.is_null() {
        if !is_valid_mut_ptr(pp_tex) {
            return E_POINTER;
        }
        *pp_tex = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !p_init.is_null() && !is_valid_ptr(p_init) {
        return E_INVALIDARG;
    }
    let mut desc = ptr::read_unaligned(p_desc);
    if desc.width == 0
        || desc.height == 0
        || desc.depth == 0
        || desc.width > MAX_D3D11_TEXTURE3D_DIM
        || desc.height > MAX_D3D11_TEXTURE3D_DIM
        || desc.depth > MAX_D3D11_TEXTURE3D_DIM
        || desc.format > MAX_D3D11_DXGI_FORMAT
    {
        return E_INVALIDARG;
    }
    let max_dim = desc.width.max(desc.height).max(desc.depth);
    let max_possible_mips = 32 - max_dim.leading_zeros();
    if desc.mip_levels == 0 {
        desc.mip_levels = max_possible_mips;
    } else if desc.mip_levels > max_possible_mips || desc.mip_levels > MAX_D3D11_MIP_LEVELS {
        return E_INVALIDARG;
    }

    let mut total_bytes = 0usize;
    let mut mip_offsets = Vec::with_capacity(desc.mip_levels as usize);
    for mip in 0..desc.mip_levels {
        let mw = mip_dim(desc.width, mip);
        let mh = mip_dim(desc.height, mip);
        let md = mip_dim(desc.depth, mip);
        let rp = dxgi_format_row_bytes(desc.format, mw) as usize;
        let rows = dxgi_format_row_count(desc.format, mh) as usize;
        let Some(dp) = rp.checked_mul(rows) else {
            return E_OUTOFMEMORY;
        };
        let Some(mip_bytes) = dp.checked_mul(md as usize) else {
            return E_OUTOFMEMORY;
        };
        mip_offsets.push((total_bytes, rp, rows, dp, md as usize));
        let Some(next_total) = total_bytes.checked_add(mip_bytes) else {
            return E_OUTOFMEMORY;
        };
        total_bytes = next_total;
    }
    if total_bytes > MAX_D3D11_TEXTURE_BYTES {
        return E_OUTOFMEMORY;
    }
    let Some(mut cpu_bytes) = try_alloc_zeroed(total_bytes) else {
        return E_OUTOFMEMORY;
    };
    let s = Arc::clone(obj.payload.state());
    let id = s.alloc_id();
    let mut cpu_dirty = false;
    if is_valid_ptr(p_init) {
        if !is_valid_slice_range(p_init, mip_offsets.len()) {
            return E_INVALIDARG;
        }
        for (mip, &(dst_off, dst_rp, rows, dst_dp, md)) in mip_offsets.iter().enumerate() {
            let init = ptr::read_unaligned(p_init.add(mip));
            if !is_valid_ptr(init.p_sys_mem) {
                continue;
            }
            let src_rp = if init.sys_mem_pitch == 0 {
                dst_rp
            } else {
                init.sys_mem_pitch as usize
            };
            let src_dp = if init.sys_mem_slice_pitch == 0 {
                src_rp.saturating_mul(rows)
            } else {
                init.sys_mem_slice_pitch as usize
            };
            let copy_w = dst_rp.min(src_rp);
            for z in 0..md {
                for y in 0..rows {
                    let Some(s_off) = z
                        .checked_mul(src_dp)
                        .and_then(|v| v.checked_add(y.checked_mul(src_rp)?))
                    else {
                        break;
                    };
                    let Some(d_off) = z
                        .checked_mul(dst_dp)
                        .and_then(|v| v.checked_add(y.checked_mul(dst_rp)?))
                        .and_then(|v| dst_off.checked_add(v))
                    else {
                        break;
                    };
                    if range_exceeds(d_off, copy_w, cpu_bytes.len()) {
                        break;
                    }
                    let Some(s_addr) = (init.p_sys_mem as usize).checked_add(s_off) else {
                        break;
                    };
                    let sp = s_addr as *const u8;
                    if !is_valid_slice_range(sp, copy_w) {
                        break;
                    }
                    ptr::copy_nonoverlapping(sp, cpu_bytes.as_mut_ptr().add(d_off), copy_w);
                }
            }
            cpu_dirty = true;
        }
    }

    let is_rtv = (desc.bind_flags & D3D11_BIND_RENDER_TARGET) != 0;
    let entry = D3d11ResourceEntry {
        meta: D3d11ResourceMeta::Texture3D { desc },
        spec: D3d12ExecResourceSpec {
            id,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 4, // D3D12_RESOURCE_DIMENSION_TEXTURE3D
                width: desc.width,
                height: desc.height,
                depth_or_array_size: desc.depth,
                mip_levels: desc.mip_levels,
                sample_count: 1,
                dxgi_format: desc.format,
                is_depth: false,
                is_rtv,
            },
            placed_heap: None,
        },
        cpu_bytes,
        cpu_dirty,
        gpu_dirty: false,
        readback_valid_subs: BTreeSet::new(),
        eviction_priority: 0,
        mapped_mode: None,
    };
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .resources
        .insert(id, entry);
    s.record_call("ID3D11Device::CreateTexture3D");
    if is_valid_mut_ptr(pp_tex) {
        *pp_tex = alloc_obj(D3d11Payload::Texture3D { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_rtv_impl(
    this: *mut D3d11ComObject,
    p_res: *mut D3d11ComObject,
    p_desc: *const D3d11RenderTargetViewDesc,
    pp_rtv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_rtv) {
        *pp_rtv = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(res_obj) = valid_obj(p_res) else {
        return E_INVALIDARG;
    };
    if !same_device(obj, res_obj) {
        return E_INVALIDARG;
    }
    let Some(rid) = res_obj.payload.resource_id() else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let mut inner = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let default_fmt = inner
        .resources
        .get(&rid)
        .and_then(D3d11ResourceEntry::texture_dims)
        .map_or(DXGI_FORMAT_UNKNOWN, |(_, _, _, _, f)| f);
    let desc = if is_valid_ptr(p_desc) {
        let mut d = ptr::read_unaligned(p_desc);
        if d.format == 0 {
            d.format = default_fmt;
        }
        d
    } else {
        D3d11RenderTargetViewDesc {
            format: default_fmt,
            view_dimension: 4, // TEXTURE2D
            data: [0; 3],
        }
    };
    let vid = s.alloc_id();
    inner.views.insert(
        vid,
        D3d11ViewEntry {
            resource_id: rid,
            kind: D3d11ViewKind::Rtv(desc),
        },
    );
    drop(inner);
    if crate::d3d12_com::dxgi_format_is_srgb(desc.format) {
        let is_backbuffer = s.bridge.promote_backbuffer_srgb(rid, desc.format);
        let mut inner = s
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(res) = inner.resources.get_mut(&rid) {
            match &mut res.spec.kind {
                D3d12ExecResourceKind::Texture2D { dxgi_format, .. }
                    if is_backbuffer
                        || matches!((*dxgi_format, desc.format), (28, 29) | (87, 91)) =>
                {
                    *dxgi_format = desc.format;
                }
                D3d12ExecResourceKind::Texture2DMsaa { dxgi_format, .. }
                    if matches!((*dxgi_format, desc.format), (28, 29) | (87, 91)) =>
                {
                    *dxgi_format = desc.format;
                }
                _ => {}
            }
        }
    }
    s.record_call("ID3D11Device::CreateRenderTargetView");
    if is_valid_mut_ptr(pp_rtv) {
        *pp_rtv = alloc_obj(D3d11Payload::Rtv { state: s, id: vid }).cast();
    }
    S_OK
}

unsafe fn dev_create_srv_impl(
    this: *mut D3d11ComObject,
    p_res: *mut D3d11ComObject,
    p_desc: *const D3d11ShaderResourceViewDesc,
    pp_srv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_srv) {
        *pp_srv = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(res_obj) = valid_obj(p_res) else {
        return E_INVALIDARG;
    };
    if !same_device(obj, res_obj) {
        return E_INVALIDARG;
    }
    let Some(rid) = res_obj.payload.resource_id() else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let mut inner = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let is_tex3d = inner
        .resources
        .get(&rid)
        .is_some_and(|r| matches!(r.meta, D3d11ResourceMeta::Texture3D { .. }));
    let tex2d_misc_flags = inner.resources.get(&rid).and_then(|r| match r.meta {
        D3d11ResourceMeta::Texture2D { desc } => Some(desc.misc_flags),
        _ => None,
    });
    let tex_info = inner
        .resources
        .get(&rid)
        .and_then(D3d11ResourceEntry::texture_dims);
    let desc = if is_valid_ptr(p_desc) {
        let mut d = ptr::read_unaligned(p_desc);
        if d.format == 0 {
            d.format = tex_info.map_or(DXGI_FORMAT_UNKNOWN, |(_, _, _, _, f)| f);
        }
        d
    } else if let Some((_, _, mips, array_size, fmt)) = tex_info {
        let is_cube = tex2d_misc_flags.is_some_and(|f| (f & 0x4) != 0) && array_size >= 6;
        let view_dimension = if is_tex3d {
            8 // TEXTURE3D
        } else if is_cube {
            if array_size > 6 {
                10 // TEXTURECUBEARRAY
            } else {
                9 // TEXTURECUBE
            }
        } else if array_size > 1 {
            5 // TEXTURE2DARRAY
        } else {
            4 // TEXTURE2D
        };
        let data = match view_dimension {
            5 => [0, mips, 0, array_size],
            10 => [0, mips, 0, array_size / 6],
            _ => [0, mips, 0, 0],
        };
        D3d11ShaderResourceViewDesc {
            format: fmt,
            view_dimension,
            data,
        }
    } else {
        D3d11ShaderResourceViewDesc {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 1, // BUFFER
            data: [0; 4],
        }
    };
    let vid = s.alloc_id();
    inner.views.insert(
        vid,
        D3d11ViewEntry {
            resource_id: rid,
            kind: D3d11ViewKind::Srv(desc),
        },
    );
    drop(inner);
    s.record_call("ID3D11Device::CreateShaderResourceView");
    if is_valid_mut_ptr(pp_srv) {
        *pp_srv = alloc_obj(D3d11Payload::Srv { state: s, id: vid }).cast();
    }
    S_OK
}

unsafe fn dev_create_dsv_impl(
    this: *mut D3d11ComObject,
    p_res: *mut D3d11ComObject,
    p_desc: *const D3d11DepthStencilViewDesc,
    pp_dsv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_dsv) {
        *pp_dsv = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(res_obj) = valid_obj(p_res) else {
        return E_INVALIDARG;
    };
    if !same_device(obj, res_obj) {
        return E_INVALIDARG;
    }
    let Some(rid) = res_obj.payload.resource_id() else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let mut inner = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let default_fmt = inner
        .resources
        .get(&rid)
        .and_then(D3d11ResourceEntry::texture_dims)
        .map_or(DXGI_FORMAT_UNKNOWN, |(_, _, _, _, f)| {
            resolve_depth_format_for_dsv(f)
        });
    let desc = if is_valid_ptr(p_desc) {
        let mut d = ptr::read_unaligned(p_desc);
        if d.format == 0 {
            d.format = default_fmt;
        }
        d
    } else {
        D3d11DepthStencilViewDesc {
            format: default_fmt,
            view_dimension: 3, // TEXTURE2D
            flags: 0,
            data: [0; 3],
        }
    };
    let vid = s.alloc_id();
    inner.views.insert(
        vid,
        D3d11ViewEntry {
            resource_id: rid,
            kind: D3d11ViewKind::Dsv(desc),
        },
    );
    drop(inner);
    s.record_call("ID3D11Device::CreateDepthStencilView");
    if is_valid_mut_ptr(pp_dsv) {
        *pp_dsv = alloc_obj(D3d11Payload::Dsv { state: s, id: vid }).cast();
    }
    S_OK
}

unsafe fn dev_create_uav_impl(
    this: *mut D3d11ComObject,
    p_res: *mut D3d11ComObject,
    p_desc: *const D3d11UnorderedAccessViewDesc,
    pp_uav: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_uav) {
        *pp_uav = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(res_obj) = valid_obj(p_res) else {
        return E_INVALIDARG;
    };
    if !same_device(obj, res_obj) {
        return E_INVALIDARG;
    }
    let Some(rid) = res_obj.payload.resource_id() else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let mut inner = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tex_info = inner
        .resources
        .get(&rid)
        .and_then(D3d11ResourceEntry::texture_dims);
    let desc = if is_valid_ptr(p_desc) {
        let mut d = ptr::read_unaligned(p_desc);
        if d.format == 0 {
            d.format = tex_info.map_or(DXGI_FORMAT_UNKNOWN, |(_, _, _, _, f)| f);
        }
        d
    } else if let Some((_, _, _, _, fmt)) = tex_info {
        D3d11UnorderedAccessViewDesc {
            format: fmt,
            view_dimension: 4, // TEXTURE2D
            data: [0; 3],
        }
    } else {
        D3d11UnorderedAccessViewDesc {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 1, // BUFFER
            data: [0; 3],
        }
    };
    let vid = s.alloc_id();
    inner.views.insert(
        vid,
        D3d11ViewEntry {
            resource_id: rid,
            kind: D3d11ViewKind::Uav(desc),
        },
    );
    drop(inner);
    s.record_call("ID3D11Device::CreateUnorderedAccessView");
    if is_valid_mut_ptr(pp_uav) {
        *pp_uav = alloc_obj(D3d11Payload::Uav { state: s, id: vid }).cast();
    }
    S_OK
}

unsafe fn dev_create_input_layout_impl(
    this: *mut D3d11ComObject,
    p_elems: *const D3d11InputElementDesc,
    num_elems: u32,
    _p_bytecode: *const c_void,
    _bytecode_len: usize,
    pp_layout: *mut *mut c_void,
) -> i32 {
    if !pp_layout.is_null() {
        if !is_valid_mut_ptr(pp_layout) {
            return E_POINTER;
        }
        *pp_layout = ptr::null_mut();
    }
    if num_elems > MAX_D3D11_INPUT_ELEMENTS {
        return E_INVALIDARG;
    }
    if num_elems > 0 && !is_valid_slice_range(p_elems, num_elems as usize) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let mut elements = Vec::with_capacity(num_elems as usize);
    let mut slot_offsets = [0u32; 32];
    for i in 0..num_elems as usize {
        let e = ptr::read_unaligned(p_elems.add(i));
        let semantic_name = read_cstr_bounded(e.semantic_name, MAX_D3D11_SEMANTIC_BYTES);
        let slot = (e.input_slot as usize).min(31);
        let aligned_offset = if e.aligned_byte_offset == D3D11_APPEND_ALIGNED_ELEMENT {
            slot_offsets[slot]
        } else {
            e.aligned_byte_offset
        };
        let elem_size = input_element_byte_size(e.format);
        slot_offsets[slot] = aligned_offset.saturating_add(elem_size);
        elements.push(D3d12ExecInputElement {
            semantic_name,
            semantic_index: e.semantic_index,
            dxgi_format: e.format,
            input_slot: e.input_slot,
            aligned_byte_offset: aligned_offset,
            input_slot_class: e.input_slot_class,
            instance_data_step_rate: e.instance_data_step_rate,
        });
    }
    let s = Arc::clone(obj.payload.state());
    let id = s.alloc_id();
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .input_layouts
        .insert(id, D3d11InputLayoutEntry { elements });
    s.record_call("ID3D11Device::CreateInputLayout");
    if is_valid_mut_ptr(pp_layout) {
        *pp_layout = alloc_obj(D3d11Payload::InputLayout { state: s, id }).cast();
    }
    S_OK
}

fn input_element_byte_size(dxgi_format: u32) -> u32 {
    match dxgi_format {
        1..=4 => 16,           // R32G32B32A32
        6..=8 => 12,           // R32G32B32
        9..=14 | 16..=18 => 8, // R16G16B16A16 / R32G32
        _ => 4,                // R8G8B8A8 / R32 / R16G16 / B8G8R8A8
    }
}

fn binding_kind_code(kind: DxbcBindingKind) -> u32 {
    match kind {
        DxbcBindingKind::ConstantBuffer => 0,
        DxbcBindingKind::TextureSrv => 1,
        DxbcBindingKind::StructuredSrv => 2,
        DxbcBindingKind::Sampler => 3,
        DxbcBindingKind::StructuredUav => 4,
        DxbcBindingKind::BindlessTextureArray => 5,
        DxbcBindingKind::BindlessStorageBufferArray => 6,
        DxbcBindingKind::BindlessSamplerArray => 7,
        DxbcBindingKind::TextureSrvArray => 8,
        DxbcBindingKind::UavCounter => 9,
        DxbcBindingKind::StorageImage => 10,
        DxbcBindingKind::AccelerationStructure => 11,
        DxbcBindingKind::TexelBufferSrv => 12,
        DxbcBindingKind::TexelBufferUav => 13,
    }
}

unsafe fn compile_stage_shader(
    state: &D3d11DeviceState,
    p_bytecode: *const c_void,
    bytecode_len: usize,
    tag: &str,
    binding_offset: u32,
) -> Result<(u64, D3d11ShaderEntry), i32> {
    if !(4..=MAX_D3D11_BYTECODE_BYTES).contains(&bytecode_len)
        || !is_valid_slice_range(p_bytecode.cast::<u8>(), bytecode_len)
    {
        return Err(E_INVALIDARG);
    }
    let bytes = std::slice::from_raw_parts(p_bytecode.cast::<u8>(), bytecode_len);
    let id = state.alloc_id();
    let compiled = state
        .bridge
        .compile_d3d11_shader(bytes, &format!("d3d11_{tag}_{id}"))
        .map_err(|err| {
            if std::env::var_os("AL_TRACE_D3D11").is_some() {
                eprintln!(
                    "[d3d11] compile_d3d11_shader failed tag={tag} id={id} len={bytecode_len}: {err}"
                );
            }
            E_INVALIDARG
        })?;
    let shifted_ps_words = if binding_offset != 0 {
        let mut words = compiled.spirv.words.clone();
        al_shader::shift_spirv_bindings(&mut words, binding_offset);
        Some(Arc::new(words))
    } else {
        None
    };
    let bindings = compiled
        .bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding.saturating_add(binding_offset),
        })
        .collect();
    Ok((
        id,
        D3d11ShaderEntry {
            compiled: Arc::new(compiled),
            shifted_ps_words,
            shifted_ps_dual_src_words: None,
            raw_bytecode: if binding_offset == PS_SPIRV_BINDING_OFFSET {
                Some(Arc::from(bytes))
            } else {
                None
            },
            bindings,
        },
    ))
}

unsafe fn dev_create_vs_impl(
    this: *mut D3d11ComObject,
    p_bytecode: *const c_void,
    bytecode_len: usize,
    _p_linkage: *mut c_void,
    pp_vs: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_vs) {
        *pp_vs = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let (id, entry) = match compile_stage_shader(&s, p_bytecode, bytecode_len, "vs", 0) {
        Ok(v) => v,
        Err(hr) => return hr,
    };
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .vs_shaders
        .insert(id, entry);
    s.record_call("ID3D11Device::CreateVertexShader");
    if is_valid_mut_ptr(pp_vs) {
        *pp_vs = alloc_obj(D3d11Payload::VertexShader { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_gs_impl(
    this: *mut D3d11ComObject,
    p_bytecode: *const c_void,
    bytecode_len: usize,
    _p_linkage: *mut c_void,
    pp_gs: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_gs) {
        *pp_gs = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let (id, entry) =
        match compile_stage_shader(&s, p_bytecode, bytecode_len, "gs", GS_SPIRV_BINDING_OFFSET) {
            Ok(v) => v,
            Err(hr) => return hr,
        };
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .gs_shaders
        .insert(id, entry);
    s.record_call("ID3D11Device::CreateGeometryShader");
    if is_valid_mut_ptr(pp_gs) {
        *pp_gs = alloc_obj(D3d11Payload::GeometryShader { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_hs_impl(
    this: *mut D3d11ComObject,
    p_bytecode: *const c_void,
    bytecode_len: usize,
    _p_linkage: *mut c_void,
    pp_hs: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_hs) {
        *pp_hs = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let (id, entry) =
        match compile_stage_shader(&s, p_bytecode, bytecode_len, "hs", HS_SPIRV_BINDING_OFFSET) {
            Ok(v) => v,
            Err(hr) => return hr,
        };
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .hs_shaders
        .insert(id, entry);
    s.record_call("ID3D11Device::CreateHullShader");
    if is_valid_mut_ptr(pp_hs) {
        *pp_hs = alloc_obj(D3d11Payload::HullShader { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_domain_shader_impl(
    this: *mut D3d11ComObject,
    p_bytecode: *const c_void,
    bytecode_len: usize,
    _p_linkage: *mut c_void,
    pp_ds: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_ds) {
        *pp_ds = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let (id, entry) =
        match compile_stage_shader(&s, p_bytecode, bytecode_len, "ds", DS_SPIRV_BINDING_OFFSET) {
            Ok(v) => v,
            Err(hr) => return hr,
        };
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .ds_shaders
        .insert(id, entry);
    s.record_call("ID3D11Device::CreateDomainShader");
    if is_valid_mut_ptr(pp_ds) {
        *pp_ds = alloc_obj(D3d11Payload::DomainShader { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_ps_impl(
    this: *mut D3d11ComObject,
    p_bytecode: *const c_void,
    bytecode_len: usize,
    _p_linkage: *mut c_void,
    pp_ps: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_ps) {
        *pp_ps = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let (id, entry) =
        match compile_stage_shader(&s, p_bytecode, bytecode_len, "ps", PS_SPIRV_BINDING_OFFSET) {
            Ok(v) => v,
            Err(hr) => return hr,
        };
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .ps_shaders
        .insert(id, entry);
    s.record_call("ID3D11Device::CreatePixelShader");
    if is_valid_mut_ptr(pp_ps) {
        *pp_ps = alloc_obj(D3d11Payload::PixelShader { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_cs_impl(
    this: *mut D3d11ComObject,
    p_bytecode: *const c_void,
    bytecode_len: usize,
    _p_linkage: *mut c_void,
    pp_cs: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_cs) {
        *pp_cs = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let (id, entry) = match compile_stage_shader(&s, p_bytecode, bytecode_len, "cs", 0) {
        Ok(v) => v,
        Err(hr) => return hr,
    };
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .cs_shaders
        .insert(id, entry);
    s.record_call("ID3D11Device::CreateComputeShader");
    if is_valid_mut_ptr(pp_cs) {
        *pp_cs = alloc_obj(D3d11Payload::ComputeShader { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_blend_impl(
    this: *mut D3d11ComObject,
    p_desc: *const D3d11BlendDesc,
    pp_state: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_state) {
        *pp_state = ptr::null_mut();
    }
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let id = s.alloc_id();
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .blends
        .insert(id, ptr::read_unaligned(p_desc));
    s.record_call("ID3D11Device::CreateBlendState");
    if is_valid_mut_ptr(pp_state) {
        *pp_state = alloc_obj(D3d11Payload::BlendState { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_ds_impl(
    this: *mut D3d11ComObject,
    p_desc: *const D3d11DepthStencilDesc,
    pp_state: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_state) {
        *pp_state = ptr::null_mut();
    }
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let id = s.alloc_id();
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .depth_stencils
        .insert(id, ptr::read_unaligned(p_desc));
    s.record_call("ID3D11Device::CreateDepthStencilState");
    if is_valid_mut_ptr(pp_state) {
        *pp_state = alloc_obj(D3d11Payload::DepthStencilState { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_rs_impl(
    this: *mut D3d11ComObject,
    p_desc: *const D3d11RasterizerDesc,
    pp_state: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_state) {
        *pp_state = ptr::null_mut();
    }
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let id = s.alloc_id();
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .rasterizers
        .insert(id, ptr::read_unaligned(p_desc));
    s.record_call("ID3D11Device::CreateRasterizerState");
    if is_valid_mut_ptr(pp_state) {
        *pp_state = alloc_obj(D3d11Payload::RasterizerState { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_sampler_impl(
    this: *mut D3d11ComObject,
    p_desc: *const D3d11SamplerDesc,
    pp_state: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_state) {
        *pp_state = ptr::null_mut();
    }
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let id = s.alloc_id();
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .samplers
        .insert(id, ptr::read_unaligned(p_desc));
    s.record_call("ID3D11Device::CreateSamplerState");
    if is_valid_mut_ptr(pp_state) {
        *pp_state = alloc_obj(D3d11Payload::SamplerState { state: s, id }).cast();
    }
    S_OK
}

unsafe fn dev_create_query_impl(
    this: *mut D3d11ComObject,
    p_desc: *const D3d11QueryDesc,
    pp_query: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_query) {
        *pp_query = ptr::null_mut();
    }
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let desc = ptr::read_unaligned(p_desc);
    if query_data_size(desc.query) == 0 || (desc.misc_flags & !D3D11_QUERY_MISC_PREDICATEHINT) != 0
    {
        return E_INVALIDARG;
    }
    if !is_valid_mut_ptr(pp_query) {
        return S_FALSE;
    }
    let s = Arc::clone(obj.payload.state());
    let id = s.alloc_id();
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queries
        .insert(
            id,
            D3d11QueryEntry {
                desc,
                is_predicate: false,
                begun: false,
                ended: false,
                query_heap_id: 0,
                result_buf_id: 0,
                heap_created: false,
                last_result: 0,
                has_gpu_result: false,
                timestamp_value: 0,
                stats_start: D3d11QueryDataPipelineStatistics::default(),
                stats_result: D3d11QueryDataPipelineStatistics::default(),
                disjoint_result: D3d11QueryDataTimestampDisjoint {
                    frequency: D3D11_TIMESTAMP_FREQUENCY_HZ,
                    disjoint: 0,
                },
            },
        );
    s.record_call("ID3D11Device::CreateQuery");
    *pp_query = alloc_obj(D3d11Payload::Query {
        state: s,
        id,
        is_predicate: false,
    })
    .cast();
    S_OK
}

unsafe fn dev_create_predicate_impl(
    this: *mut D3d11ComObject,
    p_desc: *const D3d11QueryDesc,
    pp_predicate: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_predicate) {
        *pp_predicate = ptr::null_mut();
    }
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let desc = ptr::read_unaligned(p_desc);
    if !is_predicate_query_type(desc.query)
        || (desc.misc_flags & !D3D11_QUERY_MISC_PREDICATEHINT) != 0
    {
        return E_INVALIDARG;
    }
    if !is_valid_mut_ptr(pp_predicate) {
        return S_FALSE;
    }
    let s = Arc::clone(obj.payload.state());
    let id = s.alloc_id();
    s.inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queries
        .insert(
            id,
            D3d11QueryEntry {
                desc,
                is_predicate: true,
                begun: false,
                ended: false,
                query_heap_id: 0,
                result_buf_id: 0,
                heap_created: false,
                last_result: 0,
                has_gpu_result: false,
                timestamp_value: 0,
                stats_start: D3d11QueryDataPipelineStatistics::default(),
                stats_result: D3d11QueryDataPipelineStatistics::default(),
                disjoint_result: D3d11QueryDataTimestampDisjoint {
                    frequency: D3D11_TIMESTAMP_FREQUENCY_HZ,
                    disjoint: 0,
                },
            },
        );
    s.record_call("ID3D11Device::CreatePredicate");
    *pp_predicate = alloc_obj(D3d11Payload::Query {
        state: s,
        id,
        is_predicate: true,
    })
    .cast();
    S_OK
}

unsafe fn dev_check_format_support_impl(
    _this: *mut D3d11ComObject,
    format: u32,
    p_support: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(p_support) {
        return E_INVALIDARG;
    }
    if format == DXGI_FORMAT_UNKNOWN {
        *p_support = 0;
        return E_INVALIDARG;
    }
    // Advertise standard buffer, 2D/3D/cube texture, sampling, RTV/blend/DSV, MSAA, and UAV flags.
    let mut flags = 0x0000_0001 // D3D11_FORMAT_SUPPORT_BUFFER
        | 0x0000_0002 // D3D11_FORMAT_SUPPORT_IA_VERTEX_BUFFER
        | 0x0000_0004 // D3D11_FORMAT_SUPPORT_IA_INDEX_BUFFER
        | 0x0000_0020 // D3D11_FORMAT_SUPPORT_TEXTURE2D
        | 0x0000_0040 // D3D11_FORMAT_SUPPORT_TEXTURE3D
        | 0x0000_0080 // D3D11_FORMAT_SUPPORT_TEXTURECUBE
        | 0x0000_0100 // D3D11_FORMAT_SUPPORT_SHADER_LOAD
        | 0x0000_0200 // D3D11_FORMAT_SUPPORT_SHADER_SAMPLE
        | 0x0000_0400 // D3D11_FORMAT_SUPPORT_SHADER_SAMPLE_COMPARISON
        | 0x0000_1000 // D3D11_FORMAT_SUPPORT_MIP
        | 0x0000_4000 // D3D11_FORMAT_SUPPORT_RENDER_TARGET
        | 0x0000_8000 // D3D11_FORMAT_SUPPORT_BLENDABLE
        | 0x0004_0000 // D3D11_FORMAT_SUPPORT_MULTISAMPLE_RESOLVE
        | 0x0008_0000 // D3D11_FORMAT_SUPPORT_DISPLAY
        | 0x0020_0000 // D3D11_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET
        | 0x0040_0000; // D3D11_FORMAT_SUPPORT_MULTISAMPLE_LOAD
    if is_depth_dxgi_format(format) {
        flags |= 0x0001_0000; // D3D11_FORMAT_SUPPORT_DEPTH_STENCIL
    } else {
        flags |= 0x0200_0000; // D3D11_FORMAT_SUPPORT_TYPED_UNORDERED_ACCESS_VIEW
    }
    *p_support = flags;
    S_OK
}

unsafe fn dev_check_msaa_impl(
    _this: *mut D3d11ComObject,
    _format: u32,
    sample_count: u32,
    p_num_quality: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(p_num_quality) {
        return E_INVALIDARG;
    }
    *p_num_quality = match sample_count {
        1 | 2 | 4 | 8 => 1,
        _ => 0,
    };
    S_OK
}

unsafe fn dev_check_feature_support_impl(
    _this: *mut D3d11ComObject,
    feature: u32,
    p_data: *mut c_void,
    data_size: u32,
) -> i32 {
    if !is_valid_mut_ptr(p_data) || data_size == 0 {
        return E_INVALIDARG;
    }
    ptr::write_bytes(p_data.cast::<u8>(), 0, data_size as usize);
    // D3D11_FEATURE_THREADING (0): DriverConcurrentCreates = 1, DriverCommandLists = 1
    if feature == 0 && data_size >= 8 {
        ptr::write_unaligned(p_data.cast::<u32>(), 1);
        ptr::write_unaligned(p_data.cast::<u32>().add(1), 1);
    }
    // D3D11_FEATURE_D3D10_X_HARDWARE_OPTIONS (4):
    // ComputeShaders_Plus_RawAndStructuredBuffers_Via_Shader_4_x = TRUE (1)
    if feature == 4 && data_size >= 4 {
        ptr::write_unaligned(p_data.cast::<u32>(), 1);
    }
    S_OK
}

unsafe fn dev_get_feature_level_impl(this: *mut D3d11ComObject) -> u32 {
    valid_obj(this).map_or(D3D_FEATURE_LEVEL_11_0, |o| o.payload.state().feature_level)
}

unsafe fn dev_get_creation_flags_impl(this: *mut D3d11ComObject) -> u32 {
    valid_obj(this).map_or(0, |o| o.payload.state().creation_flags)
}

unsafe fn dev_get_removed_reason_impl(_this: *mut D3d11ComObject) -> i32 {
    S_OK
}

unsafe fn dev_get_imm_ctx_impl(this: *mut D3d11ComObject, pp_ctx: *mut *mut c_void) {
    if !is_valid_mut_ptr(pp_ctx) {
        return;
    }
    let Some(obj) = valid_obj(this) else {
        *pp_ctx = ptr::null_mut();
        return;
    };
    *pp_ctx = alloc_obj(D3d11Payload::DeviceContext(Arc::clone(obj.payload.state()))).cast();
}

unsafe fn dev_create_deferred_ctx_impl(
    this: *mut D3d11ComObject,
    context_flags: u32,
    pp_deferred_ctx: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_deferred_ctx) {
        return E_INVALIDARG;
    }
    *pp_deferred_ctx = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let s = Arc::clone(obj.payload.state());
    let deferred = Arc::new(DeferredContextData {
        flags: context_flags,
        inner: Mutex::new(DeferredContextInner {
            ctx: ImmediateContextState {
                sample_mask: u32::MAX,
                blend_factor: [1.0, 1.0, 1.0, 1.0],
                topology: 4,
                ..ImmediateContextState::default()
            },
            ..DeferredContextInner::default()
        }),
    });
    *pp_deferred_ctx = alloc_obj(D3d11Payload::DeferredDeviceContext { state: s, deferred }).cast();
    obj.payload
        .state()
        .record_call("ID3D11Device::CreateDeferredContext");
    S_OK
}

unsafe fn dev_set_exception_mode_impl(this: *mut D3d11ComObject, flags: u32) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    obj.payload
        .state()
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .exception_mode = flags;
    S_OK
}

unsafe fn dev_get_exception_mode_impl(this: *mut D3d11ComObject) -> u32 {
    valid_obj(this).map_or(0, |o| {
        o.payload
            .state()
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .exception_mode
    })
}

unsafe fn dev_create_blend1_impl(
    this: *mut D3d11ComObject,
    p_desc1: *const u8,
    pp_state: *mut *mut c_void,
) -> i32 {
    if !is_valid_ptr(p_desc1) {
        return E_INVALIDARG;
    }
    // Convert D3D11_BLEND_DESC1 -> D3D11_BLEND_DESC (first 2 BOOLs + 8 RT entries dropping logicOp).
    let mut d = D3d11BlendDesc {
        alpha_to_coverage_enable: ptr::read_unaligned(p_desc1.cast::<i32>()),
        independent_blend_enable: ptr::read_unaligned(p_desc1.add(4).cast::<i32>()),
        render_target: [D3d11RenderTargetBlendDesc::default(); 8],
    };
    for (i, rt) in d.render_target.iter_mut().enumerate() {
        let base = p_desc1.add(8 + i * 40);
        *rt = D3d11RenderTargetBlendDesc {
            blend_enable: ptr::read_unaligned(base.cast::<i32>()),
            src_blend: ptr::read_unaligned(base.add(8).cast::<u32>()),
            dest_blend: ptr::read_unaligned(base.add(12).cast::<u32>()),
            blend_op: ptr::read_unaligned(base.add(16).cast::<u32>()),
            src_blend_alpha: ptr::read_unaligned(base.add(20).cast::<u32>()),
            dest_blend_alpha: ptr::read_unaligned(base.add(24).cast::<u32>()),
            blend_op_alpha: ptr::read_unaligned(base.add(28).cast::<u32>()),
            render_target_write_mask: *base.add(36),
        };
    }
    dev_create_blend_impl(this, &d, pp_state)
}

unsafe fn dev_create_rs1_impl(
    this: *mut D3d11ComObject,
    p_desc1: *const D3d11RasterizerDesc,
    pp_state: *mut *mut c_void,
) -> i32 {
    // Prefix of D3D11_RASTERIZER_DESC1 matches D3D11_RASTERIZER_DESC identically.
    dev_create_rs_impl(this, p_desc1, pp_state)
}

// ---- ID3D11DeviceContext / ID3D11DeviceContext1 ----

#[allow(clippy::too_many_arguments)]
fn with_ctx_state_mut<R>(
    obj: &D3d11ComObject,
    f: impl FnOnce(&mut ImmediateContextState) -> R,
) -> Option<R> {
    match &obj.payload {
        D3d11Payload::DeviceContext(s) => {
            let mut inner = s
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Some(f(&mut inner.ctx))
        }
        D3d11Payload::DeferredDeviceContext { deferred, .. } => {
            let mut d = deferred
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Some(f(&mut d.ctx))
        }
        _ => None,
    }
}

fn mark_res_gpu_dirty(
    resources: &mut BTreeMap<u64, D3d11ResourceEntry>,
    dirty_gpu_res_ids: Option<&mut BTreeSet<u64>>,
    res_id: u64,
) {
    if let Some(set) = dirty_gpu_res_ids {
        set.insert(res_id);
    } else if let Some(res) = resources.get_mut(&res_id) {
        res.mark_gpu_dirty_all();
    }
}

fn srv_subresource_range(
    desc: &D3d11ShaderResourceViewDesc,
    tex_desc: Option<&D3d11Texture2dDesc>,
) -> (u32, u32, u32, u32) {
    let total_mips = tex_desc.map_or(1, |d| d.mip_levels.max(1));
    let total_slices = tex_desc.map_or(1, |d| d.array_size.max(1));
    match desc.view_dimension {
        // D3D11_SRV_DIMENSION_TEXTURE2D (4)
        4 => {
            let first_mip = desc.data[0].min(total_mips.saturating_sub(1));
            let rem = total_mips.saturating_sub(first_mip).max(1);
            let mips = if desc.data[1] == 0 || desc.data[1] == u32::MAX {
                rem
            } else {
                desc.data[1].min(rem)
            };
            (first_mip, mips, 0, 1)
        }
        // D3D11_SRV_DIMENSION_TEXTURE2DARRAY (5)
        5 => {
            let first_mip = desc.data[0].min(total_mips.saturating_sub(1));
            let rem_m = total_mips.saturating_sub(first_mip).max(1);
            let mips = if desc.data[1] == 0 || desc.data[1] == u32::MAX {
                rem_m
            } else {
                desc.data[1].min(rem_m)
            };
            let first_slice = desc.data[2].min(total_slices.saturating_sub(1));
            let rem_s = total_slices.saturating_sub(first_slice).max(1);
            let slices = if desc.data[3] == 0 || desc.data[3] == u32::MAX {
                rem_s
            } else {
                desc.data[3].min(rem_s)
            };
            (first_mip, mips, first_slice, slices)
        }
        // D3D11_SRV_DIMENSION_TEXTURE3D (8)
        8 => {
            let first_mip = desc.data[0].min(total_mips.saturating_sub(1));
            let rem = total_mips.saturating_sub(first_mip).max(1);
            let mips = if desc.data[1] == 0 || desc.data[1] == u32::MAX {
                rem
            } else {
                desc.data[1].min(rem)
            };
            (first_mip, mips, 0, 1)
        }
        // D3D11_SRV_DIMENSION_TEXTURECUBE (9)
        9 => {
            let first_mip = desc.data[0].min(total_mips.saturating_sub(1));
            let rem = total_mips.saturating_sub(first_mip).max(1);
            let mips = if desc.data[1] == 0 || desc.data[1] == u32::MAX {
                rem
            } else {
                desc.data[1].min(rem)
            };
            (first_mip, mips, 0, total_slices.min(6))
        }
        // D3D11_SRV_DIMENSION_TEXTURECUBEARRAY (10)
        10 => {
            let first_mip = desc.data[0].min(total_mips.saturating_sub(1));
            let rem_m = total_mips.saturating_sub(first_mip).max(1);
            let mips = if desc.data[1] == 0 || desc.data[1] == u32::MAX {
                rem_m
            } else {
                desc.data[1].min(rem_m)
            };
            let first_slice = desc.data[2].min(total_slices.saturating_sub(1));
            let rem_s = total_slices.saturating_sub(first_slice).max(6);
            let slices = if desc.data[3] == 0 || desc.data[3] == u32::MAX {
                rem_s
            } else {
                desc.data[3].saturating_mul(6).min(rem_s).max(6)
            };
            (first_mip, mips, first_slice, slices)
        }
        _ => (0, total_mips, 0, 1),
    }
}

fn rtv_render_target(resource_id: u64, desc: &D3d11RenderTargetViewDesc) -> D3d12ExecRenderTarget {
    match desc.view_dimension {
        // D3D11_RTV_DIMENSION_TEXTURE2D (4)
        4 => D3d12ExecRenderTarget {
            resource_id,
            mip_slice: desc.data[0],
            first_array_slice: 0,
            array_size: 1,
        },
        // D3D11_RTV_DIMENSION_TEXTURE2DARRAY (5)
        5 => D3d12ExecRenderTarget {
            resource_id,
            mip_slice: desc.data[0],
            first_array_slice: desc.data[1],
            array_size: desc.data[2].max(1),
        },
        _ => D3d12ExecRenderTarget::mip(resource_id, 0),
    }
}

fn dsv_render_target(resource_id: u64, desc: &D3d11DepthStencilViewDesc) -> D3d12ExecRenderTarget {
    match desc.view_dimension {
        // D3D11_DSV_DIMENSION_TEXTURE2D (3)
        3 => D3d12ExecRenderTarget {
            resource_id,
            mip_slice: desc.data[0],
            first_array_slice: 0,
            array_size: 1,
        },
        // D3D11_DSV_DIMENSION_TEXTURE2DARRAY (4)
        4 => D3d12ExecRenderTarget {
            resource_id,
            mip_slice: desc.data[0],
            first_array_slice: desc.data[1],
            array_size: desc.data[2].max(1),
        },
        _ => D3d12ExecRenderTarget::mip(resource_id, 0),
    }
}

fn buffer_view_byte_range(
    res: Option<&D3d11ResourceEntry>,
    view_kind: &D3d11ViewKind,
) -> (u64, u64) {
    let Some(D3d11ResourceMeta::Buffer { desc: buf_desc }) = res.map(|r| &r.meta) else {
        return (0, 0);
    };
    let (first, count, raw, fmt) = match view_kind {
        D3d11ViewKind::Srv(d) => match d.view_dimension {
            1 => (d.data[0], d.data[1], false, d.format),
            11 => (d.data[0], d.data[1], (d.data[2] & 1) != 0, d.format),
            _ => (0, 0, false, d.format),
        },
        D3d11ViewKind::Uav(d) => match d.view_dimension {
            1 => (d.data[0], d.data[1], (d.data[2] & 1) != 0, d.format),
            _ => (0, 0, false, d.format),
        },
        _ => (0, 0, false, 0),
    };
    let elem_stride = if raw {
        4u32
    } else if buf_desc.structure_byte_stride > 0 {
        buf_desc.structure_byte_stride
    } else {
        dxgi_format_byte_size(fmt).max(1)
    };
    let buf_size = u64::from(buf_desc.byte_width);
    let offset = u64::from(first)
        .saturating_mul(u64::from(elem_stride))
        .min(buf_size);
    let remaining = buf_size.saturating_sub(offset);
    let size = if count > 0 {
        u64::from(count)
            .saturating_mul(u64::from(elem_stride))
            .min(remaining)
    } else {
        remaining
    };
    (offset, size)
}

#[allow(clippy::too_many_arguments)]
fn collect_bound_slots_for_stage(
    resources: &mut BTreeMap<u64, D3d11ResourceEntry>,
    views: &BTreeMap<u64, D3d11ViewEntry>,
    sampler_descs: &BTreeMap<u64, D3d11SamplerDesc>,
    pending: &mut PendingBatch,
    mut dirty_gpu_res_ids: Option<&mut BTreeSet<u64>>,
    bindings: &[D3d12ExecShaderBindingSpec],
    stage_bits: u32,
    cbvs: &[Option<BoundBufferSlot>; 14],
    srvs: &[Option<u64>; 128],
    samplers: &[Option<u64>; 16],
    uavs: Option<&[Option<u64>; 64]>,
    out: &mut Vec<D3d12ExecBoundSlot>,
) {
    for b in bindings {
        let reg = b.register as usize;
        match b.kind {
            0 => {
                // CBV
                if let Some(slot) = cbvs.get(reg).copied().flatten() {
                    pending.referenced_res_ids.insert(slot.res_id);
                    let buf_size = resources
                        .get(&slot.res_id)
                        .and_then(D3d11ResourceEntry::buffer_byte_width)
                        .unwrap_or(0) as u64;
                    let offset = u64::from(slot.first_constant) * 16;
                    let size = if slot.num_constants > 0 {
                        (u64::from(slot.num_constants) * 16).min(buf_size.saturating_sub(offset))
                    } else {
                        buf_size.saturating_sub(offset)
                    };
                    out.push(D3d12ExecBoundSlot {
                        spirv_binding: b.spirv_binding,
                        kind: 0,
                        stages: stage_bits,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: slot.res_id,
                            offset,
                            size,
                        },
                    });
                }
            }
            1 | 2 | 12 => {
                // SRV
                if let Some(vid) = srvs.get(reg).copied().flatten() {
                    if let Some(view) = views.get(&vid).cloned() {
                        pending.referenced_res_ids.insert(view.resource_id);
                        if b.kind == 1 {
                            let tex_desc =
                                resources.get(&view.resource_id).and_then(|r| match r.meta {
                                    D3d11ResourceMeta::Texture2D { desc } => Some(desc),
                                    _ => None,
                                });
                            let (fmt, most_detailed_mip, mips, first_slice, array_size, view_dim) =
                                match view.kind {
                                    D3d11ViewKind::Srv(d) => {
                                        let (fm, mc, fs, sc) =
                                            srv_subresource_range(&d, tex_desc.as_ref());
                                        let vd = match d.view_dimension {
                                            5 => 5,
                                            8 => 8,
                                            9 => 9,
                                            10 => 10,
                                            _ => 4,
                                        };
                                        (d.format, fm, mc, fs, sc, vd)
                                    }
                                    _ => (0, 0, 1, 0, 1, 4),
                                };
                            out.push(D3d12ExecBoundSlot {
                                spirv_binding: b.spirv_binding,
                                kind: 1,
                                stages: stage_bits,
                                payload: D3d12ExecResolvedBinding::TextureSrv {
                                    resource_id: view.resource_id,
                                    most_detailed_mip,
                                    mip_levels: mips,
                                    dxgi_format: fmt,
                                    view_dimension: view_dim,
                                    shader_4_component_mapping: 0x1688,
                                    first_array_slice: first_slice,
                                    array_size,
                                },
                            });
                        } else if b.kind == 2 {
                            let (offset, size) = buffer_view_byte_range(
                                resources.get(&view.resource_id),
                                &view.kind,
                            );
                            out.push(D3d12ExecBoundSlot {
                                spirv_binding: b.spirv_binding,
                                kind: 2,
                                stages: stage_bits,
                                payload: D3d12ExecResolvedBinding::StorageBuffer {
                                    resource_id: view.resource_id,
                                    offset,
                                    size,
                                },
                            });
                        } else {
                            let fmt = match view.kind {
                                D3d11ViewKind::Srv(d) => d.format,
                                _ => 0,
                            };
                            let (offset, size) = buffer_view_byte_range(
                                resources.get(&view.resource_id),
                                &view.kind,
                            );
                            out.push(D3d12ExecBoundSlot {
                                spirv_binding: b.spirv_binding,
                                kind: 12,
                                stages: stage_bits,
                                payload: D3d12ExecResolvedBinding::TexelBuffer {
                                    resource_id: view.resource_id,
                                    dxgi_format: fmt,
                                    offset,
                                    size,
                                },
                            });
                        }
                    }
                }
            }
            3 => {
                // Sampler
                let sd = samplers
                    .get(reg)
                    .copied()
                    .flatten()
                    .and_then(|sid| sampler_descs.get(&sid).copied())
                    .unwrap_or_default();
                out.push(D3d12ExecBoundSlot {
                    spirv_binding: b.spirv_binding,
                    kind: 3,
                    stages: stage_bits,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: sd.filter,
                        address_u: sd.address_u,
                        address_v: sd.address_v,
                        address_w: sd.address_w,
                        mip_lod_bias: sd.mip_lod_bias,
                        max_anisotropy: sd.max_anisotropy,
                        comparison_func: sd.comparison_func,
                        border_color: 0,
                        custom_border_rgba: Some(sd.border_color),
                        min_lod: sd.min_lod,
                        max_lod: sd.max_lod,
                    },
                });
            }
            4 | 10 | 13 => {
                // UAV
                if let Some(uav_arr) = uavs {
                    if let Some(vid) = uav_arr.get(reg).copied().flatten() {
                        if let Some(view) = views.get(&vid).cloned() {
                            pending.referenced_res_ids.insert(view.resource_id);
                            mark_res_gpu_dirty(
                                resources,
                                dirty_gpu_res_ids.as_deref_mut(),
                                view.resource_id,
                            );
                            if b.kind == 10 {
                                out.push(D3d12ExecBoundSlot {
                                    spirv_binding: b.spirv_binding,
                                    kind: 10,
                                    stages: stage_bits,
                                    payload: D3d12ExecResolvedBinding::StorageImage {
                                        resource_id: view.resource_id,
                                        mip_slice: 0,
                                        first_array_slice: 0,
                                        array_size: 1,
                                        view_dimension: 4,
                                    },
                                });
                            } else if b.kind == 4 {
                                let (offset, size) = buffer_view_byte_range(
                                    resources.get(&view.resource_id),
                                    &view.kind,
                                );
                                out.push(D3d12ExecBoundSlot {
                                    spirv_binding: b.spirv_binding,
                                    kind: 4,
                                    stages: stage_bits,
                                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                                        resource_id: view.resource_id,
                                        offset,
                                        size,
                                    },
                                });
                            } else {
                                let fmt = match view.kind {
                                    D3d11ViewKind::Uav(d) => d.format,
                                    _ => 0,
                                };
                                let (offset, size) = buffer_view_byte_range(
                                    resources.get(&view.resource_id),
                                    &view.kind,
                                );
                                out.push(D3d12ExecBoundSlot {
                                    spirv_binding: b.spirv_binding,
                                    kind: 13,
                                    stages: stage_bits,
                                    payload: D3d12ExecResolvedBinding::TexelBuffer {
                                        resource_id: view.resource_id,
                                        dxgi_format: fmt,
                                        offset,
                                        size,
                                    },
                                });
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn ctx_should_skip_for_predication(
    inner: &D3d11Inner,
    ctx: &ImmediateContextState,
    vk_available: bool,
) -> bool {
    let Some(pred_id) = ctx.predicate_id else {
        return false;
    };
    let Some(q) = inner.queries.get(&pred_id) else {
        return false;
    };
    if !q.ended {
        return false;
    }
    let evaluated = if is_so_overflow_predicate_type(q.desc.query) {
        false
    } else if q.desc.query == D3D11_QUERY_OCCLUSION_PREDICATE {
        if q.has_gpu_result {
            q.last_result > 0
        } else if q.result_buf_id != 0 {
            match inner.resources.get(&q.result_buf_id) {
                Some(res) if res.is_sub_readback_valid(0) => {
                    let count = res
                        .cpu_bytes
                        .get(..8)
                        .and_then(|b| b.try_into().ok())
                        .map_or(0, u64::from_le_bytes);
                    count > 0
                }
                _ if !vk_available => return false,
                _ => return false,
            }
        } else {
            return false;
        }
    } else {
        return false;
    };
    evaluated == ctx.predicate_value
}

#[cfg(test)]
fn ensure_gfx_pso_and_emit_draw(
    ctx_obj: &D3d11ComObject,
    draw_cmd: impl FnOnce(u64, Vec<D3d12ExecBoundSlot>) -> D3d12ExecCommand,
) {
    ensure_gfx_pso_and_emit_draw_with_extra_res(ctx_obj, None, None, draw_cmd);
}

fn ensure_gfx_pso_and_emit_draw_stats(
    ctx_obj: &D3d11ComObject,
    stats_hint: (u32, u32),
    draw_cmd: impl FnOnce(u64, Vec<D3d12ExecBoundSlot>) -> D3d12ExecCommand,
) {
    ensure_gfx_pso_and_emit_draw_with_extra_res(ctx_obj, None, Some(stats_hint), draw_cmd);
}

fn ensure_gfx_pso_and_emit_draw_with_extra_res(
    ctx_obj: &D3d11ComObject,
    extra_res_id: Option<u64>,
    stats_hint: Option<(u32, u32)>,
    draw_cmd: impl FnOnce(u64, Vec<D3d12ExecBoundSlot>) -> D3d12ExecCommand,
) {
    let state = ctx_obj.payload.state();
    let vk_available = state.bridge.vk_device_available();
    let mut inner_guard = state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let inner = &mut *inner_guard;
    let mut deferred_guard = match &ctx_obj.payload {
        D3d11Payload::DeferredDeviceContext { deferred, .. } => Some(
            deferred
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ),
        D3d11Payload::DeviceContext(_) => None,
        _ => return,
    };
    let is_deferred_pred = match deferred_guard.as_deref() {
        Some(d) => ctx_should_skip_for_predication(inner, &d.ctx, vk_available),
        None => ctx_should_skip_for_predication(inner, &inner.ctx, vk_available),
    };
    if is_deferred_pred {
        return;
    }
    let (ctx, pending, mut dirty_gpu) = match deferred_guard.as_deref_mut() {
        Some(d) => (&mut d.ctx, &mut d.pending, Some(&mut d.dirty_gpu_res_ids)),
        None => (&mut inner.ctx, &mut inner.pending, None),
    };
    let is_deferred = dirty_gpu.is_some();

    let Some(vs_id) = ctx.vs_id else {
        return;
    };
    let hs_id = ctx.hs_id.unwrap_or(0);
    let ds_id = ctx.ds_id.unwrap_or(0);
    let gs_id = ctx.gs_id.unwrap_or(0);
    let ps_id = ctx.ps_id.unwrap_or(0);
    let layout_id = ctx.input_layout_id.unwrap_or(0);
    let blend_id = ctx.blend_state_id.unwrap_or(0);
    let ds_state_id = ctx.ds_state_id.unwrap_or(0);
    let rs_id = ctx.rs_state_id.unwrap_or(0);
    let draw_topology = ctx.topology;
    let draw_stats_tuple = stats_hint.map(|(v, i)| {
        (
            v,
            i,
            draw_topology,
            hs_id != 0,
            ds_id != 0,
            gs_id != 0,
            ps_id != 0,
        )
    });

    let mut rtv_formats = [0u32; 8];
    let mut rtv_targets = Vec::new();
    let mut rtv_format_overrides: Vec<Option<u32>> = Vec::new();
    let mut sample_count = 1u32;
    let mut default_vp: Option<D3d11Viewport> = None;
    let num_ctx_rtvs = ctx.num_rtvs.min(8);
    for (i, rtv_fmt_slot) in rtv_formats.iter_mut().enumerate().take(num_ctx_rtvs) {
        if let Some(vid) = ctx.rtvs[i] {
            if let Some(v) = inner.views.get(&vid).cloned() {
                let rt = match v.kind {
                    D3d11ViewKind::Rtv(d) => {
                        *rtv_fmt_slot = d.format;
                        rtv_render_target(v.resource_id, &d)
                    }
                    _ => D3d12ExecRenderTarget::mip(v.resource_id, 0),
                };
                mark_res_gpu_dirty(
                    &mut inner.resources,
                    dirty_gpu.as_deref_mut(),
                    v.resource_id,
                );
                if let Some(res) = inner.resources.get(&v.resource_id) {
                    if let D3d11ResourceMeta::Texture2D { desc } = res.meta {
                        if rtv_targets.is_empty() {
                            sample_count = desc.sample_desc.count.max(1);
                            default_vp = Some(D3d11Viewport {
                                top_left_x: 0.0,
                                top_left_y: 0.0,
                                width: (desc.width >> rt.mip_slice).max(1) as f32,
                                height: (desc.height >> rt.mip_slice).max(1) as f32,
                                min_depth: 0.0,
                                max_depth: 1.0,
                            });
                        }
                        if *rtv_fmt_slot == 0 {
                            *rtv_fmt_slot = desc.format;
                        }
                    }
                }
                pending.referenced_res_ids.insert(v.resource_id);
                rtv_format_overrides.push((*rtv_fmt_slot != 0).then_some(*rtv_fmt_slot));
                rtv_targets.push(rt);
            }
        }
    }
    let mut dsv_format = 0u32;
    let dsv_target = ctx.dsv.and_then(|vid| {
        let v = inner.views.get(&vid).cloned()?;
        let dt = match v.kind {
            D3d11ViewKind::Dsv(d) => {
                dsv_format = d.format;
                dsv_render_target(v.resource_id, &d)
            }
            _ => D3d12ExecRenderTarget::mip(v.resource_id, 0),
        };
        pending.referenced_res_ids.insert(v.resource_id);
        mark_res_gpu_dirty(
            &mut inner.resources,
            dirty_gpu.as_deref_mut(),
            v.resource_id,
        );
        Some(dt)
    });
    let num_rts = rtv_targets.len() as u32;

    let key = GfxPsoCacheKey {
        vs_id,
        hs_id,
        ds_id,
        gs_id,
        ps_id,
        layout_id,
        blend_id,
        ds_id_state: ds_state_id,
        rs_id,
        num_rts,
        rtv_formats,
        dsv_format,
        sample_count,
    };

    let pso_id = if let Some(&cached) = inner.gfx_pso_cache.get(&key) {
        if !inner.submitted_gfx_psos.contains(&cached) {
            if let Some(spec) = inner.gfx_pso_specs.get(&cached) {
                pending
                    .pending_gfx_psos
                    .entry(cached)
                    .or_insert_with(|| spec.clone());
            }
            if let Some(tp) = inner.gfx_pso_tess_specs.get(&cached) {
                pending
                    .pending_gfx_pso_tess
                    .entry(cached)
                    .or_insert_with(|| tp.clone());
            }
        }
        cached
    } else {
        let Some(vs_entry) = inner.vs_shaders.get(&vs_id).cloned() else {
            return;
        };
        let hs_entry = if hs_id != 0 {
            inner.hs_shaders.get(&hs_id).cloned()
        } else {
            None
        };
        let ds_entry = if ds_id != 0 {
            inner.ds_shaders.get(&ds_id).cloned()
        } else {
            None
        };
        let gs_entry = if gs_id != 0 {
            inner.gs_shaders.get(&gs_id).cloned()
        } else {
            None
        };
        let ps_entry = if ps_id != 0 {
            inner.ps_shaders.get(&ps_id).cloned()
        } else {
            None
        };
        let mut combined_bindings = vs_entry.bindings.clone();
        if let Some(ref hs) = hs_entry {
            combined_bindings.extend(hs.bindings.iter().copied());
        }
        if let Some(ref ds) = ds_entry {
            combined_bindings.extend(ds.bindings.iter().copied());
        }
        if let Some(ref gs) = gs_entry {
            combined_bindings.extend(gs.bindings.iter().copied());
        }
        if let Some(ref ps) = ps_entry {
            combined_bindings.extend(ps.bindings.iter().copied());
        }
        combined_bindings.sort_by_key(|b| b.spirv_binding);
        combined_bindings.dedup_by_key(|b| b.spirv_binding);

        let vs_inputs = vs_entry
            .compiled
            .input_signature
            .iter()
            .map(|sig| (sig.semantic_name.clone(), sig.semantic_index, sig.register))
            .collect();
        let input_elements = inner
            .input_layouts
            .get(&layout_id)
            .map(|l| l.elements.clone())
            .unwrap_or_default();
        let rs = inner.rasterizers.get(&rs_id).copied().unwrap_or_default();
        let bl = inner.blends.get(&blend_id).copied().unwrap_or_default();
        let ds = inner
            .depth_stencils
            .get(&ds_state_id)
            .copied()
            .unwrap_or_default();

        let mut blend_enable = [false; 8];
        let mut src_blend = [2u32; 8];
        let mut dst_blend = [1u32; 8];
        let mut blend_op = [1u32; 8];
        let mut src_blend_alpha = [2u32; 8];
        let mut dst_blend_alpha = [1u32; 8];
        let mut blend_op_alpha = [1u32; 8];
        let mut write_mask = [0x0Fu8; 8];
        for i in 0..8 {
            let rt = if bl.independent_blend_enable != 0 {
                bl.render_target[i]
            } else {
                bl.render_target[0]
            };
            blend_enable[i] = rt.blend_enable != 0;
            src_blend[i] = rt.src_blend;
            dst_blend[i] = rt.dest_blend;
            blend_op[i] = rt.blend_op;
            src_blend_alpha[i] = rt.src_blend_alpha;
            dst_blend_alpha[i] = rt.dest_blend_alpha;
            blend_op_alpha[i] = rt.blend_op_alpha;
            write_mask[i] = rt.render_target_write_mask;
        }

        let needs_dual_src = crate::d3d12_com::blend_uses_dual_src(
            &blend_enable,
            &src_blend,
            &dst_blend,
            &src_blend_alpha,
            &dst_blend_alpha,
            num_rts,
        ) && state.bridge.supports_dual_src_blend();
        let ps_spirv = if let Some(ref p) = ps_entry {
            if needs_dual_src {
                if let Some(words) = p.shifted_ps_dual_src_words.as_ref() {
                    Some((**words).clone())
                } else if let Some(raw) = p.raw_bytecode.as_ref() {
                    match state
                        .bridge
                        .compile_ps_dual_source_spirv(raw, &format!("d3d11_ps_dualsrc_{ps_id}"))
                    {
                        Ok(Some(mut dual_words)) => {
                            al_shader::shift_spirv_bindings(
                                &mut dual_words,
                                PS_SPIRV_BINDING_OFFSET,
                            );
                            let arc_words = Arc::new(dual_words);
                            if let Some(entry_mut) = inner.ps_shaders.get_mut(&ps_id) {
                                entry_mut.shifted_ps_dual_src_words = Some(Arc::clone(&arc_words));
                            }
                            Some((*arc_words).clone())
                        }
                        _ => p.shifted_ps_words.as_ref().map(|w| (**w).clone()),
                    }
                } else {
                    p.shifted_ps_words.as_ref().map(|w| (**w).clone())
                }
            } else {
                p.shifted_ps_words.as_ref().map(|w| (**w).clone())
            }
        } else {
            None
        };

        let gs_spirv = gs_entry
            .as_ref()
            .and_then(|g| g.shifted_ps_words.as_ref().map(|w| (**w).clone()));
        let tess_pair = hs_entry.as_ref().zip(ds_entry.as_ref()).and_then(|(h, d)| {
            let hs_words = h.shifted_ps_words.as_ref().map(|w| (**w).clone())?;
            let ds_words = d.shifted_ps_words.as_ref().map(|w| (**w).clone())?;
            Some((hs_words, ds_words, 0u32))
        });
        let new_id = state.alloc_id();
        let spec = D3d12ExecGraphicsPsoSpec {
            id: new_id,
            vs_spirv: vs_entry.compiled.spirv.words.clone(),
            gs_spirv,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv,
            bindings: combined_bindings,
            vs_inputs,
            input_elements,
            fill_mode: rs.fill_mode,
            cull_mode: rs.cull_mode,
            front_ccw: rs.front_counter_clockwise != 0,
            depth_bias: rs.depth_bias,
            slope_scaled_depth_bias: rs.slope_scaled_depth_bias,
            depth_enable: dsv_format != 0 && ds.depth_enable != 0,
            depth_write: dsv_format != 0 && ds.depth_write_mask != 0,
            depth_func: ds.depth_func,
            depth_bounds_test_enable: false,
            stencil_enable: dsv_format != 0 && ds.stencil_enable != 0,
            stencil_read_mask: ds.stencil_read_mask,
            stencil_write_mask: ds.stencil_write_mask,
            front_stencil: D3d12ExecStencilOpDesc {
                fail_op: ds.front_face.stencil_fail_op,
                depth_fail_op: ds.front_face.stencil_depth_fail_op,
                pass_op: ds.front_face.stencil_pass_op,
                func: ds.front_face.stencil_func,
            },
            back_stencil: D3d12ExecStencilOpDesc {
                fail_op: ds.back_face.stencil_fail_op,
                depth_fail_op: ds.back_face.stencil_depth_fail_op,
                pass_op: ds.back_face.stencil_pass_op,
                func: ds.back_face.stencil_func,
            },
            sample_count,
            depth_clamp_enable: rs.depth_clip_enable == 0,
            alpha_to_coverage_enable: bl.alpha_to_coverage_enable != 0,
            blend_enable,
            src_blend,
            dst_blend,
            blend_op,
            src_blend_alpha,
            dst_blend_alpha,
            blend_op_alpha,
            write_mask,
            num_rts,
            rtv_formats,
            dsv_format,
        };
        inner.gfx_pso_cache.insert(key, new_id);
        inner.gfx_pso_specs.insert(new_id, spec.clone());
        pending.pending_gfx_psos.insert(new_id, spec);
        if let Some(tp) = tess_pair {
            inner.gfx_pso_tess_specs.insert(new_id, tp.clone());
            pending.pending_gfx_pso_tess.insert(new_id, tp);
        }
        new_id
    };

    let vs_bindings = inner
        .vs_shaders
        .get(&vs_id)
        .map(|s| s.bindings.clone())
        .unwrap_or_default();
    let hs_bindings = inner
        .hs_shaders
        .get(&hs_id)
        .map(|s| s.bindings.clone())
        .unwrap_or_default();
    let ds_bindings = inner
        .ds_shaders
        .get(&ds_id)
        .map(|s| s.bindings.clone())
        .unwrap_or_default();
    let gs_bindings = inner
        .gs_shaders
        .get(&gs_id)
        .map(|s| s.bindings.clone())
        .unwrap_or_default();
    let ps_bindings = inner
        .ps_shaders
        .get(&ps_id)
        .map(|s| s.bindings.clone())
        .unwrap_or_default();
    let mut bound_slots = Vec::new();
    let vs_cbvs = ctx.vs_cbvs;
    let vs_srvs = ctx.vs_srvs;
    let vs_samps = ctx.vs_samplers;
    collect_bound_slots_for_stage(
        &mut inner.resources,
        &inner.views,
        &inner.samplers,
        pending,
        dirty_gpu.as_deref_mut(),
        &vs_bindings,
        1,
        &vs_cbvs,
        &vs_srvs,
        &vs_samps,
        None,
        &mut bound_slots,
    );
    if !hs_bindings.is_empty() {
        let hs_cbvs = ctx.hs_cbvs;
        let hs_srvs = ctx.hs_srvs;
        let hs_samps = ctx.hs_samplers;
        collect_bound_slots_for_stage(
            &mut inner.resources,
            &inner.views,
            &inner.samplers,
            pending,
            dirty_gpu.as_deref_mut(),
            &hs_bindings,
            1,
            &hs_cbvs,
            &hs_srvs,
            &hs_samps,
            None,
            &mut bound_slots,
        );
    }
    if !ds_bindings.is_empty() {
        let ds_cbvs = ctx.ds_cbvs;
        let ds_srvs = ctx.ds_srvs;
        let ds_samps = ctx.ds_samplers;
        collect_bound_slots_for_stage(
            &mut inner.resources,
            &inner.views,
            &inner.samplers,
            pending,
            dirty_gpu.as_deref_mut(),
            &ds_bindings,
            1,
            &ds_cbvs,
            &ds_srvs,
            &ds_samps,
            None,
            &mut bound_slots,
        );
    }
    if !gs_bindings.is_empty() {
        let gs_cbvs = ctx.gs_cbvs;
        let gs_srvs = ctx.gs_srvs;
        let gs_samps = ctx.gs_samplers;
        collect_bound_slots_for_stage(
            &mut inner.resources,
            &inner.views,
            &inner.samplers,
            pending,
            dirty_gpu.as_deref_mut(),
            &gs_bindings,
            1,
            &gs_cbvs,
            &gs_srvs,
            &gs_samps,
            None,
            &mut bound_slots,
        );
    }
    let ps_cbvs = ctx.ps_cbvs;
    let ps_srvs = ctx.ps_srvs;
    let ps_samps = ctx.ps_samplers;
    let om_uavs = ctx.om_uavs;
    collect_bound_slots_for_stage(
        &mut inner.resources,
        &inner.views,
        &inner.samplers,
        pending,
        dirty_gpu,
        &ps_bindings,
        2,
        &ps_cbvs,
        &ps_srvs,
        &ps_samps,
        Some(&om_uavs),
        &mut bound_slots,
    );

    // Emit current pipeline state right before the draw so execution matches D3D11 immediate state.
    let has_rtv_override = rtv_format_overrides.iter().any(Option::is_some);
    pending
        .commands
        .push(D3d12ExecCommand::SetRenderTargetFormatOverrides {
            rtv_dxgi_formats: if has_rtv_override {
                rtv_format_overrides
            } else {
                Vec::new()
            },
        });
    pending.commands.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: rtv_targets,
        dsv: dsv_target,
    });
    let vps: Vec<[f32; 6]> = if ctx.viewports.is_empty() {
        default_vp
            .into_iter()
            .map(|v| {
                [
                    v.top_left_x,
                    v.top_left_y,
                    v.width,
                    v.height,
                    v.min_depth,
                    v.max_depth,
                ]
            })
            .collect()
    } else {
        ctx.viewports
            .iter()
            .map(|v| {
                [
                    v.top_left_x,
                    v.top_left_y,
                    v.width,
                    v.height,
                    v.min_depth,
                    v.max_depth,
                ]
            })
            .collect()
    };
    if !vps.is_empty() {
        pending.commands.push(D3d12ExecCommand::SetViewports(vps));
    }
    let rs_scissor_enable = inner
        .rasterizers
        .get(&rs_id)
        .is_some_and(|r| r.scissor_enable != 0);
    let scissors: Vec<[i32; 4]> = if !rs_scissor_enable || ctx.scissors.is_empty() {
        if let Some(vp) = ctx.viewports.first().copied().or(default_vp) {
            vec![[
                vp.top_left_x as i32,
                vp.top_left_y as i32,
                (vp.top_left_x + vp.width).max(1.0) as i32,
                (vp.top_left_y + vp.height).max(1.0) as i32,
            ]]
        } else {
            Vec::new()
        }
    } else {
        ctx.scissors
            .iter()
            .map(|r| [r.left, r.top, r.right, r.bottom])
            .collect()
    };
    if !scissors.is_empty() {
        pending
            .commands
            .push(D3d12ExecCommand::SetScissors(scissors));
    }
    let topology = ctx.topology;
    let stencil_ref = ctx.stencil_ref;
    let blend_factor = ctx.blend_factor;
    pending
        .commands
        .push(D3d12ExecCommand::SetTopology(topology));
    pending
        .commands
        .push(D3d12ExecCommand::SetStencilRef(stencil_ref));
    pending
        .commands
        .push(D3d12ExecCommand::SetBlendFactor(blend_factor));

    let vbs = ctx.vertex_buffers;
    let mut vb_views = Vec::new();
    let mut max_vb_slot = None;
    for (i, slot) in vbs.iter().enumerate() {
        if slot.is_some() {
            max_vb_slot = Some(i);
        }
    }
    if let Some(last) = max_vb_slot {
        for slot in vbs.iter().take(last + 1) {
            if let Some(vb) = slot {
                pending.referenced_res_ids.insert(vb.res_id);
                vb_views.push((vb.res_id, u64::from(vb.offset), vb.stride));
            } else {
                vb_views.push((0, 0, 0));
            }
        }
        pending.commands.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vb_views,
        });
    }
    if let Some((ib_id, ib_fmt, ib_off)) = ctx.index_buffer {
        pending.referenced_res_ids.insert(ib_id);
        pending
            .commands
            .push(D3d12ExecCommand::SetIndexBuffer(Some((
                ib_id,
                u64::from(ib_off),
                ib_fmt,
            ))));
    } else {
        pending
            .commands
            .push(D3d12ExecCommand::SetIndexBuffer(None));
    }

    if let Some(extra_id) = extra_res_id {
        pending.referenced_res_ids.insert(extra_id);
    }
    pending.commands.push(draw_cmd(pso_id, bound_slots));
    if !is_deferred {
        state.draws_recorded.fetch_add(1, Ordering::Relaxed);
        if let Some((verts, inst, topo, has_hs, has_ds, has_gs, has_ps)) = draw_stats_tuple {
            let total_verts = u64::from(verts).saturating_mul(u64::from(inst));
            let prims = primitive_count_for_topology(topo, verts, inst);
            let ps = &state.pipeline_stats;
            ps.ia_vertices.fetch_add(total_verts, Ordering::Relaxed);
            ps.ia_primitives.fetch_add(prims, Ordering::Relaxed);
            ps.vs_invocations.fetch_add(total_verts, Ordering::Relaxed);
            if has_hs {
                ps.hs_invocations.fetch_add(prims, Ordering::Relaxed);
            }
            if has_ds {
                ps.ds_invocations.fetch_add(prims, Ordering::Relaxed);
            }
            if has_gs {
                ps.gs_invocations.fetch_add(prims, Ordering::Relaxed);
                ps.gs_primitives.fetch_add(prims, Ordering::Relaxed);
            }
            ps.c_invocations.fetch_add(prims, Ordering::Relaxed);
            ps.c_primitives.fetch_add(prims, Ordering::Relaxed);
            if has_ps {
                ps.ps_invocations.fetch_add(prims, Ordering::Relaxed);
            }
        }
    }
}

unsafe fn ctx_clear_rtv_impl(
    this: *mut D3d11ComObject,
    p_rtv: *mut D3d11ComObject,
    color_rgba: *const f32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(rtv_obj) = valid_obj(p_rtv) else {
        return;
    };
    if !is_valid_ptr(color_rgba) {
        return;
    }
    let rgba = ptr::read_unaligned(color_rgba.cast::<[f32; 4]>());
    let s = obj.payload.state();
    let mut inner_guard = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let inner = &mut *inner_guard;
    let Some(view) = inner.views.get(&rtv_obj.payload.object_id()).cloned() else {
        return;
    };
    let rt = match view.kind {
        D3d11ViewKind::Rtv(d) => rtv_render_target(view.resource_id, &d),
        _ => D3d12ExecRenderTarget::mip(view.resource_id, 0),
    };
    let mut deferred_guard = match &obj.payload {
        D3d11Payload::DeferredDeviceContext { deferred, .. } => Some(
            deferred
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ),
        D3d11Payload::DeviceContext(_) => None,
        _ => return,
    };
    let (pending, dirty_gpu) = match deferred_guard.as_deref_mut() {
        Some(d) => {
            if ctx_should_skip_for_predication(inner, &d.ctx, s.bridge.vk_device_available()) {
                return;
            }
            (&mut d.pending, Some(&mut d.dirty_gpu_res_ids))
        }
        None => {
            if ctx_should_skip_for_predication(inner, &inner.ctx, s.bridge.vk_device_available()) {
                return;
            }
            (&mut inner.pending, None)
        }
    };
    pending.referenced_res_ids.insert(view.resource_id);
    mark_res_gpu_dirty(&mut inner.resources, dirty_gpu, view.resource_id);
    pending.commands.push(D3d12ExecCommand::ClearRtv {
        resource_id: rt.resource_id,
        mip_slice: rt.mip_slice,
        first_array_slice: rt.first_array_slice,
        array_size: rt.array_size,
        color: rgba,
        rects: Vec::new(),
    });
    drop(deferred_guard);
    drop(inner_guard);
    s.record_call("ID3D11DeviceContext::ClearRenderTargetView");
}

unsafe fn ctx_clear_uav_bits_impl(
    this: *mut D3d11ComObject,
    p_uav: *mut D3d11ComObject,
    vals: [u32; 4],
    api_name: &'static str,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(uav_obj) = valid_obj(p_uav) else {
        return;
    };
    if !same_device(obj, uav_obj) {
        return;
    }
    let s = obj.payload.state();
    let mut inner_guard = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let inner = &mut *inner_guard;
    let Some(view) = inner.views.get(&uav_obj.payload.object_id()).cloned() else {
        return;
    };
    let D3d11ViewKind::Uav(uav_desc) = view.kind else {
        return;
    };
    let Some(res_meta) = inner
        .resources
        .get(&view.resource_id)
        .map(|r| r.meta.clone())
    else {
        return;
    };
    let mut deferred_guard = match &obj.payload {
        D3d11Payload::DeferredDeviceContext { deferred, .. } => Some(
            deferred
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ),
        D3d11Payload::DeviceContext(_) => None,
        _ => return,
    };
    let (pending, dirty_gpu) = match deferred_guard.as_deref_mut() {
        Some(d) => {
            if ctx_should_skip_for_predication(inner, &d.ctx, s.bridge.vk_device_available()) {
                return;
            }
            (&mut d.pending, Some(&mut d.dirty_gpu_res_ids))
        }
        None => {
            if ctx_should_skip_for_predication(inner, &inner.ctx, s.bridge.vk_device_available()) {
                return;
            }
            (&mut inner.pending, None)
        }
    };
    pending.referenced_res_ids.insert(view.resource_id);
    mark_res_gpu_dirty(&mut inner.resources, dirty_gpu, view.resource_id);
    match res_meta {
        D3d11ResourceMeta::Buffer { desc } => {
            let (offset, size) =
                buffer_view_byte_range(inner.resources.get(&view.resource_id), &view.kind);
            if size > 0 {
                let is_raw = uav_desc.view_dimension == 1 && (uav_desc.data[2] & 1) != 0;
                let elem_stride = if is_raw {
                    4u32
                } else if desc.structure_byte_stride > 0 {
                    desc.structure_byte_stride
                } else {
                    dxgi_format_byte_size(uav_desc.format).max(4)
                };
                let pattern = if (vals[0] == vals[1] && vals[1] == vals[2] && vals[2] == vals[3])
                    || elem_stride <= 4
                {
                    vals[0].to_le_bytes().to_vec()
                } else {
                    vals.iter().flat_map(|w| w.to_le_bytes()).collect()
                };
                pending.commands.push(D3d12ExecCommand::FillBuffer {
                    dst_id: view.resource_id,
                    dst_offset: offset,
                    num_bytes: size,
                    pattern,
                });
            }
        }
        D3d11ResourceMeta::Texture2D { desc } => {
            let max_mip = desc.mip_levels.max(1).saturating_sub(1);
            let mip_slice = uav_desc.data[0].min(max_mip);
            let total_arr = desc.array_size.max(1);
            let (first_slice, slice_count) =
                if uav_desc.view_dimension == 3 || uav_desc.view_dimension == 5 {
                    let first = uav_desc.data[1].min(total_arr.saturating_sub(1));
                    let rem = total_arr.saturating_sub(first);
                    let cnt = if uav_desc.data[2] == 0 || uav_desc.data[2] == u32::MAX {
                        rem
                    } else {
                        uav_desc.data[2].min(rem)
                    };
                    (first, cnt.max(1))
                } else {
                    (0, 1)
                };
            for slice in first_slice..first_slice.saturating_add(slice_count) {
                pending.commands.push(D3d12ExecCommand::ClearTextureRegion {
                    dst_id: view.resource_id,
                    mip_slice,
                    array_slice: slice,
                    color_bits: vals,
                    dst_box: None,
                });
            }
        }
        D3d11ResourceMeta::Texture3D { desc } => {
            let max_mip = desc.mip_levels.max(1).saturating_sub(1);
            let mip_slice = uav_desc.data[0].min(max_mip);
            let mw = mip_dim(desc.width, mip_slice);
            let mh = mip_dim(desc.height, mip_slice);
            let md = mip_dim(desc.depth, mip_slice);
            let dst_box = if uav_desc.view_dimension == 8 {
                let first_w = uav_desc.data[1];
                let w_size = uav_desc.data[2];
                if first_w == 0 && (w_size == 0 || w_size == u32::MAX || w_size >= md) {
                    None
                } else {
                    let cf = first_w.min(md);
                    let rem = md.saturating_sub(cf);
                    let cs = if w_size == u32::MAX {
                        rem
                    } else {
                        w_size.min(rem)
                    };
                    if cs == 0 {
                        return;
                    }
                    Some([0, 0, cf, mw, mh, cs])
                }
            } else {
                None
            };
            pending.commands.push(D3d12ExecCommand::ClearTextureRegion {
                dst_id: view.resource_id,
                mip_slice,
                array_slice: 0,
                color_bits: vals,
                dst_box,
            });
        }
    }
    drop(deferred_guard);
    drop(inner_guard);
    s.record_call(api_name);
}

unsafe fn ctx_clear_uav_uint_impl(
    this: *mut D3d11ComObject,
    p_uav: *mut D3d11ComObject,
    values: *const u32,
) {
    if !is_valid_slice_range(values, 4) {
        return;
    }
    let vals = ptr::read_unaligned(values.cast::<[u32; 4]>());
    ctx_clear_uav_bits_impl(
        this,
        p_uav,
        vals,
        "ID3D11DeviceContext::ClearUnorderedAccessViewUint",
    );
}

unsafe fn ctx_clear_uav_float_impl(
    this: *mut D3d11ComObject,
    p_uav: *mut D3d11ComObject,
    values: *const f32,
) {
    if !is_valid_slice_range(values, 4) {
        return;
    }
    let floats = ptr::read_unaligned(values.cast::<[f32; 4]>());
    let vals = [
        floats[0].to_bits(),
        floats[1].to_bits(),
        floats[2].to_bits(),
        floats[3].to_bits(),
    ];
    ctx_clear_uav_bits_impl(
        this,
        p_uav,
        vals,
        "ID3D11DeviceContext::ClearUnorderedAccessViewFloat",
    );
}

unsafe fn ctx_clear_dsv_impl(
    this: *mut D3d11ComObject,
    p_dsv: *mut D3d11ComObject,
    clear_flags: u32,
    depth: f32,
    stencil: u8,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(dsv_obj) = valid_obj(p_dsv) else {
        return;
    };
    let s = obj.payload.state();
    let mut inner_guard = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let inner = &mut *inner_guard;
    let Some(view) = inner.views.get(&dsv_obj.payload.object_id()).cloned() else {
        return;
    };
    let dt = match view.kind {
        D3d11ViewKind::Dsv(d) => dsv_render_target(view.resource_id, &d),
        _ => D3d12ExecRenderTarget::mip(view.resource_id, 0),
    };
    let mut deferred_guard = match &obj.payload {
        D3d11Payload::DeferredDeviceContext { deferred, .. } => Some(
            deferred
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ),
        D3d11Payload::DeviceContext(_) => None,
        _ => return,
    };
    let (pending, dirty_gpu) = match deferred_guard.as_deref_mut() {
        Some(d) => {
            if ctx_should_skip_for_predication(inner, &d.ctx, s.bridge.vk_device_available()) {
                return;
            }
            (&mut d.pending, Some(&mut d.dirty_gpu_res_ids))
        }
        None => {
            if ctx_should_skip_for_predication(inner, &inner.ctx, s.bridge.vk_device_available()) {
                return;
            }
            (&mut inner.pending, None)
        }
    };
    pending.referenced_res_ids.insert(view.resource_id);
    mark_res_gpu_dirty(&mut inner.resources, dirty_gpu, view.resource_id);
    pending.commands.push(D3d12ExecCommand::ClearDsv {
        resource_id: dt.resource_id,
        mip_slice: dt.mip_slice,
        first_array_slice: dt.first_array_slice,
        array_size: dt.array_size,
        clear_flags: (clear_flags & (D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL)) as u8,
        depth,
        stencil,
        rects: Vec::new(),
    });
}

unsafe fn ctx_rs_set_viewports_impl(
    this: *mut D3d11ComObject,
    num_vps: u32,
    p_vps: *const D3d11Viewport,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.viewports.clear();
        if num_vps > 0 && is_valid_ptr(p_vps) {
            let count = (num_vps as usize).min(16);
            if is_valid_slice_range(p_vps, count) {
                ctx.viewports
                    .extend_from_slice(std::slice::from_raw_parts(p_vps, count));
            }
        }
    });
}

unsafe fn ctx_rs_set_scissors_impl(
    this: *mut D3d11ComObject,
    num_rects: u32,
    p_rects: *const D3d11Rect,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.scissors.clear();
        if num_rects > 0 && is_valid_ptr(p_rects) {
            let count = (num_rects as usize).min(16);
            if is_valid_slice_range(p_rects, count) {
                ctx.scissors
                    .extend_from_slice(std::slice::from_raw_parts(p_rects, count));
            }
        }
    });
}

unsafe fn ctx_om_set_render_targets_impl(
    this: *mut D3d11ComObject,
    num_views: u32,
    pp_rtvs: *const *mut D3d11ComObject,
    p_dsv: *mut D3d11ComObject,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.rtvs = [None; 8];
        let n = (num_views as usize).min(8);
        if n > 0 && is_valid_slice_range(pp_rtvs, n) {
            ctx.num_rtvs = n;
            for (i, slot) in ctx.rtvs.iter_mut().enumerate().take(n) {
                let p = ptr::read_unaligned(pp_rtvs.add(i));
                *slot = valid_obj(p).map(|v| v.payload.object_id());
            }
        } else {
            ctx.num_rtvs = 0;
        }
        ctx.dsv = valid_obj(p_dsv).map(|v| v.payload.object_id());
        // Per D3D11 spec, OMSetRenderTargets unbinds any previously bound OM UAVs.
        ctx.om_uavs = [None; 64];
    });
}

const D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL: u32 = u32::MAX;
const D3D11_KEEP_UNORDERED_ACCESS_VIEWS: u32 = u32::MAX;

#[allow(clippy::too_many_arguments)]
unsafe fn ctx_om_set_render_targets_and_uavs_impl(
    this: *mut D3d11ComObject,
    num_rtvs: u32,
    pp_rtvs: *const *mut D3d11ComObject,
    p_dsv: *mut D3d11ComObject,
    uav_start_slot: u32,
    num_uavs: u32,
    pp_uavs: *const *mut D3d11ComObject,
    _p_uav_initial_counts: *const u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        if num_rtvs != D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL {
            ctx.rtvs = [None; 8];
            let n = (num_rtvs as usize).min(8);
            if n > 0 && is_valid_slice_range(pp_rtvs, n) {
                ctx.num_rtvs = n;
                for (i, slot) in ctx.rtvs.iter_mut().enumerate().take(n) {
                    let p = ptr::read_unaligned(pp_rtvs.add(i));
                    *slot = valid_obj(p).map(|v| v.payload.object_id());
                }
            } else {
                ctx.num_rtvs = 0;
            }
            ctx.dsv = valid_obj(p_dsv).map(|v| v.payload.object_id());
        }
        if num_uavs != D3D11_KEEP_UNORDERED_ACCESS_VIEWS {
            set_obj_slots(&mut ctx.om_uavs, uav_start_slot, num_uavs, pp_uavs);
        }
    });
}

unsafe fn ctx_om_set_blend_impl(
    this: *mut D3d11ComObject,
    p_state: *mut D3d11ComObject,
    blend_factor: *const f32,
    sample_mask: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.blend_state_id = valid_obj(p_state).map(|v| v.payload.object_id());
        if is_valid_slice_range(blend_factor, 4) {
            ctx.blend_factor = ptr::read_unaligned(blend_factor.cast::<[f32; 4]>());
        } else {
            ctx.blend_factor = [1.0; 4];
        }
        ctx.sample_mask = sample_mask;
    });
}

unsafe fn ctx_om_set_ds_impl(
    this: *mut D3d11ComObject,
    p_state: *mut D3d11ComObject,
    stencil_ref: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.ds_state_id = valid_obj(p_state).map(|v| v.payload.object_id());
        ctx.stencil_ref = stencil_ref;
    });
}

unsafe fn ctx_rs_set_state_impl(this: *mut D3d11ComObject, p_state: *mut D3d11ComObject) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.rs_state_id = valid_obj(p_state).map(|v| v.payload.object_id());
    });
}

unsafe fn ctx_ia_set_input_layout_impl(this: *mut D3d11ComObject, p_layout: *mut D3d11ComObject) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.input_layout_id = valid_obj(p_layout).map(|v| v.payload.object_id());
    });
}

unsafe fn ctx_ia_set_vbs_impl(
    this: *mut D3d11ComObject,
    start_slot: u32,
    num_buffers: u32,
    pp_vbs: *const *mut D3d11ComObject,
    p_strides: *const u32,
    p_offsets: *const u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        let base = start_slot as usize;
        if base >= 32 {
            return;
        }
        let count = (num_buffers as usize).min(32 - base);
        let vbs_ok = is_valid_slice_range(pp_vbs, count);
        let strides_ok = is_valid_slice_range(p_strides, count);
        let offsets_ok = is_valid_slice_range(p_offsets, count);
        for i in 0..count {
            let slot = base + i;
            let vb_id = if vbs_ok && !pp_vbs.is_null() {
                valid_obj(ptr::read_unaligned(pp_vbs.add(i))).and_then(|v| v.payload.resource_id())
            } else {
                None
            };
            if let Some(res_id) = vb_id {
                let stride = if strides_ok && !p_strides.is_null() {
                    ptr::read_unaligned(p_strides.add(i))
                } else {
                    0
                };
                let offset = if offsets_ok && !p_offsets.is_null() {
                    ptr::read_unaligned(p_offsets.add(i))
                } else {
                    0
                };
                ctx.vertex_buffers[slot] = Some(BoundVertexBuffer {
                    res_id,
                    stride,
                    offset,
                });
            } else {
                ctx.vertex_buffers[slot] = None;
            }
        }
    });
}

unsafe fn ctx_ia_set_ib_impl(
    this: *mut D3d11ComObject,
    p_ib: *mut D3d11ComObject,
    format: u32,
    offset: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.index_buffer = valid_obj(p_ib)
            .and_then(|v| v.payload.resource_id())
            .map(|rid| (rid, format, offset));
    });
}

unsafe fn ctx_ia_set_topology_impl(this: *mut D3d11ComObject, topology: u32) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.topology = topology;
    });
}

unsafe fn ctx_vs_set_shader_impl(
    this: *mut D3d11ComObject,
    p_vs: *mut D3d11ComObject,
    _pp_inst: *const *mut c_void,
    _num_inst: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.vs_id = valid_obj(p_vs).map(|v| v.payload.object_id());
    });
}

unsafe fn ctx_hs_set_shader_impl(
    this: *mut D3d11ComObject,
    p_hs: *mut D3d11ComObject,
    _pp_inst: *const *mut c_void,
    _num_inst: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.hs_id = valid_obj(p_hs).map(|v| v.payload.object_id());
    });
}

unsafe fn ctx_ds_set_shader_impl(
    this: *mut D3d11ComObject,
    p_ds: *mut D3d11ComObject,
    _pp_inst: *const *mut c_void,
    _num_inst: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.ds_id = valid_obj(p_ds).map(|v| v.payload.object_id());
    });
}

unsafe fn ctx_gs_set_shader_impl(
    this: *mut D3d11ComObject,
    p_gs: *mut D3d11ComObject,
    _pp_inst: *const *mut c_void,
    _num_inst: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.gs_id = valid_obj(p_gs).map(|v| v.payload.object_id());
    });
}

unsafe fn ctx_ps_set_shader_impl(
    this: *mut D3d11ComObject,
    p_ps: *mut D3d11ComObject,
    _pp_inst: *const *mut c_void,
    _num_inst: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.ps_id = valid_obj(p_ps).map(|v| v.payload.object_id());
    });
}

unsafe fn ctx_cs_set_shader_impl(
    this: *mut D3d11ComObject,
    p_cs: *mut D3d11ComObject,
    _pp_inst: *const *mut c_void,
    _num_inst: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        ctx.cs_id = valid_obj(p_cs).map(|v| v.payload.object_id());
    });
}

unsafe fn set_cbv_slots(
    slots: &mut [Option<BoundBufferSlot>; 14],
    start_slot: u32,
    num_bufs: u32,
    pp_bufs: *const *mut D3d11ComObject,
    p_first: *const u32,
    p_num: *const u32,
) {
    let base = start_slot as usize;
    if base >= 14 {
        return;
    }
    let count = (num_bufs as usize).min(14 - base);
    let bufs_ok = is_valid_slice_range(pp_bufs, count);
    let first_ok = is_valid_slice_range(p_first, count);
    let num_ok = is_valid_slice_range(p_num, count);
    for i in 0..count {
        let s = base + i;
        let rid = if bufs_ok && !pp_bufs.is_null() {
            valid_obj(ptr::read_unaligned(pp_bufs.add(i))).and_then(|v| v.payload.resource_id())
        } else {
            None
        };
        slots[s] = rid.map(|res_id| BoundBufferSlot {
            res_id,
            first_constant: if first_ok && !p_first.is_null() {
                ptr::read_unaligned(p_first.add(i))
            } else {
                0
            },
            num_constants: if num_ok && !p_num.is_null() {
                ptr::read_unaligned(p_num.add(i))
            } else {
                0
            },
        });
    }
}

unsafe fn set_obj_slots<const N: usize>(
    slots: &mut [Option<u64>; N],
    start_slot: u32,
    num: u32,
    pp_objs: *const *mut D3d11ComObject,
) {
    let base = start_slot as usize;
    if base >= N {
        return;
    }
    let count = (num as usize).min(N - base);
    let objs_ok = is_valid_slice_range(pp_objs, count);
    for i in 0..count {
        let s = base + i;
        slots[s] = if objs_ok && !pp_objs.is_null() {
            valid_obj(ptr::read_unaligned(pp_objs.add(i))).map(|v| v.payload.object_id())
        } else {
            None
        };
    }
}

unsafe fn ctx_hs_set_cbvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.hs_cbvs, s, n, pp, ptr::null(), ptr::null());
        });
    }
}
unsafe fn ctx_ds_set_cbvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.ds_cbvs, s, n, pp, ptr::null(), ptr::null());
        });
    }
}
unsafe fn ctx_gs_set_cbvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.gs_cbvs, s, n, pp, ptr::null(), ptr::null());
        });
    }
}
unsafe fn ctx_hs_set_cbvs1_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
    pf: *const u32,
    pn: *const u32,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.hs_cbvs, s, n, pp, pf, pn);
        });
    }
}
unsafe fn ctx_ds_set_cbvs1_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
    pf: *const u32,
    pn: *const u32,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.ds_cbvs, s, n, pp, pf, pn);
        });
    }
}
unsafe fn ctx_gs_set_cbvs1_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
    pf: *const u32,
    pn: *const u32,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.gs_cbvs, s, n, pp, pf, pn);
        });
    }
}
unsafe fn ctx_hs_set_srvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.hs_srvs, s, n, pp);
        });
    }
}
unsafe fn ctx_ds_set_srvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.ds_srvs, s, n, pp);
        });
    }
}
unsafe fn ctx_gs_set_srvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.gs_srvs, s, n, pp);
        });
    }
}
unsafe fn ctx_hs_set_samps_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.hs_samplers, s, n, pp);
        });
    }
}
unsafe fn ctx_ds_set_samps_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.ds_samplers, s, n, pp);
        });
    }
}
unsafe fn ctx_gs_set_samps_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.gs_samplers, s, n, pp);
        });
    }
}

unsafe fn ctx_vs_set_cbvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.vs_cbvs, s, n, pp, ptr::null(), ptr::null());
        });
    }
}
unsafe fn ctx_ps_set_cbvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.ps_cbvs, s, n, pp, ptr::null(), ptr::null());
        });
    }
}
unsafe fn ctx_cs_set_cbvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.cs_cbvs, s, n, pp, ptr::null(), ptr::null());
        });
    }
}
unsafe fn ctx_vs_set_cbvs1_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
    pf: *const u32,
    pn: *const u32,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.vs_cbvs, s, n, pp, pf, pn);
        });
    }
}
unsafe fn ctx_ps_set_cbvs1_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
    pf: *const u32,
    pn: *const u32,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.ps_cbvs, s, n, pp, pf, pn);
        });
    }
}
unsafe fn ctx_cs_set_cbvs1_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
    pf: *const u32,
    pn: *const u32,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_cbv_slots(&mut ctx.cs_cbvs, s, n, pp, pf, pn);
        });
    }
}

unsafe fn ctx_vs_set_srvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.vs_srvs, s, n, pp);
        });
    }
}
unsafe fn ctx_ps_set_srvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.ps_srvs, s, n, pp);
        });
    }
}
unsafe fn ctx_cs_set_srvs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.cs_srvs, s, n, pp);
        });
    }
}
unsafe fn ctx_vs_set_samps_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.vs_samplers, s, n, pp);
        });
    }
}
unsafe fn ctx_ps_set_samps_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.ps_samplers, s, n, pp);
        });
    }
}
unsafe fn ctx_cs_set_samps_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.cs_samplers, s, n, pp);
        });
    }
}
unsafe fn ctx_cs_set_uavs_impl(
    this: *mut D3d11ComObject,
    s: u32,
    n: u32,
    pp: *const *mut D3d11ComObject,
    _p_init_counts: *const u32,
) {
    if let Some(o) = valid_obj(this) {
        with_ctx_state_mut(o, |ctx| {
            set_obj_slots(&mut ctx.cs_uavs, s, n, pp);
        });
    }
}

unsafe fn ctx_update_subresource_impl(
    this: *mut D3d11ComObject,
    p_dst: *mut D3d11ComObject,
    dst_subresource: u32,
    p_dst_box: *const D3d11Box,
    p_src_data: *const c_void,
    src_row_pitch: u32,
    src_depth_pitch: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(dst_obj) = valid_obj(p_dst) else {
        return;
    };
    if !same_device(obj, dst_obj) {
        return;
    }
    let Some(dst_id) = dst_obj.payload.resource_id() else {
        return;
    };
    if !is_valid_ptr(p_src_data) {
        return;
    }
    let s = obj.payload.state();
    let box_opt = is_valid_ptr(p_dst_box).then(|| ptr::read_unaligned(p_dst_box));

    // Deferred context: record an isolated scratch upload in command order without mutating
    // immediate-context cpu_bytes before ExecuteCommandList.
    if let D3d11Payload::DeferredDeviceContext { deferred, .. } = &obj.payload {
        let meta_opt = s
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resources
            .get(&dst_id)
            .map(|r| r.meta.clone());
        let Some(meta) = meta_opt else {
            return;
        };
        let mut d = deferred
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match meta {
            D3d11ResourceMeta::Buffer { desc } => {
                let (left, right) = match box_opt {
                    Some(b) => (b.left.min(desc.byte_width), b.right.min(desc.byte_width)),
                    None => (0, desc.byte_width),
                };
                if right > left {
                    let len = (right - left) as usize;
                    if len > MAX_D3D11_BUFFER_BYTES as usize
                        || !is_valid_slice_range(p_src_data.cast::<u8>(), len)
                    {
                        return;
                    }
                    let bytes = std::slice::from_raw_parts(p_src_data.cast::<u8>(), len).to_vec();
                    let sid = s.alloc_id();
                    d.pending.referenced_res_ids.insert(dst_id);
                    d.dirty_gpu_res_ids.insert(dst_id);
                    d.pending.scratch_uploads.push((sid, bytes, len as u64));
                    d.pending.commands.push(D3d12ExecCommand::CopyBufferRegion {
                        dst_id,
                        dst_offset: u64::from(left),
                        src_id: sid,
                        src_offset: 0,
                        num_bytes: len as u64,
                    });
                }
            }
            D3d11ResourceMeta::Texture3D { desc } => {
                if dst_subresource >= desc.mip_levels.max(1) {
                    return;
                }
                let mip = dst_subresource;
                let mw = mip_dim(desc.width, mip);
                let mh = mip_dim(desc.height, mip);
                let md = mip_dim(desc.depth, mip);
                let (bx, by, bz, bw, bh, bd) = match box_opt {
                    Some(b) => {
                        if b.right <= b.left || b.bottom <= b.top || b.back <= b.front {
                            return;
                        }
                        (
                            b.left.min(mw),
                            b.top.min(mh),
                            b.front.min(md),
                            b.right
                                .saturating_sub(b.left)
                                .min(mw.saturating_sub(b.left)),
                            b.bottom.saturating_sub(b.top).min(mh.saturating_sub(b.top)),
                            b.back
                                .saturating_sub(b.front)
                                .min(md.saturating_sub(b.front)),
                        )
                    }
                    None => (0, 0, 0, mw, mh, md),
                };
                if bw == 0 || bh == 0 || bd == 0 {
                    return;
                }
                let copy_w_bytes = dxgi_format_row_bytes(desc.format, bw) as usize;
                let src_rp = if src_row_pitch == 0 {
                    copy_w_bytes
                } else {
                    src_row_pitch as usize
                };
                let rows = dxgi_format_row_count(desc.format, bh) as usize;
                let src_dp = if src_depth_pitch == 0 {
                    src_rp.saturating_mul(rows)
                } else {
                    src_depth_pitch as usize
                };
                let Some(dst_dp) = copy_w_bytes.checked_mul(rows) else {
                    return;
                };
                let Some(total_upload) = dst_dp.checked_mul(bd as usize) else {
                    return;
                };
                if total_upload > MAX_D3D11_TEXTURE_BYTES {
                    return;
                }
                let Some(mut bytes) = try_alloc_zeroed(total_upload) else {
                    return;
                };
                for z in 0..bd as usize {
                    for y in 0..rows {
                        let Some(s_off) = z
                            .checked_mul(src_dp)
                            .and_then(|v| v.checked_add(y.checked_mul(src_rp)?))
                        else {
                            return;
                        };
                        let Some(s_addr) = (p_src_data as usize).checked_add(s_off) else {
                            return;
                        };
                        let s_ptr = s_addr as *const u8;
                        if !is_valid_slice_range(s_ptr, copy_w_bytes) {
                            return;
                        }
                        let Some(d_off) = z
                            .checked_mul(dst_dp)
                            .and_then(|v| v.checked_add(y.checked_mul(copy_w_bytes)?))
                        else {
                            return;
                        };
                        if range_exceeds(d_off, copy_w_bytes, bytes.len()) {
                            return;
                        }
                        ptr::copy_nonoverlapping(
                            s_ptr,
                            bytes.as_mut_ptr().add(d_off),
                            copy_w_bytes,
                        );
                    }
                }
                let sid = s.alloc_id();
                d.pending.referenced_res_ids.insert(dst_id);
                d.dirty_gpu_res_ids.insert(dst_id);
                d.pending
                    .scratch_uploads
                    .push((sid, bytes, total_upload as u64));
                d.pending
                    .commands
                    .push(D3d12ExecCommand::CopyBufferToTexture {
                        dst_tex_id: dst_id,
                        dst_mip: mip,
                        dst_array_slice: 0,
                        dst_x: bx,
                        dst_y: by,
                        dst_z: bz,
                        src_buf_id: sid,
                        src_offset: 0,
                        row_pitch: copy_w_bytes as u32,
                        width: bw,
                        height: bh,
                        depth: bd,
                    });
            }
            D3d11ResourceMeta::Texture2D { desc } => {
                let total_subs = desc
                    .mip_levels
                    .max(1)
                    .saturating_mul(desc.array_size.max(1));
                if dst_subresource >= total_subs {
                    return;
                }
                let (mip, slice, mw, mh) = resolve_subresource_dims(
                    desc.width,
                    desc.height,
                    desc.mip_levels,
                    desc.format,
                    dst_subresource,
                );
                let (bx, by, bw, bh) = match box_opt {
                    Some(b) => {
                        if b.right <= b.left || b.bottom <= b.top || b.back <= b.front {
                            return;
                        }
                        (
                            b.left.min(mw),
                            b.top.min(mh),
                            b.right
                                .saturating_sub(b.left)
                                .min(mw.saturating_sub(b.left)),
                            b.bottom.saturating_sub(b.top).min(mh.saturating_sub(b.top)),
                        )
                    }
                    None => (0, 0, mw, mh),
                };
                if bw == 0 || bh == 0 {
                    return;
                }
                let copy_w_bytes = dxgi_format_row_bytes(desc.format, bw) as usize;
                let src_rp = if src_row_pitch == 0 {
                    copy_w_bytes
                } else {
                    src_row_pitch as usize
                };
                let rows = dxgi_format_row_count(desc.format, bh) as usize;
                let Some(packed_len) = copy_w_bytes.checked_mul(rows) else {
                    return;
                };
                if packed_len > MAX_D3D11_TEXTURE_BYTES {
                    return;
                }
                let Some(mut bytes) = try_alloc_zeroed(packed_len) else {
                    return;
                };
                for y in 0..rows {
                    let Some(s_off) = y.checked_mul(src_rp) else {
                        return;
                    };
                    let Some(s_addr) = (p_src_data as usize).checked_add(s_off) else {
                        return;
                    };
                    let s_ptr = s_addr as *const u8;
                    if !is_valid_slice_range(s_ptr, copy_w_bytes) {
                        return;
                    }
                    let Some(d_off) = y.checked_mul(copy_w_bytes) else {
                        return;
                    };
                    if range_exceeds(d_off, copy_w_bytes, bytes.len()) {
                        return;
                    }
                    ptr::copy_nonoverlapping(s_ptr, bytes.as_mut_ptr().add(d_off), copy_w_bytes);
                }
                let sid = s.alloc_id();
                d.pending.referenced_res_ids.insert(dst_id);
                d.dirty_gpu_res_ids.insert(dst_id);
                d.pending
                    .scratch_uploads
                    .push((sid, bytes, packed_len as u64));
                d.pending
                    .commands
                    .push(D3d12ExecCommand::CopyBufferToTexture {
                        dst_tex_id: dst_id,
                        dst_mip: mip,
                        dst_array_slice: slice,
                        dst_x: bx,
                        dst_y: by,
                        dst_z: 0,
                        src_buf_id: sid,
                        src_offset: 0,
                        row_pitch: copy_w_bytes as u32,
                        width: bw,
                        height: bh,
                        depth: 1,
                    });
            }
        }
        drop(d);
        s.record_call("ID3D11DeviceContext::UpdateSubresource");
        return;
    }

    // Preserve strict ordering relative to prior queued draws/copies.
    s.flush_immediate_context();

    let mut inner = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(res) = inner.resources.get_mut(&dst_id) else {
        return;
    };
    match res.meta {
        D3d11ResourceMeta::Buffer { desc } => {
            let (left, right) = match box_opt {
                Some(b) => (b.left.min(desc.byte_width), b.right.min(desc.byte_width)),
                None => (0, desc.byte_width),
            };
            if right > left {
                let len = (right - left) as usize;
                if !is_valid_slice_range(p_src_data.cast::<u8>(), len)
                    || (right as usize) > res.cpu_bytes.len()
                {
                    return;
                }
                let src = std::slice::from_raw_parts(p_src_data.cast::<u8>(), len);
                res.cpu_bytes[left as usize..right as usize].copy_from_slice(src);
                res.cpu_dirty = true;
            }
        }
        D3d11ResourceMeta::Texture3D { desc } => {
            if dst_subresource >= desc.mip_levels.max(1) {
                return;
            }
            let mip = dst_subresource;
            let mw = mip_dim(desc.width, mip);
            let mh = mip_dim(desc.height, mip);
            let md = mip_dim(desc.depth, mip);
            let mut base_off = 0usize;
            for m in 0..mip {
                let pmw = mip_dim(desc.width, m);
                let pmh = mip_dim(desc.height, m);
                let pmd = mip_dim(desc.depth, m);
                let prp = dxgi_format_row_bytes(desc.format, pmw) as usize;
                let prows = dxgi_format_row_count(desc.format, pmh) as usize;
                base_off =
                    base_off.saturating_add(prp.saturating_mul(prows).saturating_mul(pmd as usize));
            }
            let dst_rp = dxgi_format_row_bytes(desc.format, mw) as usize;
            let dst_rows = dxgi_format_row_count(desc.format, mh) as usize;
            let dst_dp = dst_rp.saturating_mul(dst_rows);
            let (bx, by, bz, bw, bh, bd) = match box_opt {
                Some(b) => {
                    if b.right <= b.left || b.bottom <= b.top || b.back <= b.front {
                        return;
                    }
                    (
                        b.left.min(mw),
                        b.top.min(mh),
                        b.front.min(md),
                        b.right
                            .saturating_sub(b.left)
                            .min(mw.saturating_sub(b.left)),
                        b.bottom.saturating_sub(b.top).min(mh.saturating_sub(b.top)),
                        b.back
                            .saturating_sub(b.front)
                            .min(md.saturating_sub(b.front)),
                    )
                }
                None => (0, 0, 0, mw, mh, md),
            };
            if bw == 0 || bh == 0 || bd == 0 {
                return;
            }
            let bpp = dxgi_format_byte_size(desc.format) as usize;
            let copy_w_bytes = dxgi_format_row_bytes(desc.format, bw) as usize;
            let src_rp = if src_row_pitch == 0 {
                copy_w_bytes
            } else {
                src_row_pitch as usize
            };
            let rows = dxgi_format_row_count(desc.format, bh) as usize;
            let src_dp = if src_depth_pitch == 0 {
                src_rp.saturating_mul(rows)
            } else {
                src_depth_pitch as usize
            };
            let y0 = dxgi_format_row_offset(desc.format, by) as usize;
            let x0_bytes = (bx as usize).saturating_mul(bpp);
            for z in 0..bd as usize {
                for y in 0..rows {
                    let Some(s_off) = z
                        .checked_mul(src_dp)
                        .and_then(|v| v.checked_add(y.checked_mul(src_rp)?))
                    else {
                        break;
                    };
                    let Some(s_addr) = (p_src_data as usize).checked_add(s_off) else {
                        break;
                    };
                    let s_ptr = s_addr as *const u8;
                    if !is_valid_slice_range(s_ptr, copy_w_bytes) {
                        break;
                    }
                    let Some(d_off) = (bz as usize)
                        .checked_add(z)
                        .and_then(|zz| zz.checked_mul(dst_dp))
                        .and_then(|v| v.checked_add(y0.checked_add(y)?.checked_mul(dst_rp)?))
                        .and_then(|v| v.checked_add(x0_bytes))
                        .and_then(|v| base_off.checked_add(v))
                    else {
                        break;
                    };
                    if range_exceeds(d_off, copy_w_bytes, res.cpu_bytes.len()) {
                        break;
                    }
                    ptr::copy_nonoverlapping(
                        s_ptr,
                        res.cpu_bytes.as_mut_ptr().add(d_off),
                        copy_w_bytes,
                    );
                }
            }
            res.cpu_dirty = true;
        }
        D3d11ResourceMeta::Texture2D { desc } => {
            let total_subs = desc
                .mip_levels
                .max(1)
                .saturating_mul(desc.array_size.max(1));
            if dst_subresource >= total_subs {
                return;
            }
            let (_mip, _slice, mw, mh) = resolve_subresource_dims(
                desc.width,
                desc.height,
                desc.mip_levels,
                desc.format,
                dst_subresource,
            );
            let (base_off, dst_rp, _dp) = subresource_offset_and_pitch(
                desc.width,
                desc.height,
                desc.mip_levels,
                desc.format,
                dst_subresource,
            );
            let (bx, by, bw, bh) = match box_opt {
                Some(b) => {
                    if b.right <= b.left || b.bottom <= b.top || b.back <= b.front {
                        return;
                    }
                    (
                        b.left.min(mw),
                        b.top.min(mh),
                        b.right
                            .saturating_sub(b.left)
                            .min(mw.saturating_sub(b.left)),
                        b.bottom.saturating_sub(b.top).min(mh.saturating_sub(b.top)),
                    )
                }
                None => (0, 0, mw, mh),
            };
            if bw == 0 || bh == 0 {
                return;
            }
            let bpp = dxgi_format_byte_size(desc.format) as usize;
            let copy_w_bytes = dxgi_format_row_bytes(desc.format, bw) as usize;
            let src_rp = if src_row_pitch == 0 {
                copy_w_bytes
            } else {
                src_row_pitch as usize
            };
            let rows = dxgi_format_row_count(desc.format, bh) as usize;
            let y0 = dxgi_format_row_offset(desc.format, by) as usize;
            let x0_bytes = (bx as usize).saturating_mul(bpp);
            for y in 0..rows {
                let Some(s_off) = y.checked_mul(src_rp) else {
                    break;
                };
                let Some(s_addr) = (p_src_data as usize).checked_add(s_off) else {
                    break;
                };
                let s_ptr = s_addr as *const u8;
                if !is_valid_slice_range(s_ptr, copy_w_bytes) {
                    break;
                }
                let Some(d_off) = y0
                    .checked_add(y)
                    .and_then(|yy| yy.checked_mul(dst_rp as usize))
                    .and_then(|v| v.checked_add(x0_bytes))
                    .and_then(|v| base_off.checked_add(v))
                else {
                    break;
                };
                if range_exceeds(d_off, copy_w_bytes, res.cpu_bytes.len()) {
                    break;
                }
                ptr::copy_nonoverlapping(
                    s_ptr,
                    res.cpu_bytes.as_mut_ptr().add(d_off),
                    copy_w_bytes,
                );
            }
            res.cpu_dirty = true;
        }
    }
    drop(inner);
    s.record_call("ID3D11DeviceContext::UpdateSubresource");
}

unsafe fn ctx_map_impl(
    this: *mut D3d11ComObject,
    p_res: *mut D3d11ComObject,
    subresource: u32,
    map_type: u32,
    _map_flags: u32,
    p_mapped: *mut D3d11MappedSubresource,
) -> i32 {
    if !is_valid_mut_ptr(p_mapped) {
        return E_POINTER;
    }
    ptr::write_unaligned(
        p_mapped,
        D3d11MappedSubresource {
            p_data: ptr::null_mut(),
            row_pitch: 0,
            depth_pitch: 0,
        },
    );
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(res_obj) = valid_obj(p_res) else {
        return E_INVALIDARG;
    };
    if !same_device(obj, res_obj) {
        return E_INVALIDARG;
    }
    let Some(rid) = res_obj.payload.resource_id() else {
        return E_INVALIDARG;
    };
    if !matches!(
        map_type,
        D3D11_MAP_READ
            | D3D11_MAP_WRITE
            | D3D11_MAP_READ_WRITE
            | D3D11_MAP_WRITE_DISCARD
            | D3D11_MAP_WRITE_NO_OVERWRITE
    ) {
        return E_INVALIDARG;
    }
    let s = obj.payload.state();

    if let D3d11Payload::DeferredDeviceContext { deferred, .. } = &obj.payload {
        if !matches!(
            map_type,
            D3D11_MAP_WRITE_DISCARD | D3D11_MAP_WRITE_NO_OVERWRITE
        ) {
            return DXGI_ERROR_INVALID_CALL;
        }
        let (rp, dp, len) = {
            let inner = s
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(res) = inner.resources.get(&rid) else {
                return E_INVALIDARG;
            };
            match res.meta {
                D3d11ResourceMeta::Buffer { desc } => {
                    (desc.byte_width, desc.byte_width, desc.byte_width as usize)
                }
                D3d11ResourceMeta::Texture3D { desc } => {
                    if subresource >= desc.mip_levels.max(1) {
                        return E_INVALIDARG;
                    }
                    let mip = subresource;
                    let mw = mip_dim(desc.width, mip);
                    let mh = mip_dim(desc.height, mip);
                    let md = mip_dim(desc.depth, mip);
                    let rp = dxgi_format_row_bytes(desc.format, mw);
                    let dp = rp.saturating_mul(dxgi_format_row_count(desc.format, mh));
                    (rp, dp, (dp as usize).saturating_mul(md as usize))
                }
                D3d11ResourceMeta::Texture2D { desc } => {
                    let total_subs = desc
                        .mip_levels
                        .max(1)
                        .saturating_mul(desc.array_size.max(1));
                    if subresource >= total_subs {
                        return E_INVALIDARG;
                    }
                    let (_off, rp, dp) = subresource_offset_and_pitch(
                        desc.width,
                        desc.height,
                        desc.mip_levels,
                        desc.format,
                        subresource,
                    );
                    (rp, dp, dp as usize)
                }
            }
        };
        if len == 0 || len > MAX_D3D11_TEXTURE_BYTES {
            return E_OUTOFMEMORY;
        }
        let mut d = deferred
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = (rid, subresource);
        let data = if map_type == D3D11_MAP_WRITE_NO_OVERWRITE {
            let mut prev = d.shadow_bytes.get(&key).cloned().unwrap_or_default();
            if prev.len() < len {
                if prev.try_reserve_exact(len - prev.len()).is_err() {
                    return E_OUTOFMEMORY;
                }
                prev.resize(len, 0);
            } else {
                prev.truncate(len);
            }
            prev
        } else {
            let Some(buf) = try_alloc_zeroed(len) else {
                return E_OUTOFMEMORY;
            };
            buf
        };
        let entry = d.pending_maps.entry(key).or_insert(DeferredMapEntry {
            row_pitch: rp,
            data: Vec::new(),
        });
        entry.row_pitch = rp;
        entry.data = data;
        ptr::write_unaligned(
            p_mapped,
            D3d11MappedSubresource {
                p_data: entry.data.as_mut_ptr().cast(),
                row_pitch: rp,
                depth_pitch: dp,
            },
        );
        drop(d);
        s.record_call("ID3D11DeviceContext::Map");
        return S_OK;
    }

    if matches!(map_type, D3D11_MAP_READ | D3D11_MAP_READ_WRITE) {
        s.readback_resource_to_cpu(rid, subresource);
    } else if matches!(map_type, D3D11_MAP_WRITE | D3D11_MAP_WRITE_DISCARD) {
        // Flush pending reads of this resource before CPU overwrites cpu_bytes.
        s.flush_immediate_context();
    }

    let mut inner = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(res) = inner.resources.get_mut(&rid) else {
        return E_INVALIDARG;
    };
    if res.cpu_bytes.is_empty() {
        return E_OUTOFMEMORY;
    }
    res.mapped_mode = Some(map_type);
    let (off, rp, dp) = match res.meta {
        D3d11ResourceMeta::Buffer { desc } => {
            if subresource != 0 {
                res.mapped_mode = None;
                return E_INVALIDARG;
            }
            (0usize, desc.byte_width, desc.byte_width)
        }
        D3d11ResourceMeta::Texture3D { desc } => {
            if subresource >= desc.mip_levels.max(1) {
                res.mapped_mode = None;
                return E_INVALIDARG;
            }
            let mip = subresource;
            let mut off = 0usize;
            for m in 0..mip {
                let pmw = mip_dim(desc.width, m);
                let pmh = mip_dim(desc.height, m);
                let pmd = mip_dim(desc.depth, m);
                let prp = dxgi_format_row_bytes(desc.format, pmw) as usize;
                let prows = dxgi_format_row_count(desc.format, pmh) as usize;
                off = off.saturating_add(prp.saturating_mul(prows).saturating_mul(pmd as usize));
            }
            let mw = mip_dim(desc.width, mip);
            let mh = mip_dim(desc.height, mip);
            let rp = dxgi_format_row_bytes(desc.format, mw);
            let dp = rp.saturating_mul(dxgi_format_row_count(desc.format, mh));
            (off, rp, dp)
        }
        D3d11ResourceMeta::Texture2D { desc } => {
            let total_subs = desc
                .mip_levels
                .max(1)
                .saturating_mul(desc.array_size.max(1));
            if subresource >= total_subs {
                res.mapped_mode = None;
                return E_INVALIDARG;
            }
            subresource_offset_and_pitch(
                desc.width,
                desc.height,
                desc.mip_levels,
                desc.format,
                subresource,
            )
        }
    };
    if off >= res.cpu_bytes.len() {
        res.mapped_mode = None;
        return E_INVALIDARG;
    }
    let ptr_out = res.cpu_bytes.as_mut_ptr().add(off);
    ptr::write_unaligned(
        p_mapped,
        D3d11MappedSubresource {
            p_data: ptr_out.cast(),
            row_pitch: rp,
            depth_pitch: dp,
        },
    );
    drop(inner);
    s.record_call("ID3D11DeviceContext::Map");
    S_OK
}

unsafe fn ctx_unmap_impl(this: *mut D3d11ComObject, p_res: *mut D3d11ComObject, subresource: u32) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(res_obj) = valid_obj(p_res) else {
        return;
    };
    if !same_device(obj, res_obj) {
        return;
    }
    let Some(rid) = res_obj.payload.resource_id() else {
        return;
    };
    let s = obj.payload.state();
    if let D3d11Payload::DeferredDeviceContext { deferred, .. } = &obj.payload {
        let meta_opt = s
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resources
            .get(&rid)
            .map(|r| r.meta.clone());
        let mut d = deferred
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = (rid, subresource);
        if let (Some(map_entry), Some(meta)) = (d.pending_maps.remove(&key), meta_opt) {
            let sid = s.alloc_id();
            let byte_len = map_entry.data.len() as u64;
            d.shadow_bytes.insert(key, map_entry.data.clone());
            d.pending.referenced_res_ids.insert(rid);
            d.dirty_gpu_res_ids.insert(rid);
            d.pending
                .scratch_uploads
                .push((sid, map_entry.data, byte_len));
            match meta {
                D3d11ResourceMeta::Buffer { .. } => {
                    d.pending.commands.push(D3d12ExecCommand::CopyBufferRegion {
                        dst_id: rid,
                        dst_offset: 0,
                        src_id: sid,
                        src_offset: 0,
                        num_bytes: byte_len,
                    });
                }
                D3d11ResourceMeta::Texture3D { desc } => {
                    let mip = subresource.min(desc.mip_levels.max(1).saturating_sub(1));
                    let mw = mip_dim(desc.width, mip);
                    let mh = mip_dim(desc.height, mip);
                    let md = mip_dim(desc.depth, mip);
                    d.pending
                        .commands
                        .push(D3d12ExecCommand::CopyBufferToTexture {
                            dst_tex_id: rid,
                            dst_mip: mip,
                            dst_array_slice: 0,
                            dst_x: 0,
                            dst_y: 0,
                            dst_z: 0,
                            src_buf_id: sid,
                            src_offset: 0,
                            row_pitch: map_entry.row_pitch,
                            width: mw,
                            height: mh,
                            depth: md,
                        });
                }
                D3d11ResourceMeta::Texture2D { desc } => {
                    let (mip, slice, mw, mh) = resolve_subresource_dims(
                        desc.width,
                        desc.height,
                        desc.mip_levels,
                        desc.format,
                        subresource,
                    );
                    d.pending
                        .commands
                        .push(D3d12ExecCommand::CopyBufferToTexture {
                            dst_tex_id: rid,
                            dst_mip: mip,
                            dst_array_slice: slice,
                            dst_x: 0,
                            dst_y: 0,
                            dst_z: 0,
                            src_buf_id: sid,
                            src_offset: 0,
                            row_pitch: map_entry.row_pitch,
                            width: mw,
                            height: mh,
                            depth: 1,
                        });
                }
            }
        }
        drop(d);
        s.record_call("ID3D11DeviceContext::Unmap");
        return;
    }
    let mut inner = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(res) = inner.resources.get_mut(&rid) {
        if let Some(mode) = res.mapped_mode.take() {
            if matches!(
                mode,
                D3D11_MAP_WRITE
                    | D3D11_MAP_READ_WRITE
                    | D3D11_MAP_WRITE_DISCARD
                    | D3D11_MAP_WRITE_NO_OVERWRITE
            ) {
                res.cpu_dirty = true;
            }
        }
    }
    drop(inner);
    s.record_call("ID3D11DeviceContext::Unmap");
}

unsafe fn ctx_copy_resource_impl(
    this: *mut D3d11ComObject,
    p_dst: *mut D3d11ComObject,
    p_src: *mut D3d11ComObject,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let (Some(dst_obj), Some(src_obj)) = (valid_obj(p_dst), valid_obj(p_src)) else {
        return;
    };
    if !same_device(obj, dst_obj) || !same_device(obj, src_obj) {
        return;
    }
    let (Some(dst_id), Some(src_id)) =
        (dst_obj.payload.resource_id(), src_obj.payload.resource_id())
    else {
        return;
    };
    if dst_id == src_id {
        return;
    }
    let s = obj.payload.state();
    let mut inner_guard = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let inner = &mut *inner_guard;
    let (src_is_buf, src_len, src_mips, src_slices) = match inner.resources.get(&src_id) {
        Some(r) => match r.meta {
            D3d11ResourceMeta::Buffer { desc } => (true, desc.byte_width as u64, 1, 1),
            D3d11ResourceMeta::Texture3D { desc } => (false, 0, desc.mip_levels.max(1), 1),
            D3d11ResourceMeta::Texture2D { desc } => {
                (false, 0, desc.mip_levels.max(1), desc.array_size.max(1))
            }
        },
        None => return,
    };
    let mut deferred_guard = match &obj.payload {
        D3d11Payload::DeferredDeviceContext { deferred, .. } => Some(
            deferred
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ),
        D3d11Payload::DeviceContext(_) => None,
        _ => return,
    };
    let (pending, dirty_gpu) = match deferred_guard.as_deref_mut() {
        Some(d) => {
            if ctx_should_skip_for_predication(inner, &d.ctx, s.bridge.vk_device_available()) {
                return;
            }
            (&mut d.pending, Some(&mut d.dirty_gpu_res_ids))
        }
        None => {
            if ctx_should_skip_for_predication(inner, &inner.ctx, s.bridge.vk_device_available()) {
                return;
            }
            (&mut inner.pending, None)
        }
    };
    pending.referenced_res_ids.insert(src_id);
    pending.referenced_res_ids.insert(dst_id);
    if dirty_gpu.is_none() {
        if !s.bridge.vk_device_available() {
            let src_copy = inner
                .resources
                .get(&src_id)
                .filter(|r| !r.gpu_dirty)
                .map(|r| r.cpu_bytes.clone());
            if let (Some(bytes), Some(dst_res)) = (src_copy, inner.resources.get_mut(&dst_id)) {
                let n = bytes.len().min(dst_res.cpu_bytes.len());
                dst_res.cpu_bytes[..n].copy_from_slice(&bytes[..n]);
                dst_res.cpu_dirty = true;
            }
        }
        if let Some(dst_res) = inner.resources.get_mut(&dst_id) {
            dst_res.mark_gpu_dirty_all();
            if s.bridge.vk_device_available() {
                dst_res.cpu_dirty = false;
            }
        }
    } else if let Some(set) = dirty_gpu {
        set.insert(dst_id);
    }
    if src_is_buf {
        pending.commands.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id,
            dst_offset: 0,
            src_id,
            src_offset: 0,
            num_bytes: src_len,
        });
    } else {
        for slice in 0..src_slices {
            for mip in 0..src_mips {
                pending
                    .commands
                    .push(D3d12ExecCommand::CopyTextureToTexture {
                        dst_id,
                        src_id,
                        dst_mip: mip,
                        dst_array_slice: slice,
                        src_mip: mip,
                        src_array_slice: slice,
                    });
            }
        }
    }
    drop(deferred_guard);
    drop(inner_guard);
    s.record_call("ID3D11DeviceContext::CopyResource");
}

#[allow(clippy::too_many_arguments)]
unsafe fn ctx_copy_subresource_region_impl(
    this: *mut D3d11ComObject,
    p_dst: *mut D3d11ComObject,
    dst_subresource: u32,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    p_src: *mut D3d11ComObject,
    src_subresource: u32,
    p_src_box: *const D3d11Box,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let (Some(dst_obj), Some(src_obj)) = (valid_obj(p_dst), valid_obj(p_src)) else {
        return;
    };
    if !same_device(obj, dst_obj) || !same_device(obj, src_obj) {
        return;
    }
    let (Some(dst_id), Some(src_id)) =
        (dst_obj.payload.resource_id(), src_obj.payload.resource_id())
    else {
        return;
    };
    let s = obj.payload.state();
    let mut inner_guard = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let inner = &mut *inner_guard;
    let src_meta = inner.resources.get(&src_id).map(|r| r.meta.clone());
    let dst_meta = inner.resources.get(&dst_id).map(|r| r.meta.clone());
    let (Some(src_m), Some(dst_m)) = (src_meta, dst_meta) else {
        return;
    };
    let box_opt = is_valid_ptr(p_src_box).then(|| ptr::read_unaligned(p_src_box));
    let mut deferred_guard = match &obj.payload {
        D3d11Payload::DeferredDeviceContext { deferred, .. } => Some(
            deferred
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ),
        D3d11Payload::DeviceContext(_) => None,
        _ => return,
    };
    let vk_available = s.bridge.vk_device_available();
    let (pending, dirty_gpu) = match deferred_guard.as_deref_mut() {
        Some(d) => {
            if ctx_should_skip_for_predication(inner, &d.ctx, vk_available) {
                return;
            }
            (&mut d.pending, Some(&mut d.dirty_gpu_res_ids))
        }
        None => {
            if ctx_should_skip_for_predication(inner, &inner.ctx, vk_available) {
                return;
            }
            (&mut inner.pending, None)
        }
    };
    let is_immediate = dirty_gpu.is_none();
    match (src_m, dst_m) {
        (D3d11ResourceMeta::Buffer { desc: sd }, D3d11ResourceMeta::Buffer { desc: dd }) => {
            if src_subresource != 0 || dst_subresource != 0 || dst_y != 0 || dst_z != 0 {
                return;
            }
            let (left, right) = match box_opt {
                Some(b) => {
                    if b.right <= b.left || b.bottom <= b.top || b.back <= b.front {
                        return;
                    }
                    if b.top >= 1 || b.front >= 1 {
                        return;
                    }
                    (b.left.min(sd.byte_width), b.right.min(sd.byte_width))
                }
                None => (0, sd.byte_width),
            };
            if right > left && dst_x < dd.byte_width {
                let num_bytes = (right - left).min(dd.byte_width.saturating_sub(dst_x));
                if num_bytes > 0 {
                    if is_immediate && !vk_available {
                        let slice_opt = inner
                            .resources
                            .get(&src_id)
                            .filter(|r| r.is_sub_readback_valid(0))
                            .and_then(|r| {
                                let start = left as usize;
                                let end = start.saturating_add(num_bytes as usize);
                                r.cpu_bytes.get(start..end).map(<[u8]>::to_vec)
                            });
                        if let (Some(tmp), Some(dst_res)) =
                            (slice_opt, inner.resources.get_mut(&dst_id))
                        {
                            let d_start = dst_x as usize;
                            let d_end = d_start.saturating_add(tmp.len());
                            if d_end <= dst_res.cpu_bytes.len() {
                                dst_res.cpu_bytes[d_start..d_end].copy_from_slice(&tmp);
                            }
                        }
                    }
                    pending.referenced_res_ids.insert(src_id);
                    pending.referenced_res_ids.insert(dst_id);
                    // Preserve any prior cpu_dirty data outside the copied sub-range.
                    mark_res_gpu_dirty(&mut inner.resources, dirty_gpu, dst_id);
                    pending.commands.push(D3d12ExecCommand::CopyBufferRegion {
                        dst_id,
                        dst_offset: u64::from(dst_x),
                        src_id,
                        src_offset: u64::from(left),
                        num_bytes: u64::from(num_bytes),
                    });
                }
            }
        }
        (D3d11ResourceMeta::Texture2D { desc: sd }, D3d11ResourceMeta::Texture2D { desc: dd }) => {
            let src_total_subs = sd.mip_levels.max(1).saturating_mul(sd.array_size.max(1));
            let dst_total_subs = dd.mip_levels.max(1).saturating_mul(dd.array_size.max(1));
            if src_subresource >= src_total_subs || dst_subresource >= dst_total_subs {
                return;
            }
            let (smip, sslice, sw, sh) = resolve_subresource_dims(
                sd.width,
                sd.height,
                sd.mip_levels,
                sd.format,
                src_subresource,
            );
            let (dmip, dslice, dw, dh) = resolve_subresource_dims(
                dd.width,
                dd.height,
                dd.mip_levels,
                dd.format,
                dst_subresource,
            );
            let (sx, sy, sz, ew, eh, ed) = match box_opt {
                Some(b) => {
                    if b.right <= b.left || b.bottom <= b.top || b.back <= b.front {
                        return;
                    }
                    if b.left >= sw || b.top >= sh || b.front >= 1 {
                        return;
                    }
                    let cw = (b.right - b.left).min(sw.saturating_sub(b.left));
                    let ch = (b.bottom - b.top).min(sh.saturating_sub(b.top));
                    let cd = (b.back - b.front).min(1);
                    (b.left, b.top, b.front, cw, ch, cd)
                }
                None => (0, 0, 0, sw, sh, 1),
            };
            if dst_x >= dw || dst_y >= dh || dst_z >= 1 {
                return;
            }
            let ew = ew.min(dw.saturating_sub(dst_x));
            let eh = eh.min(dh.saturating_sub(dst_y));
            if ew == 0 || eh == 0 || ed == 0 {
                return;
            }
            if is_immediate
                && !vk_available
                && dxgi_format_row_bytes(sd.format, 1) == dxgi_format_row_bytes(dd.format, 1)
            {
                let (s_off, s_rp, s_dp) = subresource_offset_and_pitch(
                    sd.width,
                    sd.height,
                    sd.mip_levels,
                    sd.format,
                    src_subresource,
                );
                let (d_off, d_rp, d_dp) = subresource_offset_and_pitch(
                    dd.width,
                    dd.height,
                    dd.mip_levels,
                    dd.format,
                    dst_subresource,
                );
                let is_bc = dxgi_format_is_bc(sd.format);
                let block_bytes = dxgi_format_block_bytes(sd.format) as usize;
                let (x_s_off, x_d_off, copy_row_bytes, y_s_row, y_d_row, copy_rows) = if is_bc {
                    let blocks_w = ew.div_ceil(4) as usize;
                    (
                        (sx / 4) as usize * block_bytes,
                        (dst_x / 4) as usize * block_bytes,
                        blocks_w * block_bytes,
                        dxgi_format_row_offset(sd.format, sy) as usize,
                        dxgi_format_row_offset(dd.format, dst_y) as usize,
                        dxgi_format_row_count(sd.format, eh) as usize,
                    )
                } else {
                    (
                        sx as usize * block_bytes,
                        dst_x as usize * block_bytes,
                        ew as usize * block_bytes,
                        sy as usize,
                        dst_y as usize,
                        eh as usize,
                    )
                };
                let src_sub_opt = inner
                    .resources
                    .get(&src_id)
                    .filter(|r| r.is_sub_readback_valid(src_subresource))
                    .and_then(|r| {
                        r.cpu_bytes
                            .get(s_off..s_off.saturating_add(s_dp as usize))
                            .map(<[u8]>::to_vec)
                    });
                if let (Some(src_sub), Some(dst_res)) =
                    (src_sub_opt, inner.resources.get_mut(&dst_id))
                {
                    let d_end = d_off.saturating_add(d_dp as usize);
                    if d_end <= dst_res.cpu_bytes.len() {
                        for row in 0..copy_rows {
                            let Some(s0) = y_s_row
                                .checked_add(row)
                                .and_then(|r| r.checked_mul(s_rp as usize))
                                .and_then(|v| v.checked_add(x_s_off))
                            else {
                                break;
                            };
                            let Some(d0) = y_d_row
                                .checked_add(row)
                                .and_then(|r| r.checked_mul(d_rp as usize))
                                .and_then(|v| v.checked_add(x_d_off))
                                .and_then(|v| d_off.checked_add(v))
                            else {
                                break;
                            };
                            if s0
                                .checked_add(copy_row_bytes)
                                .is_some_and(|e| e <= src_sub.len())
                                && d0.checked_add(copy_row_bytes).is_some_and(|e| e <= d_end)
                            {
                                dst_res.cpu_bytes[d0..d0 + copy_row_bytes]
                                    .copy_from_slice(&src_sub[s0..s0 + copy_row_bytes]);
                            }
                        }
                    }
                }
            }
            pending.referenced_res_ids.insert(src_id);
            pending.referenced_res_ids.insert(dst_id);
            // Keep dst cpu_dirty intact so untouched pixels/mips/slices upload before this copy.
            mark_res_gpu_dirty(&mut inner.resources, dirty_gpu, dst_id);
            pending
                .commands
                .push(D3d12ExecCommand::CopyTextureToTextureRegion {
                    dst_id,
                    dst_mip: dmip,
                    dst_array_slice: dslice,
                    dst_offset: [dst_x, dst_y, dst_z],
                    src_id,
                    src_mip: smip,
                    src_array_slice: sslice,
                    src_offset: [sx, sy, sz],
                    extent: [ew, eh, ed],
                });
        }
        (D3d11ResourceMeta::Texture3D { desc: sd }, D3d11ResourceMeta::Texture3D { desc: dd }) => {
            let smips = sd.mip_levels.max(1);
            let dmips = dd.mip_levels.max(1);
            if src_subresource >= smips || dst_subresource >= dmips {
                return;
            }
            let sw = mip_dim(sd.width, src_subresource);
            let sh = mip_dim(sd.height, src_subresource);
            let sdepth = mip_dim(sd.depth, src_subresource);
            let dw = mip_dim(dd.width, dst_subresource);
            let dh = mip_dim(dd.height, dst_subresource);
            let ddepth = mip_dim(dd.depth, dst_subresource);
            let (sx, sy, sz, ew, eh, ed) = match box_opt {
                Some(b) => {
                    if b.right <= b.left || b.bottom <= b.top || b.back <= b.front {
                        return;
                    }
                    if b.left >= sw || b.top >= sh || b.front >= sdepth {
                        return;
                    }
                    let cw = (b.right - b.left).min(sw.saturating_sub(b.left));
                    let ch = (b.bottom - b.top).min(sh.saturating_sub(b.top));
                    let cd = (b.back - b.front).min(sdepth.saturating_sub(b.front));
                    (b.left, b.top, b.front, cw, ch, cd)
                }
                None => (0, 0, 0, sw, sh, sdepth),
            };
            if dst_x >= dw || dst_y >= dh || dst_z >= ddepth {
                return;
            }
            let ew = ew.min(dw.saturating_sub(dst_x));
            let eh = eh.min(dh.saturating_sub(dst_y));
            let ed = ed.min(ddepth.saturating_sub(dst_z));
            if ew == 0 || eh == 0 || ed == 0 {
                return;
            }
            if is_immediate
                && !vk_available
                && !dxgi_format_is_bc(sd.format)
                && sd.format == dd.format
            {
                let bpp = dxgi_format_byte_size(sd.format) as usize;
                let (s_off, s_rp, s_dp) = tex3d_subresource_offset_and_pitch(
                    sd.width,
                    sd.height,
                    sd.depth,
                    smips,
                    sd.format,
                    src_subresource,
                );
                let (d_off, d_rp, d_dp) = tex3d_subresource_offset_and_pitch(
                    dd.width,
                    dd.height,
                    dd.depth,
                    dmips,
                    dd.format,
                    dst_subresource,
                );
                let s_total = (s_dp as usize).saturating_mul(sdepth as usize);
                let d_total = (d_dp as usize).saturating_mul(ddepth as usize);
                let src_sub_opt = inner
                    .resources
                    .get(&src_id)
                    .filter(|r| r.is_sub_readback_valid(src_subresource))
                    .and_then(|r| {
                        r.cpu_bytes
                            .get(s_off..s_off.saturating_add(s_total))
                            .map(<[u8]>::to_vec)
                    });
                if let (Some(src_sub), Some(dst_res)) =
                    (src_sub_opt, inner.resources.get_mut(&dst_id))
                {
                    let d_end = d_off.saturating_add(d_total);
                    if d_end <= dst_res.cpu_bytes.len() {
                        let Some(copy_row) = (ew as usize).checked_mul(bpp) else {
                            return;
                        };
                        for z in 0..ed as usize {
                            for y in 0..eh as usize {
                                let Some(s0) = (sz as usize)
                                    .checked_add(z)
                                    .and_then(|zz| zz.checked_mul(s_dp as usize))
                                    .and_then(|v| {
                                        v.checked_add(
                                            (sy as usize)
                                                .checked_add(y)?
                                                .checked_mul(s_rp as usize)?,
                                        )
                                    })
                                    .and_then(|v| v.checked_add((sx as usize).checked_mul(bpp)?))
                                else {
                                    break;
                                };
                                let Some(d0) = (dst_z as usize)
                                    .checked_add(z)
                                    .and_then(|zz| zz.checked_mul(d_dp as usize))
                                    .and_then(|v| {
                                        v.checked_add(
                                            (dst_y as usize)
                                                .checked_add(y)?
                                                .checked_mul(d_rp as usize)?,
                                        )
                                    })
                                    .and_then(|v| v.checked_add((dst_x as usize).checked_mul(bpp)?))
                                    .and_then(|v| d_off.checked_add(v))
                                else {
                                    break;
                                };
                                if s0.checked_add(copy_row).is_some_and(|e| e <= src_sub.len())
                                    && d0.checked_add(copy_row).is_some_and(|e| e <= d_end)
                                {
                                    dst_res.cpu_bytes[d0..d0 + copy_row]
                                        .copy_from_slice(&src_sub[s0..s0 + copy_row]);
                                }
                            }
                        }
                    }
                }
            }
            pending.referenced_res_ids.insert(src_id);
            pending.referenced_res_ids.insert(dst_id);
            mark_res_gpu_dirty(&mut inner.resources, dirty_gpu, dst_id);
            pending
                .commands
                .push(D3d12ExecCommand::CopyTextureToTextureRegion {
                    dst_id,
                    dst_mip: dst_subresource,
                    dst_array_slice: 0,
                    dst_offset: [dst_x, dst_y, dst_z],
                    src_id,
                    src_mip: src_subresource,
                    src_array_slice: 0,
                    src_offset: [sx, sy, sz],
                    extent: [ew, eh, ed],
                });
        }
        _ => {}
    }
    drop(deferred_guard);
    drop(inner_guard);
    s.record_call("ID3D11DeviceContext::CopySubresourceRegion");
}

unsafe fn ctx_draw_impl(this: *mut D3d11ComObject, vertex_count: u32, start_vertex: u32) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let s = obj.payload.state();
    ensure_gfx_pso_and_emit_draw_stats(obj, (vertex_count, 1), |pso_id, bindings| {
        D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings,
            vertex_count,
            instance_count: 1,
            first_vertex: start_vertex,
            first_instance: 0,
        }
    });
    s.record_call("ID3D11DeviceContext::Draw");
}

unsafe fn ctx_draw_indexed_impl(
    this: *mut D3d11ComObject,
    index_count: u32,
    start_index: u32,
    base_vertex: i32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let s = obj.payload.state();
    ensure_gfx_pso_and_emit_draw_stats(obj, (index_count, 1), |pso_id, bindings| {
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id,
            bindings,
            index_count,
            instance_count: 1,
            first_index: start_index,
            vertex_offset: base_vertex,
            first_instance: 0,
        }
    });
    s.record_call("ID3D11DeviceContext::DrawIndexed");
}

unsafe fn ctx_draw_instanced_impl(
    this: *mut D3d11ComObject,
    vertex_count_per_instance: u32,
    instance_count: u32,
    start_vertex: u32,
    start_instance: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let s = obj.payload.state();
    ensure_gfx_pso_and_emit_draw_stats(
        obj,
        (vertex_count_per_instance, instance_count),
        |pso_id, bindings| D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings,
            vertex_count: vertex_count_per_instance,
            instance_count,
            first_vertex: start_vertex,
            first_instance: start_instance,
        },
    );
    s.record_call("ID3D11DeviceContext::DrawInstanced");
}

unsafe fn ctx_draw_indexed_instanced_impl(
    this: *mut D3d11ComObject,
    index_count_per_instance: u32,
    instance_count: u32,
    start_index: u32,
    base_vertex: i32,
    start_instance: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let s = obj.payload.state();
    ensure_gfx_pso_and_emit_draw_stats(
        obj,
        (index_count_per_instance, instance_count),
        |pso_id, bindings| D3d12ExecCommand::DrawIndexedInstanced {
            pso_id,
            bindings,
            index_count: index_count_per_instance,
            instance_count,
            first_index: start_index,
            vertex_offset: base_vertex,
            first_instance: start_instance,
        },
    );
    s.record_call("ID3D11DeviceContext::DrawIndexedInstanced");
}

unsafe fn indirect_arg_buffer_id(
    ctx_obj: &D3d11ComObject,
    p_buffer_for_args: *mut D3d11ComObject,
) -> Option<u64> {
    let arg_obj = valid_obj(p_buffer_for_args)?;
    let D3d11Payload::Buffer { state, id } = &arg_obj.payload else {
        return None;
    };
    if !Arc::ptr_eq(state, ctx_obj.payload.state()) {
        return None;
    }
    Some(*id)
}

unsafe fn ctx_draw_indexed_instanced_indirect_impl(
    this: *mut D3d11ComObject,
    p_buffer_for_args: *mut D3d11ComObject,
    aligned_byte_offset_for_args: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(arg_buf_id) = indirect_arg_buffer_id(obj, p_buffer_for_args) else {
        return;
    };
    let s = obj.payload.state();
    ensure_gfx_pso_and_emit_draw_with_extra_res(obj, Some(arg_buf_id), None, |pso_id, bindings| {
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id,
            bindings,
            arg_buf_id,
            arg_offset: u64::from(aligned_byte_offset_for_args),
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 20,
        }
    });
    s.record_call("ID3D11DeviceContext::DrawIndexedInstancedIndirect");
}

unsafe fn ctx_draw_instanced_indirect_impl(
    this: *mut D3d11ComObject,
    p_buffer_for_args: *mut D3d11ComObject,
    aligned_byte_offset_for_args: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(arg_buf_id) = indirect_arg_buffer_id(obj, p_buffer_for_args) else {
        return;
    };
    let s = obj.payload.state();
    ensure_gfx_pso_and_emit_draw_with_extra_res(obj, Some(arg_buf_id), None, |pso_id, bindings| {
        D3d12ExecCommand::DrawIndirect {
            pso_id,
            bindings,
            arg_buf_id,
            arg_offset: u64::from(aligned_byte_offset_for_args),
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 16,
        }
    });
    s.record_call("ID3D11DeviceContext::DrawInstancedIndirect");
}

unsafe fn emit_compute_dispatch(
    this: *mut D3d11ComObject,
    extra_res_id: Option<u64>,
    call_name: &'static str,
    build_cmd: impl FnOnce(u64, Vec<D3d12ExecBoundSlot>) -> D3d12ExecCommand,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let s = obj.payload.state();
    let mut inner_guard = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let inner = &mut *inner_guard;
    let mut deferred_guard = match &obj.payload {
        D3d11Payload::DeferredDeviceContext { deferred, .. } => Some(
            deferred
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ),
        D3d11Payload::DeviceContext(_) => None,
        _ => return,
    };
    let vk_available = s.bridge.vk_device_available();
    let skip_pred = match deferred_guard.as_deref() {
        Some(d) => ctx_should_skip_for_predication(inner, &d.ctx, vk_available),
        None => ctx_should_skip_for_predication(inner, &inner.ctx, vk_available),
    };
    if skip_pred {
        return;
    }
    let (ctx, pending, dirty_gpu) = match deferred_guard.as_deref_mut() {
        Some(d) => (&mut d.ctx, &mut d.pending, Some(&mut d.dirty_gpu_res_ids)),
        None => (&mut inner.ctx, &mut inner.pending, None),
    };
    let is_deferred = dirty_gpu.is_some();
    let Some(cs_id) = ctx.cs_id else {
        return;
    };
    let pso_id = if let Some(&cached) = inner.cmp_pso_cache.get(&cs_id) {
        if !inner.submitted_cmp_psos.contains(&cached) {
            if let Some(spec) = inner.cmp_pso_specs.get(&cached) {
                pending
                    .pending_cmp_psos
                    .entry(cached)
                    .or_insert_with(|| spec.clone());
            }
        }
        cached
    } else {
        let Some(cs_entry) = inner.cs_shaders.get(&cs_id).cloned() else {
            return;
        };
        let pid = s.alloc_id();
        let spec = D3d12ExecComputePsoSpec {
            id: pid,
            cs_spirv: cs_entry.compiled.spirv.words.clone(),
            bindings: cs_entry.bindings.clone(),
        };
        inner.cmp_pso_cache.insert(cs_id, pid);
        inner.cmp_pso_specs.insert(pid, spec.clone());
        pending.pending_cmp_psos.insert(pid, spec);
        pid
    };
    let cs_bindings = inner
        .cs_shaders
        .get(&cs_id)
        .map(|e| e.bindings.clone())
        .unwrap_or_default();
    let cbvs = ctx.cs_cbvs;
    let srvs = ctx.cs_srvs;
    let samps = ctx.cs_samplers;
    let uavs = ctx.cs_uavs;
    let mut bound = Vec::new();
    collect_bound_slots_for_stage(
        &mut inner.resources,
        &inner.views,
        &inner.samplers,
        pending,
        dirty_gpu,
        &cs_bindings,
        4,
        &cbvs,
        &srvs,
        &samps,
        Some(&uavs),
        &mut bound,
    );
    if let Some(extra_id) = extra_res_id {
        pending.referenced_res_ids.insert(extra_id);
    }
    pending.commands.push(build_cmd(pso_id, bound));
    drop(deferred_guard);
    drop(inner_guard);
    if !is_deferred {
        s.dispatches_recorded.fetch_add(1, Ordering::Relaxed);
        s.pipeline_stats
            .cs_invocations
            .fetch_add(1, Ordering::Relaxed);
    }
    s.record_call(call_name);
}

unsafe fn ctx_dispatch_impl(this: *mut D3d11ComObject, x: u32, y: u32, z: u32) {
    emit_compute_dispatch(
        this,
        None,
        "ID3D11DeviceContext::Dispatch",
        |pso_id, bindings| D3d12ExecCommand::Dispatch {
            pso_id,
            bindings,
            x,
            y,
            z,
        },
    );
}

unsafe fn ctx_dispatch_indirect_impl(
    this: *mut D3d11ComObject,
    p_buffer_for_args: *mut D3d11ComObject,
    aligned_byte_offset_for_args: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(arg_buf_id) = indirect_arg_buffer_id(obj, p_buffer_for_args) else {
        return;
    };
    emit_compute_dispatch(
        this,
        Some(arg_buf_id),
        "ID3D11DeviceContext::DispatchIndirect",
        |pso_id, bindings| D3d12ExecCommand::DispatchIndirect {
            pso_id,
            bindings,
            arg_buf_id,
            arg_offset: u64::from(aligned_byte_offset_for_args),
        },
    );
}

unsafe fn ctx_flush_impl(this: *mut D3d11ComObject) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let s = obj.payload.state();
    // Per Direct3D 11 spec, Flush on a deferred context is a no-op.
    if matches!(obj.payload, D3d11Payload::DeviceContext(_)) {
        s.flush_immediate_context();
    }
    s.record_call("ID3D11DeviceContext::Flush");
}

fn gen_mips_dxbc_pair() -> Option<(&'static [u8], &'static [u8])> {
    static DXBC: OnceLock<Option<(Vec<u8>, Vec<u8>)>> = OnceLock::new();
    DXBC.get_or_init(|| {
        const VS_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut main(uint id : SV_VertexID) {
    VSOut o;
    float2 p = float2((id == 1) ? 3.0 : -1.0, (id == 2) ? -3.0 : 1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return o;
}
"#;
        const PS_HLSL: &str = r#"
Texture2D g_src : register(t0);
SamplerState g_samp : register(s0);
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PSIn i) : SV_Target {
    return g_src.SampleLevel(g_samp, i.uv, 0.0);
}
"#;
        let vs = al_shader::compile_hlsl_to_dxbc(
            VS_HLSL,
            &al_shader::HlslCompileOptions {
                source_name: "gen_mips_vs.hlsl",
                entry_point: "main",
                target: "vs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .ok()?;
        let ps = al_shader::compile_hlsl_to_dxbc(
            PS_HLSL,
            &al_shader::HlslCompileOptions {
                source_name: "gen_mips_ps.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .ok()?;
        Some((vs, ps))
    })
    .as_ref()
    .map(|(v, p)| (v.as_slice(), p.as_slice()))
}

unsafe fn ctx_generate_mips_impl(this: *mut D3d11ComObject, p_srv: *mut D3d11ComObject) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(srv_obj) = valid_obj(p_srv) else {
        return;
    };
    let s = obj.payload.state();
    let vk_available = s.bridge.vk_device_available();
    let mut inner_guard = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let inner = &mut *inner_guard;
    let Some(view) = inner.views.get(&srv_obj.payload.object_id()).cloned() else {
        return;
    };
    let D3d11ViewKind::Srv(srv_desc) = view.kind else {
        return;
    };
    let Some(tex_desc) = inner
        .resources
        .get(&view.resource_id)
        .and_then(|r| match r.meta {
            D3d11ResourceMeta::Texture2D { desc } => Some(desc),
            _ => None,
        })
    else {
        return;
    };
    let total_mips = tex_desc.mip_levels.max(1);
    if total_mips <= 1 || tex_desc.sample_desc.count > 1 || is_depth_dxgi_format(tex_desc.format) {
        return;
    }
    // Skip block-compressed formats that cannot be rendered as color attachments.
    if dxgi_format_is_bc(tex_desc.format) {
        return;
    }
    let (first_mip, mip_count, first_slice, slice_count) =
        srv_subresource_range(&srv_desc, Some(&tex_desc));
    if mip_count <= 1 {
        return;
    }
    let fmt = tex_desc.format;
    let res_id = view.resource_id;

    let mut deferred_guard = match &obj.payload {
        D3d11Payload::DeferredDeviceContext { deferred, .. } => Some(
            deferred
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ),
        D3d11Payload::DeviceContext(_) => None,
        _ => return,
    };
    let (pending, dirty_gpu) = match deferred_guard.as_deref_mut() {
        Some(d) => {
            if ctx_should_skip_for_predication(inner, &d.ctx, vk_available) {
                return;
            }
            (&mut d.pending, Some(&mut d.dirty_gpu_res_ids))
        }
        None => {
            if ctx_should_skip_for_predication(inner, &inner.ctx, vk_available) {
                return;
            }
            (&mut inner.pending, None)
        }
    };
    if dirty_gpu.is_none() && !vk_available {
        if let Some(res) = inner.resources.get_mut(&res_id) {
            generate_mips_cpu_texture2d(
                &mut res.cpu_bytes,
                &tex_desc,
                first_mip,
                mip_count,
                first_slice,
                slice_count,
            );
            res.cpu_dirty = true;
        }
    }
    let Some((vs_dxbc, ps_dxbc)) = gen_mips_dxbc_pair() else {
        if dirty_gpu.is_none() && !vk_available {
            drop(deferred_guard);
            drop(inner_guard);
            s.record_call("ID3D11DeviceContext::GenerateMips");
        }
        return;
    };
    let (pso_id, srv_binding_idx, samp_binding_idx) =
        if let Some(&cached) = inner.gen_mips_pso_cache.get(&fmt) {
            if !inner.submitted_gfx_psos.contains(&cached.0) {
                if let Some(spec) = inner.gfx_pso_specs.get(&cached.0) {
                    pending
                        .pending_gfx_psos
                        .entry(cached.0)
                        .or_insert_with(|| spec.clone());
                }
            }
            cached
        } else {
            let Ok((_, vs_entry)) =
                compile_stage_shader(s, vs_dxbc.as_ptr().cast(), vs_dxbc.len(), "genmips_vs", 0)
            else {
                return;
            };
            let Ok((_, ps_entry)) = compile_stage_shader(
                s,
                ps_dxbc.as_ptr().cast(),
                ps_dxbc.len(),
                "genmips_ps",
                PS_SPIRV_BINDING_OFFSET,
            ) else {
                return;
            };
            let mut combined_bindings = vs_entry.bindings.clone();
            combined_bindings.extend(ps_entry.bindings.iter().copied());
            combined_bindings.sort_by_key(|b| b.spirv_binding);
            combined_bindings.dedup_by_key(|b| b.spirv_binding);
            let srv_b = combined_bindings
                .iter()
                .find(|b| b.kind == 1)
                .map_or(PS_SPIRV_BINDING_OFFSET, |b| b.spirv_binding);
            let smp_b = combined_bindings
                .iter()
                .find(|b| b.kind == 3)
                .map_or(PS_SPIRV_BINDING_OFFSET + 1, |b| b.spirv_binding);
            let new_pso_id = s.alloc_id();
            let spec = D3d12ExecGraphicsPsoSpec {
                id: new_pso_id,
                vs_spirv: vs_entry.compiled.spirv.words.clone(),
                gs_spirv: None,
                as_spirv: None,
                ms_spirv: None,
                ps_spirv: ps_entry.shifted_ps_words.as_ref().map(|w| (**w).clone()),
                bindings: combined_bindings,
                vs_inputs: Vec::new(),
                input_elements: Vec::new(),
                fill_mode: 3, // SOLID
                cull_mode: 1, // NONE
                front_ccw: false,
                depth_bias: 0,
                slope_scaled_depth_bias: 0.0,
                depth_enable: false,
                depth_write: false,
                depth_func: 8, // ALWAYS
                depth_bounds_test_enable: false,
                stencil_enable: false,
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0xFF,
                front_stencil: D3d12ExecStencilOpDesc::default(),
                back_stencil: D3d12ExecStencilOpDesc::default(),
                sample_count: 1,
                depth_clamp_enable: false,
                alpha_to_coverage_enable: false,
                blend_enable: [false; 8],
                src_blend: [2; 8],
                dst_blend: [1; 8],
                blend_op: [1; 8],
                src_blend_alpha: [2; 8],
                dst_blend_alpha: [1; 8],
                blend_op_alpha: [1; 8],
                write_mask: [0x0F; 8],
                num_rts: 1,
                rtv_formats: [fmt, 0, 0, 0, 0, 0, 0, 0],
                dsv_format: 0,
            };
            let entry = (new_pso_id, srv_b, smp_b);
            inner.gen_mips_pso_cache.insert(fmt, entry);
            inner.gfx_pso_specs.insert(new_pso_id, spec.clone());
            pending.pending_gfx_psos.insert(new_pso_id, spec);
            entry
        };

    pending.referenced_res_ids.insert(res_id);
    mark_res_gpu_dirty(&mut inner.resources, dirty_gpu, res_id);

    // Emit downsample draws into temporary 1-mip textures first so the source texture is only
    // transitioned to SHADER_READ_ONLY_OPTIMAL once (avoiding same-image SRV/RTV layout conflicts
    // in per-image layout tracking), then copy all generated mips back into the target texture.
    for slice in first_slice..(first_slice + slice_count) {
        let mut chain: Vec<(u64, u32, u32, u32)> =
            Vec::with_capacity(mip_count.saturating_sub(1) as usize);
        for mip in (first_mip + 1)..(first_mip + mip_count) {
            let mw = mip_dim(tex_desc.width, mip);
            let mh = mip_dim(tex_desc.height, mip);
            let tmp_id = s.alloc_id();
            pending.scratch_textures.push(D3d12ExecResourceSpec {
                id: tmp_id,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: mw,
                    height: mh,
                    mip_levels: 1,
                    dxgi_format: fmt,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            });
            // Always bind a 2D single-slice SRV (view_dimension = 4) matching Texture2D in the PS.
            let (src_tex_id, src_mip, src_slice) = if let Some(&(prev_id, _, _, _)) = chain.last() {
                (prev_id, 0, 0)
            } else {
                (res_id, first_mip, slice)
            };
            let bindings = vec![
                D3d12ExecBoundSlot {
                    spirv_binding: srv_binding_idx,
                    kind: 1,
                    stages: 2,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: src_tex_id,
                        most_detailed_mip: src_mip,
                        mip_levels: 1,
                        dxgi_format: fmt,
                        view_dimension: 4,
                        shader_4_component_mapping: 0x1688,
                        first_array_slice: src_slice,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: samp_binding_idx,
                    kind: 3,
                    stages: 2,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: 0x15, // MIN_MAG_MIP_LINEAR
                        address_u: 3, // CLAMP
                        address_v: 3,
                        address_w: 3,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: 1,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 0.0,
                    },
                },
            ];
            pending
                .commands
                .push(D3d12ExecCommand::SetRenderTargetFormatOverrides {
                    rtv_dxgi_formats: Vec::new(),
                });
            pending.commands.push(D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(tmp_id, 0)],
                dsv: None,
            });
            pending.commands.push(D3d12ExecCommand::SetViewports(vec![[
                0.0, 0.0, mw as f32, mh as f32, 0.0, 1.0,
            ]]));
            pending.commands.push(D3d12ExecCommand::SetScissors(vec![[
                0, 0, mw as i32, mh as i32,
            ]]));
            pending.commands.push(D3d12ExecCommand::SetTopology(4));
            pending
                .commands
                .push(D3d12ExecCommand::SetIndexBuffer(None));
            pending.commands.push(D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            chain.push((tmp_id, mip, mw, mh));
        }
        for (tmp_id, mip, mw, mh) in chain {
            pending
                .commands
                .push(D3d12ExecCommand::CopyTextureToTextureRegion {
                    dst_id: res_id,
                    dst_mip: mip,
                    dst_array_slice: slice,
                    dst_offset: [0, 0, 0],
                    src_id: tmp_id,
                    src_mip: 0,
                    src_array_slice: 0,
                    src_offset: [0, 0, 0],
                    extent: [mw, mh, 1],
                });
        }
    }
    drop(deferred_guard);
    drop(inner_guard);
    s.record_call("ID3D11DeviceContext::GenerateMips");
}

fn remap_scratch_id(id: u64, map: &BTreeMap<u64, u64>) -> u64 {
    map.get(&id).copied().unwrap_or(id)
}

fn clone_and_remap_command(cmd: &D3d12ExecCommand, map: &BTreeMap<u64, u64>) -> D3d12ExecCommand {
    let mut c = cmd.clone();
    match &mut c {
        D3d12ExecCommand::CopyBufferRegion { src_id, dst_id, .. } => {
            *src_id = remap_scratch_id(*src_id, map);
            *dst_id = remap_scratch_id(*dst_id, map);
        }
        D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id,
            dst_tex_id,
            ..
        } => {
            *src_buf_id = remap_scratch_id(*src_buf_id, map);
            *dst_tex_id = remap_scratch_id(*dst_tex_id, map);
        }
        D3d12ExecCommand::CopyTextureToTextureRegion { src_id, dst_id, .. }
        | D3d12ExecCommand::CopyTextureToTexture { src_id, dst_id, .. } => {
            *src_id = remap_scratch_id(*src_id, map);
            *dst_id = remap_scratch_id(*dst_id, map);
        }
        D3d12ExecCommand::ClearTextureRegion { dst_id, .. }
        | D3d12ExecCommand::FillBuffer { dst_id, .. } => {
            *dst_id = remap_scratch_id(*dst_id, map);
        }
        D3d12ExecCommand::SetRenderTargets { rtvs, dsv } => {
            for rt in rtvs {
                rt.resource_id = remap_scratch_id(rt.resource_id, map);
            }
            if let Some(dt) = dsv {
                dt.resource_id = remap_scratch_id(dt.resource_id, map);
            }
        }
        D3d12ExecCommand::DrawInstanced { bindings, .. }
        | D3d12ExecCommand::DrawIndexedInstanced { bindings, .. }
        | D3d12ExecCommand::Dispatch { bindings, .. } => {
            for slot in bindings {
                match &mut slot.payload {
                    D3d12ExecResolvedBinding::TextureSrv { resource_id, .. }
                    | D3d12ExecResolvedBinding::StorageImage { resource_id, .. }
                    | D3d12ExecResolvedBinding::UniformBuffer { resource_id, .. }
                    | D3d12ExecResolvedBinding::StorageBuffer { resource_id, .. }
                    | D3d12ExecResolvedBinding::TexelBuffer { resource_id, .. } => {
                        *resource_id = remap_scratch_id(*resource_id, map);
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    c
}

unsafe fn ctx_execute_command_list_impl(
    this: *mut D3d11ComObject,
    p_command_list: *mut D3d11ComObject,
    restore_context_state: i32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(cl_obj) = valid_obj(p_command_list) else {
        return;
    };
    let D3d11Payload::CommandList(cl) = &cl_obj.payload else {
        return;
    };
    // Per Direct3D 11 spec, ExecuteCommandList is only valid on the immediate context.
    if !matches!(obj.payload, D3d11Payload::DeviceContext(_)) {
        return;
    }
    let s = Arc::clone(obj.payload.state());
    // Flush prior immediate-context reads before a command list overwrites any referenced
    // resource so write-after-read ordering holds across command-list boundaries.
    let needs_flush = {
        let inner = s
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        !inner.pending.commands.is_empty()
            && cl
                .dirty_gpu_res_ids
                .iter()
                .any(|rid| inner.pending.referenced_res_ids.contains(rid))
    };
    if needs_flush {
        s.flush_immediate_context();
    }
    let mut inner = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let saved_ctx = if restore_context_state != 0 {
        Some(inner.ctx.clone())
    } else {
        None
    };

    // Remap every scratch upload buffer and temporary texture ID so a recorded ID3D11CommandList
    // can be executed more than once safely.
    let mut id_map = BTreeMap::new();
    for (old_sid, data, size) in &cl.pending.scratch_uploads {
        let new_sid = s.alloc_id();
        id_map.insert(*old_sid, new_sid);
        inner
            .pending
            .scratch_uploads
            .push((new_sid, data.clone(), *size));
    }
    for tex_spec in &cl.pending.scratch_textures {
        let new_tid = s.alloc_id();
        id_map.insert(tex_spec.id, new_tid);
        let mut remapped_spec = tex_spec.clone();
        remapped_spec.id = new_tid;
        inner.pending.scratch_textures.push(remapped_spec);
    }

    inner
        .pending
        .referenced_res_ids
        .extend(cl.pending.referenced_res_ids.iter().copied());
    for (pid, spec) in &cl.pending.pending_gfx_psos {
        if !inner.submitted_gfx_psos.contains(pid) {
            inner
                .pending
                .pending_gfx_psos
                .entry(*pid)
                .or_insert_with(|| spec.clone());
        }
    }
    for (pid, tp) in &cl.pending.pending_gfx_pso_tess {
        if !inner.submitted_gfx_psos.contains(pid) {
            inner
                .pending
                .pending_gfx_pso_tess
                .entry(*pid)
                .or_insert_with(|| tp.clone());
        }
    }
    for (pid, spec) in &cl.pending.pending_cmp_psos {
        if !inner.submitted_cmp_psos.contains(pid) {
            inner
                .pending
                .pending_cmp_psos
                .entry(*pid)
                .or_insert_with(|| spec.clone());
        }
    }
    for cmd in &cl.pending.commands {
        inner
            .pending
            .commands
            .push(clone_and_remap_command(cmd, &id_map));
    }
    for rid in &cl.dirty_gpu_res_ids {
        if let Some(res) = inner.resources.get_mut(rid) {
            res.mark_gpu_dirty_all();
        }
    }

    if let Some(prev) = saved_ctx {
        inner.ctx = prev;
    } else {
        inner.ctx = ImmediateContextState {
            sample_mask: u32::MAX,
            blend_factor: [1.0; 4],
            topology: 4,
            ..ImmediateContextState::default()
        };
    }
    drop(inner);
    s.record_call("ID3D11DeviceContext::ExecuteCommandList");
}

unsafe fn ctx_finish_command_list_impl(
    this: *mut D3d11ComObject,
    restore_deferred_context_state: i32,
    pp_command_list: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_command_list) {
        *pp_command_list = ptr::null_mut();
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let D3d11Payload::DeferredDeviceContext { state, deferred } = &obj.payload else {
        return DXGI_ERROR_INVALID_CALL;
    };
    let mut d = deferred
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let pending = std::mem::take(&mut d.pending);
    let dirty_gpu_res_ids = std::mem::take(&mut d.dirty_gpu_res_ids);
    d.pending_maps.clear();
    d.shadow_bytes.clear();
    if restore_deferred_context_state == 0 {
        d.ctx = ImmediateContextState {
            sample_mask: u32::MAX,
            blend_factor: [1.0; 4],
            topology: 4,
            ..ImmediateContextState::default()
        };
    }
    drop(d);
    if is_valid_mut_ptr(pp_command_list) {
        let cl = Arc::new(D3d11CommandListData {
            id: state.alloc_id(),
            state: Arc::clone(state),
            flags: deferred.flags,
            pending,
            dirty_gpu_res_ids,
        });
        *pp_command_list = alloc_obj(D3d11Payload::CommandList(cl)).cast();
    }
    state.record_call("ID3D11DeviceContext::FinishCommandList");
    S_OK
}

unsafe fn ctx_get_context_flags_impl(this: *mut D3d11ComObject) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    match &obj.payload {
        D3d11Payload::DeferredDeviceContext { deferred, .. } => deferred.flags,
        D3d11Payload::CommandList(cl) => cl.flags,
        _ => 0,
    }
}

const D3D12_QUERY_TYPE_OCCLUSION_VAL: u32 = 0;

fn is_begin_end_query_type(qtype: u32) -> bool {
    !matches!(qtype, D3D11_QUERY_EVENT | D3D11_QUERY_TIMESTAMP)
}

unsafe fn ctx_begin_impl(this: *mut D3d11ComObject, p_async: *mut D3d11ComObject) {
    let (Some(obj), Some(qobj)) = (valid_obj(this), valid_obj(p_async)) else {
        return;
    };
    let s = obj.payload.state();
    let qid = qobj.payload.object_id();
    let stats_snap = s.pipeline_stats.snapshot();
    let mut create_heap: Option<(u64, u32)> = None;
    {
        let mut inner = s
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(q) = inner.queries.get_mut(&qid) else {
            return;
        };
        if !is_begin_end_query_type(q.desc.query) {
            return;
        }
        q.begun = true;
        q.ended = false;
        q.has_gpu_result = false;
        q.last_result = 0;
        q.timestamp_value = 0;
        if q.desc.query == D3D11_QUERY_PIPELINE_STATISTICS {
            q.stats_start = stats_snap;
            q.stats_result = D3d11QueryDataPipelineStatistics::default();
        }
        let is_occ = matches!(
            q.desc.query,
            D3D11_QUERY_OCCLUSION | D3D11_QUERY_OCCLUSION_PREDICATE
        );
        if is_occ {
            if q.query_heap_id == 0 {
                q.query_heap_id = s.alloc_id();
            }
            if q.result_buf_id == 0 {
                q.result_buf_id = s.alloc_id();
            }
            let heap_id = q.query_heap_id;
            let buf_id = q.result_buf_id;
            let need_heap = !q.heap_created;
            if need_heap {
                q.heap_created = true;
                create_heap = Some((heap_id, D3D12_QUERY_TYPE_OCCLUSION_VAL));
            }
            inner
                .resources
                .entry(buf_id)
                .or_insert_with(|| D3d11ResourceEntry {
                    meta: D3d11ResourceMeta::Buffer {
                        desc: D3d11BufferDesc {
                            byte_width: 16,
                            usage: 3, // STAGING
                            bind_flags: 0,
                            cpu_access_flags: 0x0002_0000, // READ
                            misc_flags: 0,
                            structure_byte_stride: 0,
                        },
                    },
                    spec: D3d12ExecResourceSpec {
                        id: buf_id,
                        kind: D3d12ExecResourceKind::Buffer {
                            size_bytes: 16,
                            is_upload: false,
                            is_readback: true,
                        },
                        placed_heap: None,
                    },
                    cpu_bytes: vec![0u8; 16],
                    cpu_dirty: false,
                    gpu_dirty: true,
                    readback_valid_subs: BTreeSet::new(),
                    eviction_priority: 0,
                    mapped_mode: None,
                });
            if let Some(res) = inner.resources.get_mut(&buf_id) {
                res.mark_gpu_dirty_all();
            }
        }
    }
    if let Some((heap_id, qtype)) = create_heap {
        if s.bridge.vk_device_available() {
            let ok = s.bridge.create_d3d11_query_heap(heap_id, qtype, 1);
            if !ok {
                let mut inner = s
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(q) = inner.queries.get_mut(&qid) {
                    q.heap_created = false;
                }
            }
        }
    }
    let mut inner_guard = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let inner = &mut *inner_guard;
    let mut deferred_guard = match &obj.payload {
        D3d11Payload::DeferredDeviceContext { deferred, .. } => Some(
            deferred
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ),
        D3d11Payload::DeviceContext(_) => None,
        _ => return,
    };
    let pending = match deferred_guard.as_deref_mut() {
        Some(d) => &mut d.pending,
        None => &mut inner.pending,
    };
    if let Some(q) = inner.queries.get(&qid) {
        if q.heap_created
            && q.query_heap_id != 0
            && matches!(
                q.desc.query,
                D3D11_QUERY_OCCLUSION | D3D11_QUERY_OCCLUSION_PREDICATE
            )
        {
            pending.commands.push(D3d12ExecCommand::BeginQuery {
                query_heap_id: q.query_heap_id,
                query_type: D3D12_QUERY_TYPE_OCCLUSION_VAL,
                index: 0,
            });
        }
    }
}

unsafe fn ctx_end_impl(this: *mut D3d11ComObject, p_async: *mut D3d11ComObject) {
    let (Some(obj), Some(qobj)) = (valid_obj(this), valid_obj(p_async)) else {
        return;
    };
    let s = obj.payload.state();
    let qid = qobj.payload.object_id();
    let now_ns = s.timestamp_origin.elapsed().as_nanos() as u64;
    let mut inner_guard = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let inner = &mut *inner_guard;
    let end_info = if let Some(q) = inner.queries.get_mut(&qid) {
        if is_begin_end_query_type(q.desc.query) && !q.begun {
            return;
        }
        q.ended = true;
        match q.desc.query {
            D3D11_QUERY_TIMESTAMP => {
                q.timestamp_value = now_ns;
                None
            }
            D3D11_QUERY_TIMESTAMP_DISJOINT => {
                q.disjoint_result = D3d11QueryDataTimestampDisjoint {
                    frequency: D3D11_TIMESTAMP_FREQUENCY_HZ,
                    disjoint: 0,
                };
                None
            }
            D3D11_QUERY_PIPELINE_STATISTICS => {
                q.stats_result = s.pipeline_stats.delta_since(q.stats_start);
                None
            }
            D3D11_QUERY_OCCLUSION | D3D11_QUERY_OCCLUSION_PREDICATE
                if q.heap_created && q.query_heap_id != 0 && q.result_buf_id != 0 =>
            {
                Some((q.query_heap_id, q.result_buf_id))
            }
            _ => None,
        }
    } else {
        None
    };
    if let Some((heap_id, buf_id)) = end_info {
        let mut deferred_guard = match &obj.payload {
            D3d11Payload::DeferredDeviceContext { deferred, .. } => Some(
                deferred
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            ),
            D3d11Payload::DeviceContext(_) => None,
            _ => return,
        };
        let pending = match deferred_guard.as_deref_mut() {
            Some(d) => &mut d.pending,
            None => &mut inner.pending,
        };
        pending.referenced_res_ids.insert(buf_id);
        pending.commands.push(D3d12ExecCommand::EndQuery {
            query_heap_id: heap_id,
            query_type: D3D12_QUERY_TYPE_OCCLUSION_VAL,
            index: 0,
        });
        pending.commands.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: heap_id,
            query_type: D3D12_QUERY_TYPE_OCCLUSION_VAL,
            start_index: 0,
            num_queries: 1,
            dst_res_id: buf_id,
            aligned_dst_offset: 0,
        });
    }
}

unsafe fn ctx_get_data_impl(
    this: *mut D3d11ComObject,
    p_async: *mut D3d11ComObject,
    p_data: *mut c_void,
    data_size: u32,
    flags: u32,
) -> i32 {
    let (Some(obj), Some(qobj)) = (valid_obj(this), valid_obj(p_async)) else {
        return E_INVALIDARG;
    };
    let s = obj.payload.state();
    let qid = qobj.payload.object_id();
    let (ended, qtype, buf_id, has_gpu, cached_val, ts_val, disjoint_val, stats_val, buf_ready) = {
        let inner = s
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(q) = inner.queries.get(&qid) else {
            return E_INVALIDARG;
        };
        let ready = q.result_buf_id != 0
            && inner
                .resources
                .get(&q.result_buf_id)
                .is_some_and(|r| r.is_sub_readback_valid(0));
        (
            q.ended,
            q.desc.query,
            if q.heap_created { q.result_buf_id } else { 0 },
            q.has_gpu_result,
            q.last_result,
            q.timestamp_value,
            q.disjoint_result,
            q.stats_result,
            ready,
        )
    };
    let expected_size = query_data_size(qtype);
    if expected_size == 0 {
        return E_INVALIDARG;
    }
    if p_data.is_null() {
        if data_size != 0 {
            return E_INVALIDARG;
        }
    } else if !is_valid_mut_ptr(p_data) || data_size < expected_size {
        return E_INVALIDARG;
    }
    if !ended {
        return S_FALSE;
    }
    let val = if matches!(
        qtype,
        D3D11_QUERY_OCCLUSION | D3D11_QUERY_OCCLUSION_PREDICATE
    ) {
        if has_gpu {
            cached_val
        } else if buf_id != 0 {
            let do_not_flush = (flags & D3D11_ASYNC_GETDATA_DONOTFLUSH) != 0;
            if do_not_flush && s.bridge.vk_device_available() && !buf_ready {
                return S_FALSE;
            }
            if !do_not_flush {
                s.readback_resource_to_cpu(buf_id, 0);
            }
            let mut inner = s
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sample_count = inner
                .resources
                .get(&buf_id)
                .and_then(|r| {
                    r.cpu_bytes
                        .get(..8)
                        .and_then(|b| b.try_into().ok())
                        .map(u64::from_le_bytes)
                })
                .unwrap_or(0);
            if let Some(q) = inner.queries.get_mut(&qid) {
                q.last_result = sample_count;
                q.has_gpu_result = true;
            }
            sample_count
        } else {
            0
        }
    } else {
        1
    };
    if is_valid_mut_ptr(p_data) && data_size > 0 {
        ptr::write_bytes(p_data.cast::<u8>(), 0, data_size as usize);
        match qtype {
            D3D11_QUERY_EVENT => {
                ptr::write_unaligned(p_data.cast::<u32>(), 1);
            }
            D3D11_QUERY_OCCLUSION => {
                ptr::write_unaligned(p_data.cast::<u64>(), val);
            }
            D3D11_QUERY_TIMESTAMP => {
                ptr::write_unaligned(p_data.cast::<u64>(), ts_val);
            }
            D3D11_QUERY_TIMESTAMP_DISJOINT => {
                ptr::write_unaligned(
                    p_data.cast::<D3d11QueryDataTimestampDisjoint>(),
                    disjoint_val,
                );
            }
            D3D11_QUERY_PIPELINE_STATISTICS => {
                ptr::write_unaligned(p_data.cast::<D3d11QueryDataPipelineStatistics>(), stats_val);
            }
            D3D11_QUERY_OCCLUSION_PREDICATE => {
                ptr::write_unaligned(p_data.cast::<u32>(), u32::from(val > 0));
            }
            q if is_so_statistics_type(q) => {
                ptr::write_unaligned(
                    p_data.cast::<D3d11QueryDataSoStatistics>(),
                    D3d11QueryDataSoStatistics::default(),
                );
            }
            q if is_so_overflow_predicate_type(q) => {
                ptr::write_unaligned(p_data.cast::<u32>(), 0);
            }
            _ => return E_INVALIDARG,
        }
    }
    S_OK
}

unsafe fn ctx_set_predication_impl(
    this: *mut D3d11ComObject,
    p_predicate: *mut D3d11ComObject,
    predicate_value: i32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let s = obj.payload.state();
    if p_predicate.is_null() {
        with_ctx_state_mut(obj, |ctx| {
            ctx.predicate_id = None;
            ctx.predicate_value = false;
        });
        s.record_call("ID3D11DeviceContext::SetPredication");
        return;
    }
    let Some(pred_obj) = valid_obj(p_predicate) else {
        return;
    };
    let D3d11Payload::Query {
        state: pred_state,
        id: pred_id,
        is_predicate: true,
    } = &pred_obj.payload
    else {
        return;
    };
    if !Arc::ptr_eq(pred_state, s) {
        return;
    }
    let pid = *pred_id;
    let exists = s
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .queries
        .get(&pid)
        .is_some_and(|q| q.is_predicate);
    if !exists {
        return;
    }
    with_ctx_state_mut(obj, |ctx| {
        ctx.predicate_id = Some(pid);
        ctx.predicate_value = predicate_value != 0;
    });
    s.record_call("ID3D11DeviceContext::SetPredication");
}

unsafe fn ctx_get_predication_impl(
    this: *mut D3d11ComObject,
    pp_predicate: *mut *mut c_void,
    p_predicate_value: *mut i32,
) {
    if is_valid_mut_ptr(pp_predicate) {
        *pp_predicate = ptr::null_mut();
    }
    if is_valid_mut_ptr(p_predicate_value) {
        *p_predicate_value = 0;
    }
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let s = obj.payload.state();
    let (pred_id, pred_val) = {
        let inner = s
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &obj.payload {
            D3d11Payload::DeferredDeviceContext { deferred, .. } => {
                let d = deferred
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                (d.ctx.predicate_id, d.ctx.predicate_value)
            }
            D3d11Payload::DeviceContext(_) => (inner.ctx.predicate_id, inner.ctx.predicate_value),
            _ => return,
        }
    };
    if is_valid_mut_ptr(p_predicate_value) {
        *p_predicate_value = i32::from(pred_val);
    }
    if is_valid_mut_ptr(pp_predicate) {
        if let Some(id) = pred_id {
            let valid = s
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .queries
                .get(&id)
                .is_some_and(|q| q.is_predicate);
            if valid {
                *pp_predicate = alloc_obj(D3d11Payload::Query {
                    state: Arc::clone(s),
                    id,
                    is_predicate: true,
                })
                .cast();
            }
        }
    }
}

unsafe fn ctx_clear_state_impl(this: *mut D3d11ComObject) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    with_ctx_state_mut(obj, |ctx| {
        *ctx = ImmediateContextState {
            sample_mask: u32::MAX,
            blend_factor: [1.0; 4],
            topology: 4,
            ..ImmediateContextState::default()
        };
    });
}

unsafe fn ctx_get_type_impl(this: *mut D3d11ComObject) -> u32 {
    match valid_obj(this).map(|o| &o.payload) {
        Some(D3d11Payload::DeferredDeviceContext { .. }) => D3D11_DEVICE_CONTEXT_DEFERRED,
        _ => D3D11_DEVICE_CONTEXT_IMMEDIATE,
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn ctx_copy_subresource_region1_impl(
    this: *mut D3d11ComObject,
    p_dst: *mut D3d11ComObject,
    dst_sub: u32,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    p_src: *mut D3d11ComObject,
    src_sub: u32,
    p_src_box: *const D3d11Box,
    _copy_flags: u32,
) {
    ctx_copy_subresource_region_impl(
        this, p_dst, dst_sub, dst_x, dst_y, dst_z, p_src, src_sub, p_src_box,
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn ctx_update_subresource1_impl(
    this: *mut D3d11ComObject,
    p_dst: *mut D3d11ComObject,
    dst_sub: u32,
    p_dst_box: *const D3d11Box,
    p_src_data: *const c_void,
    src_row_pitch: u32,
    src_depth_pitch: u32,
    _copy_flags: u32,
) {
    ctx_update_subresource_impl(
        this,
        p_dst,
        dst_sub,
        p_dst_box,
        p_src_data,
        src_row_pitch,
        src_depth_pitch,
    );
}

// ---- ABI Thunks & Vtables ----

d11p_abi_fn!(d_qi(this: *mut D3d11ComObject, r: *const Guid, p: *mut *mut c_void) -> i32 => qi_impl);
d11p_abi_fn!(d_ar(this: *mut D3d11ComObject) -> u32 => add_ref_impl);
d11p_abi_fn!(d_rl(this: *mut D3d11ComObject) -> u32 => release_impl);
d11p_abi_fn!(d_s_hr(this: *mut D3d11ComObject) -> i32 => stub_hr_impl);
d11p_abi_fn!(d_s_ni(this: *mut D3d11ComObject) -> i32 => stub_notimpl_impl);
d11p_abi_fn!(d_s_vd(this: *mut D3d11ComObject) => stub_void_impl);
d11p_abi_fn!(d_ch_dev(this: *mut D3d11ComObject, pp: *mut *mut c_void) => child_get_device_impl);
d11p_abi_fn!(d_get_pd(this: *mut D3d11ComObject, g: *const Guid, s: *mut u32, p: *mut c_void) -> i32 => get_private_data_impl);
d11p_abi_fn!(d_set_pd(this: *mut D3d11ComObject, g: *const Guid, s: u32, p: *const c_void) -> i32 => set_private_data_impl);
d11p_abi_fn!(d_set_pdi(this: *mut D3d11ComObject, g: *const Guid, p: *const c_void) -> i32 => set_private_data_iface_impl);

d11p_abi_fn!(dx_parent(this: *mut D3d11ComObject, r: *const Guid, p: *mut *mut c_void) -> i32 => dxgi_dev_get_parent_impl);
d11p_abi_fn!(dx_adapter(this: *mut D3d11ComObject, p: *mut *mut c_void) -> i32 => dxgi_dev_get_adapter_impl);
d11p_abi_fn!(dx_set_lat(this: *mut D3d11ComObject, m: u32) -> i32 => dxgi_dev_set_max_latency_impl);
d11p_abi_fn!(dx_get_lat(this: *mut D3d11ComObject, p: *mut u32) -> i32 => dxgi_dev_get_max_latency_impl);
d11p_abi_fn!(dx_set_prio(this: *mut D3d11ComObject, pr: i32) -> i32 => dxgi_dev_set_priority_impl);
d11p_abi_fn!(dx_get_prio(this: *mut D3d11ComObject, p: *mut i32) -> i32 => dxgi_dev_get_priority_impl);
d11p_abi_fn!(dx_trim(this: *mut D3d11ComObject) => dxgi_dev_trim_impl);

d11p_abi_fn!(r_type(this: *mut D3d11ComObject, p: *mut u32) => res_get_type_impl);
d11p_abi_fn!(r_set_ev(this: *mut D3d11ComObject, v: u32) => res_set_eviction_impl);
d11p_abi_fn!(r_get_ev(this: *mut D3d11ComObject) -> u32 => res_get_eviction_impl);
d11p_abi_fn!(b_desc(this: *mut D3d11ComObject, p: *mut D3d11BufferDesc) => buffer_get_desc_impl);
d11p_abi_fn!(t2_desc(this: *mut D3d11ComObject, p: *mut D3d11Texture2dDesc) => tex2d_get_desc_impl);
d11p_abi_fn!(t2_desc1(this: *mut D3d11ComObject, p: *mut D3d11Texture2dDesc1) => tex2d_get_desc1_impl);
d11p_abi_fn!(t3_desc(this: *mut D3d11ComObject, p: *mut D3d11Texture3dDesc) => tex3d_get_desc_impl);
d11p_abi_fn!(sf_desc(this: *mut D3d11ComObject, p: *mut DxgiSurfaceDesc) -> i32 => dxgi_surface_get_desc_impl);
d11p_abi_fn!(sf_dev(this: *mut D3d11ComObject, r: *const Guid, p: *mut *mut c_void) -> i32 => dxgi_surface_get_device_impl);
d11p_abi_fn!(v_res(this: *mut D3d11ComObject, pp: *mut *mut c_void) => view_get_resource_impl);
d11p_abi_fn!(rtv_desc(this: *mut D3d11ComObject, p: *mut D3d11RenderTargetViewDesc) => rtv_get_desc_impl);
d11p_abi_fn!(srv_desc(this: *mut D3d11ComObject, p: *mut D3d11ShaderResourceViewDesc) => srv_get_desc_impl);
d11p_abi_fn!(dsv_desc(this: *mut D3d11ComObject, p: *mut D3d11DepthStencilViewDesc) => dsv_get_desc_impl);
d11p_abi_fn!(uav_desc(this: *mut D3d11ComObject, p: *mut D3d11UnorderedAccessViewDesc) => uav_get_desc_impl);
d11p_abi_fn!(sm_desc(this: *mut D3d11ComObject, p: *mut D3d11SamplerDesc) => sampler_get_desc_impl);
d11p_abi_fn!(rs_desc(this: *mut D3d11ComObject, p: *mut D3d11RasterizerDesc) => rs_get_desc_impl);
d11p_abi_fn!(bl_desc(this: *mut D3d11ComObject, p: *mut D3d11BlendDesc) => blend_get_desc_impl);
d11p_abi_fn!(ds_desc(this: *mut D3d11ComObject, p: *mut D3d11DepthStencilDesc) => ds_get_desc_impl);
d11p_abi_fn!(q_size(this: *mut D3d11ComObject) -> u32 => query_get_data_size_impl);
d11p_abi_fn!(q_desc(this: *mut D3d11ComObject, p: *mut D3d11QueryDesc) => query_get_desc_impl);

d11p_abi_fn!(dv_buf(this: *mut D3d11ComObject, d: *const D3d11BufferDesc, i: *const D3d11SubresourceData, pp: *mut *mut c_void) -> i32 => dev_create_buffer_impl);
d11p_abi_fn!(dv_t2d(this: *mut D3d11ComObject, d: *const D3d11Texture2dDesc, i: *const D3d11SubresourceData, pp: *mut *mut c_void) -> i32 => dev_create_texture2d_impl);
d11p_abi_fn!(dv_t3d(this: *mut D3d11ComObject, d: *const D3d11Texture3dDesc, i: *const D3d11SubresourceData, pp: *mut *mut c_void) -> i32 => dev_create_texture3d_impl);
d11p_abi_fn!(dv_srv(this: *mut D3d11ComObject, r: *mut D3d11ComObject, d: *const D3d11ShaderResourceViewDesc, pp: *mut *mut c_void) -> i32 => dev_create_srv_impl);
d11p_abi_fn!(dv_uav(this: *mut D3d11ComObject, r: *mut D3d11ComObject, d: *const D3d11UnorderedAccessViewDesc, pp: *mut *mut c_void) -> i32 => dev_create_uav_impl);
d11p_abi_fn!(dv_rtv(this: *mut D3d11ComObject, r: *mut D3d11ComObject, d: *const D3d11RenderTargetViewDesc, pp: *mut *mut c_void) -> i32 => dev_create_rtv_impl);
d11p_abi_fn!(dv_dsv(this: *mut D3d11ComObject, r: *mut D3d11ComObject, d: *const D3d11DepthStencilViewDesc, pp: *mut *mut c_void) -> i32 => dev_create_dsv_impl);
d11p_abi_fn!(dv_il(this: *mut D3d11ComObject, e: *const D3d11InputElementDesc, n: u32, b: *const c_void, l: usize, pp: *mut *mut c_void) -> i32 => dev_create_input_layout_impl);
d11p_abi_fn!(dv_vs(this: *mut D3d11ComObject, b: *const c_void, l: usize, c: *mut c_void, pp: *mut *mut c_void) -> i32 => dev_create_vs_impl);
d11p_abi_fn!(dv_gs(this: *mut D3d11ComObject, b: *const c_void, l: usize, c: *mut c_void, pp: *mut *mut c_void) -> i32 => dev_create_gs_impl);
d11p_abi_fn!(dv_hs(this: *mut D3d11ComObject, b: *const c_void, l: usize, c: *mut c_void, pp: *mut *mut c_void) -> i32 => dev_create_hs_impl);
d11p_abi_fn!(dv_doms(this: *mut D3d11ComObject, b: *const c_void, l: usize, c: *mut c_void, pp: *mut *mut c_void) -> i32 => dev_create_domain_shader_impl);
d11p_abi_fn!(dv_ps(this: *mut D3d11ComObject, b: *const c_void, l: usize, c: *mut c_void, pp: *mut *mut c_void) -> i32 => dev_create_ps_impl);
d11p_abi_fn!(dv_cs(this: *mut D3d11ComObject, b: *const c_void, l: usize, c: *mut c_void, pp: *mut *mut c_void) -> i32 => dev_create_cs_impl);
d11p_abi_fn!(dv_bl(this: *mut D3d11ComObject, d: *const D3d11BlendDesc, pp: *mut *mut c_void) -> i32 => dev_create_blend_impl);
d11p_abi_fn!(dv_bl1(this: *mut D3d11ComObject, d: *const u8, pp: *mut *mut c_void) -> i32 => dev_create_blend1_impl);
d11p_abi_fn!(dv_ds(this: *mut D3d11ComObject, d: *const D3d11DepthStencilDesc, pp: *mut *mut c_void) -> i32 => dev_create_ds_impl);
d11p_abi_fn!(dv_rs(this: *mut D3d11ComObject, d: *const D3d11RasterizerDesc, pp: *mut *mut c_void) -> i32 => dev_create_rs_impl);
d11p_abi_fn!(dv_rs1(this: *mut D3d11ComObject, d: *const D3d11RasterizerDesc, pp: *mut *mut c_void) -> i32 => dev_create_rs1_impl);
d11p_abi_fn!(dv_sm(this: *mut D3d11ComObject, d: *const D3d11SamplerDesc, pp: *mut *mut c_void) -> i32 => dev_create_sampler_impl);
d11p_abi_fn!(dv_q(this: *mut D3d11ComObject, d: *const D3d11QueryDesc, pp: *mut *mut c_void) -> i32 => dev_create_query_impl);
d11p_abi_fn!(dv_pred(this: *mut D3d11ComObject, d: *const D3d11QueryDesc, pp: *mut *mut c_void) -> i32 => dev_create_predicate_impl);
d11p_abi_fn!(dv_fmt(this: *mut D3d11ComObject, f: u32, p: *mut u32) -> i32 => dev_check_format_support_impl);
d11p_abi_fn!(dv_msaa(this: *mut D3d11ComObject, f: u32, sc: u32, p: *mut u32) -> i32 => dev_check_msaa_impl);
d11p_abi_fn!(dv_feat(this: *mut D3d11ComObject, f: u32, d: *mut c_void, s: u32) -> i32 => dev_check_feature_support_impl);
d11p_abi_fn!(dv_fl(this: *mut D3d11ComObject) -> u32 => dev_get_feature_level_impl);
d11p_abi_fn!(dv_flags(this: *mut D3d11ComObject) -> u32 => dev_get_creation_flags_impl);
d11p_abi_fn!(dv_rem(this: *mut D3d11ComObject) -> i32 => dev_get_removed_reason_impl);
d11p_abi_fn!(dv_imm(this: *mut D3d11ComObject, pp: *mut *mut c_void) => dev_get_imm_ctx_impl);
d11p_abi_fn!(dv_def(this: *mut D3d11ComObject, flags: u32, pp: *mut *mut c_void) -> i32 => dev_create_deferred_ctx_impl);
d11p_abi_fn!(dv_sex(this: *mut D3d11ComObject, f: u32) -> i32 => dev_set_exception_mode_impl);
d11p_abi_fn!(dv_gex(this: *mut D3d11ComObject) -> u32 => dev_get_exception_mode_impl);

d11p_abi_fn!(cx_vs_cb(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_vs_set_cbvs_impl);
d11p_abi_fn!(cx_ps_srv(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_ps_set_srvs_impl);
d11p_abi_fn!(cx_ps_sh(t: *mut D3d11ComObject, p: *mut D3d11ComObject, ci: *const *mut c_void, n: u32) => ctx_ps_set_shader_impl);
d11p_abi_fn!(cx_ps_sm(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_ps_set_samps_impl);
d11p_abi_fn!(cx_vs_sh(t: *mut D3d11ComObject, p: *mut D3d11ComObject, ci: *const *mut c_void, n: u32) => ctx_vs_set_shader_impl);
d11p_abi_fn!(cx_dr_idx(t: *mut D3d11ComObject, ic: u32, si: u32, bv: i32) => ctx_draw_indexed_impl);
d11p_abi_fn!(cx_dr(t: *mut D3d11ComObject, vc: u32, sv: u32) => ctx_draw_impl);
d11p_abi_fn!(cx_map(t: *mut D3d11ComObject, r: *mut D3d11ComObject, sub: u32, mt: u32, mf: u32, pm: *mut D3d11MappedSubresource) -> i32 => ctx_map_impl);
d11p_abi_fn!(cx_unmap(t: *mut D3d11ComObject, r: *mut D3d11ComObject, sub: u32) => ctx_unmap_impl);
d11p_abi_fn!(cx_ps_cb(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_ps_set_cbvs_impl);
d11p_abi_fn!(cx_ia_il(t: *mut D3d11ComObject, p: *mut D3d11ComObject) => ctx_ia_set_input_layout_impl);
d11p_abi_fn!(cx_ia_vb(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject, st: *const u32, off: *const u32) => ctx_ia_set_vbs_impl);
d11p_abi_fn!(cx_ia_ib(t: *mut D3d11ComObject, p: *mut D3d11ComObject, f: u32, off: u32) => ctx_ia_set_ib_impl);
d11p_abi_fn!(cx_dr_ii(t: *mut D3d11ComObject, ic: u32, inst: u32, si: u32, bv: i32, sinst: u32) => ctx_draw_indexed_instanced_impl);
d11p_abi_fn!(cx_dr_i(t: *mut D3d11ComObject, vc: u32, inst: u32, sv: u32, sinst: u32) => ctx_draw_instanced_impl);
d11p_abi_fn!(cx_ia_top(t: *mut D3d11ComObject, top: u32) => ctx_ia_set_topology_impl);
d11p_abi_fn!(cx_vs_srv(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_vs_set_srvs_impl);
d11p_abi_fn!(cx_vs_sm(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_vs_set_samps_impl);
d11p_abi_fn!(cx_beg(t: *mut D3d11ComObject, a: *mut D3d11ComObject) => ctx_begin_impl);
d11p_abi_fn!(cx_end(t: *mut D3d11ComObject, a: *mut D3d11ComObject) => ctx_end_impl);
d11p_abi_fn!(cx_gdata(t: *mut D3d11ComObject, a: *mut D3d11ComObject, d: *mut c_void, s: u32, f: u32) -> i32 => ctx_get_data_impl);
d11p_abi_fn!(cx_set_pred(t: *mut D3d11ComObject, p: *mut D3d11ComObject, v: i32) => ctx_set_predication_impl);
d11p_abi_fn!(cx_get_pred(t: *mut D3d11ComObject, pp: *mut *mut c_void, pv: *mut i32) => ctx_get_predication_impl);
d11p_abi_fn!(cx_om_rt(t: *mut D3d11ComObject, n: u32, pp: *const *mut D3d11ComObject, dsv: *mut D3d11ComObject) => ctx_om_set_render_targets_impl);
d11p_abi_fn!(cx_om_rt_uav(t: *mut D3d11ComObject, n_rtv: u32, pp_rtv: *const *mut D3d11ComObject, dsv: *mut D3d11ComObject, uav_s: u32, n_uav: u32, pp_uav: *const *mut D3d11ComObject, ic: *const u32) => ctx_om_set_render_targets_and_uavs_impl);
d11p_abi_fn!(cx_om_bl(t: *mut D3d11ComObject, p: *mut D3d11ComObject, bf: *const f32, sm: u32) => ctx_om_set_blend_impl);
d11p_abi_fn!(cx_om_ds(t: *mut D3d11ComObject, p: *mut D3d11ComObject, sr: u32) => ctx_om_set_ds_impl);
d11p_abi_fn!(cx_dr_ii_ind(t: *mut D3d11ComObject, buf: *mut D3d11ComObject, off: u32) => ctx_draw_indexed_instanced_indirect_impl);
d11p_abi_fn!(cx_dr_i_ind(t: *mut D3d11ComObject, buf: *mut D3d11ComObject, off: u32) => ctx_draw_instanced_indirect_impl);
d11p_abi_fn!(cx_disp(t: *mut D3d11ComObject, x: u32, y: u32, z: u32) => ctx_dispatch_impl);
d11p_abi_fn!(cx_disp_ind(t: *mut D3d11ComObject, buf: *mut D3d11ComObject, off: u32) => ctx_dispatch_indirect_impl);
d11p_abi_fn!(cx_rs_st(t: *mut D3d11ComObject, p: *mut D3d11ComObject) => ctx_rs_set_state_impl);
d11p_abi_fn!(cx_rs_vp(t: *mut D3d11ComObject, n: u32, p: *const D3d11Viewport) => ctx_rs_set_viewports_impl);
d11p_abi_fn!(cx_rs_sc(t: *mut D3d11ComObject, n: u32, p: *const D3d11Rect) => ctx_rs_set_scissors_impl);
d11p_abi_fn!(cx_copy_sub(t: *mut D3d11ComObject, d: *mut D3d11ComObject, ds: u32, dx: u32, dy: u32, dz: u32, s: *mut D3d11ComObject, ss: u32, b: *const D3d11Box) => ctx_copy_subresource_region_impl);
d11p_abi_fn!(cx_copy_res(t: *mut D3d11ComObject, d: *mut D3d11ComObject, s: *mut D3d11ComObject) => ctx_copy_resource_impl);
d11p_abi_fn!(cx_upd(t: *mut D3d11ComObject, d: *mut D3d11ComObject, ds: u32, b: *const D3d11Box, p: *const c_void, rp: u32, dp: u32) => ctx_update_subresource_impl);
d11p_abi_fn!(cx_clr_rtv(t: *mut D3d11ComObject, rtv: *mut D3d11ComObject, c: *const f32) => ctx_clear_rtv_impl);
d11p_abi_fn!(cx_clr_uav_u(t: *mut D3d11ComObject, uav: *mut D3d11ComObject, v: *const u32) => ctx_clear_uav_uint_impl);
d11p_abi_fn!(cx_clr_uav_f(t: *mut D3d11ComObject, uav: *mut D3d11ComObject, v: *const f32) => ctx_clear_uav_float_impl);
d11p_abi_fn!(cx_resolve(t: *mut D3d11ComObject, d: *mut D3d11ComObject, ds: u32, s: *mut D3d11ComObject, ss: u32, fmt: u32) => ctx_resolve_subresource_impl);
d11p_abi_fn!(cx_clr_dsv(t: *mut D3d11ComObject, dsv: *mut D3d11ComObject, f: u32, d: f32, st: u8) => ctx_clear_dsv_impl);
d11p_abi_fn!(cx_cs_srv(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_cs_set_srvs_impl);
d11p_abi_fn!(cx_cs_uav(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject, ic: *const u32) => ctx_cs_set_uavs_impl);
d11p_abi_fn!(cx_cs_sh(t: *mut D3d11ComObject, p: *mut D3d11ComObject, ci: *const *mut c_void, n: u32) => ctx_cs_set_shader_impl);
d11p_abi_fn!(cx_cs_sm(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_cs_set_samps_impl);
d11p_abi_fn!(cx_cs_cb(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_cs_set_cbvs_impl);
unsafe fn ctx_resolve_subresource_impl(
    this: *mut D3d11ComObject,
    p_dst: *mut D3d11ComObject,
    dst_sub: u32,
    p_src: *mut D3d11ComObject,
    src_sub: u32,
    format: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(dst_obj) = valid_obj(p_dst) else {
        return;
    };
    let Some(src_obj) = valid_obj(p_src) else {
        return;
    };
    if !same_device(obj, dst_obj) || !same_device(obj, src_obj) {
        return;
    }
    let (Some(dst_id), Some(src_id)) =
        (dst_obj.payload.resource_id(), src_obj.payload.resource_id())
    else {
        return;
    };
    let s = obj.payload.state();
    let vk_available = s.bridge.vk_device_available();
    {
        let mut inner_guard = s
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let inner = &mut *inner_guard;
        let src_meta = inner.resources.get(&src_id).map(|r| r.meta.clone());
        let dst_meta = inner.resources.get(&dst_id).map(|r| r.meta.clone());
        if let (
            Some(D3d11ResourceMeta::Texture2D { desc: sd }),
            Some(D3d11ResourceMeta::Texture2D { desc: dd }),
        ) = (src_meta, dst_meta)
        {
            if dst_id != src_id
                && dd.sample_desc.count <= 1
                && dxgi_resolve_format_compatible(sd.format, dd.format, format)
            {
                let src_total_subs = sd.mip_levels.max(1).saturating_mul(sd.array_size.max(1));
                let dst_total_subs = dd.mip_levels.max(1).saturating_mul(dd.array_size.max(1));
                if src_sub >= src_total_subs || dst_sub >= dst_total_subs {
                    return;
                }
                let (smip, sslice, sw, sh) = resolve_subresource_dims(
                    sd.width,
                    sd.height,
                    sd.mip_levels,
                    sd.format,
                    src_sub,
                );
                let (dmip, dslice, dw, dh) = resolve_subresource_dims(
                    dd.width,
                    dd.height,
                    dd.mip_levels,
                    dd.format,
                    dst_sub,
                );
                let mut deferred_guard = match &obj.payload {
                    D3d11Payload::DeferredDeviceContext { deferred, .. } => Some(
                        deferred
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner),
                    ),
                    D3d11Payload::DeviceContext(_) => None,
                    _ => return,
                };
                let (pending, dirty_gpu) = match deferred_guard.as_deref_mut() {
                    Some(d) => {
                        if ctx_should_skip_for_predication(inner, &d.ctx, vk_available) {
                            return;
                        }
                        (&mut d.pending, Some(&mut d.dirty_gpu_res_ids))
                    }
                    None => {
                        if ctx_should_skip_for_predication(inner, &inner.ctx, vk_available) {
                            return;
                        }
                        (&mut inner.pending, None)
                    }
                };
                if dirty_gpu.is_none() && !vk_available {
                    let (s_off, s_rp, s_dp) = subresource_offset_and_pitch(
                        sd.width,
                        sd.height,
                        sd.mip_levels,
                        sd.format,
                        src_sub,
                    );
                    let (d_off, d_rp, d_dp) = subresource_offset_and_pitch(
                        dd.width,
                        dd.height,
                        dd.mip_levels,
                        dd.format,
                        dst_sub,
                    );
                    let sc = sd.sample_desc.count.max(1) as usize;
                    let bpp = dxgi_format_byte_size(format) as usize;
                    let rw = sw.min(dw) as usize;
                    let rh = sh.min(dh) as usize;
                    let src_sub_opt = inner
                        .resources
                        .get(&src_id)
                        .filter(|r| r.is_sub_readback_valid(src_sub))
                        .and_then(|r| {
                            let packed_msaa_len = (sw as usize)
                                .checked_mul(sh as usize)
                                .and_then(|v| v.checked_mul(sc))
                                .and_then(|v| v.checked_mul(bpp));
                            let (len, is_packed) = match packed_msaa_len {
                                Some(plen)
                                    if sc > 1
                                        && s_off
                                            .checked_add(plen)
                                            .is_some_and(|e| e <= r.cpu_bytes.len()) =>
                                {
                                    (plen, true)
                                }
                                _ => (s_dp as usize, false),
                            };
                            r.cpu_bytes
                                .get(s_off..s_off.saturating_add(len))
                                .map(|slice| (slice.to_vec(), is_packed))
                        });
                    if let (Some((src_data, is_packed_msaa)), Some(dst_res)) =
                        (src_sub_opt, inner.resources.get_mut(&dst_id))
                    {
                        let d_end = d_off.saturating_add(d_dp as usize);
                        if d_end <= dst_res.cpu_bytes.len() && bpp > 0 {
                            let is_unorm8 = matches!(format, 28 | 29 | 87 | 91 | 49 | 61);
                            let is_srgb = matches!(format, 29 | 91);
                            let is_f32 = matches!(format, 2 | 16 | 41);
                            for y in 0..rh {
                                for x in 0..rw {
                                    let d0 = d_off + y * d_rp as usize + x * bpp;
                                    if d0 + bpp > d_end {
                                        continue;
                                    }
                                    if is_packed_msaa {
                                        let px_base = (y * sw as usize + x) * sc * bpp;
                                        if px_base + sc * bpp > src_data.len() {
                                            continue;
                                        }
                                        if is_unorm8 {
                                            for ch in 0..bpp {
                                                if is_srgb && ch < 3 {
                                                    let mut sum = 0.0f32;
                                                    for sample in 0..sc {
                                                        sum += srgb_to_linear_u8(
                                                            src_data[px_base + sample * bpp + ch],
                                                        );
                                                    }
                                                    dst_res.cpu_bytes[d0 + ch] =
                                                        linear_to_srgb_u8(sum / sc as f32);
                                                } else {
                                                    let mut sum = 0u32;
                                                    for sample in 0..sc {
                                                        sum += u32::from(
                                                            src_data[px_base + sample * bpp + ch],
                                                        );
                                                    }
                                                    dst_res.cpu_bytes[d0 + ch] =
                                                        ((sum + (sc as u32 / 2)) / sc as u32) as u8;
                                                }
                                            }
                                        } else if is_f32 {
                                            let lanes = bpp / 4;
                                            for ch in 0..lanes {
                                                let mut sum = 0.0f32;
                                                for sample in 0..sc {
                                                    let o = px_base + sample * bpp + ch * 4;
                                                    sum += f32::from_le_bytes([
                                                        src_data[o],
                                                        src_data[o + 1],
                                                        src_data[o + 2],
                                                        src_data[o + 3],
                                                    ]);
                                                }
                                                let avg = sum / sc as f32;
                                                dst_res.cpu_bytes[d0 + ch * 4..d0 + ch * 4 + 4]
                                                    .copy_from_slice(&avg.to_le_bytes());
                                            }
                                        } else {
                                            dst_res.cpu_bytes[d0..d0 + bpp]
                                                .copy_from_slice(&src_data[px_base..px_base + bpp]);
                                        }
                                    } else {
                                        let s0 = y * s_rp as usize + x * bpp;
                                        if s0 + bpp <= src_data.len() {
                                            dst_res.cpu_bytes[d0..d0 + bpp]
                                                .copy_from_slice(&src_data[s0..s0 + bpp]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                pending.referenced_res_ids.insert(src_id);
                pending.referenced_res_ids.insert(dst_id);
                if crate::d3d12_com::dxgi_format_is_srgb(format) {
                    let is_bb = s.bridge.promote_backbuffer_srgb(dst_id, format);
                    for rid in [src_id, dst_id] {
                        if let Some(res) = inner.resources.get_mut(&rid) {
                            match &mut res.spec.kind {
                                D3d12ExecResourceKind::Texture2D { dxgi_format, .. }
                                    if (rid == dst_id && is_bb)
                                        || matches!(
                                            (*dxgi_format, format),
                                            (28, 29) | (87, 91)
                                        ) =>
                                {
                                    *dxgi_format = format;
                                }
                                D3d12ExecResourceKind::Texture2DMsaa { dxgi_format, .. }
                                    if matches!((*dxgi_format, format), (28, 29) | (87, 91)) =>
                                {
                                    *dxgi_format = format;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                // Keep dst cpu_dirty intact so untouched subresources upload first.
                mark_res_gpu_dirty(&mut inner.resources, dirty_gpu, dst_id);
                pending.commands.push(D3d12ExecCommand::ResolveSubresource {
                    dst_id,
                    dst_mip: dmip,
                    dst_array_slice: dslice,
                    dst_offset: [0, 0],
                    src_id,
                    src_mip: smip,
                    src_array_slice: sslice,
                    src_offset: [0, 0],
                    extent: [sw.min(dw), sh.min(dh)],
                });
            }
        }
    }
    s.record_call("ID3D11DeviceContext::ResolveSubresource");
}

d11p_abi_fn!(cx_clr_st(t: *mut D3d11ComObject) => ctx_clear_state_impl);
d11p_abi_fn!(cx_flush(t: *mut D3d11ComObject) => ctx_flush_impl);
d11p_abi_fn!(cx_type(t: *mut D3d11ComObject) -> u32 => ctx_get_type_impl);
d11p_abi_fn!(cx_flags(t: *mut D3d11ComObject) -> u32 => ctx_get_context_flags_impl);
d11p_abi_fn!(cx_gen_mips(t: *mut D3d11ComObject, srv: *mut D3d11ComObject) => ctx_generate_mips_impl);
d11p_abi_fn!(cx_exec_cl(t: *mut D3d11ComObject, cl: *mut D3d11ComObject, r: i32) => ctx_execute_command_list_impl);
d11p_abi_fn!(cx_fin_cl(t: *mut D3d11ComObject, r: i32, pp: *mut *mut c_void) -> i32 => ctx_finish_command_list_impl);
d11p_abi_fn!(cx_copy_sub1(t: *mut D3d11ComObject, d: *mut D3d11ComObject, ds: u32, dx: u32, dy: u32, dz: u32, s: *mut D3d11ComObject, ss: u32, b: *const D3d11Box, cf: u32) => ctx_copy_subresource_region1_impl);
d11p_abi_fn!(cx_upd1(t: *mut D3d11ComObject, d: *mut D3d11ComObject, ds: u32, b: *const D3d11Box, p: *const c_void, rp: u32, dp: u32, cf: u32) => ctx_update_subresource1_impl);
d11p_abi_fn!(cx_vs_cb1(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject, pf: *const u32, pn: *const u32) => ctx_vs_set_cbvs1_impl);
d11p_abi_fn!(cx_hs_cb1(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject, pf: *const u32, pn: *const u32) => ctx_hs_set_cbvs1_impl);
d11p_abi_fn!(cx_ds_cb1(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject, pf: *const u32, pn: *const u32) => ctx_ds_set_cbvs1_impl);
d11p_abi_fn!(cx_gs_cb1(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject, pf: *const u32, pn: *const u32) => ctx_gs_set_cbvs1_impl);
d11p_abi_fn!(cx_ps_cb1(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject, pf: *const u32, pn: *const u32) => ctx_ps_set_cbvs1_impl);
d11p_abi_fn!(cx_cs_cb1(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject, pf: *const u32, pn: *const u32) => ctx_cs_set_cbvs1_impl);
d11p_abi_fn!(cx_hs_sh(t: *mut D3d11ComObject, p: *mut D3d11ComObject, ci: *const *mut c_void, n: u32) => ctx_hs_set_shader_impl);
d11p_abi_fn!(cx_hs_cb(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_hs_set_cbvs_impl);
d11p_abi_fn!(cx_hs_srv(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_hs_set_srvs_impl);
d11p_abi_fn!(cx_hs_sm(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_hs_set_samps_impl);
d11p_abi_fn!(cx_ds_sh(t: *mut D3d11ComObject, p: *mut D3d11ComObject, ci: *const *mut c_void, n: u32) => ctx_ds_set_shader_impl);
d11p_abi_fn!(cx_ds_cb(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_ds_set_cbvs_impl);
d11p_abi_fn!(cx_ds_srv(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_ds_set_srvs_impl);
d11p_abi_fn!(cx_ds_sm(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_ds_set_samps_impl);
d11p_abi_fn!(cx_gs_sh(t: *mut D3d11ComObject, p: *mut D3d11ComObject, ci: *const *mut c_void, n: u32) => ctx_gs_set_shader_impl);
d11p_abi_fn!(cx_gs_cb(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_gs_set_cbvs_impl);
d11p_abi_fn!(cx_gs_srv(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_gs_set_srvs_impl);
d11p_abi_fn!(cx_gs_sm(t: *mut D3d11ComObject, s: u32, n: u32, pp: *const *mut D3d11ComObject) => ctx_gs_set_samps_impl);

#[repr(transparent)]
struct VTable<const N: usize>([*const c_void; N]);
// SAFETY: Vtable entries are immutable static function pointers.
unsafe impl<const N: usize> Sync for VTable<N> {}

const fn qi() -> *const c_void {
    d_qi as *const () as *const c_void
}
const fn ar() -> *const c_void {
    d_ar as *const () as *const c_void
}
const fn rl() -> *const c_void {
    d_rl as *const () as *const c_void
}
const fn s_hr() -> *const c_void {
    d_s_hr as *const () as *const c_void
}
const fn s_ni() -> *const c_void {
    d_s_ni as *const () as *const c_void
}
const fn s_vd() -> *const c_void {
    d_s_vd as *const () as *const c_void
}
const fn ch_dev() -> *const c_void {
    d_ch_dev as *const () as *const c_void
}
const fn g_pd() -> *const c_void {
    d_get_pd as *const () as *const c_void
}
const fn s_pd() -> *const c_void {
    d_set_pd as *const () as *const c_void
}
const fn s_pdi() -> *const c_void {
    d_set_pdi as *const () as *const c_void
}

static VTBL_DEVICE1: VTable<69> = {
    let mut t = [s_ni(); 69];
    t[0] = qi();
    t[1] = ar();
    t[2] = rl();
    t[3] = dv_buf as *const () as *const c_void;
    t[4] = s_ni(); // CreateTexture1D
    t[5] = dv_t2d as *const () as *const c_void;
    t[6] = dv_t3d as *const () as *const c_void;
    t[7] = dv_srv as *const () as *const c_void;
    t[8] = dv_uav as *const () as *const c_void;
    t[9] = dv_rtv as *const () as *const c_void;
    t[10] = dv_dsv as *const () as *const c_void;
    t[11] = dv_il as *const () as *const c_void;
    t[12] = dv_vs as *const () as *const c_void;
    t[13] = dv_gs as *const () as *const c_void; // CreateGeometryShader
    t[14] = s_ni(); // CreateGeometryShaderWithStreamOutput
    t[15] = dv_ps as *const () as *const c_void;
    t[16] = dv_hs as *const () as *const c_void; // CreateHullShader
    t[17] = dv_doms as *const () as *const c_void; // CreateDomainShader
    t[18] = dv_cs as *const () as *const c_void;
    t[19] = s_ni(); // CreateClassLinkage
    t[20] = dv_bl as *const () as *const c_void;
    t[21] = dv_ds as *const () as *const c_void;
    t[22] = dv_rs as *const () as *const c_void;
    t[23] = dv_sm as *const () as *const c_void;
    t[24] = dv_q as *const () as *const c_void;
    t[25] = dv_pred as *const () as *const c_void; // CreatePredicate
    t[26] = s_ni(); // CreateCounter
    t[27] = dv_def as *const () as *const c_void; // CreateDeferredContext
    t[28] = s_ni(); // OpenSharedResource
    t[29] = dv_fmt as *const () as *const c_void;
    t[30] = dv_msaa as *const () as *const c_void;
    t[31] = s_vd(); // CheckCounterInfo
    t[32] = s_ni(); // CheckCounter
    t[33] = dv_feat as *const () as *const c_void;
    t[34] = g_pd();
    t[35] = s_pd();
    t[36] = s_pdi();
    t[37] = dv_fl as *const () as *const c_void;
    t[38] = dv_flags as *const () as *const c_void;
    t[39] = dv_rem as *const () as *const c_void;
    t[40] = dv_imm as *const () as *const c_void;
    t[41] = dv_sex as *const () as *const c_void;
    t[42] = dv_gex as *const () as *const c_void;
    // ID3D11Device1
    t[43] = dv_imm as *const () as *const c_void; // GetImmediateContext1
    t[44] = dv_def as *const () as *const c_void; // CreateDeferredContext1
    t[45] = dv_bl1 as *const () as *const c_void;
    t[46] = dv_rs1 as *const () as *const c_void;
    t[47] = s_ni(); // CreateDeviceContextState
    t[48] = s_ni(); // OpenSharedResource1
    t[49] = s_ni(); // OpenSharedResourceByName
                    // ID3D11Device2 (slots 50..53)
    t[50] = s_vd(); // GetImmediateContext2
    t[51] = s_ni(); // CreateDeferredContext2
    t[52] = s_vd(); // GetResourceTiling
    t[53] = s_ni(); // CheckMultisampleQualityLevels1
                    // ID3D11Device3 (slots 54..64)
    t[54] = s_ni(); // CreateTexture2D1
    t[55] = s_ni(); // CreateTexture3D1
    t[56] = s_ni(); // CreateRasterizerState2
    t[57] = s_ni(); // CreateShaderResourceView1
    t[58] = s_ni(); // CreateUnorderedAccessView1
    t[59] = s_ni(); // CreateRenderTargetView1
    t[60] = s_ni(); // CreateQuery1
    t[61] = s_vd(); // GetImmediateContext3
    t[62] = s_ni(); // CreateDeferredContext3
    t[63] = s_vd(); // WriteToSubresource
    t[64] = s_vd(); // ReadFromSubresource
                    // ID3D11Device4 (slots 65..66)
    t[65] = s_ni(); // RegisterDeviceRemovedEvent
    t[66] = s_vd(); // UnregisterDeviceRemoved
                    // ID3D11Device5 (slots 67..68)
    t[67] = s_ni(); // OpenSharedFence
    t[68] = s_ni(); // CreateFence
    VTable(t)
};

static VTBL_DXGI_DEVICE3: VTable<20> = VTable([
    qi(),
    ar(),
    rl(),
    s_pd(),
    s_pdi(),
    g_pd(),
    dx_parent as *const () as *const c_void,   // 6: GetParent
    dx_adapter as *const () as *const c_void,  // 7: GetAdapter
    s_ni(),                                    // 8: CreateSurface
    s_hr(),                                    // 9: QueryResourceResidency
    dx_set_prio as *const () as *const c_void, // 10: SetGPUThreadPriority
    dx_get_prio as *const () as *const c_void, // 11: GetGPUThreadPriority
    dx_set_lat as *const () as *const c_void,  // 12: SetMaximumFrameLatency
    dx_get_lat as *const () as *const c_void,  // 13: GetMaximumFrameLatency
    s_hr(),                                    // 14: OfferResources
    s_hr(),                                    // 15: ReclaimResources
    s_hr(),                                    // 16: EnqueueSetEvent
    dx_trim as *const () as *const c_void,     // 17: Trim
    s_ni(),                                    // 18: IDXGIDevice4::OfferResources1
    s_ni(),                                    // 19: IDXGIDevice4::ReclaimResources1
]);

static VTBL_DEVICE_CONTEXT1: VTable<134> = {
    let mut t = [s_vd(); 134];
    t[0] = qi();
    t[1] = ar();
    t[2] = rl();
    t[3] = ch_dev();
    t[4] = g_pd();
    t[5] = s_pd();
    t[6] = s_pdi();
    t[7] = cx_vs_cb as *const () as *const c_void;
    t[8] = cx_ps_srv as *const () as *const c_void;
    t[9] = cx_ps_sh as *const () as *const c_void;
    t[10] = cx_ps_sm as *const () as *const c_void;
    t[11] = cx_vs_sh as *const () as *const c_void;
    t[12] = cx_dr_idx as *const () as *const c_void;
    t[13] = cx_dr as *const () as *const c_void;
    t[14] = cx_map as *const () as *const c_void;
    t[15] = cx_unmap as *const () as *const c_void;
    t[16] = cx_ps_cb as *const () as *const c_void;
    t[17] = cx_ia_il as *const () as *const c_void;
    t[18] = cx_ia_vb as *const () as *const c_void;
    t[19] = cx_ia_ib as *const () as *const c_void;
    t[20] = cx_dr_ii as *const () as *const c_void;
    t[21] = cx_dr_i as *const () as *const c_void;
    t[22] = cx_gs_cb as *const () as *const c_void;
    t[23] = cx_gs_sh as *const () as *const c_void;
    t[24] = cx_ia_top as *const () as *const c_void;
    t[25] = cx_vs_srv as *const () as *const c_void;
    t[26] = cx_vs_sm as *const () as *const c_void;
    t[27] = cx_beg as *const () as *const c_void;
    t[28] = cx_end as *const () as *const c_void;
    t[29] = cx_gdata as *const () as *const c_void;
    t[30] = cx_set_pred as *const () as *const c_void;
    t[31] = cx_gs_srv as *const () as *const c_void;
    t[32] = cx_gs_sm as *const () as *const c_void;
    t[33] = cx_om_rt as *const () as *const c_void;
    t[34] = cx_om_rt_uav as *const () as *const c_void;
    t[35] = cx_om_bl as *const () as *const c_void;
    t[36] = cx_om_ds as *const () as *const c_void;
    t[39] = cx_dr_ii_ind as *const () as *const c_void;
    t[40] = cx_dr_i_ind as *const () as *const c_void;
    t[41] = cx_disp as *const () as *const c_void;
    t[42] = cx_disp_ind as *const () as *const c_void;
    t[43] = cx_rs_st as *const () as *const c_void;
    t[44] = cx_rs_vp as *const () as *const c_void;
    t[45] = cx_rs_sc as *const () as *const c_void;
    t[46] = cx_copy_sub as *const () as *const c_void;
    t[47] = cx_copy_res as *const () as *const c_void;
    t[48] = cx_upd as *const () as *const c_void;
    t[50] = cx_clr_rtv as *const () as *const c_void;
    t[51] = cx_clr_uav_u as *const () as *const c_void;
    t[52] = cx_clr_uav_f as *const () as *const c_void;
    t[53] = cx_clr_dsv as *const () as *const c_void;
    t[54] = cx_gen_mips as *const () as *const c_void;
    t[57] = cx_resolve as *const () as *const c_void;
    t[58] = cx_exec_cl as *const () as *const c_void;
    t[59] = cx_hs_srv as *const () as *const c_void;
    t[60] = cx_hs_sh as *const () as *const c_void;
    t[61] = cx_hs_sm as *const () as *const c_void;
    t[62] = cx_hs_cb as *const () as *const c_void;
    t[63] = cx_ds_srv as *const () as *const c_void;
    t[64] = cx_ds_sh as *const () as *const c_void;
    t[65] = cx_ds_sm as *const () as *const c_void;
    t[66] = cx_ds_cb as *const () as *const c_void;
    t[67] = cx_cs_srv as *const () as *const c_void;
    t[68] = cx_cs_uav as *const () as *const c_void;
    t[69] = cx_cs_sh as *const () as *const c_void;
    t[70] = cx_cs_sm as *const () as *const c_void;
    t[71] = cx_cs_cb as *const () as *const c_void;
    t[86] = cx_get_pred as *const () as *const c_void;
    t[110] = cx_clr_st as *const () as *const c_void;
    t[111] = cx_flush as *const () as *const c_void;
    t[112] = cx_type as *const () as *const c_void;
    t[113] = cx_flags as *const () as *const c_void;
    t[114] = cx_fin_cl as *const () as *const c_void;
    // ID3D11DeviceContext1
    t[115] = cx_copy_sub1 as *const () as *const c_void;
    t[116] = cx_upd1 as *const () as *const c_void;
    t[119] = cx_vs_cb1 as *const () as *const c_void;
    t[120] = cx_hs_cb1 as *const () as *const c_void;
    t[121] = cx_ds_cb1 as *const () as *const c_void;
    t[122] = cx_gs_cb1 as *const () as *const c_void;
    t[123] = cx_ps_cb1 as *const () as *const c_void;
    t[124] = cx_cs_cb1 as *const () as *const c_void;
    VTable(t)
};

static VTBL_BUFFER: VTable<11> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    r_type as *const () as *const c_void,
    r_set_ev as *const () as *const c_void,
    r_get_ev as *const () as *const c_void,
    b_desc as *const () as *const c_void,
]);

static VTBL_TEXTURE2D: VTable<12> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    r_type as *const () as *const c_void,
    r_set_ev as *const () as *const c_void,
    r_get_ev as *const () as *const c_void,
    t2_desc as *const () as *const c_void,
    t2_desc1 as *const () as *const c_void, // 11: ID3D11Texture2D1::GetDesc1
]);

static VTBL_TEXTURE3D: VTable<11> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    r_type as *const () as *const c_void,
    r_set_ev as *const () as *const c_void,
    r_get_ev as *const () as *const c_void,
    t3_desc as *const () as *const c_void,
]);

static VTBL_DXGI_SURFACE: VTable<14> = VTable([
    qi(),
    ar(),
    rl(),
    s_pd(),
    s_pdi(),
    g_pd(),
    dx_parent as *const () as *const c_void,
    sf_dev as *const () as *const c_void,
    sf_desc as *const () as *const c_void,
    s_ni(), // 9: Map
    s_hr(), // 10: Unmap
    s_ni(), // 11: IDXGISurface1::GetDC
    s_ni(), // 12: IDXGISurface1::ReleaseDC
    s_ni(), // 13: IDXGISurface2::GetResource
]);

static VTBL_RTV: VTable<9> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    v_res as *const () as *const c_void,
    rtv_desc as *const () as *const c_void,
]);

static VTBL_SRV: VTable<9> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    v_res as *const () as *const c_void,
    srv_desc as *const () as *const c_void,
]);

static VTBL_DSV: VTable<9> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    v_res as *const () as *const c_void,
    dsv_desc as *const () as *const c_void,
]);

static VTBL_UAV: VTable<9> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    v_res as *const () as *const c_void,
    uav_desc as *const () as *const c_void,
]);

static VTBL_DEVICE_CHILD: VTable<7> = VTable([qi(), ar(), rl(), ch_dev(), g_pd(), s_pd(), s_pdi()]);

static VTBL_SAMPLER: VTable<8> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    sm_desc as *const () as *const c_void,
]);

static VTBL_RASTERIZER: VTable<8> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    rs_desc as *const () as *const c_void,
]);

static VTBL_BLEND: VTable<8> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    bl_desc as *const () as *const c_void,
]);

static VTBL_DEPTH_STENCIL: VTable<8> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    ds_desc as *const () as *const c_void,
]);

static VTBL_QUERY: VTable<9> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    q_size as *const () as *const c_void,
    q_desc as *const () as *const c_void,
]);

unsafe fn uda_begin_event_impl(_t: *mut D3d11ComObject, _name: *const u16) -> i32 {
    0
}
unsafe fn uda_end_event_impl(_t: *mut D3d11ComObject) -> i32 {
    0
}
unsafe fn uda_set_marker_impl(_t: *mut D3d11ComObject, _name: *const u16) {}
unsafe fn uda_get_status_impl(_t: *mut D3d11ComObject) -> i32 {
    0
}

d11p_abi_fn!(uda_begin_event(t: *mut D3d11ComObject, n: *const u16) -> i32 => uda_begin_event_impl);
d11p_abi_fn!(uda_end_event(t: *mut D3d11ComObject) -> i32 => uda_end_event_impl);
d11p_abi_fn!(uda_set_marker(t: *mut D3d11ComObject, n: *const u16) => uda_set_marker_impl);
d11p_abi_fn!(uda_get_status(t: *mut D3d11ComObject) -> i32 => uda_get_status_impl);

static VTBL_USER_DEFINED_ANNOTATION: VTable<7> = VTable([
    qi(),
    ar(),
    rl(),
    uda_begin_event as *const () as *const c_void,
    uda_end_event as *const () as *const c_void,
    uda_set_marker as *const () as *const c_void,
    uda_get_status as *const () as *const c_void,
]);

static VTBL_COMMAND_LIST: VTable<8> = VTable([
    qi(),
    ar(),
    rl(),
    ch_dev(),
    g_pd(),
    s_pd(),
    s_pdi(),
    cx_flags as *const () as *const c_void, // 7: GetContextFlags
]);

fn vtable_for(payload: &D3d11Payload) -> *const *const c_void {
    match payload {
        D3d11Payload::Device(_) => VTBL_DEVICE1.0.as_ptr(),
        D3d11Payload::DxgiDevice(_) => VTBL_DXGI_DEVICE3.0.as_ptr(),
        D3d11Payload::DeviceContext(_) | D3d11Payload::DeferredDeviceContext { .. } => {
            VTBL_DEVICE_CONTEXT1.0.as_ptr()
        }
        D3d11Payload::CommandList(_) => VTBL_COMMAND_LIST.0.as_ptr(),
        D3d11Payload::UserDefinedAnnotation(_) => VTBL_USER_DEFINED_ANNOTATION.0.as_ptr(),
        D3d11Payload::Buffer { .. } => VTBL_BUFFER.0.as_ptr(),
        D3d11Payload::Texture2D { .. } => VTBL_TEXTURE2D.0.as_ptr(),
        D3d11Payload::Texture3D { .. } => VTBL_TEXTURE3D.0.as_ptr(),
        D3d11Payload::DxgiSurface { .. } => VTBL_DXGI_SURFACE.0.as_ptr(),
        D3d11Payload::Rtv { .. } => VTBL_RTV.0.as_ptr(),
        D3d11Payload::Srv { .. } => VTBL_SRV.0.as_ptr(),
        D3d11Payload::Dsv { .. } => VTBL_DSV.0.as_ptr(),
        D3d11Payload::Uav { .. } => VTBL_UAV.0.as_ptr(),
        D3d11Payload::VertexShader { .. }
        | D3d11Payload::HullShader { .. }
        | D3d11Payload::DomainShader { .. }
        | D3d11Payload::GeometryShader { .. }
        | D3d11Payload::PixelShader { .. }
        | D3d11Payload::ComputeShader { .. }
        | D3d11Payload::InputLayout { .. } => VTBL_DEVICE_CHILD.0.as_ptr(),
        D3d11Payload::SamplerState { .. } => VTBL_SAMPLER.0.as_ptr(),
        D3d11Payload::RasterizerState { .. } => VTBL_RASTERIZER.0.as_ptr(),
        D3d11Payload::BlendState { .. } => VTBL_BLEND.0.as_ptr(),
        D3d11Payload::DepthStencilState { .. } => VTBL_DEPTH_STENCIL.0.as_ptr(),
        D3d11Payload::Query { .. } => VTBL_QUERY.0.as_ptr(),
    }
}

// ---- Feature Level Negotiation & Exported d3d11.dll Entrypoints ----

unsafe fn negotiate_feature_level(
    p_feature_levels: *const u32,
    feature_level_count: u32,
) -> Option<u32> {
    if !is_valid_ptr(p_feature_levels) || feature_level_count == 0 {
        return Some(D3D_FEATURE_LEVEL_11_0);
    }
    let count = (feature_level_count as usize).min(16);
    if !is_valid_slice_range(p_feature_levels, count) {
        return None;
    }
    (0..count)
        .map(|i| ptr::read_unaligned(p_feature_levels.add(i)))
        .find(|&fl| fl == D3D_FEATURE_LEVEL_11_1 || fl == D3D_FEATURE_LEVEL_11_0)
}

/// # Safety
/// Caller must obey the Win64 `D3D11CreateDevice` ABI contract and pass valid guest pointers
/// matching the documented Microsoft Direct3D 11 SDK signature.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "win64" fn hle_d3d11_create_device(
    p_adapter: *mut c_void,
    driver_type: u32,
    software: *mut c_void,
    flags: u32,
    p_feature_levels: *const u32,
    feature_level_count: u32,
    sdk_version: u32,
    pp_device: *mut *mut c_void,
    p_feature_level: *mut u32,
    pp_immediate_context: *mut *mut c_void,
) -> i32 {
    d3d11_create_device_impl(
        p_adapter,
        driver_type,
        software,
        flags,
        p_feature_levels,
        feature_level_count,
        sdk_version,
        pp_device,
        p_feature_level,
        pp_immediate_context,
    )
}

/// # Safety
/// Caller must obey the Win64 `D3D11CreateDevice` ABI contract and pass valid guest pointers
/// matching the documented Microsoft Direct3D 11 SDK signature.
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn hle_d3d11_create_device(
    p_adapter: *mut c_void,
    driver_type: u32,
    software: *mut c_void,
    flags: u32,
    p_feature_levels: *const u32,
    feature_level_count: u32,
    sdk_version: u32,
    pp_device: *mut *mut c_void,
    p_feature_level: *mut u32,
    pp_immediate_context: *mut *mut c_void,
) -> i32 {
    d3d11_create_device_impl(
        p_adapter,
        driver_type,
        software,
        flags,
        p_feature_levels,
        feature_level_count,
        sdk_version,
        pp_device,
        p_feature_level,
        pp_immediate_context,
    )
}

/// # Safety
/// Caller must obey the Win64 `D3D11CreateDeviceAndSwapChain` ABI contract and pass valid guest
/// pointers matching the documented Microsoft Direct3D 11 SDK signature.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "win64" fn hle_d3d11_create_device_and_swap_chain(
    p_adapter: *mut c_void,
    driver_type: u32,
    software: *mut c_void,
    flags: u32,
    p_feature_levels: *const u32,
    feature_level_count: u32,
    sdk_version: u32,
    p_swap_chain_desc: *const DxgiSwapChainDesc,
    pp_swap_chain: *mut *mut c_void,
    pp_device: *mut *mut c_void,
    p_feature_level: *mut u32,
    pp_immediate_context: *mut *mut c_void,
) -> i32 {
    d3d11_create_device_and_swap_chain_impl(
        p_adapter,
        driver_type,
        software,
        flags,
        p_feature_levels,
        feature_level_count,
        sdk_version,
        p_swap_chain_desc,
        pp_swap_chain,
        pp_device,
        p_feature_level,
        pp_immediate_context,
    )
}

/// # Safety
/// Caller must obey the Win64 `D3D11CreateDeviceAndSwapChain` ABI contract and pass valid guest
/// pointers matching the documented Microsoft Direct3D 11 SDK signature.
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn hle_d3d11_create_device_and_swap_chain(
    p_adapter: *mut c_void,
    driver_type: u32,
    software: *mut c_void,
    flags: u32,
    p_feature_levels: *const u32,
    feature_level_count: u32,
    sdk_version: u32,
    p_swap_chain_desc: *const DxgiSwapChainDesc,
    pp_swap_chain: *mut *mut c_void,
    pp_device: *mut *mut c_void,
    p_feature_level: *mut u32,
    pp_immediate_context: *mut *mut c_void,
) -> i32 {
    d3d11_create_device_and_swap_chain_impl(
        p_adapter,
        driver_type,
        software,
        flags,
        p_feature_levels,
        feature_level_count,
        sdk_version,
        p_swap_chain_desc,
        pp_swap_chain,
        pp_device,
        p_feature_level,
        pp_immediate_context,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d11_create_device_impl(
    p_adapter: *mut c_void,
    driver_type: u32,
    _software: *mut c_void,
    flags: u32,
    p_feature_levels: *const u32,
    feature_level_count: u32,
    _sdk_version: u32,
    pp_device: *mut *mut c_void,
    p_feature_level: *mut u32,
    pp_immediate_context: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_device) {
        ptr::write_unaligned(pp_device, ptr::null_mut());
    }
    if is_valid_mut_ptr(p_feature_level) {
        ptr::write_unaligned(p_feature_level, 0);
    }
    if is_valid_mut_ptr(pp_immediate_context) {
        ptr::write_unaligned(pp_immediate_context, ptr::null_mut());
    }

    let Some(fl) = negotiate_feature_level(p_feature_levels, feature_level_count) else {
        return E_INVALIDARG;
    };

    let (bridge, adapter_id) = match acquire_bridge_for_create(p_adapter, driver_type) {
        Ok(v) => v,
        Err(hr) => return hr,
    };

    if is_valid_mut_ptr(p_feature_level) {
        ptr::write_unaligned(p_feature_level, fl);
    }

    bridge.recorder.record_hle_call(
        "d3d11.dll",
        "D3D11CreateDevice",
        HleCallDisposition::Handled,
    );

    // Feature-level probe mode: both out pointers NULL.
    if !is_valid_mut_ptr(pp_device) && !is_valid_mut_ptr(pp_immediate_context) {
        return S_OK;
    }

    let state = D3d11DeviceState::new(bridge, adapter_id, fl, flags, driver_type);
    if is_valid_mut_ptr(pp_device) {
        ptr::write_unaligned(
            pp_device,
            alloc_obj(D3d11Payload::Device(Arc::clone(&state))).cast(),
        );
    }
    if is_valid_mut_ptr(pp_immediate_context) {
        ptr::write_unaligned(
            pp_immediate_context,
            alloc_obj(D3d11Payload::DeviceContext(state)).cast(),
        );
    }
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d11_create_device_and_swap_chain_impl(
    p_adapter: *mut c_void,
    driver_type: u32,
    software: *mut c_void,
    flags: u32,
    p_feature_levels: *const u32,
    feature_level_count: u32,
    sdk_version: u32,
    p_swap_chain_desc: *const DxgiSwapChainDesc,
    pp_swap_chain: *mut *mut c_void,
    pp_device: *mut *mut c_void,
    p_feature_level: *mut u32,
    pp_immediate_context: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_swap_chain) {
        ptr::write_unaligned(pp_swap_chain, ptr::null_mut());
    }
    let mut temp_dev: *mut c_void = ptr::null_mut();
    let target_dev_out = if is_valid_mut_ptr(pp_device) {
        pp_device
    } else {
        &mut temp_dev
    };
    let hr = d3d11_create_device_impl(
        p_adapter,
        driver_type,
        software,
        flags,
        p_feature_levels,
        feature_level_count,
        sdk_version,
        target_dev_out,
        p_feature_level,
        pp_immediate_context,
    );
    if hr != S_OK {
        return hr;
    }

    if is_valid_ptr(p_swap_chain_desc) && is_valid_mut_ptr(pp_swap_chain) {
        let desc = ptr::read_unaligned(p_swap_chain_desc);
        let dev_ptr = *target_dev_out;
        if let Some(d11_obj) = valid_obj(dev_ptr.cast::<D3d11ComObject>()) {
            let state = Arc::clone(d11_obj.payload.state());
            let sc_ptr = state.bridge.create_swapchain_for_d3d11(
                desc.output_window,
                desc.buffer_desc.width,
                desc.buffer_desc.height,
                desc.buffer_desc.format,
                desc.buffer_count,
                desc.windowed == 0,
                desc.flags,
                Arc::downgrade(&state),
            );
            ptr::write_unaligned(pp_swap_chain, sc_ptr.cast());
            state.record_call("D3D11CreateDeviceAndSwapChain");
        }
    }

    if !temp_dev.is_null() {
        release_impl(temp_dev.cast::<D3d11ComObject>());
    }
    S_OK
}

/// Weak-pointer-free handle linking a Direct2D `CreateDxgiSurfaceRenderTarget`
/// back to its backing D3D11 `Texture2D` resource without creating a COM refcount cycle.
#[derive(Clone)]
pub struct DxgiSurfaceTarget {
    state: Arc<D3d11DeviceState>,
    res_id: u64,
    pub width: u32,
    pub height: u32,
    pub dxgi_format: u32,
}

impl std::fmt::Debug for DxgiSurfaceTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DxgiSurfaceTarget")
            .field("res_id", &self.res_id)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("dxgi_format", &self.dxgi_format)
            .finish()
    }
}

impl DxgiSurfaceTarget {
    /// Writes rendered RGBA8 or BGRA8 pixels from Direct2D into the backing D3D11
    /// texture's CPU staging mirror and marks `cpu_dirty` so the next D3D11 draw
    /// or SRV sample uploads the freshly rendered HUD overlay to Vulkan.
    pub fn write_pixels(&self, width: u32, height: u32, is_bgra: bool, pixels: &[u8]) -> bool {
        let w = self.width as usize;
        let h = self.height as usize;
        let expected = match w.checked_mul(h).and_then(|p| p.checked_mul(4)) {
            Some(v) if v > 0 && v <= MAX_D3D11_TEXTURE_BYTES => v,
            _ => return false,
        };
        let needs_flush = {
            let inner = self
                .state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.pending.referenced_res_ids.contains(&self.res_id)
        };
        if needs_flush {
            self.state.flush_immediate_context();
        }
        let dst_is_bgra = matches!(self.dxgi_format, 87 | 90 | 91 | 93);
        let swap_rb = is_bgra != dst_is_bgra;
        let mut inner = self
            .state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(res) = inner.resources.get_mut(&self.res_id) else {
            return false;
        };
        if !matches!(res.meta, D3d11ResourceMeta::Texture2D { .. }) {
            return false;
        }
        let Some(mut out) = try_alloc_zeroed(expected) else {
            return false;
        };
        let copy_w = w.min(width as usize);
        let copy_h = h.min(height as usize);
        let src_stride = (width as usize).saturating_mul(4);
        let dst_stride = w.saturating_mul(4);
        for y in 0..copy_h {
            let src_row_start = y.saturating_mul(src_stride);
            let dst_row_start = y.saturating_mul(dst_stride);
            let row_bytes = copy_w.saturating_mul(4);
            if src_row_start.saturating_add(row_bytes) > pixels.len() {
                break;
            }
            let src_row = &pixels[src_row_start..src_row_start + row_bytes];
            let dst_row = &mut out[dst_row_start..dst_row_start + row_bytes];
            if swap_rb {
                for (s, d) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                    d[3] = s[3];
                }
            } else {
                dst_row.copy_from_slice(src_row);
            }
        }
        res.cpu_bytes = out;
        res.cpu_dirty = true;
        res.gpu_dirty = false;
        res.readback_valid_subs.clear();
        true
    }
}

/// Resolves an `IDXGISurface` COM pointer created by `al-hle::d3d11_com` into a
/// [`DxgiSurfaceTarget`] handle for Direct2D surface interop.
///
/// # Safety
/// `ptr` must be null or a valid guest COM pointer.
#[must_use]
pub unsafe fn dxgi_surface_target(ptr: *mut c_void) -> Option<DxgiSurfaceTarget> {
    let obj = unsafe { valid_obj(ptr.cast::<D3d11ComObject>()) }?;
    let rid = obj.payload.resource_id()?;
    let state = Arc::clone(obj.payload.state());
    let inner = state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let D3d11ResourceMeta::Texture2D { desc } = inner.resources.get(&rid)?.meta else {
        return None;
    };
    Some(DxgiSurfaceTarget {
        state: Arc::clone(&state),
        res_id: rid,
        width: desc.width,
        height: desc.height,
        dxgi_format: desc.format,
    })
}

/// Convenience helper for creating a standalone D3D11 device/context bound to an explicit bridge.
pub fn create_d3d11_device_with_bridge(
    bridge: &Arc<D3D12ComBridge>,
    adapter_id: u64,
    feature_level: u32,
    flags: u32,
    driver_type: u32,
) -> (*mut D3d11ComObject, *mut D3d11ComObject) {
    let state = D3d11DeviceState::new(
        Arc::clone(bridge),
        adapter_id,
        feature_level,
        flags,
        driver_type,
    );
    (
        alloc_obj(D3d11Payload::Device(Arc::clone(&state))),
        alloc_obj(D3d11Payload::DeviceContext(state)),
    )
}

#[cfg(test)]
mod dual_src_blend_tests {
    use super::*;
    use crate::d3d12_com::{blend_uses_dual_src, is_dual_src_blend_factor};
    use al_shader::dxbc::{build_dxbc_container, encode_dxbc_signature_chunk};

    fn pack_shex(version: u32, tokens: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity((tokens.len() + 2) * 4);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&((tokens.len() + 2) as u32).to_le_bytes());
        for &t in tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    fn build_ps_dxbc(two_outputs: bool) -> Vec<u8> {
        let isgn = encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 3, 0, 0x0F)]);
        let osgn = if two_outputs {
            encode_dxbc_signature_chunk(&[
                ("SV_Target", 0, 0, 3, 0, 0x0F),
                ("SV_Target", 1, 0, 3, 1, 0x0F),
            ])
        } else {
            encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)])
        };
        let mut body = vec![
            // dcl_output o0.xyzw
            0x0300_0065,
            0x0010_20F2,
            0x0000_0000,
        ];
        if two_outputs {
            // dcl_output o1.xyzw
            body.extend_from_slice(&[0x0300_0065, 0x0010_20F2, 0x0000_0001]);
        }
        // mov o0.xyzw, l(1.0, 0.5, 0.25, 1.0)
        body.extend_from_slice(&[
            0x0800_0036,
            0x0010_20F2,
            0x0000_0000,
            0x0000_4002,
            1.0f32.to_bits(),
            0.5f32.to_bits(),
            0.25f32.to_bits(),
            1.0f32.to_bits(),
        ]);
        if two_outputs {
            // mov o1.xyzw, l(0.5, 0.5, 0.5, 1.0)
            body.extend_from_slice(&[
                0x0800_0036,
                0x0010_20F2,
                0x0000_0001,
                0x0000_4002,
                0.5f32.to_bits(),
                0.5f32.to_bits(),
                0.5f32.to_bits(),
                1.0f32.to_bits(),
            ]);
        }
        // ret
        body.push(0x0100_003E);
        let shex = pack_shex(0x0000_0050, &body);
        build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
    }

    fn collect_index_decorations(words: &[u32]) -> Vec<u32> {
        let mut out = Vec::new();
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xFFFF;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            // OpDecorate (71) <target> Index (32) <value>
            if op == 71 && wc == 4 && words[i + 2] == 32 {
                out.push(words[i + 3]);
            }
            i += wc;
        }
        out.sort_unstable();
        out
    }

    #[test]
    fn entry299_dual_source_factor_detection_and_spirv_index_decorations() {
        for f in 0..=25u32 {
            assert_eq!(is_dual_src_blend_factor(f), (16..=19).contains(&f));
        }

        let mut en = [false; 8];
        let mut src = [2u32; 8];
        let mut dst = [1u32; 8];
        let src_a = [2u32; 8];
        let mut dst_a = [1u32; 8];
        assert!(!blend_uses_dual_src(&en, &src, &dst, &src_a, &dst_a, 1));

        // Disabled RT0 referencing SRC1_COLOR does not request dual-source outputs.
        src[0] = 16;
        assert!(!blend_uses_dual_src(&en, &src, &dst, &src_a, &dst_a, 1));

        // Enabled RT0 referencing SRC1_COLOR / INV_SRC1_COLOR requests dual-source outputs.
        en[0] = true;
        dst[0] = 17;
        assert!(blend_uses_dual_src(&en, &src, &dst, &src_a, &dst_a, 1));

        // Alpha dual-source factor on RT1 only activates when num_rts covers slot 1.
        src[0] = 2;
        dst[0] = 1;
        en[1] = true;
        dst_a[1] = 19;
        assert!(!blend_uses_dual_src(&en, &src, &dst, &src_a, &dst_a, 1));
        assert!(blend_uses_dual_src(&en, &src, &dst, &src_a, &dst_a, 2));

        use crate::SimulatedRhiDevice;
        use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
        use al_rhi::GraphicsDevice;
        let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d11-dualsrc-test",
            "AnotherLayer",
            "0.1.0",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge");
        let single_ps = build_ps_dxbc(false);
        assert_eq!(
            bridge
                .compile_ps_dual_source_spirv(&single_ps, "e299_single_ps")
                .expect("single-output ps should inspect cleanly"),
            None
        );

        let dual_ps = build_ps_dxbc(true);
        let words = bridge
            .compile_ps_dual_source_spirv(&dual_ps, "e299_dual_ps")
            .expect("dual-source ps should lower cleanly")
            .expect("dual-source ps should emit Index decorations");
        assert_eq!(collect_index_decorations(&words), vec![0, 1]);
    }

    #[test]
    fn entry470_hs_ds_gs_vtables_and_iids_wired() {
        assert_ne!(VTBL_DEVICE1.0[13], s_ni()); // CreateGeometryShader
        assert_ne!(VTBL_DEVICE1.0[16], s_ni()); // CreateHullShader
        assert_ne!(VTBL_DEVICE1.0[17], s_ni()); // CreateDomainShader
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[22], s_vd()); // GSSetConstantBuffers
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[23], s_vd()); // GSSetShader
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[31], s_vd()); // GSSetShaderResources
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[32], s_vd()); // GSSetSamplers
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[59], s_vd()); // HSSetShaderResources
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[60], s_vd()); // HSSetShader
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[61], s_vd()); // HSSetSamplers
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[62], s_vd()); // HSSetConstantBuffers
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[63], s_vd()); // DSSetShaderResources
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[64], s_vd()); // DSSetShader
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[65], s_vd()); // DSSetSamplers
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[66], s_vd()); // DSSetConstantBuffers
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[120], s_vd()); // HSSetConstantBuffers1
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[121], s_vd()); // DSSetConstantBuffers1
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[122], s_vd()); // GSSetConstantBuffers1
        assert_ne!(IID_ID3D11_GEOMETRY_SHADER, IID_ID3D11_VERTEX_SHADER);
        assert_ne!(IID_ID3D11_HULL_SHADER, IID_ID3D11_DOMAIN_SHADER);
        assert_ne!(IID_ID3D11_HULL_SHADER, IID_ID3D11_GEOMETRY_SHADER);
    }

    #[test]
    fn entry483_deferred_context_map_no_overwrite_subresource_and_shared_pso_cache() {
        use crate::SimulatedRhiDevice;
        use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
        use al_rhi::GraphicsDevice;

        unsafe {
            let sim =
                SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
            let caps = sim.capabilities().clone();
            let budget = sim.query_memory_budget().expect("budget");
            let rec = FlightRecorder::new(ProvenanceMetadata::new(
                "d3d11-deferred-test",
                "AnotherLayer",
                "0.1.0",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            ));
            let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge");
            let state = D3d11DeviceState::new(bridge, 1, 0xB000, 0, 1);
            let dev_raw = alloc_obj(D3d11Payload::Device(Arc::clone(&state)));
            let imm_raw = alloc_obj(D3d11Payload::DeviceContext(Arc::clone(&state)));

            let mut def0_ptr: *mut c_void = ptr::null_mut();
            let mut def1_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_deferred_ctx_impl(dev_raw, 0, &mut def0_ptr),
                S_OK
            );
            assert_eq!(
                dev_create_deferred_ctx_impl(dev_raw, 0, &mut def1_ptr),
                S_OK
            );
            let def0 = def0_ptr.cast::<D3d11ComObject>();
            let def1 = def1_ptr.cast::<D3d11ComObject>();

            // 1. Dynamic buffer: Map(WRITE_DISCARD) -> Unmap -> Map(WRITE_NO_OVERWRITE) -> Unmap
            // must preserve earlier bytes written in the same command list.
            let bdesc = D3d11BufferDesc {
                byte_width: 64,
                usage: D3D11_USAGE_DYNAMIC,
                bind_flags: D3D11_BIND_VERTEX_BUFFER,
                cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let mut vb_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_buffer_impl(dev_raw, &bdesc, ptr::null(), &mut vb_ptr),
                S_OK
            );
            let vb = vb_ptr.cast::<D3d11ComObject>();

            let mut mapped = D3d11MappedSubresource {
                p_data: ptr::null_mut(),
                row_pitch: 0,
                depth_pitch: 0,
            };
            assert_eq!(
                ctx_map_impl(def0, vb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mut mapped),
                S_OK
            );
            ptr::write_bytes(mapped.p_data.cast::<u8>(), 0xAA, 32);
            ctx_unmap_impl(def0, vb, 0);

            assert_eq!(
                ctx_map_impl(def0, vb, 0, D3D11_MAP_WRITE_NO_OVERWRITE, 0, &mut mapped),
                S_OK
            );
            ptr::write_bytes(mapped.p_data.cast::<u8>().add(32), 0xBB, 32);
            ctx_unmap_impl(def0, vb, 0);

            let mut cl_buf_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(ctx_finish_command_list_impl(def0, 0, &mut cl_buf_ptr), S_OK);
            let cl_buf = cl_buf_ptr.cast::<D3d11ComObject>();
            if let D3d11Payload::CommandList(cl) = &(*cl_buf).payload {
                assert_eq!(cl.pending.scratch_uploads.len(), 2);
                let second = &cl.pending.scratch_uploads[1].1;
                assert!(second[..32].iter().all(|&b| b == 0xAA));
                assert!(second[32..].iter().all(|&b| b == 0xBB));
            } else {
                panic!("expected CommandList payload");
            }

            // 2. Simultaneous deferred Map of two distinct subresources must stay isolated.
            let tdesc = D3d11Texture2dDesc {
                width: 4,
                height: 4,
                mip_levels: 2,
                array_size: 1,
                format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D11_USAGE_DYNAMIC,
                bind_flags: 0x08, // D3D11_BIND_SHADER_RESOURCE
                cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                misc_flags: 0,
            };
            let mut tex_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &tdesc, ptr::null(), &mut tex_ptr),
                S_OK
            );
            let tex = tex_ptr.cast::<D3d11ComObject>();

            let mut m0 = D3d11MappedSubresource {
                p_data: ptr::null_mut(),
                row_pitch: 0,
                depth_pitch: 0,
            };
            let mut m1 = m0;
            assert_eq!(
                ctx_map_impl(def0, tex, 0, D3D11_MAP_WRITE_DISCARD, 0, &mut m0),
                S_OK
            );
            assert_eq!(
                ctx_map_impl(def0, tex, 1, D3D11_MAP_WRITE_DISCARD, 0, &mut m1),
                S_OK
            );
            ptr::write_bytes(m0.p_data.cast::<u8>(), 0x11, 64);
            ptr::write_bytes(m1.p_data.cast::<u8>(), 0x22, 16);
            ctx_unmap_impl(def0, tex, 1);
            ctx_unmap_impl(def0, tex, 0);

            let mut cl_tex_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(ctx_finish_command_list_impl(def0, 0, &mut cl_tex_ptr), S_OK);
            let cl_tex = cl_tex_ptr.cast::<D3d11ComObject>();
            if let D3d11Payload::CommandList(cl) = &(*cl_tex).payload {
                assert_eq!(cl.pending.scratch_uploads.len(), 2);
                assert!(cl.pending.scratch_uploads[0].1.iter().all(|&b| b == 0x22));
                assert!(cl.pending.scratch_uploads[1].1.iter().all(|&b| b == 0x11));
            } else {
                panic!("expected CommandList payload");
            }

            // 3. Shared device-level PSO cache across deferred contexts and out-of-order execution.
            let ps_dxbc = build_ps_dxbc(false);
            let mut vs_ptr: *mut c_void = ptr::null_mut();
            let mut ps_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_vs_impl(
                    dev_raw,
                    ps_dxbc.as_ptr().cast(),
                    ps_dxbc.len(),
                    ptr::null_mut(),
                    &mut vs_ptr
                ),
                S_OK
            );
            assert_eq!(
                dev_create_ps_impl(
                    dev_raw,
                    ps_dxbc.as_ptr().cast(),
                    ps_dxbc.len(),
                    ptr::null_mut(),
                    &mut ps_ptr
                ),
                S_OK
            );
            let vs = vs_ptr.cast::<D3d11ComObject>();
            let ps = ps_ptr.cast::<D3d11ComObject>();
            let vs_id = (*vs).payload.object_id();
            let ps_id = (*ps).payload.object_id();
            with_ctx_state_mut(&*def0, |c| {
                c.vs_id = Some(vs_id);
                c.ps_id = Some(ps_id);
            });
            with_ctx_state_mut(&*def1, |c| {
                c.vs_id = Some(vs_id);
                c.ps_id = Some(ps_id);
            });

            ensure_gfx_pso_and_emit_draw(&*def0, |pso_id, bindings| {
                D3d12ExecCommand::DrawInstanced {
                    pso_id,
                    bindings,
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                }
            });
            ensure_gfx_pso_and_emit_draw(&*def1, |pso_id, bindings| {
                D3d12ExecCommand::DrawInstanced {
                    pso_id,
                    bindings,
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                }
            });

            let mut cl0_ptr: *mut c_void = ptr::null_mut();
            let mut cl1_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(ctx_finish_command_list_impl(def0, 0, &mut cl0_ptr), S_OK);
            assert_eq!(ctx_finish_command_list_impl(def1, 0, &mut cl1_ptr), S_OK);
            let cl0 = cl0_ptr.cast::<D3d11ComObject>();
            let cl1 = cl1_ptr.cast::<D3d11ComObject>();
            assert_eq!(
                state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .gfx_pso_cache
                    .len(),
                1
            );
            // Execute def1's command list first: it must still carry the uncommitted PSO spec.
            if let (D3d11Payload::CommandList(c0), D3d11Payload::CommandList(c1)) =
                (&(*cl0).payload, &(*cl1).payload)
            {
                assert_eq!(c0.pending.pending_gfx_psos.len(), 1);
                assert_eq!(c1.pending.pending_gfx_psos.len(), 1);
                assert_eq!(
                    c0.pending.pending_gfx_psos.keys().next(),
                    c1.pending.pending_gfx_psos.keys().next()
                );
            } else {
                panic!("expected CommandList payloads");
            }
            ctx_execute_command_list_impl(imm_raw, cl1, 1);
            assert_eq!(
                state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .pending
                    .pending_gfx_psos
                    .len(),
                1
            );

            // Clean up all COM allocations.
            for raw in [
                cl1, cl0, ps, vs, cl_tex, tex, cl_buf, vb, def1, def0, imm_raw, dev_raw,
            ] {
                drop(Box::from_raw(raw));
            }
        }
    }

    #[test]
    fn entry573_compute_deferred_ctx_unsubmitted_pso_requeued_on_imm() {
        let (dev_raw, imm_raw) = make_synthetic_d3d11_device_and_ctx("entry573_cs_deferred");
        let state = unsafe { Arc::clone(valid_obj(imm_raw).unwrap().payload.state()) };
        unsafe {
            let mut def_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(dev_create_deferred_ctx_impl(dev_raw, 0, &mut def_ptr), S_OK);
            let def = def_ptr.cast::<D3d11ComObject>();

            // Register a synthetic compute shader entry directly (no live GPU needed).
            let cs_id = state.alloc_id();
            let cs_obj = alloc_obj(D3d11Payload::ComputeShader {
                state: Arc::clone(&state),
                id: cs_id,
            });
            state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .cs_shaders
                .insert(
                    cs_id,
                    D3d11ShaderEntry {
                        compiled: Arc::new(CompiledDxbcShader {
                            name: "synthetic_cs_573".to_owned(),
                            stage: al_shader::ShaderStage::Compute,
                            wave_target: al_shader::WaveTarget::Wave64,
                            decoded_instruction_count: 0,
                            lowered_ir_ops: 0,
                            has_dxil: false,
                            bindings: Vec::new(),
                            workgroup_size: [8, 8, 1],
                            input_signature: Vec::new(),
                            output_signature: Vec::new(),
                            spirv: al_shader::SpirvCompileResult {
                                words: vec![0x0723_0203u32, 0x0001_0500, 0, 1, 0],
                                validation: al_shader::SpirvValidationReport {
                                    version: 0x0001_0500,
                                    bound: 1,
                                    instruction_count: 0,
                                    execution_model: 0,
                                    uses_ray_query: false,
                                    uses_subgroup_ops: false,
                                    uses_image_sampling: false,
                                    uses_uniform_buffers: false,
                                    uses_bindless_descriptors: false,
                                    selection_merge_count: 0,
                                    loop_merge_count: 0,
                                },
                            },
                        }),
                        shifted_ps_words: None,
                        shifted_ps_dual_src_words: None,
                        raw_bytecode: None,
                        bindings: Vec::new(),
                    },
                );

            // 1. Dispatch on deferred context first: populates cmp_pso_cache while leaving
            // submitted_cmp_psos empty.
            ctx_cs_set_shader_impl(def, cs_obj, ptr::null(), 0);
            ctx_dispatch_impl(def, 4, 4, 1);

            let mut cl_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(ctx_finish_command_list_impl(def, 0, &mut cl_ptr), S_OK);
            let cl = cl_ptr.cast::<D3d11ComObject>();
            assert_eq!(ctx_get_context_flags_impl(cl), 0);

            {
                let inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                assert_eq!(inner.cmp_pso_cache.len(), 1);
                assert!(inner.submitted_cmp_psos.is_empty());
                assert!(inner.pending.pending_cmp_psos.is_empty());
            }

            // 2. Dispatch the same compute shader on immediate context BEFORE executing cl.
            // It must still enqueue the unsubmitted PSO spec into immediate pending_cmp_psos.
            ctx_cs_set_shader_impl(imm_raw, cs_obj, ptr::null(), 0);
            ctx_dispatch_impl(imm_raw, 2, 2, 1);
            {
                let inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                assert_eq!(inner.pending.pending_cmp_psos.len(), 1);
                assert_eq!(inner.pending.commands.len(), 1);
            }

            // 3. Execute the deferred command list with restore_context_state = TRUE.
            ctx_execute_command_list_impl(imm_raw, cl, 1);
            {
                let inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                assert_eq!(inner.pending.pending_cmp_psos.len(), 1);
                assert_eq!(inner.pending.commands.len(), 2);
                assert_eq!(inner.ctx.cs_id, Some(cs_id));
            }

            for raw in [cl, cs_obj, def, imm_raw, dev_raw] {
                drop(Box::from_raw(raw));
            }
        }
    }

    #[test]
    fn entry486_typeless_srgb_promotion_and_dxgi_surface_target() {
        use crate::SimulatedRhiDevice;
        use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
        use al_rhi::GraphicsDevice;

        let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d11-srgb-dxgi-test",
            "AnotherLayer",
            "0.1.0",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge");
        let (dev_raw, imm_raw) = create_d3d11_device_with_bridge(&bridge, 0, 0xB000, 0, 1);
        unsafe {
            // 1. Typeless 2D texture (R8G8B8A8_TYPELESS = 27) + sRGB RTV (29) promotes spec format.
            let td_off = D3d11Texture2dDesc {
                width: 64,
                height: 64,
                mip_levels: 1,
                array_size: 1,
                format: 27,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let mut tex_off: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &td_off, ptr::null(), &mut tex_off),
                S_OK
            );
            let rtv_desc_off = D3d11RenderTargetViewDesc {
                format: 29,
                view_dimension: 4,
                data: [0; 3],
            };
            let mut rtv_off: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_rtv_impl(dev_raw, tex_off.cast(), &rtv_desc_off, &mut rtv_off),
                S_OK
            );
            // Entry #487/#490: typeless textures keep their typeless base format so linear
            // UNORM and UNORM_SRGB RTV views can coexist via SetRenderTargetFormatOverrides.
            let off_rid = (*tex_off.cast::<D3d11ComObject>())
                .payload
                .resource_id()
                .unwrap();
            let off_state = (*dev_raw).payload.state();
            {
                let inner = off_state.inner.lock().unwrap();
                match inner.resources.get(&off_rid).unwrap().spec.kind {
                    D3d12ExecResourceKind::Texture2D { dxgi_format, .. } => {
                        assert_eq!(dxgi_format, 27)
                    }
                    _ => panic!("expected Texture2D"),
                }
            }
            let rtv_off_id = (*rtv_off.cast::<D3d11ComObject>()).payload.object_id();
            {
                let inner = off_state.inner.lock().unwrap();
                match inner.views.get(&rtv_off_id).unwrap().kind {
                    D3d11ViewKind::Rtv(d) => assert_eq!(d.format, 29),
                    _ => panic!("expected RTV"),
                }
            }

            // 2. Typeless MSAA texture (B8G8R8A8_TYPELESS = 90) + sRGB RTV (91) keeps base 90.
            let td_msaa = D3d11Texture2dDesc {
                width: 64,
                height: 64,
                mip_levels: 1,
                array_size: 1,
                format: 90,
                sample_desc: DxgiSampleDesc {
                    count: 4,
                    quality: 0,
                },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_RENDER_TARGET,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let mut tex_msaa: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &td_msaa, ptr::null(), &mut tex_msaa),
                S_OK
            );
            let rtv_desc_msaa = D3d11RenderTargetViewDesc {
                format: 91,
                view_dimension: 6,
                data: [0; 3],
            };
            let mut rtv_msaa: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_rtv_impl(dev_raw, tex_msaa.cast(), &rtv_desc_msaa, &mut rtv_msaa),
                S_OK
            );
            let msaa_rid = (*tex_msaa.cast::<D3d11ComObject>())
                .payload
                .resource_id()
                .unwrap();
            {
                let inner = off_state.inner.lock().unwrap();
                match inner.resources.get(&msaa_rid).unwrap().spec.kind {
                    D3d12ExecResourceKind::Texture2DMsaa { dxgi_format, .. } => {
                        assert_eq!(dxgi_format, 90);
                    }
                    _ => panic!("expected Texture2DMsaa"),
                }
            }
            let rtv_msaa_id = (*rtv_msaa.cast::<D3d11ComObject>()).payload.object_id();
            {
                let inner = off_state.inner.lock().unwrap();
                match inner.views.get(&rtv_msaa_id).unwrap().kind {
                    D3d11ViewKind::Rtv(d) => assert_eq!(d.format, 91),
                    _ => panic!("expected RTV"),
                }
            }

            // 3. DxgiSurfaceTarget roundtrip writes RGBA pixels with BGRA->RGBA swap and marks cpu_dirty.
            let td_hud = D3d11Texture2dDesc {
                width: 2,
                height: 2,
                mip_levels: 1,
                array_size: 1,
                format: 28,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let mut tex_hud: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &td_hud, ptr::null(), &mut tex_hud),
                S_OK
            );
            let target = dxgi_surface_target(tex_hud).expect("dxgi surface target");
            assert_eq!(
                (target.width, target.height, target.dxgi_format),
                (2, 2, 28)
            );
            let bgra = [
                10u8, 20, 30, 255, 40, 50, 60, 200, 70, 80, 90, 128, 1, 2, 3, 255,
            ];
            assert!(target.write_pixels(2, 2, true, &bgra));
            {
                let inner = off_state.inner.lock().unwrap();
                let res = inner.resources.get(&target.res_id).unwrap();
                assert!(res.cpu_dirty);
                assert_eq!(&res.cpu_bytes[0..4], &[30, 20, 10, 255]);
                assert_eq!(&res.cpu_bytes[4..8], &[60, 50, 40, 200]);
            }

            for raw in [
                rtv_msaa.cast::<D3d11ComObject>(),
                tex_msaa.cast::<D3d11ComObject>(),
                rtv_off.cast::<D3d11ComObject>(),
                tex_off.cast::<D3d11ComObject>(),
                tex_hud.cast::<D3d11ComObject>(),
                imm_raw,
                dev_raw,
            ] {
                drop(Box::from_raw(raw));
            }
        }
    }

    #[test]
    fn entry490_d3d11_typeless_dual_rtv_emits_format_overrides() {
        use crate::SimulatedRhiDevice;
        use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
        use al_rhi::GraphicsDevice;

        let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d11-dual-rtv-test",
            "AnotherLayer",
            "0.1.0",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge");
        let (dev_raw, imm_raw) = create_d3d11_device_with_bridge(&bridge, 0, 0xB000, 0, 1);
        unsafe {
            let td = D3d11Texture2dDesc {
                width: 64,
                height: 64,
                mip_levels: 1,
                array_size: 1,
                format: 27, // R8G8B8A8_TYPELESS
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let mut tex: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &td, ptr::null(), &mut tex),
                S_OK
            );
            let mut rtv_unorm: *mut c_void = ptr::null_mut();
            let desc_unorm = D3d11RenderTargetViewDesc {
                format: 28,
                view_dimension: 4,
                data: [0; 3],
            };
            assert_eq!(
                dev_create_rtv_impl(dev_raw, tex.cast(), &desc_unorm, &mut rtv_unorm),
                S_OK
            );
            let mut rtv_srgb: *mut c_void = ptr::null_mut();
            let desc_srgb = D3d11RenderTargetViewDesc {
                format: 29,
                view_dimension: 4,
                data: [0; 3],
            };
            assert_eq!(
                dev_create_rtv_impl(dev_raw, tex.cast(), &desc_srgb, &mut rtv_srgb),
                S_OK
            );
            let tex_rid = (*tex.cast::<D3d11ComObject>())
                .payload
                .resource_id()
                .unwrap();
            let state = (*dev_raw).payload.state();
            {
                let mut inner = state.inner.lock().unwrap();
                match inner.resources.get(&tex_rid).unwrap().spec.kind {
                    D3d12ExecResourceKind::Texture2D { dxgi_format, .. } => {
                        assert_eq!(dxgi_format, 27);
                    }
                    _ => panic!("expected Texture2D"),
                }
                inner.ctx.vs_id = Some(42);
                inner.ctx.ps_id = Some(43);
                for fmt in [28u32, 29u32] {
                    let key = GfxPsoCacheKey {
                        vs_id: 42,
                        hs_id: 0,
                        ds_id: 0,
                        gs_id: 0,
                        ps_id: 43,
                        layout_id: 0,
                        blend_id: 0,
                        ds_id_state: 0,
                        rs_id: 0,
                        num_rts: 1,
                        rtv_formats: [fmt, 0, 0, 0, 0, 0, 0, 0],
                        dsv_format: 0,
                        sample_count: 1,
                    };
                    inner.gfx_pso_cache.insert(key, 700 + u64::from(fmt));
                }
            }
            let rtv_u_ptr = rtv_unorm.cast::<D3d11ComObject>();
            let rtv_s_ptr = rtv_srgb.cast::<D3d11ComObject>();
            ctx_om_set_render_targets_impl(imm_raw, 1, &rtv_u_ptr, ptr::null_mut());
            ctx_draw_impl(imm_raw, 3, 0);
            ctx_om_set_render_targets_impl(imm_raw, 1, &rtv_s_ptr, ptr::null_mut());
            ctx_draw_impl(imm_raw, 3, 0);
            let overrides: Vec<Vec<Option<u32>>> = {
                let inner = state.inner.lock().unwrap();
                inner
                    .pending
                    .commands
                    .iter()
                    .filter_map(|cmd| match cmd {
                        D3d12ExecCommand::SetRenderTargetFormatOverrides { rtv_dxgi_formats } => {
                            Some(rtv_dxgi_formats.clone())
                        }
                        _ => None,
                    })
                    .collect()
            };
            assert_eq!(overrides, vec![vec![Some(28)], vec![Some(29)]]);
            for raw in [
                rtv_srgb.cast::<D3d11ComObject>(),
                rtv_unorm.cast::<D3d11ComObject>(),
                tex.cast::<D3d11ComObject>(),
                imm_raw,
                dev_raw,
            ] {
                drop(Box::from_raw(raw));
            }
        }
    }

    #[test]
    fn entry497_d3d11_buffer_srv_uav_respects_first_element_and_num_elements() {
        let make_buf = |id: u64, byte_width: u32, structure_byte_stride: u32| D3d11ResourceEntry {
            meta: D3d11ResourceMeta::Buffer {
                desc: D3d11BufferDesc {
                    byte_width,
                    usage: 0,
                    bind_flags: 0x88, // SRV | UAV
                    cpu_access_flags: 0,
                    misc_flags: if structure_byte_stride > 0 {
                        0x40
                    } else {
                        0x20
                    },
                    structure_byte_stride,
                },
            },
            spec: D3d12ExecResourceSpec {
                id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: u64::from(byte_width),
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            cpu_bytes: vec![0u8; byte_width as usize],
            cpu_dirty: false,
            gpu_dirty: false,
            readback_valid_subs: BTreeSet::new(),
            eviction_priority: 0,
            mapped_mode: None,
        };
        let raw_buf = make_buf(1, 1024, 0);
        let struct_buf = make_buf(2, 1024, 28);

        // BUFFEREX raw SRV starting at element 64 (256 B) with 128 elements (512 B)
        let srv_raw = D3d11ViewKind::Srv(D3d11ShaderResourceViewDesc {
            format: 39, // DXGI_FORMAT_R32_TYPELESS
            view_dimension: 11,
            data: [64, 128, 1, 0],
        });
        assert_eq!(buffer_view_byte_range(Some(&raw_buf), &srv_raw), (256, 512));

        // BUFFER raw UAV starting at element 64 (256 B) with NumElements=0 -> remainder
        let uav_raw = D3d11ViewKind::Uav(D3d11UnorderedAccessViewDesc {
            format: 39,
            view_dimension: 1,
            data: [64, 0, 1],
        });
        assert_eq!(buffer_view_byte_range(Some(&raw_buf), &uav_raw), (256, 768));

        // Structured SRV with stride 28 starting at element 4 (112 B) with 10 elements (280 B)
        let srv_struct = D3d11ViewKind::Srv(D3d11ShaderResourceViewDesc {
            format: 0,
            view_dimension: 1,
            data: [4, 10, 0, 0],
        });
        assert_eq!(
            buffer_view_byte_range(Some(&struct_buf), &srv_struct),
            (112, 280)
        );

        // Typed buffer SRV (R32G32B32A32_FLOAT = 2, 16 B/elem) clamped to buffer end
        let srv_typed = D3d11ViewKind::Srv(D3d11ShaderResourceViewDesc {
            format: 2,
            view_dimension: 1,
            data: [60, 10, 0, 0],
        });
        assert_eq!(
            buffer_view_byte_range(Some(&raw_buf), &srv_typed),
            (960, 64)
        );

        // Full collect_bound_slots_for_stage wiring check for SRV/UAV/TexelBuffer
        let mut resources = BTreeMap::new();
        resources.insert(1, raw_buf);
        let mut views = BTreeMap::new();
        views.insert(
            10,
            D3d11ViewEntry {
                resource_id: 1,
                kind: srv_raw,
            },
        );
        views.insert(
            11,
            D3d11ViewEntry {
                resource_id: 1,
                kind: uav_raw,
            },
        );
        let mut srvs = [None; 128];
        srvs[0] = Some(10);
        let mut uavs = [None; 64];
        uavs[0] = Some(11);
        let cbvs = [None; 14];
        let samps = [None; 16];
        let samplers = BTreeMap::new();
        let mut pending = PendingBatch::default();
        let specs = [
            D3d12ExecShaderBindingSpec {
                kind: 2,
                register: 0,
                space: 0,
                spirv_binding: 0,
            },
            D3d12ExecShaderBindingSpec {
                kind: 4,
                register: 0,
                space: 0,
                spirv_binding: 1,
            },
        ];
        let mut out = Vec::new();
        collect_bound_slots_for_stage(
            &mut resources,
            &views,
            &samplers,
            &mut pending,
            None,
            &specs,
            1,
            &cbvs,
            &srvs,
            &samps,
            Some(&uavs),
            &mut out,
        );
        assert!(matches!(
            out[0].payload,
            D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 1,
                offset: 256,
                size: 512
            }
        ));
        assert!(matches!(
            out[1].payload,
            D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 1,
                offset: 256,
                size: 768
            }
        ));
    }

    fn make_synthetic_d3d11_device_and_ctx(
        label: &str,
    ) -> (*mut D3d11ComObject, *mut D3d11ComObject) {
        use crate::SimulatedRhiDevice;
        use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
        use al_rhi::GraphicsDevice;

        let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            label,
            "AnotherLayer",
            "0.1.0",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge");
        let state = D3d11DeviceState::new(bridge, 1, 0xB000, 0, 1);
        let dev = alloc_obj(D3d11Payload::Device(Arc::clone(&state)));
        let ctx = alloc_obj(D3d11Payload::DeviceContext(Arc::clone(&state)));
        (dev, ctx)
    }

    #[test]
    fn entry501_d3d11_update_subresource_preserves_row_zero_and_offsets() {
        // Row offset for y=0 must be 0 (not 1 via dxgi_format_row_count's .max(1)).
        assert_eq!(dxgi_format_row_offset(28, 0), 0);
        assert_eq!(dxgi_format_row_offset(28, 3), 3);
        assert_eq!(dxgi_format_row_offset(71, 0), 0);
        assert_eq!(dxgi_format_row_offset(71, 4), 1);
        assert_eq!(dxgi_format_row_offset(71, 8), 2);
        assert_eq!(dxgi_format_row_count(28, 1), 1);

        let (dev, ctx) = make_synthetic_d3d11_device_and_ctx("d3d11-entry501-row0-test");
        assert!(!dev.is_null() && !ctx.is_null());

        let td = D3d11Texture2dDesc {
            width: 8,
            height: 4,
            mip_levels: 1,
            array_size: 1,
            format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: 0,
            bind_flags: 0x8, // SRV
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let mut tex_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dev_create_texture2d_impl(dev, &td, ptr::null(), &mut tex_raw) },
            S_OK
        );
        let tex = tex_raw.cast::<D3d11ComObject>();
        let tex_id = unsafe { (*tex).payload.resource_id().unwrap() };

        // Full 8x4 image where each row encodes its row index in R.
        let mut src = [0u8; 8 * 4 * 4];
        for y in 0..4usize {
            for x in 0..8usize {
                let off = (y * 8 + x) * 4;
                src[off] = (y as u8) + 10;
                src[off + 1] = x as u8;
                src[off + 2] = 0x55;
                src[off + 3] = 0xFF;
            }
        }
        let full_box = D3d11Box {
            left: 0,
            top: 0,
            front: 0,
            right: 8,
            bottom: 4,
            back: 1,
        };
        unsafe {
            ctx_update_subresource_impl(ctx, tex, 0, &full_box, src.as_ptr().cast(), 8 * 4, 0);
        }
        {
            let st = unsafe { (*ctx).payload.state() };
            let inner = st.inner.lock().unwrap();
            let res = inner.resources.get(&tex_id).unwrap();
            assert_eq!(&res.cpu_bytes[0..4], &[10, 0, 0x55, 0xFF]);
            assert_eq!(&res.cpu_bytes[8 * 4..8 * 4 + 4], &[11, 0, 0x55, 0xFF]);
            assert_eq!(
                &res.cpu_bytes[3 * 8 * 4..3 * 8 * 4 + 4],
                &[13, 0, 0x55, 0xFF]
            );
        }

        // Partial update at top=2 must land on row 2 without shifting rows 0 or 1.
        let patch = [0xAAu8, 0xBB, 0xCC, 0xFF].repeat(8);
        let sub_box = D3d11Box {
            left: 0,
            top: 2,
            front: 0,
            right: 8,
            bottom: 3,
            back: 1,
        };
        unsafe {
            ctx_update_subresource_impl(ctx, tex, 0, &sub_box, patch.as_ptr().cast(), 8 * 4, 0);
        }
        {
            let st = unsafe { (*ctx).payload.state() };
            let inner = st.inner.lock().unwrap();
            let res = inner.resources.get(&tex_id).unwrap();
            assert_eq!(&res.cpu_bytes[0..4], &[10, 0, 0x55, 0xFF]);
            assert_eq!(&res.cpu_bytes[8 * 4..8 * 4 + 4], &[11, 0, 0x55, 0xFF]);
            assert_eq!(
                &res.cpu_bytes[2 * 8 * 4..2 * 8 * 4 + 4],
                &[0xAA, 0xBB, 0xCC, 0xFF]
            );
            assert_eq!(
                &res.cpu_bytes[3 * 8 * 4..3 * 8 * 4 + 4],
                &[13, 0, 0x55, 0xFF]
            );
        }

        unsafe {
            release_impl(tex);
            release_impl(ctx);
            release_impl(dev);
        }
    }

    #[test]
    fn entry503_d3d11_om_uav_binding_and_keep_sentinels() {
        let (dev, ctx) = make_synthetic_d3d11_device_and_ctx("d3d11-entry503-om-uav-test");
        assert_eq!(
            unsafe { *(*ctx).lp_vtbl.add(34) },
            cx_om_rt_uav as *const () as *const c_void
        );

        let td = D3d11Texture2dDesc {
            width: 4,
            height: 4,
            mip_levels: 1,
            array_size: 1,
            format: 28,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: 0,
            bind_flags: 0x20, // D3D11_BIND_RENDER_TARGET
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let mut tex_raw: *mut c_void = ptr::null_mut();
        let mut rtv_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dev_create_texture2d_impl(dev, &td, ptr::null(), &mut tex_raw) },
            S_OK
        );
        let tex = tex_raw.cast::<D3d11ComObject>();
        assert_eq!(
            unsafe { dev_create_rtv_impl(dev, tex, ptr::null(), &mut rtv_raw) },
            S_OK
        );
        let rtv = rtv_raw.cast::<D3d11ComObject>();
        let rtv_id = unsafe { (*rtv).payload.object_id() };

        let bd = D3d11BufferDesc {
            byte_width: 256,
            usage: 0,
            bind_flags: 0x80, // D3D11_BIND_UNORDERED_ACCESS
            cpu_access_flags: 0,
            misc_flags: 0x20, // D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS
            structure_byte_stride: 0,
        };
        let mut buf_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dev_create_buffer_impl(dev, &bd, ptr::null(), &mut buf_raw) },
            S_OK
        );
        let buf = buf_raw.cast::<D3d11ComObject>();
        let uav_desc = D3d11UnorderedAccessViewDesc {
            format: 39,        // DXGI_FORMAT_R32_TYPELESS
            view_dimension: 1, // D3D11_UAV_DIMENSION_BUFFER
            data: [0, 64, 1],  // FirstElement=0, NumElements=64, D3D11_BUFFER_UAV_FLAG_RAW
        };
        let mut uav_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dev_create_uav_impl(dev, buf, &uav_desc, &mut uav_raw) },
            S_OK
        );
        let uav = uav_raw.cast::<D3d11ComObject>();
        let uav_id = unsafe { (*uav).payload.object_id() };

        // Bind RTV0 + UAV1 simultaneously.
        unsafe {
            ctx_om_set_render_targets_and_uavs_impl(
                ctx,
                1,
                &rtv,
                ptr::null_mut(),
                1,
                1,
                &uav,
                ptr::null(),
            );
        }
        {
            let st = unsafe { (*ctx).payload.state() };
            let inner = st.inner.lock().unwrap();
            assert_eq!(inner.ctx.num_rtvs, 1);
            assert_eq!(inner.ctx.rtvs[0], Some(rtv_id));
            assert_eq!(inner.ctx.om_uavs[0], None);
            assert_eq!(inner.ctx.om_uavs[1], Some(uav_id));
        }

        // KEEP_RENDER_TARGETS preserves RTV0 while binding UAV2.
        unsafe {
            ctx_om_set_render_targets_and_uavs_impl(
                ctx,
                D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL,
                ptr::null(),
                ptr::null_mut(),
                2,
                1,
                &uav,
                ptr::null(),
            );
        }
        {
            let st = unsafe { (*ctx).payload.state() };
            let inner = st.inner.lock().unwrap();
            assert_eq!(inner.ctx.rtvs[0], Some(rtv_id));
            assert_eq!(inner.ctx.om_uavs[1], Some(uav_id));
            assert_eq!(inner.ctx.om_uavs[2], Some(uav_id));
        }

        // KEEP_UNORDERED_ACCESS_VIEWS preserves UAV1/UAV2 while clearing RTVs.
        unsafe {
            ctx_om_set_render_targets_and_uavs_impl(
                ctx,
                0,
                ptr::null(),
                ptr::null_mut(),
                0,
                D3D11_KEEP_UNORDERED_ACCESS_VIEWS,
                ptr::null(),
                ptr::null(),
            );
        }
        {
            let st = unsafe { (*ctx).payload.state() };
            let inner = st.inner.lock().unwrap();
            assert_eq!(inner.ctx.num_rtvs, 0);
            assert_eq!(inner.ctx.rtvs[0], None);
            assert_eq!(inner.ctx.om_uavs[1], Some(uav_id));
            assert_eq!(inner.ctx.om_uavs[2], Some(uav_id));
        }

        // OMSetRenderTargets unbinds OM UAVs per D3D11 spec.
        unsafe {
            ctx_om_set_render_targets_impl(ctx, 1, &rtv, ptr::null_mut());
        }
        {
            let st = unsafe { (*ctx).payload.state() };
            let inner = st.inner.lock().unwrap();
            assert_eq!(inner.ctx.rtvs[0], Some(rtv_id));
            assert_eq!(inner.ctx.om_uavs[1], None);
            assert_eq!(inner.ctx.om_uavs[2], None);
        }

        unsafe {
            release_impl(uav);
            release_impl(buf);
            release_impl(rtv);
            release_impl(tex);
            release_impl(ctx);
            release_impl(dev);
        }
    }

    #[test]
    fn entry507_d3d11_cubemap_srv_dimension_and_slice_range() {
        let (dev_raw, ctx_raw) = make_synthetic_d3d11_device_and_ctx("entry507_cubemap_srv");
        let dev = dev_raw.cast::<D3d11ComObject>();
        let ctx = ctx_raw.cast::<D3d11ComObject>();

        // 1. Single cubemap (array_size = 6, D3D11_RESOURCE_MISC_TEXTURECUBE = 0x4).
        let cube_desc = D3d11Texture2dDesc {
            width: 8,
            height: 8,
            mip_levels: 3,
            array_size: 6,
            format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0x4, // D3D11_RESOURCE_MISC_TEXTURECUBE
        };
        let mut cube_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dev_create_texture2d_impl(dev, &cube_desc, ptr::null(), &mut cube_raw) },
            S_OK
        );
        let cube = cube_raw.cast::<D3d11ComObject>();

        // Default SRV (p_desc = NULL) should resolve to TEXTURECUBE (9), not TEXTURE2D (4).
        let mut default_srv_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dev_create_srv_impl(dev, cube, ptr::null(), &mut default_srv_raw) },
            S_OK
        );
        let default_srv = default_srv_raw.cast::<D3d11ComObject>();
        let default_vid = unsafe { (*default_srv).payload.object_id() };

        // Explicit TEXTURECUBE SRV (view_dimension = 9, MostDetailedMip=1, MipLevels=2).
        let cube_srv_desc = D3d11ShaderResourceViewDesc {
            format: 28,
            view_dimension: 9,
            data: [1, 2, 0, 0],
        };
        let (fm, mc, fs, sc) = srv_subresource_range(&cube_srv_desc, Some(&cube_desc));
        assert_eq!((fm, mc, fs, sc), (1, 2, 0, 6));

        // Verify bound slot propagation forwards view_dimension = 9 and array_size = 6.
        {
            let st = unsafe { (*ctx).payload.state() };
            let mut inner = st.inner.lock().unwrap();
            let D3d11ViewKind::Srv(stored_desc) = inner.views.get(&default_vid).unwrap().kind
            else {
                panic!("expected SRV view");
            };
            assert_eq!(stored_desc.view_dimension, 9);
            assert_eq!(
                srv_subresource_range(&stored_desc, Some(&cube_desc)),
                (0, 3, 0, 6)
            );
            let mut slots = [None; 128];
            slots[0] = Some(default_vid);
            let refl = [D3d12ExecShaderBindingSpec {
                kind: 1, // TextureSrv
                register: 0,
                space: 0,
                spirv_binding: 0,
            }];
            let mut pending = PendingBatch::default();
            let mut out = Vec::new();
            let views = inner.views.clone();
            let samplers = inner.samplers.clone();
            let resources = &mut inner.resources;
            collect_bound_slots_for_stage(
                resources,
                &views,
                &samplers,
                &mut pending,
                None,
                &refl,
                2, // PS
                &[None; 14],
                &slots,
                &[None; 16],
                None,
                &mut out,
            );
            assert_eq!(out.len(), 1);
            match &out[0].payload {
                D3d12ExecResolvedBinding::TextureSrv {
                    view_dimension,
                    array_size,
                    mip_levels,
                    ..
                } => {
                    assert_eq!(*view_dimension, 9);
                    assert_eq!(*array_size, 6);
                    assert_eq!(*mip_levels, 3);
                }
                other => panic!("unexpected binding payload: {other:?}"),
            }
        }

        // 2. Cubemap array (array_size = 12 -> 2 cubes).
        let cube_arr_desc = D3d11Texture2dDesc {
            array_size: 12,
            ..cube_desc
        };
        let cube_arr_srv_desc = D3d11ShaderResourceViewDesc {
            format: 28,
            view_dimension: 10, // D3D11_SRV_DIMENSION_TEXTURECUBEARRAY
            data: [0, u32::MAX, 0, 2],
        };
        assert_eq!(
            srv_subresource_range(&cube_arr_srv_desc, Some(&cube_arr_desc)),
            (0, 3, 0, 12)
        );

        unsafe {
            release_impl(default_srv);
            release_impl(cube);
            release_impl(ctx);
            release_impl(dev);
        }
    }

    #[test]
    fn entry512_d3d11_indirect_draw_and_dispatch_emit_commands() {
        let (dev, ctx) = make_synthetic_d3d11_device_and_ctx("entry512_indirect");
        let buf_desc = D3d11BufferDesc {
            byte_width: 64,
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: 0x80, // D3D11_BIND_UNORDERED_ACCESS
            cpu_access_flags: 0,
            misc_flags: 0x10, // D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS
            structure_byte_stride: 0,
        };
        let mut arg_buf: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { dev_create_buffer_impl(dev, &buf_desc, ptr::null(), &mut arg_buf) },
            S_OK
        );
        let arg_buf = arg_buf.cast::<D3d11ComObject>();
        let arg_id = unsafe { valid_obj(arg_buf).unwrap().payload.resource_id().unwrap() };

        // Populate synthetic cached VS/CS entries and bind them (no live Vulkan GPU needed).
        let state = unsafe { Arc::clone(valid_obj(ctx).unwrap().payload.state()) };
        {
            let mut inner = state.inner.lock().unwrap();
            let vs_id = state.alloc_id();
            let cs_id = state.alloc_id();
            let gfx_pso_id = state.alloc_id();
            let cmp_pso_id = state.alloc_id();
            let dummy_validation = al_shader::SpirvValidationReport {
                version: 0x0001_0500,
                bound: 1,
                instruction_count: 0,
                execution_model: 0,
                uses_ray_query: false,
                uses_subgroup_ops: false,
                uses_image_sampling: false,
                uses_uniform_buffers: false,
                uses_bindless_descriptors: false,
                selection_merge_count: 0,
                loop_merge_count: 0,
            };
            let dummy_vs = D3d11ShaderEntry {
                compiled: Arc::new(CompiledDxbcShader {
                    name: "synthetic_vs".to_owned(),
                    stage: al_shader::ShaderStage::Vertex,
                    wave_target: al_shader::WaveTarget::Wave64,
                    decoded_instruction_count: 0,
                    lowered_ir_ops: 0,
                    has_dxil: false,
                    bindings: Vec::new(),
                    workgroup_size: [1, 1, 1],
                    input_signature: Vec::new(),
                    output_signature: Vec::new(),
                    spirv: al_shader::SpirvCompileResult {
                        words: vec![0x0723_0203u32, 0x0001_0500, 0, 1, 0],
                        validation: dummy_validation,
                    },
                }),
                shifted_ps_words: None,
                shifted_ps_dual_src_words: None,
                raw_bytecode: None,
                bindings: Vec::new(),
            };
            let dummy_cs = D3d11ShaderEntry {
                compiled: Arc::new(CompiledDxbcShader {
                    name: "synthetic_cs".to_owned(),
                    stage: al_shader::ShaderStage::Compute,
                    wave_target: al_shader::WaveTarget::Wave64,
                    decoded_instruction_count: 0,
                    lowered_ir_ops: 0,
                    has_dxil: false,
                    bindings: Vec::new(),
                    workgroup_size: [1, 1, 1],
                    input_signature: Vec::new(),
                    output_signature: Vec::new(),
                    spirv: al_shader::SpirvCompileResult {
                        words: vec![0x0723_0203u32, 0x0001_0500, 0, 1, 0],
                        validation: dummy_validation,
                    },
                }),
                shifted_ps_words: None,
                shifted_ps_dual_src_words: None,
                raw_bytecode: None,
                bindings: Vec::new(),
            };
            inner.vs_shaders.insert(vs_id, dummy_vs);
            inner.cs_shaders.insert(cs_id, dummy_cs);
            let pso_key = GfxPsoCacheKey {
                vs_id,
                hs_id: 0,
                ds_id: 0,
                gs_id: 0,
                ps_id: 0,
                layout_id: 0,
                blend_id: 0,
                ds_id_state: 0,
                rs_id: 0,
                num_rts: 0,
                rtv_formats: [0; 8],
                dsv_format: 0,
                sample_count: 1,
            };
            inner.gfx_pso_cache.insert(pso_key, gfx_pso_id);
            inner.cmp_pso_cache.insert(cs_id, cmp_pso_id);
            inner.ctx.vs_id = Some(vs_id);
            inner.ctx.cs_id = Some(cs_id);
        }

        // Verify vtable slots 39, 40, and 42 are wired and null arg buffers are safely ignored.
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[39], s_vd()); // DrawIndexedInstancedIndirect
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[40], s_vd()); // DrawInstancedIndirect
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[42], s_vd()); // DispatchIndirect
        unsafe {
            let vtbl = (*ctx).lp_vtbl;
            let dr_ii_ind: unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11ComObject, u32) =
                std::mem::transmute(*vtbl.add(39));
            let dr_i_ind: unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11ComObject, u32) =
                std::mem::transmute(*vtbl.add(40));
            let disp_ind: unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11ComObject, u32) =
                std::mem::transmute(*vtbl.add(42));
            dr_ii_ind(ctx, ptr::null_mut(), 0);
            dr_i_ind(ctx, ptr::null_mut(), 0);
            disp_ind(ctx, ptr::null_mut(), 0);
            assert!(state.inner.lock().unwrap().pending.commands.is_empty());

            dr_ii_ind(ctx, arg_buf, 16);
            dr_i_ind(ctx, arg_buf, 32);
            disp_ind(ctx, arg_buf, 48);
        }

        {
            let inner = state.inner.lock().unwrap();
            assert!(inner.pending.referenced_res_ids.contains(&arg_id));
            let mut saw_indexed_ind = false;
            let mut saw_draw_ind = false;
            let mut saw_disp_ind = false;
            for cmd in &inner.pending.commands {
                match cmd {
                    D3d12ExecCommand::DrawIndexedIndirect {
                        arg_buf_id,
                        arg_offset,
                        count_buf_id,
                        max_count,
                        stride,
                        ..
                    } => {
                        assert_eq!(*arg_buf_id, arg_id);
                        assert_eq!(*arg_offset, 16);
                        assert_eq!(*count_buf_id, None);
                        assert_eq!(*max_count, 1);
                        assert_eq!(*stride, 20);
                        saw_indexed_ind = true;
                    }
                    D3d12ExecCommand::DrawIndirect {
                        arg_buf_id,
                        arg_offset,
                        count_buf_id,
                        max_count,
                        stride,
                        ..
                    } => {
                        assert_eq!(*arg_buf_id, arg_id);
                        assert_eq!(*arg_offset, 32);
                        assert_eq!(*count_buf_id, None);
                        assert_eq!(*max_count, 1);
                        assert_eq!(*stride, 16);
                        saw_draw_ind = true;
                    }
                    D3d12ExecCommand::DispatchIndirect {
                        arg_buf_id,
                        arg_offset,
                        ..
                    } => {
                        assert_eq!(*arg_buf_id, arg_id);
                        assert_eq!(*arg_offset, 48);
                        saw_disp_ind = true;
                    }
                    _ => {}
                }
            }
            assert!(saw_indexed_ind, "missing DrawIndexedIndirect command");
            assert!(saw_draw_ind, "missing DrawIndirect command");
            assert!(saw_disp_ind, "missing DispatchIndirect command");
        }

        unsafe {
            release_impl(arg_buf);
            release_impl(ctx);
            release_impl(dev);
        }
    }

    #[test]
    fn entry574_d3d11_gs_mrt2_instanced_builds_two_rtv_pso() {
        let (dev_raw, ctx_raw) = make_synthetic_d3d11_device_and_ctx("entry574_gs_mrt2");
        let state = unsafe { Arc::clone(valid_obj(ctx_raw).unwrap().payload.state()) };
        let make_synth_entry = |name: &str, stage: al_shader::ShaderStage, shifted: bool| {
            let words = vec![0x0723_0203u32, 0x0001_0500, 0, 1, 0];
            D3d11ShaderEntry {
                compiled: Arc::new(CompiledDxbcShader {
                    name: name.to_owned(),
                    stage,
                    wave_target: al_shader::WaveTarget::Wave64,
                    decoded_instruction_count: 0,
                    lowered_ir_ops: 0,
                    has_dxil: false,
                    bindings: Vec::new(),
                    workgroup_size: [1, 1, 1],
                    input_signature: Vec::new(),
                    output_signature: Vec::new(),
                    spirv: al_shader::SpirvCompileResult {
                        words: words.clone(),
                        validation: al_shader::SpirvValidationReport {
                            version: 0x0001_0500,
                            bound: 1,
                            instruction_count: 0,
                            execution_model: 0,
                            uses_ray_query: false,
                            uses_subgroup_ops: false,
                            uses_image_sampling: false,
                            uses_uniform_buffers: false,
                            uses_bindless_descriptors: false,
                            selection_merge_count: 0,
                            loop_merge_count: 0,
                        },
                    },
                }),
                shifted_ps_words: shifted.then(|| Arc::new(words)),
                shifted_ps_dual_src_words: None,
                raw_bytecode: None,
                bindings: Vec::new(),
            }
        };

        unsafe {
            let vs_id = state.alloc_id();
            let gs_id = state.alloc_id();
            let ps_id = state.alloc_id();
            {
                let mut inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                inner.vs_shaders.insert(
                    vs_id,
                    make_synth_entry("synth_vs_574", al_shader::ShaderStage::Vertex, false),
                );
                inner.gs_shaders.insert(
                    gs_id,
                    make_synth_entry("synth_gs_574", al_shader::ShaderStage::Geometry, true),
                );
                inner.ps_shaders.insert(
                    ps_id,
                    make_synth_entry("synth_ps_574", al_shader::ShaderStage::Fragment, true),
                );
            }
            let vs_obj = alloc_obj(D3d11Payload::VertexShader {
                state: Arc::clone(&state),
                id: vs_id,
            });
            let gs_obj = alloc_obj(D3d11Payload::GeometryShader {
                state: Arc::clone(&state),
                id: gs_id,
            });
            let ps_obj = alloc_obj(D3d11Payload::PixelShader {
                state: Arc::clone(&state),
                id: ps_id,
            });

            let tex_desc = D3d11Texture2dDesc {
                width: 64,
                height: 64,
                mip_levels: 1,
                array_size: 1,
                format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: 0,
                bind_flags: D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let mut tex0: *mut c_void = ptr::null_mut();
            let mut tex1: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &tex_desc, ptr::null(), &mut tex0),
                S_OK
            );
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &tex_desc, ptr::null(), &mut tex1),
                S_OK
            );
            let mut rtv0: *mut c_void = ptr::null_mut();
            let mut rtv1: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_rtv_impl(dev_raw, tex0.cast(), ptr::null(), &mut rtv0),
                S_OK
            );
            assert_eq!(
                dev_create_rtv_impl(dev_raw, tex1.cast(), ptr::null(), &mut rtv1),
                S_OK
            );

            let rtvs = [rtv0.cast::<D3d11ComObject>(), rtv1.cast::<D3d11ComObject>()];
            ctx_om_set_render_targets_impl(ctx_raw, 2, rtvs.as_ptr(), ptr::null_mut());
            ctx_ia_set_topology_impl(ctx_raw, 1); // D3D11_PRIMITIVE_TOPOLOGY_POINTLIST
            ctx_vs_set_shader_impl(ctx_raw, vs_obj, ptr::null(), 0);
            ctx_gs_set_shader_impl(ctx_raw, gs_obj, ptr::null(), 0);
            ctx_ps_set_shader_impl(ctx_raw, ps_obj, ptr::null(), 0);
            ctx_draw_instanced_impl(ctx_raw, 1, 16, 0, 0);

            {
                let inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                assert_eq!(inner.gfx_pso_specs.len(), 1);
                let spec = inner.gfx_pso_specs.values().next().unwrap();
                assert_eq!(spec.num_rts, 2);
                assert_eq!(spec.rtv_formats[0], 28);
                assert_eq!(spec.rtv_formats[1], 28);
                assert!(spec.gs_spirv.is_some());
                assert!(inner.pending.commands.iter().any(|c| matches!(
                    c,
                    D3d12ExecCommand::DrawInstanced {
                        vertex_count: 1,
                        instance_count: 16,
                        ..
                    }
                )));
            }

            release_impl(rtv1.cast());
            release_impl(rtv0.cast());
            release_impl(tex1.cast());
            release_impl(tex0.cast());
            release_impl(ps_obj);
            release_impl(gs_obj);
            release_impl(vs_obj);
            release_impl(ctx_raw);
            release_impl(dev_raw);
        }
    }

    #[test]
    fn entry575_d3d11_tess_msaa4x_stencil_resolve_records_pso_and_cmd() {
        let (dev_raw, ctx_raw) = make_synthetic_d3d11_device_and_ctx("entry575_tess_msaa_stencil");
        let state = unsafe { Arc::clone(valid_obj(ctx_raw).unwrap().payload.state()) };
        let make_synth_entry = |name: &str, stage: al_shader::ShaderStage, shifted: bool| {
            let words = vec![0x0723_0203u32, 0x0001_0500, 0, 1, 0];
            D3d11ShaderEntry {
                compiled: Arc::new(CompiledDxbcShader {
                    name: name.to_owned(),
                    stage,
                    wave_target: al_shader::WaveTarget::Wave64,
                    decoded_instruction_count: 0,
                    lowered_ir_ops: 0,
                    has_dxil: false,
                    bindings: Vec::new(),
                    workgroup_size: [1, 1, 1],
                    input_signature: Vec::new(),
                    output_signature: Vec::new(),
                    spirv: al_shader::SpirvCompileResult {
                        words: words.clone(),
                        validation: al_shader::SpirvValidationReport {
                            version: 0x0001_0500,
                            bound: 1,
                            instruction_count: 0,
                            execution_model: 0,
                            uses_ray_query: false,
                            uses_subgroup_ops: false,
                            uses_image_sampling: false,
                            uses_uniform_buffers: false,
                            uses_bindless_descriptors: false,
                            selection_merge_count: 0,
                            loop_merge_count: 0,
                        },
                    },
                }),
                shifted_ps_words: shifted.then(|| Arc::new(words)),
                shifted_ps_dual_src_words: None,
                raw_bytecode: None,
                bindings: Vec::new(),
            }
        };
        let vs_id = state.alloc_id();
        let hs_id = state.alloc_id();
        let ds_id = state.alloc_id();
        let ps_id = state.alloc_id();
        {
            let mut inner = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.vs_shaders.insert(
                vs_id,
                make_synth_entry("synth_vs_575", al_shader::ShaderStage::Vertex, false),
            );
            inner.hs_shaders.insert(
                hs_id,
                make_synth_entry("synth_hs_575", al_shader::ShaderStage::Hull, true),
            );
            inner.ds_shaders.insert(
                ds_id,
                make_synth_entry("synth_ds_575", al_shader::ShaderStage::Domain, true),
            );
            inner.ps_shaders.insert(
                ps_id,
                make_synth_entry("synth_ps_575", al_shader::ShaderStage::Fragment, true),
            );
        }

        unsafe {
            let vs_obj = alloc_obj(D3d11Payload::VertexShader {
                state: Arc::clone(&state),
                id: vs_id,
            });
            let hs_obj = alloc_obj(D3d11Payload::HullShader {
                state: Arc::clone(&state),
                id: hs_id,
            });
            let ds_obj = alloc_obj(D3d11Payload::DomainShader {
                state: Arc::clone(&state),
                id: ds_id,
            });
            let ps_obj = alloc_obj(D3d11Payload::PixelShader {
                state: Arc::clone(&state),
                id: ps_id,
            });

            let msaa_color_desc = D3d11Texture2dDesc {
                width: 64,
                height: 64,
                mip_levels: 1,
                array_size: 1,
                format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
                sample_desc: DxgiSampleDesc {
                    count: 4,
                    quality: 0,
                },
                usage: 0,
                bind_flags: D3D11_BIND_RENDER_TARGET,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let msaa_dsv_desc = D3d11Texture2dDesc {
                format: 45, // DXGI_FORMAT_D24_UNORM_S8_UINT
                bind_flags: D3D11_BIND_DEPTH_STENCIL,
                ..msaa_color_desc
            };
            let resolved_desc = D3d11Texture2dDesc {
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                ..msaa_color_desc
            };

            let mut msaa_tex: *mut c_void = ptr::null_mut();
            let mut dsv_tex: *mut c_void = ptr::null_mut();
            let mut resolved_tex: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &msaa_color_desc, ptr::null(), &mut msaa_tex),
                S_OK
            );
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &msaa_dsv_desc, ptr::null(), &mut dsv_tex),
                S_OK
            );
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &resolved_desc, ptr::null(), &mut resolved_tex),
                S_OK
            );

            let mut rtv: *mut c_void = ptr::null_mut();
            let mut dsv: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_rtv_impl(dev_raw, msaa_tex.cast(), ptr::null(), &mut rtv),
                S_OK
            );
            assert_eq!(
                dev_create_dsv_impl(dev_raw, dsv_tex.cast(), ptr::null(), &mut dsv),
                S_OK
            );

            let dss_desc = D3d11DepthStencilDesc {
                depth_enable: 0,
                depth_write_mask: 0,
                depth_func: 8,
                stencil_enable: 1,
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0x00,
                front_face: D3d11DepthStencilOpDesc {
                    stencil_fail_op: 1,
                    stencil_depth_fail_op: 1,
                    stencil_pass_op: 1,
                    stencil_func: 3, // D3D11_COMPARISON_EQUAL
                },
                back_face: D3d11DepthStencilOpDesc {
                    stencil_fail_op: 1,
                    stencil_depth_fail_op: 1,
                    stencil_pass_op: 1,
                    stencil_func: 3,
                },
            };
            let mut dss_obj: *mut c_void = ptr::null_mut();
            assert_eq!(dev_create_ds_impl(dev_raw, &dss_desc, &mut dss_obj), S_OK);

            let rtvs = [rtv.cast::<D3d11ComObject>()];
            ctx_om_set_render_targets_impl(ctx_raw, 1, rtvs.as_ptr(), dsv.cast());
            ctx_om_set_ds_impl(ctx_raw, dss_obj.cast(), 1);
            ctx_ia_set_topology_impl(ctx_raw, 36); // D3D11_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST
            ctx_vs_set_shader_impl(ctx_raw, vs_obj, ptr::null(), 0);
            ctx_hs_set_shader_impl(ctx_raw, hs_obj, ptr::null(), 0);
            ctx_ds_set_shader_impl(ctx_raw, ds_obj, ptr::null(), 0);
            ctx_ps_set_shader_impl(ctx_raw, ps_obj, ptr::null(), 0);
            ctx_draw_impl(ctx_raw, 4, 0);
            ctx_resolve_subresource_impl(ctx_raw, resolved_tex.cast(), 0, msaa_tex.cast(), 0, 28);

            {
                let inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                assert_eq!(inner.gfx_pso_specs.len(), 1);
                let spec = inner.gfx_pso_specs.values().next().unwrap();
                assert_eq!(spec.sample_count, 4);
                assert_eq!(spec.dsv_format, 45);
                assert!(spec.stencil_enable);
                assert_eq!(spec.front_stencil.func, 3);
                assert_eq!(inner.gfx_pso_tess_specs.len(), 1);
                assert!(inner
                    .pending
                    .commands
                    .iter()
                    .any(|c| matches!(c, D3d12ExecCommand::SetTopology(36))));
                assert!(inner
                    .pending
                    .commands
                    .iter()
                    .any(|c| matches!(c, D3d12ExecCommand::ResolveSubresource { .. })));
            }

            release_impl(dss_obj.cast());
            release_impl(dsv.cast());
            release_impl(rtv.cast());
            release_impl(resolved_tex.cast());
            release_impl(dsv_tex.cast());
            release_impl(msaa_tex.cast());
            release_impl(ps_obj);
            release_impl(ds_obj);
            release_impl(hs_obj);
            release_impl(vs_obj);
            release_impl(ctx_raw);
            release_impl(dev_raw);
        }
    }

    #[test]
    fn non_canonical_high_guest_ptrs_rejected() {
        let low = 0x0000_0000_0000_1000usize as *mut D3d11ComObject;
        let high_non_canon = 0x645f_3fa8_0000_0000usize as *mut D3d11ComObject;
        let kernel_hi = 0xFFFF_8000_0000_0000usize as *mut D3d11ComObject;
        for bad in [ptr::null_mut(), low, high_non_canon, kernel_hi] {
            assert!(!is_valid_ptr(bad.cast_const()));
            assert!(!is_valid_mut_ptr(bad));
            unsafe {
                assert!(valid_obj(bad).is_none());
            }
        }
    }

    #[test]
    fn occlusion_query_returns_real_count_and_event_returns_one() {
        let (dev_raw, ctx_raw) = make_synthetic_d3d11_device_and_ctx("occlusion_query_test");
        let state = unsafe { Arc::clone(valid_obj(dev_raw).unwrap().payload.state()) };
        unsafe {
            let mut q_ev_ptr: *mut c_void = ptr::null_mut();
            let ev_desc = D3d11QueryDesc {
                query: 0, // D3D11_QUERY_EVENT
                misc_flags: 0,
            };
            assert_eq!(
                dev_create_query_impl(dev_raw, &ev_desc, &mut q_ev_ptr),
                S_OK
            );
            let q_ev = q_ev_ptr.cast::<D3d11ComObject>();
            ctx_end_impl(ctx_raw, q_ev);
            let mut ev_val: u32 = 0;
            assert_eq!(
                ctx_get_data_impl(ctx_raw, q_ev, (&mut ev_val as *mut u32).cast(), 4, 0),
                S_OK
            );
            assert_eq!(ev_val, 1);

            let mut q_occ_ptr: *mut c_void = ptr::null_mut();
            let occ_desc = D3d11QueryDesc {
                query: D3D11_QUERY_OCCLUSION,
                misc_flags: 0,
            };
            assert_eq!(
                dev_create_query_impl(dev_raw, &occ_desc, &mut q_occ_ptr),
                S_OK
            );
            let q_occ = q_occ_ptr.cast::<D3d11ComObject>();
            let mut occ_val: u64 = 99;
            assert_eq!(
                ctx_get_data_impl(ctx_raw, q_occ, (&mut occ_val as *mut u64).cast(), 8, 0),
                S_FALSE
            );
            ctx_begin_impl(ctx_raw, q_occ);
            ctx_end_impl(ctx_raw, q_occ);
            // Without a live GPU executor, occlusion query returns 0 rather than a fake 1.
            assert_eq!(
                ctx_get_data_impl(ctx_raw, q_occ, (&mut occ_val as *mut u64).cast(), 8, 0),
                S_OK
            );
            assert_eq!(occ_val, 0);

            // Simulate a resolved GPU sample count of 4096 and verify GetData reports it.
            let q_id = valid_obj(q_occ).unwrap().payload.object_id();
            {
                let mut inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let buf_id = inner.queries.get(&q_id).unwrap().result_buf_id;
                assert_ne!(buf_id, 0);
                if let Some(q) = inner.queries.get_mut(&q_id) {
                    q.heap_created = true;
                    q.has_gpu_result = false;
                }
                if let Some(res) = inner.resources.get_mut(&buf_id) {
                    res.cpu_bytes[..8].copy_from_slice(&4096u64.to_le_bytes());
                    res.gpu_dirty = false;
                }
            }
            assert_eq!(
                ctx_get_data_impl(ctx_raw, q_occ, (&mut occ_val as *mut u64).cast(), 8, 0),
                S_OK
            );
            assert_eq!(occ_val, 4096);

            release_impl(q_occ.cast());
            release_impl(q_ev.cast());
            release_impl(ctx_raw);
            release_impl(dev_raw);
        }
    }

    fn make_synth_shader_for_653(
        name: &str,
        stage: al_shader::ShaderStage,
        shifted: bool,
    ) -> D3d11ShaderEntry {
        let words = vec![0x0723_0203u32, 0x0001_0500, 0, 1, 0];
        D3d11ShaderEntry {
            compiled: Arc::new(CompiledDxbcShader {
                name: name.to_owned(),
                stage,
                wave_target: al_shader::WaveTarget::Wave64,
                decoded_instruction_count: 0,
                lowered_ir_ops: 0,
                has_dxil: false,
                bindings: Vec::new(),
                workgroup_size: [1, 1, 1],
                input_signature: Vec::new(),
                output_signature: Vec::new(),
                spirv: al_shader::SpirvCompileResult {
                    words: words.clone(),
                    validation: al_shader::SpirvValidationReport {
                        version: 0x0001_0500,
                        bound: 1,
                        instruction_count: 0,
                        execution_model: 0,
                        uses_ray_query: false,
                        uses_subgroup_ops: false,
                        uses_image_sampling: false,
                        uses_uniform_buffers: false,
                        uses_bindless_descriptors: false,
                        selection_merge_count: 0,
                        loop_merge_count: 0,
                    },
                },
            }),
            shifted_ps_words: shifted.then(|| Arc::new(words)),
            shifted_ps_dual_src_words: None,
            raw_bytecode: None,
            bindings: Vec::new(),
        }
    }

    #[test]
    fn entry653_all_query_types_sizes_lifecycle_and_validation() {
        // Confirm newly wired vtable slots are live.
        assert_ne!(VTBL_DEVICE1.0[25], s_ni()); // CreatePredicate
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[30], s_vd()); // SetPredication
        assert_ne!(VTBL_DEVICE_CONTEXT1.0[86], s_vd()); // GetPredication

        let (dev_raw, ctx_raw) = make_synthetic_d3d11_device_and_ctx("entry653_queries");
        let state = unsafe { Arc::clone(valid_obj(dev_raw).unwrap().payload.state()) };
        let vs_id = state.alloc_id();
        let ps_id = state.alloc_id();
        let cs_id = state.alloc_id();
        {
            let mut inner = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.vs_shaders.insert(
                vs_id,
                make_synth_shader_for_653("vs_653", al_shader::ShaderStage::Vertex, false),
            );
            inner.ps_shaders.insert(
                ps_id,
                make_synth_shader_for_653("ps_653", al_shader::ShaderStage::Fragment, true),
            );
            inner.cs_shaders.insert(
                cs_id,
                make_synth_shader_for_653("cs_653", al_shader::ShaderStage::Compute, false),
            );
        }

        unsafe {
            // Parameter validation on CreateQuery / CreatePredicate.
            assert_eq!(
                dev_create_query_impl(dev_raw, ptr::null(), ptr::null_mut()),
                E_INVALIDARG
            );
            let bad_type = D3d11QueryDesc {
                query: 99,
                misc_flags: 0,
            };
            let mut out: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_query_impl(dev_raw, &bad_type, &mut out),
                E_INVALIDARG
            );
            let bad_flag = D3d11QueryDesc {
                query: D3D11_QUERY_OCCLUSION,
                misc_flags: 0x2,
            };
            assert_eq!(
                dev_create_query_impl(dev_raw, &bad_flag, &mut out),
                E_INVALIDARG
            );
            let valid_ev = D3d11QueryDesc {
                query: D3D11_QUERY_EVENT,
                misc_flags: 0,
            };
            assert_eq!(
                dev_create_query_impl(dev_raw, &valid_ev, ptr::null_mut()),
                S_FALSE
            );

            for bad_pred in [
                D3D11_QUERY_EVENT,
                D3D11_QUERY_OCCLUSION,
                D3D11_QUERY_TIMESTAMP,
                D3D11_QUERY_TIMESTAMP_DISJOINT,
                D3D11_QUERY_PIPELINE_STATISTICS,
            ] {
                let d = D3d11QueryDesc {
                    query: bad_pred,
                    misc_flags: 0,
                };
                assert_eq!(
                    dev_create_predicate_impl(dev_raw, &d, &mut out),
                    E_INVALIDARG
                );
            }
            let pred_desc = D3d11QueryDesc {
                query: D3D11_QUERY_OCCLUSION_PREDICATE,
                misc_flags: D3D11_QUERY_MISC_PREDICATEHINT,
            };
            assert_eq!(
                dev_create_predicate_impl(dev_raw, &pred_desc, ptr::null_mut()),
                S_FALSE
            );

            // Verify exact GetDataSize for every D3D11_QUERY enum value 0..=15.
            let expected_sizes: [(u32, u32); 16] = [
                (D3D11_QUERY_EVENT, 4),
                (D3D11_QUERY_OCCLUSION, 8),
                (D3D11_QUERY_TIMESTAMP, 8),
                (D3D11_QUERY_TIMESTAMP_DISJOINT, 16),
                (D3D11_QUERY_PIPELINE_STATISTICS, 88),
                (D3D11_QUERY_OCCLUSION_PREDICATE, 4),
                (D3D11_QUERY_SO_STATISTICS, 16),
                (D3D11_QUERY_SO_OVERFLOW_PREDICATE, 4),
                (D3D11_QUERY_SO_STATISTICS_STREAM0, 16),
                (D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM0, 4),
                (D3D11_QUERY_SO_STATISTICS_STREAM1, 16),
                (D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM1, 4),
                (D3D11_QUERY_SO_STATISTICS_STREAM2, 16),
                (D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM2, 4),
                (D3D11_QUERY_SO_STATISTICS_STREAM3, 16),
                (D3D11_QUERY_SO_OVERFLOW_PREDICATE_STREAM3, 4),
            ];
            for (qtype, exp_sz) in expected_sizes {
                let d = D3d11QueryDesc {
                    query: qtype,
                    misc_flags: 0,
                };
                let mut qp: *mut c_void = ptr::null_mut();
                assert_eq!(dev_create_query_impl(dev_raw, &d, &mut qp), S_OK);
                let q = qp.cast::<D3d11ComObject>();
                assert_eq!(query_get_data_size_impl(q), exp_sz, "query type {qtype}");

                // Undersized buffer and null-with-nonzero-size return E_INVALIDARG.
                let mut small = [0u8; 88];
                assert_eq!(
                    ctx_get_data_impl(ctx_raw, q, ptr::null_mut(), 4, 0),
                    E_INVALIDARG
                );
                assert_eq!(
                    ctx_get_data_impl(ctx_raw, q, small.as_mut_ptr().cast(), exp_sz - 1, 0),
                    E_INVALIDARG
                );
                // Not ended yet -> S_FALSE.
                assert_eq!(
                    ctx_get_data_impl(ctx_raw, q, ptr::null_mut(), 0, 0),
                    S_FALSE
                );

                // QueryInterface for IID_ID3D11_PREDICATE must fail on non-predicate CreateQuery.
                let mut pred_qi: *mut c_void = ptr::null_mut();
                assert_eq!(
                    qi_impl(q, &IID_ID3D11_PREDICATE, &mut pred_qi),
                    E_NOINTERFACE
                );
                release_impl(q);
            }

            // Predicate QI & refcount check.
            let mut pred_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_predicate_impl(dev_raw, &pred_desc, &mut pred_raw),
                S_OK
            );
            let pred = pred_raw.cast::<D3d11ComObject>();
            let mut pred_qi: *mut c_void = ptr::null_mut();
            assert_eq!(qi_impl(pred, &IID_ID3D11_PREDICATE, &mut pred_qi), S_OK);
            assert_eq!(pred_qi.cast::<D3d11ComObject>(), pred);
            assert_eq!(release_impl(pred_qi.cast()), 1);

            // SO overflow predicate creation via CreatePredicate.
            let so_pred_desc = D3d11QueryDesc {
                query: D3D11_QUERY_SO_OVERFLOW_PREDICATE,
                misc_flags: 0,
            };
            let mut so_pred_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_predicate_impl(dev_raw, &so_pred_desc, &mut so_pred_raw),
                S_OK
            );
            let so_pred = so_pred_raw.cast::<D3d11ComObject>();
            ctx_begin_impl(ctx_raw, so_pred);
            ctx_end_impl(ctx_raw, so_pred);
            let mut so_ovf = 99u32;
            assert_eq!(
                ctx_get_data_impl(ctx_raw, so_pred, (&mut so_ovf as *mut u32).cast(), 4, 0),
                S_OK
            );
            assert_eq!(so_ovf, 0);
            release_impl(so_pred);

            // TIMESTAMP (End without Begin) monotonic ordering.
            let ts_desc = D3d11QueryDesc {
                query: D3D11_QUERY_TIMESTAMP,
                misc_flags: 0,
            };
            let mut ts1_raw: *mut c_void = ptr::null_mut();
            let mut ts2_raw: *mut c_void = ptr::null_mut();
            assert_eq!(dev_create_query_impl(dev_raw, &ts_desc, &mut ts1_raw), S_OK);
            assert_eq!(dev_create_query_impl(dev_raw, &ts_desc, &mut ts2_raw), S_OK);
            let ts1 = ts1_raw.cast::<D3d11ComObject>();
            let ts2 = ts2_raw.cast::<D3d11ComObject>();
            ctx_end_impl(ctx_raw, ts1);
            ctx_end_impl(ctx_raw, ts2);
            let mut t1 = 0u64;
            let mut t2 = 0u64;
            assert_eq!(
                ctx_get_data_impl(ctx_raw, ts1, (&mut t1 as *mut u64).cast(), 8, 0),
                S_OK
            );
            assert_eq!(
                ctx_get_data_impl(ctx_raw, ts2, (&mut t2 as *mut u64).cast(), 8, 0),
                S_OK
            );
            assert!(t2 >= t1);
            release_impl(ts1);
            release_impl(ts2);

            // TIMESTAMP_DISJOINT returns valid frequency and disjoint = 0.
            let dj_desc = D3d11QueryDesc {
                query: D3D11_QUERY_TIMESTAMP_DISJOINT,
                misc_flags: 0,
            };
            let mut dj_raw: *mut c_void = ptr::null_mut();
            assert_eq!(dev_create_query_impl(dev_raw, &dj_desc, &mut dj_raw), S_OK);
            let dj = dj_raw.cast::<D3d11ComObject>();
            ctx_begin_impl(ctx_raw, dj);
            ctx_end_impl(ctx_raw, dj);
            let mut dj_val = D3d11QueryDataTimestampDisjoint {
                frequency: 0,
                disjoint: 1,
            };
            assert_eq!(
                ctx_get_data_impl(
                    ctx_raw,
                    dj,
                    (&mut dj_val as *mut D3d11QueryDataTimestampDisjoint).cast(),
                    16,
                    0
                ),
                S_OK
            );
            assert_eq!(dj_val.frequency, 1_000_000_000);
            assert_eq!(dj_val.disjoint, 0);
            release_impl(dj);

            // PIPELINE_STATISTICS captures real vertex/primitive/shader deltas.
            let ps_desc = D3d11QueryDesc {
                query: D3D11_QUERY_PIPELINE_STATISTICS,
                misc_flags: 0,
            };
            let mut pstat_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_query_impl(dev_raw, &ps_desc, &mut pstat_raw),
                S_OK
            );
            let pstat = pstat_raw.cast::<D3d11ComObject>();
            let vs_obj = alloc_obj(D3d11Payload::VertexShader {
                state: Arc::clone(&state),
                id: vs_id,
            });
            let ps_obj = alloc_obj(D3d11Payload::PixelShader {
                state: Arc::clone(&state),
                id: ps_id,
            });
            let cs_obj = alloc_obj(D3d11Payload::ComputeShader {
                state: Arc::clone(&state),
                id: cs_id,
            });
            ctx_vs_set_shader_impl(ctx_raw, vs_obj, ptr::null(), 0);
            ctx_ps_set_shader_impl(ctx_raw, ps_obj, ptr::null(), 0);
            ctx_cs_set_shader_impl(ctx_raw, cs_obj, ptr::null(), 0);
            ctx_ia_set_topology_impl(ctx_raw, 4); // TRIANGLELIST

            ctx_begin_impl(ctx_raw, pstat);
            ctx_draw_instanced_impl(ctx_raw, 6, 2, 0, 0); // 12 verts, 4 tris
            ctx_dispatch_impl(ctx_raw, 4, 2, 1);
            ctx_end_impl(ctx_raw, pstat);
            let mut stats = D3d11QueryDataPipelineStatistics::default();
            assert_eq!(
                ctx_get_data_impl(
                    ctx_raw,
                    pstat,
                    (&mut stats as *mut D3d11QueryDataPipelineStatistics).cast(),
                    88,
                    0
                ),
                S_OK
            );
            assert_eq!(stats.ia_vertices, 12);
            assert_eq!(stats.ia_primitives, 4);
            assert_eq!(stats.vs_invocations, 12);
            assert_eq!(stats.ps_invocations, 4);
            assert_eq!(stats.cs_invocations, 1);

            // SO statistics returns zeroed 16-byte struct.
            let so_desc = D3d11QueryDesc {
                query: D3D11_QUERY_SO_STATISTICS,
                misc_flags: 0,
            };
            let mut so_raw: *mut c_void = ptr::null_mut();
            assert_eq!(dev_create_query_impl(dev_raw, &so_desc, &mut so_raw), S_OK);
            let so = so_raw.cast::<D3d11ComObject>();
            ctx_begin_impl(ctx_raw, so);
            ctx_end_impl(ctx_raw, so);
            let mut so_val = D3d11QueryDataSoStatistics {
                num_primitives_written: 7,
                primitives_storage_needed: 9,
            };
            assert_eq!(
                ctx_get_data_impl(
                    ctx_raw,
                    so,
                    (&mut so_val as *mut D3d11QueryDataSoStatistics).cast(),
                    16,
                    0
                ),
                S_OK
            );
            assert_eq!(so_val, D3d11QueryDataSoStatistics::default());
            release_impl(so);

            // Occlusion predicate returns 0 before result, 1 after >0 result, and resets on Begin.
            ctx_begin_impl(ctx_raw, pred);
            ctx_end_impl(ctx_raw, pred);
            let mut pval = 9u32;
            assert_eq!(
                ctx_get_data_impl(ctx_raw, pred, (&mut pval as *mut u32).cast(), 4, 0),
                S_OK
            );
            assert_eq!(pval, 0);
            let pred_id = valid_obj(pred).unwrap().payload.object_id();
            {
                let mut inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(q) = inner.queries.get_mut(&pred_id) {
                    q.last_result = 123;
                    q.has_gpu_result = true;
                }
            }
            assert_eq!(
                ctx_get_data_impl(ctx_raw, pred, (&mut pval as *mut u32).cast(), 4, 0),
                S_OK
            );
            assert_eq!(pval, 1);
            ctx_begin_impl(ctx_raw, pred);
            assert_eq!(
                ctx_get_data_impl(ctx_raw, pred, ptr::null_mut(), 0, 0),
                S_FALSE
            );

            // Deferred context routes BeginQuery/EndQuery/ResolveQueryData into deferred pending list.
            let mut def_raw: *mut c_void = ptr::null_mut();
            assert_eq!(dev_create_deferred_ctx_impl(dev_raw, 0, &mut def_raw), S_OK);
            let def = def_raw.cast::<D3d11ComObject>();
            let occ_desc = D3d11QueryDesc {
                query: D3D11_QUERY_OCCLUSION,
                misc_flags: 0,
            };
            let mut dq_raw: *mut c_void = ptr::null_mut();
            assert_eq!(dev_create_query_impl(dev_raw, &occ_desc, &mut dq_raw), S_OK);
            let dq = dq_raw.cast::<D3d11ComObject>();
            let imm_cmds_before = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pending
                .commands
                .len();
            ctx_begin_impl(def, dq);
            ctx_end_impl(def, dq);
            let imm_cmds_after = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pending
                .commands
                .len();
            assert_eq!(imm_cmds_before, imm_cmds_after);
            let def_cmds_len = match &valid_obj(def).unwrap().payload {
                D3d11Payload::DeferredDeviceContext { deferred, .. } => deferred
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .pending
                    .commands
                    .len(),
                _ => 0,
            };
            assert_eq!(def_cmds_len, 3); // BeginQuery + EndQuery + ResolveQueryData

            release_impl(dq);
            release_impl(def);
            release_impl(cs_obj);
            release_impl(ps_obj);
            release_impl(vs_obj);
            release_impl(pstat);
            release_impl(pred);
            release_impl(ctx_raw);
            release_impl(dev_raw);
        }
    }

    #[test]
    fn entry653_set_and_get_predication_and_skipping() {
        let (dev_raw, ctx_raw) = make_synthetic_d3d11_device_and_ctx("entry653_predication");
        let state = unsafe { Arc::clone(valid_obj(dev_raw).unwrap().payload.state()) };
        let vs_id = state.alloc_id();
        let cs_id = state.alloc_id();
        {
            let mut inner = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.vs_shaders.insert(
                vs_id,
                make_synth_shader_for_653("vs_pred", al_shader::ShaderStage::Vertex, false),
            );
            inner.cs_shaders.insert(
                cs_id,
                make_synth_shader_for_653("cs_pred", al_shader::ShaderStage::Compute, false),
            );
        }

        unsafe {
            let vs_obj = alloc_obj(D3d11Payload::VertexShader {
                state: Arc::clone(&state),
                id: vs_id,
            });
            let cs_obj = alloc_obj(D3d11Payload::ComputeShader {
                state: Arc::clone(&state),
                id: cs_id,
            });
            ctx_vs_set_shader_impl(ctx_raw, vs_obj, ptr::null(), 0);
            ctx_cs_set_shader_impl(ctx_raw, cs_obj, ptr::null(), 0);

            // Regular query rejected by SetPredication.
            let reg_desc = D3d11QueryDesc {
                query: D3D11_QUERY_OCCLUSION_PREDICATE,
                misc_flags: 0,
            };
            let mut reg_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_query_impl(dev_raw, &reg_desc, &mut reg_raw),
                S_OK
            );
            let reg = reg_raw.cast::<D3d11ComObject>();
            ctx_set_predication_impl(ctx_raw, reg, 0);
            let mut got_p: *mut c_void = ptr::null_mut();
            let mut got_v = 1i32;
            ctx_get_predication_impl(ctx_raw, &mut got_p, &mut got_v);
            assert!(got_p.is_null());
            assert_eq!(got_v, 0);
            release_impl(reg);

            // Create real predicate and bind it.
            let mut pred_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_predicate_impl(dev_raw, &reg_desc, &mut pred_raw),
                S_OK
            );
            let pred = pred_raw.cast::<D3d11ComObject>();
            let pred_id = valid_obj(pred).unwrap().payload.object_id();

            // Create an RTV to verify ClearRTV skipping as well.
            let td = D3d11Texture2dDesc {
                width: 4,
                height: 4,
                mip_levels: 1,
                array_size: 1,
                format: 28,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: 0,
                bind_flags: D3D11_BIND_RENDER_TARGET,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let mut tex_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &td, ptr::null(), &mut tex_raw),
                S_OK
            );
            let mut rtv_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_rtv_impl(dev_raw, tex_raw.cast(), ptr::null(), &mut rtv_raw),
                S_OK
            );
            let rtv = rtv_raw.cast::<D3d11ComObject>();
            let clear_col = [1.0f32, 0.0, 0.0, 1.0];

            // End predicate with result = 0 (false).
            ctx_begin_impl(ctx_raw, pred);
            ctx_end_impl(ctx_raw, pred);
            let mut pv = 99u32;
            assert_eq!(
                ctx_get_data_impl(ctx_raw, pred, (&mut pv as *mut u32).cast(), 4, 0),
                S_OK
            );
            assert_eq!(pv, 0);

            // SetPredication(pred, FALSE): skip when evaluated == false.
            ctx_set_predication_impl(ctx_raw, pred, 0);
            ctx_get_predication_impl(ctx_raw, &mut got_p, &mut got_v);
            assert!(!got_p.is_null());
            assert_eq!(got_v, 0);
            assert_eq!(
                valid_obj(got_p.cast()).unwrap().payload.object_id(),
                pred_id
            );
            assert_eq!(release_impl(got_p.cast()), 0);

            let cmds_before = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pending
                .commands
                .len();
            ctx_draw_impl(ctx_raw, 3, 0);
            ctx_dispatch_impl(ctx_raw, 1, 1, 1);
            ctx_clear_rtv_impl(ctx_raw, rtv, clear_col.as_ptr());
            assert_eq!(state.draws_recorded.load(Ordering::Relaxed), 0);
            assert_eq!(state.dispatches_recorded.load(Ordering::Relaxed), 0);
            assert_eq!(
                state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .pending
                    .commands
                    .len(),
                cmds_before
            );

            // Inverted: SetPredication(pred, TRUE) with evaluated == false -> EXECUTES!
            ctx_set_predication_impl(ctx_raw, pred, 1);
            ctx_get_predication_impl(ctx_raw, &mut got_p, &mut got_v);
            assert!(!got_p.is_null());
            assert_eq!(got_v, 1);
            assert_eq!(release_impl(got_p.cast()), 0);
            ctx_draw_impl(ctx_raw, 3, 0);
            ctx_dispatch_impl(ctx_raw, 1, 1, 1);
            ctx_clear_rtv_impl(ctx_raw, rtv, clear_col.as_ptr());
            assert_eq!(state.draws_recorded.load(Ordering::Relaxed), 1);
            assert_eq!(state.dispatches_recorded.load(Ordering::Relaxed), 1);

            // Flip predicate result to 500 (true).
            {
                let mut inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(q) = inner.queries.get_mut(&pred_id) {
                    q.last_result = 500;
                    q.has_gpu_result = true;
                }
            }
            // PredicateValue = TRUE with evaluated == true -> SKIPS!
            ctx_draw_impl(ctx_raw, 3, 0);
            ctx_dispatch_impl(ctx_raw, 1, 1, 1);
            assert_eq!(state.draws_recorded.load(Ordering::Relaxed), 1);
            assert_eq!(state.dispatches_recorded.load(Ordering::Relaxed), 1);

            // PredicateValue = FALSE with evaluated == true -> EXECUTES!
            ctx_set_predication_impl(ctx_raw, pred, 0);
            ctx_draw_impl(ctx_raw, 3, 0);
            assert_eq!(state.draws_recorded.load(Ordering::Relaxed), 2);

            // ClearState resets predication.
            ctx_clear_state_impl(ctx_raw);
            ctx_get_predication_impl(ctx_raw, &mut got_p, &mut got_v);
            assert!(got_p.is_null());
            assert_eq!(got_v, 0);

            release_impl(rtv);
            release_impl(tex_raw.cast());
            release_impl(pred);
            release_impl(cs_obj);
            release_impl(vs_obj);
            release_impl(ctx_raw);
            release_impl(dev_raw);
        }
    }

    #[test]
    fn entry653_copy_subresource_region_cpu_backing_bounds_and_3d() {
        let (dev_raw, ctx_raw) = make_synthetic_d3d11_device_and_ctx("entry653_copy_sub");
        let state = unsafe { Arc::clone(valid_obj(dev_raw).unwrap().payload.state()) };

        unsafe {
            // 1. Buffer sub-range copy + empty/oob box rejection.
            let bdesc = D3d11BufferDesc {
                byte_width: 16,
                usage: 0,
                bind_flags: 0,
                cpu_access_flags: 0,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let src_bytes: Vec<u8> = (0u8..16).collect();
            let dst_init = [0xAAu8; 16];
            let sinit = D3d11SubresourceData {
                p_sys_mem: src_bytes.as_ptr().cast(),
                sys_mem_pitch: 0,
                sys_mem_slice_pitch: 0,
            };
            let dinit = D3d11SubresourceData {
                p_sys_mem: dst_init.as_ptr().cast(),
                sys_mem_pitch: 0,
                sys_mem_slice_pitch: 0,
            };
            let mut sb_raw: *mut c_void = ptr::null_mut();
            let mut db_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_buffer_impl(dev_raw, &bdesc, &sinit, &mut sb_raw),
                S_OK
            );
            assert_eq!(
                dev_create_buffer_impl(dev_raw, &bdesc, &dinit, &mut db_raw),
                S_OK
            );
            let sb = sb_raw.cast::<D3d11ComObject>();
            let db = db_raw.cast::<D3d11ComObject>();
            let db_id = valid_obj(db).unwrap().payload.resource_id().unwrap();
            let b_box = D3d11Box {
                left: 4,
                top: 0,
                front: 0,
                right: 10,
                bottom: 1,
                back: 1,
            };
            ctx_copy_subresource_region_impl(ctx_raw, db, 0, 2, 0, 0, sb, 0, &b_box);
            let copied = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .resources[&db_id]
                .cpu_bytes
                .clone();
            assert_eq!(&copied[..2], &[0xAA, 0xAA]);
            assert_eq!(&copied[2..8], &[4, 5, 6, 7, 8, 9]);
            assert_eq!(&copied[8..], &[0xAA; 8]);

            // Empty box and nonzero dst_y ignored safely.
            let empty_box = D3d11Box {
                left: 5,
                top: 0,
                front: 0,
                right: 5,
                bottom: 1,
                back: 1,
            };
            let cmds_before = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pending
                .commands
                .len();
            ctx_copy_subresource_region_impl(ctx_raw, db, 0, 0, 0, 0, sb, 0, &empty_box);
            ctx_copy_subresource_region_impl(ctx_raw, db, 0, 0, 1, 0, sb, 0, &b_box);
            ctx_copy_subresource_region_impl(ctx_raw, db, 1, 0, 0, 0, sb, 0, &b_box);
            assert_eq!(
                state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .pending
                    .commands
                    .len(),
                cmds_before
            );

            // 2. Texture2D mip + array slice box copy with clamping past edge.
            let td = D3d11Texture2dDesc {
                width: 4,
                height: 4,
                mip_levels: 2,
                array_size: 2,
                format: 28,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: 0,
                bind_flags: 0,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let mut st2_raw: *mut c_void = ptr::null_mut();
            let mut dt2_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &td, ptr::null(), &mut st2_raw),
                S_OK
            );
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &td, ptr::null(), &mut dt2_raw),
                S_OK
            );
            let st2 = st2_raw.cast::<D3d11ComObject>();
            let dt2 = dt2_raw.cast::<D3d11ComObject>();
            let st2_id = valid_obj(st2).unwrap().payload.resource_id().unwrap();
            let dt2_id = valid_obj(dt2).unwrap().payload.resource_id().unwrap();
            // Fill slice 1, mip 0 (subresource = 2) with unique pixel values.
            let (s2_off, s2_rp, _) = subresource_offset_and_pitch(4, 4, 2, 28, 2);
            {
                let mut inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let sres = inner.resources.get_mut(&st2_id).unwrap();
                for y in 0..4usize {
                    for x in 0..4usize {
                        let o = s2_off + y * s2_rp as usize + x * 4;
                        sres.cpu_bytes[o..o + 4].copy_from_slice(&[
                            x as u8 + 10,
                            y as u8 + 20,
                            77,
                            255,
                        ]);
                    }
                }
            }
            // Copy 2x2 region starting at (1, 1) from sub 2 into sub 3 (slice 1, mip 1 = 2x2) at (0, 0),
            // requesting box past edge (right=99, bottom=99) to test clamping.
            let clamp_box = D3d11Box {
                left: 1,
                top: 1,
                front: 0,
                right: 99,
                bottom: 99,
                back: 1,
            };
            ctx_copy_subresource_region_impl(ctx_raw, dt2, 3, 0, 0, 0, st2, 2, &clamp_box);
            let (d3_off, d3_rp, _) = subresource_offset_and_pitch(4, 4, 2, 28, 3);
            {
                let inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let dres = &inner.resources[&dt2_id];
                assert_eq!(&dres.cpu_bytes[d3_off..d3_off + 4], &[11, 21, 77, 255]);
                assert_eq!(&dres.cpu_bytes[d3_off + 4..d3_off + 8], &[12, 21, 77, 255]);
                let row1 = d3_off + d3_rp as usize;
                assert_eq!(&dres.cpu_bytes[row1..row1 + 4], &[11, 22, 77, 255]);
                assert_eq!(&dres.cpu_bytes[row1 + 4..row1 + 8], &[12, 22, 77, 255]);
            }
            // Out-of-bounds subresource ignored.
            let cmds_before_t2 = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pending
                .commands
                .len();
            ctx_copy_subresource_region_impl(ctx_raw, dt2, 4, 0, 0, 0, st2, 0, ptr::null());
            assert_eq!(
                state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .pending
                    .commands
                    .len(),
                cmds_before_t2
            );

            // 3. Texture3D sub-box copy.
            let td3 = D3d11Texture3dDesc {
                width: 4,
                height: 4,
                depth: 4,
                mip_levels: 1,
                format: 28,
                usage: 0,
                bind_flags: 0,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let mut st3_raw: *mut c_void = ptr::null_mut();
            let mut dt3_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture3d_impl(dev_raw, &td3, ptr::null(), &mut st3_raw),
                S_OK
            );
            assert_eq!(
                dev_create_texture3d_impl(dev_raw, &td3, ptr::null(), &mut dt3_raw),
                S_OK
            );
            let st3 = st3_raw.cast::<D3d11ComObject>();
            let dt3 = dt3_raw.cast::<D3d11ComObject>();
            let st3_id = valid_obj(st3).unwrap().payload.resource_id().unwrap();
            let dt3_id = valid_obj(dt3).unwrap().payload.resource_id().unwrap();
            let (_, rp3, dp3) = tex3d_subresource_offset_and_pitch(4, 4, 4, 1, 28, 0);
            {
                let mut inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let sres = inner.resources.get_mut(&st3_id).unwrap();
                let o = 2 * dp3 as usize + rp3 as usize + 2 * 4;
                sres.cpu_bytes[o..o + 4].copy_from_slice(&[9, 8, 7, 6]);
            }
            let box3 = D3d11Box {
                left: 2,
                top: 1,
                front: 2,
                right: 3,
                bottom: 2,
                back: 3,
            };
            ctx_copy_subresource_region_impl(ctx_raw, dt3, 0, 1, 2, 1, st3, 0, &box3);
            {
                let inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let dres = &inner.resources[&dt3_id];
                let o = dp3 as usize + 2 * rp3 as usize + 4;
                assert_eq!(&dres.cpu_bytes[o..o + 4], &[9, 8, 7, 6]);
            }

            release_impl(dt3);
            release_impl(st3);
            release_impl(dt2);
            release_impl(st2);
            release_impl(db);
            release_impl(sb);
            release_impl(ctx_raw);
            release_impl(dev_raw);
        }
    }

    #[test]
    fn entry653_resolve_subresource_validation_and_cpu_resolve() {
        let (dev_raw, ctx_raw) = make_synthetic_d3d11_device_and_ctx("entry653_resolve");
        let state = unsafe { Arc::clone(valid_obj(dev_raw).unwrap().payload.state()) };

        unsafe {
            let make_tex = |fmt: u32, samples: u32| -> *mut D3d11ComObject {
                let d = D3d11Texture2dDesc {
                    width: 2,
                    height: 2,
                    mip_levels: 1,
                    array_size: 1,
                    format: fmt,
                    sample_desc: DxgiSampleDesc {
                        count: samples,
                        quality: 0,
                    },
                    usage: 0,
                    bind_flags: D3D11_BIND_RENDER_TARGET,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                };
                let mut raw: *mut c_void = ptr::null_mut();
                assert_eq!(
                    dev_create_texture2d_impl(dev_raw, &d, ptr::null(), &mut raw),
                    S_OK
                );
                raw.cast()
            };

            let msaa = make_tex(28, 4);
            let dst = make_tex(28, 1);
            let msaa_dst = make_tex(28, 4);
            let f32_dst = make_tex(2, 1);
            let bc_src = make_tex(71, 1);
            let bc_dst = make_tex(71, 1);

            let cmds_before = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pending
                .commands
                .len();
            // Reject unknown, typeless, BC, mismatched family, MSAA dst, OOB sub, and self-resolve.
            ctx_resolve_subresource_impl(ctx_raw, dst, 0, msaa, 0, 0);
            ctx_resolve_subresource_impl(ctx_raw, dst, 0, msaa, 0, 27);
            ctx_resolve_subresource_impl(ctx_raw, bc_dst, 0, bc_src, 0, 71);
            ctx_resolve_subresource_impl(ctx_raw, f32_dst, 0, msaa, 0, 28);
            ctx_resolve_subresource_impl(ctx_raw, msaa_dst, 0, msaa, 0, 28);
            ctx_resolve_subresource_impl(ctx_raw, dst, 1, msaa, 0, 28);
            ctx_resolve_subresource_impl(ctx_raw, dst, 0, dst, 0, 28);
            assert_eq!(
                state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .pending
                    .commands
                    .len(),
                cmds_before
            );

            // Populate packed 4x MSAA samples for pixel (0,0) and verify exact average resolve.
            let msaa_id = valid_obj(msaa).unwrap().payload.resource_id().unwrap();
            let dst_id = valid_obj(dst).unwrap().payload.resource_id().unwrap();
            {
                let mut inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut packed = vec![0u8; 2 * 2 * 4 * 4];
                // 4 samples for pixel (0,0): R = [0, 100, 100, 200] -> avg 100; G = 40; B = 200; A = 255.
                packed[0..4].copy_from_slice(&[0, 40, 200, 255]);
                packed[4..8].copy_from_slice(&[100, 40, 200, 255]);
                packed[8..12].copy_from_slice(&[100, 40, 200, 255]);
                packed[12..16].copy_from_slice(&[200, 40, 200, 255]);
                inner.resources.get_mut(&msaa_id).unwrap().cpu_bytes = packed;
            }
            ctx_resolve_subresource_impl(ctx_raw, dst, 0, msaa, 0, 28);
            let out_px = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .resources[&dst_id]
                .cpu_bytes[0..4]
                .to_vec();
            assert_eq!(out_px, vec![100, 40, 200, 255]);

            release_impl(bc_dst);
            release_impl(bc_src);
            release_impl(f32_dst);
            release_impl(msaa_dst);
            release_impl(dst);
            release_impl(msaa);
            release_impl(ctx_raw);
            release_impl(dev_raw);
        }
    }

    #[test]
    fn entry653_generate_mips_cpu_pyramid_linear_srgb_odd_and_validation() {
        let (dev_raw, ctx_raw) = make_synthetic_d3d11_device_and_ctx("entry653_genmips");
        let state = unsafe { Arc::clone(valid_obj(dev_raw).unwrap().payload.state()) };

        unsafe {
            // 1. Linear 4x4 RGBA8 -> 2x2 -> 1x1 exact averages.
            let lin_desc = D3d11Texture2dDesc {
                width: 4,
                height: 4,
                mip_levels: 3,
                array_size: 1,
                format: 28,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: 0,
                bind_flags: D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET,
                cpu_access_flags: 0,
                misc_flags: 1, // D3D11_RESOURCE_MISC_GENERATE_MIPS
            };
            let mut lin_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &lin_desc, ptr::null(), &mut lin_raw),
                S_OK
            );
            let lin_tex = lin_raw.cast::<D3d11ComObject>();
            let lin_id = valid_obj(lin_tex).unwrap().payload.resource_id().unwrap();
            {
                let mut inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let res = inner.resources.get_mut(&lin_id).unwrap();
                for y in 0..4usize {
                    for x in 0..4usize {
                        let o = (y * 4 + x) * 4;
                        let r = if x < 2 && y < 2 { 200u8 } else { 0u8 };
                        let g = if x >= 2 && y < 2 { 100u8 } else { 0u8 };
                        let b = if y >= 2 { 80u8 } else { 0u8 };
                        res.cpu_bytes[o..o + 4].copy_from_slice(&[r, g, b, 255]);
                    }
                }
            }
            let mut srv_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_srv_impl(dev_raw, lin_tex, ptr::null(), &mut srv_raw),
                S_OK
            );
            let srv = srv_raw.cast::<D3d11ComObject>();
            ctx_generate_mips_impl(ctx_raw, srv);
            let (m1_off, _, _) = subresource_offset_and_pitch(4, 4, 3, 28, 1);
            let (m2_off, _, _) = subresource_offset_and_pitch(4, 4, 3, 28, 2);
            {
                let inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let bytes = &inner.resources[&lin_id].cpu_bytes;
                // Mip 1 (2x2)
                assert_eq!(&bytes[m1_off..m1_off + 4], &[200, 0, 0, 255]);
                assert_eq!(&bytes[m1_off + 4..m1_off + 8], &[0, 100, 0, 255]);
                assert_eq!(&bytes[m1_off + 8..m1_off + 12], &[0, 0, 80, 255]);
                assert_eq!(&bytes[m1_off + 12..m1_off + 16], &[0, 0, 80, 255]);
                // Mip 2 (1x1) = average of 4 quadrants
                assert_eq!(&bytes[m2_off..m2_off + 4], &[50, 25, 40, 255]);
            }
            release_impl(srv);
            release_impl(lin_tex);

            // 2. sRGB 2x2 -> 1x1 averages in linear space (not naive gamma 128).
            let srgb_desc = D3d11Texture2dDesc {
                width: 2,
                height: 2,
                mip_levels: 2,
                format: 29, // R8G8B8A8_UNORM_SRGB
                ..lin_desc
            };
            let mut srgb_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &srgb_desc, ptr::null(), &mut srgb_raw),
                S_OK
            );
            let srgb_tex = srgb_raw.cast::<D3d11ComObject>();
            let srgb_id = valid_obj(srgb_tex).unwrap().payload.resource_id().unwrap();
            {
                let mut inner = state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let res = inner.resources.get_mut(&srgb_id).unwrap();
                res.cpu_bytes[0..4].copy_from_slice(&[255, 0, 0, 255]);
                res.cpu_bytes[4..8].copy_from_slice(&[0, 0, 0, 255]);
                res.cpu_bytes[8..12].copy_from_slice(&[255, 0, 0, 255]);
                res.cpu_bytes[12..16].copy_from_slice(&[0, 0, 0, 255]);
            }
            let mut srgb_srv_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_srv_impl(dev_raw, srgb_tex, ptr::null(), &mut srgb_srv_raw),
                S_OK
            );
            let srgb_srv = srgb_srv_raw.cast::<D3d11ComObject>();
            ctx_generate_mips_impl(ctx_raw, srgb_srv);
            let (sm1_off, _, _) = subresource_offset_and_pitch(2, 2, 2, 29, 1);
            let avg_r = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .resources[&srgb_id]
                .cpu_bytes[sm1_off];
            // Linear 0.5 encoded in sRGB is ~188 (not 128).
            assert!(
                (185..=190).contains(&avg_r),
                "unexpected sRGB avg_r={avg_r}"
            );
            release_impl(srgb_srv);
            release_impl(srgb_tex);

            // 3. Odd dimensions 5x3 downsample safely without panic.
            let odd_desc = D3d11Texture2dDesc {
                width: 5,
                height: 3,
                mip_levels: 3,
                format: 28,
                ..lin_desc
            };
            let mut odd_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &odd_desc, ptr::null(), &mut odd_raw),
                S_OK
            );
            let odd_tex = odd_raw.cast::<D3d11ComObject>();
            let mut odd_srv_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_srv_impl(dev_raw, odd_tex, ptr::null(), &mut odd_srv_raw),
                S_OK
            );
            let odd_srv = odd_srv_raw.cast::<D3d11ComObject>();
            ctx_generate_mips_impl(ctx_raw, odd_srv);
            release_impl(odd_srv);
            release_impl(odd_tex);

            // 4. MSAA texture GenerateMips ignored safely.
            let msaa_desc = D3d11Texture2dDesc {
                width: 4,
                height: 4,
                mip_levels: 2,
                sample_desc: DxgiSampleDesc {
                    count: 4,
                    quality: 0,
                },
                ..lin_desc
            };
            let mut msaa_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &msaa_desc, ptr::null(), &mut msaa_raw),
                S_OK
            );
            let msaa_tex = msaa_raw.cast::<D3d11ComObject>();
            let mut msaa_srv_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_srv_impl(dev_raw, msaa_tex, ptr::null(), &mut msaa_srv_raw),
                S_OK
            );
            let msaa_srv = msaa_srv_raw.cast::<D3d11ComObject>();
            let cmds_before = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pending
                .commands
                .len();
            ctx_generate_mips_impl(ctx_raw, msaa_srv);
            assert_eq!(
                state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .pending
                    .commands
                    .len(),
                cmds_before
            );
            release_impl(msaa_srv);
            release_impl(msaa_tex);

            release_impl(ctx_raw);
            release_impl(dev_raw);
        }
    }

    #[test]
    fn entry653_om_set_rtvs_and_uavs_edge_sentinels() {
        let (dev_raw, ctx_raw) = make_synthetic_d3d11_device_and_ctx("entry653_om_sentinels");
        unsafe {
            let td = D3d11Texture2dDesc {
                width: 4,
                height: 4,
                mip_levels: 1,
                array_size: 1,
                format: 28,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: 0,
                bind_flags: D3D11_BIND_RENDER_TARGET,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let dtd = D3d11Texture2dDesc {
                format: 45,
                bind_flags: D3D11_BIND_DEPTH_STENCIL,
                ..td
            };
            let mut rt_tex: *mut c_void = ptr::null_mut();
            let mut ds_tex: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &td, ptr::null(), &mut rt_tex),
                S_OK
            );
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &dtd, ptr::null(), &mut ds_tex),
                S_OK
            );
            let mut rtv_raw: *mut c_void = ptr::null_mut();
            let mut dsv_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_rtv_impl(dev_raw, rt_tex.cast(), ptr::null(), &mut rtv_raw),
                S_OK
            );
            assert_eq!(
                dev_create_dsv_impl(dev_raw, ds_tex.cast(), ptr::null(), &mut dsv_raw),
                S_OK
            );
            let rtv = rtv_raw.cast::<D3d11ComObject>();
            let dsv = dsv_raw.cast::<D3d11ComObject>();
            let rtv_id = valid_obj(rtv).unwrap().payload.object_id();
            let dsv_id = valid_obj(dsv).unwrap().payload.object_id();

            let bd = D3d11BufferDesc {
                byte_width: 64,
                usage: 0,
                bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0,
                misc_flags: 0x20,
                structure_byte_stride: 0,
            };
            let mut buf_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_buffer_impl(dev_raw, &bd, ptr::null(), &mut buf_raw),
                S_OK
            );
            let ud = D3d11UnorderedAccessViewDesc {
                format: 39,
                view_dimension: 1,
                data: [0, 16, 1],
            };
            let mut uav_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_uav_impl(dev_raw, buf_raw.cast(), &ud, &mut uav_raw),
                S_OK
            );
            let uav = uav_raw.cast::<D3d11ComObject>();
            let uav_id = valid_obj(uav).unwrap().payload.object_id();

            // Bind RTV0 + DSV + UAV1.
            ctx_om_set_render_targets_and_uavs_impl(ctx_raw, 1, &rtv, dsv, 1, 1, &uav, ptr::null());
            // Both sentinels together keep RTV0, DSV, and UAV1 intact.
            ctx_om_set_render_targets_and_uavs_impl(
                ctx_raw,
                D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL,
                ptr::null(),
                ptr::null_mut(),
                0,
                D3D11_KEEP_UNORDERED_ACCESS_VIEWS,
                ptr::null(),
                ptr::null(),
            );
            {
                let st = valid_obj(ctx_raw).unwrap().payload.state();
                let inner = st.inner.lock().unwrap();
                assert_eq!(inner.ctx.num_rtvs, 1);
                assert_eq!(inner.ctx.rtvs[0], Some(rtv_id));
                assert_eq!(inner.ctx.dsv, Some(dsv_id));
                assert_eq!(inner.ctx.om_uavs[1], Some(uav_id));
            }
            // Nonzero num_rtvs with null pp_rtvs unbinds RTVs cleanly (num_rtvs == 0) while preserving UAVs.
            ctx_om_set_render_targets_and_uavs_impl(
                ctx_raw,
                3,
                ptr::null(),
                dsv,
                0,
                D3D11_KEEP_UNORDERED_ACCESS_VIEWS,
                ptr::null(),
                ptr::null(),
            );
            {
                let st = valid_obj(ctx_raw).unwrap().payload.state();
                let inner = st.inner.lock().unwrap();
                assert_eq!(inner.ctx.num_rtvs, 0);
                assert_eq!(inner.ctx.rtvs[0], None);
                assert_eq!(inner.ctx.dsv, Some(dsv_id));
                assert_eq!(inner.ctx.om_uavs[1], Some(uav_id));
            }
            // Huge uav_start_slot safely no-ops without overflow.
            ctx_om_set_render_targets_and_uavs_impl(
                ctx_raw,
                D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL,
                ptr::null(),
                ptr::null_mut(),
                u32::MAX,
                4,
                &uav,
                ptr::null(),
            );
            {
                let st = valid_obj(ctx_raw).unwrap().payload.state();
                let inner = st.inner.lock().unwrap();
                assert_eq!(inner.ctx.om_uavs[1], Some(uav_id));
            }

            release_impl(uav);
            release_impl(buf_raw.cast());
            release_impl(dsv);
            release_impl(rtv);
            release_impl(ds_tex.cast());
            release_impl(rt_tex.cast());
            release_impl(ctx_raw);
            release_impl(dev_raw);
        }
    }

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_u32(&mut self) -> u32 {
            self.next_u64() as u32
        }
    }

    fn make_entry723_bridge() -> Arc<D3D12ComBridge> {
        use crate::SimulatedRhiDevice;
        use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
        use al_rhi::GraphicsDevice;

        let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
        let caps = sim.capabilities().clone();
        let budget = sim.query_memory_budget().expect("budget");
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "d3d11-entry723-test",
            "AnotherLayer",
            "0.1.0",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge")
    }

    #[test]
    fn hardening_d3d11_refcount_saturation_and_stale_release() {
        let bridge = make_entry723_bridge();
        let (dev_raw, ctx_raw) =
            create_d3d11_device_with_bridge(&bridge, 1, D3D_FEATURE_LEVEL_11_0, 0, 1);
        unsafe {
            // Saturate refcount at u32::MAX and verify AddRef / QI never wrap to 0.
            let dev = &*dev_raw;
            dev.ref_count.store(u32::MAX - 1, Ordering::Relaxed);
            assert_eq!(add_ref_impl(dev_raw), u32::MAX);
            assert_eq!(add_ref_impl(dev_raw), u32::MAX);
            let mut qi_out: *mut c_void = ptr::null_mut();
            assert_eq!(qi_impl(dev_raw, &IID_ID3D11_DEVICE, &mut qi_out), S_OK);
            assert_eq!(qi_out.cast::<D3d11ComObject>(), dev_raw);
            assert_eq!(dev.ref_count.load(Ordering::Relaxed), u32::MAX);

            // Reset refcount to 1, release cleanly, and confirm stale handle is rejected.
            dev.ref_count.store(1, Ordering::Relaxed);
            assert_eq!(release_impl(dev_raw), 0);
            assert_eq!(release_impl(ctx_raw), 0);
            assert_eq!(release_impl(ptr::null_mut()), 0);
            assert_eq!(
                release_impl(0xFFFF_8000_0000_0000usize as *mut D3d11ComObject),
                0
            );
        }
    }

    #[test]
    fn hardening_d3d11_bounds_overflow_and_cross_device_checks() {
        let bridge = make_entry723_bridge();
        let (dev1, ctx1) =
            create_d3d11_device_with_bridge(&bridge, 1, D3D_FEATURE_LEVEL_11_0, 0, 1);
        let (dev2, ctx2) =
            create_d3d11_device_with_bridge(&bridge, 1, D3D_FEATURE_LEVEL_11_0, 0, 1);
        unsafe {
            let mut out: *mut c_void = ptr::null_mut();
            let non_canon = 0xFFFF_8000_0000_1000usize as *const c_void;

            // Oversized buffer rejected with E_OUTOFMEMORY.
            let huge_buf = D3d11BufferDesc {
                byte_width: u32::MAX,
                usage: 0,
                bind_flags: 0,
                cpu_access_flags: 0,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            assert_eq!(
                dev_create_buffer_impl(dev1, &huge_buf, ptr::null(), &mut out),
                E_OUTOFMEMORY
            );
            assert!(out.is_null());

            // Non-canonical p_desc / p_init pointers rejected safely.
            assert_eq!(
                dev_create_buffer_impl(dev1, non_canon.cast(), ptr::null(), &mut out),
                E_INVALIDARG
            );

            // Oversized Texture2D dimensions / format / mip_levels / array_size rejected.
            let bad_t2 = D3d11Texture2dDesc {
                width: u32::MAX,
                height: u32::MAX,
                mip_levels: 1,
                array_size: 1,
                format: 28,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: 0,
                bind_flags: 0,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            assert_eq!(
                dev_create_texture2d_impl(dev1, &bad_t2, ptr::null(), &mut out),
                E_INVALIDARG
            );
            let mut bad_t2_mips = bad_t2;
            bad_t2_mips.width = 4;
            bad_t2_mips.height = 4;
            bad_t2_mips.mip_levels = 40;
            assert_eq!(
                dev_create_texture2d_impl(dev1, &bad_t2_mips, ptr::null(), &mut out),
                E_INVALIDARG
            );
            let mut bad_t2_fmt = bad_t2_mips;
            bad_t2_fmt.mip_levels = 1;
            bad_t2_fmt.format = 9999;
            assert_eq!(
                dev_create_texture2d_impl(dev1, &bad_t2_fmt, ptr::null(), &mut out),
                E_INVALIDARG
            );

            // Oversized Texture3D rejected without overflow/OOM.
            let bad_t3 = D3d11Texture3dDesc {
                width: 2048,
                height: 2048,
                depth: 2048,
                mip_levels: 1,
                format: 28,
                usage: 0,
                bind_flags: 0,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            assert_eq!(
                dev_create_texture3d_impl(dev1, &bad_t3, ptr::null(), &mut out),
                E_OUTOFMEMORY
            );

            // mip_dim never panics on shift >= 32.
            assert_eq!(mip_dim(1024, 32), 1);
            assert_eq!(mip_dim(1024, u32::MAX), 1);
            assert_eq!(resolve_subresource_dims(16, 16, 100, 28, 99).2, 1);

            // Excessive input layout element count rejected.
            assert_eq!(
                dev_create_input_layout_impl(dev1, ptr::null(), 100, ptr::null(), 0, &mut out),
                E_INVALIDARG
            );

            // SetPrivateData rejects huge size and non-canonical pointer.
            let g = Guid {
                data1: 1,
                data2: 2,
                data3: 3,
                data4: [4; 8],
            };
            assert_eq!(
                set_private_data_impl(
                    dev1,
                    &g,
                    (MAX_D3D11_PRIVATE_DATA_BYTES + 1) as u32,
                    non_canon
                ),
                E_OUTOFMEMORY
            );
            assert_eq!(set_private_data_impl(dev1, &g, 16, non_canon), E_INVALIDARG);

            // Cross-device view creation and Map rejected.
            let ok_buf = D3d11BufferDesc {
                byte_width: 64,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET,
                cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                misc_flags: 0,
                structure_byte_stride: 4,
            };
            let mut b1: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_buffer_impl(dev1, &ok_buf, ptr::null(), &mut b1),
                S_OK
            );
            assert_eq!(
                dev_create_rtv_impl(dev2, b1.cast(), ptr::null(), &mut out),
                E_INVALIDARG
            );
            assert_eq!(
                dev_create_srv_impl(dev2, b1.cast(), ptr::null(), &mut out),
                E_INVALIDARG
            );
            assert_eq!(
                dev_create_dsv_impl(dev2, b1.cast(), ptr::null(), &mut out),
                E_INVALIDARG
            );
            assert_eq!(
                dev_create_uav_impl(dev2, b1.cast(), ptr::null(), &mut out),
                E_INVALIDARG
            );
            let mut mapped = D3d11MappedSubresource {
                p_data: ptr::null_mut(),
                row_pitch: 0,
                depth_pitch: 0,
            };
            assert_eq!(
                ctx_map_impl(ctx2, b1.cast(), 0, D3D11_MAP_WRITE, 0, &mut mapped),
                E_INVALIDARG
            );
            // Cross-device UpdateSubresource / CopyResource are no-ops without crashing.
            let src_data = [0xAAu8; 64];
            ctx_update_subresource_impl(
                ctx2,
                b1.cast(),
                0,
                ptr::null(),
                src_data.as_ptr().cast(),
                64,
                0,
            );
            assert_eq!(
                dev_create_buffer_impl(dev2, &ok_buf, ptr::null(), &mut out),
                S_OK
            );
            ctx_copy_resource_impl(ctx1, b1.cast(), out.cast());
            ctx_copy_subresource_region_impl(
                ctx1,
                b1.cast(),
                0,
                0,
                0,
                0,
                out.cast(),
                0,
                ptr::null(),
            );
            release_impl(out.cast());

            // Non-canonical feature levels slice safely falls back to 11_0 without dereferencing.
            assert_eq!(
                negotiate_feature_level(non_canon.cast(), 4),
                Some(D3D_FEATURE_LEVEL_11_0)
            );

            // Shader bytecode cap enforced.
            assert!(compile_stage_shader(
                (*dev1).payload.state(),
                non_canon,
                MAX_D3D11_BYTECODE_BYTES + 1,
                "ps",
                0
            )
            .is_err());

            release_impl(b1.cast());
            release_impl(ctx2);
            release_impl(dev2);
            release_impl(ctx1);
            release_impl(dev1);
        }
    }

    #[test]
    fn fuzz_1000_d3d11_com_sequences() {
        let bridge = make_entry723_bridge();
        let (dev_raw, ctx_raw) =
            create_d3d11_device_with_bridge(&bridge, 1, D3D_FEATURE_LEVEL_11_0, 0, 1);
        let mut rng = SplitMix64(0xD3D1_1723_0000_0723);
        let mut objs: Vec<*mut D3d11ComObject> = Vec::new();
        let scratch = vec![0x5Au8; 4096];
        unsafe {
            for _case in 0..1000 {
                let op = rng.next_u32() % 11;
                let mut out: *mut c_void = ptr::null_mut();
                match op {
                    0 => {
                        let w = match rng.next_u32() % 5 {
                            0 => 0,
                            1 => u32::MAX,
                            2 => MAX_D3D11_BUFFER_BYTES + 1,
                            _ => (rng.next_u32() % 1024).max(1),
                        };
                        let desc = D3d11BufferDesc {
                            byte_width: w,
                            usage: rng.next_u32() % 4,
                            bind_flags: rng.next_u32() & 0xFF,
                            cpu_access_flags: rng.next_u32() & 0x30000,
                            misc_flags: 0,
                            structure_byte_stride: rng.next_u32() % 64,
                        };
                        if dev_create_buffer_impl(dev_raw, &desc, ptr::null(), &mut out) == S_OK
                            && !out.is_null()
                        {
                            objs.push(out.cast());
                        }
                    }
                    1 => {
                        let w = match rng.next_u32() % 5 {
                            0 => 0,
                            1 => u32::MAX,
                            2 => 16_385,
                            _ => (rng.next_u32() % 64).max(1),
                        };
                        let h = match rng.next_u32() % 5 {
                            0 => 0,
                            1 => 20_000,
                            _ => (rng.next_u32() % 64).max(1),
                        };
                        let mips = match rng.next_u32() % 4 {
                            0 => 0,
                            1 => 50,
                            _ => 1,
                        };
                        let arr = match rng.next_u32() % 4 {
                            0 => 0,
                            1 => 4096,
                            _ => 1,
                        };
                        let fmt = match rng.next_u32() % 4 {
                            0 => 28,
                            1 => 87,
                            2 => 71,
                            _ => rng.next_u32(),
                        };
                        let desc = D3d11Texture2dDesc {
                            width: w,
                            height: h,
                            mip_levels: mips,
                            array_size: arr,
                            format: fmt,
                            sample_desc: DxgiSampleDesc {
                                count: (rng.next_u32() % 4).max(1),
                                quality: 0,
                            },
                            usage: rng.next_u32() % 4,
                            bind_flags: rng.next_u32() & 0xFF,
                            cpu_access_flags: 0,
                            misc_flags: 0,
                        };
                        if dev_create_texture2d_impl(dev_raw, &desc, ptr::null(), &mut out) == S_OK
                            && !out.is_null()
                        {
                            objs.push(out.cast());
                        }
                    }
                    2 => {
                        let desc = D3d11Texture3dDesc {
                            width: (rng.next_u32() % 20).wrapping_sub(2),
                            height: (rng.next_u32() % 20).wrapping_sub(2),
                            depth: (rng.next_u32() % 20).wrapping_sub(2),
                            mip_levels: rng.next_u32() % 40,
                            format: if rng.next_u32() % 2 == 0 { 28 } else { 999 },
                            usage: 0,
                            bind_flags: 0,
                            cpu_access_flags: 0,
                            misc_flags: 0,
                        };
                        if dev_create_texture3d_impl(dev_raw, &desc, ptr::null(), &mut out) == S_OK
                            && !out.is_null()
                        {
                            objs.push(out.cast());
                        }
                    }
                    3 => {
                        let target = if !objs.is_empty() && rng.next_u32() % 4 != 0 {
                            objs[rng.next_u32() as usize % objs.len()]
                        } else {
                            0xFFFF_8000_0000_0000usize as *mut D3d11ComObject
                        };
                        let _ = dev_create_rtv_impl(dev_raw, target, ptr::null(), &mut out);
                        if !out.is_null() {
                            objs.push(out.cast());
                        }
                    }
                    4 => {
                        if !objs.is_empty() {
                            let target = objs[rng.next_u32() as usize % objs.len()];
                            let mut mapped = D3d11MappedSubresource {
                                p_data: ptr::null_mut(),
                                row_pitch: 0,
                                depth_pitch: 0,
                            };
                            let sub = rng.next_u32() % 64;
                            if ctx_map_impl(
                                ctx_raw,
                                target,
                                sub,
                                (rng.next_u32() % 5) + 1,
                                0,
                                &mut mapped,
                            ) == S_OK
                            {
                                ctx_unmap_impl(ctx_raw, target, sub);
                            }
                        }
                    }
                    5 => {
                        if !objs.is_empty() {
                            let target = objs[rng.next_u32() as usize % objs.len()];
                            let b = D3d11Box {
                                left: rng.next_u32() % 16,
                                top: rng.next_u32() % 16,
                                front: rng.next_u32() % 4,
                                right: rng.next_u32() % 16,
                                bottom: rng.next_u32() % 16,
                                back: rng.next_u32() % 4,
                            };
                            let p_data = if rng.next_u32() % 4 == 0 {
                                0xFFFF_8000_0000_0000usize as *const c_void
                            } else {
                                scratch.as_ptr().cast()
                            };
                            ctx_update_subresource_impl(
                                ctx_raw,
                                target,
                                rng.next_u32() % 64,
                                &b,
                                p_data,
                                64,
                                1024,
                            );
                        }
                    }
                    6 => {
                        if objs.len() >= 2 {
                            let dst = objs[rng.next_u32() as usize % objs.len()];
                            let src = objs[rng.next_u32() as usize % objs.len()];
                            let b = D3d11Box {
                                left: rng.next_u32() % 64,
                                top: rng.next_u32() % 64,
                                front: rng.next_u32() % 8,
                                right: rng.next_u32() % 64,
                                bottom: rng.next_u32() % 64,
                                back: rng.next_u32() % 8,
                            };
                            ctx_copy_subresource_region_impl(
                                ctx_raw,
                                dst,
                                rng.next_u32() % 40,
                                rng.next_u32() % 64,
                                rng.next_u32() % 64,
                                rng.next_u32() % 8,
                                src,
                                rng.next_u32() % 40,
                                &b,
                            );
                        }
                    }
                    7 => {
                        if objs.len() >= 2 {
                            let dst = objs[rng.next_u32() as usize % objs.len()];
                            let src = objs[rng.next_u32() as usize % objs.len()];
                            ctx_resolve_subresource_impl(
                                ctx_raw,
                                dst,
                                rng.next_u32() % 32,
                                src,
                                rng.next_u32() % 32,
                                rng.next_u32() % 120,
                            );
                        }
                    }
                    8 => {
                        let _ = mip_dim(rng.next_u32(), rng.next_u32());
                        let _ = resolve_subresource_dims(
                            rng.next_u32(),
                            rng.next_u32(),
                            rng.next_u32() % 32,
                            rng.next_u32() % 120,
                            rng.next_u32(),
                        );
                        let _ = total_texture_bytes_checked(
                            rng.next_u32(),
                            rng.next_u32(),
                            rng.next_u32() % 16,
                            rng.next_u32() % 16,
                            rng.next_u32() % 120,
                        );
                    }
                    9 => {
                        let _ = dev_create_input_layout_impl(
                            dev_raw,
                            0xFFFF_8000_0000_0000usize as *const D3d11InputElementDesc,
                            rng.next_u32() % 64,
                            ptr::null(),
                            0,
                            &mut out,
                        );
                    }
                    _ => {
                        if objs.len() > 24 {
                            let idx = rng.next_u32() as usize % objs.len();
                            let p = objs.swap_remove(idx);
                            release_impl(p);
                        }
                    }
                }
            }
            for p in objs {
                release_impl(p);
            }
            release_impl(ctx_raw);
            release_impl(dev_raw);
        }
    }

    #[test]
    fn entry728_clear_uav_float_and_uint_emit_clear_texture_region_and_fill_buffer() {
        let bridge = make_entry723_bridge();
        let (dev_raw, ctx_raw) =
            create_d3d11_device_with_bridge(&bridge, 1, D3D_FEATURE_LEVEL_11_0, 0, 1);
        unsafe {
            // Verify vtable slots 51 (ClearUnorderedAccessViewUint) and 52
            // (ClearUnorderedAccessViewFloat) are wired to real handlers, not the no-op stub.
            assert_ne!(VTBL_DEVICE_CONTEXT1.0[51], s_vd());
            assert_ne!(VTBL_DEVICE_CONTEXT1.0[52], s_vd());

            // 1. Texture2D (array_size=2, mip_levels=2, RGBA8_UNORM, SRV|UAV) cleared via slot 52.
            let tex_desc = D3d11Texture2dDesc {
                width: 64,
                height: 64,
                mip_levels: 2,
                array_size: 2,
                format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let mut tex_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_texture2d_impl(dev_raw, &tex_desc, ptr::null(), &mut tex_ptr),
                S_OK
            );
            let tex_obj = tex_ptr.cast::<D3d11ComObject>();
            let tex_id = (*tex_obj).payload.resource_id().unwrap();

            // Single-slice Texture2D UAV on mip 0 -> ClearUnorderedAccessViewFloat([0, 0, 0, 0]).
            let uav2d_desc = D3d11UnorderedAccessViewDesc {
                format: 28,
                view_dimension: 4, // TEXTURE2D
                data: [0, 0, 0],
            };
            let mut uav2d_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_uav_impl(dev_raw, tex_obj, &uav2d_desc, &mut uav2d_ptr),
                S_OK
            );
            let uav2d_obj = uav2d_ptr.cast::<D3d11ComObject>();
            let zero_f = [0.0f32, 0.0, 0.0, 0.0];
            ctx_clear_uav_float_impl(ctx_raw, uav2d_obj, zero_f.as_ptr());

            // Texture2DArray UAV covering mip 1, slices 0..2 -> non-zero float clear.
            let uav_arr_desc = D3d11UnorderedAccessViewDesc {
                format: 28,
                view_dimension: 5, // TEXTURE2DARRAY
                data: [1, 0, 2],
            };
            let mut uav_arr_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_uav_impl(dev_raw, tex_obj, &uav_arr_desc, &mut uav_arr_ptr),
                S_OK
            );
            let uav_arr_obj = uav_arr_ptr.cast::<D3d11ComObject>();
            let color_f = [0.25f32, 0.5, 0.75, 1.0];
            ctx_clear_uav_float_impl(ctx_raw, uav_arr_obj, color_f.as_ptr());

            // 2. Buffer UAV cleared via ClearUnorderedAccessViewUint.
            let buf_desc = D3d11BufferDesc {
                byte_width: 64,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0,
                misc_flags: 0,
                structure_byte_stride: 4,
            };
            let mut buf_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_buffer_impl(dev_raw, &buf_desc, ptr::null(), &mut buf_ptr),
                S_OK
            );
            let buf_obj = buf_ptr.cast::<D3d11ComObject>();
            let buf_id = (*buf_obj).payload.resource_id().unwrap();
            let uav_buf_desc = D3d11UnorderedAccessViewDesc {
                format: 42,        // DXGI_FORMAT_R32_UINT
                view_dimension: 1, // BUFFER
                data: [2, 8, 0],   // FirstElement=2, NumElements=8 => offset=8, size=32
            };
            let mut uav_buf_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                dev_create_uav_impl(dev_raw, buf_obj, &uav_buf_desc, &mut uav_buf_ptr),
                S_OK
            );
            let uav_buf_obj = uav_buf_ptr.cast::<D3d11ComObject>();
            let val_u = [0xDEAD_BEEFu32; 4];
            ctx_clear_uav_uint_impl(ctx_raw, uav_buf_obj, val_u.as_ptr());

            // Null/invalid pointers must be safely ignored.
            ctx_clear_uav_float_impl(ctx_raw, ptr::null_mut(), zero_f.as_ptr());
            ctx_clear_uav_float_impl(ctx_raw, uav2d_obj, ptr::null());
            ctx_clear_uav_uint_impl(ctx_raw, ptr::null_mut(), val_u.as_ptr());
            ctx_clear_uav_uint_impl(ctx_raw, uav_buf_obj, ptr::null());

            let state = (*ctx_raw).payload.state();
            let inner = state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(inner.resources.get(&tex_id).unwrap().gpu_dirty);
            assert!(inner.resources.get(&buf_id).unwrap().gpu_dirty);
            assert_eq!(inner.pending.commands.len(), 4);
            match &inner.pending.commands[0] {
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id,
                    mip_slice,
                    array_slice,
                    color_bits,
                    dst_box,
                } => {
                    assert_eq!(*dst_id, tex_id);
                    assert_eq!(*mip_slice, 0);
                    assert_eq!(*array_slice, 0);
                    assert_eq!(*color_bits, [0u32; 4]);
                    assert_eq!(*dst_box, None);
                }
                other => panic!("expected ClearTextureRegion for 2D UAV clear, got {other:?}"),
            }
            for (idx, expected_slice) in [(1usize, 0u32), (2usize, 1u32)] {
                match &inner.pending.commands[idx] {
                    D3d12ExecCommand::ClearTextureRegion {
                        dst_id,
                        mip_slice,
                        array_slice,
                        color_bits,
                        dst_box,
                    } => {
                        assert_eq!(*dst_id, tex_id);
                        assert_eq!(*mip_slice, 1);
                        assert_eq!(*array_slice, expected_slice);
                        assert_eq!(
                            *color_bits,
                            [
                                0.25f32.to_bits(),
                                0.5f32.to_bits(),
                                0.75f32.to_bits(),
                                1.0f32.to_bits()
                            ]
                        );
                        assert_eq!(*dst_box, None);
                    }
                    other => {
                        panic!("expected ClearTextureRegion for 2DArray slice, got {other:?}")
                    }
                }
            }
            match &inner.pending.commands[3] {
                D3d12ExecCommand::FillBuffer {
                    dst_id,
                    dst_offset,
                    num_bytes,
                    pattern,
                } => {
                    assert_eq!(*dst_id, buf_id);
                    assert_eq!(*dst_offset, 8);
                    assert_eq!(*num_bytes, 32);
                    assert_eq!(pattern.as_slice(), &0xDEAD_BEEFu32.to_le_bytes());
                }
                other => panic!("expected FillBuffer for Buffer UAV clear, got {other:?}"),
            }
            drop(inner);

            release_impl(uav_buf_obj);
            release_impl(buf_obj);
            release_impl(uav_arr_obj);
            release_impl(uav2d_obj);
            release_impl(tex_obj);
            release_impl(ctx_raw);
            release_impl(dev_raw);
        }
    }
}
