//! Live Mesa Lavapipe Vulkan 1.4 E2E integration tests for the pure-Rust `d3d11.dll` COM layer.
//!
//! Verifies real COM vtable dispatch, `IDXGIDevice::GetAdapter`, `D3D11CreateDevice` &
//! `D3D11CreateDeviceAndSwapChain`, `IDXGISwapChain::GetBuffer(IID_ID3D11Texture2D)`,
//! real DXBC shader compilation via `al-shader`, `ClearRenderTargetView`, `Draw` of a colored
//! triangle, `CopyResource` to a staging texture, `Map`/`Unmap` pixel readback, and
//! `UpdateSubresource` / `Map` buffer roundtrips on live Mesa Lavapipe.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d3d11_com::{
    hle_d3d11_create_device, hle_d3d11_create_device_and_swap_chain, D3d11BlendDesc, D3d11Box,
    D3d11BufferDesc, D3d11ComObject, D3d11DepthStencilDesc, D3d11DepthStencilOpDesc,
    D3d11InputElementDesc, D3d11MappedSubresource, D3d11RasterizerDesc, D3d11RenderTargetBlendDesc,
    D3d11ShaderResourceViewDesc, D3d11SubresourceData, D3d11Texture2dDesc, D3d11Viewport,
    D3D11_APPEND_ALIGNED_ELEMENT, D3D11_BIND_DEPTH_STENCIL, D3D11_BIND_RENDER_TARGET,
    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_VERTEX_BUFFER, D3D11_CLEAR_DEPTH, D3D11_CLEAR_STENCIL,
    D3D11_CPU_ACCESS_READ, D3D11_CPU_ACCESS_WRITE, D3D11_DEVICE_CONTEXT_DEFERRED,
    D3D11_DEVICE_CONTEXT_IMMEDIATE, D3D11_MAP_READ, D3D11_MAP_WRITE_DISCARD,
    D3D11_RESOURCE_MISC_GENERATE_MIPS, D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC,
    D3D11_USAGE_STAGING, D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_UNKNOWN, D3D_DRIVER_TYPE_WARP,
    D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1, DXGI_ERROR_INVALID_CALL,
    IID_ID3D11_COMMAND_LIST, IID_ID3D11_DEVICE1, IID_ID3D_USER_DEFINED_ANNOTATION,
};
use al_hle::d3d11on12_d2d::{
    IID_ID3D11_TEXTURE2D, IID_IDXGI_DEVICE, IID_IDXGI_DEVICE1, IID_IDXGI_DEVICE2, IID_IDXGI_DEVICE3,
};
use al_hle::d3d12_com::{
    D3D12ComBridge, DxgiAdapterDesc1, DxgiModeDesc, DxgiSampleDesc, DxgiSwapChainDesc,
    DxgiSwapChainDesc1, GuestComObject, Guid, DXGI_FORMAT_R8G8B8A8_UNORM, IID_IDXGI_ADAPTER1, S_OK,
};
use al_hle::dcomp_com::{
    hle_dcomposition_create_device2, DcompFrameStatistics, IID_IDCOMPOSITION_DESKTOP_DEVICE,
    IID_IDCOMPOSITION_DEVICE3,
};
use al_rhi::{GraphicsDevice, VulkanDevice};
use al_shader::{compile_hlsl_to_dxbc, HlslCompileOptions};
use std::ffi::c_void;
use std::ptr;

#[cfg(target_arch = "x86_64")]
unsafe fn vslot<T: Copy>(obj: *mut D3d11ComObject, idx: usize) -> T {
    let p = *(*obj).lp_vtbl.add(idx);
    std::mem::transmute_copy(&p)
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn vslot<T: Copy>(obj: *mut D3d11ComObject, idx: usize) -> T {
    let p = *(*obj).lp_vtbl.add(idx);
    std::mem::transmute_copy(&p)
}

#[cfg(target_arch = "x86_64")]
unsafe fn vslot12<T: Copy>(obj: *mut GuestComObject, idx: usize) -> T {
    let p = *(*obj).lp_vtbl.add(idx);
    std::mem::transmute_copy(&p)
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn vslot12<T: Copy>(obj: *mut GuestComObject, idx: usize) -> T {
    let p = *(*obj).lp_vtbl.add(idx);
    std::mem::transmute_copy(&p)
}

#[cfg(target_arch = "x86_64")]
mod abi {
    use super::*;
    pub type Qi =
        unsafe extern "win64" fn(*mut D3d11ComObject, *const Guid, *mut *mut c_void) -> i32;
    pub type Rel = unsafe extern "win64" fn(*mut D3d11ComObject) -> u32;
    pub type Rel12 = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    pub type EnumAdapters =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
    pub type GetDesc1 = unsafe extern "win64" fn(*mut GuestComObject, *mut DxgiAdapterDesc1) -> i32;
    pub type GetAdapter =
        unsafe extern "win64" fn(*mut D3d11ComObject, *mut *mut GuestComObject) -> i32;
    pub type GetParent =
        unsafe extern "win64" fn(*mut D3d11ComObject, *const Guid, *mut *mut GuestComObject) -> i32;
    pub type Trim = unsafe extern "win64" fn(*mut D3d11ComObject);
    pub type GetBuffer = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type Present = unsafe extern "win64" fn(*mut GuestComObject, u32, u32) -> i32;
    pub type CreateBuffer = unsafe extern "win64" fn(
        *mut D3d11ComObject,
        *const D3d11BufferDesc,
        *const D3d11SubresourceData,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type CreateTex2d = unsafe extern "win64" fn(
        *mut D3d11ComObject,
        *const D3d11Texture2dDesc,
        *const D3d11SubresourceData,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type CreateRtv = unsafe extern "win64" fn(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        *const c_void,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type CreateIl = unsafe extern "win64" fn(
        *mut D3d11ComObject,
        *const D3d11InputElementDesc,
        u32,
        *const c_void,
        usize,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type CreateShader = unsafe extern "win64" fn(
        *mut D3d11ComObject,
        *const c_void,
        usize,
        *mut c_void,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type CreateRs = unsafe extern "win64" fn(
        *mut D3d11ComObject,
        *const D3d11RasterizerDesc,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type GetFeatureLevel = unsafe extern "win64" fn(*mut D3d11ComObject) -> u32;
    pub type CheckFeatureSupport =
        unsafe extern "win64" fn(*mut D3d11ComObject, u32, *mut c_void, u32) -> i32;
    pub type ClearRtv =
        unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11ComObject, *const f32);
    pub type OmSetRt = unsafe extern "win64" fn(
        *mut D3d11ComObject,
        u32,
        *const *mut D3d11ComObject,
        *mut D3d11ComObject,
    );
    pub type RsSetVp = unsafe extern "win64" fn(*mut D3d11ComObject, u32, *const D3d11Viewport);
    pub type RsSetSt = unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11ComObject);
    pub type IaSetIl = unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11ComObject);
    pub type IaSetVb = unsafe extern "win64" fn(
        *mut D3d11ComObject,
        u32,
        u32,
        *const *mut D3d11ComObject,
        *const u32,
        *const u32,
    );
    pub type IaSetTop = unsafe extern "win64" fn(*mut D3d11ComObject, u32);
    pub type SetShader =
        unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11ComObject, *const *mut c_void, u32);
    pub type Draw = unsafe extern "win64" fn(*mut D3d11ComObject, u32, u32);
    pub type CopyResource =
        unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11ComObject, *mut D3d11ComObject);
    pub type UpdateSubresource = unsafe extern "win64" fn(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        u32,
        *const D3d11Box,
        *const c_void,
        u32,
        u32,
    );
    pub type Map = unsafe extern "win64" fn(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        u32,
        u32,
        u32,
        *mut D3d11MappedSubresource,
    ) -> i32;
    pub type Unmap = unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11ComObject, u32);
    pub type Flush = unsafe extern "win64" fn(*mut D3d11ComObject);
    pub type GetTex2dDesc = unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11Texture2dDesc);
}

#[cfg(not(target_arch = "x86_64"))]
mod abi {
    use super::*;
    pub type Qi =
        unsafe extern "system" fn(*mut D3d11ComObject, *const Guid, *mut *mut c_void) -> i32;
    pub type Rel = unsafe extern "system" fn(*mut D3d11ComObject) -> u32;
    pub type Rel12 = unsafe extern "system" fn(*mut GuestComObject) -> u32;
    pub type EnumAdapters =
        unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
    pub type GetDesc1 =
        unsafe extern "system" fn(*mut GuestComObject, *mut DxgiAdapterDesc1) -> i32;
    pub type GetAdapter =
        unsafe extern "system" fn(*mut D3d11ComObject, *mut *mut GuestComObject) -> i32;
    pub type GetParent = unsafe extern "system" fn(
        *mut D3d11ComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    pub type Trim = unsafe extern "system" fn(*mut D3d11ComObject);
    pub type GetBuffer = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type Present = unsafe extern "system" fn(*mut GuestComObject, u32, u32) -> i32;
    pub type CreateBuffer = unsafe extern "system" fn(
        *mut D3d11ComObject,
        *const D3d11BufferDesc,
        *const D3d11SubresourceData,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type CreateTex2d = unsafe extern "system" fn(
        *mut D3d11ComObject,
        *const D3d11Texture2dDesc,
        *const D3d11SubresourceData,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type CreateRtv = unsafe extern "system" fn(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        *const c_void,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type CreateIl = unsafe extern "system" fn(
        *mut D3d11ComObject,
        *const D3d11InputElementDesc,
        u32,
        *const c_void,
        usize,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type CreateShader = unsafe extern "system" fn(
        *mut D3d11ComObject,
        *const c_void,
        usize,
        *mut c_void,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type CreateRs = unsafe extern "system" fn(
        *mut D3d11ComObject,
        *const D3d11RasterizerDesc,
        *mut *mut D3d11ComObject,
    ) -> i32;
    pub type GetFeatureLevel = unsafe extern "system" fn(*mut D3d11ComObject) -> u32;
    pub type CheckFeatureSupport =
        unsafe extern "system" fn(*mut D3d11ComObject, u32, *mut c_void, u32) -> i32;
    pub type ClearRtv =
        unsafe extern "system" fn(*mut D3d11ComObject, *mut D3d11ComObject, *const f32);
    pub type OmSetRt = unsafe extern "system" fn(
        *mut D3d11ComObject,
        u32,
        *const *mut D3d11ComObject,
        *mut D3d11ComObject,
    );
    pub type RsSetVp = unsafe extern "system" fn(*mut D3d11ComObject, u32, *const D3d11Viewport);
    pub type RsSetSt = unsafe extern "system" fn(*mut D3d11ComObject, *mut D3d11ComObject);
    pub type IaSetIl = unsafe extern "system" fn(*mut D3d11ComObject, *mut D3d11ComObject);
    pub type IaSetVb = unsafe extern "system" fn(
        *mut D3d11ComObject,
        u32,
        u32,
        *const *mut D3d11ComObject,
        *const u32,
        *const u32,
    );
    pub type IaSetTop = unsafe extern "system" fn(*mut D3d11ComObject, u32);
    pub type SetShader = unsafe extern "system" fn(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        *const *mut c_void,
        u32,
    );
    pub type Draw = unsafe extern "system" fn(*mut D3d11ComObject, u32, u32);
    pub type CopyResource =
        unsafe extern "system" fn(*mut D3d11ComObject, *mut D3d11ComObject, *mut D3d11ComObject);
    pub type UpdateSubresource = unsafe extern "system" fn(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        u32,
        *const D3d11Box,
        *const c_void,
        u32,
        u32,
    );
    pub type Map = unsafe extern "system" fn(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        u32,
        u32,
        u32,
        *mut D3d11MappedSubresource,
    ) -> i32;
    pub type Unmap = unsafe extern "system" fn(*mut D3d11ComObject, *mut D3d11ComObject, u32);
    pub type Flush = unsafe extern "system" fn(*mut D3d11ComObject);
    pub type GetTex2dDesc = unsafe extern "system" fn(*mut D3d11ComObject, *mut D3d11Texture2dDesc);
}

fn try_new_live_bridge(tag: &str) -> Option<std::sync::Arc<D3D12ComBridge>> {
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        tag,
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let vk_dev = match VulkanDevice::new_best_hardware(Some(&rec)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("skipping {tag}: no live Vulkan device available ({err})");
            return None;
        }
    };
    let caps = vk_dev.capabilities().clone();
    let budget = vk_dev.query_memory_budget().expect("VRAM budget query");
    Some(D3D12ComBridge::new(caps, budget, Some(vk_dev), None, rec).expect("D3D12ComBridge"))
}

#[test]
fn d3d11_lavapipe_clear_draw_triangle_and_staging_readback() {
    let Some(bridge) = try_new_live_bridge("entry278-d3d11-draw-e2e") else {
        return;
    };
    let factory = bridge.create_dxgi_factory4();
    let mut adapter: *mut GuestComObject = ptr::null_mut();
    unsafe {
        let enum_adapters: abi::EnumAdapters = vslot12(factory, 7);
        assert_eq!(enum_adapters(factory, 0, &mut adapter), S_OK);
        assert!(!adapter.is_null());

        let req_fls = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut ctx_raw: *mut c_void = ptr::null_mut();
        let mut actual_fl = 0u32;
        assert_eq!(
            hle_d3d11_create_device(
                adapter.cast(),
                D3D_DRIVER_TYPE_UNKNOWN,
                ptr::null_mut(),
                0,
                req_fls.as_ptr(),
                req_fls.len() as u32,
                7,
                &mut dev_raw,
                &mut actual_fl,
                &mut ctx_raw,
            ),
            S_OK
        );
        assert_eq!(actual_fl, D3D_FEATURE_LEVEL_11_1);
        let dev = dev_raw.cast::<D3d11ComObject>();
        let ctx = ctx_raw.cast::<D3d11ComObject>();

        // Verify ID3D11Device1 & IDXGIDevice..3 QI + GetAdapter / GetParent.
        let qi: abi::Qi = vslot(dev, 0);
        let mut dev1_raw: *mut c_void = ptr::null_mut();
        assert_eq!(qi(dev, &IID_ID3D11_DEVICE1, &mut dev1_raw), S_OK);
        let dev1 = dev1_raw.cast::<D3d11ComObject>();
        let get_fl: abi::GetFeatureLevel = vslot(dev1, 37);
        assert_eq!(get_fl(dev1), D3D_FEATURE_LEVEL_11_1);
        let check_feat: abi::CheckFeatureSupport = vslot(dev, 33);
        let mut d10_hw_opts = 0u32;
        assert_eq!(
            check_feat(dev, 4, (&mut d10_hw_opts as *mut u32).cast(), 4),
            S_OK
        );
        assert_eq!(d10_hw_opts, 1);

        let mut dxgi_raw: *mut c_void = ptr::null_mut();
        assert_eq!(qi(dev, &IID_IDXGI_DEVICE, &mut dxgi_raw), S_OK);
        let dxgi_dev = dxgi_raw.cast::<D3d11ComObject>();
        for iid in [IID_IDXGI_DEVICE1, IID_IDXGI_DEVICE2, IID_IDXGI_DEVICE3] {
            let mut out: *mut c_void = ptr::null_mut();
            let qi_d: abi::Qi = vslot(dxgi_dev, 0);
            assert_eq!(qi_d(dxgi_dev, &iid, &mut out), S_OK);
            let rel: abi::Rel = vslot(out.cast(), 2);
            rel(out.cast());
        }
        let get_adapter: abi::GetAdapter = vslot(dxgi_dev, 7);
        let mut ad_out: *mut GuestComObject = ptr::null_mut();
        assert_eq!(get_adapter(dxgi_dev, &mut ad_out), S_OK);
        assert!(!ad_out.is_null());
        let get_desc1: abi::GetDesc1 = vslot12(ad_out, 10);
        let mut desc1 = std::mem::zeroed::<DxgiAdapterDesc1>();
        assert_eq!(get_desc1(ad_out, &mut desc1), S_OK);
        assert!(desc1.dedicated_video_memory > 0);
        let get_parent: abi::GetParent = vslot(dxgi_dev, 6);
        let mut parent_ad: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            get_parent(dxgi_dev, &IID_IDXGI_ADAPTER1, &mut parent_ad),
            S_OK
        );
        assert!(!parent_ad.is_null());
        let trim: abi::Trim = vslot(dxgi_dev, 17);
        trim(dxgi_dev);

        // Compile real HLSL SM5 VS & PS through al-shader into DXBC.
        let vs_hlsl = r#"
struct VSIn {
    float4 pos : POSITION;
    float4 col : COLOR;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
VSOut main(VSIn v) {
    VSOut o;
    o.pos = v.pos;
    o.col = v.col;
    return o;
}
"#;
        let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 main(PSIn i) : SV_Target {
    return i.col;
}
"#;
        let vs_dxbc = compile_hlsl_to_dxbc(
            vs_hlsl,
            &HlslCompileOptions {
                source_name: "tri_vs.hlsl",
                entry_point: "main",
                target: "vs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile VS HLSL to DXBC");
        let ps_dxbc = compile_hlsl_to_dxbc(
            ps_hlsl,
            &HlslCompileOptions {
                source_name: "tri_ps.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile PS HLSL to DXBC");

        let create_vs: abi::CreateShader = vslot(dev, 12);
        let create_ps: abi::CreateShader = vslot(dev, 15);
        let create_il: abi::CreateIl = vslot(dev, 11);
        let create_rs: abi::CreateRs = vslot(dev, 22);
        let create_buf: abi::CreateBuffer = vslot(dev, 3);
        let create_t2d: abi::CreateTex2d = vslot(dev, 5);
        let create_rtv: abi::CreateRtv = vslot(dev, 9);

        let mut vs: *mut D3d11ComObject = ptr::null_mut();
        let mut ps: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(
            create_vs(
                dev,
                vs_dxbc.as_ptr().cast(),
                vs_dxbc.len(),
                ptr::null_mut(),
                &mut vs
            ),
            S_OK
        );
        assert_eq!(
            create_ps(
                dev,
                ps_dxbc.as_ptr().cast(),
                ps_dxbc.len(),
                ptr::null_mut(),
                &mut ps
            ),
            S_OK
        );

        let elems = [
            D3d11InputElementDesc {
                semantic_name: c"POSITION".as_ptr().cast(),
                semantic_index: 0,
                format: 2, // DXGI_FORMAT_R32G32B32A32_FLOAT
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d11InputElementDesc {
                semantic_name: c"COLOR".as_ptr().cast(),
                semantic_index: 0,
                format: 2, // DXGI_FORMAT_R32G32B32A32_FLOAT
                input_slot: 0,
                aligned_byte_offset: D3D11_APPEND_ALIGNED_ELEMENT,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ];
        let mut il: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(
            create_il(
                dev,
                elems.as_ptr(),
                elems.len() as u32,
                vs_dxbc.as_ptr().cast(),
                vs_dxbc.len(),
                &mut il
            ),
            S_OK
        );

        // Solid red triangle centered inside the 64x64 viewport, leaving corners blue.
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Vert {
            pos: [f32; 4],
            col: [f32; 4],
        }
        let verts = [
            Vert {
                pos: [0.0, 0.75, 0.0, 1.0],
                col: [1.0, 0.0, 0.0, 1.0],
            },
            Vert {
                pos: [0.75, -0.75, 0.0, 1.0],
                col: [1.0, 0.0, 0.0, 1.0],
            },
            Vert {
                pos: [-0.75, -0.75, 0.0, 1.0],
                col: [1.0, 0.0, 0.0, 1.0],
            },
        ];
        let vb_bytes =
            std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), std::mem::size_of_val(&verts));
        let vb_desc = D3d11BufferDesc {
            byte_width: vb_bytes.len() as u32,
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_VERTEX_BUFFER,
            cpu_access_flags: 0,
            misc_flags: 0,
            structure_byte_stride: std::mem::size_of::<Vert>() as u32,
        };
        let vb_init = D3d11SubresourceData {
            p_sys_mem: vb_bytes.as_ptr().cast(),
            sys_mem_pitch: vb_bytes.len() as u32,
            sys_mem_slice_pitch: 0,
        };
        let mut vb: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_buf(dev, &vb_desc, &vb_init, &mut vb), S_OK);

        let rs_desc = D3d11RasterizerDesc {
            cull_mode: 1, // D3D11_CULL_NONE
            ..D3d11RasterizerDesc::default()
        };
        let mut rs: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_rs(dev, &rs_desc, &mut rs), S_OK);

        const W: u32 = 64;
        const H: u32 = 64;
        let rt_desc = D3d11Texture2dDesc {
            width: W,
            height: H,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_RENDER_TARGET,
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let staging_desc = D3d11Texture2dDesc {
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_READ,
            ..rt_desc
        };
        let mut rt_tex: *mut D3d11ComObject = ptr::null_mut();
        let mut staging_tex: *mut D3d11ComObject = ptr::null_mut();
        let mut rtv: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_t2d(dev, &rt_desc, ptr::null(), &mut rt_tex), S_OK);
        assert_eq!(
            create_t2d(dev, &staging_desc, ptr::null(), &mut staging_tex),
            S_OK
        );
        assert_eq!(create_rtv(dev, rt_tex, ptr::null(), &mut rtv), S_OK);

        let clear_rtv: abi::ClearRtv = vslot(ctx, 50);
        let om_set_rt: abi::OmSetRt = vslot(ctx, 33);
        let rs_set_vp: abi::RsSetVp = vslot(ctx, 44);
        let rs_set_st: abi::RsSetSt = vslot(ctx, 43);
        let ia_set_il: abi::IaSetIl = vslot(ctx, 17);
        let ia_set_vb: abi::IaSetVb = vslot(ctx, 18);
        let ia_set_top: abi::IaSetTop = vslot(ctx, 24);
        let vs_set: abi::SetShader = vslot(ctx, 11);
        let ps_set: abi::SetShader = vslot(ctx, 9);
        let draw: abi::Draw = vslot(ctx, 13);
        let copy_res: abi::CopyResource = vslot(ctx, 47);
        let map: abi::Map = vslot(ctx, 14);
        let unmap: abi::Unmap = vslot(ctx, 15);
        let flush: abi::Flush = vslot(ctx, 111);

        let clear_blue = [0.0f32, 0.0, 1.0, 1.0];
        clear_rtv(ctx, rtv, clear_blue.as_ptr());
        let vp = D3d11Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        rs_set_vp(ctx, 1, &vp);
        rs_set_st(ctx, rs);
        let rtvs = [rtv];
        om_set_rt(ctx, 1, rtvs.as_ptr(), ptr::null_mut());
        ia_set_il(ctx, il);
        let vbs = [vb];
        let strides = [std::mem::size_of::<Vert>() as u32];
        let offsets = [0u32];
        ia_set_vb(ctx, 0, 1, vbs.as_ptr(), strides.as_ptr(), offsets.as_ptr());
        ia_set_top(ctx, 4); // TRIANGLELIST
        vs_set(ctx, vs, ptr::null(), 0);
        ps_set(ctx, ps, ptr::null(), 0);
        draw(ctx, 3, 0);
        copy_res(ctx, staging_tex, rt_tex);
        flush(ctx);

        let mut mapped = D3d11MappedSubresource {
            p_data: ptr::null_mut(),
            row_pitch: 0,
            depth_pitch: 0,
        };
        assert_eq!(
            map(ctx, staging_tex, 0, D3D11_MAP_READ, 0, &mut mapped),
            S_OK
        );
        assert!(!mapped.p_data.is_null());
        let pitch = mapped.row_pitch as usize;
        let px = |x: usize, y: usize| -> [u8; 4] {
            let p = mapped.p_data.cast::<u8>().add(y * pitch + x * 4);
            [*p, *p.add(1), *p.add(2), *p.add(3)]
        };
        let corner = px(2, 2);
        let center = px(32, 32);
        unmap(ctx, staging_tex, 0);

        assert_eq!(
            corner,
            [0, 0, 255, 255],
            "corner pixel must be cleared blue"
        );
        assert_eq!(
            center,
            [255, 0, 0, 255],
            "center pixel must be drawn red triangle"
        );

        // Verify Cleanup.
        for obj in [
            rtv,
            staging_tex,
            rt_tex,
            rs,
            vb,
            il,
            ps,
            vs,
            dxgi_dev,
            dev1,
            ctx,
            dev,
        ] {
            let rel: abi::Rel = vslot(obj, 2);
            rel(obj);
        }
        for obj in [parent_ad, ad_out, adapter, factory] {
            let rel: abi::Rel12 = vslot12(obj, 2);
            rel(obj);
        }
    }
}

#[test]
fn d3d11_lavapipe_swapchain_get_buffer_and_buffer_map_update_roundtrip() {
    let Some(_bridge) = try_new_live_bridge("entry278-d3d11-swapchain-e2e") else {
        return;
    };
    let sc_desc = DxgiSwapChainDesc {
        buffer_desc: DxgiModeDesc {
            width: 64,
            height: 64,
            refresh_rate_num: 60,
            refresh_rate_den: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            scanline_ordering: 0,
            scaling: 0,
        },
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        buffer_usage: 0x20,
        buffer_count: 2,
        output_window: 0,
        windowed: 1,
        swap_effect: 4,
        flags: 0,
    };

    unsafe {
        // Test D3D_DRIVER_TYPE_WARP + D3D11CreateDeviceAndSwapChain.
        let mut sc_warp_raw: *mut c_void = ptr::null_mut();
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut ctx_raw: *mut c_void = ptr::null_mut();
        let mut fl = 0u32;
        assert_eq!(
            hle_d3d11_create_device_and_swap_chain(
                ptr::null_mut(),
                D3D_DRIVER_TYPE_WARP,
                ptr::null_mut(),
                0,
                ptr::null(),
                0,
                7,
                &sc_desc,
                &mut sc_warp_raw,
                &mut dev_raw,
                &mut fl,
                &mut ctx_raw,
            ),
            S_OK
        );
        assert!(!sc_warp_raw.is_null());
        let sc0 = sc_warp_raw.cast::<GuestComObject>();
        let dev0 = dev_raw.cast::<D3d11ComObject>();
        let ctx0 = ctx_raw.cast::<D3d11ComObject>();
        let rel0: abi::Rel = vslot(dev0, 2);
        let relc0: abi::Rel = vslot(ctx0, 2);
        let rels0: abi::Rel12 = vslot12(sc0, 2);
        relc0(ctx0);
        rel0(dev0);
        rels0(sc0);

        // Clean call capturing real swapchain pointer.
        let mut sc_raw: *mut c_void = ptr::null_mut();
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut ctx_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_d3d11_create_device_and_swap_chain(
                ptr::null_mut(),
                D3D_DRIVER_TYPE_HARDWARE,
                ptr::null_mut(),
                0,
                ptr::null(),
                0,
                7,
                &sc_desc,
                &mut sc_raw,
                &mut dev_raw,
                &mut fl,
                &mut ctx_raw,
            ),
            S_OK
        );
        assert!(!sc_raw.is_null());
        let sc = sc_raw.cast::<GuestComObject>();
        let dev = dev_raw.cast::<D3d11ComObject>();
        let ctx = ctx_raw.cast::<D3d11ComObject>();

        // GetBuffer(0, IID_ID3D11Texture2D) returns real ID3D11Texture2D backbuffer.
        let get_buf: abi::GetBuffer = vslot12(sc, 9);
        let mut bb_tex: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(get_buf(sc, 0, &IID_ID3D11_TEXTURE2D, &mut bb_tex), S_OK);
        assert!(!bb_tex.is_null());
        let get_desc: abi::GetTex2dDesc = vslot(bb_tex, 10);
        let mut bb_desc = D3d11Texture2dDesc::default();
        get_desc(bb_tex, &mut bb_desc);
        assert_eq!(bb_desc.width, 64);
        assert_eq!(bb_desc.height, 64);

        let create_rtv: abi::CreateRtv = vslot(dev, 9);
        let mut bb_rtv: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_rtv(dev, bb_tex, ptr::null(), &mut bb_rtv), S_OK);
        let clear_rtv: abi::ClearRtv = vslot(ctx, 50);
        let magenta = [1.0f32, 0.0, 1.0, 1.0];
        clear_rtv(ctx, bb_rtv, magenta.as_ptr());

        let present: abi::Present = vslot12(sc, 8);
        assert_eq!(present(sc, 0, 0), S_OK);

        // Buffer Map(WRITE_DISCARD) + UpdateSubresource + CopyResource + Map(READ) roundtrip.
        let create_buf: abi::CreateBuffer = vslot(dev, 3);
        let map: abi::Map = vslot(ctx, 14);
        let unmap: abi::Unmap = vslot(ctx, 15);
        let update: abi::UpdateSubresource = vslot(ctx, 48);
        let copy_res: abi::CopyResource = vslot(ctx, 47);

        let dyn_desc = D3d11BufferDesc {
            byte_width: 64,
            usage: D3D11_USAGE_DYNAMIC,
            bind_flags: D3D11_BIND_VERTEX_BUFFER,
            cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
            misc_flags: 0,
            structure_byte_stride: 4,
        };
        let def_desc = D3d11BufferDesc {
            byte_width: 64,
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_VERTEX_BUFFER,
            cpu_access_flags: 0,
            misc_flags: 0,
            structure_byte_stride: 4,
        };
        let stg_desc = D3d11BufferDesc {
            byte_width: 64,
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_READ,
            misc_flags: 0,
            structure_byte_stride: 4,
        };
        let mut dyn_buf: *mut D3d11ComObject = ptr::null_mut();
        let mut def_buf: *mut D3d11ComObject = ptr::null_mut();
        let mut stg_buf: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_buf(dev, &dyn_desc, ptr::null(), &mut dyn_buf), S_OK);
        assert_eq!(create_buf(dev, &def_desc, ptr::null(), &mut def_buf), S_OK);
        assert_eq!(create_buf(dev, &stg_desc, ptr::null(), &mut stg_buf), S_OK);

        let mut mapped = D3d11MappedSubresource {
            p_data: ptr::null_mut(),
            row_pitch: 0,
            depth_pitch: 0,
        };
        assert_eq!(
            map(ctx, dyn_buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &mut mapped),
            S_OK
        );
        let pattern_a: [u32; 16] = std::array::from_fn(|i| 0xA000_0000 + i as u32);
        ptr::copy_nonoverlapping(
            pattern_a.as_ptr().cast::<u8>(),
            mapped.p_data.cast::<u8>(),
            64,
        );
        unmap(ctx, dyn_buf, 0);
        copy_res(ctx, stg_buf, dyn_buf);

        assert_eq!(map(ctx, stg_buf, 0, D3D11_MAP_READ, 0, &mut mapped), S_OK);
        let mut out_a = [0u32; 16];
        ptr::copy_nonoverlapping(
            mapped.p_data.cast::<u8>(),
            out_a.as_mut_ptr().cast::<u8>(),
            64,
        );
        unmap(ctx, stg_buf, 0);
        assert_eq!(
            out_a, pattern_a,
            "Map(WRITE_DISCARD) -> CopyResource -> Map(READ) mismatch"
        );

        let pattern_b: [u32; 16] = std::array::from_fn(|i| 0xB100_0000 + i as u32);
        update(
            ctx,
            def_buf,
            0,
            ptr::null(),
            pattern_b.as_ptr().cast(),
            64,
            0,
        );
        copy_res(ctx, stg_buf, def_buf);

        assert_eq!(map(ctx, stg_buf, 0, D3D11_MAP_READ, 0, &mut mapped), S_OK);
        let mut out_b = [0u32; 16];
        ptr::copy_nonoverlapping(
            mapped.p_data.cast::<u8>(),
            out_b.as_mut_ptr().cast::<u8>(),
            64,
        );
        unmap(ctx, stg_buf, 0);
        assert_eq!(
            out_b, pattern_b,
            "UpdateSubresource -> CopyResource -> Map(READ) mismatch"
        );

        for obj in [stg_buf, def_buf, dyn_buf, bb_rtv, bb_tex, ctx, dev] {
            let rel: abi::Rel = vslot(obj, 2);
            rel(obj);
        }
        let rel_sc: abi::Rel12 = vslot12(sc, 2);
        rel_sc(sc);
    }
}

#[test]
fn d3d11_lavapipe_dcomp_composition_swapchain_and_annotation() {
    let Some(bridge) = try_new_live_bridge("entry281-dcomp-d3d11-e2e") else {
        return;
    };
    let factory = bridge.create_dxgi_factory4();
    assert!(!factory.is_null());

    #[cfg(target_arch = "x86_64")]
    unsafe fn raw_slot<T: Copy>(obj: *mut c_void, idx: usize) -> T {
        let vtbl = *(obj as *const *const *const c_void);
        let p = *vtbl.add(idx);
        std::mem::transmute_copy(&p)
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn raw_slot<T: Copy>(obj: *mut c_void, idx: usize) -> T {
        let vtbl = *(obj as *const *const *const c_void);
        let p = *vtbl.add(idx);
        std::mem::transmute_copy(&p)
    }

    unsafe {
        let enum_adapters: abi::EnumAdapters = vslot12(factory, 7);
        let mut adapter: *mut GuestComObject = ptr::null_mut();
        assert_eq!(enum_adapters(factory, 0, &mut adapter), S_OK);
        assert!(!adapter.is_null());

        let fls = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
        let mut fl_out = 0u32;
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut ctx_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_d3d11_create_device(
                adapter.cast(),
                D3D_DRIVER_TYPE_UNKNOWN,
                ptr::null_mut(),
                0,
                fls.as_ptr(),
                fls.len() as u32,
                7,
                &mut dev_raw,
                &mut fl_out,
                &mut ctx_raw,
            ),
            S_OK
        );
        assert!(!dev_raw.is_null() && !ctx_raw.is_null());
        let dev = dev_raw.cast::<D3d11ComObject>();
        let ctx = ctx_raw.cast::<D3d11ComObject>();

        // Verify ID3DUserDefinedAnnotation (b2daad8b-03d4-4dbf-95eb-32ab4b63d0ab) on both Device and Context
        let dev_qi: abi::Qi = vslot(dev, 0);
        let mut uda_from_dev: *mut c_void = ptr::null_mut();
        assert_eq!(
            dev_qi(dev, &IID_ID3D_USER_DEFINED_ANNOTATION, &mut uda_from_dev),
            S_OK
        );
        assert!(!uda_from_dev.is_null());
        let ctx_qi: abi::Qi = vslot(ctx, 0);
        let mut uda_from_ctx: *mut c_void = ptr::null_mut();
        assert_eq!(
            ctx_qi(ctx, &IID_ID3D_USER_DEFINED_ANNOTATION, &mut uda_from_ctx),
            S_OK
        );
        assert!(!uda_from_ctx.is_null());
        #[cfg(target_arch = "x86_64")]
        {
            let begin_ev: unsafe extern "win64" fn(*mut c_void, *const u16) -> i32 =
                raw_slot(uda_from_ctx, 3);
            let end_ev: unsafe extern "win64" fn(*mut c_void) -> i32 = raw_slot(uda_from_ctx, 4);
            let set_marker: unsafe extern "win64" fn(*mut c_void, *const u16) =
                raw_slot(uda_from_ctx, 5);
            let get_status: unsafe extern "win64" fn(*mut c_void) -> i32 =
                raw_slot(uda_from_ctx, 6);
            let label: Vec<u16> = "gpui\0".encode_utf16().collect();
            assert_eq!(begin_ev(uda_from_ctx, label.as_ptr()), 0);
            set_marker(uda_from_ctx, label.as_ptr());
            assert_eq!(end_ev(uda_from_ctx), 0);
            assert_eq!(get_status(uda_from_ctx), 0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let get_status: unsafe extern "C" fn(*mut c_void) -> i32 = raw_slot(uda_from_ctx, 6);
            assert_eq!(get_status(uda_from_ctx), 0);
        }

        // Create composition swapchain via IDXGIFactory2::CreateSwapChainForComposition (slot 24)
        let sc_desc = DxgiSwapChainDesc1 {
            width: 64,
            height: 64,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            buffer_usage: 0x20,
            buffer_count: 2,
            scaling: 0,
            swap_effect: 4,
            alpha_mode: 0,
            flags: 0,
        };
        let mut sc: *mut GuestComObject = ptr::null_mut();
        #[cfg(target_arch = "x86_64")]
        let create_comp: unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut c_void,
            *const DxgiSwapChainDesc1,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32 = vslot12(factory, 24);
        #[cfg(not(target_arch = "x86_64"))]
        let create_comp: unsafe extern "C" fn(
            *mut GuestComObject,
            *mut c_void,
            *const DxgiSwapChainDesc1,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32 = vslot12(factory, 24);
        assert_eq!(
            create_comp(factory, dev.cast(), &sc_desc, ptr::null_mut(), &mut sc),
            S_OK
        );
        assert!(!sc.is_null());

        // Initially unbound (hwnd == 0)
        #[cfg(target_arch = "x86_64")]
        let get_hwnd: unsafe extern "win64" fn(*mut GuestComObject, *mut u64) -> i32 =
            vslot12(sc, 20);
        #[cfg(not(target_arch = "x86_64"))]
        let get_hwnd: unsafe extern "C" fn(*mut GuestComObject, *mut u64) -> i32 = vslot12(sc, 20);
        let mut bound_hwnd = u64::MAX;
        assert_eq!(get_hwnd(sc, &mut bound_hwnd), S_OK);
        assert_eq!(bound_hwnd, 0);

        // SetBackgroundColor / GetBackgroundColor and SetMatrixTransform / GetMatrixTransform
        let bg_in = [0.25f32, 0.5, 0.75, 1.0];
        let mut bg_out = [0.0f32; 4];
        let mat_in = [2.0f32, 0.0, 0.0, 2.0, 4.0, 8.0];
        let mut mat_out = [0.0f32; 6];
        #[cfg(target_arch = "x86_64")]
        {
            let set_bg: unsafe extern "win64" fn(*mut GuestComObject, *const [f32; 4]) -> i32 =
                vslot12(sc, 25);
            let get_bg: unsafe extern "win64" fn(*mut GuestComObject, *mut [f32; 4]) -> i32 =
                vslot12(sc, 26);
            let set_mat: unsafe extern "win64" fn(*mut GuestComObject, *const [f32; 6]) -> i32 =
                vslot12(sc, 34);
            let get_mat: unsafe extern "win64" fn(*mut GuestComObject, *mut [f32; 6]) -> i32 =
                vslot12(sc, 35);
            assert_eq!(set_bg(sc, &bg_in), S_OK);
            assert_eq!(get_bg(sc, &mut bg_out), S_OK);
            assert_eq!(set_mat(sc, &mat_in), S_OK);
            assert_eq!(get_mat(sc, &mut mat_out), S_OK);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let set_bg: unsafe extern "C" fn(*mut GuestComObject, *const [f32; 4]) -> i32 =
                vslot12(sc, 25);
            let get_bg: unsafe extern "C" fn(*mut GuestComObject, *mut [f32; 4]) -> i32 =
                vslot12(sc, 26);
            let set_mat: unsafe extern "C" fn(*mut GuestComObject, *const [f32; 6]) -> i32 =
                vslot12(sc, 34);
            let get_mat: unsafe extern "C" fn(*mut GuestComObject, *mut [f32; 6]) -> i32 =
                vslot12(sc, 35);
            assert_eq!(set_bg(sc, &bg_in), S_OK);
            assert_eq!(get_bg(sc, &mut bg_out), S_OK);
            assert_eq!(set_mat(sc, &mat_in), S_OK);
            assert_eq!(get_mat(sc, &mut mat_out), S_OK);
        }
        assert_eq!(bg_out, bg_in);
        assert_eq!(mat_out, mat_in);

        // Bind via DirectComposition: DCompositionCreateDevice2 -> CreateTargetForHwnd -> CreateVisual -> SetContent -> SetRoot -> Commit
        let mut dxgi_dev: *mut c_void = ptr::null_mut();
        assert_eq!(dev_qi(dev, &IID_IDXGI_DEVICE, &mut dxgi_dev), S_OK);
        let mut dcomp: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_dcomposition_create_device2(
                dxgi_dev,
                (&IID_IDCOMPOSITION_DESKTOP_DEVICE as *const Guid).cast(),
                &mut dcomp,
            ),
            S_OK
        );
        assert!(!dcomp.is_null());

        let mut dcomp3: *mut c_void = ptr::null_mut();
        let mut target: *mut c_void = ptr::null_mut();
        let mut visual: *mut c_void = ptr::null_mut();
        let mut stats = DcompFrameStatistics::default();
        let target_hwnd = 0x1234_5678u64;

        #[cfg(target_arch = "x86_64")]
        {
            let dc_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
                raw_slot(dcomp, 0);
            let dc_commit: unsafe extern "win64" fn(*mut c_void) -> i32 = raw_slot(dcomp, 3);
            let dc_stats: unsafe extern "win64" fn(*mut c_void, *mut DcompFrameStatistics) -> i32 =
                raw_slot(dcomp, 5);
            let dc_visual: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
                raw_slot(dcomp, 6);
            let dc_target: unsafe extern "win64" fn(
                *mut c_void,
                u64,
                i32,
                *mut *mut c_void,
            ) -> i32 = raw_slot(dcomp, 24);
            assert_eq!(dc_qi(dcomp, &IID_IDCOMPOSITION_DEVICE3, &mut dcomp3), S_OK);
            assert_eq!(dc_stats(dcomp, &mut stats), S_OK);
            assert_eq!(stats.current_composition_rate_num, 60);
            assert_eq!(dc_target(dcomp, target_hwnd, 1, &mut target), S_OK);
            assert_eq!(dc_visual(dcomp, &mut visual), S_OK);

            let vis_content: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32 =
                raw_slot(visual, 15);
            let tgt_root: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32 =
                raw_slot(target, 3);
            assert_eq!(vis_content(visual, sc.cast()), S_OK);
            assert_eq!(tgt_root(target, visual), S_OK);
            assert_eq!(dc_commit(dcomp), S_OK);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let dc_qi: unsafe extern "C" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
                raw_slot(dcomp, 0);
            let dc_commit: unsafe extern "C" fn(*mut c_void) -> i32 = raw_slot(dcomp, 3);
            let dc_stats: unsafe extern "C" fn(*mut c_void, *mut DcompFrameStatistics) -> i32 =
                raw_slot(dcomp, 5);
            let dc_visual: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32 =
                raw_slot(dcomp, 6);
            let dc_target: unsafe extern "C" fn(*mut c_void, u64, i32, *mut *mut c_void) -> i32 =
                raw_slot(dcomp, 24);
            assert_eq!(dc_qi(dcomp, &IID_IDCOMPOSITION_DEVICE3, &mut dcomp3), S_OK);
            assert_eq!(dc_stats(dcomp, &mut stats), S_OK);
            assert_eq!(stats.current_composition_rate_num, 60);
            assert_eq!(dc_target(dcomp, target_hwnd, 1, &mut target), S_OK);
            assert_eq!(dc_visual(dcomp, &mut visual), S_OK);

            let vis_content: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32 =
                raw_slot(visual, 15);
            let tgt_root: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32 =
                raw_slot(target, 3);
            assert_eq!(vis_content(visual, sc.cast()), S_OK);
            assert_eq!(tgt_root(target, visual), S_OK);
            assert_eq!(dc_commit(dcomp), S_OK);
        }

        // After Commit, the swapchain is now bound to target_hwnd!
        assert_eq!(get_hwnd(sc, &mut bound_hwnd), S_OK);
        assert_eq!(bound_hwnd, target_hwnd);

        // Fetch D3D11 backbuffer, clear to green, and Present1
        let get_buf: abi::GetBuffer = vslot12(sc, 9);
        let mut bb_tex: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(get_buf(sc, 0, &IID_ID3D11_TEXTURE2D, &mut bb_tex), S_OK);
        assert!(!bb_tex.is_null());

        let create_rtv: abi::CreateRtv = vslot(dev, 9);
        let mut bb_rtv: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_rtv(dev, bb_tex, ptr::null(), &mut bb_rtv), S_OK);
        assert!(!bb_rtv.is_null());

        let clear_rtv: abi::ClearRtv = vslot(ctx, 50);
        let green = [0.0f32, 1.0, 0.0, 1.0];
        clear_rtv(ctx, bb_rtv, green.as_ptr());

        #[cfg(target_arch = "x86_64")]
        let present1: unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *const c_void,
        ) -> i32 = vslot12(sc, 22);
        #[cfg(not(target_arch = "x86_64"))]
        let present1: unsafe extern "C" fn(
            *mut GuestComObject,
            u32,
            u32,
            *const c_void,
        ) -> i32 = vslot12(sc, 22);
        assert_eq!(present1(sc, 1, 0, ptr::null()), S_OK);

        // Release everything cleanly
        #[cfg(target_arch = "x86_64")]
        for obj in [
            visual,
            target,
            dcomp3,
            dcomp,
            dxgi_dev,
            uda_from_ctx,
            uda_from_dev,
        ] {
            let rel: unsafe extern "win64" fn(*mut c_void) -> u32 = raw_slot(obj, 2);
            rel(obj);
        }
        #[cfg(not(target_arch = "x86_64"))]
        for obj in [
            visual,
            target,
            dcomp3,
            dcomp,
            dxgi_dev,
            uda_from_ctx,
            uda_from_dev,
        ] {
            let rel: unsafe extern "C" fn(*mut c_void) -> u32 = raw_slot(obj, 2);
            rel(obj);
        }
        for obj in [bb_rtv, bb_tex, ctx, dev] {
            let rel: abi::Rel = vslot(obj, 2);
            rel(obj);
        }
        for obj in [sc, adapter, factory] {
            let rel: abi::Rel12 = vslot12(obj, 2);
            rel(obj);
        }
    }
}

#[test]
fn d3d11_lavapipe_deferred_context_command_list_and_restore_state() {
    let Some(_bridge) = try_new_live_bridge("entry323-d3d11-deferred-ctx-e2e") else {
        return;
    };
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Vert {
        pos: [f32; 4],
        col: [f32; 4],
    }
    let vs_hlsl = r#"
struct VSIn { float4 pos : POSITION; float4 col : COLOR; };
struct VSOut { float4 pos : SV_Position; float4 col : COLOR; };
VSOut main(VSIn v) { VSOut o; o.pos = v.pos; o.col = v.col; return o; }
"#;
    let ps_hlsl = r#"
struct PSIn { float4 pos : SV_Position; float4 col : COLOR; };
float4 main(PSIn i) : SV_Target { return i.col; }
"#;
    let vs_dxbc = compile_hlsl_to_dxbc(
        vs_hlsl,
        &HlslCompileOptions {
            source_name: "def_vs.hlsl",
            entry_point: "main",
            target: "vs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile VS");
    let ps_dxbc = compile_hlsl_to_dxbc(
        ps_hlsl,
        &HlslCompileOptions {
            source_name: "def_ps.hlsl",
            entry_point: "main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile PS");

    unsafe {
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut ctx_raw: *mut c_void = ptr::null_mut();
        let mut fl = 0u32;
        assert_eq!(
            hle_d3d11_create_device(
                ptr::null_mut(),
                D3D_DRIVER_TYPE_HARDWARE,
                ptr::null_mut(),
                0,
                ptr::null(),
                0,
                7,
                &mut dev_raw,
                &mut fl,
                &mut ctx_raw,
            ),
            S_OK
        );
        let dev = dev_raw.cast::<D3d11ComObject>();
        let imm = ctx_raw.cast::<D3d11ComObject>();

        // Verify D3D11_FEATURE_THREADING advertises both ConcurrentCreates and CommandLists.
        let check_feat: abi::CheckFeatureSupport = vslot(dev, 33);
        let mut threading = [0u32; 2];
        assert_eq!(check_feat(dev, 0, threading.as_mut_ptr().cast(), 8), S_OK);
        assert_eq!(threading, [1, 1], "DriverCommandLists must be 1");

        // Create deferred contexts via both CreateDeferredContext (slot 27) and CreateDeferredContext1 (slot 44).
        #[cfg(target_arch = "x86_64")]
        type CreateDeferred =
            unsafe extern "win64" fn(*mut D3d11ComObject, u32, *mut *mut D3d11ComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type CreateDeferred =
            unsafe extern "system" fn(*mut D3d11ComObject, u32, *mut *mut D3d11ComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type GetCtxType = unsafe extern "win64" fn(*mut D3d11ComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type GetCtxType = unsafe extern "system" fn(*mut D3d11ComObject) -> u32;
        #[cfg(target_arch = "x86_64")]
        type FinishCl =
            unsafe extern "win64" fn(*mut D3d11ComObject, i32, *mut *mut D3d11ComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type FinishCl =
            unsafe extern "system" fn(*mut D3d11ComObject, i32, *mut *mut D3d11ComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type ExecCl = unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11ComObject, i32);
        #[cfg(not(target_arch = "x86_64"))]
        type ExecCl = unsafe extern "system" fn(*mut D3d11ComObject, *mut D3d11ComObject, i32);

        let create_def: CreateDeferred = vslot(dev, 27);
        let create_def1: CreateDeferred = vslot(dev, 44);
        let mut def_ctx: *mut D3d11ComObject = ptr::null_mut();
        let mut def_ctx1: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_def(dev, 0, &mut def_ctx), S_OK);
        assert_eq!(create_def1(dev, 0, &mut def_ctx1), S_OK);

        let get_type: GetCtxType = vslot(imm, 112);
        assert_eq!(get_type(imm), D3D11_DEVICE_CONTEXT_IMMEDIATE);
        assert_eq!(get_type(def_ctx), D3D11_DEVICE_CONTEXT_DEFERRED);
        assert_eq!(get_type(def_ctx1), D3D11_DEVICE_CONTEXT_DEFERRED);

        // FinishCommandList on immediate context must fail with DXGI_ERROR_INVALID_CALL.
        let finish_cl: FinishCl = vslot(imm, 114);
        let exec_cl: ExecCl = vslot(imm, 58);
        let mut bad_cl: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(finish_cl(imm, 0, &mut bad_cl), DXGI_ERROR_INVALID_CALL);
        assert!(bad_cl.is_null());

        let create_vs: abi::CreateShader = vslot(dev, 12);
        let create_ps: abi::CreateShader = vslot(dev, 15);
        let create_il: abi::CreateIl = vslot(dev, 11);
        let create_rs: abi::CreateRs = vslot(dev, 22);
        let create_buf: abi::CreateBuffer = vslot(dev, 3);
        let create_t2d: abi::CreateTex2d = vslot(dev, 5);
        let create_rtv: abi::CreateRtv = vslot(dev, 9);

        let mut vs: *mut D3d11ComObject = ptr::null_mut();
        let mut ps: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(
            create_vs(
                dev,
                vs_dxbc.as_ptr().cast(),
                vs_dxbc.len(),
                ptr::null_mut(),
                &mut vs
            ),
            S_OK
        );
        assert_eq!(
            create_ps(
                dev,
                ps_dxbc.as_ptr().cast(),
                ps_dxbc.len(),
                ptr::null_mut(),
                &mut ps
            ),
            S_OK
        );
        let elems = [
            D3d11InputElementDesc {
                semantic_name: c"POSITION".as_ptr().cast(),
                semantic_index: 0,
                format: 2,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d11InputElementDesc {
                semantic_name: c"COLOR".as_ptr().cast(),
                semantic_index: 0,
                format: 2,
                input_slot: 0,
                aligned_byte_offset: D3D11_APPEND_ALIGNED_ELEMENT,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ];
        let mut il: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(
            create_il(
                dev,
                elems.as_ptr(),
                elems.len() as u32,
                vs_dxbc.as_ptr().cast(),
                vs_dxbc.len(),
                &mut il
            ),
            S_OK
        );
        let rs_desc = D3d11RasterizerDesc {
            cull_mode: 1, // NONE
            ..D3d11RasterizerDesc::default()
        };
        let mut rs: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_rs(dev, &rs_desc, &mut rs), S_OK);

        let yellow_verts = [
            Vert {
                pos: [0.0, 0.75, 0.0, 1.0],
                col: [1.0, 1.0, 0.0, 1.0],
            },
            Vert {
                pos: [0.75, -0.75, 0.0, 1.0],
                col: [1.0, 1.0, 0.0, 1.0],
            },
            Vert {
                pos: [-0.75, -0.75, 0.0, 1.0],
                col: [1.0, 1.0, 0.0, 1.0],
            },
        ];
        let red_verts = [
            Vert {
                pos: [0.0, 0.75, 0.0, 1.0],
                col: [1.0, 0.0, 0.0, 1.0],
            },
            Vert {
                pos: [0.75, -0.75, 0.0, 1.0],
                col: [1.0, 0.0, 0.0, 1.0],
            },
            Vert {
                pos: [-0.75, -0.75, 0.0, 1.0],
                col: [1.0, 0.0, 0.0, 1.0],
            },
        ];
        let vb_byte_len = std::mem::size_of_val(&yellow_verts);
        let vb_desc_def = D3d11BufferDesc {
            byte_width: vb_byte_len as u32,
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_VERTEX_BUFFER,
            cpu_access_flags: 0,
            misc_flags: 0,
            structure_byte_stride: std::mem::size_of::<Vert>() as u32,
        };
        let vb_desc_dyn = D3d11BufferDesc {
            usage: D3D11_USAGE_DYNAMIC,
            cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
            ..vb_desc_def
        };
        let vb_imm_init = D3d11SubresourceData {
            p_sys_mem: yellow_verts.as_ptr().cast(),
            sys_mem_pitch: vb_byte_len as u32,
            sys_mem_slice_pitch: 0,
        };
        let mut vb_imm: *mut D3d11ComObject = ptr::null_mut();
        let mut vb_def: *mut D3d11ComObject = ptr::null_mut();
        let mut vb_dyn: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(
            create_buf(dev, &vb_desc_def, &vb_imm_init, &mut vb_imm),
            S_OK
        );
        assert_eq!(
            create_buf(dev, &vb_desc_def, ptr::null(), &mut vb_def),
            S_OK
        );
        assert_eq!(
            create_buf(dev, &vb_desc_dyn, ptr::null(), &mut vb_dyn),
            S_OK
        );

        const W: u32 = 32;
        const H: u32 = 32;
        let rt_desc = D3d11Texture2dDesc {
            width: W,
            height: H,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_RENDER_TARGET,
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let stg_desc = D3d11Texture2dDesc {
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_READ,
            ..rt_desc
        };
        let mut rt_imm: *mut D3d11ComObject = ptr::null_mut();
        let mut rt_def: *mut D3d11ComObject = ptr::null_mut();
        let mut stg: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_t2d(dev, &rt_desc, ptr::null(), &mut rt_imm), S_OK);
        assert_eq!(create_t2d(dev, &rt_desc, ptr::null(), &mut rt_def), S_OK);
        assert_eq!(create_t2d(dev, &stg_desc, ptr::null(), &mut stg), S_OK);
        let mut rtv_imm: *mut D3d11ComObject = ptr::null_mut();
        let mut rtv_def: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_rtv(dev, rt_imm, ptr::null(), &mut rtv_imm), S_OK);
        assert_eq!(create_rtv(dev, rt_def, ptr::null(), &mut rtv_def), S_OK);

        let clear_rtv: abi::ClearRtv = vslot(imm, 50);
        let om_set_rt: abi::OmSetRt = vslot(imm, 33);
        let rs_set_vp: abi::RsSetVp = vslot(imm, 44);
        let rs_set_st: abi::RsSetSt = vslot(imm, 43);
        let ia_set_il: abi::IaSetIl = vslot(imm, 17);
        let ia_set_vb: abi::IaSetVb = vslot(imm, 18);
        let ia_set_top: abi::IaSetTop = vslot(imm, 24);
        let vs_set: abi::SetShader = vslot(imm, 11);
        let ps_set: abi::SetShader = vslot(imm, 9);
        let draw: abi::Draw = vslot(imm, 13);
        let update: abi::UpdateSubresource = vslot(imm, 48);
        let copy_res: abi::CopyResource = vslot(imm, 47);
        let map: abi::Map = vslot(imm, 14);
        let unmap: abi::Unmap = vslot(imm, 15);
        let flush: abi::Flush = vslot(imm, 111);

        let vp = D3d11Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let stride = std::mem::size_of::<Vert>() as u32;
        let offset = 0u32;

        // Bind immediate context state for yellow triangle on blue background.
        clear_rtv(imm, rtv_imm, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
        rs_set_vp(imm, 1, &vp);
        rs_set_st(imm, rs);
        om_set_rt(imm, 1, [rtv_imm].as_ptr(), ptr::null_mut());
        ia_set_il(imm, il);
        ia_set_vb(imm, 0, 1, [vb_imm].as_ptr(), &stride, &offset);
        ia_set_top(imm, 4);
        vs_set(imm, vs, ptr::null(), 0);
        ps_set(imm, ps, ptr::null(), 0);

        // Record deferred context command list: green clear + UpdateSubresource(red verts) + draw.
        clear_rtv(def_ctx, rtv_def, [0.0f32, 1.0, 0.0, 1.0].as_ptr());
        update(
            def_ctx,
            vb_def,
            0,
            ptr::null(),
            red_verts.as_ptr().cast(),
            vb_byte_len as u32,
            0,
        );
        // Also verify deferred Map(WRITE_DISCARD) -> Unmap works cleanly.
        let mut dmap = D3d11MappedSubresource {
            p_data: ptr::null_mut(),
            row_pitch: 0,
            depth_pitch: 0,
        };
        assert_eq!(
            map(def_ctx, vb_dyn, 0, D3D11_MAP_WRITE_DISCARD, 0, &mut dmap),
            S_OK
        );
        ptr::copy_nonoverlapping(
            red_verts.as_ptr().cast::<u8>(),
            dmap.p_data.cast::<u8>(),
            vb_byte_len,
        );
        unmap(def_ctx, vb_dyn, 0);
        assert_eq!(
            map(def_ctx, vb_dyn, 0, D3D11_MAP_READ, 0, &mut dmap),
            DXGI_ERROR_INVALID_CALL
        );

        rs_set_vp(def_ctx, 1, &vp);
        rs_set_st(def_ctx, rs);
        om_set_rt(def_ctx, 1, [rtv_def].as_ptr(), ptr::null_mut());
        ia_set_il(def_ctx, il);
        ia_set_vb(def_ctx, 0, 1, [vb_def].as_ptr(), &stride, &offset);
        ia_set_top(def_ctx, 4);
        vs_set(def_ctx, vs, ptr::null(), 0);
        ps_set(def_ctx, ps, ptr::null(), 0);
        draw(def_ctx, 3, 0);
        // Flush on deferred context is a no-op per D3D11 spec.
        flush(def_ctx);

        let mut cl: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(finish_cl(def_ctx, 1, &mut cl), S_OK);
        assert!(!cl.is_null());
        let cl_qi: abi::Qi = vslot(cl, 0);
        let mut cl_check: *mut c_void = ptr::null_mut();
        assert_eq!(cl_qi(cl, &IID_ID3D11_COMMAND_LIST, &mut cl_check), S_OK);
        let cl_rel: abi::Rel = vslot(cl_check.cast(), 2);
        cl_rel(cl_check.cast());

        // RestoreDeferredContextState == TRUE lets a second command list reuse bound state.
        draw(def_ctx, 3, 0);
        let mut cl2: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(finish_cl(def_ctx, 0, &mut cl2), S_OK);
        assert!(!cl2.is_null());

        // Execute with RestoreContextState = TRUE, then draw on immediate context.
        exec_cl(imm, cl, 1);
        draw(imm, 3, 0);

        let read_px = |src_tex: *mut D3d11ComObject, x: usize, y: usize| -> [u8; 4] {
            copy_res(imm, stg, src_tex);
            let mut m = D3d11MappedSubresource {
                p_data: ptr::null_mut(),
                row_pitch: 0,
                depth_pitch: 0,
            };
            assert_eq!(map(imm, stg, 0, D3D11_MAP_READ, 0, &mut m), S_OK);
            let p = m.p_data.cast::<u8>().add(y * m.row_pitch as usize + x * 4);
            let out = [*p, *p.add(1), *p.add(2), *p.add(3)];
            unmap(imm, stg, 0);
            out
        };

        assert_eq!(
            read_px(rt_def, 2, 2),
            [0, 255, 0, 255],
            "deferred RT corner must be green"
        );
        assert_eq!(
            read_px(rt_def, 16, 16),
            [255, 0, 0, 255],
            "deferred RT center must be red"
        );
        assert_eq!(
            read_px(rt_imm, 2, 2),
            [0, 0, 255, 255],
            "immediate RT corner must stay blue"
        );
        assert_eq!(
            read_px(rt_imm, 16, 16),
            [255, 255, 0, 255],
            "immediate RT center must draw yellow using restored state"
        );

        // Replay the exact same command list a second time with RestoreContextState = FALSE.
        clear_rtv(imm, rtv_def, [0.0f32, 0.0, 0.0, 1.0].as_ptr());
        exec_cl(imm, cl, 0);
        // Drawing now has no bound RTV/VS because RestoreContextState was FALSE.
        draw(imm, 3, 0);
        assert_eq!(
            read_px(rt_def, 2, 2),
            [0, 255, 0, 255],
            "replayed CL corner must be green"
        );
        assert_eq!(
            read_px(rt_def, 16, 16),
            [255, 0, 0, 255],
            "replayed CL center must be red"
        );

        for obj in [
            cl2, cl, rtv_def, rtv_imm, stg, rt_def, rt_imm, vb_dyn, vb_def, vb_imm, rs, il, ps, vs,
            def_ctx1, def_ctx, imm, dev,
        ] {
            let rel: abi::Rel = vslot(obj, 2);
            rel(obj);
        }
    }
}

#[test]
fn d3d11_lavapipe_generate_mips_exact_downsample() {
    let Some(_bridge) = try_new_live_bridge("entry323-d3d11-genmips-e2e") else {
        return;
    };
    unsafe {
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut ctx_raw: *mut c_void = ptr::null_mut();
        let mut fl = 0u32;
        assert_eq!(
            hle_d3d11_create_device(
                ptr::null_mut(),
                D3D_DRIVER_TYPE_HARDWARE,
                ptr::null_mut(),
                0,
                ptr::null(),
                0,
                7,
                &mut dev_raw,
                &mut fl,
                &mut ctx_raw,
            ),
            S_OK
        );
        let dev = dev_raw.cast::<D3d11ComObject>();
        let ctx = ctx_raw.cast::<D3d11ComObject>();

        let create_tex: abi::CreateTex2d = vslot(dev, 5);
        #[cfg(target_arch = "x86_64")]
        let create_srv: unsafe extern "win64" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            *const D3d11ShaderResourceViewDesc,
            *mut *mut D3d11ComObject,
        ) -> i32 = vslot(dev, 7);
        #[cfg(not(target_arch = "x86_64"))]
        let create_srv: unsafe extern "system" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            *const D3d11ShaderResourceViewDesc,
            *mut *mut D3d11ComObject,
        ) -> i32 = vslot(dev, 7);
        #[cfg(target_arch = "x86_64")]
        let gen_mips: unsafe extern "win64" fn(*mut D3d11ComObject, *mut D3d11ComObject) =
            vslot(ctx, 54);
        #[cfg(not(target_arch = "x86_64"))]
        let gen_mips: unsafe extern "system" fn(*mut D3d11ComObject, *mut D3d11ComObject) =
            vslot(ctx, 54);
        let get_desc: abi::GetTex2dDesc = vslot(ctx, 10);
        let _ = get_desc;
        let copy_res: abi::CopyResource = vslot(ctx, 47);
        let map: abi::Map = vslot(ctx, 14);
        let unmap: abi::Unmap = vslot(ctx, 15);

        const W: u32 = 8;
        const H: u32 = 8;
        // mip_levels = 0 requests a full mipmap chain: 8x8, 4x4, 2x2, 1x1 (4 levels).
        let tex_desc = D3d11Texture2dDesc {
            width: W,
            height: H,
            mip_levels: 0,
            array_size: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET,
            cpu_access_flags: 0,
            misc_flags: D3D11_RESOURCE_MISC_GENERATE_MIPS,
        };
        let mut mip0 = vec![0u8; (W * H * 4) as usize];
        for y in 0..H {
            for x in 0..W {
                let c = match (x >= 4, y >= 4) {
                    (false, false) => [255u8, 0, 0, 255], // TL: Red
                    (true, false) => [0u8, 255, 0, 255],  // TR: Green
                    (false, true) => [0u8, 0, 255, 255],  // BL: Blue
                    (true, true) => [255u8, 255, 0, 255], // BR: Yellow
                };
                let o = ((y * W + x) * 4) as usize;
                mip0[o..o + 4].copy_from_slice(&c);
            }
        }
        let init_data = [
            D3d11SubresourceData {
                p_sys_mem: mip0.as_ptr().cast(),
                sys_mem_pitch: W * 4,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: ptr::null(),
                sys_mem_pitch: 0,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: ptr::null(),
                sys_mem_pitch: 0,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: ptr::null(),
                sys_mem_pitch: 0,
                sys_mem_slice_pitch: 0,
            },
        ];
        let mut tex: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(
            create_tex(dev, &tex_desc, init_data.as_ptr(), &mut tex),
            S_OK
        );
        let tex_get_desc: abi::GetTex2dDesc = vslot(tex, 10);
        let mut actual_desc = D3d11Texture2dDesc::default();
        tex_get_desc(tex, &mut actual_desc);
        assert_eq!(
            actual_desc.mip_levels, 4,
            "mip_levels=0 on 8x8 must create 4 mips"
        );

        let mut srv: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_srv(dev, tex, ptr::null(), &mut srv), S_OK);
        let stg_desc = D3d11Texture2dDesc {
            mip_levels: 4,
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_READ,
            misc_flags: 0,
            ..tex_desc
        };
        let mut stg: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_tex(dev, &stg_desc, ptr::null(), &mut stg), S_OK);

        gen_mips(ctx, srv);
        copy_res(ctx, stg, tex);

        let read_sub_px = |sub: u32, x: usize, y: usize| -> [u8; 4] {
            let mut m = D3d11MappedSubresource {
                p_data: ptr::null_mut(),
                row_pitch: 0,
                depth_pitch: 0,
            };
            assert_eq!(map(ctx, stg, sub, D3D11_MAP_READ, 0, &mut m), S_OK);
            let p = m.p_data.cast::<u8>().add(y * m.row_pitch as usize + x * 4);
            let out = [*p, *p.add(1), *p.add(2), *p.add(3)];
            unmap(ctx, stg, sub);
            out
        };

        // Mip 1 (4x4): exact quadrant colors.
        assert_eq!(
            read_sub_px(1, 0, 0),
            [255, 0, 0, 255],
            "mip1 TL must be red"
        );
        assert_eq!(
            read_sub_px(1, 3, 0),
            [0, 255, 0, 255],
            "mip1 TR must be green"
        );
        assert_eq!(
            read_sub_px(1, 0, 3),
            [0, 0, 255, 255],
            "mip1 BL must be blue"
        );
        assert_eq!(
            read_sub_px(1, 3, 3),
            [255, 255, 0, 255],
            "mip1 BR must be yellow"
        );

        // Mip 2 (2x2): exact 4 pixels.
        assert_eq!(
            read_sub_px(2, 0, 0),
            [255, 0, 0, 255],
            "mip2 (0,0) must be red"
        );
        assert_eq!(
            read_sub_px(2, 1, 0),
            [0, 255, 0, 255],
            "mip2 (1,0) must be green"
        );
        assert_eq!(
            read_sub_px(2, 0, 1),
            [0, 0, 255, 255],
            "mip2 (0,1) must be blue"
        );
        assert_eq!(
            read_sub_px(2, 1, 1),
            [255, 255, 0, 255],
            "mip2 (1,1) must be yellow"
        );

        // Mip 3 (1x1): average of (R[255,0,0], G[0,255,0], B[0,0,255], Y[255,255,0]) = (128, 128, 64, 255).
        let avg = read_sub_px(3, 0, 0);
        for (ch, (got, exp)) in avg.iter().zip([128i32, 128, 64, 255]).enumerate() {
            assert!(
                (*got as i32 - exp).abs() <= 2,
                "mip3 channel {ch} mismatch: got {avg:?}, expected ~[128, 128, 64, 255]"
            );
        }

        for obj in [stg, srv, tex, ctx, dev] {
            let rel: abi::Rel = vslot(obj, 2);
            rel(obj);
        }
    }
}

#[test]
fn d3d11_lavapipe_copy_subresource_region_box_mip_and_array_slice() {
    let Some(_bridge) = try_new_live_bridge("entry323-d3d11-copysub-e2e") else {
        return;
    };
    unsafe {
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut ctx_raw: *mut c_void = ptr::null_mut();
        let mut fl = 0u32;
        assert_eq!(
            hle_d3d11_create_device(
                ptr::null_mut(),
                D3D_DRIVER_TYPE_HARDWARE,
                ptr::null_mut(),
                0,
                ptr::null(),
                0,
                7,
                &mut dev_raw,
                &mut fl,
                &mut ctx_raw,
            ),
            S_OK
        );
        let dev = dev_raw.cast::<D3d11ComObject>();
        let ctx = ctx_raw.cast::<D3d11ComObject>();

        let create_tex: abi::CreateTex2d = vslot(dev, 5);
        #[cfg(target_arch = "x86_64")]
        let copy_sub: unsafe extern "win64" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            u32,
            u32,
            u32,
            u32,
            *mut D3d11ComObject,
            u32,
            *const D3d11Box,
        ) = vslot(ctx, 46);
        #[cfg(not(target_arch = "x86_64"))]
        let copy_sub: unsafe extern "system" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            u32,
            u32,
            u32,
            u32,
            *mut D3d11ComObject,
            u32,
            *const D3d11Box,
        ) = vslot(ctx, 46);
        let map: abi::Map = vslot(ctx, 14);
        let unmap: abi::Unmap = vslot(ctx, 15);

        const W: u32 = 16;
        const H: u32 = 16;
        const MIPS: u32 = 3;
        const SLICES: u32 = 2;
        let fill = |w: u32, h: u32, c: [u8; 4]| -> Vec<u8> {
            let mut v = vec![0u8; (w * h * 4) as usize];
            for px in v.chunks_exact_mut(4) {
                px.copy_from_slice(&c);
            }
            v
        };

        // Source: slice 0 mip 0 has a unique color per pixel in box [4..8, 2..6];
        // slice 1 mip 1 (subresource 4, size 8x8) is solid cyan [0, 255, 255, 255].
        let mut s0_m0 = fill(16, 16, [5, 5, 5, 255]);
        for y in 2u32..6 {
            for x in 4u32..8 {
                let o = ((y * 16 + x) * 4) as usize;
                s0_m0[o..o + 4].copy_from_slice(&[(x * 20) as u8, (y * 30) as u8, 200, 255]);
            }
        }
        let s0_m1 = fill(8, 8, [0, 0, 0, 255]);
        let s0_m2 = fill(4, 4, [0, 0, 0, 255]);
        let s1_m0 = fill(16, 16, [0, 0, 0, 255]);
        let s1_m1 = fill(8, 8, [0, 255, 255, 255]);
        let s1_m2 = fill(4, 4, [0, 0, 0, 255]);

        let src_inits = [
            D3d11SubresourceData {
                p_sys_mem: s0_m0.as_ptr().cast(),
                sys_mem_pitch: 16 * 4,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: s0_m1.as_ptr().cast(),
                sys_mem_pitch: 8 * 4,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: s0_m2.as_ptr().cast(),
                sys_mem_pitch: 4 * 4,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: s1_m0.as_ptr().cast(),
                sys_mem_pitch: 16 * 4,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: s1_m1.as_ptr().cast(),
                sys_mem_pitch: 8 * 4,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: s1_m2.as_ptr().cast(),
                sys_mem_pitch: 4 * 4,
                sys_mem_slice_pitch: 0,
            },
        ];

        let d_m0 = fill(16, 16, [16, 16, 16, 255]);
        let d_m1 = fill(8, 8, [16, 16, 16, 255]);
        let d_m2 = fill(4, 4, [16, 16, 16, 255]);
        let dst_inits = [
            D3d11SubresourceData {
                p_sys_mem: d_m0.as_ptr().cast(),
                sys_mem_pitch: 16 * 4,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: d_m1.as_ptr().cast(),
                sys_mem_pitch: 8 * 4,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: d_m2.as_ptr().cast(),
                sys_mem_pitch: 4 * 4,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: d_m0.as_ptr().cast(),
                sys_mem_pitch: 16 * 4,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: d_m1.as_ptr().cast(),
                sys_mem_pitch: 8 * 4,
                sys_mem_slice_pitch: 0,
            },
            D3d11SubresourceData {
                p_sys_mem: d_m2.as_ptr().cast(),
                sys_mem_pitch: 4 * 4,
                sys_mem_slice_pitch: 0,
            },
        ];

        let src_desc = D3d11Texture2dDesc {
            width: W,
            height: H,
            mip_levels: MIPS,
            array_size: SLICES,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let dst_desc = D3d11Texture2dDesc {
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_READ,
            ..src_desc
        };
        let mut src_tex: *mut D3d11ComObject = ptr::null_mut();
        let mut dst_tex: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(
            create_tex(dev, &src_desc, src_inits.as_ptr(), &mut src_tex),
            S_OK
        );
        assert_eq!(
            create_tex(dev, &dst_desc, dst_inits.as_ptr(), &mut dst_tex),
            S_OK
        );

        // Copy sub-box [4..8, 2..6] from subresource 0 -> dst subresource 0 at (10, 8).
        let box0 = D3d11Box {
            left: 4,
            top: 2,
            front: 0,
            right: 8,
            bottom: 6,
            back: 1,
        };
        copy_sub(ctx, dst_tex, 0, 10, 8, 0, src_tex, 0, &box0);

        // Copy sub-box [0..4, 0..3] from subresource 4 (slice 1, mip 1) -> dst subresource 4 at (2, 3).
        let box4 = D3d11Box {
            left: 0,
            top: 0,
            front: 0,
            right: 4,
            bottom: 3,
            back: 1,
        };
        copy_sub(ctx, dst_tex, 4, 2, 3, 0, src_tex, 4, &box4);

        // Empty box must be a safe no-op.
        let empty = D3d11Box {
            left: 2,
            top: 2,
            front: 0,
            right: 2,
            bottom: 4,
            back: 1,
        };
        copy_sub(ctx, dst_tex, 0, 0, 0, 0, src_tex, 0, &empty);

        let mut m0 = D3d11MappedSubresource {
            p_data: ptr::null_mut(),
            row_pitch: 0,
            depth_pitch: 0,
        };
        assert_eq!(map(ctx, dst_tex, 0, D3D11_MAP_READ, 0, &mut m0), S_OK);
        let p0 = |x: usize, y: usize| -> [u8; 4] {
            let ptr = m0
                .p_data
                .cast::<u8>()
                .add(y * m0.row_pitch as usize + x * 4);
            [*ptr, *ptr.add(1), *ptr.add(2), *ptr.add(3)]
        };
        assert_eq!(
            p0(0, 0),
            [16, 16, 16, 255],
            "untouched dst pixel must survive partial copy"
        );
        assert_eq!(
            p0(14, 12),
            [16, 16, 16, 255],
            "outside copied rect must stay gray"
        );
        for dy in 0..4usize {
            for dx in 0..4usize {
                let expected = [((dx + 4) * 20) as u8, ((dy + 2) * 30) as u8, 200, 255];
                assert_eq!(
                    p0(10 + dx, 8 + dy),
                    expected,
                    "sub-box pixel mismatch at ({dx}, {dy})"
                );
            }
        }
        unmap(ctx, dst_tex, 0);

        let mut m4 = D3d11MappedSubresource {
            p_data: ptr::null_mut(),
            row_pitch: 0,
            depth_pitch: 0,
        };
        assert_eq!(map(ctx, dst_tex, 4, D3D11_MAP_READ, 0, &mut m4), S_OK);
        let p4 = |x: usize, y: usize| -> [u8; 4] {
            let ptr = m4
                .p_data
                .cast::<u8>()
                .add(y * m4.row_pitch as usize + x * 4);
            [*ptr, *ptr.add(1), *ptr.add(2), *ptr.add(3)]
        };
        assert_eq!(
            p4(0, 0),
            [16, 16, 16, 255],
            "untouched slice1/mip1 pixel must stay gray"
        );
        assert_eq!(
            p4(3, 4),
            [0, 255, 255, 255],
            "slice1/mip1 copied pixel must be cyan"
        );
        assert_eq!(
            p4(5, 5),
            [0, 255, 255, 255],
            "slice1/mip1 copied corner must be cyan"
        );
        assert_eq!(
            p4(6, 5),
            [16, 16, 16, 255],
            "slice1/mip1 outside copied rect must stay gray"
        );
        unmap(ctx, dst_tex, 4);

        for obj in [dst_tex, src_tex, ctx, dev] {
            let rel: abi::Rel = vslot(obj, 2);
            rel(obj);
        }
    }
}

#[test]
fn d3d11_lavapipe_dynamic_stencil_ref_and_blend_factor() {
    let Some(_bridge) = try_new_live_bridge("entry323-d3d11-dynamic-om-e2e") else {
        return;
    };
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Vert {
        pos: [f32; 4],
        col: [f32; 4],
    }
    let quad = |x0: f32, x1: f32, c: [f32; 4]| -> [Vert; 6] {
        [
            Vert {
                pos: [x0, 1.0, 0.0, 1.0],
                col: c,
            },
            Vert {
                pos: [x1, 1.0, 0.0, 1.0],
                col: c,
            },
            Vert {
                pos: [x1, -1.0, 0.0, 1.0],
                col: c,
            },
            Vert {
                pos: [x0, 1.0, 0.0, 1.0],
                col: c,
            },
            Vert {
                pos: [x1, -1.0, 0.0, 1.0],
                col: c,
            },
            Vert {
                pos: [x0, -1.0, 0.0, 1.0],
                col: c,
            },
        ]
    };
    let vs_hlsl = r#"
struct VSIn { float4 pos : POSITION; float4 col : COLOR; };
struct VSOut { float4 pos : SV_Position; float4 col : COLOR; };
VSOut main(VSIn v) { VSOut o; o.pos = v.pos; o.col = v.col; return o; }
"#;
    let ps_hlsl = r#"
struct PSIn { float4 pos : SV_Position; float4 col : COLOR; };
float4 main(PSIn i) : SV_Target { return i.col; }
"#;
    let vs_dxbc = compile_hlsl_to_dxbc(
        vs_hlsl,
        &HlslCompileOptions {
            source_name: "om_vs.hlsl",
            entry_point: "main",
            target: "vs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile VS");
    let ps_dxbc = compile_hlsl_to_dxbc(
        ps_hlsl,
        &HlslCompileOptions {
            source_name: "om_ps.hlsl",
            entry_point: "main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile PS");

    unsafe {
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut ctx_raw: *mut c_void = ptr::null_mut();
        let mut fl = 0u32;
        assert_eq!(
            hle_d3d11_create_device(
                ptr::null_mut(),
                D3D_DRIVER_TYPE_HARDWARE,
                ptr::null_mut(),
                0,
                ptr::null(),
                0,
                7,
                &mut dev_raw,
                &mut fl,
                &mut ctx_raw,
            ),
            S_OK
        );
        let dev = dev_raw.cast::<D3d11ComObject>();
        let ctx = ctx_raw.cast::<D3d11ComObject>();

        let create_vs: abi::CreateShader = vslot(dev, 12);
        let create_ps: abi::CreateShader = vslot(dev, 15);
        let create_il: abi::CreateIl = vslot(dev, 11);
        let create_rs: abi::CreateRs = vslot(dev, 22);
        let create_buf: abi::CreateBuffer = vslot(dev, 3);
        let create_t2d: abi::CreateTex2d = vslot(dev, 5);
        let create_rtv: abi::CreateRtv = vslot(dev, 9);
        #[cfg(target_arch = "x86_64")]
        let create_dsv: unsafe extern "win64" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            *const c_void,
            *mut *mut D3d11ComObject,
        ) -> i32 = vslot(dev, 10);
        #[cfg(not(target_arch = "x86_64"))]
        let create_dsv: unsafe extern "system" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            *const c_void,
            *mut *mut D3d11ComObject,
        ) -> i32 = vslot(dev, 10);
        #[cfg(target_arch = "x86_64")]
        let create_blend: unsafe extern "win64" fn(
            *mut D3d11ComObject,
            *const D3d11BlendDesc,
            *mut *mut D3d11ComObject,
        ) -> i32 = vslot(dev, 20);
        #[cfg(not(target_arch = "x86_64"))]
        let create_blend: unsafe extern "system" fn(
            *mut D3d11ComObject,
            *const D3d11BlendDesc,
            *mut *mut D3d11ComObject,
        ) -> i32 = vslot(dev, 20);
        #[cfg(target_arch = "x86_64")]
        let create_ds: unsafe extern "win64" fn(
            *mut D3d11ComObject,
            *const D3d11DepthStencilDesc,
            *mut *mut D3d11ComObject,
        ) -> i32 = vslot(dev, 21);
        #[cfg(not(target_arch = "x86_64"))]
        let create_ds: unsafe extern "system" fn(
            *mut D3d11ComObject,
            *const D3d11DepthStencilDesc,
            *mut *mut D3d11ComObject,
        ) -> i32 = vslot(dev, 21);

        let mut vs: *mut D3d11ComObject = ptr::null_mut();
        let mut ps: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(
            create_vs(
                dev,
                vs_dxbc.as_ptr().cast(),
                vs_dxbc.len(),
                ptr::null_mut(),
                &mut vs
            ),
            S_OK
        );
        assert_eq!(
            create_ps(
                dev,
                ps_dxbc.as_ptr().cast(),
                ps_dxbc.len(),
                ptr::null_mut(),
                &mut ps
            ),
            S_OK
        );

        let elems = [
            D3d11InputElementDesc {
                semantic_name: c"POSITION".as_ptr().cast(),
                semantic_index: 0,
                format: 2,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d11InputElementDesc {
                semantic_name: c"COLOR".as_ptr().cast(),
                semantic_index: 0,
                format: 2,
                input_slot: 0,
                aligned_byte_offset: D3D11_APPEND_ALIGNED_ELEMENT,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ];
        let mut il: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(
            create_il(
                dev,
                elems.as_ptr(),
                2,
                vs_dxbc.as_ptr().cast(),
                vs_dxbc.len(),
                &mut il
            ),
            S_OK
        );
        let rs_desc = D3d11RasterizerDesc {
            cull_mode: 1,
            ..D3d11RasterizerDesc::default()
        };
        let mut rs: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_rs(dev, &rs_desc, &mut rs), S_OK);

        let mk_vb = |verts: &[Vert; 6]| -> *mut D3d11ComObject {
            let desc = D3d11BufferDesc {
                byte_width: std::mem::size_of_val(verts) as u32,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_VERTEX_BUFFER,
                cpu_access_flags: 0,
                misc_flags: 0,
                structure_byte_stride: std::mem::size_of::<Vert>() as u32,
            };
            let init = D3d11SubresourceData {
                p_sys_mem: verts.as_ptr().cast(),
                sys_mem_pitch: desc.byte_width,
                sys_mem_slice_pitch: 0,
            };
            let mut b: *mut D3d11ComObject = ptr::null_mut();
            assert_eq!(create_buf(dev, &desc, &init, &mut b), S_OK);
            b
        };
        let vb_left = mk_vb(&quad(-1.0, 0.0, [1.0, 1.0, 1.0, 1.0]));
        let vb_green = mk_vb(&quad(-1.0, 1.0, [0.0, 1.0, 0.0, 1.0]));
        let vb_red = mk_vb(&quad(-1.0, 1.0, [1.0, 0.0, 0.0, 1.0]));
        let vb_blue = mk_vb(&quad(-1.0, 1.0, [0.0, 0.0, 1.0, 1.0]));
        let vb_white = mk_vb(&quad(-1.0, 1.0, [1.0, 1.0, 1.0, 1.0]));

        const W: u32 = 32;
        const H: u32 = 32;
        let rt_desc = D3d11Texture2dDesc {
            width: W,
            height: H,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D11_USAGE_DEFAULT,
            bind_flags: D3D11_BIND_RENDER_TARGET,
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let ds_desc_tex = D3d11Texture2dDesc {
            format: 45, // DXGI_FORMAT_D24_UNORM_S8_UINT
            bind_flags: D3D11_BIND_DEPTH_STENCIL,
            ..rt_desc
        };
        let stg_desc = D3d11Texture2dDesc {
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_READ,
            ..rt_desc
        };
        let mut rt_tex: *mut D3d11ComObject = ptr::null_mut();
        let mut ds_tex: *mut D3d11ComObject = ptr::null_mut();
        let mut stg_tex: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_t2d(dev, &rt_desc, ptr::null(), &mut rt_tex), S_OK);
        assert_eq!(
            create_t2d(dev, &ds_desc_tex, ptr::null(), &mut ds_tex),
            S_OK
        );
        assert_eq!(create_t2d(dev, &stg_desc, ptr::null(), &mut stg_tex), S_OK);
        let mut rtv: *mut D3d11ComObject = ptr::null_mut();
        let mut dsv: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_rtv(dev, rt_tex, ptr::null(), &mut rtv), S_OK);
        assert_eq!(create_dsv(dev, ds_tex, ptr::null(), &mut dsv), S_OK);

        // Stencil states: replace, equal, not_equal.
        let op_replace = D3d11DepthStencilOpDesc {
            stencil_fail_op: 1,
            stencil_depth_fail_op: 1,
            stencil_pass_op: 3, // REPLACE
            stencil_func: 8,    // ALWAYS
        };
        let op_equal = D3d11DepthStencilOpDesc {
            stencil_fail_op: 1,
            stencil_depth_fail_op: 1,
            stencil_pass_op: 1, // KEEP
            stencil_func: 3,    // EQUAL
        };
        let op_not_equal = D3d11DepthStencilOpDesc {
            stencil_fail_op: 1,
            stencil_depth_fail_op: 1,
            stencil_pass_op: 1, // KEEP
            stencil_func: 6,    // NOT_EQUAL
        };
        let mk_ds = |op: D3d11DepthStencilOpDesc| -> *mut D3d11ComObject {
            let d = D3d11DepthStencilDesc {
                depth_enable: 0,
                depth_write_mask: 0,
                depth_func: 8,
                stencil_enable: 1,
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0xFF,
                front_face: op,
                back_face: op,
            };
            let mut o: *mut D3d11ComObject = ptr::null_mut();
            assert_eq!(create_ds(dev, &d, &mut o), S_OK);
            o
        };
        let ds_write = mk_ds(op_replace);
        let ds_eq = mk_ds(op_equal);
        let ds_neq = mk_ds(op_not_equal);

        // Blend states: no color write (for stencil mask pass) and dynamic BLEND_FACTOR blend.
        let mut bl_nowrite_desc = D3d11BlendDesc::default();
        bl_nowrite_desc.render_target[0] = D3d11RenderTargetBlendDesc {
            render_target_write_mask: 0,
            ..D3d11RenderTargetBlendDesc::default()
        };
        let mut bl_factor_desc = D3d11BlendDesc::default();
        bl_factor_desc.render_target[0] = D3d11RenderTargetBlendDesc {
            blend_enable: 1,
            src_blend: 14,       // D3D11_BLEND_BLEND_FACTOR
            dest_blend: 15,      // D3D11_BLEND_INV_BLEND_FACTOR
            blend_op: 1,         // ADD
            src_blend_alpha: 2,  // ONE
            dest_blend_alpha: 1, // ZERO
            blend_op_alpha: 1,
            render_target_write_mask: 0x0F,
        };
        let mut bl_nowrite: *mut D3d11ComObject = ptr::null_mut();
        let mut bl_factor: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_blend(dev, &bl_nowrite_desc, &mut bl_nowrite), S_OK);
        assert_eq!(create_blend(dev, &bl_factor_desc, &mut bl_factor), S_OK);

        let clear_rtv: abi::ClearRtv = vslot(ctx, 50);
        #[cfg(target_arch = "x86_64")]
        let clear_dsv: unsafe extern "win64" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            u32,
            f32,
            u8,
        ) = vslot(ctx, 53);
        #[cfg(not(target_arch = "x86_64"))]
        let clear_dsv: unsafe extern "system" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            u32,
            f32,
            u8,
        ) = vslot(ctx, 53);
        let om_set_rt: abi::OmSetRt = vslot(ctx, 33);
        #[cfg(target_arch = "x86_64")]
        let om_set_blend: unsafe extern "win64" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            *const f32,
            u32,
        ) = vslot(ctx, 35);
        #[cfg(not(target_arch = "x86_64"))]
        let om_set_blend: unsafe extern "system" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            *const f32,
            u32,
        ) = vslot(ctx, 35);
        #[cfg(target_arch = "x86_64")]
        let om_set_ds: unsafe extern "win64" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            u32,
        ) = vslot(ctx, 36);
        #[cfg(not(target_arch = "x86_64"))]
        let om_set_ds: unsafe extern "system" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            u32,
        ) = vslot(ctx, 36);
        let rs_set_vp: abi::RsSetVp = vslot(ctx, 44);
        let rs_set_st: abi::RsSetSt = vslot(ctx, 43);
        let ia_set_il: abi::IaSetIl = vslot(ctx, 17);
        let ia_set_vb: abi::IaSetVb = vslot(ctx, 18);
        let ia_set_top: abi::IaSetTop = vslot(ctx, 24);
        let vs_set: abi::SetShader = vslot(ctx, 11);
        let ps_set: abi::SetShader = vslot(ctx, 9);
        let draw: abi::Draw = vslot(ctx, 13);
        let copy_res: abi::CopyResource = vslot(ctx, 47);
        let map: abi::Map = vslot(ctx, 14);
        let unmap: abi::Unmap = vslot(ctx, 15);

        let vp = D3d11Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let stride = std::mem::size_of::<Vert>() as u32;
        let offset = 0u32;

        // 1) Dynamic StencilRef masking test.
        clear_rtv(ctx, rtv, [0.0f32, 0.0, 0.0, 1.0].as_ptr());
        clear_dsv(ctx, dsv, D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0, 0);
        om_set_rt(ctx, 1, [rtv].as_ptr(), dsv);
        rs_set_vp(ctx, 1, &vp);
        rs_set_st(ctx, rs);
        ia_set_il(ctx, il);
        ia_set_top(ctx, 4);
        vs_set(ctx, vs, ptr::null(), 0);
        ps_set(ctx, ps, ptr::null(), 0);

        // Write stencil = 7 on left half only (color writes disabled).
        om_set_blend(ctx, bl_nowrite, ptr::null(), u32::MAX);
        om_set_ds(ctx, ds_write, 7);
        ia_set_vb(ctx, 0, 1, [vb_left].as_ptr(), &stride, &offset);
        draw(ctx, 6, 0);

        // Enable color writes; draw green where stencil == 7 (left half).
        om_set_blend(ctx, ptr::null_mut(), ptr::null(), u32::MAX);
        om_set_ds(ctx, ds_eq, 7);
        ia_set_vb(ctx, 0, 1, [vb_green].as_ptr(), &stride, &offset);
        draw(ctx, 6, 0);

        // Same DS state object, dynamic StencilRef changed to 5: red must NOT pass anywhere!
        om_set_ds(ctx, ds_eq, 5);
        ia_set_vb(ctx, 0, 1, [vb_red].as_ptr(), &stride, &offset);
        draw(ctx, 6, 0);

        // Draw blue where stencil != 7 (right half).
        om_set_ds(ctx, ds_neq, 7);
        ia_set_vb(ctx, 0, 1, [vb_blue].as_ptr(), &stride, &offset);
        draw(ctx, 6, 0);

        copy_res(ctx, stg_tex, rt_tex);
        let mut m = D3d11MappedSubresource {
            p_data: ptr::null_mut(),
            row_pitch: 0,
            depth_pitch: 0,
        };
        assert_eq!(map(ctx, stg_tex, 0, D3D11_MAP_READ, 0, &mut m), S_OK);
        let px = |mapped: &D3d11MappedSubresource, x: usize, y: usize| -> [u8; 4] {
            let p = mapped
                .p_data
                .cast::<u8>()
                .add(y * mapped.row_pitch as usize + x * 4);
            [*p, *p.add(1), *p.add(2), *p.add(3)]
        };
        assert_eq!(
            px(&m, 8, 16),
            [0, 255, 0, 255],
            "left half must pass StencilRef=7 (green)"
        );
        assert_eq!(
            px(&m, 24, 16),
            [0, 0, 255, 255],
            "right half must fail StencilRef=7 (blue)"
        );
        unmap(ctx, stg_tex, 0);

        // 2) Dynamic BlendFactor test (same BlendState object, two different BlendFactor values).
        clear_rtv(ctx, rtv, [0.0f32, 0.0, 0.0, 1.0].as_ptr());
        om_set_rt(ctx, 1, [rtv].as_ptr(), ptr::null_mut());
        om_set_ds(ctx, ptr::null_mut(), 0);
        let bf1 = [0.25f32, 0.50, 0.75, 1.0];
        om_set_blend(ctx, bl_factor, bf1.as_ptr(), u32::MAX);
        ia_set_vb(ctx, 0, 1, [vb_white].as_ptr(), &stride, &offset);
        draw(ctx, 6, 0);

        copy_res(ctx, stg_tex, rt_tex);
        assert_eq!(map(ctx, stg_tex, 0, D3D11_MAP_READ, 0, &mut m), S_OK);
        let p1 = px(&m, 16, 16);
        unmap(ctx, stg_tex, 0);
        for (c, exp) in [64i32, 128, 191, 255].into_iter().enumerate() {
            assert!(
                (p1[c] as i32 - exp).abs() <= 2,
                "first dynamic BlendFactor mismatch: got {p1:?}, expected ~[64, 128, 191, 255]"
            );
        }

        let bf2 = [0.80f32, 0.20, 0.40, 1.0];
        om_set_blend(ctx, bl_factor, bf2.as_ptr(), u32::MAX);
        draw(ctx, 6, 0);

        copy_res(ctx, stg_tex, rt_tex);
        assert_eq!(map(ctx, stg_tex, 0, D3D11_MAP_READ, 0, &mut m), S_OK);
        let p2 = px(&m, 16, 16);
        unmap(ctx, stg_tex, 0);
        for (c, exp) in [217i32, 153, 217, 255].into_iter().enumerate() {
            assert!(
                (p2[c] as i32 - exp).abs() <= 2,
                "second dynamic BlendFactor mismatch: got {p2:?}, expected ~[217, 153, 217, 255]"
            );
        }

        for obj in [
            bl_factor, bl_nowrite, ds_neq, ds_eq, ds_write, dsv, rtv, stg_tex, ds_tex, rt_tex,
            vb_white, vb_blue, vb_red, vb_green, vb_left, rs, il, ps, vs, ctx, dev,
        ] {
            let rel: abi::Rel = vslot(obj, 2);
            rel(obj);
        }
    }
}

#[test]
fn d3d11_lavapipe_backbuffer0_present_resolve_and_structured_srv() {
    let Some(bridge) = try_new_live_bridge("entry289-d3d11-gpui-e2e") else {
        return;
    };
    let sc_desc = DxgiSwapChainDesc {
        buffer_desc: DxgiModeDesc {
            width: 64,
            height: 64,
            refresh_rate_num: 60,
            refresh_rate_den: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            scanline_ordering: 0,
            scaling: 0,
        },
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        buffer_usage: 0x20,
        buffer_count: 2,
        output_window: 0,
        windowed: 1,
        swap_effect: 4, // DXGI_SWAP_EFFECT_FLIP_DISCARD
        flags: 0,
    };

    unsafe {
        let mut sc_raw: *mut c_void = ptr::null_mut();
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut ctx_raw: *mut c_void = ptr::null_mut();
        let mut fl = 0u32;
        assert_eq!(
            hle_d3d11_create_device_and_swap_chain(
                ptr::null_mut(),
                D3D_DRIVER_TYPE_HARDWARE,
                ptr::null_mut(),
                0,
                ptr::null(),
                0,
                7,
                &sc_desc,
                &mut sc_raw,
                &mut dev_raw,
                &mut fl,
                &mut ctx_raw,
            ),
            S_OK
        );
        let sc = sc_raw.cast::<GuestComObject>();
        let dev = dev_raw.cast::<D3d11ComObject>();
        let ctx = ctx_raw.cast::<D3d11ComObject>();

        let get_buffer: abi::GetBuffer = vslot12(sc, 9);
        let present: abi::Present = vslot12(sc, 8);
        let create_buf: abi::CreateBuffer = vslot(dev, 3);
        let create_tex: abi::CreateTex2d = vslot(dev, 5);
        #[repr(C)]
        struct TestSrvDesc {
            format: u32,
            view_dimension: u32,
            data: [u32; 4],
        }
        #[cfg(target_arch = "x86_64")]
        let create_srv: unsafe extern "win64" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            *const TestSrvDesc,
            *mut *mut D3d11ComObject,
        ) -> i32 = vslot(dev, 7);
        #[cfg(not(target_arch = "x86_64"))]
        let create_srv: unsafe extern "C" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            *const TestSrvDesc,
            *mut *mut D3d11ComObject,
        ) -> i32 = vslot(dev, 7);
        let create_rtv: abi::CreateRtv = vslot(dev, 9);
        let clear_rtv: abi::ClearRtv = vslot(ctx, 50);
        let map: abi::Map = vslot(ctx, 14);
        let unmap: abi::Unmap = vslot(ctx, 15);
        let copy_res: abi::CopyResource = vslot(ctx, 47);
        #[cfg(target_arch = "x86_64")]
        let resolve_sub: unsafe extern "win64" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            u32,
            *mut D3d11ComObject,
            u32,
            u32,
        ) = vslot(ctx, 57);
        #[cfg(not(target_arch = "x86_64"))]
        let resolve_sub: unsafe extern "C" fn(
            *mut D3d11ComObject,
            *mut D3d11ComObject,
            u32,
            *mut D3d11ComObject,
            u32,
            u32,
        ) = vslot(ctx, 57);

        let mut bb_tex: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(get_buffer(sc, 0, &IID_ID3D11_TEXTURE2D, &mut bb_tex), S_OK);
        let mut bb_rtv: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_rtv(dev, bb_tex, ptr::null(), &mut bb_rtv), S_OK);

        // Verify D3D11 backbuffer-0 flip-model Present returns rendered pixels on BOTH even and odd frames.
        let teal = [0.0f32, 0.5, 0.75, 1.0];
        for frame in 1..=3 {
            clear_rtv(ctx, bb_rtv, teal.as_ptr());
            bridge.set_capture_next_present(true);
            assert_eq!(present(sc, 0, 0), S_OK);
            let (rgba, w, h) = bridge
                .take_last_present_rgba8()
                .unwrap_or_else(|| panic!("expected capture on frame {frame}"));
            assert_eq!((w, h), (64, 64));
            let px = &rgba[0..4];
            assert!(
                px[1] >= 120 && px[2] >= 180 && px[3] >= 250,
                "frame {frame} presented uninitialized backbuffer pixel: {px:?}"
            );
        }

        // Verify structured buffer creation + SRV + Map(WRITE_DISCARD) round-trip.
        const D3D11_BIND_SRV: u32 = 0x08;
        let sb_desc = D3d11BufferDesc {
            byte_width: 256,
            usage: D3D11_USAGE_DYNAMIC,
            bind_flags: D3D11_BIND_SRV,
            cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
            misc_flags: 0x40, // D3D11_RESOURCE_MISC_BUFFER_STRUCTURED
            structure_byte_stride: 64,
        };
        let mut sb: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_buf(dev, &sb_desc, ptr::null(), &mut sb), S_OK);
        let srv_desc = TestSrvDesc {
            format: 0,
            view_dimension: 1, // D3D11_SRV_DIMENSION_BUFFER
            data: [0, 4, 0, 0],
        };
        let mut srv: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_srv(dev, sb, &srv_desc, &mut srv), S_OK);
        let mut mapped = D3d11MappedSubresource {
            p_data: ptr::null_mut(),
            row_pitch: 0,
            depth_pitch: 0,
        };
        assert_eq!(
            map(ctx, sb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mut mapped),
            S_OK
        );
        let payload = [0xCAFE_BABEu32; 64];
        ptr::copy_nonoverlapping(
            payload.as_ptr().cast::<u8>(),
            mapped.p_data.cast::<u8>(),
            256,
        );
        unmap(ctx, sb, 0);

        let stg_desc = D3d11BufferDesc {
            byte_width: 256,
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_READ,
            misc_flags: 0,
            structure_byte_stride: 0,
        };
        let mut stg: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_buf(dev, &stg_desc, ptr::null(), &mut stg), S_OK);
        copy_res(ctx, stg, sb);
        assert_eq!(map(ctx, stg, 0, D3D11_MAP_READ, 0, &mut mapped), S_OK);
        let mut readback = [0u32; 64];
        ptr::copy_nonoverlapping(
            mapped.p_data.cast::<u8>(),
            readback.as_mut_ptr().cast::<u8>(),
            256,
        );
        unmap(ctx, stg, 0);
        assert_eq!(readback, payload);

        // Verify ResolveSubresource (slot 57): 1x->1x copies pixels; 4x->1x resolves MSAA render target pixels.
        let mk_tex = |samples: u32, bind: u32| {
            let td = D3d11Texture2dDesc {
                width: 16,
                height: 16,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc {
                    count: samples,
                    quality: 0,
                },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: bind,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let mut t: *mut D3d11ComObject = ptr::null_mut();
            assert_eq!(create_tex(dev, &td, ptr::null(), &mut t), S_OK);
            t
        };
        let src_1x = mk_tex(1, D3D11_BIND_RENDER_TARGET);
        let dst_1x = mk_tex(1, D3D11_BIND_RENDER_TARGET | D3D11_BIND_SRV);
        let src_4x = mk_tex(4, D3D11_BIND_RENDER_TARGET);
        let stg_tex = {
            let td = D3d11Texture2dDesc {
                width: 16,
                height: 16,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D11_USAGE_STAGING,
                bind_flags: 0,
                cpu_access_flags: D3D11_CPU_ACCESS_READ,
                misc_flags: 0,
            };
            let mut t: *mut D3d11ComObject = ptr::null_mut();
            assert_eq!(create_tex(dev, &td, ptr::null(), &mut t), S_OK);
            t
        };
        let mut src_1x_rtv: *mut D3d11ComObject = ptr::null_mut();
        let mut src_4x_rtv: *mut D3d11ComObject = ptr::null_mut();
        assert_eq!(create_rtv(dev, src_1x, ptr::null(), &mut src_1x_rtv), S_OK);
        assert_eq!(create_rtv(dev, src_4x, ptr::null(), &mut src_4x_rtv), S_OK);
        clear_rtv(ctx, src_1x_rtv, [1.0, 0.25, 0.0, 1.0].as_ptr());
        resolve_sub(ctx, dst_1x, 0, src_1x, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
        copy_res(ctx, stg_tex, dst_1x);
        assert_eq!(map(ctx, stg_tex, 0, D3D11_MAP_READ, 0, &mut mapped), S_OK);
        let px_1x = std::slice::from_raw_parts(mapped.p_data.cast::<u8>(), 4);
        assert!(
            px_1x[0] >= 250 && px_1x[1] >= 55 && px_1x[1] <= 75 && px_1x[2] <= 5 && px_1x[3] >= 250,
            "1x->1x ResolveSubresource mismatch: {px_1x:?}"
        );
        unmap(ctx, stg_tex, 0);

        clear_rtv(ctx, src_4x_rtv, [0.0, 0.75, 0.25, 1.0].as_ptr());
        resolve_sub(ctx, dst_1x, 0, src_4x, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
        copy_res(ctx, stg_tex, dst_1x);
        assert_eq!(map(ctx, stg_tex, 0, D3D11_MAP_READ, 0, &mut mapped), S_OK);
        let px_4x = std::slice::from_raw_parts(mapped.p_data.cast::<u8>(), 4);
        assert!(
            px_4x[0] <= 5 && px_4x[1] >= 180 && px_4x[2] >= 55 && px_4x[2] <= 75 && px_4x[3] >= 250,
            "4x->1x MSAA ResolveSubresource mismatch: {px_4x:?}"
        );
        unmap(ctx, stg_tex, 0);

        for obj in [
            src_4x_rtv, src_1x_rtv, stg_tex, src_4x, dst_1x, src_1x, stg, srv, sb, bb_rtv, bb_tex,
            ctx, dev,
        ] {
            let rel: abi::Rel = vslot(obj, 2);
            rel(obj);
        }
        let rel_sc: abi::Rel12 = vslot12(sc, 2);
        rel_sc(sc);
    }
}
