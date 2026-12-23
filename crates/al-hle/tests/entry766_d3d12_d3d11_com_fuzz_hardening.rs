//! Entry #766: M13 Security-Boundary Hardening & 3x 1,000-Case Deterministic Fuzz Harnesses
//! for Core D3D12 (`d3d12_com`), D3D11 (`d3d11_com`), and D3D11On12/Direct2D (`d3d11on12_d2d`)
//! COM Layers.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d3d11_com::{
    create_d3d11_device_with_bridge, hle_d3d11_create_device, live_d3d11_com_object_count,
    D3d11Box, D3d11BufferDesc, D3d11ComObject, D3d11InputElementDesc, D3d11MappedSubresource,
    D3d11Rect, D3d11SubresourceData, D3d11Texture2dDesc, D3d11Texture3dDesc,
    D3d11UnorderedAccessViewDesc, D3d11Viewport,
};
use al_hle::d3d11on12_d2d::{
    hle_d2d1_create_factory, hle_d3d11on12_create_device, hle_dwrite_create_factory,
    live_d3d11on12_com_object_count, D3d11D2dComObject, IID_ID2D1_FACTORY3, IID_ID3D11_DEVICE,
    IID_ID3D11_ON_12_DEVICE, IID_ID3D11_RESOURCE, IID_IDWRITE_FACTORY, IID_IDXGI_DEVICE,
    IID_IDXGI_SURFACE,
};
use al_hle::d3d12_com::{
    D3D12ComBridge, D3d12Box, D3d12CommandQueueDesc, D3d12CommandSignatureDesc,
    D3d12DescriptorHeapDesc, D3d12GpuDescriptorHandle, D3d12GraphicsPipelineStateDesc,
    D3d12HeapProperties, D3d12IndexBufferView, D3d12PipelineStateStreamDesc,
    D3d12PlacedSubresourceFootprint, D3d12Range, D3d12Rect, D3d12ResourceAllocationInfo,
    D3d12ResourceDesc, D3d12ResourceDesc1, D3d12TextureCopyDesc, D3d12TextureCopyLocation,
    D3d12TextureCopyLocationUnion, D3d12VertexBufferView, DxgiSampleDesc, GuestComObject, Guid,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_RENDER_TARGET, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8G8B8A8_UNORM,
    E_INVALIDARG, E_NOINTERFACE, E_POINTER, IID_ID3D12_COMMAND_ALLOCATOR, IID_ID3D12_COMMAND_QUEUE,
    IID_ID3D12_COMMAND_SIGNATURE, IID_ID3D12_DESCRIPTOR_HEAP, IID_ID3D12_GRAPHICS_COMMAND_LIST,
    IID_ID3D12_PIPELINE_LIBRARY, IID_ID3D12_PIPELINE_STATE, IID_ID3D12_RESOURCE,
    IID_ID3D12_ROOT_SIGNATURE, IID_IUNKNOWN, S_OK,
};
use al_hle::SimulatedRhiDevice;
use al_rhi::GraphicsDevice;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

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

    fn next_i32(&mut self) -> i32 {
        self.next_u32() as i32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

fn bogus_ptr<T>(seed: u64) -> *mut T {
    match seed % 6 {
        0 => ptr::null_mut(),
        1 => 0x10usize as *mut T,
        2 => 0x0000_0000_0000_FFFEusize as *mut T,
        3 => 0xDEAD_BEEF_DEAD_BEEFusize as *mut T,
        4 => 0x8000_0000_0000_0000usize as *mut T,
        _ => usize::MAX as *mut T,
    }
}

fn bogus_nonnull_ptr<T>(seed: u64) -> *mut T {
    bogus_ptr(1 + (seed % 5))
}

fn top_canonical_slice_ptr<T>() -> *mut T {
    0x0000_7FFF_FFFF_FFF8usize as *mut T
}

fn new_cpu_bridge(tag: &str) -> Arc<D3D12ComBridge> {
    let sim =
        SimulatedRhiDevice::vulkan_baseline("AnotherLayer Entry766 Sim", 4 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        tag,
        "AnotherLayer",
        "0.1.0",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    D3D12ComBridge::new(caps, budget, None, None, rec).expect("synthetic D3D12ComBridge")
}

unsafe fn vslot12<T: Copy>(obj: *mut GuestComObject, index: usize) -> T {
    let p = *(*obj).lp_vtbl.add(index);
    std::mem::transmute_copy(&p)
}

unsafe fn vslot11<T: Copy>(obj: *mut D3d11ComObject, index: usize) -> T {
    let p = *(*obj).lp_vtbl.add(index);
    std::mem::transmute_copy(&p)
}

unsafe fn vslot_on12<T: Copy>(obj: *mut D3d11D2dComObject, index: usize) -> T {
    let p = *(*obj).lp_vtbl.add(index);
    std::mem::transmute_copy(&p)
}

macro_rules! abi_fn {
    ($name:ident ( $($arg:ty),* $(,)? ) -> $ret:ty) => {
        #[cfg(target_arch = "x86_64")]
        type $name = unsafe extern "win64" fn($($arg),*) -> $ret;
        #[cfg(not(target_arch = "x86_64"))]
        type $name = unsafe extern "system" fn($($arg),*) -> $ret;
    };
    ($name:ident ( $($arg:ty),* $(,)? )) => {
        #[cfg(target_arch = "x86_64")]
        type $name = unsafe extern "win64" fn($($arg),*);
        #[cfg(not(target_arch = "x86_64"))]
        type $name = unsafe extern "system" fn($($arg),*);
    };
}

abi_fn!(AbiQi12(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32);
abi_fn!(AbiAddRef12(*mut GuestComObject) -> u32);
abi_fn!(AbiRel12(*mut GuestComObject) -> u32);
abi_fn!(
    AbiCreateQueue12(
        *mut GuestComObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(AbiCreateAlloc12(*mut GuestComObject, u32, *const Guid, *mut *mut GuestComObject) -> i32);
abi_fn!(
    AbiCreateGfxPso12(
        *mut GuestComObject,
        *const D3d12GraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(
    AbiCreateCmpPso12(
        *mut GuestComObject,
        *const c_void,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(
    AbiCreateCmdList12(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(
    AbiCreateDescHeap12(
        *mut GuestComObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(
    AbiCreateRootSig12(
        *mut GuestComObject,
        u32,
        *const u8,
        usize,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(
    AbiGetAllocInfo12(
        *mut GuestComObject,
        *mut D3d12ResourceAllocationInfo,
        u32,
        u32,
        *const D3d12ResourceDesc,
    ) -> *mut D3d12ResourceAllocationInfo
);
abi_fn!(
    AbiGetCustomHeap12(
        *mut GuestComObject,
        *mut D3d12HeapProperties,
        u32,
        u32,
    ) -> *mut D3d12HeapProperties
);
abi_fn!(
    AbiCreateCommitted12(
        *mut GuestComObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(
    AbiGetFootprints12(
        *mut GuestComObject,
        *const D3d12ResourceDesc,
        u32,
        u32,
        u64,
        *mut D3d12PlacedSubresourceFootprint,
        *mut u32,
        *mut u64,
        *mut u64,
    )
);
abi_fn!(
    AbiGetFootprints1_12(
        *mut GuestComObject,
        *const D3d12ResourceDesc1,
        u32,
        u32,
        u64,
        *mut D3d12PlacedSubresourceFootprint,
        *mut u32,
        *mut u64,
        *mut u64,
    )
);
abi_fn!(
    AbiCreateCmdSig12(
        *mut GuestComObject,
        *const D3d12CommandSignatureDesc,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(
    AbiCreatePipeLib12(
        *mut GuestComObject,
        *const c_void,
        usize,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(
    AbiCreateStreamPso12(
        *mut GuestComObject,
        *const D3d12PipelineStateStreamDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(AbiPsoGetCachedBlob12(*mut GuestComObject, *mut *mut GuestComObject) -> i32);
abi_fn!(
    AbiPlibLoadGfx12(
        *mut GuestComObject,
        *const u16,
        *const D3d12GraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(
    AbiPlibLoadCmp12(
        *mut GuestComObject,
        *const u16,
        *const c_void,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(
    AbiPlibLoadStream12(
        *mut GuestComObject,
        *const u16,
        *const D3d12PipelineStateStreamDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32
);
abi_fn!(
    AbiHeapGetGpu12(
        *mut GuestComObject,
        *mut D3d12GpuDescriptorHandle,
    ) -> *mut D3d12GpuDescriptorHandle
);
abi_fn!(AbiResMap12(*mut GuestComObject, u32, *const D3d12Range, *mut *mut c_void) -> i32);
abi_fn!(AbiResUnmap12(*mut GuestComObject, u32, *const D3d12Range));
abi_fn!(AbiResGetDesc12(*mut GuestComObject, *mut D3d12ResourceDesc) -> *mut D3d12ResourceDesc);
abi_fn!(
    AbiClCopyTex12(
        *mut GuestComObject,
        *const D3d12TextureCopyLocation,
        u32,
        u32,
        u32,
        *const D3d12TextureCopyLocation,
        *const D3d12Box,
    )
);
abi_fn!(AbiClSetIb12(*mut GuestComObject, *const D3d12IndexBufferView));
abi_fn!(AbiClSetVbs12(*mut GuestComObject, u32, u32, *const D3d12VertexBufferView));
abi_fn!(
    AbiClClearUav12(
        *mut GuestComObject,
        u64,
        u64,
        *mut GuestComObject,
        *const [u32; 4],
        u32,
        *const D3d12Rect,
    )
);
abi_fn!(AbiClCopyTexRegions12(*mut GuestComObject, u32, *const D3d12TextureCopyDesc));
abi_fn!(AbiClReset12(*mut GuestComObject, *mut GuestComObject, *mut GuestComObject) -> i32);
abi_fn!(AbiClClose12(*mut GuestComObject) -> i32);

abi_fn!(AbiQi11(*mut D3d11ComObject, *const Guid, *mut *mut c_void) -> i32);
abi_fn!(AbiAddRef11(*mut D3d11ComObject) -> u32);
abi_fn!(AbiRel11(*mut D3d11ComObject) -> u32);
abi_fn!(
    AbiCreateBuf11(
        *mut D3d11ComObject,
        *const D3d11BufferDesc,
        *const D3d11SubresourceData,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    AbiCreateTex2d11(
        *mut D3d11ComObject,
        *const D3d11Texture2dDesc,
        *const D3d11SubresourceData,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    AbiCreateTex3d11(
        *mut D3d11ComObject,
        *const D3d11Texture3dDesc,
        *const D3d11SubresourceData,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    AbiCreateUav11(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        *const D3d11UnorderedAccessViewDesc,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    AbiCreateIl11(
        *mut D3d11ComObject,
        *const D3d11InputElementDesc,
        u32,
        *const c_void,
        usize,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(AbiCreateDeferredCtx11(*mut D3d11ComObject, u32, *mut *mut c_void) -> i32);
abi_fn!(
    AbiCtxSetVbs11(
        *mut D3d11ComObject,
        u32,
        u32,
        *const *mut D3d11ComObject,
        *const u32,
        *const u32,
    )
);
abi_fn!(AbiCtxSetCbs11(*mut D3d11ComObject, u32, u32, *const *mut D3d11ComObject));
abi_fn!(AbiCtxSetSrvs11(*mut D3d11ComObject, u32, u32, *const *mut D3d11ComObject));
abi_fn!(AbiCtxSetRts11(*mut D3d11ComObject, u32, *const *mut D3d11ComObject, *mut D3d11ComObject));
abi_fn!(AbiCtxSetBlend11(*mut D3d11ComObject, *mut D3d11ComObject, *const f32, u32));
abi_fn!(AbiCtxSetVps11(*mut D3d11ComObject, u32, *const D3d11Viewport));
abi_fn!(AbiCtxSetScissors11(*mut D3d11ComObject, u32, *const D3d11Rect));
abi_fn!(
    AbiCtxMap11(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        u32,
        u32,
        u32,
        *mut D3d11MappedSubresource,
    ) -> i32
);
abi_fn!(AbiCtxUnmap11(*mut D3d11ComObject, *mut D3d11ComObject, u32));
abi_fn!(
    AbiCtxUpdateSub11(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        u32,
        *const D3d11Box,
        *const c_void,
        u32,
        u32,
    )
);
abi_fn!(
    AbiCtxCopySub11(
        *mut D3d11ComObject,
        *mut D3d11ComObject,
        u32,
        u32,
        u32,
        u32,
        *mut D3d11ComObject,
        u32,
        *const D3d11Box,
    )
);
abi_fn!(AbiCtxClearUavUint11(*mut D3d11ComObject, *mut D3d11ComObject, *const u32));
abi_fn!(AbiCtxClearUavFloat11(*mut D3d11ComObject, *mut D3d11ComObject, *const f32));
abi_fn!(AbiCtxDraw11(*mut D3d11ComObject, u32, u32));
abi_fn!(AbiCtxDispatch11(*mut D3d11ComObject, u32, u32, u32));

abi_fn!(AbiQiOn12(*mut D3d11D2dComObject, *const Guid, *mut *mut c_void) -> i32);
abi_fn!(AbiAddRefOn12(*mut D3d11D2dComObject) -> u32);
abi_fn!(AbiRelOn12(*mut D3d11D2dComObject) -> u32);
abi_fn!(
    AbiWrapResOn12(
        *mut D3d11D2dComObject,
        *mut GuestComObject,
        *const [u32; 2],
        u32,
        u32,
        *const Guid,
        *mut *mut D3d11D2dComObject,
    ) -> i32
);
abi_fn!(AbiRelWrappedOn12(*mut D3d11D2dComObject, *const *mut D3d11D2dComObject, u32));
abi_fn!(AbiFlushOn12(*mut D3d11D2dComObject));
abi_fn!(
    AbiD2dCreateDev(
        *mut D3d11D2dComObject,
        *mut D3d11D2dComObject,
        *mut *mut D3d11D2dComObject,
    ) -> i32
);
abi_fn!(AbiD2dCreateDc(*mut D3d11D2dComObject, u32, *mut *mut D3d11D2dComObject) -> i32);
abi_fn!(
    AbiD2dCreateBrush(
        *mut D3d11D2dComObject,
        *const [f32; 4],
        *const c_void,
        *mut *mut D3d11D2dComObject,
    ) -> i32
);
abi_fn!(
    AbiD2dCreateBmp(
        *mut D3d11D2dComObject,
        *mut D3d11D2dComObject,
        *const c_void,
        *mut *mut D3d11D2dComObject,
    ) -> i32
);
abi_fn!(AbiD2dSetTarget(*mut D3d11D2dComObject, *mut D3d11D2dComObject));
abi_fn!(AbiD2dClear(*mut D3d11D2dComObject, *const [f32; 4]));
abi_fn!(
    AbiD2dDrawText(
        *mut D3d11D2dComObject,
        *const u16,
        u32,
        *mut D3d11D2dComObject,
        *const [f32; 4],
        *mut D3d11D2dComObject,
        u32,
        u32,
    )
);
abi_fn!(AbiD2dEndDraw(*mut D3d11D2dComObject, *mut u64, *mut u64) -> i32);
abi_fn!(
    AbiDwCreateTf(
        *mut D3d11D2dComObject,
        *const u16,
        *mut c_void,
        u32,
        u32,
        u32,
        f32,
        *const u16,
        *mut *mut D3d11D2dComObject,
    ) -> i32
);
abi_fn!(AbiDwSetAlign(*mut D3d11D2dComObject, u32) -> i32);

#[test]
fn entry766_d3d12_com_1000_case_com_blob_descriptor_fuzz_hardening() {
    let bridge = new_cpu_bridge("entry766-d3d12-com-fuzz");
    let bridge_other = new_cpu_bridge("entry766-d3d12-com-fuzz-other");
    let mut rng = SplitMix64(0xE766_D3D1_2000_0001);

    unsafe {
        let dev = bridge.create_d3d12_device();
        let dev_other = bridge_other.create_d3d12_device();
        let f_qi: AbiQi12 = vslot12(dev, 0);
        let f_ar: AbiAddRef12 = vslot12(dev, 1);
        let f_rel: AbiRel12 = vslot12(dev, 2);
        let f_alloc: AbiCreateAlloc12 = vslot12(dev, 9);
        let f_gfx_pso: AbiCreateGfxPso12 = vslot12(dev, 10);
        let f_cmp_pso: AbiCreateCmpPso12 = vslot12(dev, 11);
        let f_cl: AbiCreateCmdList12 = vslot12(dev, 12);
        let f_heap: AbiCreateDescHeap12 = vslot12(dev, 14);
        let f_rs: AbiCreateRootSig12 = vslot12(dev, 16);
        let f_alloc_info: AbiGetAllocInfo12 = vslot12(dev, 25);
        let f_custom_heap: AbiGetCustomHeap12 = vslot12(dev, 26);
        let f_res: AbiCreateCommitted12 = vslot12(dev, 27);
        let f_fp: AbiGetFootprints12 = vslot12(dev, 38);
        let f_cmd_sig: AbiCreateCmdSig12 = vslot12(dev, 41);
        let f_plib: AbiCreatePipeLib12 = vslot12(dev, 44);
        let f_stream_pso: AbiCreateStreamPso12 = vslot12(dev, 47);
        let f_fp1: AbiGetFootprints1_12 = vslot12(dev, 72);

        // --- Targeted Regressions ---

        // 1. Truncated PSO stream subobjects (previously OOB-read 8..16 bytes past stream end).
        for kind in [0u32, 1, 2, 5, 6, 19, 24, 25] {
            let trunc_buf = [kind, 0u32];
            let sdesc = D3d12PipelineStateStreamDesc {
                size_in_bytes: 8,
                p_pipeline_state_subobject_stream: trunc_buf.as_ptr() as u64,
            };
            let mut pso = ptr::null_mut();
            let hr = f_stream_pso(dev, &sdesc, &IID_ID3D12_PIPELINE_STATE, &mut pso);
            if hr == S_OK && !pso.is_null() {
                let f_get_blob: AbiPsoGetCachedBlob12 = vslot12(pso, 8);
                assert_eq!(f_get_blob(pso, bogus_nonnull_ptr(2)), E_INVALIDARG);
                assert_eq!(f_get_blob(pso, ptr::null_mut()), E_POINTER);
                f_rel(pso);
            }
        }
        assert_eq!(
            f_stream_pso(
                dev,
                bogus_nonnull_ptr(3),
                &IID_ID3D12_PIPELINE_STATE,
                bogus_nonnull_ptr(4)
            ),
            E_INVALIDARG
        );
        assert_eq!(
            f_gfx_pso(
                dev,
                bogus_nonnull_ptr(1),
                &IID_ID3D12_PIPELINE_STATE,
                bogus_nonnull_ptr(2)
            ),
            E_INVALIDARG
        );
        assert_eq!(
            f_cmp_pso(
                dev,
                bogus_nonnull_ptr(2),
                &IID_ID3D12_PIPELINE_STATE,
                bogus_nonnull_ptr(3)
            ),
            E_INVALIDARG
        );

        // 2. PipelineLibrary::LoadPipeline truncated stream + bogus pointers.
        let mut plib = ptr::null_mut();
        assert_eq!(
            f_plib(dev, ptr::null(), 0, &IID_ID3D12_PIPELINE_LIBRARY, &mut plib),
            S_OK
        );
        assert_eq!(
            f_plib(
                dev,
                ptr::null(),
                0,
                &IID_ID3D12_PIPELINE_LIBRARY,
                bogus_nonnull_ptr(2)
            ),
            E_INVALIDARG
        );
        let f_plib_gfx: AbiPlibLoadGfx12 = vslot12(plib, 9);
        let f_plib_cmp: AbiPlibLoadCmp12 = vslot12(plib, 10);
        let f_plib_stream: AbiPlibLoadStream12 = vslot12(plib, 13);
        let pso_name: Vec<u16> = "entry766_pso\0".encode_utf16().collect();
        let trunc_stream = [1u32, 0u32];
        let trunc_desc = D3d12PipelineStateStreamDesc {
            size_in_bytes: 8,
            p_pipeline_state_subobject_stream: trunc_stream.as_ptr() as u64,
        };
        let mut loaded_pso = ptr::null_mut();
        assert_ne!(
            f_plib_stream(
                plib,
                pso_name.as_ptr(),
                &trunc_desc,
                &IID_ID3D12_PIPELINE_STATE,
                &mut loaded_pso
            ),
            S_OK
        );
        assert_eq!(
            f_plib_gfx(
                plib,
                pso_name.as_ptr(),
                bogus_nonnull_ptr(1),
                &IID_ID3D12_PIPELINE_STATE,
                &mut loaded_pso
            ),
            E_INVALIDARG
        );
        assert_eq!(
            f_plib_cmp(
                plib,
                pso_name.as_ptr(),
                bogus_nonnull_ptr(2),
                &IID_ID3D12_PIPELINE_STATE,
                &mut loaded_pso
            ),
            E_INVALIDARG
        );
        f_rel(plib);

        // 3. Root signature serialization with bogus inner pointers (no dereference crash).
        let mut bad_rs_desc = [0u8; 32];
        bad_rs_desc[0..4].copy_from_slice(&4u32.to_le_bytes());
        bad_rs_desc[8..16].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
        bad_rs_desc[16..20].copy_from_slice(&2u32.to_le_bytes());
        bad_rs_desc[24..32].copy_from_slice(&0x10u64.to_le_bytes());
        let rs_blob = bridge.serialize_root_signature_from_desc(bad_rs_desc.as_ptr().cast(), 1);
        assert!(!rs_blob.is_null());
        f_rel(rs_blob);
        let rs_blob_null = bridge.serialize_root_signature_from_desc(bogus_nonnull_ptr(3), 2);
        f_rel(rs_blob_null);

        // 4. CreateCommandSignature with huge Constant num_values (previously panicked on u32 sum overflow).
        let mut arg_descs = [0u8; 32];
        arg_descs[0..4].copy_from_slice(&5u32.to_le_bytes()); // Constant
        arg_descs[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        arg_descs[16..20].copy_from_slice(&5u32.to_le_bytes()); // Constant
        arg_descs[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
        let cs_desc = D3d12CommandSignatureDesc {
            byte_stride: 16,
            num_argument_descs: 2,
            p_argument_descs: arg_descs.as_ptr() as u64,
            node_mask: 0,
        };
        let mut cmd_sig = ptr::null_mut();
        assert_eq!(
            f_cmd_sig(
                dev,
                &cs_desc,
                ptr::null_mut(),
                &IID_ID3D12_COMMAND_SIGNATURE,
                &mut cmd_sig
            ),
            S_OK
        );
        f_rel(cmd_sig);

        // 5. ClearUnorderedAccessView with overflowing D3d12Rect + bogus pointers + cross-bridge resource.
        let mut alloc = ptr::null_mut();
        assert_eq!(
            f_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc),
            S_OK
        );
        let mut cl = ptr::null_mut();
        assert_eq!(
            f_cl(
                dev,
                0,
                0,
                alloc,
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut cl
            ),
            S_OK
        );
        let hp = D3d12HeapProperties {
            kind: 1,
            ..Default::default()
        };
        let tex_desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ..Default::default()
        };
        let mut tex = ptr::null_mut();
        assert_eq!(
            f_res(
                dev,
                &hp,
                0,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut tex
            ),
            S_OK
        );
        let mut tex_other = ptr::null_mut();
        assert_eq!(
            f_res(
                dev_other,
                &hp,
                0,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut tex_other
            ),
            S_OK
        );

        let f_clear_uav: AbiClClearUav12 = vslot12(cl, 49);
        let f_set_ib: AbiClSetIb12 = vslot12(cl, 43);
        let f_set_vbs: AbiClSetVbs12 = vslot12(cl, 44);
        let f_copy_tex: AbiClCopyTex12 = vslot12(cl, 16);
        let f_copy_tex_regions: AbiClCopyTexRegions12 = vslot12(cl, 89);
        let f_cl_close: AbiClClose12 = vslot12(cl, 9);
        let f_cl_reset: AbiClReset12 = vslot12(cl, 10);

        let clear_vals = [1u32, 2, 3, 4];
        let overflow_rects = [
            D3d12Rect {
                left: -1,
                top: -1,
                right: i32::MAX,
                bottom: i32::MAX,
            },
            D3d12Rect {
                left: i32::MAX,
                top: i32::MAX,
                right: i32::MIN,
                bottom: i32::MIN,
            },
            D3d12Rect {
                left: 10,
                top: 10,
                right: 10,
                bottom: 10,
            },
        ];
        f_clear_uav(
            cl,
            0,
            0,
            tex,
            &clear_vals,
            overflow_rects.len() as u32,
            overflow_rects.as_ptr(),
        );
        f_clear_uav(
            cl,
            0,
            0,
            tex,
            bogus_nonnull_ptr(1),
            1,
            overflow_rects.as_ptr(),
        );
        f_clear_uav(cl, 0, 0, tex, &clear_vals, 8, bogus_nonnull_ptr(5));
        f_clear_uav(cl, 0, 0, tex_other, &clear_vals, 1, overflow_rects.as_ptr());

        // Bogus pointers to IASetIndexBuffer, CopyTextureRegion, CopyTextureRegions, GetCopyableFootprints, etc.
        f_set_ib(cl, bogus_nonnull_ptr(2));
        f_set_vbs(cl, 0, 16, top_canonical_slice_ptr());
        let loc = D3d12TextureCopyLocation {
            p_resource: tex,
            kind: 0,
            u: D3d12TextureCopyLocationUnion {
                subresource_index: 0,
            },
        };
        let inv_box = D3d12Box {
            left: 20,
            top: 20,
            front: 0,
            right: 10,
            bottom: 10,
            back: 1,
        };
        f_copy_tex(cl, &loc, 0, 0, 0, &loc, &inv_box);
        f_copy_tex(cl, &loc, 0, 0, 0, &loc, bogus_nonnull_ptr(3));
        f_copy_tex_regions(cl, 16, top_canonical_slice_ptr());

        f_fp(
            dev,
            &tex_desc,
            0,
            16,
            0,
            top_canonical_slice_ptr(),
            top_canonical_slice_ptr(),
            top_canonical_slice_ptr(),
            bogus_nonnull_ptr(4),
        );
        f_fp1(
            dev,
            bogus_nonnull_ptr(2),
            0,
            1,
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        let _ = f_alloc_info(dev, bogus_nonnull_ptr(1), 0, 4, top_canonical_slice_ptr());
        let _ = f_custom_heap(dev, bogus_nonnull_ptr(2), 0, 1);

        let f_res_desc: AbiResGetDesc12 = vslot12(tex, 10);
        let _ = f_res_desc(tex, bogus_nonnull_ptr(3));

        let heap_desc = D3d12DescriptorHeapDesc {
            kind: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 16,
            flags: 1,
            node_mask: 0,
        };
        let mut dheap = ptr::null_mut();
        assert_eq!(
            f_heap(dev, &heap_desc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut dheap),
            S_OK
        );
        let f_heap_gpu: AbiHeapGetGpu12 = vslot12(dheap, 10);
        let _ = f_heap_gpu(dheap, bogus_nonnull_ptr(4));
        f_rel(dheap);

        // --- 1,000-Case Deterministic SplitMix64 Fuzz Loop ---
        let mut blob_buf = [0u8; 256];
        let mut stream_buf = [0u8; 192];
        let mut rs_raw = [0u8; 32];
        for case in 0..1000u64 {
            match case % 8 {
                0 => {
                    // Mutated DXBC/RTS0/ALRS root signature blobs.
                    let len = rng.next_usize(blob_buf.len());
                    for b in &mut blob_buf[..len] {
                        *b = rng.next_u32() as u8;
                    }
                    if len >= 4 {
                        match case % 3 {
                            0 => blob_buf[0..4].copy_from_slice(b"DXBC"),
                            1 => blob_buf[0..4].copy_from_slice(b"ALRS"),
                            _ => {}
                        }
                    }
                    let mut rs = ptr::null_mut();
                    let hr = f_rs(
                        dev,
                        0,
                        blob_buf.as_ptr(),
                        len,
                        &IID_ID3D12_ROOT_SIGNATURE,
                        &mut rs,
                    );
                    if hr == S_OK && !rs.is_null() {
                        f_rel(rs);
                    }
                }
                1 => {
                    // Structured mutated PSO stream subobject blobs (including truncated tails & bogus nested pointers).
                    stream_buf.fill(0);
                    let kinds = [
                        0u32, 1, 2, 5, 6, 8, 10, 11, 12, 15, 16, 17, 19, 21, 24, 25, 26, 99,
                    ];
                    let kind = kinds[rng.next_usize(kinds.len())];
                    let len = 8 + rng.next_usize(stream_buf.len() - 8);
                    stream_buf[0..4].copy_from_slice(&kind.to_le_bytes());
                    if matches!(kind, 0 | 1 | 2 | 5 | 6 | 12 | 19 | 24 | 25) && len >= 16 {
                        let ptr_val = bogus_ptr::<u8>(rng.next_u64()) as u64;
                        stream_buf[8..16].copy_from_slice(&ptr_val.to_le_bytes());
                        if len >= 24 {
                            stream_buf[16..24]
                                .copy_from_slice(&(rng.next_u64() % 1024).to_le_bytes());
                        }
                    } else {
                        for chunk in stream_buf[4..len].chunks_exact_mut(4) {
                            chunk.copy_from_slice(&rng.next_u32().to_le_bytes());
                        }
                    }
                    let use_bogus_stream = case % 13 == 0;
                    let sdesc = D3d12PipelineStateStreamDesc {
                        size_in_bytes: if use_bogus_stream && case % 11 == 0 {
                            usize::MAX
                        } else {
                            len
                        },
                        p_pipeline_state_subobject_stream: if use_bogus_stream {
                            bogus_ptr::<u8>(case) as u64
                        } else {
                            stream_buf.as_ptr() as u64
                        },
                    };
                    let mut pso = ptr::null_mut();
                    let hr = f_stream_pso(dev, &sdesc, &IID_ID3D12_PIPELINE_STATE, &mut pso);
                    if hr == S_OK && !pso.is_null() {
                        f_rel(pso);
                    }
                }
                2 => {
                    // Structured mutated root signature desc pointers (bogus/null nested pointers).
                    rs_raw.fill(0);
                    rs_raw[0..4].copy_from_slice(&(rng.next_u32() % 128).to_le_bytes());
                    rs_raw[8..16]
                        .copy_from_slice(&(bogus_ptr::<u8>(rng.next_u64()) as u64).to_le_bytes());
                    rs_raw[16..20].copy_from_slice(&(rng.next_u32() % 128).to_le_bytes());
                    rs_raw[24..32]
                        .copy_from_slice(&(bogus_ptr::<u8>(rng.next_u64()) as u64).to_le_bytes());
                    let b = bridge.serialize_root_signature_from_desc(
                        if case % 5 == 0 {
                            bogus_ptr(case)
                        } else {
                            rs_raw.as_ptr().cast()
                        },
                        rng.next_u32() % 4,
                    );
                    f_rel(b);
                }
                3 => {
                    // Mutated resource descriptors + GetCopyableFootprints + Map/Unmap.
                    let dim = match rng.next_u32() % 5 {
                        0 => D3D12_RESOURCE_DIMENSION_BUFFER,
                        1 => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        2 => 4,
                        _ => rng.next_u32(),
                    };
                    let rdesc = D3d12ResourceDesc {
                        dimension: dim,
                        alignment: 0,
                        width: if case % 7 == 0 {
                            u64::MAX
                        } else {
                            (rng.next_u64() % 256).max(1)
                        },
                        height: (rng.next_u32() % 128).max(1),
                        depth_or_array_size: ((rng.next_u32() % 8) as u16).max(1),
                        mip_levels: ((rng.next_u32() % 8) as u16).max(1),
                        format: rng.next_u32() % 150,
                        sample_desc: DxgiSampleDesc {
                            count: 1,
                            quality: 0,
                        },
                        layout: if dim == D3D12_RESOURCE_DIMENSION_BUFFER {
                            1
                        } else {
                            0
                        },
                        flags: 0,
                    };
                    let mut fp = D3d12PlacedSubresourceFootprint::default();
                    let mut rows = 0u32;
                    let mut rsz = 0u64;
                    let mut tot = 0u64;
                    f_fp(
                        dev,
                        &rdesc,
                        rng.next_u32() % 16,
                        1,
                        rng.next_u64(),
                        &mut fp,
                        &mut rows,
                        &mut rsz,
                        &mut tot,
                    );
                    let hp_u = D3d12HeapProperties {
                        kind: 2,
                        ..Default::default()
                    };
                    let mut r_obj = ptr::null_mut();
                    let hr = f_res(
                        dev,
                        &hp_u,
                        0,
                        &rdesc,
                        0,
                        ptr::null(),
                        &IID_ID3D12_RESOURCE,
                        &mut r_obj,
                    );
                    if hr == S_OK && !r_obj.is_null() {
                        let f_map: AbiResMap12 = vslot12(r_obj, 8);
                        let f_unmap: AbiResUnmap12 = vslot12(r_obj, 9);
                        let rr = D3d12Range {
                            begin: rng.next_u64(),
                            end: rng.next_u64(),
                        };
                        let mut mapped = ptr::null_mut();
                        if f_map(r_obj, rng.next_u32() % 8, &rr, &mut mapped) == S_OK {
                            f_unmap(r_obj, 0, &rr);
                        }
                        f_rel(r_obj);
                    }
                }
                4 => {
                    // Mutated ClearUnorderedAccessView rects & values.
                    let rects = [D3d12Rect {
                        left: rng.next_i32(),
                        top: rng.next_i32(),
                        right: rng.next_i32(),
                        bottom: rng.next_i32(),
                    }; 4];
                    let vals = [
                        rng.next_u32(),
                        rng.next_u32(),
                        rng.next_u32(),
                        rng.next_u32(),
                    ];
                    f_clear_uav(
                        cl,
                        rng.next_u64(),
                        rng.next_u64(),
                        if case % 9 == 0 { bogus_ptr(case) } else { tex },
                        if case % 11 == 0 {
                            bogus_ptr(case)
                        } else {
                            &vals
                        },
                        rng.next_u32() % 4,
                        if case % 7 == 0 {
                            bogus_ptr(case)
                        } else {
                            rects.as_ptr()
                        },
                    );
                }
                5 => {
                    // Mutated CommandSignature descriptors.
                    let mut args = [0u8; 64];
                    for chunk in args.chunks_exact_mut(4) {
                        chunk.copy_from_slice(&rng.next_u32().to_le_bytes());
                    }
                    let csd = D3d12CommandSignatureDesc {
                        byte_stride: rng.next_u32(),
                        num_argument_descs: rng.next_u32() % 5,
                        p_argument_descs: if case % 6 == 0 {
                            bogus_ptr::<u8>(case) as u64
                        } else {
                            args.as_ptr() as u64
                        },
                        node_mask: 0,
                    };
                    let mut sig = ptr::null_mut();
                    if f_cmd_sig(
                        dev,
                        &csd,
                        ptr::null_mut(),
                        &IID_ID3D12_COMMAND_SIGNATURE,
                        &mut sig,
                    ) == S_OK
                        && !sig.is_null()
                    {
                        f_rel(sig);
                    }
                }
                6 => {
                    // Adversarial QueryInterface / AddRef / Release on bogus pointers and bad IIDs.
                    let bad_iid = Guid::new(
                        rng.next_u32(),
                        rng.next_u32() as u16,
                        rng.next_u32() as u16,
                        [0xAA; 8],
                    );
                    let mut out = ptr::null_mut();
                    assert_eq!(f_qi(dev, &bad_iid, &mut out), E_NOINTERFACE);
                    assert_eq!(f_qi(bogus_ptr(case), &IID_IUNKNOWN, &mut out), E_INVALIDARG);
                    assert_eq!(f_ar(bogus_ptr(case)), 0);
                    assert_eq!(f_rel(bogus_ptr(case)), 0);
                }
                _ => {
                    // Reset/Close command list periodically so recorded ops stay bounded.
                    let _ = f_cl_close(cl);
                    let _ = f_cl_reset(cl, alloc, ptr::null_mut());
                }
            }
        }

        f_rel(tex);
        f_rel(tex_other);
        f_rel(cl);
        f_rel(alloc);
        f_rel(dev);
        f_rel(dev_other);
    }

    assert_eq!(bridge.leaked_com_object_count(), 0);
    assert_eq!(bridge_other.leaked_com_object_count(), 0);
}

#[test]
fn entry766_d3d11_com_1000_case_com_resource_context_fuzz_hardening() {
    let baseline_live = live_d3d11_com_object_count();
    let bridge_a = new_cpu_bridge("entry766-d3d11-com-fuzz-a");
    let bridge_b = new_cpu_bridge("entry766-d3d11-com-fuzz-b");
    let mut rng = SplitMix64(0xE766_D3D1_1000_0002);

    unsafe {
        let (dev_a, ctx_a) = create_d3d11_device_with_bridge(&bridge_a, 0, 0xb000, 0, 1);
        let (dev_b, ctx_b) = create_d3d11_device_with_bridge(&bridge_b, 0, 0xb000, 0, 1);

        let f_qi: AbiQi11 = vslot11(dev_a, 0);
        let f_ar: AbiAddRef11 = vslot11(dev_a, 1);
        let f_rel: AbiRel11 = vslot11(dev_a, 2);
        let f_buf: AbiCreateBuf11 = vslot11(dev_a, 3);
        let f_tex2d: AbiCreateTex2d11 = vslot11(dev_a, 5);
        let f_tex3d: AbiCreateTex3d11 = vslot11(dev_a, 6);
        let f_uav: AbiCreateUav11 = vslot11(dev_a, 8);
        let f_il: AbiCreateIl11 = vslot11(dev_a, 11);
        let f_def_ctx: AbiCreateDeferredCtx11 = vslot11(dev_a, 27);

        let f_set_cbs: AbiCtxSetCbs11 = vslot11(ctx_a, 7);
        let f_set_srvs: AbiCtxSetSrvs11 = vslot11(ctx_a, 8);
        let f_draw: AbiCtxDraw11 = vslot11(ctx_a, 13);
        let f_map: AbiCtxMap11 = vslot11(ctx_a, 14);
        let f_unmap: AbiCtxUnmap11 = vslot11(ctx_a, 15);
        let f_set_vbs: AbiCtxSetVbs11 = vslot11(ctx_a, 18);
        let f_set_rts: AbiCtxSetRts11 = vslot11(ctx_a, 33);
        let f_set_blend: AbiCtxSetBlend11 = vslot11(ctx_a, 35);
        let f_dispatch: AbiCtxDispatch11 = vslot11(ctx_a, 41);
        let f_set_vps: AbiCtxSetVps11 = vslot11(ctx_a, 44);
        let f_set_sc: AbiCtxSetScissors11 = vslot11(ctx_a, 45);
        let f_copy_sub: AbiCtxCopySub11 = vslot11(ctx_a, 46);
        let f_update_sub: AbiCtxUpdateSub11 = vslot11(ctx_a, 48);
        let f_clear_uav_u: AbiCtxClearUavUint11 = vslot11(ctx_a, 51);
        let f_clear_uav_f: AbiCtxClearUavFloat11 = vslot11(ctx_a, 52);

        // --- Targeted Regressions ---

        // 1. Live COM object registry: double-Release + forged stack object with valid magic.
        let bdesc = D3d11BufferDesc {
            byte_width: 64,
            usage: 0,
            bind_flags: 0x80,
            cpu_access_flags: 0,
            misc_flags: 0,
            structure_byte_stride: 4,
        };
        let mut tmp_buf: *mut c_void = ptr::null_mut();
        assert_eq!(f_buf(dev_a, &bdesc, ptr::null(), &mut tmp_buf), S_OK);
        let tmp_ptr = tmp_buf.cast::<D3d11ComObject>();
        assert_eq!(f_rel(tmp_ptr), 0);
        // Double release on freed pointer must safely return 0 (no UAF).
        assert_eq!(f_rel(tmp_ptr), 0);
        assert_eq!(f_ar(tmp_ptr), 0);
        // Forged stack memory impersonating a COM object must be rejected by the live registry.
        let mut forged = [0u64; 8];
        forged[1] = 0x414C_4433_4431_3100; // D3D11_COM_MAGIC
        let forged_ptr = forged.as_mut_ptr().cast::<D3d11ComObject>();
        assert_eq!(f_ar(forged_ptr), 0);
        assert_eq!(f_rel(forged_ptr), 0);

        // 2. Non-null bogus pp_out / p_init & invalid MSAA sample_desc.count.
        assert_eq!(
            f_buf(dev_a, &bdesc, ptr::null(), bogus_nonnull_ptr(1)),
            E_POINTER
        );
        assert_eq!(
            f_buf(dev_a, &bdesc, bogus_nonnull_ptr(2), ptr::null_mut()),
            E_INVALIDARG
        );
        let bad_msaa = D3d11Texture2dDesc {
            width: 32,
            height: 32,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 3,
                quality: 0,
            },
            ..Default::default()
        };
        let mut out_tex = ptr::null_mut();
        assert_eq!(
            f_tex2d(dev_a, &bad_msaa, ptr::null(), &mut out_tex),
            E_INVALIDARG
        );
        assert_eq!(
            f_tex2d(dev_a, &bad_msaa, ptr::null(), bogus_nonnull_ptr(3)),
            E_POINTER
        );
        let t3d = D3d11Texture3dDesc {
            width: 8,
            height: 8,
            depth: 4,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ..Default::default()
        };
        assert_eq!(
            f_tex3d(dev_a, &t3d, ptr::null(), bogus_nonnull_ptr(4)),
            E_POINTER
        );
        assert_eq!(
            f_il(dev_a, ptr::null(), 0, ptr::null(), 0, bogus_nonnull_ptr(2)),
            E_POINTER
        );

        // 3. Invalid map_type, OOB deferred subresource, cross-device Unmap / ClearUAV, inverted UpdateSubresource box.
        let mut buf_a = ptr::null_mut();
        assert_eq!(f_buf(dev_a, &bdesc, ptr::null(), &mut buf_a), S_OK);
        let buf_a = buf_a.cast::<D3d11ComObject>();
        let mut mapped = D3d11MappedSubresource {
            p_data: ptr::null_mut(),
            row_pitch: 0,
            depth_pitch: 0,
        };
        assert_eq!(f_map(ctx_a, buf_a, 0, 0, 0, &mut mapped), E_INVALIDARG);
        assert_eq!(f_map(ctx_a, buf_a, 0, 99, 0, &mut mapped), E_INVALIDARG);
        f_unmap(ctx_b, buf_a, 0);

        let mut tex2d_a = ptr::null_mut();
        let good_t2d = D3d11Texture2dDesc {
            width: 16,
            height: 16,
            mip_levels: 2,
            array_size: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            bind_flags: 0x80,
            ..Default::default()
        };
        assert_eq!(f_tex2d(dev_a, &good_t2d, ptr::null(), &mut tex2d_a), S_OK);
        let tex2d_a = tex2d_a.cast::<D3d11ComObject>();

        let mut def_ctx_raw = ptr::null_mut();
        assert_eq!(f_def_ctx(dev_a, 0, &mut def_ctx_raw), S_OK);
        let def_ctx = def_ctx_raw.cast::<D3d11ComObject>();
        assert_eq!(
            f_map(def_ctx, tex2d_a, 999, 4, 0, &mut mapped),
            E_INVALIDARG
        );
        f_rel(def_ctx);

        let inv_box = D3d11Box {
            left: 8,
            top: 8,
            front: 0,
            right: 4,
            bottom: 4,
            back: 1,
        };
        let dummy_px = [0xAAu8; 64];
        f_update_sub(ctx_a, tex2d_a, 0, &inv_box, dummy_px.as_ptr().cast(), 64, 0);
        f_update_sub(
            ctx_a,
            tex2d_a,
            999,
            ptr::null(),
            dummy_px.as_ptr().cast(),
            64,
            0,
        );

        // Texture3D UAV with first_w >= depth + cross-device ClearUAV.
        let mut tex3d_a = ptr::null_mut();
        let t3d_uav = D3d11Texture3dDesc {
            width: 8,
            height: 8,
            depth: 4,
            mip_levels: 1,
            format: DXGI_FORMAT_R32_UINT,
            bind_flags: 0x80,
            ..Default::default()
        };
        assert_eq!(f_tex3d(dev_a, &t3d_uav, ptr::null(), &mut tex3d_a), S_OK);
        let tex3d_a = tex3d_a.cast::<D3d11ComObject>();
        let uav_desc = D3d11UnorderedAccessViewDesc {
            format: DXGI_FORMAT_R32_UINT,
            view_dimension: 8, // TEXTURE3D
            data: [0, 100, 4], // first_w > depth
        };
        let mut uav_a = ptr::null_mut();
        assert_eq!(f_uav(dev_a, tex3d_a, &uav_desc, &mut uav_a), S_OK);
        let uav_a = uav_a.cast::<D3d11ComObject>();
        let clr_u = [1u32, 2, 3, 4];
        f_clear_uav_u(ctx_a, uav_a, clr_u.as_ptr());
        f_clear_uav_u(ctx_b, uav_a, clr_u.as_ptr());

        // 4. Top-of-canonical slice pointers on context binding APIs.
        f_set_rts(ctx_a, 8, top_canonical_slice_ptr(), bogus_nonnull_ptr(2));
        f_set_blend(ctx_a, ptr::null_mut(), top_canonical_slice_ptr(), u32::MAX);
        f_set_vbs(
            ctx_a,
            0,
            16,
            top_canonical_slice_ptr(),
            top_canonical_slice_ptr(),
            top_canonical_slice_ptr(),
        );
        f_set_cbs(ctx_a, 0, 14, top_canonical_slice_ptr());
        f_set_srvs(ctx_a, 0, 16, top_canonical_slice_ptr());

        // 5. Exported D3D11CreateDevice with bogus pointers.
        assert_ne!(
            hle_d3d11_create_device(
                bogus_nonnull_ptr(1),
                1,
                ptr::null_mut(),
                0,
                bogus_nonnull_ptr(5),
                16,
                7,
                bogus_nonnull_ptr(2),
                bogus_nonnull_ptr(3),
                bogus_nonnull_ptr(4),
            ),
            S_OK
        );

        // --- 1,000-Case Deterministic SplitMix64 Fuzz Loop ---
        let src_bytes = [0x5Au8; 1024];
        for case in 0..1000u64 {
            match case % 8 {
                0 => {
                    let bd = D3d11BufferDesc {
                        byte_width: if case % 7 == 0 {
                            u32::MAX
                        } else {
                            rng.next_u32() % 512
                        },
                        usage: rng.next_u32() % 5,
                        bind_flags: rng.next_u32(),
                        cpu_access_flags: rng.next_u32(),
                        misc_flags: rng.next_u32(),
                        structure_byte_stride: rng.next_u32() % 64,
                    };
                    let mut out = ptr::null_mut();
                    let hr = f_buf(
                        dev_a,
                        if case % 11 == 0 { bogus_ptr(case) } else { &bd },
                        if case % 13 == 0 {
                            bogus_ptr(case)
                        } else {
                            ptr::null()
                        },
                        &mut out,
                    );
                    if hr == S_OK && !out.is_null() {
                        f_rel(out.cast());
                    }
                }
                1 => {
                    let td = D3d11Texture2dDesc {
                        width: if case % 9 == 0 {
                            u32::MAX
                        } else {
                            rng.next_u32() % 64
                        },
                        height: rng.next_u32() % 64,
                        mip_levels: rng.next_u32() % 16,
                        array_size: rng.next_u32() % 8,
                        format: rng.next_u32() % 140,
                        sample_desc: DxgiSampleDesc {
                            count: rng.next_u32() % 20,
                            quality: 0,
                        },
                        usage: rng.next_u32() % 4,
                        bind_flags: rng.next_u32() & 0xFF,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                    };
                    let mut out = ptr::null_mut();
                    if f_tex2d(dev_a, &td, ptr::null(), &mut out) == S_OK && !out.is_null() {
                        f_rel(out.cast());
                    }
                }
                2 => {
                    let t3 = D3d11Texture3dDesc {
                        width: rng.next_u32() % 16,
                        height: rng.next_u32() % 16,
                        depth: rng.next_u32() % 8,
                        mip_levels: rng.next_u32() % 8,
                        format: rng.next_u32() % 140,
                        usage: rng.next_u32() % 4,
                        bind_flags: rng.next_u32() & 0xFF,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                    };
                    let mut out = ptr::null_mut();
                    if f_tex3d(dev_a, &t3, ptr::null(), &mut out) == S_OK && !out.is_null() {
                        f_rel(out.cast());
                    }
                }
                3 => {
                    let mut m = D3d11MappedSubresource {
                        p_data: ptr::null_mut(),
                        row_pitch: 0,
                        depth_pitch: 0,
                    };
                    let target = if case % 3 == 0 {
                        buf_a
                    } else if case % 3 == 1 {
                        tex2d_a
                    } else {
                        tex3d_a
                    };
                    let sub = rng.next_u32() % 8;
                    let mt = rng.next_u32() % 8;
                    if f_map(ctx_a, target, sub, mt, 0, &mut m) == S_OK {
                        f_unmap(ctx_a, target, sub);
                    }
                }
                4 => {
                    let bx = D3d11Box {
                        left: rng.next_u32() % 32,
                        top: rng.next_u32() % 32,
                        front: rng.next_u32() % 8,
                        right: rng.next_u32() % 32,
                        bottom: rng.next_u32() % 32,
                        back: rng.next_u32() % 8,
                    };
                    let target = if case % 2 == 0 { tex2d_a } else { tex3d_a };
                    f_update_sub(
                        ctx_a,
                        target,
                        rng.next_u32() % 4,
                        if case % 5 == 0 { bogus_ptr(case) } else { &bx },
                        if case % 7 == 0 {
                            bogus_ptr(case)
                        } else {
                            src_bytes.as_ptr().cast()
                        },
                        rng.next_u32() % 128,
                        rng.next_u32() % 256,
                    );
                }
                5 => {
                    let bx = D3d11Box {
                        left: rng.next_u32() % 24,
                        top: rng.next_u32() % 24,
                        front: rng.next_u32() % 6,
                        right: rng.next_u32() % 24,
                        bottom: rng.next_u32() % 24,
                        back: rng.next_u32() % 6,
                    };
                    f_copy_sub(
                        ctx_a,
                        tex2d_a,
                        rng.next_u32() % 4,
                        rng.next_u32() % 20,
                        rng.next_u32() % 20,
                        rng.next_u32() % 2,
                        tex2d_a,
                        rng.next_u32() % 4,
                        if case % 4 == 0 { ptr::null() } else { &bx },
                    );
                }
                6 => {
                    let uvals = [
                        rng.next_u32(),
                        rng.next_u32(),
                        rng.next_u32(),
                        rng.next_u32(),
                    ];
                    let fvals = [
                        f32::from_bits(uvals[0]),
                        f32::from_bits(uvals[1]),
                        f32::from_bits(uvals[2]),
                        f32::from_bits(uvals[3]),
                    ];
                    if case % 2 == 0 {
                        f_clear_uav_u(
                            ctx_a,
                            uav_a,
                            if case % 6 == 0 {
                                bogus_ptr(case)
                            } else {
                                uvals.as_ptr()
                            },
                        );
                    } else {
                        f_clear_uav_f(
                            ctx_a,
                            uav_a,
                            if case % 6 == 0 {
                                bogus_ptr(case)
                            } else {
                                fvals.as_ptr()
                            },
                        );
                    }
                    f_set_vps(ctx_a, rng.next_u32() % 20, bogus_ptr(case));
                    f_set_sc(ctx_a, rng.next_u32() % 20, bogus_ptr(case));
                    f_draw(ctx_a, rng.next_u32() % 16, rng.next_u32() % 4);
                    f_dispatch(ctx_a, rng.next_u32() % 4, rng.next_u32() % 4, 1);
                }
                _ => {
                    let bad_iid = Guid::new(rng.next_u32(), 0, 0, [0x55; 8]);
                    let mut out = ptr::null_mut();
                    assert_eq!(f_qi(dev_a, &bad_iid, &mut out), E_NOINTERFACE);
                    assert_eq!(f_qi(bogus_ptr(case), &IID_IUNKNOWN, &mut out), E_INVALIDARG);
                    assert_eq!(f_ar(bogus_ptr(case)), 0);
                    assert_eq!(f_rel(bogus_ptr(case)), 0);
                }
            }
        }

        f_rel(uav_a);
        f_rel(tex3d_a);
        f_rel(tex2d_a);
        f_rel(buf_a);
        f_rel(ctx_a);
        f_rel(dev_a);
        f_rel(ctx_b);
        f_rel(dev_b);
    }

    assert_eq!(live_d3d11_com_object_count(), baseline_live);
    assert_eq!(bridge_a.leaked_com_object_count(), 0);
    assert_eq!(bridge_b.leaked_com_object_count(), 0);
}

#[test]
fn entry766_d3d11on12_d2d_1000_case_com_text_wrap_fuzz_hardening() {
    let baseline_live = live_d3d11on12_com_object_count();
    let bridge = new_cpu_bridge("entry766-d3d11on12-d2d-fuzz");
    let mut rng = SplitMix64(0xE766_D3D1_1012_0003);

    unsafe {
        let dev12 = bridge.create_d3d12_device();
        let f_q12: AbiCreateQueue12 = vslot12(dev12, 8);
        let f_res12: AbiCreateCommitted12 = vslot12(dev12, 27);
        let f_rel12: AbiRel12 = vslot12(dev12, 2);

        let mut q12 = ptr::null_mut();
        let qd = D3d12CommandQueueDesc::default();
        assert_eq!(f_q12(dev12, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q12), S_OK);

        let hp = D3d12HeapProperties {
            kind: 1,
            ..Default::default()
        };
        let rd = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 320,
            height: 240,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            flags: 1,
            ..Default::default()
        };
        let mut rt12 = ptr::null_mut();
        assert_eq!(
            f_res12(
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

        // --- Targeted Regressions ---

        // 1. Entrypoints with bogus pointers and invalid IIDs.
        let q_arr = [q12];
        assert_eq!(
            hle_d3d11on12_create_device(
                dev12,
                0,
                ptr::null(),
                0,
                q_arr.as_ptr(),
                1,
                0,
                bogus_nonnull_ptr(1),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            E_POINTER
        );
        assert_eq!(
            hle_d3d11on12_create_device(
                dev12,
                0,
                ptr::null(),
                0,
                bogus_nonnull_ptr(5),
                1,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            E_INVALIDARG
        );
        assert_eq!(
            hle_d2d1_create_factory(0, &IID_ID2D1_FACTORY3, ptr::null(), bogus_nonnull_ptr(2)),
            E_INVALIDARG
        );
        assert_eq!(
            hle_d2d1_create_factory(0, &IID_ID3D11_DEVICE, ptr::null(), &mut ptr::null_mut()),
            E_NOINTERFACE
        );
        assert_eq!(
            hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, bogus_nonnull_ptr(3)),
            E_INVALIDARG
        );
        assert_eq!(
            hle_dwrite_create_factory(0, &IID_ID3D11_DEVICE, &mut ptr::null_mut()),
            E_NOINTERFACE
        );

        // Create valid D3D11On12 + D2D + DWrite stack.
        let mut dev11 = ptr::null_mut();
        let mut ctx11 = ptr::null_mut();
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
        let f_qi: AbiQiOn12 = vslot_on12(dev11, 0);
        let f_ar: AbiAddRefOn12 = vslot_on12(dev11, 1);
        let f_rel: AbiRelOn12 = vslot_on12(dev11, 2);

        let mut on12_v = ptr::null_mut();
        assert_eq!(f_qi(dev11, &IID_ID3D11_ON_12_DEVICE, &mut on12_v), S_OK);
        let on12 = on12_v.cast::<D3d11D2dComObject>();

        let mut dxgi_v = ptr::null_mut();
        assert_eq!(f_qi(on12, &IID_IDXGI_DEVICE, &mut dxgi_v), S_OK);
        let dxgi_dev = dxgi_v.cast::<D3d11D2dComObject>();

        let mut d2d_fac = ptr::null_mut();
        assert_eq!(
            hle_d2d1_create_factory(0, &IID_ID2D1_FACTORY3, ptr::null(), &mut d2d_fac),
            S_OK
        );
        let f_d2d_dev: AbiD2dCreateDev = vslot_on12(d2d_fac, 28);
        let mut d2d_dev = ptr::null_mut();
        assert_eq!(f_d2d_dev(d2d_fac, dxgi_dev, &mut d2d_dev), S_OK);

        let f_d2d_dc: AbiD2dCreateDc = vslot_on12(d2d_dev, 12);
        let mut d2d_dc = ptr::null_mut();
        assert_eq!(f_d2d_dc(d2d_dev, 0, &mut d2d_dc), S_OK);

        let f_wrap: AbiWrapResOn12 = vslot_on12(on12, 3);
        let f_rel_wrap: AbiRelWrappedOn12 = vslot_on12(on12, 4);
        let f_flush: AbiFlushOn12 = vslot_on12(ctx11, 111);
        let f_brush: AbiD2dCreateBrush = vslot_on12(d2d_dc, 8);
        let f_draw_text: AbiD2dDrawText = vslot_on12(d2d_dc, 27);
        let f_clear: AbiD2dClear = vslot_on12(d2d_dc, 47);
        let f_end_draw: AbiD2dEndDraw = vslot_on12(d2d_dc, 49);
        let f_bmp: AbiD2dCreateBmp = vslot_on12(d2d_dc, 62);
        let f_set_tgt: AbiD2dSetTarget = vslot_on12(d2d_dc, 74);

        let mut wrapped = ptr::null_mut();
        let flags11 = [0x20u32, 0];
        assert_eq!(
            f_wrap(
                on12,
                rt12,
                &flags11,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                0,
                &IID_ID3D11_RESOURCE,
                &mut wrapped
            ),
            S_OK
        );
        let mut surf_v = ptr::null_mut();
        assert_eq!(f_qi(wrapped, &IID_IDXGI_SURFACE, &mut surf_v), S_OK);
        let surf = surf_v.cast::<D3d11D2dComObject>();

        let mut bmp = ptr::null_mut();
        assert_eq!(f_bmp(d2d_dc, surf, ptr::null(), &mut bmp), S_OK);
        f_set_tgt(d2d_dc, bmp);

        let mut dw_fac = ptr::null_mut();
        assert_eq!(
            hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut dw_fac),
            S_OK
        );
        let f_create_tf: AbiDwCreateTf = vslot_on12(dw_fac, 15);
        let mut tf = ptr::null_mut();
        assert_eq!(
            f_create_tf(
                dw_fac,
                ptr::null(),
                ptr::null_mut(),
                400,
                0,
                5,
                16.0,
                ptr::null(),
                &mut tf
            ),
            S_OK
        );
        let f_set_talign: AbiDwSetAlign = vslot_on12(tf, 3);
        let f_set_palign: AbiDwSetAlign = vslot_on12(tf, 4);

        let mut brush = ptr::null_mut();
        let nan_color = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
        assert_eq!(f_brush(d2d_dc, &nan_color, ptr::null(), &mut brush), S_OK);

        // 2. Regression: extreme / overflowing / NaN layout rects in DrawText (previously panicked on i32 overflow).
        let sample_txt: Vec<u16> = "EXTREME RECT OVERFLOW TEST\nLINE 2"
            .encode_utf16()
            .collect();
        let extreme_rects = [
            [f32::MAX, f32::MAX, f32::MAX, f32::MAX],
            [-1e30f32, -1e30, 1e30, 1e30],
            [f32::MIN, f32::MIN, 0.0, 0.0],
            [f32::NAN, 0.0, 100.0, 100.0],
            [0.0, f32::INFINITY, 100.0, 100.0],
        ];
        for align in 0..=2u32 {
            let _ = f_set_talign(tf, align);
            let _ = f_set_palign(tf, align);
            for rect in &extreme_rects {
                f_draw_text(
                    d2d_dc,
                    sample_txt.as_ptr(),
                    sample_txt.len() as u32,
                    tf,
                    rect,
                    brush,
                    0,
                    0,
                );
            }
        }
        assert_eq!(
            f_end_draw(d2d_dc, bogus_nonnull_ptr(1), ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(
            f_end_draw(d2d_dc, ptr::null_mut(), bogus_nonnull_ptr(2)),
            E_POINTER
        );
        assert_eq!(f_end_draw(d2d_dc, ptr::null_mut(), ptr::null_mut()), S_OK);

        // 3. Double-Release + forged stack object protection.
        let mut tmp_brush = ptr::null_mut();
        assert_eq!(
            f_brush(d2d_dc, ptr::null(), ptr::null(), &mut tmp_brush),
            S_OK
        );
        assert_eq!(f_rel(tmp_brush), 0);
        assert_eq!(f_rel(tmp_brush), 0);
        assert_eq!(f_ar(tmp_brush), 0);
        let mut forged = [0u64; 8];
        forged[1] = 0x414C_4432_4431_0001; // D3D11_D2D_MAGIC
        let forged_ptr = forged.as_mut_ptr().cast::<D3d11D2dComObject>();
        assert_eq!(f_ar(forged_ptr), 0);
        assert_eq!(f_rel(forged_ptr), 0);

        // --- 1,000-Case Deterministic SplitMix64 Fuzz Loop ---
        let mut utf16_buf = [0u16; 128];
        for case in 0..1000u64 {
            match case % 7 {
                0 => {
                    let len = 1 + rng.next_usize(utf16_buf.len() - 1);
                    for u in &mut utf16_buf[..len] {
                        *u = (rng.next_u32() % 128) as u16;
                    }
                    let rect = [
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                    ];
                    let _ = f_set_talign(tf, rng.next_u32() % 4);
                    let _ = f_set_palign(tf, rng.next_u32() % 4);
                    let use_bogus_str = case % 9 == 0;
                    f_draw_text(
                        d2d_dc,
                        if use_bogus_str {
                            bogus_ptr(case)
                        } else {
                            utf16_buf.as_ptr()
                        },
                        if use_bogus_str && case % 11 == 0 {
                            u32::MAX
                        } else {
                            len as u32
                        },
                        if case % 7 == 0 { bogus_ptr(case) } else { tf },
                        if case % 13 == 0 {
                            bogus_ptr(case)
                        } else {
                            &rect
                        },
                        if case % 5 == 0 {
                            bogus_ptr(case)
                        } else {
                            brush
                        },
                        0,
                        0,
                    );
                }
                1 => {
                    let col = [
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                    ];
                    f_clear(d2d_dc, if case % 6 == 0 { bogus_ptr(case) } else { &col });
                }
                2 => {
                    let mut out_b = ptr::null_mut();
                    let col = [
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                        f32::from_bits(rng.next_u32()),
                    ];
                    if f_brush(
                        if case % 8 == 0 {
                            bogus_ptr(case)
                        } else {
                            d2d_dc
                        },
                        if case % 5 == 0 { bogus_ptr(case) } else { &col },
                        ptr::null(),
                        &mut out_b,
                    ) == S_OK
                        && !out_b.is_null()
                    {
                        f_rel(out_b);
                    }
                }
                3 => {
                    let mut out_tf = ptr::null_mut();
                    let sz = f32::from_bits(rng.next_u32());
                    if f_create_tf(
                        dw_fac,
                        ptr::null(),
                        ptr::null_mut(),
                        rng.next_u32(),
                        rng.next_u32(),
                        rng.next_u32(),
                        sz,
                        ptr::null(),
                        &mut out_tf,
                    ) == S_OK
                        && !out_tf.is_null()
                    {
                        f_rel(out_tf);
                    }
                }
                4 => {
                    let mut out_w = ptr::null_mut();
                    let hr = f_wrap(
                        on12,
                        if case % 6 == 0 { bogus_ptr(case) } else { rt12 },
                        ptr::null(),
                        rng.next_u32(),
                        rng.next_u32(),
                        if case % 5 == 0 {
                            bogus_ptr(case)
                        } else {
                            &IID_ID3D11_RESOURCE
                        },
                        &mut out_w,
                    );
                    if hr == S_OK && !out_w.is_null() {
                        let arr = [out_w];
                        f_rel_wrap(on12, arr.as_ptr(), 1);
                        f_rel(out_w);
                    }
                    f_rel_wrap(on12, bogus_ptr(case), rng.next_u32() % 128);
                }
                5 => {
                    let bad_iid = Guid::new(rng.next_u32(), 0, 0, [0x77; 8]);
                    let mut out = ptr::null_mut();
                    assert_eq!(f_qi(dev11, &bad_iid, &mut out), E_NOINTERFACE);
                    assert_eq!(f_qi(bogus_ptr(case), &IID_IUNKNOWN, &mut out), E_INVALIDARG);
                    assert_eq!(f_ar(bogus_ptr(case)), 0);
                    assert_eq!(f_rel(bogus_ptr(case)), 0);
                }
                _ => {
                    f_flush(ctx11);
                }
            }
        }

        f_flush(ctx11);
        for o in [
            brush, tf, dw_fac, bmp, surf, wrapped, d2d_dc, d2d_dev, d2d_fac, dxgi_dev, on12, ctx11,
            dev11,
        ] {
            f_rel(o);
        }
        for o in [rt12, q12, dev12] {
            f_rel12(o);
        }
    }

    assert_eq!(live_d3d11on12_com_object_count(), baseline_live);
    assert_eq!(bridge.leaked_com_object_count(), 0);
}
