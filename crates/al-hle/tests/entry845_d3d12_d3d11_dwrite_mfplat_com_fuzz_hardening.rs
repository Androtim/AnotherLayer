//! Entry #845: M13 Deep Security/Memory-Safety Hardening & 4x 1,000-Case Deterministic Fuzz
//! Harnesses for `d3d12_com`, `d3d11_com`, `dwrite_com`, `mfplat_com`, and `mfplat_h264`.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d3d11_com::{
    create_d3d11_device_with_bridge, hle_d3d11_create_device, D3d11BufferDesc, D3d11ComObject,
    D3d11SubresourceData, D3d11Texture2dDesc, D3d11Texture3dDesc,
};
use al_hle::d3d12_com::{
    D3D12ComBridge, D3d12CommandQueueDesc, D3d12DescriptorHeapDesc, D3d12HeapProperties,
    D3d12ResourceDesc, DxgiSampleDesc, GuestComObject, Guid,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COMMON, E_INVALIDARG, E_POINTER, IID_ID3D12_COMMAND_ALLOCATOR,
    IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_DESCRIPTOR_HEAP, IID_ID3D12_GRAPHICS_COMMAND_LIST,
    IID_ID3D12_RESOURCE, IID_IUNKNOWN, S_OK,
};
use al_hle::dwrite_com::{
    analyze_sfnt_header, hle_dwrite_create_factory, parse_sfnt_font, DwriteHitTestMetrics,
    DwriteLineMetrics, DwriteTextMetrics, DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL,
    DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT_NORMAL, IID_IDWRITE_FACTORY,
};
use al_hle::mfplat_com::{
    mf_create_aligned_memory_buffer, mf_create_attributes, mf_create_media_type,
    mf_create_memory_buffer, mf_create_sample, MFCreateDXGISurfaceBuffer, MfComObject,
    IID_IMF_ATTRIBUTES, IID_IMF_MEDIA_BUFFER, IID_IMF_SAMPLE,
};
use al_hle::mfplat_h264::{
    extract_mp4_avcc_configs, parse_annex_b_h264, split_annex_b_nals, split_length_prefixed_nals,
    unescape_rbsp, AvccConfig, H264Decoder, Pps, Sps,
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

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }
}

fn bogus_ptr<T>(seed: u64) -> *mut T {
    match seed % 6 {
        0 => ptr::null_mut(),
        1 => 0x10usize as *mut T,
        2 => 0x0000_0000_0000_FFF8usize as *mut T,
        3 => 0xDEAD_BEEF_DEAD_BEEFusize as *mut T,
        4 => 0x8000_0000_0000_0000usize as *mut T,
        _ => usize::MAX as *mut T,
    }
}

/// Includes canonical aligned unmapped addresses (`0x0000_1234_5678_0000`) which are ONLY safe
/// for COM object `this`/child handles validated against the live-object registry.
fn bogus_com_ptr<T>(seed: u64) -> *mut T {
    match seed % 7 {
        6 => 0x0000_1234_5678_0000usize as *mut T,
        _ => bogus_ptr(seed),
    }
}

fn new_cpu_bridge(tag: &str) -> Arc<D3D12ComBridge> {
    let sim =
        SimulatedRhiDevice::vulkan_baseline("AnotherLayer Entry845 Sim", 4 * 1024 * 1024 * 1024);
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

unsafe fn vslot<Obj, T: Copy>(obj: *mut Obj, index: usize) -> T {
    let vtbl = *(obj.cast::<*const *const c_void>());
    let p = *vtbl.add(index);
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

abi_fn!(FnQi(*mut c_void, *const Guid, *mut *mut c_void) -> i32);
abi_fn!(FnAddRef(*mut c_void) -> u32);
abi_fn!(FnRelease(*mut c_void) -> u32);

// D3D12 vtable slots
abi_fn!(
    FnD3d12CreateCmdQueue(
        *mut GuestComObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(FnD3d12CreateCmdAlloc(*mut GuestComObject, u32, *const Guid, *mut *mut c_void) -> i32);
abi_fn!(
    FnD3d12CreateCmdList(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    FnD3d12CreateDescHeap(
        *mut GuestComObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    FnD3d12CreateCommittedRes(
        *mut GuestComObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(FnD3d12ClClose(*mut GuestComObject) -> i32);
abi_fn!(FnD3d12ClSetRootConsts(*mut GuestComObject, u32, u32, *const u32, u32));
abi_fn!(
    FnD3d12ClResolveQueryData(
        *mut GuestComObject,
        *mut GuestComObject,
        u32,
        u32,
        u32,
        *mut GuestComObject,
        u64,
    )
);
abi_fn!(FnD3d12QueueExecute(*mut GuestComObject, u32, *const *mut GuestComObject));

// D3D11 vtable slots
abi_fn!(
    FnD3d11CreateBuffer(
        *mut D3d11ComObject,
        *const D3d11BufferDesc,
        *const D3d11SubresourceData,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    FnD3d11CreateTex2D(
        *mut D3d11ComObject,
        *const D3d11Texture2dDesc,
        *const D3d11SubresourceData,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    FnD3d11CreateTex3D(
        *mut D3d11ComObject,
        *const D3d11Texture3dDesc,
        *const D3d11SubresourceData,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(FnD3d11CtxSetCbs(*mut D3d11ComObject, u32, u32, *const *mut D3d11ComObject));
abi_fn!(FnD3d11CtxSetSrvs(*mut D3d11ComObject, u32, u32, *const *mut D3d11ComObject));
abi_fn!(
    FnD3d11CtxIaSetVbs(
        *mut D3d11ComObject,
        u32,
        u32,
        *const *mut D3d11ComObject,
        *const u32,
        *const u32,
    )
);
abi_fn!(
    FnD3d11CtxOmSetRtvs(*mut D3d11ComObject, u32, *const *mut D3d11ComObject, *mut D3d11ComObject)
);

// DirectWrite vtable slots
abi_fn!(
    FnDwCreateTextFormat(
        *mut c_void,
        *const u16,
        *mut c_void,
        u32,
        u32,
        u32,
        f32,
        *const u16,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(
    FnDwCreateTextLayout(
        *mut c_void,
        *const u16,
        u32,
        *mut c_void,
        f32,
        f32,
        *mut *mut c_void,
    ) -> i32
);
abi_fn!(FnDwTlGetLineMetrics(*mut c_void, *mut DwriteLineMetrics, u32, *mut u32) -> i32);
abi_fn!(FnDwTlGetMetrics(*mut c_void, *mut DwriteTextMetrics) -> i32);
abi_fn!(
    FnDwTlHitTestPoint(*mut c_void, f32, f32, *mut i32, *mut i32, *mut DwriteHitTestMetrics) -> i32
);
abi_fn!(
    FnDwTlHitTestTextPos(
        *mut c_void,
        u32,
        i32,
        *mut f32,
        *mut f32,
        *mut DwriteHitTestMetrics,
    ) -> i32
);
abi_fn!(
    FnDwTlHitTestTextRange(
        *mut c_void,
        u32,
        u32,
        f32,
        f32,
        *mut DwriteHitTestMetrics,
        u32,
        *mut u32,
    ) -> i32
);

// MFPlat vtable slots
abi_fn!(FnMfAttrSetU32(*mut MfComObject, *const Guid, u32) -> i32);
abi_fn!(FnMfAttrGetU32(*mut MfComObject, *const Guid, *mut u32) -> i32);
abi_fn!(FnMfAttrSetString(*mut MfComObject, *const Guid, *const u16) -> i32);
abi_fn!(FnMfAttrGetString(*mut MfComObject, *const Guid, *mut u16, u32, *mut u32) -> i32);
abi_fn!(FnMfAttrSetBlob(*mut MfComObject, *const Guid, *const u8, u32) -> i32);
abi_fn!(FnMfBufLock(*mut MfComObject, *mut *mut u8, *mut u32, *mut u32) -> i32);
abi_fn!(FnMfBufUnlock(*mut MfComObject) -> i32);
abi_fn!(FnMfBufSetCurLen(*mut MfComObject, u32) -> i32);
abi_fn!(FnMfBuf2dCopyFrom(*mut MfComObject, *const u8, u32) -> i32);

fn utf16_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

// ============================================================================
// Targeted Regression Tests for Every Bug Fixed in Entry #845
// ============================================================================

#[test]
fn regression_d3d12_com_hardening_live_registry_unaligned_and_caps() {
    let bridge = new_cpu_bridge("entry845_reg_d3d12");
    let dev = bridge.create_d3d12_device();
    unsafe {
        let qi: FnQi = vslot(dev, 0);
        let addref: FnAddRef = vslot(dev, 1);
        let release: FnRelease = vslot(dev, 2);
        let create_queue: FnD3d12CreateCmdQueue = vslot(dev, 8);
        let create_alloc: FnD3d12CreateCmdAlloc = vslot(dev, 9);
        let create_cl: FnD3d12CreateCmdList = vslot(dev, 12);
        let create_res: FnD3d12CreateCommittedRes = vslot(dev, 27);

        // 1. Bogus aligned canonical pointer must NEVER dereference or crash.
        let bogus = 0x0000_1234_5678_0000usize as *mut c_void;
        let mut out: *mut c_void = ptr::null_mut();
        assert_eq!(qi(bogus, &IID_IUNKNOWN, &mut out), E_INVALIDARG);
        assert!(out.is_null());
        assert_eq!(addref(bogus), 0);
        assert_eq!(release(bogus), 0);

        // 2. Double-Release on a real GuestComObject must return 0 safely (no UAF/double-free).
        let mut alloc_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc_ptr),
            S_OK
        );
        assert!(!alloc_ptr.is_null());
        assert_eq!(release(alloc_ptr), 0);
        // Second Release and subsequent QI/AddRef on freed pointer must be rejected by live registry.
        assert_eq!(release(alloc_ptr), 0);
        assert_eq!(addref(alloc_ptr), 0);
        assert_eq!(qi(alloc_ptr, &IID_IUNKNOWN, &mut out), E_INVALIDARG);

        // 3. Unaligned *const u32 to SetGraphicsRoot32BitConstants & SetComputeRoot32BitConstants.
        let mut alloc2: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc2),
            S_OK
        );
        let mut cl_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_cl(
                dev,
                0,
                0,
                alloc2.cast(),
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
            ),
            S_OK
        );
        let cl = cl_ptr.cast::<GuestComObject>();
        let set_cmp_consts: FnD3d12ClSetRootConsts = vslot(cl, 36);
        let set_gfx_consts: FnD3d12ClSetRootConsts = vslot(cl, 37);
        let resolve_query: FnD3d12ClResolveQueryData = vslot(cl, 53);
        let cl_close: FnD3d12ClClose = vslot(cl, 9);

        let raw_bytes = [0x11u8; 32];
        let unaligned_u32 = raw_bytes.as_ptr().add(1).cast::<u32>();
        set_gfx_consts(cl, 0, 4, unaligned_u32, 0);
        set_cmp_consts(cl, 0, 4, unaligned_u32, 0);

        // 4. ResolveQueryData with num_queries = u32::MAX & aligned_dst_offset = u64::MAX must not OOM/overflow.
        let heap = D3d12HeapProperties {
            kind: 3, // READBACK
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let rdesc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 1,
            flags: 0,
        };
        let mut buf_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_res(
                dev,
                &heap,
                0,
                &rdesc,
                D3D12_RESOURCE_STATE_COMMON,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut buf_ptr
            ),
            S_OK
        );
        resolve_query(
            cl,
            ptr::null_mut(),
            2,
            0,
            u32::MAX,
            buf_ptr.cast(),
            u64::MAX,
        );
        assert_eq!(cl_close(cl), S_OK);

        let qdesc = D3d12CommandQueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        let mut q_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_queue(dev, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut q_ptr),
            S_OK
        );
        let exec_lists: FnD3d12QueueExecute = vslot(q_ptr.cast::<GuestComObject>(), 10);
        let list_arr = [cl];
        exec_lists(q_ptr.cast(), 1, list_arr.as_ptr());

        assert_eq!(release(q_ptr), 0);
        assert_eq!(release(buf_ptr), 0);
        assert_eq!(release(cl_ptr), 0);
        assert_eq!(release(alloc2), 0);
        assert_eq!(release(dev.cast()), 0);
    }
}

#[test]
fn regression_d3d11_com_hardening_unaligned_slices_and_lifecycle() {
    unsafe {
        // 1. Unaligned feature level array to hle_d3d11_create_device must not trigger alignment UB/panic.
        // Pass a CPU-bridge IDXGIAdapter1 with D3D_DRIVER_TYPE_UNKNOWN (0) so headless CI runners
        // without a Vulkan ICD exercise the exact feature-level negotiation and COM lifecycle path.
        let bridge = new_cpu_bridge("entry845_reg_d3d11");
        let factory = bridge.create_dxgi_factory4();
        type FnEnumAdapters1 = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        let enum_adapters1: FnEnumAdapters1 = vslot(factory, 12);
        let rel_dxgi: FnRelease = vslot(factory, 2);
        let mut adapter_raw: *mut c_void = ptr::null_mut();
        assert_eq!(enum_adapters1(factory.cast(), 0, &mut adapter_raw), S_OK);
        assert!(!adapter_raw.is_null());

        let mut fl_bytes = [0u8; 16];
        let fl_val: u32 = 0xB000; // D3D_FEATURE_LEVEL_11_0
        fl_bytes[1..5].copy_from_slice(&fl_val.to_le_bytes());
        let unaligned_fl = fl_bytes.as_ptr().add(1).cast::<u32>();
        let mut dev_out: *mut c_void = ptr::null_mut();
        let mut fl_out: u32 = 0;
        let mut ctx_out: *mut c_void = ptr::null_mut();
        let hr = hle_d3d11_create_device(
            adapter_raw,
            0, // D3D_DRIVER_TYPE_UNKNOWN when explicit adapter is provided
            ptr::null_mut(),
            0,
            unaligned_fl,
            1,
            7,
            &mut dev_out,
            &mut fl_out,
            &mut ctx_out,
        );
        assert_eq!(hr, S_OK);
        assert_eq!(fl_out, 0xB000);
        let rel_d: FnRelease = vslot(dev_out.cast::<D3d11ComObject>(), 2);
        let rel_c: FnRelease = vslot(ctx_out.cast::<D3d11ComObject>(), 2);
        assert_eq!(rel_c(ctx_out), 0);
        assert_eq!(rel_d(dev_out), 0);
        // Double-Release must safely return 0.
        assert_eq!(rel_d(dev_out), 0);
        assert_eq!(rel_c(ctx_out), 0);
        let _ = rel_dxgi(adapter_raw);
        let _ = rel_dxgi(factory.cast());

        // 2. Unaligned pointer arrays to OMSetRenderTargets / IASetVertexBuffers / VSSetConstantBuffers.
        let (dev_raw, ctx_raw) = create_d3d11_device_with_bridge(&bridge, 0, 0xb000, 0, 1);
        let qi: FnQi = vslot(dev_raw, 0);
        let release: FnRelease = vslot(dev_raw, 2);
        let bogus = 0x0000_1234_5678_0000usize as *mut c_void;
        let mut out: *mut c_void = ptr::null_mut();
        assert_eq!(qi(bogus, &IID_IUNKNOWN, &mut out), E_INVALIDARG);
        assert_eq!(release(bogus), 0);

        let vs_set_cbs: FnD3d11CtxSetCbs = vslot(ctx_raw, 7);
        let ps_set_srvs: FnD3d11CtxSetSrvs = vslot(ctx_raw, 8);
        let ia_set_vbs: FnD3d11CtxIaSetVbs = vslot(ctx_raw, 18);
        let om_set_rtvs: FnD3d11CtxOmSetRtvs = vslot(ctx_raw, 33);

        let unaligned_buf = [0u8; 64];
        let u_ptrs = unaligned_buf.as_ptr().add(1).cast::<*mut D3d11ComObject>();
        let u_u32s = unaligned_buf.as_ptr().add(3).cast::<u32>();
        vs_set_cbs(ctx_raw, 0, 2, u_ptrs);
        ps_set_srvs(ctx_raw, 0, 2, u_ptrs);
        ia_set_vbs(ctx_raw, 0, 2, u_ptrs, u_u32s, u_u32s);
        om_set_rtvs(ctx_raw, 2, u_ptrs, ptr::null_mut());

        assert_eq!(release(ctx_raw.cast()), 0);
        assert_eq!(release(dev_raw.cast()), 0);
    }
}

#[test]
fn regression_dwrite_com_hardening_live_registry_and_layout() {
    unsafe {
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_dwrite_create_factory(DWRITE_FACTORY_TYPE_SHARED, &IID_IDWRITE_FACTORY, &mut fac),
            S_OK
        );
        assert!(!fac.is_null());

        let qi: FnQi = vslot(fac, 0);
        let addref: FnAddRef = vslot(fac, 1);
        let release: FnRelease = vslot(fac, 2);
        let create_tf: FnDwCreateTextFormat = vslot(fac, 15);
        let create_tl: FnDwCreateTextLayout = vslot(fac, 18);

        // 1. Bogus canonical aligned pointer must never dereference or crash.
        let bogus = 0x0000_1234_5678_0000usize as *mut c_void;
        let mut out: *mut c_void = ptr::null_mut();
        assert_eq!(qi(bogus, &IID_IUNKNOWN, &mut out), E_INVALIDARG);
        assert_eq!(addref(bogus), 0);
        assert_eq!(release(bogus), 0);

        // 2. Create TextFormat + TextLayout, test adversarial inputs, then double-Release.
        let fam = utf16_nul("Segoe UI");
        let loc = utf16_nul("en-US");
        let mut tf: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_tf(
                fac,
                fam.as_ptr(),
                ptr::null_mut(),
                DWRITE_FONT_WEIGHT_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                16.0,
                loc.as_ptr(),
                &mut tf,
            ),
            S_OK
        );

        let text = utf16_nul("Hello AnotherLayer Entry 845!");
        let mut tl: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_tl(
                fac,
                text.as_ptr(),
                (text.len() - 1) as u32,
                tf,
                320.0,
                200.0,
                &mut tl
            ),
            S_OK
        );
        // Reject NaN, -inf, and huge string length.
        let mut bad_tl: *mut c_void = ptr::null_mut();
        assert_ne!(
            create_tl(fac, text.as_ptr(), 4, tf, f32::NAN, 100.0, &mut bad_tl),
            S_OK
        );
        assert_ne!(
            create_tl(fac, text.as_ptr(), u32::MAX, tf, 100.0, 100.0, &mut bad_tl),
            S_OK
        );

        // Release and double-Release must both return 0 safely.
        assert_eq!(release(tl), 0);
        assert_eq!(release(tl), 0);
        assert_eq!(addref(tl), 0);
        assert_eq!(release(tf), 0);
        assert_eq!(release(tf), 0);
        assert_eq!(release(fac), 0);
        assert_eq!(release(fac), 0);
    }
}

#[test]
fn regression_mfplat_com_and_h264_hardening() {
    unsafe {
        // 1. MFComObject live-registry: bogus canonical aligned pointer & double-Release.
        let mut attr: *mut MfComObject = ptr::null_mut();
        assert_eq!(mf_create_attributes(&mut attr, 4), S_OK);
        let qi: FnQi = vslot(attr, 0);
        let addref: FnAddRef = vslot(attr, 1);
        let release: FnRelease = vslot(attr, 2);
        let set_str: FnMfAttrSetString = vslot(attr, 25);
        let get_str: FnMfAttrGetString = vslot(attr, 12);

        let bogus = 0x0000_1234_5678_0000usize as *mut c_void;
        let mut out: *mut c_void = ptr::null_mut();
        assert_eq!(qi(bogus, &IID_IUNKNOWN, &mut out), E_INVALIDARG);
        assert_eq!(addref(bogus), 0);
        assert_eq!(release(bogus), 0);

        // 2. Unaligned *mut u16 output buffer in IMFAttributes::GetString must not UB/panic.
        let key = Guid::new(0x1122_3344, 0x5566, 0x7788, [1, 2, 3, 4, 5, 6, 7, 8]);
        let val = utf16_nul("hello");
        assert_eq!(set_str(attr, &key, val.as_ptr()), S_OK);
        let mut raw_buf = [0u8; 32];
        let unaligned_u16 = raw_buf.as_mut_ptr().add(1).cast::<u16>();
        let mut written_len = 0u32;
        assert_eq!(
            get_str(attr, &key, unaligned_u16, 12, &mut written_len),
            S_OK
        );
        assert_eq!(written_len, 5);

        // Double-Release on IMFAttributes must return 0 safely.
        assert_eq!(release(attr.cast()), 0);
        assert_eq!(release(attr.cast()), 0);
        assert_eq!(addref(attr.cast()), 0);

        // 3. IMF2DBuffer::ContiguousCopyFrom(null, 0) must not UB/panic.
        let mut buf2d_ptr: *mut c_void = ptr::null_mut();
        let hr_dxgi =
            MFCreateDXGISurfaceBuffer(&IID_IUNKNOWN, ptr::null_mut(), 0, 0, &mut buf2d_ptr);
        assert_eq!(hr_dxgi, S_OK);
        assert!(!buf2d_ptr.is_null());
        {
            let mut view2d: *mut c_void = ptr::null_mut();
            let iid_2d = Guid::new(
                0x7DC9_D5F9,
                0x9ED9,
                0x44EC,
                [0x9B, 0xBF, 0x06, 0x00, 0xBB, 0x58, 0x9F, 0xBB],
            );
            let qi2: FnQi = vslot(buf2d_ptr, 0);
            assert_eq!(qi2(buf2d_ptr, &iid_2d, &mut view2d), S_OK);
            assert!(!view2d.is_null());
            let copy_from: FnMfBuf2dCopyFrom = vslot(view2d.cast::<MfComObject>(), 9);
            assert_eq!(copy_from(view2d.cast(), ptr::null(), 0), E_POINTER);
            assert_eq!(copy_from(view2d.cast(), raw_buf.as_ptr(), 0), S_OK);
            assert_eq!(release(view2d), 0);
            assert_eq!(release(buf2d_ptr), 0);
            assert_eq!(release(buf2d_ptr), 0);
        }
    }

    // 4. H.264 MP4 avcC track cap (1,000 tiny `trak` boxes capped at 256).
    let mut mp4 = Vec::with_capacity(8 + 1000 * 8);
    let moov_size = (8 + 1000 * 8) as u32;
    mp4.extend_from_slice(&moov_size.to_be_bytes());
    mp4.extend_from_slice(b"moov");
    for _ in 0..1000 {
        mp4.extend_from_slice(&8u32.to_be_bytes());
        mp4.extend_from_slice(b"trak");
    }
    let tracks = extract_mp4_avcc_configs(&mp4);
    assert!(
        tracks.len() <= 256,
        "expected track cap <= 256, got {}",
        tracks.len()
    );
}

// ============================================================================
// 4x 1,000-Case Deterministic Fuzz Harnesses
// ============================================================================

#[test]
fn fuzz_1000_d3d12_com_abi_and_descriptors() {
    let bridge = new_cpu_bridge("entry845_fuzz_d3d12");
    let dev = bridge.create_d3d12_device();
    let mut rng = SplitMix64(0x0845_D312_0001_2026);
    let scratch = [0xA5u8; 128];

    unsafe {
        let qi: FnQi = vslot(dev, 0);
        let addref: FnAddRef = vslot(dev, 1);
        let release: FnRelease = vslot(dev, 2);
        let create_alloc: FnD3d12CreateCmdAlloc = vslot(dev, 9);
        let create_cl: FnD3d12CreateCmdList = vslot(dev, 12);
        let create_heap: FnD3d12CreateDescHeap = vslot(dev, 14);
        let create_res: FnD3d12CreateCommittedRes = vslot(dev, 27);

        let mut alloc_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc_ptr),
            S_OK
        );
        let mut cl_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_cl(
                dev,
                0,
                0,
                alloc_ptr.cast(),
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
            ),
            S_OK
        );
        let cl = cl_ptr.cast::<GuestComObject>();
        let set_cmp_consts: FnD3d12ClSetRootConsts = vslot(cl, 36);
        let set_gfx_consts: FnD3d12ClSetRootConsts = vslot(cl, 37);
        let resolve_query: FnD3d12ClResolveQueryData = vslot(cl, 53);

        for case in 0..1000u64 {
            match case % 6 {
                0 => {
                    let target = bogus_com_ptr::<c_void>(rng.next_u64());
                    let mut out: *mut c_void = ptr::null_mut();
                    let out_ptr = if case % 12 == 0 {
                        bogus_ptr::<*mut c_void>(rng.next_u64())
                    } else {
                        &mut out
                    };
                    let _ = qi(target, bogus_ptr::<Guid>(rng.next_u64()), out_ptr);
                    let _ = addref(target);
                    let _ = release(target);
                }
                1 => {
                    let desc = D3d12DescriptorHeapDesc {
                        kind: rng.next_u32() % 8,
                        num_descriptors: if case % 10 == 0 {
                            u32::MAX
                        } else {
                            rng.next_u32() % 32
                        },
                        flags: rng.next_u32() & 3,
                        node_mask: rng.next_u32() & 1,
                    };
                    let mut h: *mut c_void = ptr::null_mut();
                    let hr = create_heap(dev, &desc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut h);
                    if hr == S_OK && !h.is_null() {
                        assert_eq!(release(h), 0);
                        assert_eq!(release(h), 0);
                    }
                }
                2 => {
                    let heap = D3d12HeapProperties {
                        kind: 1 + (rng.next_u32() % 4),
                        cpu_page_property: 0,
                        memory_pool_preference: 0,
                        creation_node_mask: 1,
                        visible_node_mask: 1,
                    };
                    let dim = rng.next_u32() % 6;
                    let rdesc = D3d12ResourceDesc {
                        dimension: dim,
                        alignment: 0,
                        width: if case % 15 == 0 {
                            u64::MAX
                        } else {
                            u64::from(rng.next_u32() % 256)
                        },
                        height: if case % 17 == 0 {
                            u32::MAX
                        } else {
                            rng.next_u32() % 64
                        },
                        depth_or_array_size: (rng.next_u32() % 8) as u16,
                        mip_levels: (rng.next_u32() % 16) as u16,
                        format: rng.next_u32() % 120,
                        sample_desc: DxgiSampleDesc {
                            count: 1 + (rng.next_u32() % 4),
                            quality: 0,
                        },
                        layout: rng.next_u32() % 3,
                        flags: rng.next_u32() & 0xF,
                    };
                    let mut r: *mut c_void = ptr::null_mut();
                    let hr = create_res(
                        dev,
                        &heap,
                        0,
                        &rdesc,
                        D3D12_RESOURCE_STATE_COMMON,
                        ptr::null(),
                        &IID_ID3D12_RESOURCE,
                        &mut r,
                    );
                    if hr == S_OK && !r.is_null() {
                        assert_eq!(release(r), 0);
                        assert_eq!(release(r), 0);
                    }
                }
                3 => {
                    let misalign = rng.next_usize(4);
                    let cnt = rng.next_u32() % 20;
                    let ptr_u32 = if case % 5 == 0 {
                        bogus_ptr::<u32>(rng.next_u64()).cast_const()
                    } else {
                        scratch.as_ptr().add(misalign).cast::<u32>()
                    };
                    set_gfx_consts(cl, rng.next_u32() % 8, cnt, ptr_u32, rng.next_u32() % 16);
                    set_cmp_consts(cl, rng.next_u32() % 8, cnt, ptr_u32, rng.next_u32() % 16);
                }
                4 => {
                    resolve_query(
                        cl,
                        bogus_ptr::<GuestComObject>(rng.next_u64()),
                        rng.next_u32() % 6,
                        rng.next_u32(),
                        rng.next_u32(),
                        bogus_ptr::<GuestComObject>(rng.next_u64()),
                        rng.next_u64(),
                    );
                }
                _ => {
                    let mut a: *mut c_void = ptr::null_mut();
                    let hr = create_alloc(
                        dev,
                        rng.next_u32() % 5,
                        &IID_ID3D12_COMMAND_ALLOCATOR,
                        &mut a,
                    );
                    if hr == S_OK && !a.is_null() {
                        assert_eq!(addref(a), 2);
                        assert_eq!(release(a), 1);
                        assert_eq!(release(a), 0);
                        assert_eq!(release(a), 0);
                    }
                }
            }
            let _ = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        }

        assert_eq!(release(cl_ptr), 0);
        assert_eq!(release(alloc_ptr), 0);
        assert_eq!(release(dev.cast()), 0);
    }
}

#[test]
fn fuzz_1000_d3d11_com_abi_and_resources() {
    let bridge = new_cpu_bridge("entry845_fuzz_d3d11");
    let (dev, ctx) = create_d3d11_device_with_bridge(&bridge, 0, 0xb000, 0, 1);
    let mut rng = SplitMix64(0x0845_D311_0002_2026);
    let scratch = [0u8; 128];

    unsafe {
        let qi: FnQi = vslot(dev, 0);
        let addref: FnAddRef = vslot(dev, 1);
        let release: FnRelease = vslot(dev, 2);
        let create_buf: FnD3d11CreateBuffer = vslot(dev, 3);
        let create_t2d: FnD3d11CreateTex2D = vslot(dev, 5);
        let create_t3d: FnD3d11CreateTex3D = vslot(dev, 6);
        let vs_set_cbs: FnD3d11CtxSetCbs = vslot(ctx, 7);
        let ia_set_vbs: FnD3d11CtxIaSetVbs = vslot(ctx, 18);
        let om_set_rtvs: FnD3d11CtxOmSetRtvs = vslot(ctx, 33);

        for case in 0..1000u64 {
            match case % 6 {
                0 => {
                    let target = bogus_com_ptr::<c_void>(rng.next_u64());
                    let mut out: *mut c_void = ptr::null_mut();
                    let _ = qi(target, bogus_ptr::<Guid>(rng.next_u64()), &mut out);
                    let _ = addref(target);
                    let _ = release(target);
                }
                1 => {
                    let desc = D3d11BufferDesc {
                        byte_width: if case % 11 == 0 {
                            u32::MAX
                        } else {
                            rng.next_u32() % 4096
                        },
                        usage: rng.next_u32() % 5,
                        bind_flags: rng.next_u32() & 0xFF,
                        cpu_access_flags: rng.next_u32() & 0x30000,
                        misc_flags: rng.next_u32() & 0xFF,
                        structure_byte_stride: rng.next_u32() % 64,
                    };
                    let mut out: *mut c_void = ptr::null_mut();
                    let hr = create_buf(dev, &desc, ptr::null(), &mut out);
                    if hr == S_OK && !out.is_null() {
                        assert_eq!(release(out), 0);
                        assert_eq!(release(out), 0);
                    }
                }
                2 => {
                    let desc = D3d11Texture2dDesc {
                        width: if case % 13 == 0 {
                            u32::MAX
                        } else {
                            rng.next_u32() % 64
                        },
                        height: if case % 17 == 0 {
                            u32::MAX
                        } else {
                            rng.next_u32() % 64
                        },
                        mip_levels: rng.next_u32() % 16,
                        array_size: rng.next_u32() % 8,
                        format: rng.next_u32() % 100,
                        sample_desc: DxgiSampleDesc {
                            count: 1 + (rng.next_u32() % 4),
                            quality: 0,
                        },
                        usage: rng.next_u32() % 4,
                        bind_flags: rng.next_u32() & 0xFF,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                    };
                    let mut out: *mut c_void = ptr::null_mut();
                    let hr = create_t2d(dev, &desc, ptr::null(), &mut out);
                    if hr == S_OK && !out.is_null() {
                        assert_eq!(release(out), 0);
                        assert_eq!(release(out), 0);
                    }
                }
                3 => {
                    let desc = D3d11Texture3dDesc {
                        width: if case % 13 == 0 {
                            u32::MAX
                        } else {
                            rng.next_u32() % 32
                        },
                        height: rng.next_u32() % 32,
                        depth: if case % 19 == 0 {
                            u32::MAX
                        } else {
                            rng.next_u32() % 16
                        },
                        mip_levels: rng.next_u32() % 12,
                        format: rng.next_u32() % 100,
                        usage: rng.next_u32() % 4,
                        bind_flags: rng.next_u32() & 0xFF,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                    };
                    let mut out: *mut c_void = ptr::null_mut();
                    let hr = create_t3d(dev, &desc, ptr::null(), &mut out);
                    if hr == S_OK && !out.is_null() {
                        assert_eq!(release(out), 0);
                        assert_eq!(release(out), 0);
                    }
                }
                4 => {
                    let mis = rng.next_usize(7);
                    let u_ptrs = if case % 4 == 0 {
                        bogus_ptr::<*mut D3d11ComObject>(rng.next_u64()).cast_const()
                    } else {
                        scratch.as_ptr().add(mis).cast::<*mut D3d11ComObject>()
                    };
                    let u_u32s = scratch.as_ptr().add(mis).cast::<u32>();
                    vs_set_cbs(ctx, rng.next_u32() % 20, rng.next_u32() % 6, u_ptrs);
                    ia_set_vbs(
                        ctx,
                        rng.next_u32() % 40,
                        rng.next_u32() % 4,
                        u_ptrs,
                        u_u32s,
                        u_u32s,
                    );
                    om_set_rtvs(ctx, rng.next_u32() % 10, u_ptrs, bogus_ptr(rng.next_u64()));
                }
                _ => {
                    let mis = rng.next_usize(4);
                    let fl_ptr = if case % 3 == 0 {
                        bogus_ptr::<u32>(rng.next_u64()).cast_const()
                    } else {
                        scratch.as_ptr().add(mis).cast::<u32>()
                    };
                    let mut d_out: *mut c_void = ptr::null_mut();
                    let mut c_out: *mut c_void = ptr::null_mut();
                    let hr = hle_d3d11_create_device(
                        bogus_ptr(rng.next_u64()),
                        rng.next_u32() % 4,
                        ptr::null_mut(),
                        0,
                        fl_ptr,
                        rng.next_u32() % 20,
                        7,
                        if case % 5 == 0 {
                            bogus_ptr(rng.next_u64())
                        } else {
                            &mut d_out
                        },
                        ptr::null_mut(),
                        &mut c_out,
                    );
                    if hr == S_OK {
                        if !c_out.is_null() {
                            assert_eq!(release(c_out), 0);
                        }
                        if !d_out.is_null() {
                            assert_eq!(release(d_out), 0);
                        }
                    }
                }
            }
        }

        assert_eq!(release(ctx.cast()), 0);
        assert_eq!(release(dev.cast()), 0);
    }
}

#[test]
fn fuzz_1000_dwrite_com_sfnt_and_text_layout() {
    let mut rng = SplitMix64(0x0845_D217_0003_2026);
    unsafe {
        let mut fac: *mut c_void = ptr::null_mut();
        assert_eq!(
            hle_dwrite_create_factory(DWRITE_FACTORY_TYPE_SHARED, &IID_IDWRITE_FACTORY, &mut fac),
            S_OK
        );
        let qi: FnQi = vslot(fac, 0);
        let addref: FnAddRef = vslot(fac, 1);
        let release: FnRelease = vslot(fac, 2);
        let create_tf: FnDwCreateTextFormat = vslot(fac, 15);
        let create_tl: FnDwCreateTextLayout = vslot(fac, 18);

        let fam = utf16_nul("Segoe UI");
        let loc = utf16_nul("en-US");
        let mut tf: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_tf(
                fac,
                fam.as_ptr(),
                ptr::null_mut(),
                DWRITE_FONT_WEIGHT_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                14.0,
                loc.as_ptr(),
                &mut tf,
            ),
            S_OK
        );

        let mut sfnt_buf = vec![0u8; 512];
        for case in 0..1000u64 {
            match case % 5 {
                0 => {
                    let target = bogus_com_ptr::<c_void>(rng.next_u64());
                    let mut out: *mut c_void = ptr::null_mut();
                    let _ = qi(target, bogus_ptr::<Guid>(rng.next_u64()), &mut out);
                    let _ = addref(target);
                    let _ = release(target);
                }
                1 => {
                    let len = rng.next_usize(sfnt_buf.len());
                    rng.fill_bytes(&mut sfnt_buf[..len]);
                    if len >= 4 && case % 2 == 0 {
                        let magics: [&[u8; 4]; 4] =
                            [b"\x00\x01\x00\x00", b"OTTO", b"ttcf", b"true"];
                        sfnt_buf[..4].copy_from_slice(magics[(case as usize / 2) % 4]);
                    }
                    let _ = analyze_sfnt_header(&sfnt_buf[..len]);
                    let _ = parse_sfnt_font(Arc::new(sfnt_buf[..len].to_vec()), rng.next_u32() % 4);
                }
                2 => {
                    let n = rng.next_usize(64);
                    let mut units: Vec<u16> = (0..n).map(|_| rng.next_u32() as u16).collect();
                    let w = match case % 7 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        3 => -10.0,
                        _ => (rng.next_u32() % 500) as f32,
                    };
                    let h = if case % 11 == 0 {
                        f32::NAN
                    } else {
                        (rng.next_u32() % 300) as f32
                    };
                    let mut tl: *mut c_void = ptr::null_mut();
                    let hr = create_tl(fac, units.as_ptr(), units.len() as u32, tf, w, h, &mut tl);
                    if hr == S_OK && !tl.is_null() {
                        let get_lines: FnDwTlGetLineMetrics = vslot(tl, 59);
                        let get_metrics: FnDwTlGetMetrics = vslot(tl, 60);
                        let hit_pt: FnDwTlHitTestPoint = vslot(tl, 64);
                        let hit_pos: FnDwTlHitTestTextPos = vslot(tl, 65);
                        let hit_rng: FnDwTlHitTestTextRange = vslot(tl, 66);

                        let mut tm = DwriteTextMetrics::default();
                        let _ = get_metrics(tl, &mut tm);
                        let mut lines = [DwriteLineMetrics::default(); 4];
                        let mut actual = 0u32;
                        let _ = get_lines(tl, lines.as_mut_ptr(), 4, &mut actual);
                        let mut trailing = 0i32;
                        let mut inside = 0i32;
                        let mut hm = DwriteHitTestMetrics::default();
                        let _ = hit_pt(
                            tl,
                            (rng.next_u32() % 1000) as f32 - 500.0,
                            10.0,
                            &mut trailing,
                            &mut inside,
                            &mut hm,
                        );
                        let mut px = 0.0f32;
                        let mut py = 0.0f32;
                        let _ = hit_pos(
                            tl,
                            rng.next_u32() % 128,
                            (rng.next_u32() & 1) as i32,
                            &mut px,
                            &mut py,
                            &mut hm,
                        );
                        let mut hms = [DwriteHitTestMetrics::default(); 4];
                        let mut cnt = 0u32;
                        let _ = hit_rng(
                            tl,
                            rng.next_u32() % 128,
                            rng.next_u32() % 128,
                            0.0,
                            0.0,
                            hms.as_mut_ptr(),
                            4,
                            &mut cnt,
                        );

                        assert_eq!(release(tl), 0);
                        assert_eq!(release(tl), 0);
                    }
                    units.clear();
                }
                3 => {
                    let mut bad_tl: *mut c_void = ptr::null_mut();
                    let _ = create_tl(
                        fac,
                        bogus_ptr::<u16>(rng.next_u64()).cast_const(),
                        rng.next_u32(),
                        if case % 2 == 0 {
                            tf
                        } else {
                            bogus_ptr(rng.next_u64())
                        },
                        100.0,
                        100.0,
                        &mut bad_tl,
                    );
                }
                _ => {
                    let mut out_tf: *mut c_void = ptr::null_mut();
                    let hr = create_tf(
                        fac,
                        if case % 2 == 0 {
                            fam.as_ptr()
                        } else {
                            bogus_ptr::<u16>(rng.next_u64()).cast_const()
                        },
                        bogus_ptr(rng.next_u64()),
                        rng.next_u32(),
                        rng.next_u32(),
                        rng.next_u32(),
                        if case % 3 == 0 { f32::NAN } else { 12.0 },
                        loc.as_ptr(),
                        &mut out_tf,
                    );
                    if hr == S_OK && !out_tf.is_null() {
                        assert_eq!(release(out_tf), 0);
                        assert_eq!(release(out_tf), 0);
                    }
                }
            }
        }

        assert_eq!(release(tf), 0);
        assert_eq!(release(fac), 0);
    }
}

#[test]
fn fuzz_1000_mfplat_com_and_h264_bitstream() {
    let mut rng = SplitMix64(0x0845_4F26_0004_2026);
    let mut raw_buf = [0u8; 256];
    let mut decoder = H264Decoder::new();

    unsafe {
        let mut attr: *mut MfComObject = ptr::null_mut();
        assert_eq!(mf_create_attributes(&mut attr, 4), S_OK);
        let qi: FnQi = vslot(attr, 0);
        let addref: FnAddRef = vslot(attr, 1);
        let release: FnRelease = vslot(attr, 2);
        let set_u32: FnMfAttrSetU32 = vslot(attr, 21);
        let get_u32: FnMfAttrGetU32 = vslot(attr, 7);
        let set_str: FnMfAttrSetString = vslot(attr, 25);
        let get_str: FnMfAttrGetString = vslot(attr, 12);
        let set_blob: FnMfAttrSetBlob = vslot(attr, 26);

        for case in 0..1000u64 {
            match case % 6 {
                0 => {
                    let target = bogus_com_ptr::<c_void>(rng.next_u64());
                    let mut out: *mut c_void = ptr::null_mut();
                    let _ = qi(target, &IID_IMF_ATTRIBUTES, &mut out);
                    let _ = addref(target);
                    let _ = release(target);
                }
                1 => {
                    let key = Guid::new(rng.next_u32(), 1, 2, [0, 1, 2, 3, 4, 5, 6, 7]);
                    let _ = set_u32(attr, &key, rng.next_u32());
                    let mut v = 0u32;
                    let _ = get_u32(
                        attr,
                        &key,
                        if case % 5 == 0 {
                            bogus_ptr(rng.next_u64())
                        } else {
                            &mut v
                        },
                    );
                    let s = utf16_nul("fuzz");
                    let _ = set_str(attr, &key, s.as_ptr());
                    let mis = rng.next_usize(4);
                    let mut cch = 0u32;
                    let _ = get_str(
                        attr,
                        &key,
                        raw_buf.as_mut_ptr().add(mis).cast::<u16>(),
                        16,
                        &mut cch,
                    );
                    let _ = set_blob(
                        attr,
                        &key,
                        if case % 4 == 0 {
                            bogus_ptr::<u8>(rng.next_u64()).cast_const()
                        } else {
                            raw_buf.as_ptr()
                        },
                        if case % 7 == 0 {
                            u32::MAX
                        } else {
                            rng.next_u32() % 64
                        },
                    );
                }
                2 => {
                    let mut mb: *mut MfComObject = ptr::null_mut();
                    let cap = if case % 9 == 0 {
                        u32::MAX
                    } else {
                        rng.next_u32() % 1024
                    };
                    let hr = if case % 2 == 0 {
                        mf_create_memory_buffer(cap, &mut mb)
                    } else {
                        mf_create_aligned_memory_buffer(cap, rng.next_u32() % 64, &mut mb)
                    };
                    if hr == S_OK && !mb.is_null() {
                        let lock: FnMfBufLock = vslot(mb, 3);
                        let unlock: FnMfBufUnlock = vslot(mb, 4);
                        let set_len: FnMfBufSetCurLen = vslot(mb, 6);
                        let mut p: *mut u8 = ptr::null_mut();
                        let mut max_l = 0u32;
                        let mut cur_l = 0u32;
                        if lock(mb, &mut p, &mut max_l, &mut cur_l) == S_OK {
                            let _ = unlock(mb);
                        }
                        let _ = set_len(mb, rng.next_u32());
                        let mut q: *mut c_void = ptr::null_mut();
                        if qi(mb.cast(), &IID_IMF_MEDIA_BUFFER, &mut q) == S_OK && !q.is_null() {
                            assert_eq!(release(q), 1);
                        }
                        assert_eq!(release(mb.cast()), 0);
                        assert_eq!(release(mb.cast()), 0);
                    }
                }
                3 => {
                    let mut smp: *mut MfComObject = ptr::null_mut();
                    let mut mt: *mut MfComObject = ptr::null_mut();
                    assert_eq!(mf_create_sample(&mut smp), S_OK);
                    assert_eq!(mf_create_media_type(&mut mt), S_OK);
                    let mut q: *mut c_void = ptr::null_mut();
                    assert_eq!(qi(smp.cast(), &IID_IMF_SAMPLE, &mut q), S_OK);
                    assert_eq!(release(q), 1);
                    assert_eq!(release(smp.cast()), 0);
                    assert_eq!(release(smp.cast()), 0);
                    assert_eq!(release(mt.cast()), 0);
                    assert_eq!(release(mt.cast()), 0);
                }
                4 => {
                    // H.264 Annex-B / RBSP / SPS / PPS / AVCC / MP4 fuzzing
                    let len = rng.next_usize(raw_buf.len());
                    rng.fill_bytes(&mut raw_buf[..len]);
                    if len >= 6 && case % 2 == 0 {
                        raw_buf[0..4].copy_from_slice(&[0, 0, 0, 1]);
                        raw_buf[4] = match case % 10 {
                            0 => 0x67, // SPS
                            2 => 0x68, // PPS
                            4 => 0x65, // IDR slice
                            6 => 0x41, // non-IDR slice
                            _ => raw_buf[4],
                        };
                    }
                    let slice = &raw_buf[..len];
                    let _ = split_annex_b_nals(slice);
                    let _ = unescape_rbsp(slice);
                    let _ = AvccConfig::parse(slice);
                    let _ = split_length_prefixed_nals(slice, 1 + (rng.next_usize(5)));
                    let _ = extract_mp4_avcc_configs(slice);
                    let _ = Sps::parse(slice);
                    let _ = Pps::parse(slice);
                    let _ = parse_annex_b_h264(slice);
                }
                _ => {
                    // H264Decoder stateful fuzzing with Annex-B framed mutated NALs
                    let len = 5 + rng.next_usize(raw_buf.len() - 5);
                    rng.fill_bytes(&mut raw_buf[..len]);
                    raw_buf[0..4].copy_from_slice(&[0, 0, 0, 1]);
                    let nal_types = [0x67u8, 0x68, 0x65, 0x41, 0x06, 0x09];
                    raw_buf[4] = nal_types[rng.next_usize(nal_types.len())];
                    let _ = decoder.decode_annex_b_au(&raw_buf[..len]);
                    if case % 50 == 0 {
                        decoder.reset();
                    }
                }
            }
        }

        assert_eq!(release(attr.cast()), 0);
        assert_eq!(release(attr.cast()), 0);
        let _ = E_POINTER;
    }
}
