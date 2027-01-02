use super::*;
use crate::runtime::SimulatedRhiDevice;
use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_rhi::build_m4_3d_scene_mesh;

#[cfg(target_arch = "x86_64")]
unsafe fn vslot<T: Copy>(obj: *mut GuestComObject, index: usize) -> T {
    let vtbl = (*obj).lp_vtbl;
    let p = *vtbl.add(index);
    std::mem::transmute_copy(&p)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn vslot<T: Copy>(obj: *mut GuestComObject, index: usize) -> T {
    let vtbl = (*obj).lp_vtbl;
    let p = *vtbl.add(index);
    std::mem::transmute_copy(&p)
}

#[cfg(target_arch = "x86_64")]
type AbiFnQI = unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnQI = unsafe extern "system" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnAddRef = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnAddRef = unsafe extern "system" fn(*mut GuestComObject) -> u32;

#[cfg(target_arch = "x86_64")]
type AbiFnEnumAdapters1 =
    unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnEnumAdapters1 =
    unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnGetDesc1 = unsafe extern "win64" fn(*mut GuestComObject, *mut DxgiAdapterDesc1) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnGetDesc1 = unsafe extern "system" fn(*mut GuestComObject, *mut DxgiAdapterDesc1) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnQueryVram =
    unsafe extern "win64" fn(*mut GuestComObject, u32, u32, *mut DxgiQueryVideoMemoryInfo) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnQueryVram =
    unsafe extern "system" fn(*mut GuestComObject, u32, u32, *mut DxgiQueryVideoMemoryInfo) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnCreateQueue = unsafe extern "win64" fn(
    *mut GuestComObject,
    *const D3d12CommandQueueDesc,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCreateQueue = unsafe extern "system" fn(
    *mut GuestComObject,
    *const D3d12CommandQueueDesc,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnCreateScHwnd = unsafe extern "win64" fn(
    *mut GuestComObject,
    *mut GuestComObject,
    u64,
    *const DxgiSwapChainDesc1,
    *const c_void,
    *mut c_void,
    *mut *mut GuestComObject,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCreateScHwnd = unsafe extern "system" fn(
    *mut GuestComObject,
    *mut GuestComObject,
    u64,
    *const DxgiSwapChainDesc1,
    *const c_void,
    *mut c_void,
    *mut *mut GuestComObject,
) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnCreateScCore = unsafe extern "win64" fn(
    *mut GuestComObject,
    *mut GuestComObject,
    *mut c_void,
    *const DxgiSwapChainDesc1,
    *mut c_void,
    *mut *mut GuestComObject,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCreateScCore = unsafe extern "system" fn(
    *mut GuestComObject,
    *mut GuestComObject,
    *mut c_void,
    *const DxgiSwapChainDesc1,
    *mut c_void,
    *mut *mut GuestComObject,
) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnResizeBuffers =
    unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnResizeBuffers =
    unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnGetBbIdx = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnGetBbIdx = unsafe extern "system" fn(*mut GuestComObject) -> u32;

#[cfg(target_arch = "x86_64")]
type AbiFnGetBuffer = unsafe extern "win64" fn(
    *mut GuestComObject,
    u32,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnGetBuffer = unsafe extern "system" fn(
    *mut GuestComObject,
    u32,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnPresent = unsafe extern "win64" fn(*mut GuestComObject, u32, u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnPresent = unsafe extern "system" fn(*mut GuestComObject, u32, u32) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnCreateAlloc = unsafe extern "win64" fn(
    *mut GuestComObject,
    u32,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCreateAlloc = unsafe extern "system" fn(
    *mut GuestComObject,
    u32,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnCreateDescHeap = unsafe extern "win64" fn(
    *mut GuestComObject,
    *const D3d12DescriptorHeapDesc,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCreateDescHeap = unsafe extern "system" fn(
    *mut GuestComObject,
    *const D3d12DescriptorHeapDesc,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnGetDescInc = unsafe extern "win64" fn(*mut GuestComObject, u32) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnGetDescInc = unsafe extern "system" fn(*mut GuestComObject, u32) -> u32;

#[cfg(target_arch = "x86_64")]
type AbiFnHeapCpuStart = unsafe extern "win64" fn(
    *mut GuestComObject,
    *mut D3d12CpuDescriptorHandle,
) -> *mut D3d12CpuDescriptorHandle;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnHeapCpuStart = unsafe extern "system" fn(
    *mut GuestComObject,
    *mut D3d12CpuDescriptorHandle,
) -> *mut D3d12CpuDescriptorHandle;

#[cfg(target_arch = "x86_64")]
type AbiFnCreateRtv = unsafe extern "win64" fn(
    *mut GuestComObject,
    *mut GuestComObject,
    *const c_void,
    D3d12CpuDescriptorHandle,
);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCreateRtv = unsafe extern "system" fn(
    *mut GuestComObject,
    *mut GuestComObject,
    *const c_void,
    D3d12CpuDescriptorHandle,
);

#[cfg(target_arch = "x86_64")]
type AbiFnCreateRootSig = unsafe extern "win64" fn(
    *mut GuestComObject,
    u32,
    *const u8,
    usize,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCreateRootSig = unsafe extern "system" fn(
    *mut GuestComObject,
    u32,
    *const u8,
    usize,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnCreateGfxPso = unsafe extern "win64" fn(
    *mut GuestComObject,
    *const D3d12GraphicsPipelineStateDesc,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCreateGfxPso = unsafe extern "system" fn(
    *mut GuestComObject,
    *const D3d12GraphicsPipelineStateDesc,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnCreateCommitted = unsafe extern "win64" fn(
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
type AbiFnCreateCommitted = unsafe extern "system" fn(
    *mut GuestComObject,
    *const D3d12HeapProperties,
    u32,
    *const D3d12ResourceDesc,
    u32,
    *const c_void,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnResMap =
    unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Range, *mut *mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnResMap =
    unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12Range, *mut *mut c_void) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnResUnmap = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Range);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnResUnmap = unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12Range);

#[cfg(target_arch = "x86_64")]
type AbiFnResGpuVa = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnResGpuVa = unsafe extern "system" fn(*mut GuestComObject) -> u64;

#[cfg(target_arch = "x86_64")]
type AbiFnCreateCmdList = unsafe extern "win64" fn(
    *mut GuestComObject,
    u32,
    u32,
    *mut GuestComObject,
    *mut GuestComObject,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCreateCmdList = unsafe extern "system" fn(
    *mut GuestComObject,
    u32,
    u32,
    *mut GuestComObject,
    *mut GuestComObject,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnCreateFence = unsafe extern "win64" fn(
    *mut GuestComObject,
    u64,
    u32,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCreateFence = unsafe extern "system" fn(
    *mut GuestComObject,
    u64,
    u32,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnClReset =
    unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject, *mut GuestComObject) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnClReset =
    unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject, *mut GuestComObject) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnBarrier = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12ResourceBarrier);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnBarrier =
    unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12ResourceBarrier);

#[cfg(target_arch = "x86_64")]
type AbiFnViewports = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Viewport);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnViewports = unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12Viewport);

#[cfg(target_arch = "x86_64")]
type AbiFnScissors = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Rect);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnScissors = unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12Rect);

#[cfg(target_arch = "x86_64")]
type AbiFnOmSetRts = unsafe extern "win64" fn(
    *mut GuestComObject,
    u32,
    *const D3d12CpuDescriptorHandle,
    i32,
    *const D3d12CpuDescriptorHandle,
);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnOmSetRts = unsafe extern "system" fn(
    *mut GuestComObject,
    u32,
    *const D3d12CpuDescriptorHandle,
    i32,
    *const D3d12CpuDescriptorHandle,
);

#[cfg(target_arch = "x86_64")]
type AbiFnClearRtv = unsafe extern "win64" fn(
    *mut GuestComObject,
    D3d12CpuDescriptorHandle,
    *const [f32; 4],
    u32,
    *const D3d12Rect,
);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnClearRtv = unsafe extern "system" fn(
    *mut GuestComObject,
    D3d12CpuDescriptorHandle,
    *const [f32; 4],
    u32,
    *const D3d12Rect,
);

#[cfg(target_arch = "x86_64")]
type AbiFnSetObj = unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnSetObj = unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject);

#[cfg(target_arch = "x86_64")]
type AbiFnSetTopo = unsafe extern "win64" fn(*mut GuestComObject, u32);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnSetTopo = unsafe extern "system" fn(*mut GuestComObject, u32);

#[cfg(target_arch = "x86_64")]
type AbiFnSetVbs =
    unsafe extern "win64" fn(*mut GuestComObject, u32, u32, *const D3d12VertexBufferView);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnSetVbs =
    unsafe extern "system" fn(*mut GuestComObject, u32, u32, *const D3d12VertexBufferView);

#[cfg(target_arch = "x86_64")]
type AbiFnSetIb = unsafe extern "win64" fn(*mut GuestComObject, *const D3d12IndexBufferView);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnSetIb = unsafe extern "system" fn(*mut GuestComObject, *const D3d12IndexBufferView);

#[cfg(target_arch = "x86_64")]
type AbiFnDrawInstanced = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnDrawInstanced = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32, u32);

#[cfg(target_arch = "x86_64")]
type AbiFnDrawIndexed = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, i32, u32);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnDrawIndexed = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32, i32, u32);

#[cfg(target_arch = "x86_64")]
type AbiFnDispatch = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnDispatch = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32);

#[cfg(target_arch = "x86_64")]
type AbiFnQueueExec =
    unsafe extern "win64" fn(*mut GuestComObject, u32, *const *mut GuestComObject);
#[cfg(not(target_arch = "x86_64"))]
type AbiFnQueueExec =
    unsafe extern "system" fn(*mut GuestComObject, u32, *const *mut GuestComObject);

#[cfg(target_arch = "x86_64")]
type AbiFnQueueSignal =
    unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject, u64) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnQueueSignal =
    unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject, u64) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnFenceCompleted = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnFenceCompleted = unsafe extern "system" fn(*mut GuestComObject) -> u64;

#[cfg(target_arch = "x86_64")]
type AbiFnFenceEvent = unsafe extern "win64" fn(*mut GuestComObject, u64, *mut c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnFenceEvent = unsafe extern "system" fn(*mut GuestComObject, u64, *mut c_void) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnBlobPtr = unsafe extern "win64" fn(*mut GuestComObject) -> *mut c_void;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnBlobPtr = unsafe extern "system" fn(*mut GuestComObject) -> *mut c_void;

#[cfg(target_arch = "x86_64")]
type AbiFnBlobSize = unsafe extern "win64" fn(*mut GuestComObject) -> usize;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnBlobSize = unsafe extern "system" fn(*mut GuestComObject) -> usize;

#[test]
fn d3d12_com_full_vtable_lifecycle_zero_leaks_and_vram_telemetry() {
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-com-test",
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
    let budget = sim.query_memory_budget().unwrap();
    let thr = Arc::new(ThreadingRuntime::new(Arc::new(AtomicU64::new(100))));
    let bridge = D3D12ComBridge::new(caps, budget, None, Some(Arc::clone(&thr)), rec.clone())
        .expect("bridge");

    unsafe {
        let factory = bridge.create_dxgi_factory4();
        let mut adapter1: *mut GuestComObject = ptr::null_mut();
        let f_enum: AbiFnEnumAdapters1 = vslot(factory, 12);
        assert_eq!(f_enum(factory, 0, &mut adapter1), S_OK);
        assert!(!adapter1.is_null());

        // QueryInterface -> IDXGIAdapter3 + bad IID check
        let f_qi: AbiFnQI = vslot(adapter1, 0);
        let mut adapter3: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_qi(adapter1, &IID_IDXGI_ADAPTER3, (&raw mut adapter3).cast()),
            S_OK
        );
        let mut bad: *mut c_void = ptr::null_mut();
        assert_eq!(f_qi(adapter1, &IID_ID3D12_DEVICE, &mut bad), E_NOINTERFACE);
        assert!(bad.is_null());

        let mut ad_desc = DxgiAdapterDesc1 {
            description: [0; 128],
            vendor_id: 0,
            device_id: 0,
            sub_sys_id: 0,
            revision: 0,
            dedicated_video_memory: 0,
            dedicated_system_memory: 0,
            shared_system_memory: 0,
            adapter_luid: DxgiLuid::default(),
            flags: 0,
        };
        let f_desc1: AbiFnGetDesc1 = vslot(adapter3, 10);
        assert_eq!(f_desc1(adapter3, &mut ad_desc), S_OK);
        assert_eq!(ad_desc.dedicated_video_memory, 8 * 1024 * 1024 * 1024);

        let mut mem_info = DxgiQueryVideoMemoryInfo::default();
        let f_qvmi: AbiFnQueryVram = vslot(adapter3, 14);
        assert_eq!(
            f_qvmi(adapter3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut mem_info),
            S_OK
        );
        assert_eq!(mem_info.budget, 8 * 1024 * 1024 * 1024);

        let device = bridge.create_d3d12_device();
        let q_desc = D3d12CommandQueueDesc::default();
        let mut queue: *mut GuestComObject = ptr::null_mut();
        let f_cq: AbiFnCreateQueue = vslot(device, 8);
        assert_eq!(
            f_cq(device, &q_desc, &IID_ID3D12_COMMAND_QUEUE, &mut queue),
            S_OK
        );

        // Swapchain via CreateSwapChainForHwnd + ResizeBuffers + CreateSwapChainForCoreWindow
        let sc_desc = DxgiSwapChainDesc1 {
            width: 640,
            height: 360,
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
        let mut sc1: *mut GuestComObject = ptr::null_mut();
        let f_sc_hwnd: AbiFnCreateScHwnd = vslot(factory, 15);
        assert_eq!(
            f_sc_hwnd(
                factory,
                queue,
                0x10001,
                &sc_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc1
            ),
            S_OK
        );
        let f_resize: AbiFnResizeBuffers = vslot(sc1, 13);
        assert_eq!(
            f_resize(sc1, 2, 1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            S_OK
        );

        let mut sc_core: *mut GuestComObject = ptr::null_mut();
        let f_sc_core: AbiFnCreateScCore = vslot(factory, 16);
        assert_eq!(
            f_sc_core(
                factory,
                queue,
                0x1234 as *mut c_void,
                &sc_desc,
                ptr::null_mut(),
                &mut sc_core
            ),
            S_OK
        );

        let f_bb_idx: AbiFnGetBbIdx = vslot(sc1, 36);
        let bb_idx = f_bb_idx(sc1);
        assert_eq!(bb_idx, 0);
        let mut rt_res: *mut GuestComObject = ptr::null_mut();
        let f_get_buf: AbiFnGetBuffer = vslot(sc1, 9);
        assert_eq!(
            f_get_buf(sc1, bb_idx, &IID_ID3D12_RESOURCE, &mut rt_res),
            S_OK
        );

        let mut rtv_heap: *mut GuestComObject = ptr::null_mut();
        let f_heap: AbiFnCreateDescHeap = vslot(device, 14);
        let heap_desc = D3d12DescriptorHeapDesc {
            kind: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 2,
            flags: 0,
            node_mask: 0,
        };
        assert_eq!(
            f_heap(
                device,
                &heap_desc,
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut rtv_heap
            ),
            S_OK
        );
        let f_inc: AbiFnGetDescInc = vslot(device, 15);
        assert_eq!(f_inc(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV), 32);

        let mut rtv_handle = D3d12CpuDescriptorHandle::default();
        let f_cpu_start: AbiFnHeapCpuStart = vslot(rtv_heap, 9);
        f_cpu_start(rtv_heap, &mut rtv_handle);
        let f_rtv: AbiFnCreateRtv = vslot(device, 20);
        f_rtv(device, rt_res, ptr::null(), rtv_handle);

        let blob = bridge.serialize_root_signature_blob(1);
        let f_blob_ptr: AbiFnBlobPtr = vslot(blob, 3);
        let f_blob_sz: AbiFnBlobSize = vslot(blob, 4);
        let bptr = f_blob_ptr(blob) as *const u8;
        let bsz = f_blob_sz(blob);
        assert!(bsz >= 8);

        let mut root_sig: *mut GuestComObject = ptr::null_mut();
        let f_rs: AbiFnCreateRootSig = vslot(device, 16);
        assert_eq!(
            f_rs(
                device,
                0,
                bptr,
                bsz,
                &IID_ID3D12_ROOT_SIGNATURE,
                &mut root_sig
            ),
            S_OK
        );

        let mut pso_desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
        pso_desc.p_root_signature = root_sig;
        pso_desc.num_render_targets = 1;
        pso_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut pso: *mut GuestComObject = ptr::null_mut();
        let f_pso: AbiFnCreateGfxPso = vslot(device, 10);
        assert_eq!(
            f_pso(device, &pso_desc, &IID_ID3D12_PIPELINE_STATE, &mut pso),
            S_OK
        );

        // Upload vertex buffer via CreateCommittedResource + Map + Unmap + GetGPUVirtualAddress
        let (base_v, base_i) = build_m4_3d_scene_mesh(1280, 720);
        let expanded_v: Vec<Vertex3d> = base_i.iter().map(|&idx| base_v[idx as usize]).collect();
        let vb_bytes = expanded_v.len() * size_of::<Vertex3d>();
        let hp = D3d12HeapProperties {
            kind: 2,
            ..Default::default()
        };
        let res_desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: vb_bytes as u64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 1,
            flags: 0,
        };
        let mut vb_res: *mut GuestComObject = ptr::null_mut();
        let f_res: AbiFnCreateCommitted = vslot(device, 27);
        assert_eq!(
            f_res(
                device,
                &hp,
                0,
                &res_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut vb_res
            ),
            S_OK
        );
        let mut mapped: *mut c_void = ptr::null_mut();
        let f_map: AbiFnResMap = vslot(vb_res, 8);
        assert_eq!(f_map(vb_res, 0, ptr::null(), &mut mapped), S_OK);
        let src_raw = std::slice::from_raw_parts(expanded_v.as_ptr().cast::<u8>(), vb_bytes);
        ptr::copy_nonoverlapping(src_raw.as_ptr(), mapped.cast::<u8>(), vb_bytes);
        let f_unmap: AbiFnResUnmap = vslot(vb_res, 9);
        f_unmap(vb_res, 0, ptr::null());
        let f_gpu_va: AbiFnResGpuVa = vslot(vb_res, 11);
        let vb_va = f_gpu_va(vb_res);
        assert!(vb_va != 0);

        let mut cmd_alloc: *mut GuestComObject = ptr::null_mut();
        let f_ca: AbiFnCreateAlloc = vslot(device, 9);
        assert_eq!(
            f_ca(device, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut cmd_alloc),
            S_OK
        );

        let mut cmd_list: *mut GuestComObject = ptr::null_mut();
        let f_cl: AbiFnCreateCmdList = vslot(device, 12);
        assert_eq!(
            f_cl(
                device,
                0,
                0,
                cmd_alloc,
                pso,
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut cmd_list
            ),
            S_OK
        );

        let b1 = D3d12ResourceBarrier {
            kind: 0,
            flags: 0,
            transition: D3d12ResourceTransitionBarrier {
                p_resource: rt_res,
                subresource: u32::MAX,
                state_before: D3D12_RESOURCE_STATE_PRESENT,
                state_after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
        };
        let b2 = D3d12ResourceBarrier {
            kind: 0,
            flags: 0,
            transition: D3d12ResourceTransitionBarrier {
                p_resource: rt_res,
                subresource: u32::MAX,
                state_before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                state_after: D3D12_RESOURCE_STATE_PRESENT,
            },
        };
        let vp = D3d12Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3d12Rect {
            left: 0,
            top: 0,
            right: 1280,
            bottom: 720,
        };
        let vbv = D3d12VertexBufferView {
            buffer_location: vb_va,
            size_in_bytes: vb_bytes as u32,
            stride_in_bytes: size_of::<Vertex3d>() as u32,
        };
        let clear = [0.06f32, 0.08, 0.14, 1.0];

        let f_bar: AbiFnBarrier = vslot(cmd_list, 26);
        let f_vp: AbiFnViewports = vslot(cmd_list, 21);
        let f_sc: AbiFnScissors = vslot(cmd_list, 22);
        let f_om: AbiFnOmSetRts = vslot(cmd_list, 46);
        let f_clr: AbiFnClearRtv = vslot(cmd_list, 48);
        let f_rs_set: AbiFnSetObj = vslot(cmd_list, 30);
        let f_pso_set: AbiFnSetObj = vslot(cmd_list, 25);
        let f_topo: AbiFnSetTopo = vslot(cmd_list, 20);
        let f_vb: AbiFnSetVbs = vslot(cmd_list, 44);
        let f_draw: AbiFnDrawInstanced = vslot(cmd_list, 12);
        let f_close: AbiFnClose = vslot(cmd_list, 9);
        let f_reset_cl: AbiFnClReset = vslot(cmd_list, 10);
        let f_reset_ca: AbiFnClose = vslot(cmd_alloc, 8);
        let f_dispatch: AbiFnDispatch = vslot(cmd_list, 14);
        let f_ib: AbiFnSetIb = vslot(cmd_list, 43);
        let f_draw_idx: AbiFnDrawIndexed = vslot(cmd_list, 13);

        f_bar(cmd_list, 1, &b1);
        f_vp(cmd_list, 1, &vp);
        f_sc(cmd_list, 1, &sc);
        f_om(cmd_list, 1, &rtv_handle, 0, ptr::null());
        f_clr(cmd_list, rtv_handle, &clear, 0, ptr::null());
        f_rs_set(cmd_list, root_sig);
        f_pso_set(cmd_list, pso);
        f_topo(cmd_list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        f_vb(cmd_list, 0, 1, &vbv);
        f_draw(cmd_list, expanded_v.len() as u32, 1, 0, 0);
        f_bar(cmd_list, 1, &b2);
        assert_eq!(f_close(cmd_list), S_OK);
        assert_eq!(f_close(cmd_list), E_FAIL);

        let f_exec: AbiFnQueueExec = vslot(queue, 10);
        f_exec(queue, 1, &cmd_list);

        // Reset & test Dispatch + Indexed VB/IB + DrawIndexedInstanced path
        let base_vb_bytes = base_v.len() * size_of::<Vertex3d>();
        let ib_bytes = base_i.len() * size_of::<u16>();
        let mut base_vb_res: *mut GuestComObject = ptr::null_mut();
        let mut ib_res: *mut GuestComObject = ptr::null_mut();
        let mut base_vb_desc = res_desc;
        base_vb_desc.width = base_vb_bytes as u64;
        let mut ib_desc = res_desc;
        ib_desc.width = ib_bytes as u64;
        assert_eq!(
            f_res(
                device,
                &hp,
                0,
                &base_vb_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut base_vb_res,
            ),
            S_OK
        );
        assert_eq!(
            f_res(
                device,
                &hp,
                0,
                &ib_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut ib_res,
            ),
            S_OK
        );
        let mut mapped_vb2: *mut c_void = ptr::null_mut();
        assert_eq!(f_map(base_vb_res, 0, ptr::null(), &mut mapped_vb2), S_OK);
        ptr::copy_nonoverlapping(
            base_v.as_ptr().cast::<u8>(),
            mapped_vb2.cast::<u8>(),
            base_vb_bytes,
        );
        f_unmap(base_vb_res, 0, ptr::null());
        let mut mapped_ib: *mut c_void = ptr::null_mut();
        assert_eq!(f_map(ib_res, 0, ptr::null(), &mut mapped_ib), S_OK);
        ptr::copy_nonoverlapping(
            base_i.as_ptr().cast::<u8>(),
            mapped_ib.cast::<u8>(),
            ib_bytes,
        );
        f_unmap(ib_res, 0, ptr::null());

        let vbv2 = D3d12VertexBufferView {
            buffer_location: f_gpu_va(base_vb_res),
            size_in_bytes: base_vb_bytes as u32,
            stride_in_bytes: size_of::<Vertex3d>() as u32,
        };
        let ibv = D3d12IndexBufferView {
            buffer_location: f_gpu_va(ib_res),
            size_in_bytes: ib_bytes as u32,
            format: DXGI_FORMAT_R16_UINT,
        };

        assert_eq!(f_reset_ca(cmd_alloc), S_OK);
        assert_eq!(f_reset_cl(cmd_list, cmd_alloc, pso), S_OK);
        f_bar(cmd_list, 1, &b1);
        f_vp(cmd_list, 1, &vp);
        f_sc(cmd_list, 1, &sc);
        f_om(cmd_list, 1, &rtv_handle, 0, ptr::null());
        f_clr(cmd_list, rtv_handle, &clear, 0, ptr::null());
        f_rs_set(cmd_list, root_sig);
        f_pso_set(cmd_list, pso);
        f_topo(cmd_list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        f_dispatch(cmd_list, 4, 2, 1);
        f_vb(cmd_list, 0, 1, &vbv2);
        f_ib(cmd_list, &ibv);
        f_draw_idx(cmd_list, base_i.len() as u32, 1, 0, 0, 0);
        f_bar(cmd_list, 1, &b2);
        assert_eq!(f_close(cmd_list), S_OK);
        f_exec(queue, 1, &cmd_list);

        let mut fence: *mut GuestComObject = ptr::null_mut();
        let f_fence: AbiFnCreateFence = vslot(device, 36);
        assert_eq!(f_fence(device, 0, 0, &IID_ID3D12_FENCE, &mut fence), S_OK);
        let f_sig: AbiFnQueueSignal = vslot(queue, 14);
        assert_eq!(f_sig(queue, fence, 7), S_OK);
        let f_comp: AbiFnFenceCompleted = vslot(fence, 8);
        assert_eq!(f_comp(fence), 7);
        let ev = thr.create_event(true, false, &rec);
        let f_ev: AbiFnFenceEvent = vslot(fence, 9);
        assert_eq!(f_ev(fence, 7, ev as usize as *mut c_void), S_OK);
        assert_eq!(thr.wait_for_single_object(ev, 0, &rec), 0);

        let f_present: AbiFnPresent = vslot(sc1, 8);
        assert_eq!(f_present(sc1, 1, 0), S_OK);
        assert_eq!(f_bb_idx(sc1), 1);

        let frame = bridge.last_frame().expect("frame recorded");
        assert_eq!(frame.width, 1280);
        assert_eq!(frame.height, 720);
        assert_eq!(frame.draw_calls, 1);
        assert!(frame.ssim >= 0.995);

        // Release every single COM reference -> 0 leaks!
        let f_rel: AbiFnAddRef = vslot(factory, 2);
        for obj in [
            fence,
            cmd_list,
            cmd_alloc,
            ib_res,
            base_vb_res,
            vb_res,
            pso,
            root_sig,
            blob,
            rtv_heap,
            rt_res,
            sc_core,
            sc1,
            queue,
            device,
            adapter3,
            adapter1,
            factory,
        ] {
            f_rel(obj);
        }
    }

    let st = bridge.stats();
    assert_eq!(st.live_com_objects, 0);
    assert_eq!(st.total_com_created, st.total_com_released);
    assert_eq!(st.vram_budget_queries, 1);
    assert_eq!(st.command_lists_executed, 2);
    assert_eq!(st.draws_executed, 2);
    assert_eq!(st.dispatches_executed, 1);
    assert_eq!(st.present_count, 1);
    assert_eq!(st.resize_count, 1);
    assert_eq!(st.fence_signals, 1);
    assert_eq!(rec.snapshot(64).rows_lost, 0);
}

#[test]
fn create_graphics_pso_lowers_real_dxbc_containers_and_hits_alsc_v2_cache() {
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_shader::{build_m8_3d_pixel_dxbc, build_m8_3d_vertex_dxbc};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(target_arch = "x86_64")]
    type AbiFnPso = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12GraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnPso = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12GraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    let uniq = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let cache_dir = std::env::temp_dir().join(format!("al_d3d12_dxbc_cache_{uniq}"));
    let cache = Arc::new(LocalShaderCache::new(&cache_dir).expect("open ALSC v2"));

    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-dxbc-cache-test",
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
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        rec.clone(),
    )
    .expect("bridge");
    bridge.attach_shader_cache(Arc::clone(&cache));

    let vs_dxbc = build_m8_3d_vertex_dxbc();
    let ps_dxbc = build_m8_3d_pixel_dxbc();

    unsafe {
        let dev = bridge.create_d3d12_device();
        let mut desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
        desc.vs = D3d12ShaderBytecode {
            p_shader_bytecode: vs_dxbc.as_ptr() as usize as u64,
            bytecode_length: vs_dxbc.len() as u64,
        };
        desc.ps = D3d12ShaderBytecode {
            p_shader_bytecode: ps_dxbc.as_ptr() as usize as u64,
            bytecode_length: ps_dxbc.len() as u64,
        };
        desc.num_render_targets = 1;
        desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.sample_desc = DxgiSampleDesc {
            count: 1,
            quality: 0,
        };

        let f_pso: AbiFnPso = vslot(dev, 10);
        let mut pso1: *mut GuestComObject = ptr::null_mut();
        let mut pso2: *mut GuestComObject = ptr::null_mut();
        assert_eq!(f_pso(dev, &desc, ptr::null(), &mut pso1), S_OK);
        assert_eq!(f_pso(dev, &desc, ptr::null(), &mut pso2), S_OK);

        let f_rel: AbiFnAddRef = vslot(dev, 2);
        f_rel(pso2);
        f_rel(pso1);
        f_rel(dev);
    }

    let st = bridge.stats();
    assert_eq!(st.live_com_objects, 0);
    assert_eq!(st.dxbc_shaders_lowered, 4);
    assert_eq!(st.dxbc_cache_misses, 2);
    assert_eq!(st.dxbc_cache_hits, 2);

    let _ = std::fs::remove_dir_all(&cache_dir);
}

fn check_swapchain_poll(bridge: &Arc<D3D12ComBridge>) {
    let id = *bridge
        .state
        .lock()
        .unwrap()
        .swapchains
        .keys()
        .next()
        .unwrap();
    let mut guard = bridge.vk_exec.lock().unwrap();
    let (send, recv) = std::sync::mpsc::channel();
    let worker = Arc::clone(bridge);
    let poll = std::thread::spawn(move || {
        worker.poll_swapchain_events();
        send.send(()).unwrap();
    });
    let result = recv.recv_timeout(std::time::Duration::from_secs(5));
    let storage = guard.as_mut().map(|SendD3d12VkExecutor(_, ids)| {
        ids.push(u64::MAX);
        ids.as_ptr()
    });
    drop(guard);
    poll.join().unwrap();
    result.expect("poll must skip a busy executor");
    for _ in 0..2 {
        bridge.poll_swapchain_events();
        if let Some(SendD3d12VkExecutor(_, ids)) = bridge.vk_exec.lock().unwrap().as_ref() {
            assert_eq!(Some(ids.as_ptr()), storage);
            assert_eq!(ids.as_slice(), &[id]);
        }
    }
}

#[test]
fn com_dxil_pso_placed_heap_cross_queue_fences_and_swapchain_resize_zero_leak() {
    use al_shader::{build_m8_dxil_pixel_dxbc, build_m8_dxil_vertex_dxbc};
    let _vk_guard = lock_vulkan_for_test();
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "hle-entry40-com-test",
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
    let vk_dev = VulkanDevice::new_best_hardware_wsi(None).ok();
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        vk_dev,
        None,
        rec,
    )
    .expect("bridge");
    bridge.configure_managed_swapchain_target("HLE Entry40 Swapchain Test", true);

    let vs_dxbc = build_m8_dxil_vertex_dxbc();
    let ps_dxbc = build_m8_dxil_pixel_dxbc();

    unsafe {
        let dev = bridge.create_d3d12_device();
        let f_create_q: AbiFnCreateQueue = vslot(dev, 8);
        let f_create_alloc: AbiFnCreateAlloc = vslot(dev, 9);
        let f_create_pso: AbiFnCreateGfxPso = vslot(dev, 10);
        let f_create_cl: AbiFnCreateCmdList = vslot(dev, 12);
        let f_create_rtv_heap: AbiFnCreateDescHeap = vslot(dev, 14);
        let f_create_rtv: AbiFnCreateRtv = vslot(dev, 20);
        let f_create_fence: AbiFnCreateFence = vslot(dev, 36);
        let f_rel: AbiFnAddRef = vslot(dev, 2);

        let q_direct = {
            let mut q = ptr::null_mut();
            assert_eq!(
                f_create_q(
                    dev,
                    &D3d12CommandQueueDesc {
                        kind: 0,
                        priority: 0,
                        flags: 0,
                        node_mask: 0,
                    },
                    ptr::null(),
                    &mut q,
                ),
                S_OK
            );
            q
        };
        let q_copy = {
            let mut q = ptr::null_mut();
            assert_eq!(
                f_create_q(
                    dev,
                    &D3d12CommandQueueDesc {
                        kind: 3,
                        priority: 0,
                        flags: 0,
                        node_mask: 0,
                    },
                    ptr::null(),
                    &mut q,
                ),
                S_OK
            );
            q
        };
        let fence = {
            let mut f = ptr::null_mut();
            assert_eq!(f_create_fence(dev, 0, 0, ptr::null(), &mut f), S_OK);
            f
        };
        let rtv_heap = {
            let mut h = ptr::null_mut();
            assert_eq!(
                f_create_rtv_heap(
                    dev,
                    &D3d12DescriptorHeapDesc {
                        kind: 2,
                        num_descriptors: 4,
                        flags: 0,
                        node_mask: 0,
                    },
                    ptr::null(),
                    &mut h,
                ),
                S_OK
            );
            h
        };

        let mut pso_desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
        pso_desc.vs = D3d12ShaderBytecode {
            p_shader_bytecode: vs_dxbc.as_ptr() as usize as u64,
            bytecode_length: vs_dxbc.len() as u64,
        };
        pso_desc.ps = D3d12ShaderBytecode {
            p_shader_bytecode: ps_dxbc.as_ptr() as usize as u64,
            bytecode_length: ps_dxbc.len() as u64,
        };
        pso_desc.num_render_targets = 1;
        pso_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        pso_desc.sample_desc = DxgiSampleDesc {
            count: 1,
            quality: 0,
        };
        let mut pso_dxil: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_create_pso(dev, &pso_desc, ptr::null(), &mut pso_dxil),
            S_OK
        );
        assert!(!pso_dxil.is_null());

        let factory = bridge.create_dxgi_factory4();
        let sc_desc = DxgiSwapChainDesc1 {
            width: 320,
            height: 180,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            buffer_count: 3,
            ..std::mem::zeroed()
        };
        let mut sc: *mut GuestComObject = ptr::null_mut();
        let f_create_sc_hwnd: AbiFnCreateScHwnd = vslot(factory, 15);
        assert_eq!(
            f_create_sc_hwnd(
                factory,
                q_direct,
                0x10001,
                &sc_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc,
            ),
            S_OK
        );
        check_swapchain_poll(&bridge);
        let f_get_bb: AbiFnGetBbIdx = vslot(sc, 36);
        assert_eq!(f_get_bb(sc), 0);

        let f_get_buf: AbiFnGetBuffer = vslot(sc, 9);
        let mut bb0 = ptr::null_mut();
        assert_eq!(f_get_buf(sc, 0, ptr::null(), &mut bb0), S_OK);

        let mut rtv_h = D3d12CpuDescriptorHandle { ptr: 0 };
        let f_cpu_start: AbiFnHeapCpuStart = vslot(rtv_heap, 9);
        f_cpu_start(rtv_heap, &mut rtv_h);
        f_create_rtv(dev, bb0, ptr::null(), rtv_h);

        let mut alloc = ptr::null_mut();
        assert_eq!(f_create_alloc(dev, 0, ptr::null(), &mut alloc), S_OK);
        let mut cl = ptr::null_mut();
        assert_eq!(
            f_create_cl(dev, 0, 0, alloc, ptr::null_mut(), ptr::null(), &mut cl),
            S_OK
        );

        let f_clear_rtv: AbiFnClearRtv = vslot(cl, 48);
        let f_close: AbiFnClose = vslot(cl, 9);
        f_clear_rtv(cl, rtv_h, &[0.15, 0.45, 0.85, 1.0], 0, ptr::null());
        assert_eq!(f_close(cl), S_OK);

        let f_exec: AbiFnQueueExec = vslot(q_direct, 10);
        let f_q_sig: AbiFnQueueSignal = vslot(q_direct, 14);
        let f_q_wait: AbiFnQueueSignal = vslot(q_copy, 15);
        let lists = [cl];
        f_exec(q_direct, 1, lists.as_ptr());
        assert_eq!(f_q_sig(q_direct, fence, 1), S_OK);
        assert_eq!(f_q_wait(q_copy, fence, 1), S_OK);
        assert_eq!(f_q_sig(q_copy, fence, 2), S_OK);

        let f_get_val: AbiFnFenceCompleted = vslot(fence, 8);
        let f_set_ev: AbiFnFenceEvent = vslot(fence, 9);
        assert_eq!(f_set_ev(fence, 2, ptr::null_mut()), S_OK);
        assert!(f_get_val(fence) >= 2);

        bridge.set_capture_next_present(true);
        let f_present: AbiFnPresent = vslot(sc, 8);
        assert_eq!(f_present(sc, 0, 0), S_OK);
        assert_eq!(f_get_bb(sc), 1);

        let f_resize: AbiFnResizeBuffers = vslot(sc, 13);
        assert_eq!(f_resize(sc, 3, 0, 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0), S_OK);
        assert_eq!(f_present(sc, 0, 0), S_OK);
        assert_eq!(
            f_resize(sc, 3, 240, 135, DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            S_OK
        );
        bridge.set_capture_next_present(true);
        assert_eq!(f_present(sc, 0, 0), S_OK);
        if let Some((rgba, cw, ch)) = bridge.take_last_present_rgba8() {
            assert_eq!((cw, ch), (240, 135));
            assert!(!rgba.is_empty());
        }

        for obj in [
            cl, alloc, bb0, sc, factory, pso_dxil, rtv_heap, fence, q_copy, q_direct, dev,
        ] {
            f_rel(obj);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn com_win64_pso_desc_raw_layout_and_vtable_abi_fixes() {
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "hle-com-abi-audit-test",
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
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        rec,
    )
    .expect("bridge");

    #[cfg(target_arch = "x86_64")]
    type AbiFnHeapGetDesc =
        unsafe extern "win64" fn(*mut GuestComObject, *mut D3d12HeapDesc) -> *mut D3d12HeapDesc;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnHeapGetDesc =
        unsafe extern "system" fn(*mut GuestComObject, *mut D3d12HeapDesc) -> *mut D3d12HeapDesc;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCustomHeapProps = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut D3d12HeapProperties,
        u32,
        u32,
    ) -> *mut D3d12HeapProperties;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCustomHeapProps = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut D3d12HeapProperties,
        u32,
        u32,
    ) -> *mut D3d12HeapProperties;

    #[cfg(target_arch = "x86_64")]
    type AbiFnAllocInfo1 = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut D3d12ResourceAllocationInfo,
        u32,
        u32,
        *const D3d12ResourceDesc,
        *mut D3d12ResourceAllocationInfo1,
    ) -> *mut D3d12ResourceAllocationInfo;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnAllocInfo1 = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut D3d12ResourceAllocationInfo,
        u32,
        u32,
        *const D3d12ResourceDesc,
        *mut D3d12ResourceAllocationInfo1,
    ) -> *mut D3d12ResourceAllocationInfo;

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateHeap = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12HeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateHeap = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12HeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnStubHr = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnStubHr = unsafe extern "system" fn(*mut GuestComObject) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiFnGetFootprints = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12ResourceDesc,
        u32,
        u32,
        u64,
        *mut D3d12PlacedSubresourceFootprint,
        *mut u32,
        *mut u64,
        *mut u64,
    );
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnGetFootprints = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12ResourceDesc,
        u32,
        u32,
        u64,
        *mut D3d12PlacedSubresourceFootprint,
        *mut u32,
        *mut u64,
        *mut u64,
    );

    unsafe {
        let dev = bridge.create_d3d12_device();
        let factory = bridge.create_dxgi_factory4();
        let f_qi: AbiFnQI = vslot(dev, 0);
        let f_rel: AbiFnAddRef = vslot(dev, 2);

        // 1. Raw Win64 656-byte D3D12_GRAPHICS_PIPELINE_STATE_DESC layout verification.
        // Spec: d3d12.h Win64 offsets (InputLayout +552 [16B], PrimitiveTopologyType +572,
        // NumRenderTargets +576, RTVFormats +580, DSVFormat +612, SampleDesc +616, Flags +648).
        let mut raw_pso = [0u8; 656];
        raw_pso[572..576].copy_from_slice(&3u32.to_le_bytes()); // TRIANGLE
        raw_pso[576..580].copy_from_slice(&2u32.to_le_bytes()); // NumRenderTargets = 2
        raw_pso[580..584].copy_from_slice(&DXGI_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
        raw_pso[584..588].copy_from_slice(&10u32.to_le_bytes()); // R16G16B16A16_FLOAT
        raw_pso[612..616].copy_from_slice(&40u32.to_le_bytes()); // D32_FLOAT
        raw_pso[616..620].copy_from_slice(&1u32.to_le_bytes()); // SampleDesc.Count = 1
        let f_create_pso: AbiFnCreateGfxPso = vslot(dev, 10);
        let mut pso = ptr::null_mut();
        assert_eq!(
            f_create_pso(
                dev,
                raw_pso.as_ptr().cast::<D3d12GraphicsPipelineStateDesc>(),
                &IID_ID3D12_PIPELINE_STATE,
                &mut pso,
            ),
            S_OK
        );
        {
            let st = bridge.state.lock().unwrap();
            let entry = st.psos.get(&(*pso).id).expect("pso entry");
            assert_eq!(entry.num_rts, 2);
            assert_eq!(entry.rtv_formats[0], DXGI_FORMAT_R8G8B8A8_UNORM);
            assert_eq!(entry.rtv_formats[1], 10);
            assert_eq!(entry.dsv_format, 40);
        }
        // ID3D12PipelineState::GetCachedBlob (slot 8) returns a validated ALPB blob.
        #[cfg(target_arch = "x86_64")]
        type AbiFnGetCachedBlob =
            unsafe extern "win64" fn(*mut GuestComObject, *mut *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnGetCachedBlob =
            unsafe extern "system" fn(*mut GuestComObject, *mut *mut GuestComObject) -> i32;
        let f_get_cached: AbiFnGetCachedBlob = vslot(pso, 8);
        let mut cached_blob = ptr::null_mut();
        assert_eq!(f_get_cached(pso, &mut cached_blob), S_OK);
        assert!(!cached_blob.is_null());
        f_rel(cached_blob);

        // 2. ID3D12Device QueryInterface supports ID3D12Device1..5.
        for iid in [
            IID_ID3D12_DEVICE1,
            IID_ID3D12_DEVICE2,
            IID_ID3D12_DEVICE3,
            IID_ID3D12_DEVICE4,
            IID_ID3D12_DEVICE5,
        ] {
            let mut iface: *mut c_void = ptr::null_mut();
            assert_eq!(f_qi(dev, &iid, &mut iface), S_OK);
            assert_eq!(iface, dev.cast());
            f_rel(dev);
        }

        // 3. ID3D12Heap::GetDesc (slot 8) & ID3D12DeviceChild QI.
        let f_create_heap: AbiFnCreateHeap = vslot(dev, 28);
        let want_heap = D3d12HeapDesc {
            size_in_bytes: 256 * 1024,
            properties: D3d12HeapProperties {
                kind: 1,
                cpu_page_property: 0,
                memory_pool_preference: 0,
                creation_node_mask: 1,
                visible_node_mask: 1,
            },
            alignment: 65536,
            flags: 0,
        };
        let mut heap = ptr::null_mut();
        assert_eq!(
            f_create_heap(dev, &want_heap, &IID_ID3D12_HEAP, &mut heap),
            S_OK
        );
        let mut heap_child: *mut c_void = ptr::null_mut();
        assert_eq!(f_qi(heap, &IID_ID3D12_DEVICE_CHILD, &mut heap_child), S_OK);
        f_rel(heap);
        let f_heap_get_desc: AbiFnHeapGetDesc = vslot(heap, 8);
        let mut got_heap = D3d12HeapDesc::default();
        let ret_ptr = f_heap_get_desc(heap, &mut got_heap);
        assert_eq!(ret_ptr, &mut got_heap as *mut D3d12HeapDesc);
        assert_eq!(got_heap.size_in_bytes, 256 * 1024);
        assert_eq!(got_heap.properties, want_heap.properties);
        assert_eq!(got_heap.alignment, 65536);

        // 4. ID3D12Device::GetCustomHeapProperties (slot 26) & GetResourceAllocationInfo1 (slot 56).
        let f_custom_props: AbiFnCustomHeapProps = vslot(dev, 26);
        let mut custom_props = D3d12HeapProperties::default();
        let props_ret = f_custom_props(dev, &mut custom_props, 1, 2); // UPLOAD
        assert_eq!(props_ret, &mut custom_props as *mut D3d12HeapProperties);
        assert_eq!(custom_props.kind, 4); // CUSTOM
        assert_eq!(custom_props.cpu_page_property, 2); // WRITE_COMBINE
        assert_eq!(custom_props.memory_pool_preference, 1); // L0

        let f_alloc_info1: AbiFnAllocInfo1 = vslot(dev, 56);
        let descs = [
            D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                width: 4096,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                ..Default::default()
            },
            D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ..Default::default()
            },
        ];
        let mut combined = D3d12ResourceAllocationInfo::default();
        let mut per_res = [D3d12ResourceAllocationInfo1::default(); 2];
        let ai_ret = f_alloc_info1(
            dev,
            &mut combined,
            0,
            2,
            descs.as_ptr(),
            per_res.as_mut_ptr(),
        );
        assert_eq!(ai_ret, &mut combined as *mut D3d12ResourceAllocationInfo);
        assert_eq!(per_res[0].offset, 0);
        assert!(per_res[1].offset >= per_res[0].size_in_bytes);
        assert!(combined.size_in_bytes >= per_res[1].offset + per_res[1].size_in_bytes);

        // 5. DXGI/D3D12 unimplemented slots return proper status codes instead of S_OK.
        let f_is_current: AbiFnStubHr = vslot(factory, 13);
        assert_eq!(f_is_current(factory), 1); // TRUE
        let f_enum_adapters: AbiFnEnumAdapters1 = vslot(factory, 12);
        let mut adapter = ptr::null_mut();
        assert_eq!(f_enum_adapters(factory, 0, &mut adapter), S_OK);
        #[cfg(target_arch = "x86_64")]
        type AbiEnumOutputs =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiEnumOutputs =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        let f_enum_outputs: AbiEnumOutputs = vslot(adapter, 7);
        let mut out0 = ptr::null_mut();
        assert_eq!(f_enum_outputs(adapter, 0, &mut out0), S_OK);
        assert!(!out0.is_null());
        f_rel(out0);
        let mut out1 = ptr::null_mut();
        assert_eq!(f_enum_outputs(adapter, 1, &mut out1), DXGI_ERROR_NOT_FOUND);
        #[cfg(target_arch = "x86_64")]
        type AbiCreateReserved = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateReserved = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        let f_create_reserved: AbiCreateReserved = vslot(dev, 30);
        let mut res_null: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_create_reserved(
                dev,
                ptr::null(),
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut res_null,
            ),
            E_INVALIDARG
        );
        let f_create_shared: AbiFnStubHr = vslot(dev, 31);
        assert_eq!(f_create_shared(dev), E_NOTIMPL);

        // 6. GetCopyableFootprints: num_subresources == 0 guard, Texture2D array mip modulo,
        //    and BC7 4x4 block-compressed sizing.
        let f_footprints: AbiFnGetFootprints = vslot(dev, 38);
        let mut total_zero = 0xDEAD_BEEFu64;
        let tex_arr = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 64,
            height: 32,
            depth_or_array_size: 2,
            mip_levels: 2,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ..Default::default()
        };
        // Must not dereference p_layouts/p_num_rows/p_row_size_in_bytes when count == 0.
        f_footprints(
            dev,
            &tex_arr,
            0,
            0,
            0,
            ptr::NonNull::dangling().as_ptr(),
            ptr::NonNull::dangling().as_ptr(),
            ptr::NonNull::dangling().as_ptr(),
            &mut total_zero,
        );
        assert_eq!(total_zero, 0);

        let mut arr_layouts = [D3d12PlacedSubresourceFootprint::default(); 4];
        let mut arr_rows = [0u32; 4];
        let mut arr_rsz = [0u64; 4];
        let mut arr_tot = 0u64;
        f_footprints(
            dev,
            &tex_arr,
            0,
            4,
            0,
            arr_layouts.as_mut_ptr(),
            arr_rows.as_mut_ptr(),
            arr_rsz.as_mut_ptr(),
            &mut arr_tot,
        );
        // Slice 0: mip 0 (64x32), mip 1 (32x16); Slice 1: mip 0 (64x32), mip 1 (32x16).
        assert_eq!(
            (
                arr_layouts[0].footprint.width,
                arr_layouts[0].footprint.height
            ),
            (64, 32)
        );
        assert_eq!(
            (
                arr_layouts[1].footprint.width,
                arr_layouts[1].footprint.height
            ),
            (32, 16)
        );
        assert_eq!(
            (
                arr_layouts[2].footprint.width,
                arr_layouts[2].footprint.height
            ),
            (64, 32)
        );
        assert_eq!(
            (
                arr_layouts[3].footprint.width,
                arr_layouts[3].footprint.height
            ),
            (32, 16)
        );

        // BC7 (format 98, 16 B per 4x4 block) 12x8 with 3 mips: 12x8 -> 6x4 -> 3x2.
        let bc7_desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 12,
            height: 8,
            depth_or_array_size: 1,
            mip_levels: 3,
            format: 98, // DXGI_FORMAT_BC7_UNORM
            ..Default::default()
        };
        let mut bc_layouts = [D3d12PlacedSubresourceFootprint::default(); 3];
        let mut bc_rows = [0u32; 3];
        let mut bc_rsz = [0u64; 3];
        let mut bc_tot = 0u64;
        f_footprints(
            dev,
            &bc7_desc,
            0,
            3,
            0,
            bc_layouts.as_mut_ptr(),
            bc_rows.as_mut_ptr(),
            bc_rsz.as_mut_ptr(),
            &mut bc_tot,
        );
        // Mip 0: 12x8 -> 3x2 blocks -> 2 rows, 48 B/row, 256 B pitch.
        assert_eq!(bc_rows[0], 2);
        assert_eq!(bc_rsz[0], 48);
        assert_eq!(bc_layouts[0].footprint.row_pitch, 256);
        // Mip 1: 6x4 -> 2x1 blocks -> footprint 8x4, 1 row, 32 B/row.
        assert_eq!(
            (
                bc_layouts[1].footprint.width,
                bc_layouts[1].footprint.height
            ),
            (8, 4)
        );
        assert_eq!(bc_rows[1], 1);
        assert_eq!(bc_rsz[1], 32);
        // Mip 2: 3x2 -> 1x1 block -> footprint 4x4, 1 row, 16 B/row.
        assert_eq!(
            (
                bc_layouts[2].footprint.width,
                bc_layouts[2].footprint.height
            ),
            (4, 4)
        );
        assert_eq!(bc_rows[2], 1);
        assert_eq!(bc_rsz[2], 16);

        for obj in [pso, heap, adapter, factory, dev] {
            f_rel(obj);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn cpu_device2_through_device10_xbox_stream_pso_and_command_signature_execute_indirect() {
    let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer CPU Sim", 8 * 1024 * 1024 * 1024);
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-dev10-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )),
    )
    .expect("bridge");

    unsafe {
        let dev = bridge.xbox_create_device();
        let f_qi: AbiFnQI = vslot(dev, 0);
        let f_rel: AbiFnAddRef = vslot(dev, 2);
        for iid in [
            &IID_ID3D12_DEVICE2,
            &IID_ID3D12_DEVICE8,
            &IID_ID3D12_DEVICE10,
        ] {
            let mut queried: *mut c_void = ptr::null_mut();
            assert_eq!(f_qi(dev, iid, &mut queried), S_OK);
            f_rel(queried.cast::<GuestComObject>());
        }

        let cs_dxil = al_shader::build_m8_dxil_compute_dxbc();
        let mut stream_bytes = [0u8; 40];
        stream_bytes[0..4].copy_from_slice(&6u32.to_le_bytes());
        stream_bytes[8..16].copy_from_slice(&(cs_dxil.as_ptr() as usize as u64).to_le_bytes());
        stream_bytes[16..24].copy_from_slice(&(cs_dxil.len() as u64).to_le_bytes());
        stream_bytes[24..28].copy_from_slice(&18u32.to_le_bytes());
        stream_bytes[28..32].copy_from_slice(&1u32.to_le_bytes());
        let stream_desc = D3d12PipelineStateStreamDesc {
            size_in_bytes: 32,
            p_pipeline_state_subobject_stream: stream_bytes.as_ptr() as usize as u64,
        };
        #[cfg(target_arch = "x86_64")]
        type AbiCreatePsoStream = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12PipelineStateStreamDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreatePsoStream = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12PipelineStateStreamDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        let f_stream_pso: AbiCreatePsoStream = vslot(dev, 47);
        let mut stream_pso = ptr::null_mut();
        assert_eq!(
            f_stream_pso(
                dev,
                &stream_desc,
                &IID_ID3D12_PIPELINE_STATE,
                &mut stream_pso,
            ),
            S_OK
        );
        assert!(!stream_pso.is_null());

        let tex_desc1 = D3d12ResourceDesc1 {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 2,
            ..Default::default()
        };
        let mut total_fp = 0u64;
        #[cfg(target_arch = "x86_64")]
        type AbiFootprints1 = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12ResourceDesc1,
            u32,
            u32,
            u64,
            *mut D3d12PlacedSubresourceFootprint,
            *mut u32,
            *mut u64,
            *mut u64,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFootprints1 = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12ResourceDesc1,
            u32,
            u32,
            u64,
            *mut D3d12PlacedSubresourceFootprint,
            *mut u32,
            *mut u64,
            *mut u64,
        );
        let f_fp1: AbiFootprints1 = vslot(dev, 72);
        f_fp1(
            dev,
            &tex_desc1,
            0,
            1,
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            &mut total_fp,
        );
        assert!(total_fp >= 64 * 64 * 4);

        #[cfg(target_arch = "x86_64")]
        type AbiCreateRes3 = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc1,
            u32,
            *const c_void,
            *mut GuestComObject,
            u32,
            *const u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateRes3 = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc1,
            u32,
            *const c_void,
            *mut GuestComObject,
            u32,
            *const u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        let f_res3: AbiCreateRes3 = vslot(dev, 76);
        let mut tiled_tex = ptr::null_mut();
        assert_eq!(
            f_res3(
                dev,
                &D3d12HeapProperties {
                    kind: 1,
                    ..Default::default()
                },
                0,
                &tex_desc1,
                9,
                ptr::null(),
                ptr::null_mut(),
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut tiled_tex,
            ),
            S_OK
        );

        let arg_desc_bytes = [2u32, 0, 0, 0];
        let sig_desc = D3d12CommandSignatureDesc {
            byte_stride: 12,
            num_argument_descs: 1,
            p_argument_descs: arg_desc_bytes.as_ptr() as usize as u64,
            node_mask: 0,
        };
        #[cfg(target_arch = "x86_64")]
        type AbiCreateCmdSig = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12CommandSignatureDesc,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateCmdSig = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12CommandSignatureDesc,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        let f_cmd_sig: AbiCreateCmdSig = vslot(dev, 41);
        let mut dispatch_sig = ptr::null_mut();
        assert_eq!(
            f_cmd_sig(
                dev,
                &sig_desc,
                ptr::null_mut(),
                &IID_ID3D12_COMMAND_SIGNATURE,
                &mut dispatch_sig,
            ),
            S_OK
        );
        let st_guard = bridge.state.lock().unwrap();
        let parsed = st_guard.cmd_signatures.values().last().unwrap();
        assert_eq!(parsed.byte_stride, 12);
        assert_eq!(parsed.args, vec![D3d12IndirectArgKind::Dispatch]);
        drop(st_guard);

        #[cfg(target_arch = "x86_64")]
        type AbiCreateCl1 = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateCl1 = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        let f_cl1: AbiCreateCl1 = vslot(dev, 51);
        let mut cl1 = ptr::null_mut();
        assert_eq!(
            f_cl1(dev, 0, 2, 0, &IID_ID3D12_GRAPHICS_COMMAND_LIST, &mut cl1),
            S_OK
        );

        for o in [cl1, dispatch_sig, tiled_tex, stream_pso, dev] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn parse_d3d12_input_elements_preserves_per_instance_classification() {
    let sem_pos = b"POSITION\0";
    let sem_inst = b"TEXCOORD\0";
    #[repr(C)]
    struct RawInputElement {
        sem: u64,
        sem_idx: u32,
        fmt: u32,
        slot: u32,
        aligned_off: u32,
        slot_class: u32,
        step_rate: u32,
    }
    let raw = [
        RawInputElement {
            sem: sem_pos.as_ptr() as usize as u64,
            sem_idx: 0,
            fmt: 6,
            slot: 0,
            aligned_off: 0,
            slot_class: 0,
            step_rate: 0,
        },
        RawInputElement {
            sem: sem_inst.as_ptr() as usize as u64,
            sem_idx: 2,
            fmt: 42,
            slot: 1,
            aligned_off: 0,
            slot_class: 1,
            step_rate: 1,
        },
    ];
    let parsed = unsafe { parse_d3d12_input_elements(raw.as_ptr() as usize as u64, 2) };
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].input_slot_class, 0);
    assert_eq!(parsed[1].semantic_name, "TEXCOORD");
    assert_eq!(parsed[1].semantic_index, 2);
    assert_eq!(parsed[1].input_slot, 1);
    assert_eq!(parsed[1].input_slot_class, 1);
    assert_eq!(parsed[1].instance_data_step_rate, 1);
}

#[test]
fn live_d3d12_com_timestamp_queries_return_real_vulkan_gpu_timing() {
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_rhi::{ticks_to_ms, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP};
    use al_shader::{build_m8_dxil_pixel_dxbc, build_m8_dxil_vertex_dxbc};

    let _vk_guard = lock_vulkan_for_test();
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        return;
    };
    let caps = vk_dev.capabilities().clone();
    let budget = vk_dev.query_memory_budget().unwrap();
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-com-timestamp-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::LiveHardware,
    ));
    let bridge = D3D12ComBridge::new(caps, budget, Some(vk_dev), None, rec).expect("bridge");

    let vs_dxbc = build_m8_dxil_vertex_dxbc();
    let ps_dxbc = build_m8_dxil_pixel_dxbc();

    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateQueue = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateQueue = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateAlloc = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateAlloc = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateCmdList = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateCmdList = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCreatePso = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12GraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreatePso = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12GraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateDescHeap = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateDescHeap = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateRes = unsafe extern "win64" fn(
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
    type AbiFnCreateRes = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateQueryHeap = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12QueryHeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateQueryHeap = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12QueryHeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnGetTsFreq = unsafe extern "win64" fn(*mut GuestComObject, *mut u64) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnGetTsFreq = unsafe extern "system" fn(*mut GuestComObject, *mut u64) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnExecCl =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *const *mut GuestComObject);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnExecCl =
        unsafe extern "system" fn(*mut GuestComObject, u32, *const *mut GuestComObject);
    #[cfg(target_arch = "x86_64")]
    type AbiFnHeapCpuStart = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut D3d12CpuDescriptorHandle,
    ) -> *mut D3d12CpuDescriptorHandle;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnHeapCpuStart = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut D3d12CpuDescriptorHandle,
    ) -> *mut D3d12CpuDescriptorHandle;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCreateRtv = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        *const c_void,
        D3d12CpuDescriptorHandle,
    );
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCreateRtv = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        *const c_void,
        D3d12CpuDescriptorHandle,
    );
    #[cfg(target_arch = "x86_64")]
    type AbiFnClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnSetRts = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const D3d12CpuDescriptorHandle,
        i32,
        *const D3d12CpuDescriptorHandle,
    );
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnSetRts = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const D3d12CpuDescriptorHandle,
        i32,
        *const D3d12CpuDescriptorHandle,
    );
    #[cfg(target_arch = "x86_64")]
    type AbiFnSetVps = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Viewport);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnSetVps = unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12Viewport);
    #[cfg(target_arch = "x86_64")]
    type AbiFnSetScs = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12Rect);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnSetScs = unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12Rect);
    #[cfg(target_arch = "x86_64")]
    type AbiFnSetTopo = unsafe extern "win64" fn(*mut GuestComObject, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnSetTopo = unsafe extern "system" fn(*mut GuestComObject, u32);
    #[cfg(target_arch = "x86_64")]
    type AbiFnDraw = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnDraw = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32, u32);
    #[cfg(target_arch = "x86_64")]
    type AbiFnClearRtv = unsafe extern "win64" fn(
        *mut GuestComObject,
        D3d12CpuDescriptorHandle,
        *const f32,
        u32,
        *const D3d12Rect,
    );
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnClearRtv = unsafe extern "system" fn(
        *mut GuestComObject,
        D3d12CpuDescriptorHandle,
        *const f32,
        u32,
        *const D3d12Rect,
    );
    #[cfg(target_arch = "x86_64")]
    type AbiFnEndQuery =
        unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject, u32, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnEndQuery =
        unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject, u32, u32);
    #[cfg(target_arch = "x86_64")]
    type AbiFnResolveQuery = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        u32,
        u32,
        u32,
        *mut GuestComObject,
        u64,
    );
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnResolveQuery = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        u32,
        u32,
        u32,
        *mut GuestComObject,
        u64,
    );
    #[cfg(target_arch = "x86_64")]
    type AbiFnMap = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const D3d12Range,
        *mut *mut c_void,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnMap = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const D3d12Range,
        *mut *mut c_void,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;

    unsafe {
        let dev = bridge.create_d3d12_device();
        let f_q: AbiFnCreateQueue = vslot(dev, 8);
        let f_alloc: AbiFnCreateAlloc = vslot(dev, 9);
        let f_pso: AbiFnCreatePso = vslot(dev, 10);
        let f_cl: AbiFnCreateCmdList = vslot(dev, 12);
        let f_dh: AbiFnCreateDescHeap = vslot(dev, 14);
        let f_rtv: AbiFnCreateRtv = vslot(dev, 20);
        let f_res: AbiFnCreateRes = vslot(dev, 27);
        let f_qh: AbiFnCreateQueryHeap = vslot(dev, 39);
        let f_rel: AbiFnRel = vslot(dev, 2);

        let mut queue = ptr::null_mut();
        assert_eq!(
            f_q(
                dev,
                &D3d12CommandQueueDesc::default(),
                ptr::null(),
                &mut queue
            ),
            S_OK
        );
        let mut ts_freq = 0u64;
        let f_freq: AbiFnGetTsFreq = vslot(queue, 16);
        assert_eq!(f_freq(queue, &mut ts_freq), S_OK);
        assert!(ts_freq > 0);

        let mut qh = ptr::null_mut();
        assert_eq!(
            f_qh(
                dev,
                &D3d12QueryHeapDesc {
                    ty: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    count: 4,
                    node_mask: 0,
                },
                ptr::null(),
                &mut qh,
            ),
            S_OK
        );

        let mut alloc = ptr::null_mut();
        assert_eq!(f_alloc(dev, 0, ptr::null(), &mut alloc), S_OK);

        let mut pso_desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
        pso_desc.vs = D3d12ShaderBytecode {
            p_shader_bytecode: vs_dxbc.as_ptr() as usize as u64,
            bytecode_length: vs_dxbc.len() as u64,
        };
        pso_desc.ps = D3d12ShaderBytecode {
            p_shader_bytecode: ps_dxbc.as_ptr() as usize as u64,
            bytecode_length: ps_dxbc.len() as u64,
        };
        pso_desc.num_render_targets = 1;
        pso_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        pso_desc.sample_desc = DxgiSampleDesc {
            count: 1,
            quality: 0,
        };
        let mut pso = ptr::null_mut();
        assert_eq!(f_pso(dev, &pso_desc, ptr::null(), &mut pso), S_OK);

        let mut rtv_heap = ptr::null_mut();
        assert_eq!(
            f_dh(
                dev,
                &D3d12DescriptorHeapDesc {
                    kind: 2,
                    num_descriptors: 1,
                    flags: 0,
                    node_mask: 0,
                },
                ptr::null(),
                &mut rtv_heap,
            ),
            S_OK
        );
        let mut rtv_cpu = D3d12CpuDescriptorHandle::default();
        let f_cpu_start: AbiFnHeapCpuStart = vslot(rtv_heap, 9);
        f_cpu_start(rtv_heap, &mut rtv_cpu);

        let mut rt_res = ptr::null_mut();
        assert_eq!(
            f_res(
                dev,
                &D3d12HeapProperties {
                    kind: 1,
                    ..Default::default()
                },
                0,
                &D3d12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    width: 512,
                    height: 512,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    flags: 0x1,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                ptr::null(),
                ptr::null(),
                &mut rt_res,
            ),
            S_OK
        );
        f_rtv(dev, rt_res, ptr::null(), rtv_cpu);

        let mut rb_res = ptr::null_mut();
        assert_eq!(
            f_res(
                dev,
                &D3d12HeapProperties {
                    kind: 3, // READBACK
                    ..Default::default()
                },
                0,
                &D3d12ResourceDesc {
                    dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    width: 256,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0,
                    },
                    layout: 1,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                ptr::null(),
                ptr::null(),
                &mut rb_res,
            ),
            S_OK
        );

        let mut cl = ptr::null_mut();
        assert_eq!(f_cl(dev, 0, 0, alloc, pso, ptr::null(), &mut cl), S_OK);
        let f_end_q: AbiFnEndQuery = vslot(cl, 53);
        let f_res_q: AbiFnResolveQuery = vslot(cl, 54);
        let f_clear_rtv: AbiFnClearRtv = vslot(cl, 48);
        let f_set_rts: AbiFnSetRts = vslot(cl, 46);
        let f_set_vp: AbiFnSetVps = vslot(cl, 21);
        let f_set_sc: AbiFnSetScs = vslot(cl, 22);
        let f_set_topo: AbiFnSetTopo = vslot(cl, 20);
        let f_draw: AbiFnDraw = vslot(cl, 12);
        let f_close: AbiFnClose = vslot(cl, 9);

        f_end_q(cl, qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        let clear = [0.1f32, 0.2, 0.3, 1.0];
        f_clear_rtv(cl, rtv_cpu, clear.as_ptr(), 0, ptr::null());
        f_set_rts(cl, 1, &rtv_cpu, 0, ptr::null());
        let vp = D3d12Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 512.0,
            height: 512.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3d12Rect {
            left: 0,
            top: 0,
            right: 512,
            bottom: 512,
        };
        f_set_vp(cl, 1, &vp);
        f_set_sc(cl, 1, &sc);
        f_set_topo(cl, 4);
        for _ in 0..16 {
            f_draw(cl, 3, 1, 0, 0);
        }
        f_end_q(cl, qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
        f_res_q(cl, qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, rb_res, 0);
        assert_eq!(f_close(cl), S_OK);

        let f_exec: AbiFnExecCl = vslot(queue, 10);
        f_exec(queue, 1, &cl);

        let f_map: AbiFnMap = vslot(rb_res, 8);
        let mut mapped: *mut c_void = ptr::null_mut();
        let rng = D3d12Range { begin: 0, end: 16 };
        assert_eq!(f_map(rb_res, 0, &rng, &mut mapped), S_OK);
        let stamps = std::slice::from_raw_parts(mapped.cast::<u64>(), 2);
        assert!(
            stamps[1] > stamps[0],
            "expected real GPU timestamp t1 > t0, got {stamps:?}"
        );
        let gpu_ms = ticks_to_ms(stamps[0], stamps[1], ts_freq, 64);
        assert!(
            gpu_ms > 0.001,
            "expected realistic non-zero GPU timing > 0.001 ms, got {gpu_ms:.6}"
        );
        assert!(
            (gpu_ms - 0.12).abs() > 1e-6 && (gpu_ms - 0.125).abs() > 1e-6,
            "must not return synthetic 0.12/0.125 ms placeholder, got {gpu_ms:.6}"
        );

        for o in [cl, rb_res, rt_res, rtv_heap, pso, alloc, qh, queue, dev] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn execute_bundle_replays_draws_and_disjoint_gpu_va_allocation() {
    let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-bundle-va-test",
        "AnotherLayer",
        "0.1.0",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let budget = sim.query_memory_budget().unwrap();
    let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).unwrap();

    #[cfg(target_arch = "x86_64")]
    type AbiFnRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnAlloc = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnAlloc = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCmdList = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCmdList = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCommitted = unsafe extern "win64" fn(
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
    type AbiFnCommitted = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnGpuVa = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnGpuVa = unsafe extern "system" fn(*mut GuestComObject) -> u64;
    #[cfg(target_arch = "x86_64")]
    type AbiFnClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnExecBundle = unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnExecBundle = unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject);
    #[cfg(target_arch = "x86_64")]
    type AbiFnSetVbs =
        unsafe extern "win64" fn(*mut GuestComObject, u32, u32, *const D3d12VertexBufferView);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnSetVbs =
        unsafe extern "system" fn(*mut GuestComObject, u32, u32, *const D3d12VertexBufferView);
    #[cfg(target_arch = "x86_64")]
    type AbiFnDraw = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnDraw = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32, u32);
    #[cfg(target_arch = "x86_64")]
    type AbiFnScGetBuf = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnScGetBuf = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    unsafe {
        let fac = bridge.create_dxgi_factory4();
        let dev = bridge.create_d3d12_device();
        let f_rel: AbiFnRel = vslot(dev, 2);

        let mut queue = ptr::null_mut();
        let f_cq: AbiFnCreateQueue = vslot(dev, 8);
        let qdesc = D3d12CommandQueueDesc::default();
        assert_eq!(f_cq(dev, &qdesc, ptr::null(), &mut queue), S_OK);

        // Create 1280x720 swapchain (>3.5 MB per backbuffer) BEFORE committing a vertex buffer.
        let mut sc = ptr::null_mut();
        let f_sc: AbiFnCreateScHwnd = vslot(fac, 15);
        let sc_desc = DxgiSwapChainDesc1 {
            width: 1280,
            height: 720,
            format: 28, // R8G8B8A8_UNORM
            buffer_usage: 0x20,
            buffer_count: 2,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            ..Default::default()
        };
        assert_eq!(
            f_sc(
                fac,
                queue,
                0x1001,
                &sc_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc
            ),
            S_OK
        );
        let mut bb0 = ptr::null_mut();
        let f_gb: AbiFnScGetBuf = vslot(sc, 9);
        assert_eq!(f_gb(sc, 0, ptr::null(), &mut bb0), S_OK);

        let mut vb_res = ptr::null_mut();
        let f_comm: AbiFnCommitted = vslot(dev, 27);
        let hp = D3d12HeapProperties {
            kind: 2,
            ..Default::default()
        };
        let rdesc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 1,
            ..Default::default()
        };
        assert_eq!(
            f_comm(
                dev,
                &hp,
                0,
                &rdesc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                ptr::null(),
                ptr::null(),
                &mut vb_res,
            ),
            S_OK
        );
        let f_gpu_va: AbiFnGpuVa = vslot(vb_res, 11);
        let vb_va = f_gpu_va(vb_res);
        let vb_id = (*vb_res).id;
        let bb0_id = (*bb0).id;
        {
            let st = bridge.state.lock().unwrap();
            let resolved = resolve_gpu_va(&st.resources, vb_va);
            assert_eq!(resolved, Some((vb_id, 0)));
            assert_ne!(resolved.map(|(r, _)| r), Some(bb0_id));
        }

        let mut direct_alloc = ptr::null_mut();
        let mut bundle_alloc = ptr::null_mut();
        let f_ca: AbiFnAlloc = vslot(dev, 9);
        assert_eq!(f_ca(dev, 0, ptr::null(), &mut direct_alloc), S_OK);
        assert_eq!(f_ca(dev, 1, ptr::null(), &mut bundle_alloc), S_OK);

        let mut direct_cl = ptr::null_mut();
        let mut bundle_cl = ptr::null_mut();
        let f_cl: AbiFnCmdList = vslot(dev, 12);
        assert_eq!(
            f_cl(
                dev,
                0,
                0,
                direct_alloc,
                ptr::null_mut(),
                ptr::null(),
                &mut direct_cl
            ),
            S_OK
        );
        assert_eq!(
            f_cl(
                dev,
                0,
                1,
                bundle_alloc,
                ptr::null_mut(),
                ptr::null(),
                &mut bundle_cl
            ),
            S_OK
        );

        let f_vbs: AbiFnSetVbs = vslot(bundle_cl, 44);
        let vbv = D3d12VertexBufferView {
            buffer_location: vb_va,
            size_in_bytes: 84,
            stride_in_bytes: 28,
        };
        f_vbs(bundle_cl, 0, 1, &vbv);
        let f_draw: AbiFnDraw = vslot(bundle_cl, 12);
        f_draw(bundle_cl, 3, 1, 0, 0);
        let f_close: AbiFnClose = vslot(bundle_cl, 9);
        assert_eq!(f_close(bundle_cl), S_OK);

        let f_exec_bundle: AbiFnExecBundle = vslot(direct_cl, 27);
        f_exec_bundle(direct_cl, bundle_cl);
        assert_eq!(f_close(direct_cl), S_OK);

        {
            let st = bridge.state.lock().unwrap();
            let ops = &st.cmd_lists[&(*direct_cl).id].ops;
            assert!(ops.iter().any(|op| matches!(
                op,
                RecordedD3d12Op::DrawInstanced {
                    vertex_count: 3,
                    ..
                }
            )));
            assert!(ops
                .iter()
                .any(|op| matches!(op, RecordedD3d12Op::SetVertexBuffers { .. })));
        }

        for o in [
            direct_cl,
            bundle_cl,
            direct_alloc,
            bundle_alloc,
            vb_res,
            bb0,
            sc,
            queue,
            dev,
            fac,
        ] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn root_sig_v3_visibility_list8_options12_and_uav_counter_work() {
    // Verify mid-batch indirect split preserves OM/RS/IA state across flushes and clears cleanly.
    let mut split = IndirectSplitRenderState::default();
    let pre_cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(7, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(8, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 1280.0, 720.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[320, 0, 960, 720]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(10, 64, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((11, 0, 57))),
    ];
    split.observe(&pre_cmds);
    let mut post_cmds = Vec::new();
    let mut post_refs = Vec::new();
    split.emit_into(&mut post_refs, &mut post_cmds);
    assert_eq!(post_cmds.len(), 6);
    assert!(post_refs.contains(&10) && post_refs.contains(&11));
    split.clear();
    post_cmds.clear();
    split.emit_into(&mut post_refs, &mut post_cmds);
    assert!(post_cmds.is_empty());

    let parsed_rs = ParsedRootSignature {
        params: vec![
            ParsedRootParam::Descriptor {
                kind: 2,
                shader_reg: 0,
                reg_space: 0,
                visibility: 1, // SHADER_VISIBILITY_VERTEX
            },
            ParsedRootParam::Constants {
                shader_reg: 0,
                reg_space: 0,
                num_32bit_values: 1,
                visibility: 5, // SHADER_VISIBILITY_PIXEL
            },
            ParsedRootParam::DescriptorTable {
                ranges: vec![ParsedDescriptorRange {
                    range_type: 0, // SRV
                    num_descriptors: 100,
                    base_shader_reg: 1,
                    reg_space: 0,
                    offset_in_table: 1,
                }],
                visibility: 5,
            },
        ],
        static_samplers: Vec::new(),
    };
    let alrs = encode_alrs_v3_blob(1, 0, &parsed_rs);
    assert!(alrs.starts_with(b"ALRS\x03\x00\x00\x00"));
    let decoded = decode_alrs_blob(&alrs);
    assert_eq!(decoded.params.len(), 3);
    match &decoded.params[0] {
        ParsedRootParam::Descriptor { visibility, .. } => assert_eq!(*visibility, 1),
        _ => panic!("expected Descriptor"),
    }
    match &decoded.params[1] {
        ParsedRootParam::Constants { visibility, .. } => assert_eq!(*visibility, 5),
        _ => panic!("expected Constants"),
    }
    match &decoded.params[2] {
        ParsedRootParam::DescriptorTable { visibility, .. } => assert_eq!(*visibility, 5),
        _ => panic!("expected DescriptorTable"),
    }

    let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-entry50-test",
        "AnotherLayer",
        "0.1.0",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let budget = sim.query_memory_budget().unwrap();
    let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).unwrap();

    #[cfg(target_arch = "x86_64")]
    type AbiFnRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnQi =
        unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnQi =
        unsafe extern "system" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCheckFeat =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCheckFeat =
        unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnAlloc = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnAlloc = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCmdList = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnCmdList = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnCommitted = unsafe extern "win64" fn(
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
    type AbiFnCommitted = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnHeap = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnHeap = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    unsafe {
        let dev = bridge.create_d3d12_device();
        let f_rel: AbiFnRel = vslot(dev, 2);

        // D3D12_FEATURE_D3D12_OPTIONS12 (41): EnhancedBarriersSupported = TRUE (12-byte struct)
        let f_feat: AbiFnCheckFeat = vslot(dev, 13);
        let mut opts12 = D3d12FeatureDataD3d12Options12 {
            ms_primitives_pipeline_statistic_includes_culled_primitives: -1,
            enhanced_barriers_supported: -1,
            relaxed_format_casting_supported: -1,
        };
        assert_eq!(
            f_feat(
                dev,
                41,
                (&raw mut opts12).cast(),
                size_of::<D3d12FeatureDataD3d12Options12>() as u32
            ),
            S_OK
        );
        assert_eq!(
            opts12,
            D3d12FeatureDataD3d12Options12 {
                ms_primitives_pipeline_statistic_includes_culled_primitives: 0,
                enhanced_barriers_supported: 1,
                relaxed_format_casting_supported: 0,
            }
        );

        let mut alloc = ptr::null_mut();
        let f_ca: AbiFnAlloc = vslot(dev, 9);
        assert_eq!(f_ca(dev, 0, ptr::null(), &mut alloc), S_OK);

        // CreateCommandList requesting ID3D12GraphicsCommandList8 & QI for List10
        let mut cl8 = ptr::null_mut();
        let f_cl: AbiFnCmdList = vslot(dev, 12);
        assert_eq!(
            f_cl(
                dev,
                0,
                0,
                alloc,
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST8,
                &mut cl8
            ),
            S_OK
        );
        let f_qi: AbiFnQi = vslot(cl8, 0);
        let mut cl10: *mut c_void = ptr::null_mut();
        assert_eq!(
            f_qi(cl8, &IID_ID3D12_GRAPHICS_COMMAND_LIST10, &mut cl10),
            S_OK
        );
        assert_eq!(cl10.cast::<GuestComObject>(), cl8);
        f_rel(cl8); // drop extra ref from QI

        // CreateUnorderedAccessView records counter resource + counter offset.
        let hp = D3d12HeapProperties {
            kind: 1,
            ..Default::default()
        };
        let bdesc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            width: 1024,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 1,
            ..Default::default()
        };
        let f_comm: AbiFnCommitted = vslot(dev, 27);
        let mut data_buf = ptr::null_mut();
        let mut cnt_buf = ptr::null_mut();
        assert_eq!(
            f_comm(
                dev,
                &hp,
                0,
                &bdesc,
                0,
                ptr::null(),
                ptr::null(),
                &mut data_buf
            ),
            S_OK
        );
        assert_eq!(
            f_comm(
                dev,
                &hp,
                0,
                &bdesc,
                0,
                ptr::null(),
                ptr::null(),
                &mut cnt_buf
            ),
            S_OK
        );
        let f_heap: AbiFnHeap = vslot(dev, 14);
        let hdesc = D3d12DescriptorHeapDesc {
            kind: 0,
            num_descriptors: 4,
            flags: 1,
            node_mask: 0,
        };
        let mut heap = ptr::null_mut();
        assert_eq!(f_heap(dev, &hdesc, ptr::null(), &mut heap), S_OK);
        let cpu_ptr = {
            let st = bridge.state.lock().unwrap();
            st.descriptor_heaps[&(*heap).id].cpu_start
        };
        // Raw Buffer UAV desc: format=0, ViewDim=1, FirstElement=0, NumElements=8, Stride=24, CounterOffset=64
        let mut uav_desc_words = [0u32; 10];
        uav_desc_words[1] = 1; // BUFFER
        uav_desc_words[4] = 8; // NumElements
        uav_desc_words[5] = 24; // StructureByteStride
        uav_desc_words[6] = 64; // CounterOffsetInBytes (low 32)
        d3d12_dev_create_uav_impl(
            dev,
            data_buf,
            cnt_buf,
            uav_desc_words.as_ptr().cast(),
            D3d12CpuDescriptorHandle { ptr: cpu_ptr },
        );
        {
            let st = bridge.state.lock().unwrap();
            match st.descriptors.get(&cpu_ptr) {
                Some(D3d12DescriptorEntry::Uav {
                    resource_id,
                    struct_stride,
                    counter_resource_id,
                    counter_offset,
                    ..
                }) => {
                    assert_eq!(*resource_id, (*data_buf).id);
                    assert_eq!(*struct_stride, 24);
                    assert_eq!(*counter_resource_id, Some((*cnt_buf).id));
                    assert_eq!(*counter_offset, 64);
                }
                other => panic!("unexpected UAV descriptor: {other:?}"),
            }
        }

        for o in [heap, cnt_buf, data_buf, cl8, alloc, dev] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn command_list7_barrier_begin_query_predication_waitable_swapchain_and_gs_pso_work() {
    let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-entry51-test",
        "AnotherLayer",
        "0.1.0",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let budget = sim.query_memory_budget().unwrap();
    let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).unwrap();
    bridge.attach_threading(Arc::new(ThreadingRuntime::new(Arc::new(
        std::sync::atomic::AtomicU64::new(0x1000),
    ))));

    unsafe {
        #[cfg(target_arch = "x86_64")]
        type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
        #[cfg(target_arch = "x86_64")]
        type AbiCq = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCq = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCa = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCa = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCl = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCl = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiBeginEndQuery =
            unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject, u32, u32);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiBeginEndQuery =
            unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject, u32, u32);
        #[cfg(target_arch = "x86_64")]
        type AbiSetPred =
            unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject, u64, u32);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiSetPred =
            unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject, u64, u32);
        #[cfg(target_arch = "x86_64")]
        type AbiBarrier =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiBarrier =
            unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
        #[cfg(target_arch = "x86_64")]
        type AbiCreateQh = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12QueryHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateQh = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12QueryHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiComm = unsafe extern "win64" fn(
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
        type AbiComm = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetWaitable = unsafe extern "win64" fn(*mut GuestComObject) -> *mut c_void;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetWaitable = unsafe extern "system" fn(*mut GuestComObject) -> *mut c_void;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateScHwnd = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateScHwnd = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;

        let fac = bridge.create_dxgi_factory4();
        let dev = bridge.create_d3d12_device();
        let f_rel: AbiRel = vslot(dev, 2);

        let f_cq: AbiCq = vslot(dev, 8);
        let mut queue = ptr::null_mut();
        let qdesc = D3d12CommandQueueDesc::default();
        assert_eq!(f_cq(dev, &qdesc, ptr::null(), &mut queue), S_OK);

        let f_sc: AbiCreateScHwnd = vslot(fac, 15);
        let mut sc = ptr::null_mut();
        let sc_desc = DxgiSwapChainDesc1 {
            width: 64,
            height: 64,
            format: 28,
            buffer_usage: 0x20,
            buffer_count: 2,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            ..Default::default()
        };
        assert_eq!(
            f_sc(
                fac,
                queue,
                0x2001,
                &sc_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc
            ),
            S_OK
        );
        let f_waitable: AbiGetWaitable = vslot(sc, 33);
        let ev0 = f_waitable(sc);
        let ev1 = f_waitable(sc);
        assert!(!ev0.is_null());
        assert!(!ev1.is_null());
        #[cfg(windows)]
        {
            assert_ne!(ev0, ev1);
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn CloseHandle(h_object: *mut c_void) -> i32;
            }
            assert_ne!(CloseHandle(ev0), 0);
            assert_ne!(CloseHandle(ev1), 0);
        }
        #[cfg(not(windows))]
        assert_eq!(ev0, ev1);

        let f_ca: AbiCa = vslot(dev, 9);
        let mut alloc = ptr::null_mut();
        assert_eq!(f_ca(dev, 0, ptr::null(), &mut alloc), S_OK);

        let f_cl: AbiCl = vslot(dev, 12);
        let mut cl = ptr::null_mut();
        assert_eq!(
            f_cl(
                dev,
                0,
                0,
                alloc,
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST7,
                &mut cl
            ),
            S_OK
        );

        let f_qh: AbiCreateQh = vslot(dev, 39);
        let mut qh = ptr::null_mut();
        let qhd = D3d12QueryHeapDesc {
            ty: 0,
            count: 2,
            node_mask: 0,
        };
        assert_eq!(f_qh(dev, &qhd, ptr::null(), &mut qh), S_OK);

        let f_comm: AbiComm = vslot(dev, 27);
        let mut tex = ptr::null_mut();
        let hp = D3d12HeapProperties {
            kind: 1,
            ..Default::default()
        };
        let tdesc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            ..Default::default()
        };
        assert_eq!(
            f_comm(dev, &hp, 0, &tdesc, 0, ptr::null(), ptr::null(), &mut tex),
            S_OK
        );

        let f_bq: AbiBeginEndQuery = vslot(cl, 52);
        let f_eq: AbiBeginEndQuery = vslot(cl, 53);
        let f_sp: AbiSetPred = vslot(cl, 55);
        let f_bar: AbiBarrier = vslot(cl, 80);
        let f_close: AbiClose = vslot(cl, 9);

        f_bq(cl, qh, 1, 0);
        f_eq(cl, qh, 1, 0);
        f_sp(cl, ptr::null_mut(), 0, 0);

        let tb = D3d12TextureBarrier {
            sync_before: 0,
            sync_after: 1,
            access_before: 0,
            access_after: 0x80,
            layout_before: 1,
            layout_after: 6,
            p_resource: tex,
            subresources: [0, 1, 0, 1, 0, 1],
            flags: 0,
        };
        let grp = D3d12BarrierGroup {
            kind: 1,
            num_barriers: 1,
            p_barriers: (&raw const tb).cast(),
        };
        f_bar(cl, 1, &grp);
        assert_eq!(f_close(cl), S_OK);

        {
            let st = bridge.state.lock().unwrap();
            let ops = &st.cmd_lists[&(*cl).id].ops;
            let tex_id = (*tex).id;
            assert!(ops
                .iter()
                .any(|op| matches!(op, RecordedD3d12Op::BeginQuery { query_type: 1, .. })));
            assert!(ops.iter().any(|op| matches!(
                op,
                RecordedD3d12Op::SetPredication {
                    buffer_res_id: 0,
                    ..
                }
            )));
            assert!(ops.iter().any(|op| {
                matches!(
                    op,
                    RecordedD3d12Op::EnhancedBarriers(barriers)
                        if barriers.iter().any(|b| matches!(
                            b,
                            D3d12ExecEnhancedBarrier::Texture(tb)
                                if tb.resource_id == tex_id && tb.layout_after == 6
                        ))
                )
            }));
        }

        // Test collect_dedup_exec_bindings GS binding shift (+200)
        let gs_bind = vec![al_shader::DxbcSpirvBinding {
            kind: al_shader::DxbcBindingKind::ConstantBuffer,
            register: 0,
            space: 0,
            spirv_binding: 0,
            vec4_count_or_stride: 4,
        }];
        let merged = collect_dedup_exec_bindings([&[], &[], &gs_bind]);
        assert_eq!(merged.len(), 1);
        assert_eq!(
            merged[0].spirv_binding,
            al_rhi::d3d12_vk_exec::GS_SPIRV_BINDING_OFFSET
        );

        for o in [tex, qh, cl, alloc, sc, queue, dev, fac] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn dxr_device5_state_object_shader_id_and_dispatch_rays_com_flow() {
    let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
    let mut caps = sim.capabilities().clone();
    if let Some(vk) = caps.vulkan.as_mut() {
        vk.ray_tracing_pipeline = true;
    }
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-entry52-dxr-com-test",
        "AnotherLayer",
        "0.1.0",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let budget = sim.query_memory_budget().unwrap();
    let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).unwrap();

    let dxil_rt = al_shader::build_m10_dxil_raytracing_lib_dxbc();
    let rs_parsed = ParsedRootSignature {
        params: vec![ParsedRootParam::DescriptorTable {
            ranges: vec![
                ParsedDescriptorRange {
                    range_type: 1, // UAV u0
                    num_descriptors: 1,
                    base_shader_reg: 0,
                    reg_space: 0,
                    offset_in_table: 0,
                },
                ParsedDescriptorRange {
                    range_type: 0, // SRV t0
                    num_descriptors: 1,
                    base_shader_reg: 0,
                    reg_space: 0,
                    offset_in_table: 1,
                },
            ],
            visibility: 0,
        }],
        static_samplers: Vec::new(),
    };
    let rs_blob = encode_alrs_v3_blob(1, 0, &rs_parsed);

    unsafe {
        #[cfg(target_arch = "x86_64")]
        type AbiQi =
            unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiQi =
            unsafe extern "system" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
        #[cfg(target_arch = "x86_64")]
        type AbiCheckFeat =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCheckFeat =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateRs = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const u8,
            usize,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateRs = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const u8,
            usize,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiPrebuild = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12BuildRaytracingAsInputs,
            *mut D3d12RaytracingAsPrebuildInfo,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiPrebuild = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12BuildRaytracingAsInputs,
            *mut D3d12RaytracingAsPrebuildInfo,
        );
        #[cfg(target_arch = "x86_64")]
        type AbiCreateSo = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12StateObjectDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateSo = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12StateObjectDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetShaderId =
            unsafe extern "win64" fn(*mut GuestComObject, *const u16) -> *mut c_void;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetShaderId =
            unsafe extern "system" fn(*mut GuestComObject, *const u16) -> *mut c_void;
        #[cfg(target_arch = "x86_64")]
        type AbiGetPipeStack = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetPipeStack = unsafe extern "system" fn(*mut GuestComObject) -> u64;
        #[cfg(target_arch = "x86_64")]
        type AbiSetPipeStack = unsafe extern "win64" fn(*mut GuestComObject, u64);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiSetPipeStack = unsafe extern "system" fn(*mut GuestComObject, u64);
        #[cfg(target_arch = "x86_64")]
        type AbiComm = unsafe extern "win64" fn(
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
        type AbiComm = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetVa = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetVa = unsafe extern "system" fn(*mut GuestComObject) -> u64;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateDh = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateDh = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiHeapCpu = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut D3d12CpuDescriptorHandle,
        ) -> *mut D3d12CpuDescriptorHandle;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiHeapCpu = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut D3d12CpuDescriptorHandle,
        ) -> *mut D3d12CpuDescriptorHandle;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateSrv = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            *const c_void,
            D3d12CpuDescriptorHandle,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateSrv = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            *const c_void,
            D3d12CpuDescriptorHandle,
        );
        #[cfg(target_arch = "x86_64")]
        type AbiCa = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCa = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCl = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCl = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiBuildAs = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12BuildRaytracingAsDesc,
            u32,
            *const c_void,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiBuildAs = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12BuildRaytracingAsDesc,
            u32,
            *const c_void,
        );
        #[cfg(target_arch = "x86_64")]
        type AbiSetPso1 = unsafe extern "win64" fn(*mut GuestComObject, *mut GuestComObject);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiSetPso1 = unsafe extern "system" fn(*mut GuestComObject, *mut GuestComObject);
        #[cfg(target_arch = "x86_64")]
        type AbiDispatchRays =
            unsafe extern "win64" fn(*mut GuestComObject, *const D3d12DispatchRaysDesc);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiDispatchRays =
            unsafe extern "system" fn(*mut GuestComObject, *const D3d12DispatchRaysDesc);
        #[cfg(target_arch = "x86_64")]
        type AbiClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;

        let dev = bridge.create_d3d12_device();
        let f_qi: AbiQi = vslot(dev, 0);
        let f_rel: AbiRel = vslot(dev, 2);

        let mut dev5_raw: *mut c_void = ptr::null_mut();
        assert_eq!(f_qi(dev, &IID_ID3D12_DEVICE5, &mut dev5_raw), S_OK);
        let dev5 = dev5_raw.cast::<GuestComObject>();

        // 1. CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5 = 27)
        let f_chk: AbiCheckFeat = vslot(dev5, 13);
        let mut opts5 = D3d12FeatureDataD3d12Options5::default();
        assert_eq!(
            f_chk(
                dev5,
                27,
                (&raw mut opts5).cast(),
                size_of::<D3d12FeatureDataD3d12Options5>() as u32
            ),
            S_OK
        );
        assert_eq!(opts5.raytracing_tier, 11);

        // 2. Global RootSignature
        let f_rs: AbiCreateRs = vslot(dev5, 16);
        let mut root_sig = ptr::null_mut();
        assert_eq!(
            f_rs(
                dev5,
                0,
                rs_blob.as_ptr(),
                rs_blob.len(),
                ptr::null(),
                &mut root_sig
            ),
            S_OK
        );

        // 3. Resources for VB, BLAS, TLAS, Scratch, InstanceDesc, SBT
        let f_comm: AbiComm = vslot(dev5, 27);
        let mk_buf = |sz: u64, heap_kind: u32, init_state: u32| {
            let mut r = ptr::null_mut();
            let hp = D3d12HeapProperties {
                kind: heap_kind,
                ..Default::default()
            };
            let d = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                width: sz,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                layout: 1,
                ..Default::default()
            };
            assert_eq!(
                f_comm(
                    dev5,
                    &hp,
                    0,
                    &d,
                    init_state,
                    ptr::null(),
                    ptr::null(),
                    &mut r
                ),
                S_OK
            );
            r
        };
        let vb = mk_buf(256, 2, 0x0C80);
        let blas = mk_buf(8192, 1, 0x400000);
        let tlas = mk_buf(8192, 1, 0x400000);
        let scratch = mk_buf(16384, 1, 0x8);
        let inst = mk_buf(256, 2, 0x0C80);
        let sbt = mk_buf(1024, 2, 0x0C80);

        let f_va: AbiGetVa = vslot(vb, 11);
        let vb_va = f_va(vb);
        let blas_va = f_va(blas);
        let tlas_va = f_va(tlas);
        let scratch_va = f_va(scratch);
        let inst_va = f_va(inst);
        let sbt_va = f_va(sbt);

        // 4. GetRaytracingAccelerationStructurePrebuildInfo
        let tri_geom = D3d12RaytracingGeometryDesc {
            kind: 0,
            flags: 1,
            triangles: D3d12RaytracingGeometryTrianglesDesc {
                transform3x4: 0,
                index_format: 0,
                vertex_format: 6,
                index_count: 0,
                vertex_count: 3,
                index_buffer: 0,
                vertex_buffer_start: vb_va,
                vertex_buffer_stride: 12,
            },
        };
        let blas_inputs = D3d12BuildRaytracingAsInputs {
            kind: 1,
            flags: 4,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_or_ptr: (&raw const tri_geom) as u64,
        };
        let f_prebuild: AbiPrebuild = vslot(dev5, 63);
        let mut pre_blas = D3d12RaytracingAsPrebuildInfo::default();
        f_prebuild(dev5, &blas_inputs, &mut pre_blas);
        assert!(pre_blas.result_data_max_size_in_bytes >= 256);
        assert!(pre_blas.scratch_data_size_in_bytes >= 256);

        let tlas_inputs = D3d12BuildRaytracingAsInputs {
            kind: 0,
            flags: 4,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_or_ptr: inst_va,
        };
        let mut pre_tlas = D3d12RaytracingAsPrebuildInfo::default();
        f_prebuild(dev5, &tlas_inputs, &mut pre_tlas);
        assert!(pre_tlas.result_data_max_size_in_bytes >= 256);

        // 5. CreateStateObject (DXIL library + HitGroup + ShaderConfig + PipelineConfig + GlobalRS)
        let w_rg: Vec<u16> = "MyRaygenShader\0".encode_utf16().collect();
        let w_ch: Vec<u16> = "MyClosestHitShader\0".encode_utf16().collect();
        let w_ms: Vec<u16> = "MyMissShader\0".encode_utf16().collect();
        let w_hg: Vec<u16> = "MyHitGroup\0".encode_utf16().collect();
        let exports = [
            D3d12ExportDesc {
                name: w_rg.as_ptr(),
                export_to_rename: ptr::null(),
                flags: 0,
            },
            D3d12ExportDesc {
                name: w_ch.as_ptr(),
                export_to_rename: ptr::null(),
                flags: 0,
            },
            D3d12ExportDesc {
                name: w_ms.as_ptr(),
                export_to_rename: ptr::null(),
                flags: 0,
            },
        ];
        let dxil_desc = D3d12DxilLibraryDesc {
            bytecode_ptr: dxil_rt.as_ptr(),
            bytecode_len: dxil_rt.len(),
            num_exports: 3,
            p_exports: exports.as_ptr(),
        };
        let hg_desc = D3d12HitGroupDesc {
            hit_group_export: w_hg.as_ptr(),
            kind: 0,
            any_hit: ptr::null(),
            closest_hit: w_ch.as_ptr(),
            intersection: ptr::null(),
        };
        let sh_cfg = D3d12RaytracingShaderConfig {
            max_payload_size: 16,
            max_attribute_size: 8,
        };
        let pipe_cfg = D3d12RaytracingPipelineConfig {
            max_trace_recursion_depth: 1,
        };
        let subobjects = [
            D3d12StateSubobject {
                kind: 5, // DXIL_LIBRARY
                p_desc: (&raw const dxil_desc).cast(),
            },
            D3d12StateSubobject {
                kind: 11, // HIT_GROUP
                p_desc: (&raw const hg_desc).cast(),
            },
            D3d12StateSubobject {
                kind: 9, // RAYTRACING_SHADER_CONFIG
                p_desc: (&raw const sh_cfg).cast(),
            },
            D3d12StateSubobject {
                kind: 10, // RAYTRACING_PIPELINE_CONFIG
                p_desc: (&raw const pipe_cfg).cast(),
            },
            D3d12StateSubobject {
                kind: 1, // GLOBAL_ROOT_SIGNATURE
                p_desc: (&raw const root_sig).cast(),
            },
        ];
        let so_desc = D3d12StateObjectDesc {
            kind: 3, // D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE
            num_subobjects: subobjects.len() as u32,
            p_subobjects: subobjects.as_ptr(),
        };
        let f_so: AbiCreateSo = vslot(dev5, 62);
        let mut so = ptr::null_mut();
        assert_eq!(
            f_so(dev5, &so_desc, &IID_ID3D12_STATE_OBJECT, &mut so),
            S_OK
        );
        assert!(!so.is_null());

        // 6. QueryInterface(ID3D12StateObjectProperties) -> GetShaderIdentifier + StackSize
        let mut props_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            vslot::<AbiQi>(so, 0)(so, &IID_ID3D12_STATE_OBJECT_PROPERTIES, &mut props_raw),
            S_OK
        );
        let so_props = props_raw.cast::<GuestComObject>();
        let f_id: AbiGetShaderId = vslot(so_props, 3);
        let f_get_stack: AbiGetPipeStack = vslot(so_props, 5);
        let f_set_stack: AbiSetPipeStack = vslot(so_props, 6);
        assert!(!f_id(so_props, w_rg.as_ptr()).is_null());
        assert!(!f_id(so_props, w_ms.as_ptr()).is_null());
        assert!(!f_id(so_props, w_hg.as_ptr()).is_null());
        f_set_stack(so_props, 8192);
        assert_eq!(f_get_stack(so_props), 8192);

        // 7. AS SRV via view_dim=11 + Location=tlas_va
        let mut heap = ptr::null_mut();
        let dh_desc = D3d12DescriptorHeapDesc {
            kind: 0,
            num_descriptors: 2,
            flags: 1,
            node_mask: 0,
        };
        assert_eq!(
            vslot::<AbiCreateDh>(dev5, 14)(dev5, &dh_desc, ptr::null(), &mut heap),
            S_OK
        );
        let mut cpu_start = D3d12CpuDescriptorHandle { ptr: 0 };
        vslot::<AbiHeapCpu>(heap, 9)(heap, &mut cpu_start);
        let mut srv_as_desc = [0u32; 8];
        srv_as_desc[0] = 0; // Format UNKNOWN
        srv_as_desc[1] = 11; // D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE
        srv_as_desc[2] = 0x1688;
        srv_as_desc[4] = (tlas_va & 0xffff_ffff) as u32;
        srv_as_desc[5] = (tlas_va >> 32) as u32;
        vslot::<AbiCreateSrv>(dev5, 18)(
            dev5,
            ptr::null_mut(),
            srv_as_desc.as_ptr().cast(),
            cpu_start,
        );
        {
            let st = bridge.state.lock().unwrap();
            assert!(matches!(
                st.descriptors.get(&cpu_start.ptr),
                Some(D3d12DescriptorEntry::AccelerationStructure { .. })
            ));
        }

        // 8. CommandList4 BuildRaytracingAccelerationStructure + SetPipelineState1 + DispatchRays
        let mut alloc = ptr::null_mut();
        assert_eq!(
            vslot::<AbiCa>(dev5, 9)(dev5, 0, ptr::null(), &mut alloc),
            S_OK
        );
        let mut cl = ptr::null_mut();
        assert_eq!(
            vslot::<AbiCl>(dev5, 12)(
                dev5,
                0,
                0,
                alloc,
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST4,
                &mut cl
            ),
            S_OK
        );
        let build_blas = D3d12BuildRaytracingAsDesc {
            dst_as_data: blas_va,
            inputs: blas_inputs,
            src_as_data: 0,
            scratch_as_data: scratch_va,
        };
        let build_tlas = D3d12BuildRaytracingAsDesc {
            dst_as_data: tlas_va,
            inputs: tlas_inputs,
            src_as_data: 0,
            scratch_as_data: scratch_va,
        };
        let f_build: AbiBuildAs = vslot(cl, 72);
        let f_set1: AbiSetPso1 = vslot(cl, 75);
        let f_dispatch_rays: AbiDispatchRays = vslot(cl, 76);
        f_build(cl, &build_blas, 0, ptr::null());
        f_build(cl, &build_tlas, 0, ptr::null());
        f_set1(cl, so);
        let dr_desc = D3d12DispatchRaysDesc {
            raygen: D3d12GpuVaRange {
                start_address: sbt_va,
                size_in_bytes: 64,
            },
            miss: D3d12GpuVaRangeAndStride {
                start_address: sbt_va + 64,
                size_in_bytes: 64,
                stride_in_bytes: 64,
            },
            hit_group: D3d12GpuVaRangeAndStride {
                start_address: sbt_va + 128,
                size_in_bytes: 64,
                stride_in_bytes: 64,
            },
            callable: D3d12GpuVaRangeAndStride::default(),
            width: 8,
            height: 8,
            depth: 1,
        };
        f_dispatch_rays(cl, &dr_desc);
        assert_eq!(vslot::<AbiClose>(cl, 9)(cl), S_OK);

        {
            let st = bridge.state.lock().unwrap();
            let ops = &st.cmd_lists[&(*cl).id].ops;
            assert_eq!(
                ops.iter()
                    .filter(|o| matches!(o, RecordedD3d12Op::BuildRaytracingAs { .. }))
                    .count(),
                2
            );
            assert!(ops
                .iter()
                .any(|o| matches!(o, RecordedD3d12Op::SetPipelineState1(_))));
            assert!(ops.iter().any(|o| matches!(
                o,
                RecordedD3d12Op::DispatchRays {
                    width: 8,
                    height: 8,
                    depth: 1,
                    ..
                }
            )));
        }

        for o in [
            cl, alloc, heap, so_props, so, sbt, inst, scratch, tlas, blas, vb, root_sig, dev5, dev,
        ] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn placed_heap_survives_early_release_alloc_info_above_32_and_null_fence_blocks() {
    let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer CPU Sim", 8 * 1024 * 1024 * 1024);
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-pr-g-unit",
        "AnotherLayer",
        "dev",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        recorder,
    )
    .unwrap();
    let dev = bridge.xbox_create_device();
    unsafe {
        #[cfg(target_arch = "x86_64")]
        type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
        let f_rel: AbiRel = vslot(dev, 2);

        // 1. GetResourceAllocationInfo with 40 buffer descriptors must not clamp at 32.
        let descs = vec![
            D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                alignment: 0,
                width: 65_536,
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
            40
        ];
        let mut alloc_info = D3d12ResourceAllocationInfo::default();
        d3d12_dev_get_resource_allocation_info_impl(
            dev,
            &mut alloc_info,
            0,
            descs.len() as u32,
            descs.as_ptr(),
        );
        assert!(
            alloc_info.size_in_bytes >= 40 * 65_536,
            "40 descriptors must not be clamped to 32 (got {})",
            alloc_info.size_in_bytes
        );

        // 2. Releasing ID3D12Heap before its placed resource must keep backing alive.
        let heap_desc = D3d12HeapDesc {
            size_in_bytes: 131_072,
            properties: D3d12HeapProperties {
                kind: 2, // UPLOAD
                ..Default::default()
            },
            alignment: 65_536,
            flags: 0,
        };
        let mut heap: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            d3d12_dev_create_heap_impl(dev, &heap_desc, &IID_ID3D12_HEAP, &mut heap),
            S_OK
        );
        let mut placed: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            d3d12_dev_create_placed_resource_impl(
                dev,
                heap,
                0,
                &descs[0],
                D3D12_RESOURCE_STATE_COMMON,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut placed,
            ),
            S_OK
        );
        // Release heap COM object first!
        assert_eq!(f_rel(heap), 0);
        // Placed resource Map must still succeed without UAF.
        let mut mapped: *mut c_void = ptr::null_mut();
        assert_eq!(
            d3d12_res_map_impl(placed, 0, ptr::null(), &mut mapped),
            S_OK
        );
        assert!(!mapped.is_null());
        *(mapped.cast::<u32>()) = 0xCAFE_BABE;
        assert_eq!(*(mapped.cast::<u32>()), 0xCAFE_BABE);
        assert_eq!(f_rel(placed), 0);
        assert!(
            bridge.state.lock().unwrap().heaps.is_empty(),
            "backing heap must be freed once last placed resource drops"
        );

        // 3. SetEventOnCompletion(value, NULL) must block until another thread signals.
        let mut fence: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            d3d12_dev_create_fence_impl(dev, 0, 0, &IID_ID3D12_FENCE, &mut fence),
            S_OK
        );
        let fence_id = (*fence).id;
        let b_sig = Arc::clone(&bridge);
        let sig_thread = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(15));
            b_sig.signal_fence_by_id(fence_id, 7).unwrap();
        });
        assert_eq!(
            d3d12_fence_set_event_on_completion_impl(fence, 7, ptr::null_mut()),
            S_OK
        );
        assert_eq!(d3d12_fence_get_completed_value_impl(fence), 7);
        sig_thread.join().unwrap();

        assert_eq!(f_rel(fence), 0);
        assert_eq!(f_rel(dev), 0);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn cpu_device2_options7_rts0_root_sig_mesh_stream_and_dispatch_mesh() {
    let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer CPU Sim", 8 * 1024 * 1024 * 1024);
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        FlightRecorder::new(ProvenanceMetadata::new(
            "d3d12-mesh-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )),
    )
    .expect("bridge");

    unsafe {
        let dev = bridge.xbox_create_device();
        let f_rel: AbiFnAddRef = vslot(dev, 2);
        #[cfg(target_arch = "x86_64")]
        type AbiCheckFeat =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCheckFeat =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
        let f_check: AbiCheckFeat = vslot(dev, 13);

        let mut sm = 0x65u32;
        assert_eq!(f_check(dev, 7, (&raw mut sm).cast::<c_void>(), 4), S_OK);
        assert_eq!(sm, 0x65);

        let mut opts7 = D3d12FeatureDataD3d12Options7::default();
        assert_eq!(
            f_check(
                dev,
                32,
                (&raw mut opts7).cast::<c_void>(),
                size_of::<D3d12FeatureDataD3d12Options7>() as u32
            ),
            S_OK
        );
        assert_eq!(opts7.mesh_shader_tier, 10);

        // Build a standard DXBC container with a Root Signature v1.1 (RTS0) chunk:
        // param 0: CBV b0 (vis=0), param 1: 2 root constants b1 (vis=0), param 2: SRV t0 (vis=7 MS)
        let mut rts = Vec::new();
        let params_off = 24u32;
        let p0_off = params_off + 3 * 12; // 60
        let p1_off = p0_off + 12; // 72
        let p2_off = p1_off + 12; // 84
        let end_off = p2_off + 12; // 96
        rts.extend_from_slice(&2u32.to_le_bytes()); // version 1.1
        rts.extend_from_slice(&3u32.to_le_bytes()); // num_params
        rts.extend_from_slice(&params_off.to_le_bytes());
        rts.extend_from_slice(&0u32.to_le_bytes()); // num_samplers
        rts.extend_from_slice(&end_off.to_le_bytes());
        rts.extend_from_slice(&0u32.to_le_bytes()); // flags
        for (kind, vis, off) in [(2u32, 0u32, p0_off), (1, 0, p1_off), (3, 7, p2_off)] {
            rts.extend_from_slice(&kind.to_le_bytes());
            rts.extend_from_slice(&vis.to_le_bytes());
            rts.extend_from_slice(&off.to_le_bytes());
        }
        // param 0 payload: CBV b0 space0 flags=0
        rts.extend_from_slice(&0u32.to_le_bytes());
        rts.extend_from_slice(&0u32.to_le_bytes());
        rts.extend_from_slice(&0u32.to_le_bytes());
        // param 1 payload: CONSTANTS b1 space0 n=2
        rts.extend_from_slice(&1u32.to_le_bytes());
        rts.extend_from_slice(&0u32.to_le_bytes());
        rts.extend_from_slice(&2u32.to_le_bytes());
        // param 2 payload: SRV t0 space0 flags=0
        rts.extend_from_slice(&0u32.to_le_bytes());
        rts.extend_from_slice(&0u32.to_le_bytes());
        rts.extend_from_slice(&0u32.to_le_bytes());

        let dxbc_rts = al_shader::dxbc::build_dxbc_container(&[(b"RTS0", &rts)]);
        #[cfg(target_arch = "x86_64")]
        type AbiCreateRs = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const u8,
            usize,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateRs = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const u8,
            usize,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        let f_rs: AbiCreateRs = vslot(dev, 16);
        let mut root_sig = ptr::null_mut();
        assert_eq!(
            f_rs(
                dev,
                0,
                dxbc_rts.as_ptr(),
                dxbc_rts.len(),
                &IID_ID3D12_ROOT_SIGNATURE,
                &mut root_sig
            ),
            S_OK
        );
        {
            let st = bridge.state.lock().unwrap();
            let prs = &st.parsed_root_sigs[&(*root_sig).id];
            assert_eq!(prs.params.len(), 3);
            assert!(matches!(
                prs.params[1],
                ParsedRootParam::Constants {
                    shader_reg: 1,
                    num_32bit_values: 2,
                    ..
                }
            ));
        }

        // Build stream PSO with subobject 0 (RS), 25 (MS), 2 (PS), 15 (RTV_FORMATS)
        let mut stream = [0u8; 104];
        stream[0..4].copy_from_slice(&0u32.to_le_bytes());
        stream[8..16].copy_from_slice(&(root_sig as usize as u64).to_le_bytes());
        stream[16..20].copy_from_slice(&25u32.to_le_bytes()); // MS
        stream[24..32].copy_from_slice(&(dxbc_rts.as_ptr() as usize as u64).to_le_bytes());
        stream[32..40].copy_from_slice(&dxbc_rts.len().to_le_bytes());
        stream[40..44].copy_from_slice(&15u32.to_le_bytes()); // RTV_FORMATS
        stream[44..48].copy_from_slice(&28u32.to_le_bytes());
        stream[76..80].copy_from_slice(&1u32.to_le_bytes()); // num_rts = 1
        let s_desc = D3d12PipelineStateStreamDesc {
            size_in_bytes: 80,
            p_pipeline_state_subobject_stream: stream.as_ptr() as usize as u64,
        };
        #[cfg(target_arch = "x86_64")]
        type AbiCreatePsoStream = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12PipelineStateStreamDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreatePsoStream = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12PipelineStateStreamDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        let f_stream_pso: AbiCreatePsoStream = vslot(dev, 47);
        let mut mesh_pso = ptr::null_mut();
        assert_eq!(
            f_stream_pso(dev, &s_desc, &IID_ID3D12_PIPELINE_STATE, &mut mesh_pso),
            S_OK
        );
        {
            let st = bridge.state.lock().unwrap();
            let entry = &st.psos[&(*mesh_pso).id];
            assert!(!entry.is_compute);
            assert_eq!(entry.root_signature_id, (*root_sig).id);
            assert_eq!(entry.num_rts, 1);
            assert_eq!(entry.rtv_formats[0], 28);
        }

        #[cfg(target_arch = "x86_64")]
        type AbiCreateAlloc = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateAlloc = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        let f_alloc: AbiCreateAlloc = vslot(dev, 9);
        let mut alloc = ptr::null_mut();
        assert_eq!(
            f_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc),
            S_OK
        );
        #[cfg(target_arch = "x86_64")]
        type AbiCreateCl = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateCl = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        let f_cl: AbiCreateCl = vslot(dev, 12);
        let mut cl = ptr::null_mut();
        assert_eq!(
            f_cl(
                dev,
                0,
                0,
                alloc,
                mesh_pso,
                &IID_ID3D12_GRAPHICS_COMMAND_LIST6,
                &mut cl
            ),
            S_OK
        );
        #[cfg(target_arch = "x86_64")]
        type AbiDispatchMesh = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiDispatchMesh = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32);
        let f_dm: AbiDispatchMesh = vslot(cl, 79);
        f_dm(cl, 16, 1, 1);
        {
            let st = bridge.state.lock().unwrap();
            assert!(st.cmd_lists[&(*cl).id]
                .ops
                .iter()
                .any(|op| matches!(op, RecordedD3d12Op::DispatchMesh { x: 16, y: 1, z: 1 })));
        }

        for o in [cl, alloc, mesh_pso, root_sig, dev] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn dxgi_output6_options6_vrs_and_hdr_swapchain_work_cleanly() {
    let sim = SimulatedRhiDevice::vulkan_baseline("Entry55", 8 * 1024 * 1024 * 1024);
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        FlightRecorder::new(ProvenanceMetadata::new(
            "hle-entry55-dxgi-vrs",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )),
    )
    .expect("bridge");
    unsafe {
        #[cfg(target_arch = "x86_64")]
        type AbiEnumAdapters1 =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiEnumAdapters1 =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiEnumOutputs =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiEnumOutputs =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiQi =
            unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiQi =
            unsafe extern "system" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetDesc1 =
            unsafe extern "win64" fn(*mut GuestComObject, *mut DxgiOutputDesc1) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetDesc1 =
            unsafe extern "system" fn(*mut GuestComObject, *mut DxgiOutputDesc1) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCheckFs =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCheckFs =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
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
        type AbiCreateAlloc = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateAlloc = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateCl = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateCl = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateScHwnd = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateScHwnd = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u64,
            *const DxgiSwapChainDesc1,
            *const c_void,
            *mut c_void,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiSetRate = unsafe extern "win64" fn(*mut GuestComObject, u32, *const [u32; 2]);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiSetRate = unsafe extern "system" fn(*mut GuestComObject, u32, *const [u32; 2]);
        #[cfg(target_arch = "x86_64")]
        type AbiCheckCs = unsafe extern "win64" fn(*mut GuestComObject, u32, *mut u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCheckCs = unsafe extern "system" fn(*mut GuestComObject, u32, *mut u32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiSetCs = unsafe extern "win64" fn(*mut GuestComObject, u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiSetCs = unsafe extern "system" fn(*mut GuestComObject, u32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiSetHdr =
            unsafe extern "win64" fn(*mut GuestComObject, u32, u32, *const c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiSetHdr =
            unsafe extern "system" fn(*mut GuestComObject, u32, u32, *const c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;

        let factory = bridge.create_dxgi_factory4();
        let f_enum_ad: AbiEnumAdapters1 = vslot(factory, 12);
        let mut adapter = ptr::null_mut();
        assert_eq!(f_enum_ad(factory, 0, &mut adapter), S_OK);
        let f_enum_out: AbiEnumOutputs = vslot(adapter, 7);
        let mut out = ptr::null_mut();
        assert_eq!(f_enum_out(adapter, 0, &mut out), S_OK);
        let f_qi: AbiQi = vslot(out, 0);
        let mut out6_void = ptr::null_mut();
        assert_eq!(f_qi(out, &IID_IDXGI_OUTPUT6, &mut out6_void), S_OK);
        let out6 = out6_void.cast::<GuestComObject>();
        let f_desc1: AbiGetDesc1 = vslot(out6, 27);
        let mut desc1: DxgiOutputDesc1 = std::mem::zeroed();
        assert_eq!(f_desc1(out6, &mut desc1), S_OK);
        assert_eq!(desc1.attached_to_desktop, 1);
        assert!(desc1.desktop_coordinates.right >= 640);

        let dev = bridge.create_d3d12_device();
        let f_cfs: AbiCheckFs = vslot(dev, 13);
        let mut opts6 = D3d12FeatureDataD3d12Options6::default();
        assert_eq!(
            f_cfs(
                dev,
                30,
                (&raw mut opts6).cast(),
                size_of::<D3d12FeatureDataD3d12Options6>() as u32
            ),
            S_OK
        );
        assert_eq!(opts6.variable_shading_rate_tier, 1);

        let f_q: AbiCreateQ = vslot(dev, 8);
        let mut q = ptr::null_mut();
        let qd = D3d12CommandQueueDesc::default();
        assert_eq!(f_q(dev, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q), S_OK);

        let f_alloc: AbiCreateAlloc = vslot(dev, 9);
        let mut alloc = ptr::null_mut();
        assert_eq!(
            f_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc),
            S_OK
        );

        let f_cl: AbiCreateCl = vslot(dev, 12);
        let mut cl = ptr::null_mut();
        assert_eq!(
            f_cl(
                dev,
                0,
                0,
                alloc,
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST6,
                &mut cl
            ),
            S_OK
        );

        let f_rs: AbiSetRate = vslot(cl, 77);
        let combs = [1u32, 0u32];
        f_rs(cl, 0x5, &combs); // 2x2 shading rate
        assert!(bridge.state.lock().unwrap().cmd_lists[&(*cl).id]
            .ops
            .iter()
            .any(|op| matches!(
                op,
                RecordedD3d12Op::SetShadingRate {
                    width: 2,
                    height: 2,
                    ..
                }
            )));

        let sc_desc = DxgiSwapChainDesc1 {
            width: 640,
            height: 480,
            format: 24,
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
        let f_sc_hwnd: AbiCreateScHwnd = vslot(factory, 15);
        let mut sc = ptr::null_mut();
        assert_eq!(
            f_sc_hwnd(
                factory,
                q,
                0,
                &sc_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc
            ),
            S_OK
        );
        let mut sc4_void = ptr::null_mut();
        let f_sc_qi: AbiQi = vslot(sc, 0);
        assert_eq!(f_sc_qi(sc, &IID_IDXGI_SWAP_CHAIN4, &mut sc4_void), S_OK);
        let sc4 = sc4_void.cast::<GuestComObject>();
        let f_chk_cs: AbiCheckCs = vslot(sc4, 37);
        let mut sup = 0u32;
        assert_eq!(f_chk_cs(sc4, 0xC, &mut sup), S_OK);
        assert_eq!(sup, 0x1);
        let f_set_cs: AbiSetCs = vslot(sc4, 38);
        assert_eq!(f_set_cs(sc4, 0x1), S_OK);
        let f_set_hdr: AbiSetHdr = vslot(sc4, 40);
        let hdr_bytes = [0u8; 28];
        assert_eq!(f_set_hdr(sc4, 1, 28, hdr_bytes.as_ptr().cast()), S_OK);

        let f_rel: AbiRel = vslot(dev, 2);
        for o in [sc4, sc, cl, alloc, q, dev, out6, out, adapter, factory] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn entry56_depth_bounds_pso_cache_residency_and_reserved_com_work() {
    let mut sim = SimulatedRhiDevice::vulkan_baseline("Entry56", 512 * 1024 * 1024);
    let mut caps = sim.capabilities().clone();
    if let Some(ref mut vk) = caps.vulkan {
        vk.depth_bounds = true;
        vk.sparse_binding = true;
        vk.sparse_residency_image_2d = true;
    }
    let budget = sim.query_memory_budget().unwrap();
    let _ = &mut sim;
    let bridge = D3D12ComBridge::new(
        caps,
        budget,
        None,
        None,
        FlightRecorder::new(ProvenanceMetadata::new(
            "hle-entry56-quartet",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )),
    )
    .expect("bridge");

    unsafe {
        #[cfg(target_arch = "x86_64")]
        type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
        #[cfg(target_arch = "x86_64")]
        type AbiEnumAdapters1 =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiEnumAdapters1 =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCheckFs =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCheckFs =
            unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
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
        type AbiCreateAlloc = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateAlloc = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateCl = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateCl = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut GuestComObject,
            *mut GuestComObject,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiSetDepthBounds = unsafe extern "win64" fn(*mut GuestComObject, f32, f32);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiSetDepthBounds = unsafe extern "system" fn(*mut GuestComObject, f32, f32);
        #[cfg(target_arch = "x86_64")]
        type AbiCreateGfxPso = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateGfxPso = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateCmpPso = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateCmpPso = unsafe extern "system" fn(
            *mut GuestComObject,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateStreamPso = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12PipelineStateStreamDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateStreamPso = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12PipelineStateStreamDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetCachedBlob =
            unsafe extern "win64" fn(*mut GuestComObject, *mut *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetCachedBlob =
            unsafe extern "system" fn(*mut GuestComObject, *mut *mut GuestComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiBlobPtr = unsafe extern "win64" fn(*mut GuestComObject) -> *mut c_void;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiBlobPtr = unsafe extern "system" fn(*mut GuestComObject) -> *mut c_void;
        #[cfg(target_arch = "x86_64")]
        type AbiBlobSize = unsafe extern "win64" fn(*mut GuestComObject) -> usize;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiBlobSize = unsafe extern "system" fn(*mut GuestComObject) -> usize;
        #[cfg(target_arch = "x86_64")]
        type AbiCreatePlib = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const c_void,
            usize,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreatePlib = unsafe extern "system" fn(
            *mut GuestComObject,
            *const c_void,
            usize,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiPlibStore =
            unsafe extern "win64" fn(*mut GuestComObject, *const u16, *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiPlibStore =
            unsafe extern "system" fn(*mut GuestComObject, *const u16, *mut GuestComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiPlibLoadGfx = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const u16,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiPlibLoadGfx = unsafe extern "system" fn(
            *mut GuestComObject,
            *const u16,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiPlibLoadCmp = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const u16,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiPlibLoadCmp = unsafe extern "system" fn(
            *mut GuestComObject,
            *const u16,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiPlibLoadStream = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const u16,
            *const D3d12PipelineStateStreamDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiPlibLoadStream = unsafe extern "system" fn(
            *mut GuestComObject,
            *const u16,
            *const D3d12PipelineStateStreamDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiPlibSerSize = unsafe extern "win64" fn(*mut GuestComObject) -> usize;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiPlibSerSize = unsafe extern "system" fn(*mut GuestComObject) -> usize;
        #[cfg(target_arch = "x86_64")]
        type AbiPlibSerialize =
            unsafe extern "win64" fn(*mut GuestComObject, *mut c_void, usize) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiPlibSerialize =
            unsafe extern "system" fn(*mut GuestComObject, *mut c_void, usize) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiPdGet = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const Guid,
            *mut u32,
            *mut c_void,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiPdGet = unsafe extern "system" fn(
            *mut GuestComObject,
            *const Guid,
            *mut u32,
            *mut c_void,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiPdSet =
            unsafe extern "win64" fn(*mut GuestComObject, *const Guid, u32, *const c_void) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiPdSet =
            unsafe extern "system" fn(*mut GuestComObject, *const Guid, u32, *const c_void) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiPdSetIface =
            unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiPdSetIface =
            unsafe extern "system" fn(*mut GuestComObject, *const Guid, *mut GuestComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateHeap = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12HeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateHeap = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12HeapDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateFence = unsafe extern "win64" fn(
            *mut GuestComObject,
            u64,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateFence = unsafe extern "system" fn(
            *mut GuestComObject,
            u64,
            u32,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiFenceCompleted = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFenceCompleted = unsafe extern "system" fn(*mut GuestComObject) -> u64;
        #[cfg(target_arch = "x86_64")]
        type AbiMakeRes =
            unsafe extern "win64" fn(*mut GuestComObject, u32, *const *mut GuestComObject) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiMakeRes =
            unsafe extern "system" fn(*mut GuestComObject, u32, *const *mut GuestComObject) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiSetPri = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            *const *mut GuestComObject,
            *const u32,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiSetPri = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            *const *mut GuestComObject,
            *const u32,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiEnqueueRes = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *const *mut GuestComObject,
            *mut GuestComObject,
            u64,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiEnqueueRes = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *const *mut GuestComObject,
            *mut GuestComObject,
            u64,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiRegBudget = unsafe extern "win64" fn(*mut GuestComObject, usize, *mut u32) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRegBudget = unsafe extern "system" fn(*mut GuestComObject, usize, *mut u32) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiUnregBudget = unsafe extern "win64" fn(*mut GuestComObject, u32);
        #[cfg(not(target_arch = "x86_64"))]
        type AbiUnregBudget = unsafe extern "system" fn(*mut GuestComObject, u32);
        #[cfg(target_arch = "x86_64")]
        type AbiQueryVram = unsafe extern "win64" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut DxgiQueryVideoMemoryInfo,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiQueryVram = unsafe extern "system" fn(
            *mut GuestComObject,
            u32,
            u32,
            *mut DxgiQueryVideoMemoryInfo,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateReserved = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateReserved = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(target_arch = "x86_64")]
        type AbiGetTiling = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            *mut u32,
            *mut D3d12PackedMipInfo,
            *mut D3d12TileShape,
            *mut u32,
            u32,
            *mut D3d12SubresourceTiling,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiGetTiling = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            *mut u32,
            *mut D3d12PackedMipInfo,
            *mut D3d12TileShape,
            *mut u32,
            u32,
            *mut D3d12SubresourceTiling,
        );
        #[cfg(target_arch = "x86_64")]
        type AbiUpdateTiles = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u32,
            *const D3d12TiledResourceCoordinate,
            *const D3d12TileRegionSize,
            *mut GuestComObject,
            u32,
            *const u32,
            *const u32,
            *const u32,
            u32,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiUpdateTiles = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            u32,
            *const D3d12TiledResourceCoordinate,
            *const D3d12TileRegionSize,
            *mut GuestComObject,
            u32,
            *const u32,
            *const u32,
            *const u32,
            u32,
        );
        #[cfg(target_arch = "x86_64")]
        type AbiCopyTiles = unsafe extern "win64" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            *const D3d12TiledResourceCoordinate,
            *mut GuestComObject,
            *const D3d12TiledResourceCoordinate,
            *const D3d12TileRegionSize,
            u32,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCopyTiles = unsafe extern "system" fn(
            *mut GuestComObject,
            *mut GuestComObject,
            *const D3d12TiledResourceCoordinate,
            *mut GuestComObject,
            *const D3d12TiledResourceCoordinate,
            *const D3d12TileRegionSize,
            u32,
        );

        let factory = bridge.create_dxgi_factory4();
        let f_enum_ad: AbiEnumAdapters1 = vslot(factory, 12);
        let mut adapter = ptr::null_mut();
        assert_eq!(f_enum_ad(factory, 0, &mut adapter), S_OK);
        let dev = bridge.create_d3d12_device();
        let f_rel: AbiRel = vslot(dev, 2);

        // 1. DepthBounds feature support + DEPTH_STENCIL1 stream + OMSetDepthBounds
        let f_cfs: AbiCheckFs = vslot(dev, 13);
        let mut opts = D3d12FeatureDataD3d12Options::default();
        assert_eq!(
            f_cfs(
                dev,
                0,
                (&raw mut opts).cast(),
                size_of::<D3d12FeatureDataD3d12Options>() as u32
            ),
            S_OK
        );
        assert_eq!(opts.tiled_resources_tier, 3);
        let mut opts2 = D3d12FeatureDataD3d12Options2::default();
        assert_eq!(
            f_cfs(
                dev,
                18,
                (&raw mut opts2).cast(),
                size_of::<D3d12FeatureDataD3d12Options2>() as u32
            ),
            S_OK
        );
        assert_eq!(opts2.depth_bounds_test_supported, 1);

        let mut stream_buf = [0u8; 128];
        stream_buf[0..4].copy_from_slice(&0u32.to_le_bytes()); // ROOT_SIGNATURE (step 16)
        stream_buf[16..20].copy_from_slice(&21u32.to_le_bytes()); // DEPTH_STENCIL1 (step 64)
        stream_buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // DepthEnable = TRUE
        stream_buf[24..28].copy_from_slice(&1u32.to_le_bytes()); // DepthWriteMask = ALL
        stream_buf[28..32].copy_from_slice(&2u32.to_le_bytes()); // DepthFunc = LESS
        stream_buf[72..76].copy_from_slice(&1u32.to_le_bytes()); // DepthBoundsTestEnable = TRUE (+56)
        stream_buf[80..84].copy_from_slice(&15u32.to_le_bytes()); // RENDER_TARGET_FORMATS (step 40)
        stream_buf[84..88].copy_from_slice(&DXGI_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
        stream_buf[116..120].copy_from_slice(&1u32.to_le_bytes());
        stream_buf[120..124].copy_from_slice(&16u32.to_le_bytes()); // DEPTH_STENCIL_FORMAT (step 8)
        stream_buf[124..128].copy_from_slice(&40u32.to_le_bytes()); // D32_FLOAT
        let sdesc = D3d12PipelineStateStreamDesc {
            size_in_bytes: stream_buf.len(),
            p_pipeline_state_subobject_stream: stream_buf.as_ptr() as u64,
        };
        let f_stream_pso: AbiCreateStreamPso = vslot(dev, 47);
        let mut db_pso = ptr::null_mut();
        assert_eq!(
            f_stream_pso(dev, &sdesc, &IID_ID3D12_PIPELINE_STATE, &mut db_pso),
            S_OK
        );
        assert!(bridge.state.lock().unwrap().psos[&(*db_pso).id].depth_bounds_test_enable);

        let f_q: AbiCreateQ = vslot(dev, 8);
        let mut q = ptr::null_mut();
        let qd = D3d12CommandQueueDesc::default();
        assert_eq!(f_q(dev, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q), S_OK);
        let f_alloc: AbiCreateAlloc = vslot(dev, 9);
        let mut alloc = ptr::null_mut();
        assert_eq!(
            f_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc),
            S_OK
        );
        let f_cl: AbiCreateCl = vslot(dev, 12);
        let mut cl = ptr::null_mut();
        assert_eq!(
            f_cl(
                dev,
                0,
                0,
                alloc,
                db_pso,
                &IID_ID3D12_GRAPHICS_COMMAND_LIST1,
                &mut cl
            ),
            S_OK
        );
        let f_db: AbiSetDepthBounds = vslot(cl, 62);
        f_db(cl, 0.2, 0.8);
        assert!(bridge.state.lock().unwrap().cmd_lists[&(*cl).id]
            .ops
            .iter()
            .any(|op| matches!(
                op,
                RecordedD3d12Op::SetDepthBounds { min, max }
                if (*min - 0.2).abs() < 1e-6 && (*max - 0.8).abs() < 1e-6
            )));

        // 2. GetCachedBlob + CachedPSO + PipelineLibrary store/load/serialize/reload/corrupt
        let vs_dxbc = al_shader::build_m8_dxil_vertex_dxbc();
        let ps_dxbc = al_shader::build_m8_dxil_pixel_dxbc();
        let mut raw_pso = [0u8; 656];
        raw_pso[8..16].copy_from_slice(&(vs_dxbc.as_ptr() as u64).to_le_bytes());
        raw_pso[16..24].copy_from_slice(&(vs_dxbc.len() as u64).to_le_bytes());
        raw_pso[24..32].copy_from_slice(&(ps_dxbc.as_ptr() as u64).to_le_bytes());
        raw_pso[32..40].copy_from_slice(&(ps_dxbc.len() as u64).to_le_bytes());
        raw_pso[572..576].copy_from_slice(&3u32.to_le_bytes());
        raw_pso[576..580].copy_from_slice(&1u32.to_le_bytes());
        raw_pso[580..584].copy_from_slice(&DXGI_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
        raw_pso[616..620].copy_from_slice(&1u32.to_le_bytes());
        let f_create_gfx: AbiCreateGfxPso = vslot(dev, 10);
        let mut gfx_pso = ptr::null_mut();
        assert_eq!(
            f_create_gfx(
                dev,
                raw_pso.as_ptr().cast(),
                &IID_ID3D12_PIPELINE_STATE,
                &mut gfx_pso
            ),
            S_OK
        );
        let f_get_cached: AbiGetCachedBlob = vslot(gfx_pso, 8);
        let mut cached_blob = ptr::null_mut();
        assert_eq!(f_get_cached(gfx_pso, &mut cached_blob), S_OK);
        let f_blob_ptr: AbiBlobPtr = vslot(cached_blob, 3);
        let f_blob_sz: AbiBlobSize = vslot(cached_blob, 4);
        let blob_ptr = f_blob_ptr(cached_blob);
        let blob_len = f_blob_sz(cached_blob);
        assert!(blob_len > 32);

        let mut cached_pso_desc = raw_pso;
        cached_pso_desc[632..640].copy_from_slice(&(blob_ptr as u64).to_le_bytes());
        cached_pso_desc[640..648].copy_from_slice(&(blob_len as u64).to_le_bytes());
        let mut gfx_pso_reused = ptr::null_mut();
        assert_eq!(
            f_create_gfx(
                dev,
                cached_pso_desc.as_ptr().cast(),
                &IID_ID3D12_PIPELINE_STATE,
                &mut gfx_pso_reused
            ),
            S_OK
        );
        let mut bad_blob = [0xFFu8; 64];
        let mut corrupt_pso_desc = raw_pso;
        corrupt_pso_desc[632..640].copy_from_slice(&(bad_blob.as_mut_ptr() as u64).to_le_bytes());
        corrupt_pso_desc[640..648].copy_from_slice(&(bad_blob.len() as u64).to_le_bytes());
        let mut corrupt_out = ptr::null_mut();
        assert_eq!(
            f_create_gfx(
                dev,
                corrupt_pso_desc.as_ptr().cast(),
                &IID_ID3D12_PIPELINE_STATE,
                &mut corrupt_out
            ),
            E_INVALIDARG
        );

        let cs_dxbc = al_shader::build_m8_dxil_compute_dxbc();
        let mut cmp_desc = [0u8; 56];
        cmp_desc[8..16].copy_from_slice(&(cs_dxbc.as_ptr() as u64).to_le_bytes());
        cmp_desc[16..24].copy_from_slice(&(cs_dxbc.len() as u64).to_le_bytes());
        let f_create_cmp: AbiCreateCmpPso = vslot(dev, 11);
        let mut cmp_pso = ptr::null_mut();
        assert_eq!(
            f_create_cmp(
                dev,
                cmp_desc.as_ptr().cast(),
                &IID_ID3D12_PIPELINE_STATE,
                &mut cmp_pso
            ),
            S_OK
        );

        let f_create_plib: AbiCreatePlib = vslot(dev, 44);
        let mut bad_plib = ptr::null_mut();
        assert_eq!(
            f_create_plib(
                dev,
                bad_blob.as_ptr().cast(),
                bad_blob.len(),
                &IID_ID3D12_PIPELINE_LIBRARY,
                &mut bad_plib
            ),
            E_INVALIDARG
        );
        let mut plib = ptr::null_mut();
        assert_eq!(
            f_create_plib(
                dev,
                ptr::null(),
                0,
                &IID_ID3D12_PIPELINE_LIBRARY1,
                &mut plib
            ),
            S_OK
        );
        let f_store: AbiPlibStore = vslot(plib, 8);
        let f_load_gfx: AbiPlibLoadGfx = vslot(plib, 9);
        let f_load_cmp: AbiPlibLoadCmp = vslot(plib, 10);
        let f_ser_size: AbiPlibSerSize = vslot(plib, 11);
        let f_ser: AbiPlibSerialize = vslot(plib, 12);
        let f_load_stream: AbiPlibLoadStream = vslot(plib, 13);
        let name_gfx: Vec<u16> = "main_gfx\0".encode_utf16().collect();
        let name_cmp: Vec<u16> = "main_cmp\0".encode_utf16().collect();
        let name_db: Vec<u16> = "depth_stream\0".encode_utf16().collect();
        assert_eq!(f_store(plib, name_gfx.as_ptr(), gfx_pso), S_OK);
        assert_eq!(f_store(plib, name_gfx.as_ptr(), gfx_pso), E_INVALIDARG); // duplicate
        assert_eq!(f_store(plib, name_cmp.as_ptr(), cmp_pso), S_OK);
        assert_eq!(f_store(plib, name_db.as_ptr(), db_pso), S_OK);

        let ser_sz = f_ser_size(plib);
        assert!(ser_sz > 64);
        let mut lib_bytes = vec![0u8; ser_sz];
        assert_eq!(
            f_ser(plib, lib_bytes.as_mut_ptr().cast(), lib_bytes.len()),
            S_OK
        );

        let mut plib2 = ptr::null_mut();
        assert_eq!(
            f_create_plib(
                dev,
                lib_bytes.as_ptr().cast(),
                lib_bytes.len(),
                &IID_ID3D12_PIPELINE_LIBRARY1,
                &mut plib2
            ),
            S_OK
        );
        let mut loaded_gfx = ptr::null_mut();
        let mut loaded_cmp = ptr::null_mut();
        let mut loaded_db = ptr::null_mut();
        assert_eq!(
            f_load_gfx(
                plib2,
                name_gfx.as_ptr(),
                raw_pso.as_ptr().cast(),
                &IID_ID3D12_PIPELINE_STATE,
                &mut loaded_gfx
            ),
            S_OK
        );
        assert_eq!(
            f_load_cmp(
                plib2,
                name_cmp.as_ptr(),
                cmp_desc.as_ptr().cast(),
                &IID_ID3D12_PIPELINE_STATE,
                &mut loaded_cmp
            ),
            S_OK
        );
        assert_eq!(
            f_load_stream(
                plib2,
                name_db.as_ptr(),
                &sdesc,
                &IID_ID3D12_PIPELINE_STATE,
                &mut loaded_db
            ),
            S_OK
        );
        assert!(bridge.state.lock().unwrap().psos[&(*loaded_db).id].depth_bounds_test_enable);

        // 3. PrivateData vtables (ID3D12Object vs IDXGIObject) + Residency + Reserved + Tiles
        let f_create_heap: AbiCreateHeap = vslot(dev, 28);
        let heap_desc = D3d12HeapDesc {
            size_in_bytes: 512 * 1024,
            properties: D3d12HeapProperties {
                kind: 1,
                cpu_page_property: 0,
                memory_pool_preference: 0,
                creation_node_mask: 1,
                visible_node_mask: 1,
            },
            alignment: 65536,
            flags: 0,
        };
        let mut heap = ptr::null_mut();
        assert_eq!(
            f_create_heap(dev, &heap_desc, &IID_ID3D12_HEAP, &mut heap),
            S_OK
        );
        let mut fence = ptr::null_mut();
        let f_create_fence: AbiCreateFence = vslot(dev, 36);
        assert_eq!(
            f_create_fence(dev, 0, 0, &IID_ID3D12_FENCE, &mut fence),
            S_OK
        );
        let f_fence_val: AbiFenceCompleted = vslot(fence, 8);

        let test_guid = Guid::new(0x11223344, 0x5566, 0x7788, [1, 2, 3, 4, 5, 6, 7, 8]);
        let f_d12_get_pd: AbiPdGet = vslot(dev, 3);
        let f_d12_set_pd: AbiPdSet = vslot(dev, 4);
        let f_d12_set_iface: AbiPdSetIface = vslot(dev, 5);
        let f_dxgi_set_pd: AbiPdSet = vslot(adapter, 3);
        let f_dxgi_set_iface: AbiPdSetIface = vslot(adapter, 4);
        let f_dxgi_get_pd: AbiPdGet = vslot(adapter, 5);
        let mut sz = 4u32;
        let mut tmp = [0u8; 4];
        assert_eq!(
            f_d12_get_pd(dev, &test_guid, &mut sz, tmp.as_mut_ptr().cast()),
            DXGI_ERROR_NOT_FOUND
        );
        let payload = [0xAAu8, 0xBB, 0xCC, 0xDD];
        assert_eq!(
            f_d12_set_pd(
                dev,
                &test_guid,
                payload.len() as u32,
                payload.as_ptr().cast()
            ),
            S_OK
        );
        sz = 2;
        assert_eq!(
            f_d12_get_pd(dev, &test_guid, &mut sz, tmp.as_mut_ptr().cast()),
            DXGI_ERROR_MORE_DATA
        );
        assert_eq!(sz, 4);
        assert_eq!(
            f_d12_get_pd(dev, &test_guid, &mut sz, tmp.as_mut_ptr().cast()),
            S_OK
        );
        assert_eq!(tmp, payload);
        assert_eq!(
            f_dxgi_set_pd(
                adapter,
                &test_guid,
                payload.len() as u32,
                payload.as_ptr().cast()
            ),
            S_OK
        );
        let mut out_dxgi = [0u8; 4];
        sz = 4;
        assert_eq!(
            f_dxgi_get_pd(adapter, &test_guid, &mut sz, out_dxgi.as_mut_ptr().cast()),
            S_OK
        );
        assert_eq!(out_dxgi, payload);
        assert_eq!(f_d12_set_iface(dev, &test_guid, heap), S_OK);
        assert_eq!(f_dxgi_set_iface(adapter, &test_guid, fence), S_OK);
        assert_eq!(f_dxgi_set_iface(adapter, &test_guid, ptr::null_mut()), S_OK);
        assert_eq!(
            f_dxgi_get_pd(adapter, &test_guid, &mut sz, out_dxgi.as_mut_ptr().cast()),
            DXGI_ERROR_NOT_FOUND
        );

        let f_reg_budget: AbiRegBudget = vslot(adapter, 16);
        let f_unreg_budget: AbiUnregBudget = vslot(adapter, 17);
        let f_query_vram: AbiQueryVram = vslot(adapter, 14);
        let mut cookie = 0u32;
        assert_eq!(f_reg_budget(adapter, 0x1234, &mut cookie), S_OK);
        assert!(cookie != 0);
        let mut vram_before = DxgiQueryVideoMemoryInfo::default();
        assert_eq!(f_query_vram(adapter, 0, 0, &mut vram_before), S_OK);

        let f_make_res: AbiMakeRes = vslot(dev, 34);
        let f_evict: AbiMakeRes = vslot(dev, 35);
        let f_set_pri: AbiSetPri = vslot(dev, 46);
        let f_enq_res: AbiEnqueueRes = vslot(dev, 50);
        let objs = [heap];
        let pris = [D3D12_RESIDENCY_PRIORITY_NORMAL];
        assert_eq!(f_set_pri(dev, 1, objs.as_ptr(), pris.as_ptr()), S_OK);
        assert_eq!(f_evict(dev, 1, objs.as_ptr()), S_OK);
        let mut huge_heap = ptr::null_mut();
        let mut huge_desc = heap_desc;
        huge_desc.size_in_bytes = 2 * 1024 * 1024 * 1024;
        assert_eq!(
            f_create_heap(dev, &huge_desc, &IID_ID3D12_HEAP, &mut huge_heap),
            S_OK
        );
        let huge_objs = [huge_heap];
        assert_eq!(f_evict(dev, 1, huge_objs.as_ptr()), S_OK);
        assert_eq!(
            f_enq_res(
                dev,
                D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET,
                1,
                huge_objs.as_ptr(),
                fence,
                7
            ),
            E_OUTOFMEMORY
        );
        assert_eq!(f_fence_val(fence), 0); // Must NOT signal on E_OUTOFMEMORY
        assert_eq!(f_make_res(dev, 1, objs.as_ptr()), S_OK);
        assert_eq!(f_enq_res(dev, 0, 1, objs.as_ptr(), fence, 9), S_OK);
        assert_eq!(f_fence_val(fence), 9);
        f_unreg_budget(adapter, cookie);

        let f_create_resv: AbiCreateReserved = vslot(dev, 30);
        let f_get_tiling: AbiGetTiling = vslot(dev, 42);
        let tex_desc = D3d12ResourceDesc {
            dimension: 3, // TEXTURE2D
            alignment: 0,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 4,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 1,
            flags: 0,
        };
        let mut r1 = ptr::null_mut();
        let mut r2 = ptr::null_mut();
        assert_eq!(
            f_create_resv(
                dev,
                &tex_desc,
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut r1
            ),
            S_OK
        );
        assert_eq!(
            f_create_resv(
                dev,
                &tex_desc,
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut r2
            ),
            S_OK
        );
        let mut ntiles = 0u32;
        let mut packed = D3d12PackedMipInfo::default();
        let mut tshape = D3d12TileShape::default();
        let mut nsubs = 4u32;
        let mut subs = [D3d12SubresourceTiling::default(); 4];
        f_get_tiling(
            dev,
            r1,
            &mut ntiles,
            &mut packed,
            &mut tshape,
            &mut nsubs,
            0,
            subs.as_mut_ptr(),
        );
        assert!(ntiles > 0);
        assert_eq!(nsubs, 4);
        assert!(tshape.width_in_texels > 0);

        let f_upd_tiles: AbiUpdateTiles = vslot(q, 8);
        let f_copy_tiles: AbiCopyTiles = vslot(q, 9);
        let coord = D3d12TiledResourceCoordinate {
            x: 0,
            y: 0,
            z: 0,
            subresource: 0,
        };
        let region = D3d12TileRegionSize {
            num_tiles: 1,
            use_box: 1,
            width: 1,
            height: 1,
            depth: 1,
        };
        let rflag = [0u32]; // NONE
        let hoff = [2u32];
        let rcnt = [1u32];
        f_upd_tiles(
            q,
            r1,
            1,
            &coord,
            &region,
            heap,
            1,
            rflag.as_ptr(),
            hoff.as_ptr(),
            rcnt.as_ptr(),
            0,
        );
        f_copy_tiles(q, r2, &coord, r1, &coord, &region, 0);

        // Stream PSO omitting DEPTH_STENCIL defaults DepthEnable=TRUE, DepthWriteMask=ALL
        // when DSVFormat != DXGI_FORMAT_UNKNOWN, and leaves DepthEnable=FALSE otherwise.
        type AbiCreateStreamOmitted = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12PipelineStateStreamDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        let f_stream_omitted: AbiCreateStreamOmitted = vslot(dev, 47);
        let mut omitted_with_dsv = [0u8; 48];
        omitted_with_dsv[0..4].copy_from_slice(&15u32.to_le_bytes()); // RENDER_TARGET_FORMATS
        omitted_with_dsv[4..8].copy_from_slice(&DXGI_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
        omitted_with_dsv[36..40].copy_from_slice(&1u32.to_le_bytes());
        omitted_with_dsv[40..44].copy_from_slice(&16u32.to_le_bytes()); // DEPTH_STENCIL_FORMAT
        omitted_with_dsv[44..48].copy_from_slice(&40u32.to_le_bytes()); // D32_FLOAT
        let sdesc_with_dsv = D3d12PipelineStateStreamDesc {
            size_in_bytes: omitted_with_dsv.len(),
            p_pipeline_state_subobject_stream: omitted_with_dsv.as_ptr() as u64,
        };
        let mut omitted_dsv_pso = ptr::null_mut();
        assert_eq!(
            f_stream_omitted(dev, &sdesc_with_dsv, &IID_IUNKNOWN, &mut omitted_dsv_pso),
            S_OK
        );
        let mut omitted_no_dsv = omitted_with_dsv;
        omitted_no_dsv[44..48].copy_from_slice(&0u32.to_le_bytes()); // DXGI_FORMAT_UNKNOWN
        let sdesc_no_dsv = D3d12PipelineStateStreamDesc {
            size_in_bytes: omitted_no_dsv.len(),
            p_pipeline_state_subobject_stream: omitted_no_dsv.as_ptr() as u64,
        };
        let mut omitted_nodsv_pso = ptr::null_mut();
        assert_eq!(
            f_stream_omitted(dev, &sdesc_no_dsv, &IID_IUNKNOWN, &mut omitted_nodsv_pso),
            S_OK
        );
        // Subobject 17 (SAMPLE_DESC) places DXGI_SAMPLE_DESC at offset 4 on Win64.
        let mut msaa_stream = [0u8; 16];
        msaa_stream[0..4].copy_from_slice(&17u32.to_le_bytes()); // SAMPLE_DESC
        msaa_stream[4..8].copy_from_slice(&4u32.to_le_bytes()); // Count = 4
        msaa_stream[8..12].copy_from_slice(&0u32.to_le_bytes()); // Quality = 0
        let sdesc_msaa = D3d12PipelineStateStreamDesc {
            size_in_bytes: msaa_stream.len(),
            p_pipeline_state_subobject_stream: msaa_stream.as_ptr() as u64,
        };
        let mut msaa_pso = ptr::null_mut();
        assert_eq!(
            f_stream_omitted(dev, &sdesc_msaa, &IID_IUNKNOWN, &mut msaa_pso),
            S_OK
        );
        {
            let st = bridge.state.lock().unwrap();
            let p_with = st.psos.get(&(*omitted_dsv_pso).id).unwrap();
            assert!(p_with.depth_enable && p_with.depth_write);
            let p_without = st.psos.get(&(*omitted_nodsv_pso).id).unwrap();
            assert!(!p_without.depth_enable && !p_without.depth_write);
            let p_msaa = st.psos.get(&(*msaa_pso).id).unwrap();
            assert_eq!(p_msaa.sample_count, 4);
        }

        for o in [
            msaa_pso,
            omitted_nodsv_pso,
            omitted_dsv_pso,
            r2,
            r1,
            huge_heap,
            fence,
            heap,
            loaded_db,
            loaded_cmp,
            loaded_gfx,
            plib2,
            plib,
            cmp_pso,
            gfx_pso_reused,
            cached_blob,
            gfx_pso,
            cl,
            alloc,
            q,
            db_pso,
            dev,
            adapter,
            factory,
        ] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn dxgi_fullscreen_async_cmds_barriers_rdat_and_aabb_blas_hle_roundtrip() {
    #[cfg(target_arch = "x86_64")]
    type AbiMakeAssoc = unsafe extern "win64" fn(*mut GuestComObject, u64, u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiMakeAssoc = unsafe extern "system" fn(*mut GuestComObject, u64, u32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiGetAssoc = unsafe extern "win64" fn(*mut GuestComObject, *mut u64) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiGetAssoc = unsafe extern "system" fn(*mut GuestComObject, *mut u64) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiCreateScHwnd = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        u64,
        *const DxgiSwapChainDesc1,
        *const c_void,
        *mut c_void,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCreateScHwnd = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        u64,
        *const DxgiSwapChainDesc1,
        *const c_void,
        *mut c_void,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiSetFs = unsafe extern "win64" fn(*mut GuestComObject, i32, *mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiSetFs = unsafe extern "system" fn(*mut GuestComObject, i32, *mut GuestComObject) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiGetFs =
        unsafe extern "win64" fn(*mut GuestComObject, *mut i32, *mut *mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiGetFs =
        unsafe extern "system" fn(*mut GuestComObject, *mut i32, *mut *mut GuestComObject) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiGetFsDesc =
        unsafe extern "win64" fn(*mut GuestComObject, *mut DxgiSwapChainFullscreenDesc) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiGetFsDesc =
        unsafe extern "system" fn(*mut GuestComObject, *mut DxgiSwapChainFullscreenDesc) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiGetDesc1 =
        unsafe extern "win64" fn(*mut GuestComObject, *mut DxgiSwapChainDesc1) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiGetDesc1 =
        unsafe extern "system" fn(*mut GuestComObject, *mut DxgiSwapChainDesc1) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiCheckFeat = unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCheckFeat =
        unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiCq = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCq = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiCa = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCa = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiCl = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCl = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiComm = unsafe extern "win64" fn(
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
    type AbiComm = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiGetVa = unsafe extern "win64" fn(*mut GuestComObject) -> u64;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiGetVa = unsafe extern "system" fn(*mut GuestComObject) -> u64;
    #[cfg(target_arch = "x86_64")]
    type AbiBarrier = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiBarrier = unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
    #[cfg(target_arch = "x86_64")]
    type AbiFillBuffers =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12FillBufferDesc);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFillBuffers =
        unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12FillBufferDesc);
    #[cfg(target_arch = "x86_64")]
    type AbiClearTex =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12ClearTextureDesc);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiClearTex =
        unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12ClearTextureDesc);
    #[cfg(target_arch = "x86_64")]
    type AbiPrebuild = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12BuildRaytracingAsInputs,
        *mut D3d12RaytracingAsPrebuildInfo,
    );
    #[cfg(not(target_arch = "x86_64"))]
    type AbiPrebuild = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12BuildRaytracingAsInputs,
        *mut D3d12RaytracingAsPrebuildInfo,
    );
    #[cfg(target_arch = "x86_64")]
    type AbiBuildAs = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12BuildRaytracingAsDesc,
        u32,
        *const c_void,
    );
    #[cfg(not(target_arch = "x86_64"))]
    type AbiBuildAs = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12BuildRaytracingAsDesc,
        u32,
        *const c_void,
    );
    #[cfg(target_arch = "x86_64")]
    type AbiQi =
        unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiQi =
        unsafe extern "system" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;

    // 1. Decode RTS0 with D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND (0xFFFF_FFFF) cumulative offsets.
    let mut rts = vec![0u8; 24 + 12 + 8 + 48];
    rts[0..4].copy_from_slice(&1u32.to_le_bytes()); // v1.0
    rts[4..8].copy_from_slice(&1u32.to_le_bytes()); // 1 param
    rts[8..12].copy_from_slice(&24u32.to_le_bytes()); // params_off
    let p = 24;
    rts[p..p + 4].copy_from_slice(&0u32.to_le_bytes()); // DescriptorTable
    rts[p + 4..p + 8].copy_from_slice(&0u32.to_le_bytes()); // VIS_ALL
    rts[p + 8..p + 12].copy_from_slice(&36u32.to_le_bytes()); // payload_off
    let tbl = 36;
    rts[tbl..tbl + 4].copy_from_slice(&2u32.to_le_bytes()); // 2 ranges
    rts[tbl + 4..tbl + 8].copy_from_slice(&44u32.to_le_bytes()); // ranges_off
    for (i, (rt, num, base_reg)) in [(1u32, 2u32, 0u32), (0u32, 3u32, 1u32)].iter().enumerate() {
        let r = 44 + i * 20;
        rts[r..r + 4].copy_from_slice(&rt.to_le_bytes());
        rts[r + 4..r + 8].copy_from_slice(&num.to_le_bytes());
        rts[r + 8..r + 12].copy_from_slice(&base_reg.to_le_bytes());
        rts[r + 12..r + 16].copy_from_slice(&0u32.to_le_bytes());
        rts[r + 16..r + 20].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // OFFSET_APPEND
    }
    let parsed = decode_rts0_payload(&rts).expect("decode RTS0 OFFSET_APPEND");
    assert_eq!(parsed.params.len(), 1);
    match &parsed.params[0] {
        ParsedRootParam::DescriptorTable { ranges, .. } => {
            assert_eq!(ranges[0].offset_in_table, 0);
            assert_eq!(ranges[1].offset_in_table, 2);
        }
        _ => panic!("expected descriptor table"),
    }

    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-entry58-test",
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
    let budget = sim.query_memory_budget().unwrap();
    let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge");
    unsafe {
        let factory = bridge.create_dxgi_factory4();
        let dev = bridge.create_d3d12_device();
        let f_cq: AbiCq = vslot(dev, 8);
        let mut q = ptr::null_mut();
        assert_eq!(
            f_cq(
                dev,
                &D3d12CommandQueueDesc::default(),
                &IID_ID3D12_COMMAND_QUEUE,
                &mut q
            ),
            S_OK
        );

        // 2. MakeWindowAssociation + SetFullscreenState + GetFullscreenState + GetFullscreenDesc
        let f_mk_assoc: AbiMakeAssoc = vslot(factory, 8);
        let f_gt_assoc: AbiGetAssoc = vslot(factory, 9);
        assert_eq!(f_mk_assoc(factory, 0xCAFE_u64, 0x1), S_OK);
        let mut got_hwnd = 0u64;
        assert_eq!(f_gt_assoc(factory, &mut got_hwnd), S_OK);
        assert_eq!(got_hwnd, 0xCAFE_u64);

        let sc_desc = DxgiSwapChainDesc1 {
            width: 320,
            height: 240,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            buffer_count: 2,
            ..Default::default()
        };
        let f_sc: AbiCreateScHwnd = vslot(factory, 15);
        let mut sc = ptr::null_mut();
        assert_eq!(
            f_sc(
                factory,
                q,
                0xCAFE_u64,
                &sc_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc
            ),
            S_OK
        );
        let f_set_fs: AbiSetFs = vslot(sc, 10);
        let f_get_fs: AbiGetFs = vslot(sc, 11);
        let f_get_desc1: AbiGetDesc1 = vslot(sc, 18);
        let f_get_fs_desc: AbiGetFsDesc = vslot(sc, 19);
        assert_eq!(f_set_fs(sc, 1, ptr::null_mut()), S_OK);
        let mut is_fs = 0i32;
        let mut fs_out = ptr::null_mut();
        assert_eq!(f_get_fs(sc, &mut is_fs, &mut fs_out), S_OK);
        assert_eq!(is_fs, 1);
        assert!(!fs_out.is_null());
        let mut fs_desc = DxgiSwapChainFullscreenDesc::default();
        assert_eq!(f_get_fs_desc(sc, &mut fs_desc), S_OK);
        assert_eq!(fs_desc.windowed, 0);
        let mut out_d1 = DxgiSwapChainDesc1::default();
        assert_eq!(f_get_desc1(sc, &mut out_d1), S_OK);
        assert_eq!(out_d1.width, 320);

        // 3. CheckFeatureSupport(63 AsyncCommands == NATIVE 2) + Options12(41 EnhancedBarriers == 1)
        let f_chk: AbiCheckFeat = vslot(dev, 13);
        let mut async_tier = 0u32;
        assert_eq!(
            f_chk(
                dev,
                63,
                (&raw mut async_tier).cast(),
                size_of::<u32>() as u32
            ),
            S_OK
        );
        assert_eq!(async_tier, 2);
        let mut opts12 = D3d12FeatureDataD3d12Options12::default();
        assert_eq!(
            f_chk(
                dev,
                41,
                (&raw mut opts12).cast(),
                size_of::<D3d12FeatureDataD3d12Options12>() as u32
            ),
            S_OK
        );
        assert_eq!(opts12.enhanced_barriers_supported, 1);

        // 4. ID3D12GraphicsCommandList12 + >64 EnhancedBarriers + FillBuffers + ClearTexture + AABB BLAS
        let f_ca: AbiCa = vslot(dev, 9);
        let f_cl: AbiCl = vslot(dev, 12);
        let mut ca = ptr::null_mut();
        let mut cl = ptr::null_mut();
        assert_eq!(f_ca(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut ca), S_OK);
        assert_eq!(
            f_cl(
                dev,
                0,
                0,
                ca,
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut cl
            ),
            S_OK
        );
        let mut cl12_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            vslot::<AbiQi>(cl, 0)(cl, &IID_ID3D12_GRAPHICS_COMMAND_LIST12, &mut cl12_raw),
            S_OK
        );
        let cl12 = cl12_raw.cast::<GuestComObject>();

        let f_comm: AbiComm = vslot(dev, 27);
        let mut buf = ptr::null_mut();
        let mut tex = ptr::null_mut();
        let mut blas = ptr::null_mut();
        let mut scratch = ptr::null_mut();
        assert_eq!(
            f_comm(
                dev,
                &D3d12HeapProperties {
                    kind: 1,
                    ..Default::default()
                },
                0,
                &D3d12ResourceDesc {
                    dimension: 1,
                    width: 256,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    layout: 1,
                    ..Default::default()
                },
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut buf
            ),
            S_OK
        );
        assert_eq!(
            f_comm(
                dev,
                &D3d12HeapProperties {
                    kind: 1,
                    ..Default::default()
                },
                0,
                &D3d12ResourceDesc {
                    dimension: 3,
                    width: 16,
                    height: 16,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc {
                        count: 1,
                        quality: 0
                    },
                    ..Default::default()
                },
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut tex
            ),
            S_OK
        );
        assert_eq!(
            f_comm(
                dev,
                &D3d12HeapProperties {
                    kind: 1,
                    ..Default::default()
                },
                0,
                &D3d12ResourceDesc {
                    dimension: 1,
                    width: 8192,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    layout: 1,
                    ..Default::default()
                },
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut blas
            ),
            S_OK
        );
        assert_eq!(
            f_comm(
                dev,
                &D3d12HeapProperties {
                    kind: 1,
                    ..Default::default()
                },
                0,
                &D3d12ResourceDesc {
                    dimension: 1,
                    width: 8192,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    layout: 1,
                    ..Default::default()
                },
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut scratch
            ),
            S_OK
        );

        let barriers = vec![
            D3d12TextureBarrier {
                sync_before: 0,
                sync_after: 1,
                access_before: 0,
                access_after: 1,
                layout_before: 0,
                layout_after: 2,
                p_resource: tex,
                subresources: [0; 6],
                flags: 0,
            };
            128
        ];
        let grp = D3d12BarrierGroup {
            kind: 1, // TEXTURE
            num_barriers: 128,
            p_barriers: barriers.as_ptr().cast(),
        };
        let f_barrier: AbiBarrier = vslot(cl12, 80);
        f_barrier(cl12, 1, &grp);

        let f_fill: AbiFillBuffers = vslot(cl12, 97);
        let fill_d = D3d12FillBufferDesc {
            p_buffer: buf,
            offset: 0,
            fill_value: [0x1234_5678, 0, 0, 0],
            format: 42,
            raw_pattern_size_in_bytes: 4,
            repeat_count: 16,
        };
        f_fill(cl12, 1, &fill_d);

        let f_clear_tex: AbiClearTex = vslot(cl12, 96);
        let clr_d = D3d12ClearTextureDesc {
            p_texture: tex,
            subresource_index: 0,
            clear_value: [10, 20, 30, 40],
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            p_region: ptr::null(),
        };
        f_clear_tex(cl12, 1, &clr_d);

        // AABB procedural geometry BLAS prebuild & build
        let f_va: AbiGetVa = vslot(buf, 11);
        let buf_va = f_va(buf);
        let blas_va = f_va(blas);
        let scratch_va = f_va(scratch);
        let aabb_geom = D3d12RaytracingGeometryDesc {
            kind: 1, // PROCEDURAL_PRIMITIVE_AABBS
            flags: 1,
            triangles: D3d12RaytracingGeometryTrianglesDesc {
                transform3x4: 2, // AABBCount
                index_format: buf_va as u32,
                vertex_format: (buf_va >> 32) as u32,
                index_count: 24, // StrideInBytes
                vertex_count: 0,
                index_buffer: 0,
                vertex_buffer_start: 0,
                vertex_buffer_stride: 0,
            },
        };
        let aabb_inputs = D3d12BuildRaytracingAsInputs {
            kind: 1,
            flags: 4,
            num_descs: 1,
            descs_layout: 0,
            instance_descs_or_ptr: (&raw const aabb_geom) as u64,
        };
        let mut pre = D3d12RaytracingAsPrebuildInfo::default();
        let f_pre: AbiPrebuild = vslot(dev, 63);
        f_pre(dev, &aabb_inputs, &mut pre);
        assert!(pre.result_data_max_size_in_bytes >= 256);

        let build_d = D3d12BuildRaytracingAsDesc {
            dst_as_data: blas_va,
            inputs: aabb_inputs,
            src_as_data: 0,
            scratch_as_data: scratch_va,
        };
        let f_build: AbiBuildAs = vslot(cl12, 72);
        f_build(cl12, &build_d, 0, ptr::null());

        let st = bridge.state.lock().unwrap();
        let ops = &st.cmd_lists.get(&(*cl).id).unwrap().ops;
        let barrier_count: usize = ops
            .iter()
            .map(|op| match op {
                RecordedD3d12Op::Barrier { .. } => 1,
                RecordedD3d12Op::EnhancedBarriers(bs) => bs.len(),
                _ => 0,
            })
            .sum();
        assert_eq!(barrier_count, 128);
        assert!(ops
            .iter()
            .any(|op| matches!(op, RecordedD3d12Op::FillBuffer { .. })));
        assert!(ops
            .iter()
            .any(|op| matches!(op, RecordedD3d12Op::ClearTextureRegion { .. })));
        let saw_aabb = ops.iter().any(|op| {
            matches!(
                op,
                RecordedD3d12Op::BuildRaytracingAs {
                    inputs: RecordedRtAsInputs::BottomLevel(geoms),
                    ..
                } if matches!(geoms.as_slice(), [RecordedRtGeom::Aabbs(a)] if a.aabb_count == 2 && a.aabb_stride == 24)
            )
        });
        assert!(saw_aabb);
        drop(st);

        let f_rel: AbiRel = vslot(dev, 2);
        for o in [
            scratch, blas, tex, buf, cl12, cl, ca, fs_out, sc, q, dev, factory,
        ] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn custom_heap_adapter_descs_and_format_support_match_d3d12_spec() {
    assert_eq!(
        effective_heap_kind(&D3d12HeapProperties {
            kind: 4,
            cpu_page_property: 2,
            memory_pool_preference: 1,
            ..Default::default()
        }),
        2
    );
    assert_eq!(
        effective_heap_kind(&D3d12HeapProperties {
            kind: 4,
            cpu_page_property: 3,
            memory_pool_preference: 1,
            ..Default::default()
        }),
        3
    );
    assert_eq!(
        effective_heap_kind(&D3d12HeapProperties {
            kind: 5,
            ..Default::default()
        }),
        2
    );

    // Verify exact D3D12_FORMAT_SUPPORT1 bits (MIP=0x1000, TYPED_UAV=0x2000000).
    let (r8_s1, r8_s2) = d3d12_format_support_for_dxgi(61);
    assert_ne!(r8_s1 & 0x0000_1000, 0);
    assert_ne!(r8_s1 & 0x0200_0000, 0);
    assert_ne!(r8_s2 & 0x0000_00C0, 0);
    let (bc7_s1, _) = d3d12_format_support_for_dxgi(98);
    assert_eq!(bc7_s1 & 0x0200_0000, 0);

    #[cfg(target_arch = "x86_64")]
    type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
    #[cfg(target_arch = "x86_64")]
    type AbiEnumAdapters1 =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiEnumAdapters1 =
        unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiAdapterDesc = unsafe extern "win64" fn(*mut GuestComObject, *mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiAdapterDesc = unsafe extern "system" fn(*mut GuestComObject, *mut c_void) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiCheckFeat = unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCheckFeat =
        unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;

    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-entry63-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let sim =
        SimulatedRhiDevice::vulkan_baseline("NVIDIA GeForce RTX 4060 Ti", 8 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().unwrap();
    let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge");

    unsafe {
        let factory = bridge.create_dxgi_factory4();
        let mut adapter = ptr::null_mut();
        let f_enum: AbiEnumAdapters1 = vslot(factory, 12);
        assert_eq!(f_enum(factory, 0, &mut adapter), S_OK);
        let mut desc0: DxgiAdapterDesc = std::mem::zeroed();
        let mut desc2: DxgiAdapterDesc2 = std::mem::zeroed();
        let f_desc0: AbiAdapterDesc = vslot(adapter, 8);
        let f_desc2: AbiAdapterDesc = vslot(adapter, 11);
        assert_eq!(f_desc0(adapter, (&raw mut desc0).cast()), S_OK);
        assert_eq!(f_desc2(adapter, (&raw mut desc2).cast()), S_OK);
        assert_eq!(desc0.vendor_id, desc2.vendor_id);
        assert_eq!(desc2.graphics_preemption_granularity, 1);

        let dev = bridge.create_d3d12_device();
        let f_chk: AbiCheckFeat = vslot(dev, 13);
        let mut fmt_sup = [62u32, 0u32, 0u32];
        assert_eq!(f_chk(dev, 3, fmt_sup.as_mut_ptr().cast(), 12), S_OK);
        assert_ne!(fmt_sup[1] & 0x0200_0000, 0);

        let mut msaa = [28u32, 4u32, 0u32, 0u32];
        assert_eq!(f_chk(dev, 4, msaa.as_mut_ptr().cast(), 16), S_OK);
        assert_eq!(msaa[3], 1);

        let mut info = [28u32, 0u32];
        assert_eq!(f_chk(dev, 5, info.as_mut_ptr().cast(), 8), S_OK);
        assert_eq!(info[1], 1);

        let mut va = [0u32; 2];
        assert_eq!(f_chk(dev, 19, va.as_mut_ptr().cast(), 8), S_OK);
        assert_eq!(va, [40, 40]);

        let f_rel: AbiRel = vslot(dev, 2);
        f_rel(dev);
        f_rel(adapter);
        f_rel(factory);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn sampler_border_colors_alrs_alsb_format_support_and_enhanced_barriers_multigroup() {
    assert_eq!(static_border_color_to_vk(0), 0);
    assert_eq!(static_border_color_to_vk(1), 2);
    assert_eq!(static_border_color_to_vk(2), 4);
    assert_eq!(sampler_border_floats_to_vk([0.0, 0.0, 0.0, 0.0]), 0);
    assert_eq!(sampler_border_floats_to_vk([0.0, 0.0, 0.0, 1.0]), 2);
    assert_eq!(sampler_border_floats_to_vk([1.0, 1.0, 1.0, 1.0]), 4);

    // Verify ALRS + ALSB preserves static sampler border colors cleanly.
    let parsed = ParsedRootSignature {
        params: Vec::new(),
        static_samplers: vec![ParsedStaticSampler {
            filter: 0x95,
            address_u: 4,
            address_v: 4,
            address_w: 4,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 2,
            border_color: 4, // FLOAT_OPAQUE_WHITE
            min_lod: 0.0,
            max_lod: 0.0,
            shader_reg: 0,
            reg_space: 0,
        }],
    };
    let encoded = encode_alrs_v3_blob(1, 42, &parsed);
    assert!(encoded.starts_with(b"ALRS\x03\x00\x00\x00"));
    let decoded = decode_alrs_blob(&encoded);
    assert_eq!(decoded.static_samplers.len(), 1);
    assert_eq!(decoded.static_samplers[0].border_color, 4);

    // Verify depth scalar/typeless DXGI format support flags include SHADER_SAMPLE_CMP (0x400).
    for fmt in [20u32, 39, 40, 41, 45, 53, 55, 56] {
        let (s1, _) = d3d12_format_support_for_dxgi(fmt);
        assert_ne!(
            s1 & 0x0000_0400,
            0,
            "DXGI format {fmt} missing D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE_COMPARISON"
        );
    }

    // Verify ID3D12GraphicsCommandList7::Barrier batches Global + Texture + Buffer groups
    // cleanly into RecordedD3d12Op::EnhancedBarriers and preserves float border colors in CreateSampler.
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-entry107-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let sim =
        SimulatedRhiDevice::vulkan_baseline("NVIDIA GeForce RTX 4060 Ti", 8 * 1024 * 1024 * 1024);
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        rec,
    )
    .expect("bridge");

    #[cfg(target_arch = "x86_64")]
    type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
    #[cfg(target_arch = "x86_64")]
    type AbiCreateCa = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCreateCa = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiCreateCl = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCreateCl = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        u32,
        *mut GuestComObject,
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiCreateHeap = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCreateHeap = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiCpuStart = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut D3d12CpuDescriptorHandle,
    ) -> *mut D3d12CpuDescriptorHandle;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCpuStart = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut D3d12CpuDescriptorHandle,
    ) -> *mut D3d12CpuDescriptorHandle;
    #[cfg(target_arch = "x86_64")]
    type AbiCreateSampler =
        unsafe extern "win64" fn(*mut GuestComObject, *const c_void, D3d12CpuDescriptorHandle);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCreateSampler =
        unsafe extern "system" fn(*mut GuestComObject, *const c_void, D3d12CpuDescriptorHandle);
    #[cfg(target_arch = "x86_64")]
    type AbiCommitted = unsafe extern "win64" fn(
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
    type AbiCommitted = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiBarrier = unsafe extern "win64" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiBarrier = unsafe extern "system" fn(*mut GuestComObject, u32, *const D3d12BarrierGroup);
    #[cfg(target_arch = "x86_64")]
    type AbiClose = unsafe extern "win64" fn(*mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiClose = unsafe extern "system" fn(*mut GuestComObject) -> i32;

    unsafe {
        let dev = bridge.create_d3d12_device();
        let mut ca = ptr::null_mut();
        let mut cl = ptr::null_mut();
        let mut smp_heap = ptr::null_mut();
        let mut buf = ptr::null_mut();
        let mut tex = ptr::null_mut();

        let f_ca: AbiCreateCa = vslot(dev, 9);
        let f_cl: AbiCreateCl = vslot(dev, 12);
        let f_heap: AbiCreateHeap = vslot(dev, 14);
        let f_sampler: AbiCreateSampler = vslot(dev, 22);
        let f_comm: AbiCommitted = vslot(dev, 27);

        assert_eq!(f_ca(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut ca), S_OK);
        assert_eq!(
            f_cl(
                dev,
                0,
                0,
                ca,
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST7,
                &mut cl
            ),
            S_OK
        );
        let hdesc = D3d12DescriptorHeapDesc {
            kind: 1, // SAMPLER
            num_descriptors: 4,
            flags: 1,
            node_mask: 0,
        };
        assert_eq!(
            f_heap(dev, &hdesc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut smp_heap),
            S_OK
        );
        let mut h_cpu = D3d12CpuDescriptorHandle::default();
        let f_cpu_start: AbiCpuStart = vslot(smp_heap, 9);
        f_cpu_start(smp_heap, &mut h_cpu);

        // 52-byte D3D12_SAMPLER_DESC with BorderColor = (1, 1, 1, 1)
        let mut sdesc = [0u8; 52];
        sdesc[0..4].copy_from_slice(&0x95u32.to_le_bytes()); // COMPARISON_MIN_MAG_MIP_LINEAR
        sdesc[4..8].copy_from_slice(&4u32.to_le_bytes()); // BORDER
        sdesc[8..12].copy_from_slice(&4u32.to_le_bytes());
        sdesc[12..16].copy_from_slice(&4u32.to_le_bytes());
        sdesc[20..24].copy_from_slice(&1u32.to_le_bytes()); // MaxAnisotropy
        sdesc[24..28].copy_from_slice(&2u32.to_le_bytes()); // LESS
        for off in [28usize, 32, 36, 40] {
            sdesc[off..off + 4].copy_from_slice(&1.0f32.to_le_bytes());
        }
        sdesc[48..52].copy_from_slice(&1000.0f32.to_le_bytes());
        f_sampler(dev, sdesc.as_ptr().cast(), h_cpu);

        let hp = D3d12HeapProperties {
            kind: 1,
            ..Default::default()
        };
        let bdesc = D3d12ResourceDesc {
            dimension: 1,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            layout: 1,
            ..Default::default()
        };
        let tdesc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 55, // D16_UNORM
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            flags: 2, // ALLOW_DEPTH_STENCIL
            ..Default::default()
        };
        assert_eq!(
            f_comm(
                dev,
                &hp,
                0,
                &bdesc,
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut buf
            ),
            S_OK
        );
        assert_eq!(
            f_comm(
                dev,
                &hp,
                0,
                &tdesc,
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut tex
            ),
            S_OK
        );

        let gb = D3d12GlobalBarrier {
            sync_before: 1,
            sync_after: 4,
            access_before: 4,
            access_after: 8,
        };
        let tb = D3d12TextureBarrier {
            sync_before: 1,
            sync_after: 4,
            access_before: 4,
            access_after: 8,
            layout_before: 1,
            layout_after: 6,
            p_resource: tex,
            subresources: [0, 1, 0, 1, 0, 1],
            flags: 0,
        };
        let bb = D3d12BufferBarrier {
            sync_before: 2,
            sync_after: 4,
            access_before: 8,
            access_after: 16,
            p_resource: buf,
            offset: 0,
            size: 256,
        };
        let grps = [
            D3d12BarrierGroup {
                kind: 0,
                num_barriers: 1,
                p_barriers: (&raw const gb).cast(),
            },
            D3d12BarrierGroup {
                kind: 1,
                num_barriers: 1,
                p_barriers: (&raw const tb).cast(),
            },
            D3d12BarrierGroup {
                kind: 2,
                num_barriers: 1,
                p_barriers: (&raw const bb).cast(),
            },
        ];
        let f_bar: AbiBarrier = vslot(cl, 80);
        let f_close: AbiClose = vslot(cl, 9);
        f_bar(cl, 3, grps.as_ptr());
        assert_eq!(f_close(cl), S_OK);

        {
            {
                let st = bridge.state.lock().unwrap();
                match st.descriptors.get(&h_cpu.ptr) {
                    Some(D3d12DescriptorEntry::Sampler {
                        comparison_func,
                        border_color,
                        custom_border_rgba,
                        ..
                    }) => {
                        assert_eq!(*comparison_func, 2);
                        assert_eq!(*border_color, 4);
                        assert_eq!(*custom_border_rgba, Some([1.0, 1.0, 1.0, 1.0]));
                    }
                    other => panic!("expected sampler descriptor, got {other:?}"),
                }
            }

            // Also verify arbitrary non-preset BorderColor[4] floats pass through unmodified.
            let mut h_custom = h_cpu;
            h_custom.ptr += u64::from(DESCRIPTOR_INCREMENT_SIZE);
            let mut sdesc_custom = [0u8; 52];
            sdesc_custom[0..4].copy_from_slice(&0x15u32.to_le_bytes());
            sdesc_custom[4..8].copy_from_slice(&4u32.to_le_bytes());
            sdesc_custom[8..12].copy_from_slice(&4u32.to_le_bytes());
            sdesc_custom[12..16].copy_from_slice(&4u32.to_le_bytes());
            sdesc_custom[20..24].copy_from_slice(&1u32.to_le_bytes());
            sdesc_custom[24..28].copy_from_slice(&1u32.to_le_bytes());
            let custom_rgba = [0.25f32, 0.75f32, 0.125f32, 1.0f32];
            for (idx, val) in custom_rgba.iter().enumerate() {
                let off = 28 + idx * 4;
                sdesc_custom[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
            sdesc_custom[48..52].copy_from_slice(&1000.0f32.to_le_bytes());
            f_sampler(dev, sdesc_custom.as_ptr().cast(), h_custom);
            let st2 = bridge.state.lock().unwrap();
            match st2.descriptors.get(&h_custom.ptr) {
                Some(D3d12DescriptorEntry::Sampler {
                    custom_border_rgba, ..
                }) => {
                    assert_eq!(*custom_border_rgba, Some(custom_rgba));
                }
                other => panic!("expected custom sampler descriptor, got {other:?}"),
            }
            let ops = &st2.cmd_lists[&(*cl).id].ops;
            assert!(ops.iter().any(|op| {
                matches!(op, RecordedD3d12Op::EnhancedBarriers(bs) if bs.len() == 3)
            }));
        }

        let f_rel: AbiRel = vslot(dev, 2);
        for o in [tex, buf, smp_heap, cl, ca, dev] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn bytes_per_pixel_for_format_covers_typeless_and_packed_formats() {
    assert_eq!(bytes_per_pixel_for_format(1), 16); // R32G32B32A32_TYPELESS
    assert_eq!(bytes_per_pixel_for_format(2), 16); // R32G32B32A32_FLOAT
    assert_eq!(bytes_per_pixel_for_format(5), 12); // R32G32B32_TYPELESS
    assert_eq!(bytes_per_pixel_for_format(9), 8); // R16G16B16A16_TYPELESS
    assert_eq!(bytes_per_pixel_for_format(48), 2); // R8G8_TYPELESS
    assert_eq!(bytes_per_pixel_for_format(55), 2); // D16_UNORM
    assert_eq!(bytes_per_pixel_for_format(60), 1); // R8_TYPELESS
    assert_eq!(bytes_per_pixel_for_format(61), 1); // R8_UNORM
    assert_eq!(bytes_per_pixel_for_format(28), 4); // R8G8B8A8_UNORM
}

#[test]
fn dxgi_and_root_sig_blob_com_refcount_lifecycle_zero_leaks() {
    #[cfg(target_arch = "x86_64")]
    type AbiEnumOutputs =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiEnumOutputs =
        unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiEnumByPref = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiEnumByPref = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiGetDevice =
        unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiGetDevice = unsafe extern "system" fn(
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;

    #[cfg(target_arch = "x86_64")]
    type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;

    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 4 * 1024 * 1024 * 1024);
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-com-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        rec,
    )
    .unwrap();

    unsafe {
        let f1 = bridge.create_dxgi_factory4();
        let f_qi: AbiFnQI = vslot(f1, 0);
        let f_rel: AbiRel = vslot(f1, 2);

        let mut f4_raw: *mut c_void = ptr::null_mut();
        assert_eq!(f_qi(f1, &IID_IDXGI_FACTORY4, &mut f4_raw), S_OK);
        let f4 = f4_raw.cast::<GuestComObject>();
        assert_eq!(f_rel(f1), 1);

        let mut f5_raw: *mut c_void = ptr::null_mut();
        assert_eq!(f_qi(f4, &IID_IDXGI_FACTORY5, &mut f5_raw), S_OK);
        assert_eq!(f_rel(f5_raw.cast()), 1);

        let mut f6_raw: *mut c_void = ptr::null_mut();
        assert_eq!(f_qi(f4, &IID_IDXGI_FACTORY6, &mut f6_raw), S_OK);
        let f6 = f6_raw.cast::<GuestComObject>();
        let f_enum_pref: AbiEnumByPref = vslot(f6, 29);
        let mut ad: *mut GuestComObject = ptr::null_mut();
        assert_eq!(f_enum_pref(f6, 0, 2, &IID_IDXGI_ADAPTER1, &mut ad), S_OK);
        assert_eq!(f_rel(f6), 1);
        assert_eq!(f_rel(f4), 0);

        let f_enum_out: AbiEnumOutputs = vslot(ad, 7);
        let mut out0: *mut GuestComObject = ptr::null_mut();
        assert_eq!(f_enum_out(ad, 0, &mut out0), S_OK);
        let mut out_eof: *mut GuestComObject = ptr::null_mut();
        assert_eq!(f_enum_out(ad, 1, &mut out_eof), DXGI_ERROR_NOT_FOUND);
        assert!(out_eof.is_null());

        let out_qi: AbiFnQI = vslot(out0, 0);
        let out_rel: AbiRel = vslot(out0, 2);
        let mut out6_raw: *mut c_void = ptr::null_mut();
        assert_eq!(out_qi(out0, &IID_IDXGI_OUTPUT6, &mut out6_raw), S_OK);
        assert_eq!(out_rel(out6_raw.cast()), 1);
        assert_eq!(out_rel(out0), 0);
        assert_eq!(f_rel(ad), 0);

        let dev = bridge.create_d3d12_device();
        let blob = bridge.serialize_root_signature_blob(1);
        let f_blob_ptr: AbiFnBlobPtr = vslot(blob, 3);
        let f_blob_sz: AbiFnBlobSize = vslot(blob, 4);
        let f_blob_rel: AbiRel = vslot(blob, 2);
        let f_create_rs: AbiFnCreateRootSig = vslot(dev, 16);
        let mut rs: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_create_rs(
                dev,
                0,
                f_blob_ptr(blob).cast::<u8>(),
                f_blob_sz(blob),
                &IID_ID3D12_ROOT_SIGNATURE,
                &mut rs,
            ),
            S_OK
        );
        // Caller owns and must release the serialized root-signature ID3DBlob.
        assert_eq!(f_blob_rel(blob), 0);

        let f_get_dev: AbiGetDevice = vslot(rs, 7);
        let mut bad_dev: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_get_dev(rs, &IID_IDXGI_FACTORY4, &mut bad_dev),
            E_NOINTERFACE
        );
        assert!(bad_dev.is_null());
        let mut dev_child_ref: *mut GuestComObject = ptr::null_mut();
        assert_eq!(f_get_dev(rs, &IID_ID3D12_DEVICE, &mut dev_child_ref), S_OK);
        assert_eq!(f_rel(dev_child_ref), 0);

        assert_eq!(f_rel(rs), 0);
        assert_eq!(f_rel(dev), 0);
    }

    let st = bridge.stats();
    assert_eq!(st.live_com_objects, 0);
    assert_eq!(st.total_com_created, st.total_com_released);
}

#[test]
fn clear_dsv_and_rtv_rects_bounds_and_forwarding() {
    let rects_in = [
        D3d12Rect {
            left: 16,
            top: 32,
            right: 128,
            bottom: 256,
        },
        D3d12Rect {
            left: 0,
            top: 0,
            right: 64,
            bottom: 64,
        },
    ];
    unsafe {
        assert!(read_d3d12_rects(0, rects_in.as_ptr()).is_empty());
        assert!(read_d3d12_rects(8, ptr::null()).is_empty());
        assert_eq!(read_d3d12_rects(2, rects_in.as_ptr()).len(), 2);
    }

    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 4 * 1024 * 1024 * 1024);
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-com-clear-rects-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        rec,
    )
    .unwrap();
    let dev = bridge.create_d3d12_device();
    unsafe {
        #[cfg(target_arch = "x86_64")]
        type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
        let f_alloc: AbiFnCreateAlloc = vslot(dev, 9);
        let f_cl: AbiFnCreateCmdList = vslot(dev, 12);
        let f_rel: AbiRel = vslot(dev, 2);
        let mut alloc = ptr::null_mut();
        assert_eq!(
            f_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc),
            S_OK
        );
        let mut cl = ptr::null_mut();
        assert_eq!(
            f_cl(dev, 0, 0, alloc, ptr::null_mut(), ptr::null(), &mut cl),
            S_OK
        );

        #[cfg(target_arch = "x86_64")]
        type AbiFnClearDsv = unsafe extern "win64" fn(
            *mut GuestComObject,
            D3d12CpuDescriptorHandle,
            u32,
            f32,
            u8,
            u32,
            *const D3d12Rect,
        );
        #[cfg(not(target_arch = "x86_64"))]
        type AbiFnClearDsv = unsafe extern "system" fn(
            *mut GuestComObject,
            D3d12CpuDescriptorHandle,
            u32,
            f32,
            u8,
            u32,
            *const D3d12Rect,
        );
        let f_clear_dsv: AbiFnClearDsv = vslot(cl, 47);
        let f_clear_rtv: AbiFnClearRtv = vslot(cl, 48);
        let f_close: AbiFnClose = vslot(cl, 9);

        f_clear_dsv(
            cl,
            D3d12CpuDescriptorHandle { ptr: 0x1000 },
            3,
            1.0,
            0,
            2,
            rects_in.as_ptr(),
        );
        f_clear_rtv(
            cl,
            D3d12CpuDescriptorHandle { ptr: 0x2000 },
            &[0.2, 0.4, 0.6, 1.0],
            1,
            rects_in.as_ptr(),
        );
        assert_eq!(f_close(cl), S_OK);

        let cl_id = (*cl).object_id();
        let st = bridge.state.lock().unwrap();
        let ops = &st.cmd_lists[&cl_id].ops;
        assert!(matches!(
            &ops[0],
            RecordedD3d12Op::ClearDepthStencil { dsv_ptr: 0x1000, rects, .. }
                if rects.len() == 2 && rects[0].left == 16 && rects[0].bottom == 256
        ));
        assert!(matches!(
            &ops[1],
            RecordedD3d12Op::ClearRenderTarget { rtv_ptr: 0x2000, rects, .. }
                if rects.len() == 1 && rects[0].right == 128
        ));
        drop(st);

        assert_eq!(f_rel(cl), 0);
        assert_eq!(f_rel(alloc), 0);
        assert_eq!(f_rel(dev), 0);
    }
    assert_eq!(bridge.stats().live_com_objects, 0);
}

#[test]
fn depth_clip_and_alpha_to_coverage_pso_parsing() {
    let mut blend_bytes = [0u8; 328];
    blend_bytes[0..4].copy_from_slice(&1i32.to_le_bytes()); // AlphaToCoverageEnable = TRUE
    let pb = parse_d3d12_blend_desc_bytes(&blend_bytes);
    assert!(pb.alpha_to_coverage_enable);
    assert_eq!(pb.write_mask[0], 0xF);

    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 4 * 1024 * 1024 * 1024);
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-com-pso-flags-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        rec,
    )
    .unwrap();
    let dev = bridge.create_d3d12_device();
    unsafe {
        #[cfg(target_arch = "x86_64")]
        type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
        #[cfg(target_arch = "x86_64")]
        type AbiCreateGfx = unsafe extern "win64" fn(
            *mut GuestComObject,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;
        #[cfg(not(target_arch = "x86_64"))]
        type AbiCreateGfx = unsafe extern "system" fn(
            *mut GuestComObject,
            *const D3d12GraphicsPipelineStateDesc,
            *const Guid,
            *mut *mut GuestComObject,
        ) -> i32;

        let f_gfx: AbiCreateGfx = vslot(dev, 10);
        let f_rel: AbiRel = vslot(dev, 2);

        let mut desc: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
        desc.blend_state_bytes[0..4].copy_from_slice(&1i32.to_le_bytes()); // AlphaToCoverageEnable = TRUE
        desc.rasterizer_state_bytes[0..4].copy_from_slice(&3u32.to_le_bytes()); // FillMode = SOLID
        desc.rasterizer_state_bytes[4..8].copy_from_slice(&3u32.to_le_bytes()); // CullMode = BACK
        desc.rasterizer_state_bytes[24..28].copy_from_slice(&0i32.to_le_bytes()); // DepthClipEnable = FALSE -> depth_clamp_enable = true

        let mut pso_clamped: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_gfx(dev, &desc, &IID_ID3D12_PIPELINE_STATE, &mut pso_clamped),
            S_OK
        );

        let mut desc_default: D3d12GraphicsPipelineStateDesc = std::mem::zeroed();
        desc_default.rasterizer_state_bytes[0..4].copy_from_slice(&3u32.to_le_bytes());
        desc_default.rasterizer_state_bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
        desc_default.rasterizer_state_bytes[24..28].copy_from_slice(&1i32.to_le_bytes()); // DepthClipEnable = TRUE -> depth_clamp_enable = false
        let mut pso_clipped: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_gfx(
                dev,
                &desc_default,
                &IID_ID3D12_PIPELINE_STATE,
                &mut pso_clipped
            ),
            S_OK
        );

        {
            let st = bridge.state.lock().unwrap();
            let e1 = &st.psos[&(*pso_clamped).object_id()];
            assert!(e1.alpha_to_coverage_enable);
            assert!(e1.depth_clamp_enable);
            let e2 = &st.psos[&(*pso_clipped).object_id()];
            assert!(!e2.alpha_to_coverage_enable);
            assert!(!e2.depth_clamp_enable);
        }

        assert_eq!(f_rel(pso_clamped), 0);
        assert_eq!(f_rel(pso_clipped), 0);
        assert_eq!(f_rel(dev), 0);
    }
    assert_eq!(bridge.stats().live_com_objects, 0);
}

#[test]
fn save_ref_png_path_parser_accepts_paths_and_ignores_booleans() {
    assert_eq!(parse_save_ref_png_path(""), None);
    assert_eq!(parse_save_ref_png_path("   "), None);
    assert_eq!(parse_save_ref_png_path("0"), None);
    assert_eq!(parse_save_ref_png_path("1"), None);
    assert_eq!(parse_save_ref_png_path("true"), None);
    assert_eq!(parse_save_ref_png_path("FALSE"), None);
    assert_eq!(
        parse_save_ref_png_path("/tmp/entry174_ref.png"),
        Some(PathBuf::from("/tmp/entry174_ref.png"))
    );
}

#[test]
fn write_rgba8_png_file_forces_opaque_alpha_and_writes_png_header() {
    let out = std::env::temp_dir().join(format!(
        "al_entry174_ref_png_test_{}.png",
        std::process::id()
    ));
    let pixels = [255u8, 64, 32, 0, 16, 128, 240, 12];
    write_rgba8_png_file(&out, &pixels, 2, 1).expect("write png");
    let bytes = std::fs::read(&out).expect("read png");
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    let _ = std::fs::remove_file(out);
}

#[test]
fn swapchain_png_env_selection_and_capture_frame_parsing() {
    assert_eq!(parse_capture_frame(""), None);
    assert_eq!(parse_capture_frame("0"), None);
    assert_eq!(parse_capture_frame("60"), Some(60));
    assert_eq!(
        swapchain_png_capture_request_from_values(
            Some("/tmp/swap.png"),
            Some("/tmp/guest_ref.png")
        ),
        Some(SwapchainPngCaptureEnv {
            path: PathBuf::from("/tmp/swap.png"),
            is_explicit_swapchain_env: true,
        })
    );
    assert_eq!(
        swapchain_png_capture_request_from_values(Some("0"), Some("/tmp/guest_ref.png")),
        Some(SwapchainPngCaptureEnv {
            path: PathBuf::from("/tmp/guest_ref.png"),
            is_explicit_swapchain_env: false,
        })
    );
}

#[test]
fn flush_ref_png_capture_does_not_overwrite_guest_written_file() {
    let pid = std::process::id();
    let guest_new = std::env::temp_dir().join(format!("al_entry182_guest_new_{pid}.png"));
    let guest_updated = std::env::temp_dir().join(format!("al_entry182_guest_upd_{pid}.png"));
    let swapchain_explicit =
        std::env::temp_dir().join(format!("al_entry182_swap_explicit_{pid}.png"));
    let fallback_unwritten =
        std::env::temp_dir().join(format!("al_entry182_fallback_unwritten_{pid}.png"));
    let _ = std::fs::remove_file(&guest_new);
    let _ = std::fs::remove_file(&guest_updated);
    let _ = std::fs::remove_file(&swapchain_explicit);
    let _ = std::fs::remove_file(&fallback_unwritten);

    // Case 1: Guest creates AL_SAVE_REF_PNG during the run -> flush must NOT overwrite it.
    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 4 * 1024 * 1024 * 1024);
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "d3d12-com-ref-png-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let bridge1 = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        rec,
    )
    .expect("bridge1");
    let guest_sentinel = b"GUEST_FRAME_60_PNG_SENTINEL";
    std::fs::write(&guest_new, guest_sentinel).expect("write guest sentinel");
    *bridge1.ref_png_pre_run_snapshot.lock().unwrap() = Some((guest_new.clone(), None));
    *bridge1.ref_png_capture.lock().unwrap() = Some(PendingRefPngCapture {
        path: guest_new.clone(),
        is_explicit_swapchain_env: false,
        captured_target_frame: false,
        pixels: (vec![10, 20, 30, 255], 1, 1),
    });
    bridge1.flush_ref_png_capture();
    assert_eq!(
        std::fs::read(&guest_new).expect("read guest_new"),
        guest_sentinel
    );

    // Case 2: Pre-existing AL_SAVE_REF_PNG file overwritten by guest -> flush must NOT overwrite it.
    std::fs::write(&guest_updated, b"OLD_PREV_RUN").expect("write old file");
    let pre_fp = capture_ref_png_file_fingerprint(&guest_updated);
    assert!(pre_fp.is_some());
    let guest_new_bytes = b"NEW_GUEST_FRAME_60_BYTES";
    std::fs::write(&guest_updated, guest_new_bytes).expect("guest overwrites file");
    *bridge1.ref_png_pre_run_snapshot.lock().unwrap() = Some((guest_updated.clone(), pre_fp));
    *bridge1.ref_png_capture.lock().unwrap() = Some(PendingRefPngCapture {
        path: guest_updated.clone(),
        is_explicit_swapchain_env: false,
        captured_target_frame: false,
        pixels: (vec![40, 50, 60, 255], 1, 1),
    });
    bridge1.flush_ref_png_capture();
    assert_eq!(
        std::fs::read(&guest_updated).expect("read guest_updated"),
        guest_new_bytes
    );

    // Case 3: Guest did NOT write AL_SAVE_REF_PNG -> flush writes fallback PNG cleanly.
    *bridge1.ref_png_pre_run_snapshot.lock().unwrap() = Some((fallback_unwritten.clone(), None));
    *bridge1.ref_png_capture.lock().unwrap() = Some(PendingRefPngCapture {
        path: fallback_unwritten.clone(),
        is_explicit_swapchain_env: false,
        captured_target_frame: false,
        pixels: (vec![200, 100, 50, 0], 1, 1),
    });
    bridge1.flush_ref_png_capture();
    assert!(std::fs::read(&fallback_unwritten)
        .expect("read fallback")
        .starts_with(b"\x89PNG\r\n\x1a\n"));

    // Case 4: Explicit AL_SAVE_SWAPCHAIN_PNG always writes even if target already exists.
    std::fs::write(&swapchain_explicit, b"PREV_SWAP").expect("write prev swap");
    *bridge1.ref_png_capture.lock().unwrap() = Some(PendingRefPngCapture {
        path: swapchain_explicit.clone(),
        is_explicit_swapchain_env: true,
        captured_target_frame: true,
        pixels: (vec![1, 2, 3, 255], 1, 1),
    });
    bridge1.flush_ref_png_capture();
    assert!(std::fs::read(&swapchain_explicit)
        .expect("read swap explicit")
        .starts_with(b"\x89PNG\r\n\x1a\n"));

    let _ = std::fs::remove_file(&guest_new);
    let _ = std::fs::remove_file(&guest_updated);
    let _ = std::fs::remove_file(&swapchain_explicit);
    let _ = std::fs::remove_file(&fallback_unwritten);
}

#[test]
fn dxgi_factory_and_adapter4_enum_and_descs() {
    #[cfg(target_arch = "x86_64")]
    type AbiEnumWarp =
        unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut GuestComObject) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiEnumWarp = unsafe extern "system" fn(
        *mut GuestComObject,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiEnumByLuid = unsafe extern "win64" fn(
        *mut GuestComObject,
        DxgiLuid,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiEnumByLuid = unsafe extern "system" fn(
        *mut GuestComObject,
        DxgiLuid,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiEnumByPref = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiEnumByPref = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiGetDesc3 = unsafe extern "win64" fn(*mut GuestComObject, *mut DxgiAdapterDesc3) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiGetDesc3 = unsafe extern "system" fn(*mut GuestComObject, *mut DxgiAdapterDesc3) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;

    let sim = SimulatedRhiDevice::vulkan_baseline("Sim", 4 * 1024 * 1024 * 1024);
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "dxgi-adapter-enum-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        rec,
    )
    .unwrap();

    unsafe {
        let factory = bridge.create_dxgi_factory4();
        let f_qi: AbiFnQI = vslot(factory, 0);
        let f_rel: AbiRel = vslot(factory, 2);
        let f_enum0: AbiFnEnumAdapters1 = vslot(factory, 7);
        let f_enum1: AbiFnEnumAdapters1 = vslot(factory, 12);
        let f_by_luid: AbiEnumByLuid = vslot(factory, 26);
        let f_warp: AbiEnumWarp = vslot(factory, 27);
        let f_by_pref: AbiEnumByPref = vslot(factory, 29);

        // EnumAdapters (slot 7) and EnumAdapters1 (slot 12)
        let mut ad0: *mut GuestComObject = ptr::null_mut();
        let mut ad_eof: *mut GuestComObject = ptr::null_mut();
        assert_eq!(f_enum0(factory, 0, &mut ad0), S_OK);
        assert!(!ad0.is_null());
        assert_eq!(f_enum0(factory, 1, &mut ad_eof), DXGI_ERROR_NOT_FOUND);
        assert!(ad_eof.is_null());
        assert_eq!(f_rel(ad0), 0);

        let mut ad1: *mut GuestComObject = ptr::null_mut();
        assert_eq!(f_enum1(factory, 0, &mut ad1), S_OK);
        assert_eq!(f_enum1(factory, 1, &mut ad_eof), DXGI_ERROR_NOT_FOUND);

        // QueryInterface -> IDXGIAdapter4 and GetDesc1/GetDesc3
        let mut ad4_raw: *mut c_void = ptr::null_mut();
        assert_eq!(f_qi(ad1, &IID_IDXGI_ADAPTER4, &mut ad4_raw), S_OK);
        let ad4 = ad4_raw.cast::<GuestComObject>();
        let f_desc1: AbiFnGetDesc1 = vslot(ad4, 10);
        let f_desc3: AbiGetDesc3 = vslot(ad4, 18);
        let mut d1: DxgiAdapterDesc1 = std::mem::zeroed();
        let mut d3: DxgiAdapterDesc3 = std::mem::zeroed();
        assert_eq!(f_desc1(ad4, &mut d1), S_OK);
        assert_eq!(f_desc3(ad4, &mut d3), S_OK);
        assert!(d1.dedicated_video_memory > 0);
        assert_eq!(d1.vendor_id, d3.vendor_id);
        assert_eq!(d1.device_id, d3.device_id);
        assert_eq!(d1.flags, DXGI_ADAPTER_FLAG_NONE);
        assert_eq!(d3.flags, DXGI_ADAPTER_FLAG_NONE);
        assert_eq!(d3.graphics_preemption_granularity, 1);
        assert_eq!(d3.compute_preemption_granularity, 1);

        // EnumAdapterByLuid matches the descriptor LUID and rejects unknown LUIDs.
        let mut by_luid: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_by_luid(factory, d1.adapter_luid, &IID_IDXGI_ADAPTER4, &mut by_luid),
            S_OK
        );
        assert!(!by_luid.is_null());
        assert_eq!(f_rel(by_luid), 0);
        let wrong_luid = DxgiLuid {
            low_part: d1.adapter_luid.low_part.wrapping_add(1),
            high_part: d1.adapter_luid.high_part,
        };
        assert_eq!(
            f_by_luid(factory, wrong_luid, &IID_IDXGI_ADAPTER4, &mut by_luid),
            DXGI_ERROR_NOT_FOUND
        );

        // EnumAdapterByGpuPreference (slot 29)
        let mut by_pref: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_by_pref(factory, 0, 2, &IID_IDXGI_ADAPTER4, &mut by_pref),
            S_OK
        );
        assert_eq!(f_rel(by_pref), 0);
        assert_eq!(
            f_by_pref(factory, 1, 2, &IID_IDXGI_ADAPTER4, &mut by_pref),
            DXGI_ERROR_NOT_FOUND
        );
        assert_eq!(f_rel(ad4), 1);
        assert_eq!(f_rel(ad1), 0);

        // EnumWarpAdapter (slot 27) returns a valid adapter flagged as software.
        let mut warp: *mut GuestComObject = ptr::null_mut();
        assert_eq!(f_warp(factory, &IID_IDXGI_ADAPTER4, &mut warp), S_OK);
        let mut wd3: DxgiAdapterDesc3 = std::mem::zeroed();
        assert_eq!(f_desc3(warp, &mut wd3), S_OK);
        assert_eq!(wd3.flags, DXGI_ADAPTER_FLAG_SOFTWARE);
        assert!(wd3.dedicated_video_memory > 0);
        assert_eq!(f_rel(warp), 0);

        // Bad IID rejected cleanly.
        let bad_guid = Guid::new(0xDEAD_BEEF, 0, 0, [0; 8]);
        assert_eq!(f_warp(factory, &bad_guid, &mut warp), E_NOINTERFACE);
        assert_eq!(f_rel(factory), 0);
    }
}

#[test]
fn entry336_dxgi12_get_parent_and_swapchain1_roundtrip() {
    type FnQi =
        unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut GuestComObject) -> i32;
    type FnRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    type FnGetParent =
        unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut GuestComObject) -> i32;
    type FnEnumAdapters1 =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
    type FnEnumOutputs =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
    type FnCreateScHwnd = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        u64,
        *const DxgiSwapChainDesc1,
        *const c_void,
        *mut c_void,
        *mut *mut GuestComObject,
    ) -> i32;
    type FnGetDesc1 = unsafe extern "win64" fn(*mut GuestComObject, *mut DxgiSwapChainDesc1) -> i32;
    type FnPresent1 = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, *const c_void) -> i32;

    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry336-dxgi12-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let sim = SimulatedRhiDevice::vulkan_baseline("Entry336 Adapter", 8 * 1024 * 1024 * 1024);
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        rec,
    )
    .unwrap();

    unsafe {
        let factory = bridge.create_dxgi_factory4();
        let fv = (*factory).lp_vtbl;
        let f_qi: FnQi = std::mem::transmute(*fv.add(0));
        let f_rel: FnRel = std::mem::transmute(*fv.add(2));
        let f_fparent: FnGetParent = std::mem::transmute(*fv.add(6));
        let f_enum1: FnEnumAdapters1 = std::mem::transmute(*fv.add(12));
        let f_sc_hwnd: FnCreateScHwnd = std::mem::transmute(*fv.add(15));

        // Factory has no parent -> E_NOINTERFACE (and nulls out pointer).
        let mut parent: *mut GuestComObject = 1usize as *mut GuestComObject;
        assert_eq!(
            f_fparent(factory, &IID_IDXGI_FACTORY2, &mut parent),
            E_NOINTERFACE
        );
        assert!(parent.is_null());

        // QI to IDXGIFactory2 (50c83a1c-e072-4c48-87b0-3630fa36a6d0).
        let mut factory2: *mut GuestComObject = ptr::null_mut();
        assert_eq!(f_qi(factory, &IID_IDXGI_FACTORY2, &mut factory2), S_OK);
        assert!(!factory2.is_null());

        // Adapter -> GetParent(IID_IDXGI_FACTORY2) succeeds.
        let mut adapter: *mut GuestComObject = ptr::null_mut();
        assert_eq!(f_enum1(factory2, 0, &mut adapter), S_OK);
        let av = (*adapter).lp_vtbl;
        let a_qi: FnQi = std::mem::transmute(*av.add(0));
        let a_parent: FnGetParent = std::mem::transmute(*av.add(6));
        let a_enum_out: FnEnumOutputs = std::mem::transmute(*av.add(7));
        let mut ad2: *mut GuestComObject = ptr::null_mut();
        assert_eq!(a_qi(adapter, &IID_IDXGI_ADAPTER2, &mut ad2), S_OK);
        let mut f_from_ad: *mut GuestComObject = ptr::null_mut();
        assert_eq!(a_parent(ad2, &IID_IDXGI_FACTORY2, &mut f_from_ad), S_OK);
        assert!(!f_from_ad.is_null());
        assert_eq!(f_rel(f_from_ad), 0);

        // Output -> GetParent(IID_IDXGI_ADAPTER2) succeeds.
        let mut output: *mut GuestComObject = ptr::null_mut();
        assert_eq!(a_enum_out(ad2, 0, &mut output), S_OK);
        let ov = (*output).lp_vtbl;
        let o_parent: FnGetParent = std::mem::transmute(*ov.add(6));
        let mut ad_from_out: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            o_parent(output, &IID_IDXGI_ADAPTER2, &mut ad_from_out),
            S_OK
        );
        assert!(!ad_from_out.is_null());
        assert_eq!(f_rel(ad_from_out), 0);
        assert_eq!(f_rel(output), 0);

        // CreateSwapChainForHwnd -> QI IDXGISwapChain1 -> GetDesc1 -> Present1 -> GetParent(IDXGIFactory2).
        let dev = bridge.create_d3d12_device();
        let desc = DxgiSwapChainDesc1 {
            width: 320,
            height: 240,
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
        assert_eq!(
            f_sc_hwnd(
                factory2,
                dev,
                0x1001,
                &desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc
            ),
            S_OK
        );
        let sv = (*sc).lp_vtbl;
        let s_qi: FnQi = std::mem::transmute(*sv.add(0));
        let s_parent: FnGetParent = std::mem::transmute(*sv.add(6));
        let s_desc1: FnGetDesc1 = std::mem::transmute(*sv.add(18));
        let s_pres1: FnPresent1 = std::mem::transmute(*sv.add(22));
        let mut sc1: *mut GuestComObject = ptr::null_mut();
        assert_eq!(s_qi(sc, &IID_IDXGI_SWAP_CHAIN1, &mut sc1), S_OK);
        let mut out_desc: DxgiSwapChainDesc1 = std::mem::zeroed();
        assert_eq!(s_desc1(sc1, &mut out_desc), S_OK);
        assert_eq!(out_desc.width, 320);
        assert_eq!(out_desc.height, 240);
        assert_eq!(s_pres1(sc1, 0, 0, ptr::null()), S_OK);
        let mut f_from_sc: *mut GuestComObject = ptr::null_mut();
        assert_eq!(s_parent(sc1, &IID_IDXGI_FACTORY2, &mut f_from_sc), S_OK);
        assert!(!f_from_sc.is_null());
        assert_eq!(f_rel(f_from_sc), 0);
        assert_eq!(f_rel(sc1), 1);
        assert_eq!(f_rel(sc), 0);
        assert_eq!(f_rel(dev), 0);
        assert_eq!(f_rel(ad2), 1);
        assert_eq!(f_rel(adapter), 0);
        assert_eq!(f_rel(factory2), 1);
        assert_eq!(f_rel(factory), 0);
    }
    assert_eq!(bridge.stats().live_com_objects, 0);
}

#[test]
fn entry479_dxgi_srgb_swapchain_format_opt_in() {
    assert!(!dxgi_format_is_srgb(DXGI_FORMAT_UNKNOWN));
    assert!(!dxgi_format_is_srgb(DXGI_FORMAT_R8G8B8A8_UNORM));
    assert!(!dxgi_format_is_srgb(DXGI_FORMAT_B8G8R8A8_UNORM));
    assert!(dxgi_format_is_srgb(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB));
    assert!(dxgi_format_is_srgb(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB));

    type FnRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    type FnCreateScHwnd = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        u64,
        *const DxgiSwapChainDesc1,
        *const c_void,
        *mut c_void,
        *mut *mut GuestComObject,
    ) -> i32;
    type FnResize = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32;

    let _vk_guard = lock_vulkan_for_test();
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        return;
    };
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry479-srgb-swapchain",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let caps = vk_dev.capabilities().clone();
    let budget = vk_dev
        .query_memory_budget()
        .unwrap_or(MemoryBudgetSnapshot {
            budget_bytes: 8 * 1024 * 1024 * 1024,
            used_bytes: 0,
            external_process_bytes: 0,
            timestamp_ns: 0,
        });
    let bridge = D3D12ComBridge::new(caps, budget, Some(vk_dev), None, rec).unwrap();
    bridge.configure_managed_swapchain_target("entry479-srgb-test", true);

    unsafe {
        let factory = bridge.create_dxgi_factory4();
        let dev = bridge.create_d3d12_device();
        let fv = (*factory).lp_vtbl;
        let f_rel: FnRel = std::mem::transmute(*fv.add(2));
        let f_sc_hwnd: FnCreateScHwnd = std::mem::transmute(*fv.add(15));

        let unorm_desc = DxgiSwapChainDesc1 {
            width: 128,
            height: 128,
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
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
        let mut sc_unorm: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_sc_hwnd(
                factory,
                dev,
                0,
                &unorm_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc_unorm
            ),
            S_OK
        );
        let unorm_metrics = bridge.last_swapchain_metrics().expect("unorm metrics");
        assert!(
            !matches!(unorm_metrics.swapchain_format, 43 | 50),
            "expected UNORM swapchain_format, got {}",
            unorm_metrics.swapchain_format
        );

        let srgb_desc = DxgiSwapChainDesc1 {
            format: DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            ..unorm_desc
        };
        let mut sc_srgb: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_sc_hwnd(
                factory,
                dev,
                0,
                &srgb_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc_srgb
            ),
            S_OK
        );
        let srgb_metrics = bridge.last_swapchain_metrics().expect("srgb metrics");
        assert!(
            matches!(srgb_metrics.swapchain_format, 43 | 50),
            "expected sRGB swapchain_format (43 or 50), got {}",
            srgb_metrics.swapchain_format
        );

        // Resize UNORM swapchain into R8G8B8A8_UNORM_SRGB and verify it toggles to sRGB.
        let sv = (*sc_unorm).lp_vtbl;
        let s_resize: FnResize = std::mem::transmute(*sv.add(13));
        assert_eq!(
            s_resize(sc_unorm, 2, 160, 120, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 0),
            S_OK
        );
        let resized_metrics = bridge.last_swapchain_metrics().expect("resized metrics");
        assert!(
            matches!(resized_metrics.swapchain_format, 43 | 50),
            "expected resized sRGB swapchain_format (43 or 50), got {}",
            resized_metrics.swapchain_format
        );

        assert_eq!(f_rel(sc_srgb), 0);
        assert_eq!(f_rel(sc_unorm), 0);
        assert_eq!(f_rel(dev), 0);
        assert_eq!(f_rel(factory), 0);
    }
    assert_eq!(bridge.stats().live_com_objects, 0);
}

#[test]
fn entry490_d3d12_typeless_dual_rtv_emits_format_overrides() {
    let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry490-d3d12-dual-rtv",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let bridge = D3D12ComBridge::new(caps, budget, None, None, rec).expect("bridge");
    let mut st = bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rid = 900_001u64;
    let h_unorm = 0x1000u64;
    let h_srgb = 0x2000u64;
    let h_srgb_copy = 0x3000u64;
    let h_unknown = 0x4000u64;
    st.rtv_bindings.insert(h_unorm, rid);
    st.rtv_mips.insert(h_unorm, (0, 0, 1));
    st.rtv_formats.insert(h_unorm, 87); // B8G8R8A8_UNORM
    st.rtv_bindings.insert(h_srgb, rid);
    st.rtv_mips.insert(h_srgb, (0, 0, 1));
    st.rtv_formats.insert(h_srgb, 91); // B8G8R8A8_UNORM_SRGB
    copy_single_descriptor(&mut st, h_srgb_copy, h_srgb);
    assert_eq!(st.rtv_formats.get(&h_srgb_copy).copied(), Some(91));
    st.rtv_bindings.insert(h_unknown, rid);
    st.rtv_mips.insert(h_unknown, (0, 0, 1));
    drop(st);

    let mut split = IndirectSplitRenderState::default();
    let sample_cmds = vec![
        D3d12ExecCommand::SetRenderTargetFormatOverrides {
            rtv_dxgi_formats: vec![Some(87)],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rid, 0)],
            dsv: None,
        },
    ];
    split.observe(&sample_cmds);
    let mut refs = Vec::new();
    let mut replayed = Vec::new();
    split.emit_into(&mut refs, &mut replayed);
    assert!(matches!(
        replayed.first(),
        Some(D3d12ExecCommand::SetRenderTargetFormatOverrides { rtv_dxgi_formats })
            if rtv_dxgi_formats == &vec![Some(87)]
    ));

    // Verify copying a descriptor with no explicit format clears any stale override.
    let mut st = bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    copy_single_descriptor(&mut st, h_srgb_copy, h_unknown);
    assert_eq!(st.rtv_formats.get(&h_srgb_copy), None);
}

#[test]
fn entry493_resolve_query_data_queues_readback_target() {
    let mut resources = BTreeMap::new();
    let rb_desc = D3d12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 64,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        ..D3d12ResourceDesc::default()
    };
    let make_entry = |id: u64, heap_kind: u32| ResourceEntry {
        desc: rb_desc,
        heap_kind,
        host_upload_capable: heap_kind == 2,
        dirty_from_cpu: false,
        mapped_cpu_write_count: 0,
        current_state: D3D12_RESOURCE_STATE_COMMON,
        gpu_va: id * 0x1000,
        cpu_backing: Some(Pin::new(vec![0u8; 64].into_boxed_slice())),
        placed_heap: None,
        vram_charged_bytes: 0,
        is_swapchain_backbuffer: false,
        resident: true,
        residency_count: 1,
        residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
        is_reserved: false,
    };
    resources.insert(10, make_entry(10, 3)); // D3D12_HEAP_TYPE_READBACK
    resources.insert(11, make_entry(11, 1)); // D3D12_HEAP_TYPE_DEFAULT
    resources.insert(12, make_entry(12, 4)); // custom CPU-readable heap

    let mut seen = Vec::new();
    let mut targets = Vec::new();
    maybe_queue_readback(&resources, 10, &mut seen, &mut targets);
    maybe_queue_readback(&resources, 10, &mut seen, &mut targets);
    maybe_queue_readback(&resources, 11, &mut seen, &mut targets);
    maybe_queue_readback(&resources, 12, &mut seen, &mut targets);
    assert_eq!(targets, vec![(10, 64), (12, 64)]);
    assert_eq!(seen, vec![10, 12]);
}

#[test]
fn entry497_indirect_cpu_vs_gpu_expansion_and_zero_max_count() {
    let mut resources = BTreeMap::new();
    let buf_desc = D3d12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        ..D3d12ResourceDesc::default()
    };
    let make_entry = |id: u64, heap_kind: u32, dirty_from_cpu: bool| ResourceEntry {
        desc: buf_desc,
        heap_kind,
        host_upload_capable: heap_kind == 2,
        dirty_from_cpu,
        mapped_cpu_write_count: 0,
        current_state: D3D12_RESOURCE_STATE_COMMON,
        gpu_va: id * 0x1000,
        cpu_backing: Some(Pin::new(vec![0u8; 256].into_boxed_slice())),
        placed_heap: None,
        vram_charged_bytes: 0,
        is_swapchain_backbuffer: false,
        resident: true,
        residency_count: 1,
        residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
        is_reserved: false,
    };
    // 1: UPLOAD arg buffer, 2: DEFAULT GPU-written count buffer, 3: DEFAULT CPU-dirty buffer
    resources.insert(1, make_entry(1, 2, false));
    resources.insert(2, make_entry(2, 1, false));
    resources.insert(3, make_entry(3, 1, true));

    assert!(indirect_uses_cpu_expansion(&resources, 1, None));
    assert!(indirect_uses_cpu_expansion(&resources, 1, Some(0)));
    assert!(!indirect_uses_cpu_expansion(&resources, 1, Some(2)));
    assert!(indirect_uses_cpu_expansion(&resources, 1, Some(3)));
    assert!(!indirect_uses_cpu_expansion(&resources, 2, Some(1)));
    assert!(!indirect_uses_cpu_expansion(&resources, 2, None));

    assert!(expand_uncounted_dispatch_offsets(0, 16, 4, 24).is_empty());
    assert_eq!(
        expand_uncounted_dispatch_offsets(3, 16, 4, 24),
        vec![20, 44, 68]
    );
    assert_eq!(expand_uncounted_dispatch_offsets(2, 0, 0, 8), vec![0, 12]);
}

#[test]
fn entry517_multi_window_auto_close_posts_all_guest_hwnds_once() {
    let make_sc = |hwnd: u64, is_managed_os_window: bool| SwapChainEntry {
        width: 640,
        height: 480,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        buffer_count: 2,
        current_backbuffer: 0,
        backbuffer_resource_ids: vec![1, 2],
        hwnd,
        is_managed_os_window,
        minimized: false,
        fullscreen: false,
        flags: 0,
        present_count: 0,
        waitable_event: None,
        color_space: 0,
        hdr_metadata_type: 0,
        hdr_metadata: Vec::new(),
        bg_color: [0.0, 0.0, 0.0, 1.0],
        matrix_transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        d3d11_device: None,
        vk_prefer_srgb: false,
    };

    let mut swapchains = BTreeMap::new();
    swapchains.insert(1, make_sc(0x1001, false));
    swapchains.insert(2, make_sc(0x2002, false));
    swapchains.insert(3, make_sc(0x3003, true));
    swapchains.insert(4, make_sc(0, false));
    let mut posted = BTreeSet::new();

    assert!(collect_auto_close_hwnds(None, 10, &swapchains, &mut posted).is_empty());
    assert!(collect_auto_close_hwnds(Some(5), 4, &swapchains, &mut posted).is_empty());

    let mut first = collect_auto_close_hwnds(Some(5), 5, &swapchains, &mut posted);
    first.sort_unstable();
    assert_eq!(first, vec![0x1001, 0x2002]);

    assert!(collect_auto_close_hwnds(Some(5), 6, &swapchains, &mut posted).is_empty());

    swapchains.insert(5, make_sc(0x4004, false));
    assert_eq!(
        collect_auto_close_hwnds(Some(5), 7, &swapchains, &mut posted),
        vec![0x4004]
    );
}

#[test]
fn entry554_parallel_com_objects_and_swapchain_cross_type_safe() {
    let sim = SimulatedRhiDevice::vulkan_baseline("Entry554 Parallel Sim", 4 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().unwrap();
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry554-parallel-com-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let shared_bridge =
        D3D12ComBridge::new(caps.clone(), budget, None, None, rec.clone()).expect("shared bridge");

    // Verify cross-type D3D11 pointer check cleanly rejects a GuestComObject without UB.
    unsafe {
        let dev = shared_bridge.create_d3d12_device();
        assert!(crate::d3d11_com::weak_state_from_com_ptr(dev.cast()).is_none());
        let f_rel: AbiFnAddRef = vslot(dev, 2);
        assert_eq!(f_rel(dev), 0);
        // Double-release on already-freed memory is never tested; verify null/unaligned safety.
        assert_eq!(iunknown_release_impl(ptr::null_mut()), 0);
        assert_eq!(
            iunknown_release_impl(0x10001usize as *mut GuestComObject),
            0
        );
        assert!(valid_obj(0x10001usize as *mut GuestComObject).is_none());
        assert!(crate::d3d11_com::weak_state_from_com_ptr(0x10001usize as *mut c_void).is_none());
    }

    // Exercise 8 threads concurrently creating/using/swapping/releasing COM objects on both
    // a shared D3D12ComBridge and independent per-thread bridges.
    let mut handles = Vec::new();
    for tid in 0..8u64 {
        let bridge = Arc::clone(&shared_bridge);
        let t_caps = caps.clone();
        let t_budget = budget;
        let t_rec = rec.clone();
        handles.push(std::thread::spawn(move || {
            let local_bridge =
                D3D12ComBridge::new(t_caps, t_budget, None, None, t_rec).expect("local bridge");
            for b in [&bridge, &local_bridge] {
                for iter in 0..8u64 {
                    unsafe {
                        let factory = b.create_dxgi_factory4();
                        let dev = b.create_d3d12_device();
                        let f_qi: AbiFnQI = vslot(dev, 0);
                        let f_add: AbiFnAddRef = vslot(dev, 1);
                        let f_rel: AbiFnAddRef = vslot(dev, 2);
                        let f_cq: AbiFnCreateQueue = vslot(dev, 8);
                        let f_ca: AbiFnCreateAlloc = vslot(dev, 9);
                        let f_cl: AbiFnCreateCmdList = vslot(dev, 12);
                        let f_res: AbiFnCreateCommitted = vslot(dev, 27);
                        let f_fence: AbiFnCreateFence = vslot(dev, 36);
                        let f_sc_hwnd: AbiFnCreateScHwnd = vslot(factory, 15);

                        let mut dev5: *mut c_void = ptr::null_mut();
                        assert_eq!(f_qi(dev, &IID_ID3D12_DEVICE5, &mut dev5), S_OK);
                        assert_eq!(f_add(dev5.cast()), 3);
                        assert_eq!(f_rel(dev5.cast()), 2);

                        let mut queue: *mut GuestComObject = ptr::null_mut();
                        assert_eq!(
                            f_cq(
                                dev,
                                &D3d12CommandQueueDesc::default(),
                                &IID_ID3D12_COMMAND_QUEUE,
                                &mut queue,
                            ),
                            S_OK
                        );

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
                        assert_eq!(
                            f_sc_hwnd(
                                factory,
                                dev,
                                0x2000 + tid * 16 + iter,
                                &sc_desc,
                                ptr::null(),
                                ptr::null_mut(),
                                &mut sc,
                            ),
                            S_OK
                        );

                        let hp = D3d12HeapProperties {
                            kind: 2,
                            ..Default::default()
                        };
                        let rdesc = D3d12ResourceDesc {
                            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            width: 256,
                            height: 1,
                            depth_or_array_size: 1,
                            mip_levels: 1,
                            sample_desc: DxgiSampleDesc {
                                count: 1,
                                quality: 0,
                            },
                            layout: 1,
                            ..Default::default()
                        };
                        let mut buf: *mut GuestComObject = ptr::null_mut();
                        assert_eq!(
                            f_res(
                                dev,
                                &hp,
                                0,
                                &rdesc,
                                D3D12_RESOURCE_STATE_GENERIC_READ,
                                ptr::null(),
                                &IID_ID3D12_RESOURCE,
                                &mut buf,
                            ),
                            S_OK
                        );
                        let mut mapped: *mut c_void = ptr::null_mut();
                        let f_map: AbiFnResMap = vslot(buf, 8);
                        let f_unmap: AbiFnResUnmap = vslot(buf, 9);
                        assert_eq!(f_map(buf, 0, ptr::null(), &mut mapped), S_OK);
                        *(mapped.cast::<u64>()) = tid * 100 + iter;
                        assert_eq!(*(mapped.cast::<u64>()), tid * 100 + iter);
                        f_unmap(buf, 0, ptr::null());

                        let mut alloc: *mut GuestComObject = ptr::null_mut();
                        assert_eq!(
                            f_ca(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc),
                            S_OK
                        );
                        let mut cl: *mut GuestComObject = ptr::null_mut();
                        assert_eq!(
                            f_cl(
                                dev,
                                0,
                                0,
                                alloc,
                                ptr::null_mut(),
                                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                                &mut cl,
                            ),
                            S_OK
                        );
                        let f_close: AbiFnClose = vslot(cl, 9);
                        assert_eq!(f_close(cl), S_OK);
                        let f_exec: AbiFnQueueExec = vslot(queue, 10);
                        f_exec(queue, 1, &cl);

                        let mut fence: *mut GuestComObject = ptr::null_mut();
                        assert_eq!(f_fence(dev, 0, 0, &IID_ID3D12_FENCE, &mut fence), S_OK);
                        let f_sig: AbiFnQueueSignal = vslot(queue, 14);
                        let f_done: AbiFnFenceCompleted = vslot(fence, 8);
                        assert_eq!(f_sig(queue, fence, iter + 1), S_OK);
                        assert!(f_done(fence) > iter);

                        for obj in [fence, cl, alloc, buf, sc, queue, dev5.cast(), dev, factory] {
                            f_rel(obj);
                        }
                    }
                }
            }
            assert_eq!(local_bridge.stats().live_com_objects, 0);
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }
    let st = shared_bridge.stats();
    assert_eq!(st.live_com_objects, 0);
    assert_eq!(st.total_com_created, st.total_com_released);
}

#[test]
fn entry661_dxgi15_16_gpu_pref_tearing_vram_reservation_hdr_and_notifications() {
    #[cfg(target_arch = "x86_64")]
    type AbiQi =
        unsafe extern "win64" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiQi =
        unsafe extern "system" fn(*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
    #[cfg(target_arch = "x86_64")]
    type AbiFactoryCheckFeat =
        unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFactoryCheckFeat =
        unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiEnumByPref = unsafe extern "win64" fn(
        *mut GuestComObject,
        u32,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiEnumByPref = unsafe extern "system" fn(
        *mut GuestComObject,
        u32,
        u32,
        *const Guid,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiSetVramRes = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u64) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiSetVramRes = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u64) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiRegBudget = unsafe extern "win64" fn(*mut GuestComObject, *mut c_void, *mut u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiRegBudget =
        unsafe extern "system" fn(*mut GuestComObject, *mut c_void, *mut u32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiUnregBudget = unsafe extern "win64" fn(*mut GuestComObject, u32);
    #[cfg(not(target_arch = "x86_64"))]
    type AbiUnregBudget = unsafe extern "system" fn(*mut GuestComObject, u32);
    #[cfg(target_arch = "x86_64")]
    type AbiCreateScHwnd = unsafe extern "win64" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        u64,
        *const DxgiSwapChainDesc1,
        *const c_void,
        *mut c_void,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCreateScHwnd = unsafe extern "system" fn(
        *mut GuestComObject,
        *mut GuestComObject,
        u64,
        *const DxgiSwapChainDesc1,
        *const c_void,
        *mut c_void,
        *mut *mut GuestComObject,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiCheckCs = unsafe extern "win64" fn(*mut GuestComObject, u32, *mut u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCheckCs = unsafe extern "system" fn(*mut GuestComObject, u32, *mut u32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiSetCs = unsafe extern "win64" fn(*mut GuestComObject, u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiSetCs = unsafe extern "system" fn(*mut GuestComObject, u32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiSetHdr = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, *const c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiSetHdr = unsafe extern "system" fn(*mut GuestComObject, u32, u32, *const c_void) -> i32;

    // 1. Multi-adapter preference ranking contract.
    let cands = [
        DxgiAdapterCandidate {
            id: 10,
            is_discrete: false,
            is_software: false,
            dedicated_video_memory: 2 * 1024 * 1024 * 1024,
        },
        DxgiAdapterCandidate {
            id: 20,
            is_discrete: true,
            is_software: false,
            dedicated_video_memory: 8 * 1024 * 1024 * 1024,
        },
        DxgiAdapterCandidate {
            id: 30,
            is_discrete: false,
            is_software: true,
            dedicated_video_memory: 4 * 1024 * 1024 * 1024,
        },
        DxgiAdapterCandidate {
            id: 40,
            is_discrete: true,
            is_software: false,
            dedicated_video_memory: 16 * 1024 * 1024 * 1024,
        },
    ];
    assert_eq!(
        rank_adapter_candidates_by_gpu_preference(&cands, DXGI_GPU_PREFERENCE_UNSPECIFIED),
        Ok(vec![10, 20, 40, 30])
    );
    assert_eq!(
        rank_adapter_candidates_by_gpu_preference(&cands, DXGI_GPU_PREFERENCE_MINIMUM_POWER),
        Ok(vec![10, 20, 40, 30])
    );
    assert_eq!(
        rank_adapter_candidates_by_gpu_preference(&cands, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE),
        Ok(vec![40, 20, 10, 30])
    );
    assert_eq!(
        rank_adapter_candidates_by_gpu_preference(&cands, 99),
        Err(E_INVALIDARG)
    );

    let budget_bytes = 4 * 1024 * 1024 * 1024u64;
    let sim = SimulatedRhiDevice::vulkan_baseline("Entry661Dxgi", budget_bytes);
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry661-dxgi-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let bridge = D3D12ComBridge::new(
        sim.capabilities().clone(),
        sim.query_memory_budget().unwrap(),
        None,
        None,
        rec,
    )
    .expect("bridge init");

    unsafe {
        let factory = bridge.create_dxgi_factory4();
        let f_rel: AbiRel = vslot(factory, 2);
        let f_qi: AbiQi = vslot(factory, 0);

        // 2. IDXGIFactory5::CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING) exact size.
        let f_f5_check: AbiFactoryCheckFeat = vslot(factory, 28);
        let mut tearing = 0u32;
        assert_eq!(
            f_f5_check(
                factory,
                DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                (&raw mut tearing).cast(),
                4
            ),
            S_OK
        );
        assert_eq!(tearing, 1);
        assert_eq!(
            f_f5_check(
                factory,
                DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                ptr::null_mut(),
                4
            ),
            E_POINTER
        );
        for bad_sz in [0u32, 1, 2, 3, 5, 8, 16] {
            let mut buf = [0u8; 16];
            assert_eq!(
                f_f5_check(
                    factory,
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    buf.as_mut_ptr().cast(),
                    bad_sz
                ),
                E_INVALIDARG
            );
        }
        assert_eq!(
            f_f5_check(factory, 1, (&raw mut tearing).cast(), 4),
            E_INVALIDARG
        );

        // 3. IDXGIFactory6::EnumAdapterByGpuPreference ordering & error guards.
        let f_by_pref: AbiEnumByPref = vslot(factory, 29);
        let mut ad: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_by_pref(
                factory,
                0,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                ptr::null(),
                &mut ad
            ),
            E_POINTER
        );
        assert!(ad.is_null());
        let bad_iid = Guid::new(0x1122_3344, 0x5566, 0x7788, [0; 8]);
        assert_eq!(
            f_by_pref(
                factory,
                0,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                &bad_iid,
                &mut ad
            ),
            E_NOINTERFACE
        );
        assert_eq!(
            f_by_pref(factory, 0, 77, &IID_IDXGI_ADAPTER4, &mut ad),
            E_INVALIDARG
        );
        for pref in [
            DXGI_GPU_PREFERENCE_UNSPECIFIED,
            DXGI_GPU_PREFERENCE_MINIMUM_POWER,
            DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        ] {
            assert_eq!(
                f_by_pref(factory, 0, pref, &IID_IDXGI_ADAPTER4, &mut ad),
                S_OK
            );
            assert!(!ad.is_null());
            assert_eq!(f_rel(ad), 0);
            assert_eq!(
                f_by_pref(factory, 1, pref, &IID_IDXGI_ADAPTER4, &mut ad),
                DXGI_ERROR_NOT_FOUND
            );
            assert!(ad.is_null());
        }

        // 4. IDXGIAdapter3::QueryVideoMemoryInfo + SetVideoMemoryReservation + Budget notifications.
        assert_eq!(
            f_by_pref(
                factory,
                0,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                &IID_IDXGI_ADAPTER4,
                &mut ad
            ),
            S_OK
        );
        let f_qvmi: AbiFnQueryVram = vslot(ad, 14);
        let f_set_res: AbiSetVramRes = vslot(ad, 15);
        let f_reg: AbiRegBudget = vslot(ad, 16);
        let f_unreg: AbiUnregBudget = vslot(ad, 17);

        let mut local_info = DxgiQueryVideoMemoryInfo::default();
        assert_eq!(
            f_qvmi(ad, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(
            f_qvmi(ad, 1, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local_info),
            E_INVALIDARG
        );
        assert_eq!(f_qvmi(ad, 0, 2, &mut local_info), E_INVALIDARG);
        assert_eq!(
            f_qvmi(ad, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local_info),
            S_OK
        );
        assert_eq!(local_info.budget, budget_bytes);
        assert_eq!(local_info.available_for_reservation, budget_bytes / 2);
        assert_eq!(local_info.current_reservation, 0);

        let wanted_local = 512 * 1024 * 1024u64;
        assert_eq!(
            f_set_res(ad, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, wanted_local),
            S_OK
        );
        assert_eq!(
            f_set_res(
                ad,
                0,
                DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                local_info.available_for_reservation + 1
            ),
            E_INVALIDARG
        );
        assert_eq!(
            f_set_res(ad, 1, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, 4096),
            E_INVALIDARG
        );
        assert_eq!(f_set_res(ad, 0, 9, 4096), E_INVALIDARG);
        assert_eq!(
            f_qvmi(ad, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local_info),
            S_OK
        );
        assert_eq!(local_info.current_reservation, wanted_local);

        let mut non_local = DxgiQueryVideoMemoryInfo::default();
        assert_eq!(
            f_qvmi(ad, 0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut non_local),
            S_OK
        );
        assert_eq!(non_local.budget, 8 * 1024 * 1024 * 1024);
        assert_eq!(non_local.current_usage, 0);
        assert_eq!(non_local.current_reservation, 0);
        let wanted_non_local = 256 * 1024 * 1024u64;
        assert_eq!(
            f_set_res(ad, 0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, wanted_non_local),
            S_OK
        );
        assert_eq!(
            f_qvmi(ad, 0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut non_local),
            S_OK
        );
        assert_eq!(non_local.current_reservation, wanted_non_local);

        let mut cookie1 = 0xDEADu32;
        let mut cookie2 = 0u32;
        assert_eq!(
            f_reg(ad, std::ptr::dangling_mut::<c_void>(), ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(f_reg(ad, ptr::null_mut(), &mut cookie1), E_INVALIDARG);
        assert_eq!(cookie1, 0);
        assert_eq!(f_reg(ad, 0x1000usize as *mut c_void, &mut cookie1), S_OK);
        assert_eq!(f_reg(ad, 0x2000usize as *mut c_void, &mut cookie2), S_OK);
        assert_ne!(cookie1, 0);
        assert_ne!(cookie2, 0);
        assert_ne!(cookie1, cookie2);
        assert_eq!(bridge.state.lock().unwrap().budget_change_events.len(), 2);
        f_unreg(ad, 0);
        f_unreg(ad, cookie1);
        assert_eq!(bridge.state.lock().unwrap().budget_change_events.len(), 1);
        f_unreg(ad, cookie1);
        f_unreg(ad, cookie2);
        assert!(bridge.state.lock().unwrap().budget_change_events.is_empty());

        // 5. IDXGISwapChain3 color space & IDXGISwapChain4 HDR metadata.
        let dev = bridge.create_d3d12_device();
        let f_q: AbiFnCreateQueue = vslot(dev, 8);
        let mut q = ptr::null_mut();
        let qd = D3d12CommandQueueDesc::default();
        assert_eq!(f_q(dev, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q), S_OK);
        let sc_desc = DxgiSwapChainDesc1 {
            width: 320,
            height: 240,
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
        let f_sc_hwnd: AbiCreateScHwnd = vslot(factory, 15);
        let mut sc = ptr::null_mut();
        assert_eq!(
            f_sc_hwnd(
                factory,
                q,
                0,
                &sc_desc,
                ptr::null(),
                ptr::null_mut(),
                &mut sc
            ),
            S_OK
        );
        let mut sc4_raw = ptr::null_mut();
        assert_eq!(f_qi(sc, &IID_IDXGI_SWAP_CHAIN4, &mut sc4_raw), S_OK);
        let sc4 = sc4_raw.cast::<GuestComObject>();
        let f_chk_cs: AbiCheckCs = vslot(sc4, 37);
        let f_set_cs: AbiSetCs = vslot(sc4, 38);
        let f_set_hdr: AbiSetHdr = vslot(sc4, 40);

        assert_eq!(
            f_chk_cs(
                sc4,
                DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
                ptr::null_mut()
            ),
            E_POINTER
        );
        for cs in [
            DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
            DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
            DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
        ] {
            let mut flags = 0u32;
            assert_eq!(f_chk_cs(sc4, cs, &mut flags), S_OK);
            assert_eq!(flags, DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT);
            assert_eq!(f_set_cs(sc4, cs), S_OK);
            assert_eq!(
                bridge.state.lock().unwrap().swapchains[&(*sc4).id].color_space,
                cs
            );
        }
        let mut unsupported_flags = 0xFFu32;
        assert_eq!(f_chk_cs(sc4, 0x99, &mut unsupported_flags), S_OK);
        assert_eq!(unsupported_flags, 0);
        assert_eq!(f_set_cs(sc4, 0x99), E_INVALIDARG);
        assert_eq!(
            bridge.state.lock().unwrap().swapchains[&(*sc4).id].color_space,
            DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
        );

        let hdr10 = DxgiHdrMetadataHdr10 {
            red_primary: [34000, 16000],
            green_primary: [13250, 34500],
            blue_primary: [7500, 3000],
            white_point: [15635, 16450],
            max_mastering_luminance: 1000 * 10000,
            min_mastering_luminance: 50,
            max_content_light_level: 1000,
            max_frame_average_light_level: 400,
        };
        assert_eq!(
            f_set_hdr(
                sc4,
                DXGI_HDR_METADATA_TYPE_HDR10,
                size_of::<DxgiHdrMetadataHdr10>() as u32,
                (&raw const hdr10).cast()
            ),
            S_OK
        );
        {
            let st = bridge.state.lock().unwrap();
            let entry = &st.swapchains[&(*sc4).id];
            assert_eq!(entry.hdr_metadata_type, DXGI_HDR_METADATA_TYPE_HDR10);
            assert_eq!(entry.hdr_metadata.len(), 28);
        }
        assert_eq!(
            f_set_hdr(
                sc4,
                DXGI_HDR_METADATA_TYPE_HDR10,
                24,
                (&raw const hdr10).cast()
            ),
            E_INVALIDARG
        );
        assert_eq!(
            f_set_hdr(sc4, DXGI_HDR_METADATA_TYPE_HDR10, 28, ptr::null()),
            E_INVALIDARG
        );
        assert_eq!(
            f_set_hdr(
                sc4,
                DXGI_HDR_METADATA_TYPE_NONE,
                4,
                (&raw const hdr10).cast()
            ),
            E_INVALIDARG
        );
        assert_eq!(
            f_set_hdr(sc4, 99, 28, (&raw const hdr10).cast()),
            E_INVALIDARG
        );
        let hdr10plus = [7u8; 72];
        assert_eq!(
            f_set_hdr(
                sc4,
                DXGI_HDR_METADATA_TYPE_HDR10PLUS,
                72,
                hdr10plus.as_ptr().cast()
            ),
            S_OK
        );
        assert_eq!(
            f_set_hdr(sc4, DXGI_HDR_METADATA_TYPE_NONE, 0, ptr::null()),
            S_OK
        );
        {
            let st = bridge.state.lock().unwrap();
            let entry = &st.swapchains[&(*sc4).id];
            assert_eq!(entry.hdr_metadata_type, DXGI_HDR_METADATA_TYPE_NONE);
            assert!(entry.hdr_metadata.is_empty());
        }

        for o in [sc4, sc, q, dev, ad, factory] {
            f_rel(o);
        }
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}

#[test]
fn entry661_d3d12_check_feature_support_exact_sizes_and_footprints_edge_cases() {
    #[cfg(target_arch = "x86_64")]
    type AbiCheckFeat = unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiCheckFeat =
        unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiRel = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiRel = unsafe extern "system" fn(*mut GuestComObject) -> u32;
    #[cfg(target_arch = "x86_64")]
    type AbiFnGetFootprints = unsafe extern "win64" fn(
        *mut GuestComObject,
        *const D3d12ResourceDesc,
        u32,
        u32,
        u64,
        *mut D3d12PlacedSubresourceFootprint,
        *mut u32,
        *mut u64,
        *mut u64,
    );
    #[cfg(not(target_arch = "x86_64"))]
    type AbiFnGetFootprints = unsafe extern "system" fn(
        *mut GuestComObject,
        *const D3d12ResourceDesc,
        u32,
        u32,
        u64,
        *mut D3d12PlacedSubresourceFootprint,
        *mut u32,
        *mut u64,
        *mut u64,
    );

    // Build a bridge with RT + Mesh caps enabled to check OPTIONS5 and OPTIONS7.
    let sim = SimulatedRhiDevice::vulkan_baseline("Entry661", 256 * 1024 * 1024);
    let mut caps = sim.capabilities().clone();
    if let Some(ref mut vk) = caps.vulkan {
        vk.ray_tracing_pipeline = true;
        vk.mesh_shader = true;
    }
    let rec = FlightRecorder::new(ProvenanceMetadata::new(
        "entry661-d3d12-test",
        "AnotherLayer",
        "test",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    let bridge = D3D12ComBridge::new(
        caps,
        MemoryBudgetSnapshot {
            used_bytes: 0,
            budget_bytes: 2 * 1024 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 0,
        },
        None,
        None,
        rec,
    )
    .expect("bridge init");

    unsafe {
        let dev = bridge.create_d3d12_device();
        let f_chk: AbiCheckFeat = vslot(dev, 13);
        let f_footprints: AbiFnGetFootprints = vslot(dev, 38);
        let f_rel: AbiRel = vslot(dev, 2);

        // 1. Exact struct size validation for CheckFeatureSupport.
        assert_eq!(f_chk(dev, 0, ptr::null_mut(), 60), E_POINTER);
        let mut dummy = [0u8; 64];
        assert_eq!(
            f_chk(dev, 9999, dummy.as_mut_ptr().cast(), 64),
            E_INVALIDARG
        );

        for (feat, exact) in [
            (0u32, size_of::<D3d12FeatureDataD3d12Options>() as u32),
            (1, size_of::<D3d12FeatureDataArchitecture>() as u32),
            (2, size_of::<D3d12FeatureDataFeatureLevels>() as u32),
            (3, 12),
            (4, 16),
            (5, 8),
            (7, 4),
            (8, size_of::<D3d12FeatureDataD3d12Options1>() as u32),
            (12, 4),
            (16, size_of::<D3d12FeatureDataArchitecture1>() as u32),
            (18, size_of::<D3d12FeatureDataD3d12Options2>() as u32),
            (19, 8),
            (27, size_of::<D3d12FeatureDataD3d12Options5>() as u32),
            (30, size_of::<D3d12FeatureDataD3d12Options6>() as u32),
            (32, size_of::<D3d12FeatureDataD3d12Options7>() as u32),
            (41, size_of::<D3d12FeatureDataD3d12Options12>() as u32),
            (63, 4),
        ] {
            let mut buf = [0u8; 96];
            assert_eq!(
                f_chk(dev, feat, buf.as_mut_ptr().cast(), exact - 1),
                E_INVALIDARG,
                "feature {feat} accepted short size"
            );
            assert_eq!(
                f_chk(dev, feat, buf.as_mut_ptr().cast(), exact + 1),
                E_INVALIDARG,
                "feature {feat} accepted oversized buffer"
            );
        }

        // Valid calls for key features.
        let mut opts0 = D3d12FeatureDataD3d12Options::default();
        assert_eq!(
            f_chk(
                dev,
                0,
                (&raw mut opts0).cast(),
                size_of::<D3d12FeatureDataD3d12Options>() as u32
            ),
            S_OK
        );
        assert_eq!(opts0.resource_binding_tier, 3);
        assert_eq!(opts0.resource_heap_tier, 2);

        let mut opts5 = D3d12FeatureDataD3d12Options5::default();
        assert_eq!(
            f_chk(
                dev,
                27,
                (&raw mut opts5).cast(),
                size_of::<D3d12FeatureDataD3d12Options5>() as u32
            ),
            S_OK
        );
        assert_eq!(opts5.raytracing_tier, 11);

        let mut opts7 = D3d12FeatureDataD3d12Options7::default();
        assert_eq!(
            f_chk(
                dev,
                32,
                (&raw mut opts7).cast(),
                size_of::<D3d12FeatureDataD3d12Options7>() as u32
            ),
            S_OK
        );
        assert_eq!(opts7.mesh_shader_tier, 10);
        assert_eq!(opts7.sampler_feedback_tier, 0);

        let mut opts12 = D3d12FeatureDataD3d12Options12::default();
        assert_eq!(
            f_chk(
                dev,
                41,
                (&raw mut opts12).cast(),
                size_of::<D3d12FeatureDataD3d12Options12>() as u32
            ),
            S_OK
        );
        assert_eq!(opts12.enhanced_barriers_supported, 1);

        let mut arch1 = D3d12FeatureDataArchitecture1 {
            node_index: 1,
            ..Default::default()
        };
        assert_eq!(
            f_chk(
                dev,
                16,
                (&raw mut arch1).cast(),
                size_of::<D3d12FeatureDataArchitecture1>() as u32
            ),
            E_INVALIDARG
        );
        arch1.node_index = 0;
        assert_eq!(
            f_chk(
                dev,
                16,
                (&raw mut arch1).cast(),
                size_of::<D3d12FeatureDataArchitecture1>() as u32
            ),
            S_OK
        );
        assert_eq!(arch1.isolated_mmu, 1);
        assert_eq!(arch1.tile_based_renderer, 0);

        for (req, exp) in [(0x51u32, 0x51u32), (0x60, 0x60), (0x66, 0x66), (0x67, 0x66)] {
            let mut sm = req;
            assert_eq!(f_chk(dev, 7, (&raw mut sm).cast(), 4), S_OK);
            assert_eq!(sm, exp);
        }
        for bad_sm in [0u32, 0x50, 0xFF] {
            let mut sm = bad_sm;
            assert_eq!(f_chk(dev, 7, (&raw mut sm).cast(), 4), E_INVALIDARG);
        }

        // 2. GetCopyableFootprints: BC1/BC3/BC5/BC7 odd non-POT mip chain 37x23 down to 1x1.
        for (fmt, block_bytes) in [(71u32, 8u64), (77, 16), (83, 16), (98, 16)] {
            let desc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 37,
                height: 23,
                depth_or_array_size: 1,
                mip_levels: 6,
                format: fmt,
                ..Default::default()
            };
            let base_offset = 1024u64;
            let mut layouts = [D3d12PlacedSubresourceFootprint::default(); 6];
            let mut rows = [0u32; 6];
            let mut row_bytes = [0u64; 6];
            let mut total = 0u64;
            f_footprints(
                dev,
                &desc,
                0,
                6,
                base_offset,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                row_bytes.as_mut_ptr(),
                &mut total,
            );
            let expected_mips = [(37u32, 23u32), (18, 11), (9, 5), (4, 2), (2, 1), (1, 1)];
            let mut exp_off = base_offset;
            let mut exp_total = 0u64;
            for (mip, &(mw, mh)) in expected_mips.iter().enumerate() {
                let bx = mw.div_ceil(4);
                let by = mh.div_ceil(4);
                let rb = u64::from(bx) * block_bytes;
                let rp = (rb as u32).next_multiple_of(256);
                let sub_bytes = if by <= 1 {
                    rb
                } else {
                    u64::from(by - 1) * u64::from(rp) + rb
                };
                assert_eq!(layouts[mip].offset, exp_off);
                assert_eq!((layouts[mip].offset - base_offset) % 512, 0);
                assert_eq!(layouts[mip].footprint.width, bx * 4);
                assert_eq!(layouts[mip].footprint.height, by * 4);
                assert_eq!(layouts[mip].footprint.depth, 1);
                assert_eq!(layouts[mip].footprint.row_pitch, rp);
                assert_eq!(rp % 256, 0);
                assert_eq!(rows[mip], by);
                assert_eq!(row_bytes[mip], rb);
                exp_total = (exp_off - base_offset) + sub_bytes;
                exp_off += sub_bytes.next_multiple_of(512);
            }
            assert_eq!(total, exp_total);
        }

        // 3. Texture3D slice totals (uncompressed RGBA8 and BC7).
        let tex3d_rgba = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            width: 9,
            height: 7,
            depth_or_array_size: 5,
            mip_levels: 4,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ..Default::default()
        };
        let mut l3d = [D3d12PlacedSubresourceFootprint::default(); 4];
        let mut r3d = [0u32; 4];
        let mut rb3d = [0u64; 4];
        let mut tot3d = 0u64;
        f_footprints(
            dev,
            &tex3d_rgba,
            0,
            4,
            0,
            l3d.as_mut_ptr(),
            r3d.as_mut_ptr(),
            rb3d.as_mut_ptr(),
            &mut tot3d,
        );
        // Mip 0: 9x7x5 RGBA8 -> row_bytes=36, pitch=256, num_rows=7, total_rows=35 -> 34*256+36 = 8740.
        assert_eq!(l3d[0].footprint.depth, 5);
        assert_eq!(r3d[0], 7);
        assert_eq!(rb3d[0], 36);
        assert_eq!(l3d[0].footprint.row_pitch, 256);
        assert_eq!(l3d[1].offset, 8740u64.next_multiple_of(512));
        assert_eq!(l3d[1].footprint.depth, 2);
        assert_eq!(l3d[2].footprint.depth, 1);
        assert_eq!(l3d[3].footprint.depth, 1);
        let mip1_bytes = (3u64 * 2 - 1) * 256 + 16; // 4x3x2
        let expected_3d_total = 8740u64.next_multiple_of(512)
            + mip1_bytes.next_multiple_of(512)
            + 8u64.next_multiple_of(512)
            + 4;
        assert_eq!(tot3d, expected_3d_total);

        let tex3d_bc7 = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            width: 13,
            height: 9,
            depth_or_array_size: 3,
            mip_levels: 1,
            format: 98,
            ..Default::default()
        };
        let mut l3d_bc = D3d12PlacedSubresourceFootprint::default();
        let mut r3d_bc = 0u32;
        let mut rb3d_bc = 0u64;
        let mut tot3d_bc = 0u64;
        f_footprints(
            dev,
            &tex3d_bc7,
            0,
            1,
            0,
            &mut l3d_bc,
            &mut r3d_bc,
            &mut rb3d_bc,
            &mut tot3d_bc,
        );
        // 13x9x3 BC7 -> 4x3 blocks, row_bytes=64, pitch=256, total_rows=9 -> 8*256+64 = 2112.
        assert_eq!(
            (
                l3d_bc.footprint.width,
                l3d_bc.footprint.height,
                l3d_bc.footprint.depth
            ),
            (16, 12, 3)
        );
        assert_eq!(r3d_bc, 3);
        assert_eq!(rb3d_bc, 64);
        assert_eq!(tot3d_bc, 8 * 256 + 64);

        // 4. Huge buffer width cannot panic in pitch alignment.
        let huge_buf = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            width: u64::MAX,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            ..Default::default()
        };
        let huge_fp = compute_subresource_footprint(&huge_buf, 0);
        assert_eq!(huge_fp.row_pitch, u32::MAX);
        assert_eq!(huge_fp.sub_bytes, u64::MAX);

        f_rel(dev);
    }
    assert_eq!(bridge.leaked_com_object_count(), 0);
}
