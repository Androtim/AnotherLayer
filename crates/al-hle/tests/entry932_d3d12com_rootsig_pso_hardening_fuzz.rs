//! Entry #932: M13/M15 deep hardening regressions and 1 MiB stack fuzzing for
//! `al-hle` D3D12 COM device, command-list, heap, resource, PSO, and serialized
//! root-signature parsing against hostile descriptors, huge sizes, misaligned heap
//! offsets, null/non-canonical pointers, double-Release, and integer overflows.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d3d12_com::{
    D3D12ComBridge, D3d12CommandQueueDesc, D3d12CommandSignatureDesc, D3d12CpuDescriptorHandle,
    D3d12DescriptorHeapDesc, D3d12GraphicsPipelineStateDesc, D3d12HeapDesc, D3d12HeapProperties,
    D3d12InputLayoutDesc, D3d12PipelineStateStreamDesc, D3d12QueryHeapDesc, D3d12ResourceDesc,
    D3d12ResourceDesc1, D3d12ShaderBytecode, DxgiSampleDesc, GuestComObject, Guid,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_STATE_COMMON, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_UNKNOWN, E_INVALIDARG, E_OUTOFMEMORY, E_POINTER, IID_ID3D12_COMMAND_ALLOCATOR,
    IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_COMMAND_SIGNATURE, IID_ID3D12_DESCRIPTOR_HEAP,
    IID_ID3D12_GRAPHICS_COMMAND_LIST, IID_ID3D12_HEAP, IID_ID3D12_PIPELINE_STATE,
    IID_ID3D12_QUERY_HEAP, IID_ID3D12_RESOURCE, IID_ID3D12_ROOT_SIGNATURE, IID_IUNKNOWN, S_OK,
};
use al_hle::SimulatedRhiDevice;
use al_rhi::GraphicsDevice;
use std::ffi::c_void;
use std::mem;
use std::ptr;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread panicked");
}

fn make_bridge(tag: &str) -> Arc<D3D12ComBridge> {
    let sim = SimulatedRhiDevice::vulkan_baseline("AnotherLayer Sim", 4 * 1024 * 1024 * 1024);
    let caps = sim.capabilities().clone();
    let budget = sim.query_memory_budget().expect("budget");
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        tag,
        "AnotherLayer",
        "entry932",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ));
    D3D12ComBridge::new(caps, budget, None, None, recorder)
        .expect("create CPU-fallback D3D12ComBridge")
}

const BOGUS_PTRS: &[usize] = &[
    0,
    0x10,
    0x1000,
    0xFFFF,
    0x0000_7FFF_FFFF_FFFD,
    0x0000_8000_0000_0000,
    0xDEAD_BEEF_DEAD_BEEF,
    usize::MAX,
];

unsafe fn vslot<F: Copy>(obj: *mut GuestComObject, idx: usize) -> F {
    let vtbl = (*obj).lp_vtbl;
    mem::transmute_copy(&*vtbl.add(idx))
}

#[cfg(target_arch = "x86_64")]
macro_rules! com_abi_fn {
    ($name:ident, ($($arg:ty),*) -> $ret:ty) => {
        type $name = unsafe extern "win64" fn($($arg),*) -> $ret;
    };
    ($name:ident, ($($arg:ty),*)) => {
        type $name = unsafe extern "win64" fn($($arg),*);
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! com_abi_fn {
    ($name:ident, ($($arg:ty),*) -> $ret:ty) => {
        type $name = unsafe extern "system" fn($($arg),*) -> $ret;
    };
    ($name:ident, ($($arg:ty),*)) => {
        type $name = unsafe extern "system" fn($($arg),*);
    };
}

com_abi_fn!(FnQueryInterface, (*mut GuestComObject, *const Guid, *mut *mut c_void) -> i32);
com_abi_fn!(FnAddRef, (*mut GuestComObject) -> u32);
com_abi_fn!(FnRelease, (*mut GuestComObject) -> u32);
com_abi_fn!(FnCreateQueue, (*mut GuestComObject, *const D3d12CommandQueueDesc, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateAlloc, (*mut GuestComObject, u32, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateGfxPso, (*mut GuestComObject, *const D3d12GraphicsPipelineStateDesc, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateCmpPso, (*mut GuestComObject, *const c_void, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateCmdList, (*mut GuestComObject, u32, u32, *mut GuestComObject, *mut GuestComObject, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateCmdList1, (*mut GuestComObject, u32, u32, u32, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateDescHeap, (*mut GuestComObject, *const D3d12DescriptorHeapDesc, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateRootSig, (*mut GuestComObject, u32, *const u8, usize, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(
    FnCreateUav,
    (
        *mut GuestComObject,
        *mut GuestComObject,
        *mut GuestComObject,
        *const c_void,
        D3d12CpuDescriptorHandle
    )
);
com_abi_fn!(FnCreateCommitted, (*mut GuestComObject, *const D3d12HeapProperties, u32, *const D3d12ResourceDesc, u32, *const c_void, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateCommitted2, (*mut GuestComObject, *const D3d12HeapProperties, u32, *const D3d12ResourceDesc1, u32, *const c_void, *mut GuestComObject, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateCommitted3, (*mut GuestComObject, *const D3d12HeapProperties, u32, *const D3d12ResourceDesc1, u32, *const c_void, *mut GuestComObject, u32, *const u32, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateHeap, (*mut GuestComObject, *const D3d12HeapDesc, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreatePlaced, (*mut GuestComObject, *mut GuestComObject, u64, *const D3d12ResourceDesc, u32, *const c_void, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreatePlaced1, (*mut GuestComObject, *mut GuestComObject, u64, *const D3d12ResourceDesc1, u32, *const c_void, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreatePlaced2, (*mut GuestComObject, *mut GuestComObject, u64, *const D3d12ResourceDesc1, u32, *const c_void, u32, *const u32, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateReserved, (*mut GuestComObject, *const D3d12ResourceDesc, u32, *const c_void, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateReserved1, (*mut GuestComObject, *const D3d12ResourceDesc, u32, *const c_void, *mut GuestComObject, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateReserved2, (*mut GuestComObject, *const D3d12ResourceDesc1, u32, *const c_void, *mut GuestComObject, u32, *const u32, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateQueryHeap, (*mut GuestComObject, *const D3d12QueryHeapDesc, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreateCmdSig, (*mut GuestComObject, *const D3d12CommandSignatureDesc, *mut GuestComObject, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(FnCreatePipelineStateStream, (*mut GuestComObject, *const D3d12PipelineStateStreamDesc, *const Guid, *mut *mut GuestComObject) -> i32);
com_abi_fn!(
    FnGetRtPrebuildInfo,
    (*mut GuestComObject, *const c_void, *mut c_void)
);
com_abi_fn!(
    FnClBuildRtAs,
    (*mut GuestComObject, *const c_void, u32, *const c_void)
);
com_abi_fn!(FnClDispatchRays, (*mut GuestComObject, *const c_void));
com_abi_fn!(FnBlobGetPtr, (*mut GuestComObject) -> *const u8);
com_abi_fn!(FnBlobGetSize, (*mut GuestComObject) -> usize);

#[test]
fn d3d12_com_noncanonical_ptrs_and_double_release_safe() {
    run_on_1mib_stack("entry932-d3d12com-ptrs", || unsafe {
        let bridge = make_bridge("entry932-ptrs");
        let dev = bridge.create_d3d12_device();
        let f_qi: FnQueryInterface = vslot(dev, 0);
        let f_addref: FnAddRef = vslot(dev, 1);
        let f_rel: FnRelease = vslot(dev, 2);
        let f_create_q: FnCreateQueue = vslot(dev, 8);
        let f_create_alloc: FnCreateAlloc = vslot(dev, 9);
        let f_create_gfx_pso: FnCreateGfxPso = vslot(dev, 10);
        let f_create_cmp_pso: FnCreateCmpPso = vslot(dev, 11);
        let f_create_cl: FnCreateCmdList = vslot(dev, 12);
        let f_create_dh: FnCreateDescHeap = vslot(dev, 14);
        let f_create_rs: FnCreateRootSig = vslot(dev, 16);
        let f_create_uav: FnCreateUav = vslot(dev, 19);
        let f_create_committed: FnCreateCommitted = vslot(dev, 27);
        let f_create_heap: FnCreateHeap = vslot(dev, 28);
        let f_create_placed: FnCreatePlaced = vslot(dev, 29);
        let f_create_reserved: FnCreateReserved = vslot(dev, 30);
        let f_create_qh: FnCreateQueryHeap = vslot(dev, 39);
        let f_create_csig: FnCreateCmdSig = vslot(dev, 41);
        let f_create_pso_stream: FnCreatePipelineStateStream = vslot(dev, 47);
        let f_create_cl1: FnCreateCmdList1 = vslot(dev, 51);
        let f_create_reserved1: FnCreateReserved1 = vslot(dev, 55);
        let f_get_rt_prebuild: FnGetRtPrebuildInfo = vslot(dev, 63);
        let f_create_committed2: FnCreateCommitted2 = vslot(dev, 69);
        let f_create_placed1: FnCreatePlaced1 = vslot(dev, 70);
        let f_create_committed3: FnCreateCommitted3 = vslot(dev, 76);
        let f_create_placed2: FnCreatePlaced2 = vslot(dev, 77);
        let f_create_reserved2: FnCreateReserved2 = vslot(dev, 78);

        let valid_hp = D3d12HeapProperties {
            kind: 2,
            ..Default::default()
        };
        let valid_buf = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            ..Default::default()
        };
        let valid_buf1 = D3d12ResourceDesc1 {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            ..Default::default()
        };

        let mut heap: *mut GuestComObject = ptr::null_mut();
        let heap_desc = D3d12HeapDesc {
            size_in_bytes: 65536,
            properties: valid_hp,
            alignment: 65536,
            flags: 0,
        };
        assert_eq!(
            f_create_heap(dev, &heap_desc, &IID_ID3D12_HEAP, &mut heap),
            S_OK
        );

        let mut cl: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_create_cl1(dev, 0, 0, 0, &IID_ID3D12_GRAPHICS_COMMAND_LIST, &mut cl),
            S_OK
        );
        let f_build_rt: FnClBuildRtAs = vslot(cl, 72);
        let f_dispatch_rays: FnClDispatchRays = vslot(cl, 76);

        let mut out_obj: *mut GuestComObject = ptr::null_mut();
        let mut out_void: *mut c_void = ptr::null_mut();

        for &raw in BOGUS_PTRS {
            let expected_out_hr = if raw == 0 { E_POINTER } else { E_INVALIDARG };
            assert_eq!(
                f_qi(dev, raw as *const Guid, &mut out_void),
                expected_out_hr
            );
            assert_eq!(
                f_qi(dev, &IID_IUNKNOWN, raw as *mut *mut c_void),
                expected_out_hr
            );
            assert_eq!(
                f_create_q(
                    dev,
                    raw as *const D3d12CommandQueueDesc,
                    &IID_ID3D12_COMMAND_QUEUE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_alloc(
                    dev,
                    0,
                    &IID_ID3D12_COMMAND_ALLOCATOR,
                    raw as *mut *mut GuestComObject
                ),
                expected_out_hr
            );
            assert_eq!(
                f_create_cl(
                    dev,
                    0,
                    0,
                    raw as *mut GuestComObject,
                    ptr::null_mut(),
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_cl1(
                    dev,
                    0,
                    0,
                    0,
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                    raw as *mut *mut GuestComObject
                ),
                expected_out_hr
            );
            assert_eq!(
                f_create_dh(
                    dev,
                    raw as *const D3d12DescriptorHeapDesc,
                    &IID_ID3D12_DESCRIPTOR_HEAP,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_gfx_pso(
                    dev,
                    raw as *const D3d12GraphicsPipelineStateDesc,
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            if raw != 0 {
                assert_eq!(
                    f_create_cmp_pso(
                        dev,
                        raw as *const c_void,
                        &IID_ID3D12_PIPELINE_STATE,
                        &mut out_obj
                    ),
                    E_INVALIDARG
                );
            }
            assert_eq!(
                f_create_pso_stream(
                    dev,
                    raw as *const D3d12PipelineStateStreamDesc,
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_committed(
                    dev,
                    &valid_hp,
                    0,
                    raw as *const D3d12ResourceDesc,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_committed2(
                    dev,
                    &valid_hp,
                    0,
                    raw as *const D3d12ResourceDesc1,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    &IID_ID3D12_RESOURCE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_committed2(
                    dev,
                    &valid_hp,
                    0,
                    &valid_buf1,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    &IID_ID3D12_RESOURCE,
                    raw as *mut *mut GuestComObject
                ),
                expected_out_hr
            );
            assert_eq!(
                f_create_committed3(
                    dev,
                    &valid_hp,
                    0,
                    raw as *const D3d12ResourceDesc1,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_committed3(
                    dev,
                    &valid_hp,
                    0,
                    &valid_buf1,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    raw as *mut *mut GuestComObject
                ),
                expected_out_hr
            );
            assert_eq!(
                f_create_placed(
                    dev,
                    heap,
                    0,
                    raw as *const D3d12ResourceDesc,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_placed1(
                    dev,
                    heap,
                    0,
                    raw as *const D3d12ResourceDesc1,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_placed1(
                    dev,
                    heap,
                    0,
                    &valid_buf1,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    raw as *mut *mut GuestComObject
                ),
                expected_out_hr
            );
            assert_eq!(
                f_create_placed2(
                    dev,
                    heap,
                    0,
                    raw as *const D3d12ResourceDesc1,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_placed2(
                    dev,
                    heap,
                    0,
                    &valid_buf1,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    raw as *mut *mut GuestComObject
                ),
                expected_out_hr
            );
            assert_eq!(
                f_create_reserved(
                    dev,
                    raw as *const D3d12ResourceDesc,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_reserved(
                    dev,
                    &valid_buf,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    raw as *mut *mut GuestComObject
                ),
                expected_out_hr
            );
            assert_eq!(
                f_create_reserved1(
                    dev,
                    raw as *const D3d12ResourceDesc,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    &IID_ID3D12_RESOURCE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_reserved2(
                    dev,
                    raw as *const D3d12ResourceDesc1,
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut out_obj
                ),
                E_INVALIDARG
            );
            assert_eq!(
                f_create_rs(
                    dev,
                    0,
                    raw as *const u8,
                    128,
                    &IID_ID3D12_ROOT_SIGNATURE,
                    raw as *mut *mut GuestComObject
                ),
                expected_out_hr
            );
            assert_eq!(
                f_create_qh(
                    dev,
                    &D3d12QueryHeapDesc::default(),
                    &IID_ID3D12_QUERY_HEAP,
                    raw as *mut *mut GuestComObject
                ),
                expected_out_hr
            );
            assert_eq!(
                f_create_csig(
                    dev,
                    &D3d12CommandSignatureDesc::default(),
                    ptr::null_mut(),
                    &IID_ID3D12_COMMAND_SIGNATURE,
                    raw as *mut *mut GuestComObject
                ),
                expected_out_hr
            );

            // Serialize versioned & unversioned root signatures with bogus pointers must not crash.
            let blob1 = bridge.serialize_root_signature_from_desc(raw as *const c_void, 1);
            assert!(!blob1.is_null());
            assert_eq!(f_rel(blob1), 0);
            let blob2 = bridge.serialize_versioned_root_signature_from_desc(raw as *const c_void);
            assert!(!blob2.is_null());
            assert_eq!(f_rel(blob2), 0);

            // UAV, RT prebuild, BuildRaytracingAS, DispatchRays with bogus pointers must not crash.
            f_create_uav(
                dev,
                raw as *mut GuestComObject,
                raw as *mut GuestComObject,
                raw as *const c_void,
                D3d12CpuDescriptorHandle {
                    ptr: 0xDEAD_0010_0000,
                },
            );
            f_get_rt_prebuild(dev, raw as *const c_void, raw as *mut c_void);
            f_build_rt(cl, raw as *const c_void, 0, ptr::null());
            f_dispatch_rays(cl, raw as *const c_void);
        }

        // Double-Release and post-release AddRef/QueryInterface on freed COM objects.
        assert_eq!(f_rel(cl), 0);
        assert_eq!(f_rel(cl), 0);
        assert_eq!(f_addref(cl), 0);
        assert_eq!(f_qi(cl, &IID_IUNKNOWN, &mut out_void), E_INVALIDARG);

        assert_eq!(f_rel(heap), 0);
        assert_eq!(f_rel(heap), 0);
        assert_eq!(f_rel(dev), 0);
        assert_eq!(f_rel(dev), 0);
        assert_eq!(bridge.leaked_com_object_count(), 0);
    });
}

#[test]
fn d3d12_com_hostile_descriptors_alignment_and_pso_overflow_safe() {
    run_on_1mib_stack("entry932-d3d12com-descs", || unsafe {
        let bridge = make_bridge("entry932-descs");
        let dev = bridge.create_d3d12_device();
        let f_rel: FnRelease = vslot(dev, 2);
        let f_create_gfx_pso: FnCreateGfxPso = vslot(dev, 10);
        let f_create_committed: FnCreateCommitted = vslot(dev, 27);
        let f_create_heap: FnCreateHeap = vslot(dev, 28);
        let f_create_placed: FnCreatePlaced = vslot(dev, 29);
        let f_create_reserved: FnCreateReserved = vslot(dev, 30);

        let hp = D3d12HeapProperties {
            kind: 2,
            ..Default::default()
        };
        let mut out: *mut GuestComObject = ptr::null_mut();

        // 1. CreateHeap rejects zero size, huge (>1 TiB) size, and non-power-of-two alignment.
        let bad_heaps = [
            (0u64, 65536u64, E_INVALIDARG),
            (u64::MAX, 65536u64, E_OUTOFMEMORY),
            (65536u64, 12345u64, E_INVALIDARG),
        ];
        for (sz, align, want) in bad_heaps {
            let hd = D3d12HeapDesc {
                size_in_bytes: sz,
                properties: hp,
                alignment: align,
                flags: 0,
            };
            assert_eq!(f_create_heap(dev, &hd, &IID_ID3D12_HEAP, &mut out), want);
            assert!(out.is_null());
        }

        // Create a valid 256 KiB heap for placed-resource tests.
        let mut heap: *mut GuestComObject = ptr::null_mut();
        let good_hd = D3d12HeapDesc {
            size_in_bytes: 256 * 1024,
            properties: hp,
            alignment: 65536,
            flags: 0,
        };
        assert_eq!(
            f_create_heap(dev, &good_hd, &IID_ID3D12_HEAP, &mut heap),
            S_OK
        );

        // 2. Hostile resource descriptors rejected across Committed, Placed, and Reserved.
        let hostile_descs = [
            // Invalid dimension 0 & 99
            D3d12ResourceDesc {
                dimension: 0,
                width: 256,
                height: 1,
                ..Default::default()
            },
            D3d12ResourceDesc {
                dimension: 99,
                width: 256,
                height: 1,
                ..Default::default()
            },
            // Zero width
            D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                width: 0,
                height: 1,
                ..Default::default()
            },
            // Non-power-of-two alignment
            D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                alignment: 300,
                width: 256,
                height: 1,
                ..Default::default()
            },
            // Zero height on Texture2D / Texture3D
            D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 64,
                height: 0,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ..Default::default()
            },
            D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                width: 16,
                height: 0,
                depth_or_array_size: 4,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ..Default::default()
            },
            // Huge texture dimensions / mips / array size
            D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 65536,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ..Default::default()
            },
            D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 64,
                height: 64,
                depth_or_array_size: 4096,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ..Default::default()
            },
            D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 64,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ..Default::default()
            },
            // Buffer width > 1 TiB
            D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                width: u64::MAX,
                height: 1,
                ..Default::default()
            },
        ];

        for desc in &hostile_descs {
            assert_ne!(
                f_create_committed(
                    dev,
                    &hp,
                    0,
                    desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut out
                ),
                S_OK
            );
            assert_ne!(
                f_create_placed(
                    dev,
                    heap,
                    0,
                    desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut out
                ),
                S_OK
            );
            assert_ne!(
                f_create_reserved(
                    dev,
                    desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut out
                ),
                S_OK
            );
        }

        // 3. Misaligned heap offsets rejected on CreatePlacedResource.
        let valid_buf = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 65536,
            width: 1024,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            ..Default::default()
        };
        for &bad_off in &[1u64, 17, 256, 4096, 65535, u64::MAX - 16] {
            assert_eq!(
                f_create_placed(
                    dev,
                    heap,
                    bad_off,
                    &valid_buf,
                    0,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut out
                ),
                E_INVALIDARG
            );
        }
        // Aligned offset succeeds.
        assert_eq!(
            f_create_placed(
                dev,
                heap,
                65536,
                &valid_buf,
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut out
            ),
            S_OK
        );
        assert_eq!(f_rel(out), 0);

        // 4. Graphics PSO input element aligned_byte_offset near u32::MAX must not panic in next_multiple_of(4).
        let sem = b"POSITION\0";
        let mut elem_bytes = [0u8; 32];
        elem_bytes[0..8].copy_from_slice(&(sem.as_ptr() as usize as u64).to_le_bytes());
        elem_bytes[12..16].copy_from_slice(&6u32.to_le_bytes()); // R32G32B32_FLOAT (12B)
        elem_bytes[20..24].copy_from_slice(&(u32::MAX - 1).to_le_bytes());
        let mut pso_desc: D3d12GraphicsPipelineStateDesc = mem::zeroed();
        pso_desc.input_layout = D3d12InputLayoutDesc {
            p_input_element_descs: elem_bytes.as_ptr() as usize as u64,
            num_elements: 1,
        };
        pso_desc.num_render_targets = u32::MAX;
        pso_desc.sample_desc = DxgiSampleDesc {
            count: 1,
            quality: 0,
        };
        let mut pso: *mut GuestComObject = ptr::null_mut();
        assert_eq!(
            f_create_gfx_pso(dev, &pso_desc, &IID_ID3D12_PIPELINE_STATE, &mut pso),
            S_OK
        );
        assert_eq!(f_rel(pso), 0);

        assert_eq!(f_rel(heap), 0);
        assert_eq!(f_rel(dev), 0);
        assert_eq!(bridge.leaked_com_object_count(), 0);
    });
}

#[test]
fn d3d12_com_serialized_rootsig_and_1000_case_deterministic_fuzzer_1mib_stack() {
    run_on_1mib_stack("entry932-d3d12com-fuzz-1000", || unsafe {
        let bridge = make_bridge("entry932-fuzz");
        let dev = bridge.create_d3d12_device();
        let f_rel: FnRelease = vslot(dev, 2);
        let f_create_gfx_pso: FnCreateGfxPso = vslot(dev, 10);
        let f_create_cmp_pso: FnCreateCmpPso = vslot(dev, 11);
        let f_create_rs: FnCreateRootSig = vslot(dev, 16);
        let f_create_committed: FnCreateCommitted = vslot(dev, 27);
        let f_create_heap: FnCreateHeap = vslot(dev, 28);
        let f_create_placed: FnCreatePlaced = vslot(dev, 29);
        let f_create_reserved: FnCreateReserved = vslot(dev, 30);
        let f_create_pso_stream: FnCreatePipelineStateStream = vslot(dev, 47);

        // Seed a small valid heap for placed-resource fuzzing.
        let mut base_heap: *mut GuestComObject = ptr::null_mut();
        let base_hd = D3d12HeapDesc {
            size_in_bytes: 131_072,
            properties: D3d12HeapProperties {
                kind: 2,
                ..Default::default()
            },
            alignment: 65536,
            flags: 0,
        };
        assert_eq!(
            f_create_heap(dev, &base_hd, &IID_ID3D12_HEAP, &mut base_heap),
            S_OK
        );

        let mut rng = XorShift64(0xE932_D3D1_2C0A_55AA);
        let mut created: Vec<*mut GuestComObject> = Vec::new();
        let mut blob_buf = vec![0u8; 256];
        let mut stream_buf = vec![0u8; 512];

        for case in 0..1000usize {
            match case % 8 {
                0 => {
                    // Fuzz CreateRootSignature with adversarial ALRS / DXBC / random bytes.
                    let len = rng.next_usize(blob_buf.len());
                    for b in &mut blob_buf[..len] {
                        *b = rng.next_u32() as u8;
                    }
                    if len >= 4 {
                        match case % 3 {
                            0 => blob_buf[0..4].copy_from_slice(b"ALRS"),
                            1 => blob_buf[0..4].copy_from_slice(b"DXBC"),
                            _ => {}
                        }
                    }
                    let mut rs: *mut GuestComObject = ptr::null_mut();
                    if f_create_rs(
                        dev,
                        0,
                        blob_buf.as_ptr(),
                        len,
                        &IID_ID3D12_ROOT_SIGNATURE,
                        &mut rs,
                    ) == S_OK
                    {
                        created.push(rs);
                    }
                }
                1 => {
                    // Fuzz D3D12_ROOT_SIGNATURE_DESC / VERSIONED serialization with malformed counts/ptrs.
                    let mut desc_bytes = [0u8; 40];
                    let ver = rng.next_u32() % 4;
                    desc_bytes[0..4].copy_from_slice(&ver.to_le_bytes());
                    desc_bytes[8..12].copy_from_slice(&(rng.next_u32()).to_le_bytes());
                    let bogus = BOGUS_PTRS[rng.next_usize(BOGUS_PTRS.len())] as u64;
                    desc_bytes[16..24].copy_from_slice(&bogus.to_le_bytes());
                    desc_bytes[24..28].copy_from_slice(&(rng.next_u32()).to_le_bytes());
                    desc_bytes[32..40].copy_from_slice(&bogus.to_le_bytes());
                    let blob = bridge
                        .serialize_versioned_root_signature_from_desc(desc_bytes.as_ptr().cast());
                    assert!(!blob.is_null());
                    let f_ptr: FnBlobGetPtr = vslot(blob, 3);
                    let f_sz: FnBlobGetSize = vslot(blob, 4);
                    let p = f_ptr(blob);
                    let sz = f_sz(blob);
                    assert!(!p.is_null() && sz >= 24);
                    assert_eq!(f_rel(blob), 0);
                }
                2 => {
                    // Fuzz CreateCommittedResource with hostile dimensions, alignments, and widths.
                    let hp = D3d12HeapProperties {
                        kind: rng.next_u32() % 7,
                        cpu_page_property: rng.next_u32() % 5,
                        memory_pool_preference: rng.next_u32() % 4,
                        ..Default::default()
                    };
                    let dim = rng.next_u32() % 6;
                    let width = match rng.next_u32() % 5 {
                        0 => 0,
                        1 => u64::MAX,
                        2 => 1u64 << 41,
                        3 => 65536,
                        _ => (rng.next_u64() % 4096).max(1),
                    };
                    let desc = D3d12ResourceDesc {
                        dimension: dim,
                        alignment: match rng.next_u32() % 4 {
                            0 => 0,
                            1 => 65536,
                            2 => 777,
                            _ => 4096,
                        },
                        width,
                        height: if rng.next_u32() % 3 == 0 {
                            0
                        } else {
                            (rng.next_u32() % 128).max(1)
                        },
                        depth_or_array_size: (rng.next_u32() % 4) as u16,
                        mip_levels: (rng.next_u32() % 20) as u16,
                        format: rng.next_u32() % 120,
                        sample_desc: DxgiSampleDesc {
                            count: 1,
                            quality: 0,
                        },
                        layout: rng.next_u32() % 3,
                        flags: rng.next_u32() % 8,
                    };
                    let mut res: *mut GuestComObject = ptr::null_mut();
                    if f_create_committed(
                        dev,
                        &hp,
                        0,
                        &desc,
                        0,
                        ptr::null(),
                        &IID_ID3D12_RESOURCE,
                        &mut res,
                    ) == S_OK
                    {
                        created.push(res);
                    }
                }
                3 => {
                    // Fuzz CreatePlacedResource with misaligned/overflowing offsets & bad descs.
                    let desc = D3d12ResourceDesc {
                        dimension: if rng.next_u32() % 2 == 0 {
                            D3D12_RESOURCE_DIMENSION_BUFFER
                        } else {
                            D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        },
                        alignment: if rng.next_u32() % 2 == 0 { 0 } else { 65536 },
                        width: (rng.next_u64() % 2048).max(64),
                        height: if rng.next_u32() % 4 == 0 { 0 } else { 16 },
                        depth_or_array_size: 1,
                        mip_levels: 1,
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        ..Default::default()
                    };
                    let off = match rng.next_u32() % 4 {
                        0 => 0,
                        1 => rng.next_u64() % 131_072,
                        2 => u64::MAX - (rng.next_u64() % 64),
                        _ => 65536,
                    };
                    let mut res: *mut GuestComObject = ptr::null_mut();
                    if f_create_placed(
                        dev,
                        base_heap,
                        off,
                        &desc,
                        0,
                        ptr::null(),
                        &IID_ID3D12_RESOURCE,
                        &mut res,
                    ) == S_OK
                    {
                        created.push(res);
                    }
                }
                4 => {
                    // Fuzz CreateReservedResource with hostile descriptors.
                    let desc = D3d12ResourceDesc {
                        dimension: rng.next_u32() % 6,
                        alignment: if rng.next_u32() % 3 == 0 { 123 } else { 0 },
                        width: if rng.next_u32() % 3 == 0 {
                            u64::MAX
                        } else {
                            (rng.next_u64() % 512).max(1)
                        },
                        height: rng.next_u32() % 64,
                        depth_or_array_size: 1,
                        mip_levels: (rng.next_u32() % 24) as u16,
                        format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        ..Default::default()
                    };
                    let mut res: *mut GuestComObject = ptr::null_mut();
                    if f_create_reserved(dev, &desc, 0, ptr::null(), &IID_ID3D12_RESOURCE, &mut res)
                        == S_OK
                    {
                        created.push(res);
                    }
                }
                5 => {
                    // Fuzz CreatePipelineState (subobject stream) with adversarial tags,
                    // truncated tails, and null/non-canonical/valid pointer payloads.
                    stream_buf.fill(0);
                    let mut pos = 0usize;
                    let sub_count = 1 + rng.next_usize(6);
                    for _ in 0..sub_count {
                        if pos + 8 > stream_buf.len() {
                            break;
                        }
                        let tag = rng.next_u32() % 35;
                        stream_buf[pos..pos + 4].copy_from_slice(&tag.to_le_bytes());
                        let bogus = BOGUS_PTRS[rng.next_usize(BOGUS_PTRS.len())] as u64;
                        let step = match tag {
                            0 => {
                                if pos + 16 <= stream_buf.len() {
                                    stream_buf[pos + 8..pos + 16]
                                        .copy_from_slice(&bogus.to_le_bytes());
                                }
                                16
                            }
                            1 | 2 | 5 | 6 | 19 | 24 | 25 => {
                                if pos + 24 <= stream_buf.len() {
                                    let p = if rng.next_u32() % 2 == 0 {
                                        bogus
                                    } else {
                                        blob_buf.as_ptr() as usize as u64
                                    };
                                    let l = if rng.next_u32() % 2 == 0 {
                                        rng.next_u64()
                                    } else {
                                        rng.next_usize(blob_buf.len()) as u64
                                    };
                                    stream_buf[pos + 8..pos + 16].copy_from_slice(&p.to_le_bytes());
                                    stream_buf[pos + 16..pos + 24]
                                        .copy_from_slice(&l.to_le_bytes());
                                }
                                24
                            }
                            12 => {
                                if pos + 24 <= stream_buf.len() {
                                    stream_buf[pos + 8..pos + 16]
                                        .copy_from_slice(&bogus.to_le_bytes());
                                    stream_buf[pos + 16..pos + 20]
                                        .copy_from_slice(&rng.next_u32().to_le_bytes());
                                }
                                24
                            }
                            15 => {
                                if pos + 40 <= stream_buf.len() {
                                    stream_buf[pos + 36..pos + 40]
                                        .copy_from_slice(&rng.next_u32().to_le_bytes());
                                }
                                40
                            }
                            17 => {
                                if pos + 12 <= stream_buf.len() {
                                    stream_buf[pos + 4..pos + 8]
                                        .copy_from_slice(&(rng.next_u32() % 16).to_le_bytes());
                                }
                                16
                            }
                            _ => 8,
                        };
                        pos = pos.saturating_add(step).min(stream_buf.len());
                    }
                    let sz = if rng.next_u32() % 4 == 0 {
                        // Also test truncated stream sizes.
                        rng.next_usize(pos.max(1)).max(8)
                    } else {
                        pos.max(8)
                    };
                    let sdesc = D3d12PipelineStateStreamDesc {
                        size_in_bytes: sz,
                        p_pipeline_state_subobject_stream: stream_buf.as_ptr() as usize as u64,
                    };
                    let mut pso: *mut GuestComObject = ptr::null_mut();
                    if f_create_pso_stream(dev, &sdesc, &IID_ID3D12_PIPELINE_STATE, &mut pso)
                        == S_OK
                    {
                        created.push(pso);
                    }
                }
                6 => {
                    // Fuzz CreateGraphicsPipelineState with bogus shader pointers, huge bytecode lengths, and extreme RT counts.
                    let bogus = BOGUS_PTRS[rng.next_usize(BOGUS_PTRS.len())] as u64;
                    let mut desc: D3d12GraphicsPipelineStateDesc = mem::zeroed();
                    desc.p_root_signature = bogus as *const GuestComObject;
                    desc.vs = D3d12ShaderBytecode {
                        p_shader_bytecode: bogus,
                        bytecode_length: rng.next_u64(),
                    };
                    desc.ps = D3d12ShaderBytecode {
                        p_shader_bytecode: bogus,
                        bytecode_length: rng.next_u64(),
                    };
                    desc.num_render_targets = rng.next_u32();
                    desc.sample_desc = DxgiSampleDesc {
                        count: rng.next_u32() % 16,
                        quality: 0,
                    };
                    let mut pso: *mut GuestComObject = ptr::null_mut();
                    if f_create_gfx_pso(dev, &desc, &IID_ID3D12_PIPELINE_STATE, &mut pso) == S_OK {
                        created.push(pso);
                    }
                }
                _ => {
                    // Fuzz CreateComputePipelineState with bogus descriptor / shader bytecode.
                    let mut raw_cmp = [0u8; 56];
                    let bogus = BOGUS_PTRS[rng.next_usize(BOGUS_PTRS.len())] as u64;
                    raw_cmp[0..8].copy_from_slice(&bogus.to_le_bytes());
                    raw_cmp[8..16].copy_from_slice(&bogus.to_le_bytes());
                    raw_cmp[16..24].copy_from_slice(&rng.next_u64().to_le_bytes());
                    let mut pso: *mut GuestComObject = ptr::null_mut();
                    if f_create_cmp_pso(
                        dev,
                        raw_cmp.as_ptr().cast(),
                        &IID_ID3D12_PIPELINE_STATE,
                        &mut pso,
                    ) == S_OK
                    {
                        created.push(pso);
                    }
                }
            }

            // Periodically drain and double-Release to keep memory bounded and stress UAF guards.
            if created.len() >= 32 {
                for obj in created.drain(..) {
                    assert_eq!(f_rel(obj), 0);
                    assert_eq!(f_rel(obj), 0);
                }
            }
        }

        for obj in created.drain(..) {
            assert_eq!(f_rel(obj), 0);
            assert_eq!(f_rel(obj), 0);
        }
        assert_eq!(f_rel(base_heap), 0);
        assert_eq!(f_rel(dev), 0);
        assert_eq!(bridge.leaked_com_object_count(), 0);
    });
}
