//! Entry #945 M13/M15 deep hardening & 1 MiB stack fuzzing suite for `al-hle`:
//! DXGI COM vtable methods, Winsock offline sandbox, NTDLL/kernel32 synchronization,
//! and XInput/DInput/evdev input normalization.
//!
//! Executes >= 1,200 deterministic malformed and adversarial cases on an explicit 1 MiB
//! worker thread stack (with `RUST_MIN_STACK` unset in WSL/CI) with zero panics, zero
//! stack overflows, and zero external network or host side effects.

use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
use al_hle::d3d12_com::{
    D3D12ComBridge, DxgiAdapterDesc1, DxgiQueryVideoMemoryInfo, DxgiSampleDesc, DxgiSwapChainDesc1,
    GuestComObject, Guid, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    E_INVALIDARG, E_POINTER, IID_IDXGI_ADAPTER1, IID_IDXGI_SWAP_CHAIN, S_OK,
};
use al_hle::evdev::{EvdevGamepadState, LINUX_INPUT_EVENT_BYTES};
use al_hle::evdev_map::{AxisRange, EvdevCalibration};
use al_hle::input::{
    normalize_thumbstick_circular, normalize_trigger, InputRuntime, XInputGamepad,
};
use al_hle::runtime::SimulatedRhiDevice;
use al_hle::threading::{
    ThreadingRuntime, CREATE_WAITABLE_TIMER_MANUAL_RESET, INIT_ONCE_ASYNC, INIT_ONCE_CHECK_ONLY,
    INIT_ONCE_INIT_FAILED, WAIT_FAILED,
};
use al_hle::winsock_sandbox::{
    parse_sockaddr_un_path, write_sockaddr_un_path, SandboxSockAddr, WinsockSandbox, AF_INET,
    AF_INET6, AF_UNIX, AF_UNSPEC, FIONBIO, FIONREAD, INVALID_SOCKET, IPPROTO_TCP, IPPROTO_UDP,
    POLLIN, POLLOUT, SOCKET_ERROR, SOCK_DGRAM, SOCK_STREAM, WINSOCK_VERSION_2_2, WSAEHOSTUNREACH,
};
use al_rhi::GraphicsDevice;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::Duration;

const ONE_MIB: usize = 1024 * 1024;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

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

    fn next_usize(&mut self, max_exclusive: usize) -> usize {
        if max_exclusive == 0 {
            return 0;
        }
        (self.next_u64() as usize) % max_exclusive
    }

    fn next_bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        let mut out = vec![0u8; len];
        for chunk in out.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        out
    }

    fn next_edge_u32(&mut self) -> u32 {
        match self.next_u32() % 10 {
            0 => 0,
            1 => 1,
            2 => 2,
            3 => 16,
            4 => 64,
            5 => 128,
            6 => 65536,
            7 => u32::MAX - 1,
            8 => u32::MAX,
            _ => self.next_u32(),
        }
    }
}

fn make_recorder() -> FlightRecorder {
    FlightRecorder::new(ProvenanceMetadata::new(
        "entry945-hle-fuzz",
        "test",
        "entry945",
        HostCpuFeatures::default(),
        false,
        RunKind::SyntheticUnitHarness,
    ))
}

fn run_on_1mib_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .name(name.to_owned())
        .stack_size(ONE_MIB)
        .spawn(f)
        .expect("spawn 1 MiB stack worker");
    handle
        .join()
        .expect("1 MiB stack worker completed without panic or stack overflow");
}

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
type AbiFnRelease = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnRelease = unsafe extern "system" fn(*mut GuestComObject) -> u32;

#[cfg(target_arch = "x86_64")]
type AbiFnEnumAdapters1 =
    unsafe extern "win64" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnEnumAdapters1 =
    unsafe extern "system" fn(*mut GuestComObject, u32, *mut *mut GuestComObject) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnCheckFeatureSupport =
    unsafe extern "win64" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCheckFeatureSupport =
    unsafe extern "system" fn(*mut GuestComObject, u32, *mut c_void, u32) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnEnumByGpuPref = unsafe extern "win64" fn(
    *mut GuestComObject,
    u32,
    u32,
    *const Guid,
    *mut *mut GuestComObject,
) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnEnumByGpuPref = unsafe extern "system" fn(
    *mut GuestComObject,
    u32,
    u32,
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
type AbiFnSetVramRes = unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u64) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnSetVramRes = unsafe extern "system" fn(*mut GuestComObject, u32, u32, u64) -> i32;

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
type AbiFnResizeBuffers =
    unsafe extern "win64" fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnResizeBuffers =
    unsafe extern "system" fn(*mut GuestComObject, u32, u32, u32, u32, u32) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnCheckColorSpace = unsafe extern "win64" fn(*mut GuestComObject, u32, *mut u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnCheckColorSpace = unsafe extern "system" fn(*mut GuestComObject, u32, *mut u32) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnSetColorSpace1 = unsafe extern "win64" fn(*mut GuestComObject, u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnSetColorSpace1 = unsafe extern "system" fn(*mut GuestComObject, u32) -> i32;

#[cfg(target_arch = "x86_64")]
type AbiFnSetHdrMeta =
    unsafe extern "win64" fn(*mut GuestComObject, u32, u32, *const c_void) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type AbiFnSetHdrMeta =
    unsafe extern "system" fn(*mut GuestComObject, u32, u32, *const c_void) -> i32;

#[test]
fn entry945_hle_fiber_table_cap_prevents_unbounded_growth() {
    let recorder = make_recorder();
    let rt = ThreadingRuntime::new(Arc::new(AtomicU64::new(0x1000)));
    let mut created = Vec::new();
    for i in 0..4110u64 {
        let fid = rt.create_fiber_ex(4096, 65536, 0, 0x1400_0000 + i, i, &recorder);
        if fid != 0 {
            created.push(fid);
        }
    }
    assert_eq!(created.len(), 4096);
    // Deleting one fiber frees a slot immediately.
    assert!(rt.delete_fiber(created[0], &recorder));
    let reused = rt.create_fiber_ex(4096, 65536, 0, 0x1400_9999, 99, &recorder);
    assert_ne!(reused, 0);
    for fid in created.into_iter().skip(1) {
        let _ = rt.delete_fiber(fid, &recorder);
    }
    let _ = rt.delete_fiber(reused, &recorder);
}

#[test]
fn entry945_hle_fuzz_1200_dxgi_winsock_sync_input_1mib_stack() {
    run_on_1mib_stack("entry945-hle-fuzz", || {
        let mut rng = SplitMix64::new(0x0945_484C_4501_C0DE);
        let recorder = make_recorder();
        let mut total_cases = 0usize;

        // 1) 300 DXGI COM factory/adapter/swapchain adversarial cases (CPU-only, no Vulkan device).
        let sim = SimulatedRhiDevice::vulkan_baseline(
            "AnotherLayer Simulated Adapter",
            8 * 1024 * 1024 * 1024,
        );
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().expect("simulated budget"),
            None,
            None,
            recorder.clone(),
        )
        .expect("create CPU-only D3D12ComBridge");
        let factory = bridge.create_dxgi_factory4();
        assert!(!factory.is_null());

        unsafe {
            let release_fn: AbiFnRelease = vslot(factory, 2);
            let enum_adapters1: AbiFnEnumAdapters1 = vslot(factory, 12);
            let create_sc_hwnd: AbiFnCreateScHwnd = vslot(factory, 15);
            let check_feat: AbiFnCheckFeatureSupport = vslot(factory, 28);
            let enum_gpu_pref: AbiFnEnumByGpuPref = vslot(factory, 29);

            // Null-pointer safety checks.
            assert_eq!(enum_adapters1(factory, 0, ptr::null_mut()), E_POINTER);
            assert_eq!(check_feat(factory, 0, ptr::null_mut(), 4), E_POINTER);
            assert_eq!(
                enum_gpu_pref(factory, 0, 0, ptr::null(), ptr::null_mut()),
                E_POINTER
            );

            let mut adapter: *mut GuestComObject = ptr::null_mut();
            assert_eq!(enum_adapters1(factory, 0, &mut adapter), S_OK);
            assert!(!adapter.is_null());
            let get_desc1: AbiFnGetDesc1 = vslot(adapter, 10);
            let query_vram: AbiFnQueryVram = vslot(adapter, 14);
            let set_vram_res: AbiFnSetVramRes = vslot(adapter, 15);

            // Create one valid swapchain for ResizeBuffers/GetBuffer/ColorSpace/HDR fuzzing.
            let valid_desc = DxgiSwapChainDesc1 {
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
                create_sc_hwnd(
                    factory,
                    ptr::null_mut(),
                    0x1001,
                    &valid_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut sc
                ),
                S_OK
            );
            assert!(!sc.is_null());
            let get_buffer: AbiFnGetBuffer = vslot(sc, 9);
            let resize_buffers: AbiFnResizeBuffers = vslot(sc, 13);
            let check_cs: AbiFnCheckColorSpace = vslot(sc, 37);
            let set_cs1: AbiFnSetColorSpace1 = vslot(sc, 38);
            let set_hdr: AbiFnSetHdrMeta = vslot(sc, 40);

            for i in 0..300usize {
                let mut desc_out: DxgiAdapterDesc1 = std::mem::zeroed();
                let _ = get_desc1(adapter, &mut desc_out);

                let mut vram_info: DxgiQueryVideoMemoryInfo = std::mem::zeroed();
                let node = rng.next_edge_u32();
                let seg = if i % 2 == 0 {
                    DXGI_MEMORY_SEGMENT_GROUP_LOCAL
                } else {
                    rng.next_edge_u32()
                };
                let _ = query_vram(adapter, node, seg, &mut vram_info);
                let _ = set_vram_res(adapter, node, seg, rng.next_u64());

                let mut feat_buf = [0u8; 8];
                let feat_sz = rng.next_u32() % 9;
                let _ = check_feat(
                    factory,
                    rng.next_edge_u32(),
                    feat_buf.as_mut_ptr().cast(),
                    feat_sz,
                );

                let mut out_ad: *mut GuestComObject = ptr::null_mut();
                let hr_pref = enum_gpu_pref(
                    factory,
                    rng.next_edge_u32(),
                    rng.next_edge_u32(),
                    &IID_IDXGI_ADAPTER1,
                    &mut out_ad,
                );
                if hr_pref == S_OK && !out_ad.is_null() {
                    let r: AbiFnRelease = vslot(out_ad, 2);
                    r(out_ad);
                }

                // Adversarial swapchain creation with extreme dimensions/formats/buffer counts.
                let bad_desc = DxgiSwapChainDesc1 {
                    width: if i % 3 == 0 {
                        u32::MAX
                    } else {
                        rng.next_edge_u32()
                    },
                    height: rng.next_edge_u32(),
                    format: rng.next_edge_u32(),
                    stereo: (rng.next_u32() & 1) as i32,
                    sample_desc: DxgiSampleDesc {
                        count: rng.next_edge_u32(),
                        quality: rng.next_edge_u32(),
                    },
                    buffer_usage: rng.next_u32(),
                    buffer_count: if i % 2 == 0 { 99 } else { rng.next_edge_u32() },
                    scaling: rng.next_u32(),
                    swap_effect: rng.next_u32(),
                    alpha_mode: rng.next_u32(),
                    flags: rng.next_u32(),
                };
                let mut tmp_sc: *mut GuestComObject = ptr::null_mut();
                let hr_sc = create_sc_hwnd(
                    factory,
                    ptr::null_mut(),
                    rng.next_u64(),
                    &bad_desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut tmp_sc,
                );
                if hr_sc == S_OK && !tmp_sc.is_null() {
                    let r: AbiFnRelease = vslot(tmp_sc, 2);
                    r(tmp_sc);
                }

                // ResizeBuffers, GetBuffer, ColorSpace, HDR metadata edge cases.
                let _ = resize_buffers(
                    sc,
                    rng.next_edge_u32(),
                    rng.next_edge_u32(),
                    rng.next_edge_u32(),
                    rng.next_edge_u32(),
                    rng.next_u32(),
                );
                let mut surf: *mut GuestComObject = ptr::null_mut();
                let hr_buf = get_buffer(sc, rng.next_edge_u32(), &IID_IDXGI_SWAP_CHAIN, &mut surf);
                if hr_buf == S_OK && !surf.is_null() {
                    let r: AbiFnRelease = vslot(surf, 2);
                    r(surf);
                }
                let mut cs_flags = 0u32;
                let _ = check_cs(sc, rng.next_edge_u32(), &mut cs_flags);
                let _ = set_cs1(sc, rng.next_edge_u32());
                let hdr_bytes = rng.next_bytes(64);
                let hdr_ptr = if hdr_bytes.is_empty() {
                    ptr::null()
                } else {
                    hdr_bytes.as_ptr().cast()
                };
                let _ = set_hdr(sc, rng.next_edge_u32(), hdr_bytes.len() as u32, hdr_ptr);
                assert_eq!(set_hdr(ptr::null_mut(), 0, 0, ptr::null()), E_INVALIDARG);
                total_cases += 1;
            }

            let sc_rel: AbiFnRelease = vslot(sc, 2);
            sc_rel(sc);
            let ad_rel: AbiFnRelease = vslot(adapter, 2);
            ad_rel(adapter);
            release_fn(factory);
        }

        // 2) 300 Winsock offline sandbox adversarial cases.
        let ws = WinsockSandbox::new();
        assert!(ws.wsa_startup(WINSOCK_VERSION_2_2, &recorder).is_ok());
        for i in 0..300usize {
            let raw = rng.next_bytes(128);
            let _ = SandboxSockAddr::from_sockaddr_bytes(&raw);
            let _ = parse_sockaddr_un_path(&raw);
            let mut un_out = vec![0u8; rng.next_usize(120)];
            let path_str = String::from_utf8_lossy(&raw);
            let _ = write_sockaddr_un_path(&mut un_out, &path_str);

            let af = match i % 5 {
                0 => AF_INET,
                1 => AF_INET6,
                2 => AF_UNIX,
                3 => AF_UNSPEC,
                _ => rng.next_i32(),
            };
            let stype = match i % 3 {
                0 => SOCK_STREAM,
                1 => SOCK_DGRAM,
                _ => rng.next_i32(),
            };
            let proto = match i % 4 {
                0 => 0,
                1 => IPPROTO_TCP,
                2 => IPPROTO_UDP,
                _ => rng.next_i32(),
            };
            let sock = ws.socket(af, stype, proto, &recorder);
            if sock != INVALID_SOCKET {
                let _ = ws.ioctlsocket(sock, FIONBIO, 1, &recorder);
                let _ = ws.ioctlsocket(sock, FIONREAD, 0, &recorder);
                if af == AF_UNIX {
                    let _ = ws.bind_unix_path(sock, &path_str, &recorder);
                    let _ = ws.listen(sock, 4, &recorder);
                    let _ = ws.connect_unix_path(sock, &path_str, &recorder);
                } else {
                    let addr = if af == AF_INET6 {
                        SandboxSockAddr::ipv6([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], 0)
                    } else {
                        SandboxSockAddr::ipv4([127, 0, 0, 1], 0)
                    };
                    let _ = ws.bind(sock, addr, &recorder);
                    if stype == SOCK_STREAM {
                        let _ = ws.listen(sock, 4, &recorder);
                        let _ = ws.accept(sock, &recorder);
                    } else {
                        let _ = ws.sendto(sock, &raw, addr, &recorder);
                        let _ = ws.recvfrom(sock, rng.next_usize(256), &recorder);
                    }
                    // External IP must always be rejected by the offline jail.
                    let ext = if af == AF_INET6 {
                        SandboxSockAddr::ipv6(
                            [
                                0x20, 0x01, 0x48, 0x60, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x88, 0x88,
                            ],
                            443,
                        )
                    } else {
                        SandboxSockAddr::ipv4([8, 8, 8, 8], 443)
                    };
                    assert_eq!(ws.connect(sock, ext, &recorder), SOCKET_ERROR);
                    if stype != SOCK_STREAM {
                        assert_eq!(ws.get_last_error(), WSAEHOSTUNREACH);
                    }
                }
                let _ = ws.send(sock, &raw, &recorder);
                let _ = ws.recv(sock, rng.next_usize(128), &recorder);
                let _ = ws.set_sock_opt(sock, rng.next_i32(), rng.next_i32(), &raw, &recorder);
                let _ = ws.get_sock_opt(sock, rng.next_i32(), rng.next_i32(), &recorder);
                let mut poll_fds = [(sock, POLLIN | POLLOUT, 0i16), (INVALID_SOCKET, POLLIN, 0)];
                let _ = ws.poll(&mut poll_fds, 0, &recorder);
                let _ = ws.select(&[sock], &[sock], &[sock], Some(Duration::ZERO), &recorder);
                let _ = ws.shutdown(sock, rng.next_i32() % 4, &recorder);
                let _ = ws.closesocket(sock, &recorder);
            }
            let _ = ws.getaddrinfo(
                Some(&path_str),
                if i % 2 == 0 {
                    Some("8080")
                } else {
                    Some("bad\0svc")
                },
                af,
                stype,
                &recorder,
            );
            total_cases += 1;
        }
        assert_eq!(ws.wsa_cleanup(&recorder), 0);

        // 3) 300 NTDLL / kernel32 sync primitive adversarial cases.
        let thr = ThreadingRuntime::new(Arc::new(AtomicU64::new(0x10_000)));
        for i in 0..300usize {
            let ev = thr.create_event((i & 1) == 0, (i & 2) == 0, &recorder);
            if ev != 0 {
                let _ = thr.set_event(ev, &recorder);
                let _ = thr.wait_for_single_object(ev, 0, &recorder);
                let _ = thr.reset_event(ev, &recorder);
                // Duplicate handle in wait_all must fail cleanly.
                assert_eq!(
                    thr.wait_for_multiple_objects(&[ev, ev], true, 0, &recorder),
                    WAIT_FAILED
                );
                let _ = thr.close_handle(ev, &recorder);
            }
            // Empty or oversized wait handle lists must return WAIT_FAILED.
            assert_eq!(
                thr.wait_for_multiple_objects(&[], false, 0, &recorder),
                WAIT_FAILED
            );
            let sem_init = rng.next_i32() % 8 - 2;
            let sem_max = rng.next_i32() % 8 - 2;
            if let Ok(sem) = thr.create_semaphore(sem_init, sem_max, &recorder) {
                let _ = thr.release_semaphore(sem, rng.next_i32(), &recorder);
                let _ = thr.wait_for_single_object(sem, 0, &recorder);
                let _ = thr.close_handle(sem, &recorder);
            }
            let (mtx, _) = thr.create_mutex((i & 1) == 0, Some("fuzz_mtx"), &recorder);
            if mtx != 0 {
                let _ = thr.release_mutex(mtx, &recorder);
                let _ = thr.release_mutex(mtx, &recorder);
                let _ = thr.close_handle(mtx, &recorder);
            }
            let tmr = thr.create_waitable_timer_ex(
                if (i & 1) == 0 {
                    CREATE_WAITABLE_TIMER_MANUAL_RESET
                } else {
                    0
                },
                &recorder,
            );
            if tmr != 0 {
                let due = match i % 5 {
                    0 => 0i64,
                    1 => i64::MIN,
                    2 => i64::MAX,
                    3 => -10_000,
                    _ => rng.next_u64() as i64,
                };
                let period = if i % 4 == 0 { -5 } else { 0 };
                let _ = thr.set_waitable_timer(tmr, due, period, &recorder);
                let _ = thr.cancel_waitable_timer(tmr, &recorder);
                let _ = thr.close_handle(tmr, &recorder);
            }
            // SRW lock, InitOnce, WaitOnAddress, TLS/FLS, Fiber edge cases.
            let addr = 0x7000_0000u64 + ((i as u64 % 16) * 8);
            thr.initialize_srw_lock(addr, &recorder);
            if thr.try_acquire_srw_lock_exclusive(addr, &recorder) {
                thr.release_srw_lock_exclusive(addr, &recorder);
            }
            if thr.try_acquire_srw_lock_shared(addr, &recorder) {
                thr.release_srw_lock_shared(addr, &recorder);
            }
            let io_flags = match i % 4 {
                0 => 0,
                1 => INIT_ONCE_CHECK_ONLY,
                2 => INIT_ONCE_ASYNC,
                _ => INIT_ONCE_CHECK_ONLY | INIT_ONCE_ASYNC,
            };
            let _ = thr.init_once_begin_initialize(addr + 0x1000, io_flags, &recorder);
            let _ = thr.init_once_complete(
                addr + 0x1000,
                if i % 3 == 0 { INIT_ONCE_INIT_FAILED } else { 0 },
                i as u64,
                &recorder,
            );
            let cmp_len = rng.next_usize(10);
            let cmp_bytes = vec![0xABu8; cmp_len];
            let _ = thr.wait_on_address_with_reader(
                addr + 0x2000,
                &cmp_bytes,
                0,
                |_, dst| {
                    dst.fill(0xCD);
                    true
                },
                &recorder,
            );
            thr.wake_by_address_single(addr + 0x2000, &recorder);
            thr.wake_by_address_all(addr + 0x2000, &recorder);
            // Reserved FLS slot 0 must always be rejected.
            assert!(!thr.fls_free(0, &recorder));
            total_cases += 1;
        }

        // 4) 300 XInput / DInput / Evdev input normalization & slot state adversarial cases.
        let input = InputRuntime::new();
        for i in 0..300usize {
            let rx = rng.next_u32() as i16;
            let ry = rng.next_u32() as i16;
            let dz = rng.next_u32() as i16;
            let stick = normalize_thumbstick_circular(rx, ry, dz);
            assert!(
                stick.x.is_finite()
                    && stick.y.is_finite()
                    && stick.magnitude.is_finite()
                    && (0.0..=1.0).contains(&stick.magnitude)
            );
            let trig = normalize_trigger(
                (rng.next_u32() & 0xFF) as u8,
                ((rng.next_u32() >> 8) & 0xFF) as u8,
            );
            assert!(trig.is_finite() && (0.0..=1.0).contains(&trig));

            let slot = if i % 3 == 0 {
                rng.next_edge_u32()
            } else {
                (i as u32) % 4
            };
            let _ = input.set_connected(slot, (i & 1) == 0);
            let pad = XInputGamepad {
                buttons: (rng.next_u32() & 0xFFFF) as u16,
                left_trigger: (rng.next_u32() & 0xFF) as u8,
                right_trigger: ((rng.next_u32() >> 8) & 0xFF) as u8,
                thumb_lx: rx,
                thumb_ly: ry,
                thumb_rx: rng.next_u32() as i16,
                thumb_ry: rng.next_u32() as i16,
            };
            let _ = input.push_input(slot, pad);
            let _ = input.xinput_get_state(slot, &recorder);
            let _ =
                input.xinput_set_state(slot, rng.next_edge_u32(), rng.next_edge_u32(), &recorder);
            let _ = input.current_vibration(slot);

            let range = AxisRange {
                min: rng.next_i32(),
                max: rng.next_i32(),
            };
            let _ = range.map_stick(rng.next_i32(), (i & 1) == 0);
            let _ = range.map_trigger(rng.next_i32());

            let cal = EvdevCalibration::default();
            let ev_state = EvdevGamepadState {
                left_x: rng.next_i32(),
                left_y: rng.next_i32(),
                right_x: rng.next_i32(),
                right_y: rng.next_i32(),
                left_trigger: rng.next_i32(),
                right_trigger: rng.next_i32(),
                ..EvdevGamepadState::default()
            };
            let _ = cal.map(&ev_state);
            let _ = LINUX_INPUT_EVENT_BYTES;
            total_cases += 1;
        }

        assert!(
            total_cases >= 1200,
            "expected >= 1200 fuzz cases, ran {total_cases}"
        );
    });
}
