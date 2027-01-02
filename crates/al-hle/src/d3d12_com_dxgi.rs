//! DXGI 1.4+ COM VTable callbacks (IDXGIFactory4..7, IDXGIAdapter1..4,
//! IDXGIOutput..6, IDXGISwapChain..4) and reference PNG capture helpers.
//! Split out of `d3d12_com.rs` for modularity (Entry #766).

use super::*;

const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;
const DXGI_MAX_SWAP_CHAIN_BUFFERS: u32 = 16;
const MAX_DXGI_SWAPCHAINS: usize = 64;
const MAX_WINDOW_ASSOCIATIONS: usize = 256;
const MAX_BUDGET_NOTIFICATIONS: usize = 256;
const MAX_REF_PNG_FINGERPRINT_BYTES: u64 = 64 * 1024 * 1024;

// ---- IDXGIFactory4 ----

pub(super) fn active_adapter_luid(obj: &GuestComObject) -> [u8; 8] {
    let vk_luid = obj
        .bridge
        .vk_exec
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .map(|exec| exec.0.vulkan_device().adapter_info().adapter_luid);
    let raw = vk_luid.unwrap_or(obj.bridge.caps.adapter_luid);
    if raw == [0u8; 8] && obj.bridge.caps.adapter_luid != [0u8; 8] {
        obj.bridge.caps.adapter_luid
    } else {
        raw
    }
}

pub(super) unsafe fn dxgi_factory_enum_adapters_named(
    this: *mut GuestComObject,
    adapter_idx: u32,
    pp_adapter: *mut *mut GuestComObject,
    symbol_name: &'static str,
) -> i32 {
    if !is_valid_mut_ptr(pp_adapter) {
        return if pp_adapter.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_adapter = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    obj.bridge
        .recorder
        .record_hle_call("dxgi.dll", symbol_name, HleCallDisposition::Handled);
    if adapter_idx > 0 {
        return DXGI_ERROR_NOT_FOUND;
    }
    *pp_adapter = obj.bridge.alloc_com(ComObjectKind::DxgiAdapter3, 1);
    S_OK
}

pub(super) unsafe fn dxgi_factory_enum_adapters_impl(
    this: *mut GuestComObject,
    adapter_idx: u32,
    pp_adapter: *mut *mut GuestComObject,
) -> i32 {
    dxgi_factory_enum_adapters_named(this, adapter_idx, pp_adapter, "IDXGIFactory::EnumAdapters")
}

pub(super) unsafe fn dxgi_factory_enum_adapters1_impl(
    this: *mut GuestComObject,
    adapter_idx: u32,
    pp_adapter: *mut *mut GuestComObject,
) -> i32 {
    dxgi_factory_enum_adapters_named(
        this,
        adapter_idx,
        pp_adapter,
        "IDXGIFactory4::EnumAdapters1",
    )
}

pub(super) unsafe fn dxgi_factory_enum_adapter_by_luid_impl(
    this: *mut GuestComObject,
    luid: DxgiLuid,
    riid: *const Guid,
    ppv_adapter: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(ppv_adapter) || !is_valid_ptr(riid) {
        return if ppv_adapter.is_null() || riid.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *ppv_adapter = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIFactory4::EnumAdapterByLuid",
        HleCallDisposition::Handled,
    );
    let expected = active_adapter_luid(obj);
    let exp_lo = u32::from_le_bytes(expected[0..4].try_into().unwrap());
    let exp_hi = i32::from_le_bytes(expected[4..8].try_into().unwrap());
    if luid.low_part != exp_lo || luid.high_part != exp_hi {
        return DXGI_ERROR_NOT_FOUND;
    }
    let iid = ptr::read_unaligned(riid);
    if !supports_iid(ComObjectKind::DxgiAdapter3, &iid) {
        return E_NOINTERFACE;
    }
    *ppv_adapter = obj.bridge.alloc_com(ComObjectKind::DxgiAdapter3, 1);
    S_OK
}

pub(super) unsafe fn dxgi_factory_enum_warp_adapter_impl(
    this: *mut GuestComObject,
    riid: *const Guid,
    ppv_adapter: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(ppv_adapter) || !is_valid_ptr(riid) {
        return if ppv_adapter.is_null() || riid.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *ppv_adapter = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let iid = ptr::read_unaligned(riid);
    if !supports_iid(ComObjectKind::DxgiAdapter3, &iid) {
        return E_NOINTERFACE;
    }
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIFactory4::EnumWarpAdapter",
        HleCallDisposition::Handled,
    );
    // Adapter id 2 marks the WARP/software view so GetDesc1/2/3 sets DXGI_ADAPTER_FLAG_SOFTWARE.
    *ppv_adapter = obj.bridge.alloc_com(ComObjectKind::DxgiAdapter3, 2);
    S_OK
}

pub(super) struct DxgiSwapChainCreateSpec {
    pub(super) hwnd: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: u32,
    pub(super) buffer_count: u32,
    pub(super) fullscreen: bool,
    pub(super) flags: u32,
    pub(super) d3d11_device: Option<Weak<crate::d3d11_com::D3d11DeviceState>>,
}

pub(super) unsafe fn create_swapchain_common(
    factory: &GuestComObject,
    spec: DxgiSwapChainCreateSpec,
    pp_swapchain: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_swapchain) {
        return if pp_swapchain.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_swapchain, ptr::null_mut());
    let DxgiSwapChainCreateSpec {
        hwnd,
        width,
        height,
        format,
        buffer_count,
        fullscreen,
        flags,
        d3d11_device,
    } = spec;
    if width > MAX_SWAPCHAIN_DIM
        || height > MAX_SWAPCHAIN_DIM
        || format > MAX_DXGI_FORMAT
        || buffer_count > DXGI_MAX_SWAP_CHAIN_BUFFERS
    {
        return E_INVALIDARG;
    }
    let w = width.max(64);
    let h = height.max(64);
    let fmt = if format == 0 {
        DXGI_FORMAT_R8G8B8A8_UNORM
    } else {
        format
    };
    let count = buffer_count.clamp(2, 4);

    let prefer_managed = factory
        .bridge
        .prefer_managed_window
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let is_managed_os_window = prefer_managed.is_some();
    let target = match prefer_managed {
        Some((title, force_headless)) => SwapchainSurfaceTarget::ManagedOsOrHeadless {
            title,
            force_headless,
        },
        None => SwapchainSurfaceTarget::ExternalWin32Hwnd(hwnd),
    };

    let (eff_w, eff_h) = if !is_managed_os_window {
        query_external_hwnd_client_extent(hwnd)
            .filter(|&(cw, ch)| cw > 0 && ch > 0)
            .unwrap_or((w, h))
    } else {
        (w, h)
    };

    let mut st = factory
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if st.swapchains.len() >= MAX_DXGI_SWAPCHAINS {
        return E_OUTOFMEMORY;
    }
    let sc_id = st.next_id;
    st.next_id += 1;
    let mut bb_ids = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let rid = st.next_id;
        st.next_id += 1;
        let bb_desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 65536,
            width: u64::from(eff_w),
            height: eff_h,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: fmt,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 0,
            flags: 1,
        };
        let gpu_va = st.alloc_gpu_va(resource_backing_len(&bb_desc) as u64);
        st.resources.insert(
            rid,
            ResourceEntry {
                desc: bb_desc,
                current_state: D3D12_RESOURCE_STATE_PRESENT,
                heap_kind: 1,
                host_upload_capable: false,
                dirty_from_cpu: false,
                mapped_cpu_write_count: 0,
                gpu_va,
                cpu_backing: None,
                placed_heap: None,
                vram_charged_bytes: 0,
                is_swapchain_backbuffer: true,
                resident: true,
                residency_count: 1,
                residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
                is_reserved: false,
            },
        );
        bb_ids.push(rid);
    }
    st.swapchains.insert(
        sc_id,
        SwapChainEntry {
            width: eff_w,
            height: eff_h,
            format: fmt,
            buffer_count: count,
            current_backbuffer: 0,
            backbuffer_resource_ids: bb_ids.clone(),
            hwnd,
            is_managed_os_window,
            minimized: false,
            fullscreen,
            flags,
            present_count: 0,
            waitable_event: None,
            color_space: DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
            hdr_metadata_type: DXGI_HDR_METADATA_TYPE_NONE,
            hdr_metadata: Vec::new(),
            bg_color: [0.0, 0.0, 0.0, 1.0],
            matrix_transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            d3d11_device,
            vk_prefer_srgb: dxgi_format_is_srgb(fmt),
        },
    );
    drop(st);

    let live_metrics = {
        let mut vk_guard = factory
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_mut() {
            match exec.0.create_swapchain_with_srgb(
                sc_id,
                &LiveSwapchainConfig {
                    target,
                    width: eff_w,
                    height: eff_h,
                    buffer_count: count,
                    preferred_present_mode: PresentMode::Mailbox,
                },
                dxgi_format_is_srgb(fmt),
            ) {
                Ok(m) => Some(m),
                Err(err) => {
                    factory.bridge.recorder.record_runtime_error(
                        false,
                        "hle::d3d12_com",
                        &format!("LiveVkSwapchain create failed: {err}"),
                    );
                    None
                }
            }
        } else {
            None
        }
    };
    if let Some(m) = live_metrics {
        let mut st = factory
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bb_ids = if let Some(sc) = st.swapchains.get_mut(&sc_id) {
            if m.width > 0 && m.height > 0 {
                sc.width = m.width;
                sc.height = m.height;
                sc.backbuffer_resource_ids.clone()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        for rid in bb_ids {
            if let Some(res) = st.resources.get_mut(&rid) {
                res.desc.width = u64::from(m.width);
                res.desc.height = m.height;
            }
        }
        drop(st);
        *factory
            .bridge
            .last_swapchain_metrics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(m);
    }

    factory.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIFactory4::CreateSwapChain",
        HleCallDisposition::Handled,
    );
    ptr::write_unaligned(
        pp_swapchain,
        factory
            .bridge
            .alloc_com(ComObjectKind::DxgiSwapChain3, sc_id),
    );
    S_OK
}

pub(super) unsafe fn dxgi_factory_create_swapchain_impl(
    this: *mut GuestComObject,
    p_device: *mut GuestComObject,
    p_desc: *const DxgiSwapChainDesc,
    pp_swapchain: *mut *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        if is_valid_mut_ptr(pp_swapchain) {
            *pp_swapchain = ptr::null_mut();
        }
        return E_INVALIDARG;
    }
    let desc = ptr::read_unaligned(p_desc);
    let d3d11_device = crate::d3d11_com::weak_state_from_com_ptr(p_device.cast());
    create_swapchain_common(
        obj,
        DxgiSwapChainCreateSpec {
            hwnd: desc.output_window,
            width: desc.buffer_desc.width,
            height: desc.buffer_desc.height,
            format: desc.buffer_desc.format,
            buffer_count: desc.buffer_count,
            fullscreen: desc.windowed == 0,
            flags: desc.flags,
            d3d11_device,
        },
        pp_swapchain,
    )
}

pub(super) unsafe fn dxgi_factory_create_swapchain_for_hwnd_impl(
    this: *mut GuestComObject,
    p_device: *mut GuestComObject,
    hwnd: u64,
    p_desc: *const DxgiSwapChainDesc1,
    p_fs_desc: *const c_void,
    _p_output: *mut c_void,
    pp_swapchain: *mut *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        if is_valid_mut_ptr(pp_swapchain) {
            *pp_swapchain = ptr::null_mut();
        }
        return E_INVALIDARG;
    }
    let desc = ptr::read_unaligned(p_desc);
    let fullscreen = if !p_fs_desc.is_null() {
        if !is_valid_ptr(p_fs_desc) {
            if is_valid_mut_ptr(pp_swapchain) {
                *pp_swapchain = ptr::null_mut();
            }
            return E_INVALIDARG;
        }
        ptr::read_unaligned(p_fs_desc.cast::<DxgiSwapChainFullscreenDesc>()).windowed == 0
    } else {
        false
    };
    let d3d11_device = crate::d3d11_com::weak_state_from_com_ptr(p_device.cast());
    create_swapchain_common(
        obj,
        DxgiSwapChainCreateSpec {
            hwnd,
            width: desc.width,
            height: desc.height,
            format: desc.format,
            buffer_count: desc.buffer_count,
            fullscreen,
            flags: desc.flags,
            d3d11_device,
        },
        pp_swapchain,
    )
}

pub(super) unsafe fn dxgi_factory_create_swapchain_for_core_window_impl(
    this: *mut GuestComObject,
    p_device: *mut GuestComObject,
    p_window: *mut c_void,
    p_desc: *const DxgiSwapChainDesc1,
    _p_output: *mut c_void,
    pp_swapchain: *mut *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        if is_valid_mut_ptr(pp_swapchain) {
            *pp_swapchain = ptr::null_mut();
        }
        return E_INVALIDARG;
    }
    let desc = ptr::read_unaligned(p_desc);
    let d3d11_device = crate::d3d11_com::weak_state_from_com_ptr(p_device.cast());
    create_swapchain_common(
        obj,
        DxgiSwapChainCreateSpec {
            hwnd: p_window as usize as u64,
            width: desc.width,
            height: desc.height,
            format: desc.format,
            buffer_count: desc.buffer_count,
            fullscreen: false,
            flags: desc.flags,
            d3d11_device,
        },
        pp_swapchain,
    )
}

pub(super) unsafe fn dxgi_factory_create_swapchain_for_composition_impl(
    this: *mut GuestComObject,
    p_device: *mut GuestComObject,
    p_desc: *const DxgiSwapChainDesc1,
    _p_output: *mut c_void,
    pp_swapchain: *mut *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        if is_valid_mut_ptr(pp_swapchain) {
            *pp_swapchain = ptr::null_mut();
        }
        return E_INVALIDARG;
    }
    let desc = ptr::read_unaligned(p_desc);
    let d3d11_device = crate::d3d11_com::weak_state_from_com_ptr(p_device.cast());
    let hr = create_swapchain_common(
        obj,
        DxgiSwapChainCreateSpec {
            hwnd: 0,
            width: desc.width,
            height: desc.height,
            format: desc.format,
            buffer_count: desc.buffer_count,
            fullscreen: false,
            flags: desc.flags,
            d3d11_device,
        },
        pp_swapchain,
    );
    if hr == S_OK {
        obj.bridge.recorder.record_hle_call(
            "dxgi.dll",
            "IDXGIFactory2::CreateSwapChainForComposition",
            HleCallDisposition::Handled,
        );
    }
    hr
}

pub(super) unsafe fn dxgi_factory_make_window_association_impl(
    this: *mut GuestComObject,
    hwnd: u64,
    flags: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if st.window_associations.len() >= MAX_WINDOW_ASSOCIATIONS
        && !st.window_associations.contains_key(&hwnd)
    {
        return E_OUTOFMEMORY;
    }
    st.window_associations.insert(hwnd, flags);
    st.last_window_association = Some((hwnd, flags));
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIFactory::MakeWindowAssociation",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) unsafe fn dxgi_factory_get_window_association_impl(
    this: *mut GuestComObject,
    p_hwnd: *mut u64,
) -> i32 {
    if !is_valid_mut_ptr(p_hwnd) {
        return if p_hwnd.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let hwnd = st.last_window_association.map_or(0, |(h, _)| h);
    ptr::write_unaligned(p_hwnd, hwnd);
    S_OK
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DxgiAdapterCandidate {
    pub(super) id: u64,
    pub(super) is_discrete: bool,
    pub(super) is_software: bool,
    pub(super) dedicated_video_memory: u64,
}

pub(super) fn rank_adapter_candidates_by_gpu_preference(
    candidates: &[DxgiAdapterCandidate],
    gpu_preference: u32,
) -> Result<Vec<u64>, i32> {
    let mut indexed: Vec<(usize, DxgiAdapterCandidate)> =
        candidates.iter().copied().enumerate().collect();
    match gpu_preference {
        DXGI_GPU_PREFERENCE_UNSPECIFIED => {
            indexed.sort_by_key(|(idx, c)| (u8::from(c.is_software), *idx));
        }
        DXGI_GPU_PREFERENCE_MINIMUM_POWER => {
            indexed.sort_by_key(|(idx, c)| {
                let tier = if c.is_software {
                    2u8
                } else if c.is_discrete {
                    1u8
                } else {
                    0u8
                };
                (tier, c.dedicated_video_memory, *idx)
            });
        }
        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE => {
            indexed.sort_by_key(|(idx, c)| {
                let tier = if c.is_software {
                    2u8
                } else if c.is_discrete {
                    0u8
                } else {
                    1u8
                };
                (tier, std::cmp::Reverse(c.dedicated_video_memory), *idx)
            });
        }
        _ => return Err(E_INVALIDARG),
    }
    Ok(indexed.into_iter().map(|(_, c)| c.id).collect())
}

pub(super) unsafe fn dxgi_factory5_check_feature_support_impl(
    this: *mut GuestComObject,
    feature: u32,
    p_data: *mut c_void,
    data_size: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if p_data.is_null() {
        return E_POINTER;
    }
    if !is_valid_slice_range(p_data.cast::<u8>(), data_size as usize) {
        return E_INVALIDARG;
    }
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIFactory5::CheckFeatureSupport",
        HleCallDisposition::Handled,
    );
    if feature == DXGI_FEATURE_PRESENT_ALLOW_TEARING && (data_size as usize) == size_of::<u32>() {
        // DXGI_FEATURE_PRESENT_ALLOW_TEARING = 0 -> TRUE (Vulkan Mailbox / Immediate).
        ptr::write_unaligned(p_data.cast::<u32>(), 1);
        return S_OK;
    }
    E_INVALIDARG
}

pub(super) unsafe fn dxgi_factory6_enum_adapter_by_gpu_preference_impl(
    this: *mut GuestComObject,
    adapter_idx: u32,
    gpu_preference: u32,
    riid: *const Guid,
    ppv_adapter: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(ppv_adapter) {
        return if ppv_adapter.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *ppv_adapter = ptr::null_mut();
    if !is_valid_ptr(riid) {
        return if riid.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let iid = ptr::read_unaligned(riid);
    if !supports_iid(ComObjectKind::DxgiAdapter3, &iid) {
        return E_NOINTERFACE;
    }
    let (is_discrete, dedicated_video_memory) = {
        let vk_guard = obj
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_ref() {
            let vk = exec.0.vulkan_device();
            let info = vk.adapter_info();
            let mem = vk.query_memory_budget().ok();
            let budget = mem
                .map(|m| m.budget_bytes)
                .filter(|&b| b > 0)
                .unwrap_or(DXGI_NON_LOCAL_FALLBACK_BUDGET_BYTES);
            (info.is_discrete, budget)
        } else {
            let st = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let budget = if st.fallback_budget.budget_bytes > 0 {
                st.fallback_budget.budget_bytes
            } else {
                DXGI_NON_LOCAL_FALLBACK_BUDGET_BYTES
            };
            (true, budget)
        }
    };
    let candidates = [DxgiAdapterCandidate {
        id: 1,
        is_discrete,
        is_software: false,
        dedicated_video_memory,
    }];
    let Ok(ranked) = rank_adapter_candidates_by_gpu_preference(&candidates, gpu_preference) else {
        return E_INVALIDARG;
    };
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIFactory6::EnumAdapterByGpuPreference",
        HleCallDisposition::Handled,
    );
    let Some(&adapter_id) = ranked.get(adapter_idx as usize) else {
        return DXGI_ERROR_NOT_FOUND;
    };
    *ppv_adapter = obj
        .bridge
        .alloc_com(ComObjectKind::DxgiAdapter3, adapter_id);
    S_OK
}

com_fn!(dxgi_factory_enum_adapters(this: *mut GuestComObject, idx: u32, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_enum_adapters_impl);
com_fn!(dxgi_factory_enum_adapters1(this: *mut GuestComObject, idx: u32, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_enum_adapters1_impl);
com_fn!(dxgi_factory_make_window_association(this: *mut GuestComObject, hwnd: u64, flags: u32) -> i32 => dxgi_factory_make_window_association_impl);
com_fn!(dxgi_factory_get_window_association(this: *mut GuestComObject, p_hwnd: *mut u64) -> i32 => dxgi_factory_get_window_association_impl);
com_fn!(dxgi_factory_enum_adapter_by_luid(this: *mut GuestComObject, luid: DxgiLuid, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_enum_adapter_by_luid_impl);
com_fn!(dxgi_factory_enum_warp_adapter(this: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_enum_warp_adapter_impl);
com_fn!(dxgi_factory_create_swapchain(this: *mut GuestComObject, dev: *mut GuestComObject, desc: *const DxgiSwapChainDesc, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_create_swapchain_impl);
com_fn!(dxgi_factory_create_swapchain_for_hwnd(this: *mut GuestComObject, dev: *mut GuestComObject, hwnd: u64, desc: *const DxgiSwapChainDesc1, fs: *const c_void, out: *mut c_void, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_create_swapchain_for_hwnd_impl);
com_fn!(dxgi_factory_create_swapchain_for_core_window(this: *mut GuestComObject, dev: *mut GuestComObject, win: *mut c_void, desc: *const DxgiSwapChainDesc1, out: *mut c_void, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_create_swapchain_for_core_window_impl);
com_fn!(dxgi_factory_create_swapchain_for_composition(this: *mut GuestComObject, dev: *mut GuestComObject, desc: *const DxgiSwapChainDesc1, out: *mut c_void, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_create_swapchain_for_composition_impl);
com_fn!(dxgi_factory5_check_feature_support(this: *mut GuestComObject, feat: u32, p: *mut c_void, sz: u32) -> i32 => dxgi_factory5_check_feature_support_impl);
com_fn!(dxgi_factory6_enum_adapter_by_gpu_pref(this: *mut GuestComObject, idx: u32, pref: u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory6_enum_adapter_by_gpu_preference_impl);

// ---- IDXGIAdapter3 ----

pub(super) fn build_dxgi_adapter_desc1(obj: &GuestComObject) -> DxgiAdapterDesc1 {
    const FALLBACK_VRAM_BYTES: u64 = 8 * 1024 * 1024 * 1024;
    let (vendor_id, device_id, budget_bytes, luid, name_override) = {
        let vk_guard = obj
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_ref() {
            let vk = exec.0.vulkan_device();
            let info = vk.adapter_info();
            let mem = vk.query_memory_budget().ok();
            let budget = mem
                .map(|m| m.budget_bytes)
                .filter(|&b| b > 0)
                .unwrap_or(FALLBACK_VRAM_BYTES);
            let name = if info.device_name.is_empty() {
                None
            } else {
                Some(info.device_name.clone())
            };
            (
                info.vendor_id,
                info.device_id,
                budget,
                info.adapter_luid,
                name,
            )
        } else {
            let st = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let budget = if st.fallback_budget.budget_bytes > 0 {
                st.fallback_budget.budget_bytes
            } else {
                FALLBACK_VRAM_BYTES
            };
            (0x10DE, 0x2803, budget, obj.bridge.caps.adapter_luid, None)
        }
    };
    obj.bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .adapter_desc_queries += 1;

    let display_name = name_override
        .as_deref()
        .unwrap_or(obj.bridge.caps.device_name.as_str());
    let mut desc_utf16 = [0u16; 128];
    for (idx, u) in display_name.encode_utf16().take(127).enumerate() {
        desc_utf16[idx] = u;
    }
    let luid_bytes = if luid == [0u8; 8] && obj.bridge.caps.adapter_luid != [0u8; 8] {
        obj.bridge.caps.adapter_luid
    } else {
        luid
    };
    let flags = if obj.id == 2 {
        DXGI_ADAPTER_FLAG_SOFTWARE
    } else {
        DXGI_ADAPTER_FLAG_NONE
    };
    DxgiAdapterDesc1 {
        description: desc_utf16,
        vendor_id,
        device_id,
        sub_sys_id: 0,
        revision: 0,
        dedicated_video_memory: budget_bytes,
        dedicated_system_memory: 0,
        shared_system_memory: FALLBACK_VRAM_BYTES,
        adapter_luid: DxgiLuid {
            low_part: u32::from_le_bytes(luid_bytes[0..4].try_into().unwrap()),
            high_part: i32::from_le_bytes(luid_bytes[4..8].try_into().unwrap()),
        },
        flags,
    }
}

pub(super) unsafe fn dxgi_adapter_get_desc_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiAdapterDesc,
) -> i32 {
    if !is_valid_mut_ptr(p_desc) {
        return if p_desc.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let d1 = build_dxgi_adapter_desc1(obj);
    let out = DxgiAdapterDesc {
        description: d1.description,
        vendor_id: d1.vendor_id,
        device_id: d1.device_id,
        sub_sys_id: d1.sub_sys_id,
        revision: d1.revision,
        dedicated_video_memory: d1.dedicated_video_memory,
        dedicated_system_memory: d1.dedicated_system_memory,
        shared_system_memory: d1.shared_system_memory,
        adapter_luid: d1.adapter_luid,
    };
    ptr::write_unaligned(p_desc, out);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter::GetDesc",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) unsafe fn dxgi_adapter_get_desc1_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiAdapterDesc1,
) -> i32 {
    if !is_valid_mut_ptr(p_desc) {
        return if p_desc.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let out = build_dxgi_adapter_desc1(obj);
    ptr::write_unaligned(p_desc, out);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter3::GetDesc1",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) unsafe fn dxgi_adapter_get_desc2_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiAdapterDesc2,
) -> i32 {
    if !is_valid_mut_ptr(p_desc) {
        return if p_desc.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let d1 = build_dxgi_adapter_desc1(obj);
    let out = DxgiAdapterDesc2 {
        description: d1.description,
        vendor_id: d1.vendor_id,
        device_id: d1.device_id,
        sub_sys_id: d1.sub_sys_id,
        revision: d1.revision,
        dedicated_video_memory: d1.dedicated_video_memory,
        dedicated_system_memory: d1.dedicated_system_memory,
        shared_system_memory: d1.shared_system_memory,
        adapter_luid: d1.adapter_luid,
        flags: d1.flags,
        graphics_preemption_granularity: 1, // D3D12 / DXGI_GRAPHICS_PREEMPTION_DMA_BUFFER_BOUNDARY
        compute_preemption_granularity: 1,  // DXGI_COMPUTE_PREEMPTION_DMA_BUFFER_BOUNDARY
    };
    ptr::write_unaligned(p_desc, out);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter2::GetDesc2",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) unsafe fn dxgi_adapter_get_desc3_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiAdapterDesc3,
) -> i32 {
    if !is_valid_mut_ptr(p_desc) {
        return if p_desc.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let d1 = build_dxgi_adapter_desc1(obj);
    let out = DxgiAdapterDesc3 {
        description: d1.description,
        vendor_id: d1.vendor_id,
        device_id: d1.device_id,
        sub_sys_id: d1.sub_sys_id,
        revision: d1.revision,
        dedicated_video_memory: d1.dedicated_video_memory,
        dedicated_system_memory: d1.dedicated_system_memory,
        shared_system_memory: d1.shared_system_memory,
        adapter_luid: d1.adapter_luid,
        flags: d1.flags,
        graphics_preemption_granularity: 1, // DXGI_GRAPHICS_PREEMPTION_DMA_BUFFER_BOUNDARY
        compute_preemption_granularity: 1,  // DXGI_COMPUTE_PREEMPTION_DMA_BUFFER_BOUNDARY
    };
    ptr::write_unaligned(p_desc, out);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter4::GetDesc3",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) fn query_segment_vram_info(
    obj: &GuestComObject,
    node_index: u32,
    segment_group: u32,
) -> Result<DxgiQueryVideoMemoryInfo, i32> {
    if node_index != 0 {
        return Err(E_INVALIDARG);
    }
    match segment_group {
        DXGI_MEMORY_SEGMENT_GROUP_LOCAL => {
            let (snap, effective_budget) = obj.bridge.query_live_vram().map_err(|_| E_FAIL)?;
            let available_for_reservation = effective_budget / 2;
            let current_reservation = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .vram_reservations[0]
                .min(available_for_reservation);
            Ok(DxgiQueryVideoMemoryInfo {
                budget: effective_budget,
                current_usage: snap.used_bytes,
                available_for_reservation,
                current_reservation,
            })
        }
        DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL => {
            let budget = DXGI_NON_LOCAL_FALLBACK_BUDGET_BYTES;
            let available_for_reservation = budget / 2;
            let current_reservation = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .vram_reservations[1]
                .min(available_for_reservation);
            obj.bridge.recorder.record_hle_call(
                "dxgi.dll",
                "IDXGIAdapter3::QueryVideoMemoryInfo",
                HleCallDisposition::Handled,
            );
            Ok(DxgiQueryVideoMemoryInfo {
                budget,
                current_usage: 0,
                available_for_reservation,
                current_reservation,
            })
        }
        _ => Err(E_INVALIDARG),
    }
}

pub(super) unsafe fn dxgi_adapter_query_video_memory_info_impl(
    this: *mut GuestComObject,
    node_index: u32,
    segment_group: u32,
    p_info: *mut DxgiQueryVideoMemoryInfo,
) -> i32 {
    if !is_valid_mut_ptr(p_info) {
        return if p_info.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    match query_segment_vram_info(obj, node_index, segment_group) {
        Ok(info) => {
            ptr::write_unaligned(p_info, info);
            S_OK
        }
        Err(hr) => hr,
    }
}

pub(super) unsafe fn dxgi_adapter3_set_video_memory_reservation_impl(
    this: *mut GuestComObject,
    node_index: u32,
    segment_group: u32,
    reservation: u64,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let info = match query_segment_vram_info(obj, node_index, segment_group) {
        Ok(info) => info,
        Err(hr) => return hr,
    };
    if reservation > info.available_for_reservation {
        return E_INVALIDARG;
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(slot) = st.vram_reservations.get_mut(segment_group as usize) else {
        return E_INVALIDARG;
    };
    *slot = reservation;
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter3::SetVideoMemoryReservation",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) unsafe fn dxgi_adapter_enum_outputs_impl(
    this: *mut GuestComObject,
    output_idx: u32,
    pp_output: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_output) {
        return if pp_output.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_output = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if output_idx > 0 {
        return DXGI_ERROR_NOT_FOUND;
    }
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter::EnumOutputs",
        HleCallDisposition::Handled,
    );
    *pp_output = obj.bridge.alloc_com(ComObjectKind::DxgiOutput6, 1);
    S_OK
}

pub(super) fn primary_display_bounds() -> (i32, i32) {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn GetSystemMetrics(index: i32) -> i32;
        }
        let w = unsafe { GetSystemMetrics(0) };
        let h = unsafe { GetSystemMetrics(1) };
        if w > 0 && h > 0 {
            return (w, h);
        }
    }
    (1920, 1080)
}

pub(super) fn output_device_name_utf16() -> [u16; 32] {
    let mut name = [0u16; 32];
    for (i, u) in "\\\\.\\DISPLAY1".encode_utf16().enumerate() {
        if i < 31 {
            name[i] = u;
        }
    }
    name
}

pub(super) unsafe fn dxgi_output_get_desc_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiOutputDesc,
) -> i32 {
    if !is_valid_mut_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if valid_obj(this).is_none() {
        return E_INVALIDARG;
    }
    let (w, h) = primary_display_bounds();
    let desc = DxgiOutputDesc {
        device_name: output_device_name_utf16(),
        desktop_coordinates: D3d12Rect {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        },
        attached_to_desktop: 1,
        rotation: 1, // DXGI_MODE_ROTATION_IDENTITY
        monitor: 0x0001_0001,
    };
    ptr::write_unaligned(p_desc, desc);
    S_OK
}

pub(super) unsafe fn dxgi_output6_get_desc1_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiOutputDesc1,
) -> i32 {
    if !is_valid_mut_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if valid_obj(this).is_none() {
        return E_INVALIDARG;
    }
    let (w, h) = primary_display_bounds();
    // Standard SDR sRGB Vulkan presentation surface baseline (Rec.709 primaries, 8 bpc, G22_NONE_P709).
    let desc = DxgiOutputDesc1 {
        device_name: output_device_name_utf16(),
        desktop_coordinates: D3d12Rect {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        },
        attached_to_desktop: 1,
        rotation: 1,
        monitor: 0x0001_0001,
        bits_per_color: 8,
        color_space: 0, // DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
        red_primary: [0.64, 0.33],
        green_primary: [0.30, 0.60],
        blue_primary: [0.15, 0.06],
        white_point: [0.3127, 0.3290],
        min_luminance: 0.5,
        max_luminance: 300.0,
        max_full_frame_luminance: 300.0,
    };
    ptr::write_unaligned(p_desc, desc);
    S_OK
}

pub(super) unsafe fn dxgi_output6_check_hardware_composition_support_impl(
    this: *mut GuestComObject,
    p_flags: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(p_flags) {
        return if p_flags.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    if valid_obj(this).is_none() {
        return E_INVALIDARG;
    }
    ptr::write_unaligned(p_flags, 0x3); // FULLSCREEN | WINDOWED
    S_OK
}

pub(super) unsafe fn dxgi_adapter3_register_budget_notification_impl(
    this: *mut GuestComObject,
    h_event: *mut c_void,
    p_cookie: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(p_cookie) {
        return if p_cookie.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(p_cookie, 0);
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if h_event.is_null() || (h_event as usize) == usize::MAX {
        return E_INVALIDARG;
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if st.budget_change_events.len() >= MAX_BUDGET_NOTIFICATIONS {
        return E_OUTOFMEMORY;
    }
    let cookie = st.next_budget_cookie.max(1);
    st.next_budget_cookie = cookie.wrapping_add(1).max(1);
    st.budget_change_events
        .insert(cookie, h_event as usize as u64);
    drop(st);
    ptr::write_unaligned(p_cookie, cookie);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter3::RegisterVideoMemoryBudgetChangeNotificationEvent",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) unsafe fn dxgi_adapter3_unregister_budget_notification_impl(
    this: *mut GuestComObject,
    cookie: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if cookie == 0 {
        return;
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.budget_change_events.remove(&cookie);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGIAdapter3::UnregisterVideoMemoryBudgetChangeNotification",
        HleCallDisposition::Handled,
    );
}

pub(super) unsafe fn dxgi_factory_get_parent_impl(
    _this: *mut GuestComObject,
    _riid: *const Guid,
    pp_parent: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_parent) {
        return if pp_parent.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_parent, ptr::null_mut());
    E_NOINTERFACE
}

pub(super) unsafe fn dxgi_adapter_get_parent_impl(
    this: *mut GuestComObject,
    riid: *const Guid,
    pp_parent: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_parent) {
        return if pp_parent.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_parent, ptr::null_mut());
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(riid) {
        return E_INVALIDARG;
    }
    let iid = ptr::read_unaligned(riid);
    if supports_iid(ComObjectKind::DxgiFactory4, &iid) {
        let id = obj.bridge.alloc_next_id();
        ptr::write_unaligned(
            pp_parent,
            obj.bridge.alloc_com(ComObjectKind::DxgiFactory4, id),
        );
        obj.bridge.recorder.record_hle_call(
            "dxgi.dll",
            "IDXGIAdapter::GetParent",
            HleCallDisposition::Handled,
        );
        return S_OK;
    }
    E_NOINTERFACE
}

pub(super) unsafe fn dxgi_output_get_parent_impl(
    this: *mut GuestComObject,
    riid: *const Guid,
    pp_parent: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_parent) {
        return if pp_parent.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_parent, ptr::null_mut());
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(riid) {
        return E_INVALIDARG;
    }
    let iid = ptr::read_unaligned(riid);
    if supports_iid(ComObjectKind::DxgiAdapter3, &iid) {
        ptr::write_unaligned(pp_parent, obj.bridge.alloc_dxgi_adapter(1));
        obj.bridge.recorder.record_hle_call(
            "dxgi.dll",
            "IDXGIOutput::GetParent",
            HleCallDisposition::Handled,
        );
        return S_OK;
    }
    E_NOINTERFACE
}

pub(super) unsafe fn dxgi_swapchain_get_parent_impl(
    this: *mut GuestComObject,
    riid: *const Guid,
    pp_parent: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_parent) {
        return if pp_parent.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_parent, ptr::null_mut());
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(riid) {
        return E_INVALIDARG;
    }
    let iid = ptr::read_unaligned(riid);
    if supports_iid(ComObjectKind::DxgiFactory4, &iid) {
        let id = obj.bridge.alloc_next_id();
        ptr::write_unaligned(
            pp_parent,
            obj.bridge.alloc_com(ComObjectKind::DxgiFactory4, id),
        );
        obj.bridge.recorder.record_hle_call(
            "dxgi.dll",
            "IDXGISwapChain::GetParent",
            HleCallDisposition::Handled,
        );
        return S_OK;
    }
    E_NOINTERFACE
}

com_fn!(dxgi_factory_get_parent(this: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_factory_get_parent_impl);
com_fn!(dxgi_adapter_get_parent(this: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_adapter_get_parent_impl);
com_fn!(dxgi_output_get_parent(this: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_output_get_parent_impl);
com_fn!(dxgi_swapchain_get_parent(this: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_swapchain_get_parent_impl);
com_fn!(dxgi_adapter_enum_outputs(this: *mut GuestComObject, idx: u32, pp: *mut *mut GuestComObject) -> i32 => dxgi_adapter_enum_outputs_impl);
com_fn!(dxgi_adapter_get_desc(this: *mut GuestComObject, p_desc: *mut DxgiAdapterDesc) -> i32 => dxgi_adapter_get_desc_impl);
com_fn!(dxgi_adapter_get_desc1(this: *mut GuestComObject, p_desc: *mut DxgiAdapterDesc1) -> i32 => dxgi_adapter_get_desc1_impl);
com_fn!(dxgi_adapter_get_desc2(this: *mut GuestComObject, p_desc: *mut DxgiAdapterDesc2) -> i32 => dxgi_adapter_get_desc2_impl);
com_fn!(dxgi_adapter_get_desc3(this: *mut GuestComObject, p_desc: *mut DxgiAdapterDesc3) -> i32 => dxgi_adapter_get_desc3_impl);
com_fn!(dxgi_adapter_query_vram(this: *mut GuestComObject, node: u32, seg: u32, p_info: *mut DxgiQueryVideoMemoryInfo) -> i32 => dxgi_adapter_query_video_memory_info_impl);
com_fn!(dxgi_adapter3_set_vram_reservation(this: *mut GuestComObject, node: u32, seg: u32, reservation: u64) -> i32 => dxgi_adapter3_set_video_memory_reservation_impl);
com_fn!(dxgi_adapter3_register_budget_notification(this: *mut GuestComObject, ev: *mut c_void, p_cookie: *mut u32) -> i32 => dxgi_adapter3_register_budget_notification_impl);
com_fn!(dxgi_adapter3_unregister_budget_notification(this: *mut GuestComObject, cookie: u32) => dxgi_adapter3_unregister_budget_notification_impl);
com_fn!(dxgi_output_get_desc(this: *mut GuestComObject, p_desc: *mut DxgiOutputDesc) -> i32 => dxgi_output_get_desc_impl);
com_fn!(dxgi_output6_get_desc1(this: *mut GuestComObject, p_desc: *mut DxgiOutputDesc1) -> i32 => dxgi_output6_get_desc1_impl);
com_fn!(dxgi_output6_check_hw_comp(this: *mut GuestComObject, p_flags: *mut u32) -> i32 => dxgi_output6_check_hardware_composition_support_impl);

// ---- IDXGISwapChain3 ----

pub(super) unsafe fn dxgi_swapchain_present_impl(
    this: *mut GuestComObject,
    sync_interval: u32,
    flags: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let (
        global_present_idx,
        present_idx,
        presented_bb_res_id,
        next_bb_idx,
        width,
        height,
        d3d11_state_opt,
    ) = {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.present_count = st.present_count.saturating_add(1);
        let global_idx = st.present_count;
        let sc = match st.swapchains.get_mut(&obj.id) {
            Some(s) => s,
            None => return E_INVALIDARG,
        };
        let d11_opt = sc.d3d11_device.as_ref().and_then(Weak::upgrade);
        let cur_idx = if d11_opt.is_some() {
            // In D3D11, apps obtain backbuffer 0 via GetBuffer(0) and keep rendering into it across
            // Present() calls; always present slot 0 so every frame shows the rendered surface.
            0
        } else {
            (sc.current_backbuffer as usize).min(sc.backbuffer_resource_ids.len().saturating_sub(1))
        };
        let bb_res_id = sc
            .backbuffer_resource_ids
            .get(cur_idx)
            .copied()
            .unwrap_or(0);
        sc.present_count = sc.present_count.saturating_add(1);
        sc.current_backbuffer = sc.current_backbuffer.wrapping_add(1) % sc.buffer_count.max(1);
        (
            global_idx,
            sc.present_count,
            bb_res_id,
            sc.current_backbuffer,
            sc.width,
            sc.height,
            d11_opt,
        )
    };

    if let Some(d11_state) = d3d11_state_opt {
        d11_state.flush_immediate_context();
    }

    let want_next = {
        let mut cap_flag = obj
            .bridge
            .capture_next_present
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let v = *cap_flag;
        *cap_flag = false;
        v
    };
    let want_from_opt = *obj
        .bridge
        .capture_from_present
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let want_from =
        want_from_opt.is_some_and(|min_p| global_present_idx == 1 || global_present_idx >= min_p);
    let env_save_req = swapchain_png_capture_request_from_env();
    let capture_frame_target = capture_frame_from_env();
    let want_explicit_capture = want_next || want_from;
    let capture_from_active = want_from_opt.is_some();
    let want_env_capture = env_save_req
        .as_ref()
        .is_some_and(|req| req.is_explicit_swapchain_env || !capture_from_active);
    let want_capture = want_explicit_capture || want_env_capture;

    // Wait for prior Direct queue submissions outside `vk_exec.lock()` so a concurrent
    // async-compute thread calling `CommandQueue::Signal` cannot deadlock on `vk_exec.lock()`.
    wait_exec_queue_lockfree(&obj.bridge, D3d12ExecQueueKind::Direct);
    const DXGI_PRESENT_TEST: u32 = 0x0000_0001;
    let effective_sync_interval = if (flags & DXGI_PRESENT_TEST) != 0 {
        0
    } else {
        sync_interval.min(4)
    };
    let live_res = {
        let mut vk_guard = obj
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_mut() {
            Some(exec.0.present_swapchain_with_sync(
                obj.id,
                presented_bb_res_id,
                want_capture,
                effective_sync_interval,
            ))
        } else {
            None
        }
    };
    let mut pending_sync_wait = std::time::Duration::ZERO;
    match live_res {
        Some(Ok((outcome, cap, metrics, sync_wait))) => {
            pending_sync_wait = sync_wait;
            if let Some(pixels) = cap {
                if want_explicit_capture {
                    *obj.bridge
                        .last_present_capture
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(pixels.clone());
                }
                if want_env_capture {
                    if let Some(req) = env_save_req {
                        let mut guard = obj
                            .bridge
                            .ref_png_capture
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let is_target =
                            capture_frame_target.is_some_and(|target| global_present_idx == target);
                        let should_update = match capture_frame_target {
                            None => true,
                            Some(target) => {
                                is_target
                                    || (global_present_idx < target
                                        && !guard.as_ref().is_some_and(|p| p.captured_target_frame))
                            }
                        };
                        if should_update {
                            *guard = Some(PendingRefPngCapture {
                                path: req.path,
                                is_explicit_swapchain_env: req.is_explicit_swapchain_env,
                                captured_target_frame: is_target,
                                pixels,
                            });
                        }
                    }
                }
            }
            if metrics.is_minimized || outcome == SwapchainPresentOutcome::Minimized {
                let mut st = obj
                    .bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(sc) = st.swapchains.get_mut(&obj.id) {
                    sc.minimized = true;
                }
            } else if metrics.width > 0
                && metrics.height > 0
                && (metrics.width != width || metrics.height != height)
            {
                let mut st = obj
                    .bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let bb_ids = if let Some(sc) = st.swapchains.get_mut(&obj.id) {
                    sc.minimized = false;
                    sc.width = metrics.width;
                    sc.height = metrics.height;
                    sc.backbuffer_resource_ids.clone()
                } else {
                    Vec::new()
                };
                for rid in bb_ids {
                    if let Some(res) = st.resources.get_mut(&rid) {
                        res.desc.width = u64::from(metrics.width);
                        res.desc.height = metrics.height;
                    }
                }
            }
            *obj.bridge
                .last_swapchain_metrics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(metrics);
        }
        Some(Err(err)) => {
            obj.bridge.recorder.record_runtime_error(
                false,
                "hle::d3d12_com",
                &format!("IDXGISwapChain3::Present Vulkan error: {err}"),
            );
        }
        None => {}
    }

    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain3::Present",
        HleCallDisposition::Handled,
    );
    let mut fields = BTreeMap::new();
    fields.insert("present_count".to_owned(), TelemetryValue::U64(present_idx));
    fields.insert(
        "backbuffer_index".to_owned(),
        TelemetryValue::U64(u64::from(next_bb_idx)),
    );
    fields.insert(
        "sync_interval".to_owned(),
        TelemetryValue::U64(u64::from(sync_interval)),
    );
    fields.insert("flags".to_owned(), TelemetryValue::U64(u64::from(flags)));
    obj.bridge.recorder.emit_event(
        SubsystemDomain::Hle,
        "hle.dxgi_present",
        None,
        format!(
            "IDXGISwapChain3::Present #{present_idx} ({width}x{height}, next_bb={next_bb_idx})"
        ),
        fields,
    );
    let max_presents = *obj
        .bridge
        .auto_close_after_presents
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let close_hwnds = if max_presents.is_some_and(|max_p| global_present_idx >= max_p) {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut posted = obj
            .bridge
            .auto_close_posted_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        collect_auto_close_hwnds(
            max_presents,
            global_present_idx,
            &st.swapchains,
            &mut posted,
        )
    } else {
        Vec::new()
    };
    if !close_hwnds.is_empty() {
        for target_hwnd in close_hwnds {
            post_wm_close_to_hwnd(target_hwnd);
        }
    } else if !pending_sync_wait.is_zero() {
        std::thread::sleep(pending_sync_wait);
    }
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_present1_impl(
    this: *mut GuestComObject,
    sync_interval: u32,
    flags: u32,
    _params: *const c_void,
) -> i32 {
    dxgi_swapchain_present_impl(this, sync_interval, flags)
}

pub(super) unsafe fn dxgi_swapchain_get_buffer_impl(
    this: *mut GuestComObject,
    buffer: u32,
    riid: *const Guid,
    pp_surface: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_surface) {
        return if pp_surface.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_surface, ptr::null_mut());
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() && !is_valid_ptr(riid) {
        return E_INVALIDARG;
    }
    let requested_iid = (!riid.is_null()).then(|| ptr::read_unaligned(riid));
    let (res_id, width, height, format, d3d11_state_opt) = {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(sc) = st.swapchains.get(&obj.id) else {
            return E_INVALIDARG;
        };
        let Some(&rid) = sc.backbuffer_resource_ids.get(buffer as usize) else {
            return E_INVALIDARG;
        };
        (
            rid,
            sc.width,
            sc.height,
            sc.format,
            sc.d3d11_device.as_ref().and_then(Weak::upgrade),
        )
    };

    let wants_d3d11_or_surface = requested_iid.is_some_and(|iid| {
        iid == crate::d3d11on12_d2d::IID_ID3D11_TEXTURE2D
            || iid == crate::d3d11on12_d2d::IID_ID3D11_RESOURCE
            || iid == crate::d3d11_com::IID_ID3D11_TEXTURE2D1
            || iid == crate::d3d11on12_d2d::IID_IDXGI_SURFACE
            || iid == crate::d3d11on12_d2d::IID_IDXGI_SURFACE1
            || iid == crate::d3d11on12_d2d::IID_IDXGI_SURFACE2
    });
    if let Some(d11_state) = d3d11_state_opt {
        let iid = requested_iid.unwrap_or(crate::d3d11on12_d2d::IID_ID3D11_TEXTURE2D);
        if iid == IID_IUNKNOWN
            || wants_d3d11_or_surface
            || iid == crate::d3d11_com::IID_ID3D11_DEVICE_CHILD
        {
            ptr::write_unaligned(
                pp_surface,
                d11_state
                    .get_or_create_swapchain_texture2d(res_id, width, height, format, &iid)
                    .cast(),
            );
            return S_OK;
        }
    }
    if let Some(iid) = requested_iid {
        if !supports_iid(ComObjectKind::D3d12Resource, &iid) {
            return E_NOINTERFACE;
        }
    }
    ptr::write_unaligned(
        pp_surface,
        obj.bridge.alloc_com(ComObjectKind::D3d12Resource, res_id),
    );
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_get_desc_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiSwapChainDesc,
) -> i32 {
    if !is_valid_mut_ptr(p_desc) {
        return if p_desc.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sc) = st.swapchains.get(&obj.id) else {
        return E_INVALIDARG;
    };
    let desc = DxgiSwapChainDesc {
        buffer_desc: DxgiModeDesc {
            width: sc.width,
            height: sc.height,
            refresh_rate_num: 60,
            refresh_rate_den: 1,
            format: sc.format,
            scanline_ordering: 0,
            scaling: 0,
        },
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        buffer_usage: 0x20,
        buffer_count: sc.buffer_count,
        output_window: sc.hwnd,
        windowed: i32::from(!sc.fullscreen),
        swap_effect: 4,
        flags: sc.flags,
    };
    ptr::write_unaligned(p_desc, desc);
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_get_desc1_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiSwapChainDesc1,
) -> i32 {
    if !is_valid_mut_ptr(p_desc) {
        return if p_desc.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sc) = st.swapchains.get(&obj.id) else {
        return E_INVALIDARG;
    };
    let desc = DxgiSwapChainDesc1 {
        width: sc.width,
        height: sc.height,
        format: sc.format,
        stereo: 0,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        buffer_usage: 0x20,
        buffer_count: sc.buffer_count,
        scaling: 0,
        swap_effect: 4,
        alpha_mode: 0,
        flags: sc.flags,
    };
    ptr::write_unaligned(p_desc, desc);
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_set_fullscreen_state_impl(
    this: *mut GuestComObject,
    fullscreen: i32,
    _p_target: *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sc) = st.swapchains.get_mut(&obj.id) else {
        return E_INVALIDARG;
    };
    sc.fullscreen = fullscreen != 0;
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain::SetFullscreenState",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_get_fullscreen_state_impl(
    this: *mut GuestComObject,
    p_fullscreen: *mut i32,
    pp_target: *mut *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(fullscreen) = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .map(|sc| sc.fullscreen)
    else {
        return E_INVALIDARG;
    };
    if !p_fullscreen.is_null() {
        if !is_valid_mut_ptr(p_fullscreen) {
            return E_INVALIDARG;
        }
        ptr::write_unaligned(p_fullscreen, i32::from(fullscreen));
    }
    if !pp_target.is_null() {
        if !is_valid_mut_ptr(pp_target) {
            return E_INVALIDARG;
        }
        *pp_target = if fullscreen {
            obj.bridge.alloc_com(ComObjectKind::DxgiOutput6, 1)
        } else {
            ptr::null_mut()
        };
    }
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain::GetFullscreenState",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_get_fullscreen_desc_impl(
    this: *mut GuestComObject,
    p_desc: *mut DxgiSwapChainFullscreenDesc,
) -> i32 {
    if !is_valid_mut_ptr(p_desc) {
        return if p_desc.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(fullscreen) = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .map(|sc| sc.fullscreen)
    else {
        return E_INVALIDARG;
    };
    ptr::write_unaligned(
        p_desc,
        DxgiSwapChainFullscreenDesc {
            refresh_rate_num: 60,
            refresh_rate_den: 1,
            scanline_ordering: 0,
            scaling: 0,
            windowed: i32::from(!fullscreen),
        },
    );
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_resize_buffers_impl(
    this: *mut GuestComObject,
    buffer_count: u32,
    width: u32,
    height: u32,
    new_format: u32,
    flags: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let (hwnd, is_managed) = {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(sc) = st.swapchains.get(&obj.id) else {
            return E_INVALIDARG;
        };
        (sc.hwnd, sc.is_managed_os_window)
    };
    let hwnd_ext = if !is_managed && (width == 0 || height == 0) {
        query_external_hwnd_client_extent(hwnd)
    } else {
        None
    };
    let (target_w, target_h) = match (width, height, hwnd_ext) {
        (0, 0, Some((cw, ch))) => (cw, ch),
        (w, h, Some((cw, ch))) => (if w == 0 { cw } else { w }, if h == 0 { ch } else { h }),
        (w, h, None) => (w, h),
    };
    if target_w > MAX_SWAPCHAIN_DIM
        || target_h > MAX_SWAPCHAIN_DIM
        || new_format > MAX_DXGI_FORMAT
        || buffer_count > DXGI_MAX_SWAP_CHAIN_BUFFERS
    {
        return E_INVALIDARG;
    }
    let is_zero_minimized = target_w == 0 || target_h == 0;

    let mut dropped_bb_ids = Vec::<u64>::new();
    let mut resized_bb_ids = Vec::<u64>::new();
    let (sc_w, sc_h, sc_fmt, sc_count, srgb_changed, d11_resize_state) = {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.resize_count = st.resize_count.saturating_add(1);
        let sc_snapshot = st.swapchains.get(&obj.id).cloned();
        let Some(mut sc) = sc_snapshot else {
            return E_INVALIDARG;
        };
        let old_is_srgb = sc.vk_prefer_srgb || dxgi_format_is_srgb(sc.format);
        if buffer_count > 0 {
            sc.buffer_count = buffer_count.clamp(2, 4);
        }
        sc.minimized = is_zero_minimized;
        if !is_zero_minimized {
            sc.width = target_w.max(64);
            sc.height = target_h.max(64);
        }
        if new_format != 0 {
            sc.format = new_format;
            sc.vk_prefer_srgb = dxgi_format_is_srgb(new_format);
        }
        let srgb_changed = (sc.vk_prefer_srgb || dxgi_format_is_srgb(sc.format)) != old_is_srgb;
        sc.flags = flags;
        sc.current_backbuffer = 0;

        let target_len = sc.buffer_count as usize;
        while sc.backbuffer_resource_ids.len() < target_len {
            let rid = st.next_id;
            st.next_id += 1;
            let bb_desc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                alignment: 65536,
                width: u64::from(sc.width),
                height: sc.height,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: sc.format,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                layout: 0,
                flags: 1,
            };
            let gpu_va = st.alloc_gpu_va(resource_backing_len(&bb_desc) as u64);
            st.resources.insert(
                rid,
                ResourceEntry {
                    desc: bb_desc,
                    current_state: D3D12_RESOURCE_STATE_PRESENT,
                    heap_kind: 1,
                    host_upload_capable: false,
                    dirty_from_cpu: false,
                    mapped_cpu_write_count: 0,
                    gpu_va,
                    cpu_backing: None,
                    placed_heap: None,
                    vram_charged_bytes: 0,
                    is_swapchain_backbuffer: true,
                    resident: true,
                    residency_count: 1,
                    residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
                    is_reserved: false,
                },
            );
            sc.backbuffer_resource_ids.push(rid);
        }
        if sc.backbuffer_resource_ids.len() > target_len {
            dropped_bb_ids.extend(sc.backbuffer_resource_ids.drain(target_len..));
        }
        for &rid in &dropped_bb_ids {
            st.resources.remove(&rid);
        }
        for &rid in &sc.backbuffer_resource_ids {
            if let Some(res) = st.resources.get_mut(&rid) {
                res.desc.width = u64::from(sc.width);
                res.desc.height = sc.height;
                res.desc.format = sc.format;
                res.current_state = D3D12_RESOURCE_STATE_PRESENT;
            }
        }
        let res_dims = (
            sc.width,
            sc.height,
            sc.format,
            sc.buffer_count,
            srgb_changed,
            sc.d3d11_device.as_ref().and_then(Weak::upgrade),
        );
        resized_bb_ids.extend(sc.backbuffer_resource_ids.iter().copied());
        st.swapchains.insert(obj.id, sc);
        res_dims
    };
    if let Some(d11_state) = d11_resize_state {
        d11_state.on_swapchain_resize(&resized_bb_ids, sc_w, sc_h, sc_fmt);
    }

    let vk_dims = if is_zero_minimized {
        (0, 0)
    } else {
        (sc_w, sc_h)
    };
    let prefer_managed = if srgb_changed && !is_zero_minimized {
        obj.bridge
            .prefer_managed_window
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    } else {
        None
    };
    let updated_metrics = {
        let mut vk_guard = obj
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_mut() {
            for rid in dropped_bb_ids {
                exec.0.destroy_resource(rid);
            }
            for rid in resized_bb_ids {
                exec.0.destroy_resource(rid);
            }
            let r = if srgb_changed && !is_zero_minimized {
                let target = match prefer_managed {
                    Some((title, force_headless)) => SwapchainSurfaceTarget::ManagedOsOrHeadless {
                        title,
                        force_headless,
                    },
                    None => SwapchainSurfaceTarget::ExternalWin32Hwnd(hwnd),
                };
                exec.0.destroy_swapchain(obj.id);
                exec.0
                    .create_swapchain_with_srgb(
                        obj.id,
                        &LiveSwapchainConfig {
                            target,
                            width: vk_dims.0,
                            height: vk_dims.1,
                            buffer_count: sc_count,
                            preferred_present_mode: PresentMode::Mailbox,
                        },
                        dxgi_format_is_srgb(sc_fmt),
                    )
                    .map(|_| ())
            } else if is_managed && !is_zero_minimized {
                exec.0
                    .request_swapchain_os_window_resize(obj.id, vk_dims.0, vk_dims.1)
                    .map(|_| ())
            } else {
                exec.0
                    .resize_swapchain(obj.id, vk_dims.0, vk_dims.1)
                    .map(|_| ())
            };
            if let Err(err) = r {
                obj.bridge.recorder.record_runtime_error(
                    false,
                    "hle::d3d12_com",
                    &format!("IDXGISwapChain3::ResizeBuffers Vulkan error: {err}"),
                );
            }
            exec.0.swapchain_metrics(obj.id)
        } else {
            None
        }
    };
    if let Some(m) = updated_metrics {
        *obj.bridge
            .last_swapchain_metrics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(m);
    }

    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain3::ResizeBuffers",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_get_current_backbuffer_index_impl(
    this: *mut GuestComObject,
) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    obj.bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .map_or(0, |s| s.current_backbuffer)
}

pub(super) unsafe fn dxgi_swapchain_get_last_present_count_impl(
    this: *mut GuestComObject,
    p_count: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(p_count) {
        return if p_count.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(count) = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .map(|s| s.present_count as u32)
    else {
        return E_INVALIDARG;
    };
    ptr::write_unaligned(p_count, count);
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_get_hwnd_impl(
    this: *mut GuestComObject,
    p_hwnd: *mut u64,
) -> i32 {
    if !is_valid_mut_ptr(p_hwnd) {
        return if p_hwnd.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(hwnd) = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .map(|s| s.hwnd)
    else {
        return E_INVALIDARG;
    };
    ptr::write_unaligned(p_hwnd, hwnd);
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_set_bg_color_impl(
    this: *mut GuestComObject,
    p_color: *const [f32; 4],
) -> i32 {
    if !is_valid_ptr(p_color) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let color = ptr::read_unaligned(p_color);
    if !color.iter().all(|c| c.is_finite()) {
        return E_INVALIDARG;
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sc) = st.swapchains.get_mut(&obj.id) else {
        return E_INVALIDARG;
    };
    sc.bg_color = color;
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_get_bg_color_impl(
    this: *mut GuestComObject,
    p_color: *mut [f32; 4],
) -> i32 {
    if !is_valid_mut_ptr(p_color) {
        return if p_color.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(color) = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .map(|s| s.bg_color)
    else {
        return E_INVALIDARG;
    };
    ptr::write_unaligned(p_color, color);
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_set_matrix_transform_impl(
    this: *mut GuestComObject,
    p_matrix: *const [f32; 6],
) -> i32 {
    if !is_valid_ptr(p_matrix) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let matrix = ptr::read_unaligned(p_matrix);
    if !matrix.iter().all(|m| m.is_finite()) {
        return E_INVALIDARG;
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sc) = st.swapchains.get_mut(&obj.id) else {
        return E_INVALIDARG;
    };
    sc.matrix_transform = matrix;
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_get_matrix_transform_impl(
    this: *mut GuestComObject,
    p_matrix: *mut [f32; 6],
) -> i32 {
    if !is_valid_mut_ptr(p_matrix) {
        return if p_matrix.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(matrix) = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .swapchains
        .get(&obj.id)
        .map(|s| s.matrix_transform)
    else {
        return E_INVALIDARG;
    };
    ptr::write_unaligned(p_matrix, matrix);
    S_OK
}

#[cfg(windows)]
pub(super) fn duplicate_current_process_handle(raw: u64) -> *mut c_void {
    if raw == 0 {
        return ptr::null_mut();
    }
    const DUPLICATE_SAME_ACCESS: u32 = 0x0000_0002;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn DuplicateHandle(
            h_source_process_handle: *mut c_void,
            h_source_handle: *mut c_void,
            h_target_process_handle: *mut c_void,
            lp_target_handle: *mut *mut c_void,
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_options: u32,
        ) -> i32;
    }
    let mut dup = ptr::null_mut();
    // Spec: `IDXGISwapChain2::GetFrameLatencyWaitableObject` returns an owned handle that
    // the caller must `CloseHandle`; duplicating prevents double-close when the swapchain drops.
    let ok = unsafe {
        let cur = GetCurrentProcess();
        DuplicateHandle(
            cur,
            raw as usize as *mut c_void,
            cur,
            &mut dup,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if ok != 0 {
        dup
    } else {
        raw as usize as *mut c_void
    }
}

pub(super) unsafe fn dxgi_swapchain_get_frame_latency_waitable_object_impl(
    this: *mut GuestComObject,
) -> *mut c_void {
    let Some(obj) = valid_obj(this) else {
        return ptr::null_mut();
    };
    {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(sc) = st.swapchains.get(&obj.id) else {
            return ptr::null_mut();
        };
        if let Some(ev) = sc.waitable_event {
            #[cfg(windows)]
            return duplicate_current_process_handle(ev);
            #[cfg(not(windows))]
            return ev as usize as *mut c_void;
        }
    }
    #[cfg(windows)]
    let new_ev: u64 = {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateEventW(
                lp_event_attributes: *const c_void,
                b_manual_reset: i32,
                b_initial_state: i32,
                lp_name: *const u16,
            ) -> *mut c_void;
        }
        unsafe { CreateEventW(ptr::null(), 1, 1, ptr::null()) as usize as u64 }
    };
    #[cfg(not(windows))]
    let new_ev: u64 = {
        let thr_opt = obj
            .bridge
            .threading
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(thr) = thr_opt {
            thr.create_event(true, true, &obj.bridge.recorder)
        } else {
            0x0000_7D12_F1A7_0001u64 ^ obj.id
        }
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let stored = if let Some(sc) = st.swapchains.get_mut(&obj.id) {
        if let Some(existing) = sc.waitable_event {
            Some(existing)
        } else {
            sc.waitable_event = Some(new_ev);
            Some(new_ev)
        }
    } else {
        None
    };
    #[cfg(windows)]
    {
        if stored != Some(new_ev) && new_ev != 0 {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn CloseHandle(h_object: *mut c_void) -> i32;
            }
            unsafe {
                let _ = CloseHandle(new_ev as usize as *mut c_void);
            }
        }
        stored.map_or(ptr::null_mut(), duplicate_current_process_handle)
    }
    #[cfg(not(windows))]
    {
        stored.map_or(ptr::null_mut(), |h| h as usize as *mut c_void)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RefPngFileFingerprint {
    len: u64,
    modified: Option<std::time::SystemTime>,
    sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub(super) struct PendingRefPngCapture {
    pub(super) path: PathBuf,
    pub(super) is_explicit_swapchain_env: bool,
    pub(super) captured_target_frame: bool,
    pub(super) pixels: CapturedSwapchainRgba8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SwapchainPngCaptureEnv {
    pub(super) path: PathBuf,
    pub(super) is_explicit_swapchain_env: bool,
}

pub(super) fn parse_save_ref_png_path(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed == "0"
        || trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("no")
    {
        return None;
    }
    Some(PathBuf::from(trimmed))
}

pub(super) fn save_ref_png_path_from_env() -> Option<PathBuf> {
    std::env::var("AL_SAVE_REF_PNG")
        .ok()
        .as_deref()
        .and_then(parse_save_ref_png_path)
}

pub(super) fn swapchain_png_capture_request_from_env() -> Option<SwapchainPngCaptureEnv> {
    swapchain_png_capture_request_from_values(
        std::env::var("AL_SAVE_SWAPCHAIN_PNG").ok().as_deref(),
        std::env::var("AL_SAVE_REF_PNG").ok().as_deref(),
    )
}

pub(super) fn swapchain_png_capture_request_from_values(
    swapchain_env: Option<&str>,
    ref_env: Option<&str>,
) -> Option<SwapchainPngCaptureEnv> {
    if let Some(path) = swapchain_env.and_then(parse_save_ref_png_path) {
        return Some(SwapchainPngCaptureEnv {
            path,
            is_explicit_swapchain_env: true,
        });
    }
    ref_env
        .and_then(parse_save_ref_png_path)
        .map(|path| SwapchainPngCaptureEnv {
            path,
            is_explicit_swapchain_env: false,
        })
}

pub(super) fn parse_capture_frame(raw: &str) -> Option<u64> {
    raw.trim().parse::<u64>().ok().filter(|&v| v >= 1)
}

pub(super) fn capture_frame_from_env() -> Option<u64> {
    std::env::var("AL_CAPTURE_FRAME")
        .ok()
        .as_deref()
        .and_then(parse_capture_frame)
}

pub(super) fn capture_ref_png_file_fingerprint(path: &Path) -> Option<RefPngFileFingerprint> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_REF_PNG_FINGERPRINT_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    Some(RefPngFileFingerprint {
        len: meta.len(),
        modified: meta.modified().ok(),
        sha256: al_core::sha256(&bytes),
    })
}

pub(super) fn should_write_ref_png_on_flush(
    path: &Path,
    is_explicit_swapchain_env: bool,
    pre_run: Option<&(PathBuf, Option<RefPngFileFingerprint>)>,
) -> bool {
    if is_explicit_swapchain_env {
        return true;
    }
    match pre_run {
        Some((snap_path, Some(prev_fp))) if snap_path == path => {
            capture_ref_png_file_fingerprint(path).as_ref() == Some(prev_fp)
        }
        Some((snap_path, None)) if snap_path == path => !path.exists(),
        _ => !path.exists(),
    }
}

pub(super) fn write_rgba8_png_file(
    path: &Path,
    rgba: &[u8],
    w: u32,
    h: u32,
) -> std::io::Result<()> {
    let expected_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(4));
    if w == 0 || h == 0 || expected_len != Some(rgba.len()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "RGBA8 PNG dimensions do not match pixel buffer length",
        ));
    }
    let mut opaque = rgba.to_vec();
    for px in opaque.chunks_exact_mut(4) {
        px[3] = 255;
    }
    let png = encode_png_rgba8(&opaque, w, h);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, png)
}

pub(super) fn collect_auto_close_hwnds(
    max_presents: Option<u64>,
    global_present_idx: u64,
    swapchains: &BTreeMap<u64, SwapChainEntry>,
    already_posted: &mut BTreeSet<u64>,
) -> Vec<u64> {
    let Some(max_p) = max_presents else {
        return Vec::new();
    };
    if global_present_idx < max_p {
        return Vec::new();
    }
    let mut out = Vec::new();
    for sc in swapchains.values() {
        if !sc.is_managed_os_window && sc.hwnd != 0 && already_posted.insert(sc.hwnd) {
            out.push(sc.hwnd);
        }
    }
    out
}

pub(super) fn post_wm_close_to_hwnd(hwnd_u64: u64) {
    #[cfg(windows)]
    {
        const WM_CLOSE_MSG: u32 = 0x0010;
        #[link(name = "user32")]
        unsafe extern "system" {
            fn IsWindow(hwnd: *mut c_void) -> i32;
            fn PostMessageW(hwnd: *mut c_void, msg: u32, wparam: usize, lparam: isize) -> i32;
        }
        let hwnd = hwnd_u64 as usize as *mut c_void;
        if !hwnd.is_null() && unsafe { IsWindow(hwnd) } != 0 {
            unsafe {
                let _ = PostMessageW(hwnd, WM_CLOSE_MSG, 0, 0);
            }
        }
    }
    #[cfg(not(windows))]
    {
        al_rhi::post_close_to_linux_virtual_hwnd(hwnd_u64);
    }
}

pub(super) unsafe fn dxgi_swapchain_get_containing_output_impl(
    this: *mut GuestComObject,
    pp_output: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_output) {
        return if pp_output.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_output, ptr::null_mut());
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    ptr::write_unaligned(
        pp_output,
        obj.bridge.alloc_com(ComObjectKind::DxgiOutput6, 1),
    );
    S_OK
}

pub(super) fn dxgi_color_space_support_flags(color_space: u32) -> u32 {
    match color_space {
        DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
        | DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
        | DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 => {
            DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT
        }
        _ => 0,
    }
}

pub(super) unsafe fn dxgi_swapchain_check_color_space_support_impl(
    this: *mut GuestComObject,
    color_space: u32,
    p_support: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(p_support) {
        return if p_support.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let flags = dxgi_color_space_support_flags(color_space);
    ptr::write_unaligned(p_support, flags);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain3::CheckColorSpaceSupport",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_set_color_space1_impl(
    this: *mut GuestComObject,
    color_space: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if dxgi_color_space_support_flags(color_space) == 0 {
        return E_INVALIDARG;
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sc) = st.swapchains.get_mut(&obj.id) else {
        return E_INVALIDARG;
    };
    sc.color_space = color_space;
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain3::SetColorSpace1",
        HleCallDisposition::Handled,
    );
    S_OK
}

pub(super) unsafe fn dxgi_swapchain_set_hdr_metadata_impl(
    this: *mut GuestComObject,
    metadata_type: u32,
    size: u32,
    p_metadata: *const c_void,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let payload = match metadata_type {
        DXGI_HDR_METADATA_TYPE_NONE => {
            if size != 0 {
                return E_INVALIDARG;
            }
            Vec::new()
        }
        DXGI_HDR_METADATA_TYPE_HDR10 => {
            if (size as usize) != size_of::<DxgiHdrMetadataHdr10>()
                || !is_valid_slice_range(p_metadata.cast::<u8>(), size as usize)
            {
                return E_INVALIDARG;
            }
            let bytes = std::slice::from_raw_parts(p_metadata.cast::<u8>(), size as usize);
            bytes.to_vec()
        }
        DXGI_HDR_METADATA_TYPE_HDR10PLUS => {
            if size != DXGI_HDR_METADATA_HDR10PLUS_BYTES
                || !is_valid_slice_range(p_metadata.cast::<u8>(), size as usize)
            {
                return E_INVALIDARG;
            }
            let bytes = std::slice::from_raw_parts(p_metadata.cast::<u8>(), size as usize);
            bytes.to_vec()
        }
        _ => return E_INVALIDARG,
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(sc) = st.swapchains.get_mut(&obj.id) else {
        return E_INVALIDARG;
    };
    sc.hdr_metadata_type = metadata_type;
    sc.hdr_metadata = payload;
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "dxgi.dll",
        "IDXGISwapChain4::SetHDRMetaData",
        HleCallDisposition::Handled,
    );
    S_OK
}

com_fn!(dxgi_sc_present(this: *mut GuestComObject, sync: u32, flags: u32) -> i32 => dxgi_swapchain_present_impl);
com_fn!(dxgi_sc_present1(this: *mut GuestComObject, sync: u32, flags: u32, p: *const c_void) -> i32 => dxgi_swapchain_present1_impl);
com_fn!(dxgi_sc_get_buffer(this: *mut GuestComObject, buf: u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => dxgi_swapchain_get_buffer_impl);
com_fn!(dxgi_sc_get_desc(this: *mut GuestComObject, p: *mut DxgiSwapChainDesc) -> i32 => dxgi_swapchain_get_desc_impl);
com_fn!(dxgi_sc_get_desc1(this: *mut GuestComObject, p: *mut DxgiSwapChainDesc1) -> i32 => dxgi_swapchain_get_desc1_impl);
com_fn!(dxgi_sc_set_fullscreen_state(this: *mut GuestComObject, fs: i32, tgt: *mut GuestComObject) -> i32 => dxgi_swapchain_set_fullscreen_state_impl);
com_fn!(dxgi_sc_get_fullscreen_state(this: *mut GuestComObject, p_fs: *mut i32, pp_tgt: *mut *mut GuestComObject) -> i32 => dxgi_swapchain_get_fullscreen_state_impl);
com_fn!(dxgi_sc_get_fullscreen_desc(this: *mut GuestComObject, p: *mut DxgiSwapChainFullscreenDesc) -> i32 => dxgi_swapchain_get_fullscreen_desc_impl);
com_fn!(dxgi_sc_get_hwnd(this: *mut GuestComObject, p: *mut u64) -> i32 => dxgi_swapchain_get_hwnd_impl);
com_fn!(dxgi_sc_set_bg_color(this: *mut GuestComObject, p: *const [f32; 4]) -> i32 => dxgi_swapchain_set_bg_color_impl);
com_fn!(dxgi_sc_get_bg_color(this: *mut GuestComObject, p: *mut [f32; 4]) -> i32 => dxgi_swapchain_get_bg_color_impl);
com_fn!(dxgi_sc_set_matrix(this: *mut GuestComObject, p: *const [f32; 6]) -> i32 => dxgi_swapchain_set_matrix_transform_impl);
com_fn!(dxgi_sc_get_matrix(this: *mut GuestComObject, p: *mut [f32; 6]) -> i32 => dxgi_swapchain_get_matrix_transform_impl);
com_fn!(dxgi_sc_resize_buffers(this: *mut GuestComObject, cnt: u32, w: u32, h: u32, fmt: u32, fl: u32) -> i32 => dxgi_swapchain_resize_buffers_impl);
com_fn!(dxgi_sc_get_bb_index(this: *mut GuestComObject) -> u32 => dxgi_swapchain_get_current_backbuffer_index_impl);
com_fn!(dxgi_sc_get_last_present(this: *mut GuestComObject, p: *mut u32) -> i32 => dxgi_swapchain_get_last_present_count_impl);
com_fn!(dxgi_sc_get_waitable_object(this: *mut GuestComObject) -> *mut c_void => dxgi_swapchain_get_frame_latency_waitable_object_impl);
com_fn!(dxgi_sc_get_containing_output(this: *mut GuestComObject, pp: *mut *mut GuestComObject) -> i32 => dxgi_swapchain_get_containing_output_impl);
com_fn!(dxgi_sc_check_color_space(this: *mut GuestComObject, cs: u32, p_sup: *mut u32) -> i32 => dxgi_swapchain_check_color_space_support_impl);
com_fn!(dxgi_sc_set_color_space1(this: *mut GuestComObject, cs: u32) -> i32 => dxgi_swapchain_set_color_space1_impl);
com_fn!(dxgi_sc_set_hdr_metadata(this: *mut GuestComObject, ty: u32, sz: u32, p: *const c_void) -> i32 => dxgi_swapchain_set_hdr_metadata_impl);
