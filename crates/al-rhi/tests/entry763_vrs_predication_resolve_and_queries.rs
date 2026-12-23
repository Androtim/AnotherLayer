//! Entry #763: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Variable Rate Shading (VRS) Tier 1 (`SetShadingRate` 1x1 / 2x2 / 4x4) + Tier 2
//!    (`SetShadingRateImage` attachment with per-tile 1x1 left / 2x2 right):
//!    Uses a fragment shader that writes a high-frequency checkerboard and atomically
//!    increments UAV invocation counters (`InterlockedAdd`) for total, left-half, and
//!    right-half fragment invocations. On RTX 4060 Ti (`VK_KHR_fragment_shading_rate`),
//!    proves reduced fragment invocations (`4096 -> 1024 -> 256` for `1x1 -> 2x2 -> 4x4`,
//!    and `2560 = 2048 + 512` for Tier 2 attachment) alongside exact coarse-block pixel
//!    uniformity. Gracefully reports adapter capabilities and verifies 1x1 fallback on
//!    adapters lacking VRS (e.g. Lavapipe).
//! 2. Predicated Rendering (`SetPredication` / `VK_EXT_conditional_rendering`) +
//!    Occlusion-Driven Culling:
//!    Renders an opaque depth blocker at `z = 0.25`, executes 3 non-binary
//!    `D3D12_QUERY_TYPE_OCCLUSION` queries (slot 0 occluded behind blocker = `0`, slot 1
//!    visible `16x16` = `256`, slot 2 visible `8x16` = `128`), resolves them into a GPU
//!    predicate buffer, then issues 5 tile draws testing `EQUAL_ZERO` and `NOT_EQUAL_ZERO`
//!    on both occluded and visible slots plus an unpredicated control draw. Verifies exact
//!    resolved sample counts (`[0, 256, 128]`) and exact rendered vs skipped tile colors.
//! 3. MSAA 4x Custom Resolve Modes (`AVERAGE` / `MIN` / `MAX` / `SAMPLE_ZERO` + sub-rect
//!    `ResolveSubresourceRegion` on both color and depth targets) + GPU Pipeline Statistics
//!    (`IAVertices`, `IAPrimitives`, `VSInvocations`, `PSInvocations`, `CSInvocations`) +
//!    Calibrated Timestamp Queries (`D3D12_QUERY_TYPE_TIMESTAMP` + `timestamp_frequency`).
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    ticks_to_ns, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget,
    D3d12ExecResolveMode, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_PIPELINE_STATISTICS_FIELD_COUNT, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_TIMESTAMP, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R8_UINT: u32 = 62;

const VK_FORMAT_R8_UINT: u32 = 13;
const VK_RESOLVE_MODE_SAMPLE_ZERO_BIT: u32 = 0x0000_0001;
const VK_RESOLVE_MODE_AVERAGE_BIT: u32 = 0x0000_0002;
const VK_RESOLVE_MODE_MIN_BIT: u32 = 0x0000_0004;
const VK_RESOLVE_MODE_MAX_BIT: u32 = 0x0000_0008;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PREDICATION: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;
const D3D12_PREDICATION_OP_NOT_EQUAL_ZERO: u32 = 1;

struct AdapterCaps {
    device_name: String,
    vrs_supported: bool,
    vrs_attachment: bool,
    vrs_r8_uint: bool,
    vrs_max_size: [u32; 2],
    vrs_min_tx: [u32; 2],
    vrs_max_tx: [u32; 2],
    conditional_rendering: bool,
    occlusion_precise: bool,
    sample_rate_shading: bool,
    depth_resolve_modes: u32,
    pipeline_stats: bool,
    timestamp_period_ns: f32,
}

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry763")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry763_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry763 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let (vrs_min_tx, vrs_max_tx, _) = vk_dev.fragment_shading_rate_attachment_texel_size_limits();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vrs_supported: vk_dev.supports_fragment_shading_rate(),
        vrs_attachment: vk_dev.supports_fragment_shading_rate_attachment(),
        vrs_r8_uint: vk_dev.supports_fsr_attachment_format(VK_FORMAT_R8_UINT),
        vrs_max_size: info.fragment_shading_rate_max_size,
        vrs_min_tx,
        vrs_max_tx,
        conditional_rendering: vk_dev.supports_conditional_rendering(),
        occlusion_precise: vk_dev.supports_occlusion_query_precise(),
        sample_rate_shading: vk_dev.supports_sample_rate_shading(),
        depth_resolve_modes: vk_dev.supported_depth_resolve_modes(),
        pipeline_stats: vk_dev.supports_pipeline_statistics_query(),
        timestamp_period_ns: info.timestamp_period_ns(),
    };
    eprintln!(
        "[entry763] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} vrs={} (att={}, r8={}, max={:?}) cond_render={} occ_precise={} sample_rate={} depth_resolve=0x{:x} pipe_stats={} ts_period_ns={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.vrs_supported,
        caps.vrs_attachment,
        caps.vrs_r8_uint,
        caps.vrs_max_size,
        caps.conditional_rendering,
        caps.occlusion_precise,
        caps.sample_rate_shading,
        caps.depth_resolve_modes,
        caps.pipeline_stats,
        caps.timestamp_period_ns,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, caps, cache_dir))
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

fn convert_bindings(bindings: &[DxbcSpirvBinding], offset: u32) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding.saturating_add(offset),
        })
        .collect()
}

fn compile_hlsl(
    source: &str,
    entry: &str,
    target: &str,
    shift_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: "entry763.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("compile_hlsl({entry}/{target}) failed: {e:?}"));
    let mut words = compiled.spirv.words;
    if shift_offset != 0 {
        shift_spirv_bindings(&mut words, shift_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv({entry}/{target}) failed: {e:?}"));
    let (opt_words, _) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv({entry}/{target}) failed: {e:?}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv({entry}/{target}) failed: {e:?}"));
    let bindings = convert_bindings(&compiled.bindings, shift_offset);
    (opt_words, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register)
        .map(|b| b.spirv_binding)
        .unwrap_or_else(|| {
            panic!("missing shader binding kind={kind} register={register} in {bindings:?}")
        })
}

fn slot_uav_buf(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 4,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn slot_tex2d_srv(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            dxgi_format: format,
        },
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: dsv_format != 0,
        depth_write: dsv_format != 0,
        depth_func: D3D12_COMPARISON_FUNC_ALWAYS,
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
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: if rtv_format != 0 { 1 } else { 0 },
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn find_rb(rbs: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    rbs.iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_u32_le(bytes: &[u8], index: usize) -> u32 {
    let off = index * 4;
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_u64_le(bytes: &[u8], index: usize) -> u64 {
    let off = index * 8;
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn read_f32_le(bytes: &[u8], index: usize) -> f32 {
    let off = index * 4;
    f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn cleanup_and_check_leaks(
    exec: &mut D3d12VkExecutor,
    res_ids: &[u64],
    query_heap_ids: &[u64],
    label: &str,
) {
    for &qid in query_heap_ids {
        exec.destroy_query_heap(qid);
    }
    for &id in res_ids {
        exec.destroy_resource(id);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();

    let (standby_before_trim, _) = exec.recycled_slab_stats();
    if standby_before_trim > 0 {
        let tight_snap = MemoryBudgetSnapshot {
            used_bytes: 600 * 1024 * 1024,
            budget_bytes: 512 * 1024 * 1024,
            external_process_bytes: 0,
            timestamp_ns: 0,
        };
        let tight_act = BudgetActuators {
            pressure_level: PressureLevel::Critical,
            smoothed_utilization: 1.17,
            throttle_factor: 1.0,
            transient_aliasing_bias: 1.0,
            idle_pool_retire_aggressiveness: 1.0,
            reported_budget_clamp_ratio: 0.75,
        };
        let _ = exec.trim_pools_under_pressure(&tight_act, &tight_snap);
    }
    let _ = exec.evict_resources(res_ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry763 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(ring.active_slab_count, 0, "{label}: active_slab_count leak");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_slab_bytes leak"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending_res_destroys leak"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slab_retires leak"
    );
}

// ============================================================================
// Test 1: Variable Rate Shading (VRS) Tier 1 (1x1 / 2x2 / 4x4) + Tier 2
//         Shading-Rate Attachment with UAV Fragment Invocation Atomic Proof
// ============================================================================

const HLSL_FULLSCREEN_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
};
VsOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

const HLSL_VRS_COUNTER_PS: &str = r#"
RWStructuredBuffer<uint> u_counters : register(u0);
struct PsIn {
    float4 pos : SV_Position;
};
float4 main(PsIn input) : SV_Target0 {
    uint2 p = uint2(input.pos.xy);
    uint dummy;
    InterlockedAdd(u_counters[0], 1u, dummy);
    if (p.x < 32u) {
        InterlockedAdd(u_counters[1], 1u, dummy);
    } else {
        InterlockedAdd(u_counters[2], 1u, dummy);
    }
    float rx = ((p.x & 1u) != 0u) ? 1.0 : 0.2;
    float gy = ((p.y & 1u) != 0u) ? 1.0 : 0.2;
    float bx = (((p.x >> 1u) & 1u) != 0u) ? 1.0 : 0.2;
    return float4(rx, gy, bx, 1.0);
}
"#;

#[test]
fn entry763_vrs_tier1_tier2_atomic_invocation_reduction() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("vrs") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = (W * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    const IMG_BYTES: u64 = (PITCH * H) as u64;
    const CNT_BYTES: u64 = 256;

    const ID_RT: u64 = 763_100;
    const ID_RT_RB: u64 = 763_101;
    const ID_CNT_UAV: u64 = 763_102;
    const ID_CNT_ZERO: u64 = 763_103;
    const ID_CNT_RB: u64 = 763_104;
    const ID_SRI_UPLOAD: u64 = 763_105;
    const ID_SRI_TEX: u64 = 763_106;
    const PSO_VRS: u64 = 763_150;

    let (vs_spv, _) = compile_hlsl(HLSL_FULLSCREEN_VS, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl(
        HLSL_VRS_COUNTER_PS,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let u_cnt_binding = find_binding(&ps_bindings, 4, 0);

    let pso = base_gfx_pso(
        PSO_VRS,
        vs_spv,
        ps_spv,
        ps_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let base_resources = vec![
        D3d12ExecResourceSpec {
            id: ID_RT,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RT_RB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: IMG_BYTES,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_CNT_UAV,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: CNT_BYTES,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_CNT_ZERO,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: CNT_BYTES,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_CNT_RB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: CNT_BYTES,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let mut created_res_ids = vec![ID_RT, ID_RT_RB, ID_CNT_UAV, ID_CNT_ZERO, ID_CNT_RB];

    let zeros = vec![0u8; CNT_BYTES as usize];

    let run_vrs_pass = |exec: &mut D3d12VkExecutor,
                        rate: (u32, u32),
                        combiners: [u32; 2],
                        sri: Option<u64>,
                        init_res: &[D3d12ExecResourceSpec],
                        init_pso: &[D3d12ExecGraphicsPsoSpec],
                        uploads: &[(u64, &[u8])]|
     -> (Vec<u8>, [u32; 3]) {
        let cmds = vec![
            D3d12ExecCommand::ResourceBarrier {
                resource_id: ID_CNT_UAV,
                before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                after: D3D12_RESOURCE_STATE_COPY_DEST,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: ID_CNT_UAV,
                dst_offset: 0,
                src_id: ID_CNT_ZERO,
                src_offset: 0,
                num_bytes: CNT_BYTES,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: ID_CNT_UAV,
                before: D3D12_RESOURCE_STATE_COPY_DEST,
                after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: ID_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetShadingRateImage(sri),
            D3d12ExecCommand::SetShadingRate {
                width: rate.0,
                height: rate.1,
                combiners,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_VRS,
                bindings: vec![slot_uav_buf(
                    u_cnt_binding,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_CNT_UAV,
                    CNT_BYTES,
                )],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetShadingRateImage(None),
            D3d12ExecCommand::ResourceBarrier {
                resource_id: ID_RT,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: ID_RT_RB,
                dst_offset: 0,
                row_pitch: PITCH,
                width: W,
                height: H,
                src_tex_id: ID_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: ID_CNT_UAV,
                before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: ID_CNT_RB,
                dst_offset: 0,
                src_id: ID_CNT_UAV,
                src_offset: 0,
                num_bytes: CNT_BYTES,
            },
        ];
        let res = exec
            .execute_batch(
                init_res,
                uploads,
                &[
                    (ID_RT_RB, IMG_BYTES as usize),
                    (ID_CNT_RB, CNT_BYTES as usize),
                ],
                init_pso,
                &[],
                &cmds,
                None,
            )
            .expect("VRS pass execute");
        let img = find_rb(&res.readback_buffers, ID_RT_RB).to_vec();
        let cnt_bytes = find_rb(&res.readback_buffers, ID_CNT_RB);
        let cnts = [
            read_u32_le(cnt_bytes, 0),
            read_u32_le(cnt_bytes, 1),
            read_u32_le(cnt_bytes, 2),
        ];
        (img, cnts)
    };

    let count_block_diffs = |img: &[u8], x0: u32, x1: u32, bw: u32, bh: u32| -> usize {
        let mut diffs = 0usize;
        for by in (0..H).step_by(bh as usize) {
            for bx in (x0..x1).step_by(bw as usize) {
                let base = read_rgba8(img, PITCH as usize, bx, by);
                for dy in 0..bh {
                    for dx in 0..bw {
                        if read_rgba8(img, PITCH as usize, bx + dx, by + dy) != base {
                            diffs += 1;
                        }
                    }
                }
            }
        }
        diffs
    };

    let count_horiz_adj_diffs = |img: &[u8], x0: u32, x1: u32| -> usize {
        let mut diffs = 0usize;
        for y in 0..H {
            for x in (x0..x1).step_by(2) {
                let p0 = read_rgba8(img, PITCH as usize, x, y);
                let p1 = read_rgba8(img, PITCH as usize, x + 1, y);
                if p0[0] != p1[0] {
                    diffs += 1;
                }
            }
        }
        diffs
    };

    // 1. Baseline 1x1 fine shading (both VRS and non-VRS adapters).
    let (img_1x1, cnt_1x1) = run_vrs_pass(
        &mut exec,
        (1, 1),
        [0, 0],
        None,
        &base_resources,
        &[pso],
        &[(ID_CNT_ZERO, &zeros)],
    );
    let hdiff_1x1 = count_horiz_adj_diffs(&img_1x1, 0, W);
    assert_eq!(cnt_1x1, [4096, 2048, 2048], "1x1 UAV invocation counts");
    assert_eq!(hdiff_1x1, 2048, "1x1 checkerboard horizontal transitions");

    // 2. Tier 1: 2x2 coarse shading.
    let (img_2x2, cnt_2x2) = run_vrs_pass(&mut exec, (2, 2), [0, 0], None, &[], &[], &[]);
    let block_diff_2x2 = count_block_diffs(&img_2x2, 0, W, 2, 2);

    // 3. Tier 1: 4x4 coarse shading.
    let (img_4x4, cnt_4x4) = run_vrs_pass(&mut exec, (4, 4), [0, 0], None, &[], &[], &[]);
    let block_diff_4x4 = count_block_diffs(&img_4x4, 0, W, 4, 4);

    eprintln!(
        "[entry763 vrs] `{}` tier1: 1x1={cnt_1x1:?} (hdiff={hdiff_1x1}) | 2x2={cnt_2x2:?} (2x2_intra_diffs={block_diff_2x2}) | 4x4={cnt_4x4:?} (4x4_intra_diffs={block_diff_4x4})",
        caps.device_name,
    );

    if caps.vrs_supported {
        if caps.vrs_max_size[0] >= 2 && caps.vrs_max_size[1] >= 2 {
            assert_eq!(
                cnt_2x2,
                [1024, 512, 512],
                "2x2 VRS must cut fragment invocations by 4x on {}",
                caps.device_name
            );
            assert_eq!(
                block_diff_2x2, 0,
                "2x2 VRS must produce uniform 2x2 coarse blocks"
            );
        }
        if caps.vrs_max_size[0] >= 4 && caps.vrs_max_size[1] >= 4 {
            assert_eq!(
                cnt_4x4,
                [256, 128, 128],
                "4x4 VRS must cut fragment invocations by 16x on {}",
                caps.device_name
            );
            assert_eq!(
                block_diff_4x4, 0,
                "4x4 VRS must produce uniform 4x4 coarse blocks"
            );
        }
    } else {
        // Fallback path on adapters without VK_KHR_fragment_shading_rate:
        // commands degrade cleanly to 1x1 without errors.
        assert_eq!(cnt_2x2, [4096, 2048, 2048], "non-VRS 2x2 fallback counts");
        assert_eq!(cnt_4x4, [4096, 2048, 2048], "non-VRS 4x4 fallback counts");
    }

    // 4. Tier 2: Shading Rate Attachment Image (left half 1x1, right half 2x2).
    if caps.vrs_attachment && caps.vrs_r8_uint {
        let tx_w = caps.vrs_min_tx[0].max(1).min(caps.vrs_max_tx[0].max(1));
        let tx_h = caps.vrs_min_tx[1].max(1).min(caps.vrs_max_tx[1].max(1));
        let sri_w = W.div_ceil(tx_w).max(1);
        let sri_h = H.div_ceil(tx_h).max(1);
        let sri_pitch = sri_w.next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let mut sri_bytes = vec![0u8; (sri_pitch * sri_h) as usize];
        for y in 0..sri_h {
            let row = (y * sri_pitch) as usize;
            for x in 0..sri_w {
                // 0x00 = 1x1 fine, 0x05 = 2x2 coarse.
                sri_bytes[row + x as usize] = if x < sri_w / 2 { 0x00 } else { 0x05 };
            }
        }
        let sri_resources = vec![
            D3d12ExecResourceSpec {
                id: ID_SRI_UPLOAD,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: sri_bytes.len().max(256) as u64,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: ID_SRI_TEX,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: sri_w,
                    height: sri_h,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R8_UINT,
                    is_depth: false,
                    is_rtv: false,
                },
                placed_heap: None,
            },
        ];
        created_res_ids.push(ID_SRI_UPLOAD);
        created_res_ids.push(ID_SRI_TEX);

        // Upload the shading rate attachment image.
        exec.execute_batch(
            &sri_resources,
            &[(ID_SRI_UPLOAD, &sri_bytes)],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: ID_SRI_TEX,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: ID_SRI_UPLOAD,
                src_offset: 0,
                row_pitch: sri_pitch,
                width: sri_w,
                height: sri_h,
                depth: 1,
            }],
            None,
        )
        .expect("upload shading rate attachment");

        // Combiners [0, 1] = [PASSTHROUGH, OVERRIDE]: attachment rate overrides 1x1 pipeline rate.
        let (img_t2, cnt_t2) =
            run_vrs_pass(&mut exec, (1, 1), [0, 1], Some(ID_SRI_TEX), &[], &[], &[]);
        let left_hdiff = count_horiz_adj_diffs(&img_t2, 0, W / 2);
        let right_2x2_diffs = count_block_diffs(&img_t2, W / 2, W, 2, 2);
        eprintln!(
            "[entry763 vrs] `{}` tier2 ({sri_w}x{sri_h} tiles, texel={tx_w}x{tx_h}): counts={cnt_t2:?} left_hdiff={left_hdiff} right_2x2_diffs={right_2x2_diffs}",
            caps.device_name,
        );
        assert_eq!(
            cnt_t2,
            [2560, 2048, 512],
            "Tier 2 attachment must invoke 2048 (1x1 left) + 512 (2x2 right) = 2560 fragments"
        );
        assert_eq!(left_hdiff, 1024, "Tier 2 left half must remain 1x1 fine");
        assert_eq!(
            right_2x2_diffs, 0,
            "Tier 2 right half must be 2x2 coarse uniform"
        );
    } else {
        eprintln!(
            "[entry763 vrs] `{}` tier2 skipped cleanly (attachment={}, r8_uint={})",
            caps.device_name, caps.vrs_attachment, caps.vrs_r8_uint
        );
    }

    cleanup_and_check_leaks(&mut exec, &created_res_ids, &[], "vrs");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Predicated Rendering (`SetPredication` / `VK_EXT_conditional_rendering`)
//         Driven by Exact `D3D12_QUERY_TYPE_OCCLUSION` Sample Counts
// ============================================================================

const HLSL_POS3_COL_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 col : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.col = input.col;
    return o;
}
"#;

const HLSL_COL_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

fn push_quad_verts(out: &mut Vec<f32>, rect: [f32; 4], dims: [f32; 2], z: f32, col: [f32; 4]) {
    let [x0_px, y0_px, x1_px, y1_px] = rect;
    let [w, h] = dims;
    let lx = (x0_px / w) * 2.0 - 1.0;
    let rx = (x1_px / w) * 2.0 - 1.0;
    let ty = 1.0 - (y0_px / h) * 2.0;
    let by = 1.0 - (y1_px / h) * 2.0;
    let pts = [
        [lx, ty, z],
        [rx, ty, z],
        [rx, by, z],
        [lx, ty, z],
        [rx, by, z],
        [lx, by, z],
    ];
    for p in pts {
        out.extend_from_slice(&p);
        out.extend_from_slice(&col);
    }
}

#[test]
fn entry763_predication_occlusion_driven_culling() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("predication") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = (W * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    const IMG_BYTES: u64 = (PITCH * H) as u64;
    const PRED_BYTES: u64 = 256;

    const ID_RT: u64 = 763_200;
    const ID_DSV: u64 = 763_201;
    const ID_VB: u64 = 763_202;
    const ID_PRED_BUF: u64 = 763_203;
    const ID_PRED_RB: u64 = 763_204;
    const ID_RT_RB: u64 = 763_205;
    const QH_OCC: u64 = 763_290;
    const PSO_DEPTH: u64 = 763_250;
    const PSO_COLOR: u64 = 763_251;

    let (vs_spv, _) = compile_hlsl(HLSL_POS3_COL_VS, "main", "vs_5_0", 0);
    let (ps_spv, _) = compile_hlsl(HLSL_COL_PS, "main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);

    let input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: 2, // DXGI_FORMAT_R32G32B32A32_FLOAT
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    let vs_inputs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];

    let mut pso_depth = base_gfx_pso(
        PSO_DEPTH,
        vs_spv.clone(),
        ps_spv.clone(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_depth.vs_inputs = vs_inputs.clone();
    pso_depth.input_elements = input_elements.clone();
    pso_depth.depth_enable = true;
    pso_depth.depth_write = true;
    pso_depth.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let mut pso_color = base_gfx_pso(
        PSO_COLOR,
        vs_spv,
        ps_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_color.vs_inputs = vs_inputs;
    pso_color.input_elements = input_elements;

    // Build vertex buffer (9 quads * 6 verts = 54 verts, 28 bytes/vert):
    // 0: full-screen depth blocker at z = 0.25
    // 1: occluded query quad (16x16 at z = 0.75) -> 0 samples
    // 2: visible query quad (16x16 at z = 0.10)  -> 256 samples
    // 3: visible query quad (8x16 at z = 0.10)   -> 128 samples
    // 4: Tile A (4..20, 4..20)   - EQUAL_ZERO on slot 0 (0)       -> SKIPPED
    // 5: Tile B (24..40, 4..20)  - EQUAL_ZERO on slot 1 (256)     -> RENDERED (red)
    // 6: Tile C (44..60, 4..20)  - NOT_EQUAL_ZERO on slot 0 (0)   -> RENDERED (green)
    // 7: Tile D (4..20, 32..48)  - NOT_EQUAL_ZERO on slot 2 (128) -> SKIPPED
    // 8: Tile E (24..40, 32..48) - unpredicated control           -> RENDERED (blue)
    let mut verts: Vec<f32> = Vec::new();
    let wf = W as f32;
    let hf = H as f32;
    push_quad_verts(
        &mut verts,
        [0.0, 0.0, wf, hf],
        [wf, hf],
        0.25,
        [0.5, 0.5, 0.5, 1.0],
    );
    push_quad_verts(
        &mut verts,
        [8.0, 8.0, 24.0, 24.0],
        [wf, hf],
        0.75,
        [1.0, 1.0, 0.0, 1.0],
    );
    push_quad_verts(
        &mut verts,
        [8.0, 8.0, 24.0, 24.0],
        [wf, hf],
        0.10,
        [0.0, 1.0, 1.0, 1.0],
    );
    push_quad_verts(
        &mut verts,
        [32.0, 8.0, 40.0, 24.0],
        [wf, hf],
        0.10,
        [1.0, 0.0, 1.0, 1.0],
    );

    push_quad_verts(
        &mut verts,
        [4.0, 4.0, 20.0, 20.0],
        [wf, hf],
        0.0,
        [1.0, 1.0, 0.0, 1.0],
    );
    push_quad_verts(
        &mut verts,
        [24.0, 4.0, 40.0, 20.0],
        [wf, hf],
        0.0,
        [1.0, 0.0, 0.0, 1.0],
    );
    push_quad_verts(
        &mut verts,
        [44.0, 4.0, 60.0, 20.0],
        [wf, hf],
        0.0,
        [0.0, 1.0, 0.0, 1.0],
    );
    push_quad_verts(
        &mut verts,
        [4.0, 32.0, 20.0, 48.0],
        [wf, hf],
        0.0,
        [1.0, 0.0, 1.0, 1.0],
    );
    push_quad_verts(
        &mut verts,
        [24.0, 32.0, 40.0, 48.0],
        [wf, hf],
        0.0,
        [0.0, 0.0, 1.0, 1.0],
    );

    let vb_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_le_bytes()).collect();
    const VERT_STRIDE: u32 = 28;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: ID_RT,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_DSV,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_D32_FLOAT,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_VB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len().next_multiple_of(256) as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_PRED_BUF,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: PRED_BYTES,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_PRED_RB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: PRED_BYTES,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RT_RB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: IMG_BYTES,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    exec.create_query_heap(QH_OCC, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 4)
        .expect("create occlusion query heap");

    let clear_col = [16.0 / 255.0, 16.0 / 255.0, 16.0 / 255.0, 1.0];
    let cmds = vec![
        // Pass 1: depth blocker + 3 occlusion queries.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_col,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, wf, hf, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, VERT_STRIDE)],
        },
        // Blocker at z = 0.25
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Query 0: occluded (z = 0.75) -> 0
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        // Query 1: visible 16x16 (z = 0.10) -> 256
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        // Query 2: visible 8x16 (z = 0.10) -> 128
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 2,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 2,
        },
        // Resolve occlusion counts into GPU predicate buffer + readback copy.
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            start_index: 0,
            num_queries: 3,
            dst_res_id: ID_PRED_BUF,
            aligned_dst_offset: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_PRED_BUF,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_PRED_RB,
            dst_offset: 0,
            src_id: ID_PRED_BUF,
            src_offset: 0,
            num_bytes: 24,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_PRED_BUF,
            before: D3D12_RESOURCE_STATE_COPY_SOURCE,
            after: D3D12_RESOURCE_STATE_PREDICATION,
        },
        // Pass 2: clear RT and execute 5 predicated/control tile draws.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_col,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, wf, hf, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, VERT_STRIDE)],
        },
        // Tile A: EQUAL_ZERO on occluded slot 0 (value 0) -> SKIPPED
        D3d12ExecCommand::SetPredication {
            buffer_res_id: ID_PRED_BUF,
            offset: 0,
            op: D3D12_PREDICATION_OP_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_COLOR,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        // Tile B: EQUAL_ZERO on visible slot 1 (value 256) -> RENDERED (red)
        D3d12ExecCommand::SetPredication {
            buffer_res_id: ID_PRED_BUF,
            offset: 8,
            op: D3D12_PREDICATION_OP_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_COLOR,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 30,
            first_instance: 0,
        },
        // Tile C: NOT_EQUAL_ZERO on occluded slot 0 (value 0) -> RENDERED (green)
        D3d12ExecCommand::SetPredication {
            buffer_res_id: ID_PRED_BUF,
            offset: 0,
            op: D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_COLOR,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 36,
            first_instance: 0,
        },
        // Tile D: NOT_EQUAL_ZERO on visible slot 2 (value 128) -> SKIPPED
        D3d12ExecCommand::SetPredication {
            buffer_res_id: ID_PRED_BUF,
            offset: 16,
            op: D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_COLOR,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 42,
            first_instance: 0,
        },
        // Tile E: predication disabled -> RENDERED (blue)
        D3d12ExecCommand::SetPredication {
            buffer_res_id: 0,
            offset: 0,
            op: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_COLOR,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 48,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RT_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[(ID_VB, &vb_bytes)],
            &[(ID_PRED_RB, 24), (ID_RT_RB, IMG_BYTES as usize)],
            &[pso_depth, pso_color],
            &[],
            &cmds,
            None,
        )
        .expect("predication batch execute");

    let pred_rb = find_rb(&res.readback_buffers, ID_PRED_RB);
    let q0 = read_u64_le(pred_rb, 0);
    let q1 = read_u64_le(pred_rb, 1);
    let q2 = read_u64_le(pred_rb, 2);
    let img = find_rb(&res.readback_buffers, ID_RT_RB);

    let tile_a = read_rgba8(img, PITCH as usize, 12, 12);
    let tile_b = read_rgba8(img, PITCH as usize, 32, 12);
    let tile_c = read_rgba8(img, PITCH as usize, 52, 12);
    let tile_d = read_rgba8(img, PITCH as usize, 12, 40);
    let tile_e = read_rgba8(img, PITCH as usize, 32, 40);

    eprintln!(
        "[entry763 predication] `{}` occ_counts=[{q0}, {q1}, {q2}] tiles: A={tile_a:?} B={tile_b:?} C={tile_c:?} D={tile_d:?} E={tile_e:?}",
        caps.device_name,
    );

    assert_eq!(q0, 0, "occluded quad must pass 0 samples");
    if caps.occlusion_precise {
        assert_eq!(q1, 256, "16x16 visible quad must pass exactly 256 samples");
        assert_eq!(q2, 128, "8x16 visible quad must pass exactly 128 samples");
    } else {
        assert!(q1 > 0, "visible quad 1 must pass > 0 samples");
        assert!(q2 > 0, "visible quad 2 must pass > 0 samples");
    }

    let clear_px = [16u8, 16, 16, 255];
    assert_eq!(
        tile_b,
        [255, 0, 0, 255],
        "Tile B (visible EQUAL_ZERO) must render red"
    );
    assert_eq!(
        tile_c,
        [0, 255, 0, 255],
        "Tile C (occluded NOT_EQUAL_ZERO) must render green"
    );
    assert_eq!(
        tile_e,
        [0, 0, 255, 255],
        "Tile E (unpredicated control) must render blue"
    );

    if caps.conditional_rendering {
        assert_eq!(
            tile_a, clear_px,
            "Tile A (occluded EQUAL_ZERO) must be skipped on GPU"
        );
        assert_eq!(
            tile_d, clear_px,
            "Tile D (visible NOT_EQUAL_ZERO) must be skipped on GPU"
        );
        // Verify every pixel inside Tile A and Tile D stayed at clear color.
        for y in 4..20 {
            for x in 4..20 {
                assert_eq!(read_rgba8(img, PITCH as usize, x, y), clear_px);
            }
        }
        for y in 32..48 {
            for x in 4..20 {
                assert_eq!(read_rgba8(img, PITCH as usize, x, y), clear_px);
            }
        }
    }

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_RT, ID_DSV, ID_VB, ID_PRED_BUF, ID_PRED_RB, ID_RT_RB],
        &[QH_OCC],
        "predication",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: MSAA 4x Custom Resolve Modes (MIN / MAX / AVERAGE / SAMPLE_ZERO +
//         Sub-Rect ResolveSubresourceRegion) + Pipeline Statistics + Timestamps
// ============================================================================

const HLSL_MSAA_PER_SAMPLE_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    uint sample_idx : SV_SampleIndex;
};
struct PsOut {
    float4 col : SV_Target0;
    float depth : SV_Depth;
};
PsOut main(PsIn input) {
    PsOut o;
    if (input.sample_idx == 0u) {
        o.col = float4(40.0 / 255.0, 80.0 / 255.0, 120.0 / 255.0, 1.0);
        o.depth = 0.25;
    } else if (input.sample_idx == 1u) {
        o.col = float4(80.0 / 255.0, 120.0 / 255.0, 160.0 / 255.0, 1.0);
        o.depth = 0.50;
    } else if (input.sample_idx == 2u) {
        o.col = float4(120.0 / 255.0, 160.0 / 255.0, 200.0 / 255.0, 1.0);
        o.depth = 0.75;
    } else {
        o.col = float4(160.0 / 255.0, 200.0 / 255.0, 240.0 / 255.0, 1.0);
        o.depth = 0.125;
    }
    return o;
}
"#;

const HLSL_DUMP_DEPTH_CS: &str = r#"
Texture2D<float> t_depth : register(t0);
RWStructuredBuffer<float> u_out : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x < 32u && dtid.y < 32u) {
        u_out[dtid.y * 32u + dtid.x] = t_depth.Load(int3(dtid.xy, 0));
    }
}
"#;

const HLSL_STATS_CS: &str = r#"
RWStructuredBuffer<uint> u_buf : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.y * 32u + dtid.x;
    u_buf[idx] = idx ^ 0xA5A5u;
}
"#;

#[test]
fn entry763_msaa_resolve_modes_pipeline_stats_and_timestamps() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("resolve_stats_ts") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const COL_PITCH: u32 = (W * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    const COL_BYTES: u64 = (COL_PITCH * H) as u64;
    const DEPTH_DUMP_BYTES: u64 = (W * H * 4) as u64;
    const CS_OUT_BYTES: u64 = 512 * 4;

    const ID_MSAA_COL: u64 = 763_300;
    const ID_MSAA_DEPTH: u64 = 763_301;
    const ID_COL_AVG: u64 = 763_302;
    const ID_COL_SUB: u64 = 763_303;
    const ID_DEPTH_MIN: u64 = 763_304;
    const ID_DEPTH_MAX: u64 = 763_305;
    const ID_DEPTH_S0: u64 = 763_306;
    const ID_DEPTH_AVG: u64 = 763_307;
    const ID_DEPTH_SUB: u64 = 763_308;

    const ID_COL_AVG_RB: u64 = 763_310;
    const ID_COL_SUB_RB: u64 = 763_311;
    const ID_DUMP_MIN: u64 = 763_312;
    const ID_DUMP_MAX: u64 = 763_313;
    const ID_DUMP_S0: u64 = 763_314;
    const ID_DUMP_AVG: u64 = 763_315;
    const ID_DUMP_SUB: u64 = 763_316;
    const ID_DUMP_MIN_RB: u64 = 763_322;
    const ID_DUMP_MAX_RB: u64 = 763_323;
    const ID_DUMP_S0_RB: u64 = 763_324;
    const ID_DUMP_AVG_RB: u64 = 763_325;
    const ID_DUMP_SUB_RB: u64 = 763_326;

    const ID_STATS_RT: u64 = 763_330;
    const ID_STATS_VB: u64 = 763_331;
    const ID_STATS_CS_UAV: u64 = 763_332;
    const ID_STATS_RB: u64 = 763_333;
    const ID_TS_RB: u64 = 763_334;

    const QH_STATS: u64 = 763_390;
    const QH_TS: u64 = 763_391;

    const PSO_MSAA: u64 = 763_350;
    const PSO_DUMP_CS: u64 = 763_351;
    const PSO_STATS_GFX: u64 = 763_352;
    const PSO_STATS_CS: u64 = 763_353;

    let (vs_fs_spv, _) = compile_hlsl(HLSL_FULLSCREEN_VS, "main", "vs_5_0", 0);
    let (ps_msaa_spv, _) = compile_hlsl(
        HLSL_MSAA_PER_SAMPLE_PS,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_dump_spv, cs_dump_bindings) = compile_hlsl(HLSL_DUMP_DEPTH_CS, "main", "cs_5_0", 0);
    let (vs_quad_spv, _) = compile_hlsl(HLSL_POS3_COL_VS, "main", "vs_5_0", 0);
    let (ps_quad_spv, _) = compile_hlsl(HLSL_COL_PS, "main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (cs_stats_spv, cs_stats_bindings) = compile_hlsl(HLSL_STATS_CS, "main", "cs_5_0", 0);

    let dump_t_bind = find_binding(&cs_dump_bindings, 1, 0);
    let dump_u_bind = find_binding(&cs_dump_bindings, 4, 0);
    let stats_u_bind = find_binding(&cs_stats_bindings, 4, 0);

    let mut pso_msaa = base_gfx_pso(
        PSO_MSAA,
        vs_fs_spv,
        ps_msaa_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_msaa.sample_count = 4;
    pso_msaa.depth_enable = true;
    pso_msaa.depth_write = true;
    pso_msaa.depth_func = D3D12_COMPARISON_FUNC_ALWAYS;

    let mut pso_stats_gfx = base_gfx_pso(
        PSO_STATS_GFX,
        vs_quad_spv,
        ps_quad_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_stats_gfx.vs_inputs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];
    pso_stats_gfx.input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: 2,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    let pso_dump_cs = D3d12ExecComputePsoSpec {
        id: PSO_DUMP_CS,
        cs_spirv: cs_dump_spv,
        bindings: cs_dump_bindings,
    };
    let pso_stats_cs = D3d12ExecComputePsoSpec {
        id: PSO_STATS_CS,
        cs_spirv: cs_stats_spv,
        bindings: cs_stats_bindings,
    };

    let mut quad_verts: Vec<f32> = Vec::new();
    push_quad_verts(
        &mut quad_verts,
        [0.0, 0.0, W as f32, H as f32],
        [W as f32, H as f32],
        0.5,
        [0.25, 0.75, 0.5, 1.0],
    );
    let quad_vb_bytes: Vec<u8> = quad_verts.iter().flat_map(|f| f.to_le_bytes()).collect();

    let mk_depth_1x = |id: u64| D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width: W,
            height: H,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_D32_FLOAT,
            is_depth: true,
            is_rtv: false,
        },
        placed_heap: None,
    };
    let mk_buf = |id: u64, size: u64, is_upload: bool, is_readback: bool| D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: size.max(256),
            is_upload,
            is_readback,
        },
        placed_heap: None,
    };

    let resources = vec![
        D3d12ExecResourceSpec {
            id: ID_MSAA_COL,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_count: 4,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_MSAA_DEPTH,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_D32_FLOAT,
                sample_count: 4,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_COL_AVG,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_COL_SUB,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        mk_depth_1x(ID_DEPTH_MIN),
        mk_depth_1x(ID_DEPTH_MAX),
        mk_depth_1x(ID_DEPTH_S0),
        mk_depth_1x(ID_DEPTH_AVG),
        mk_depth_1x(ID_DEPTH_SUB),
        mk_buf(ID_COL_AVG_RB, COL_BYTES, false, true),
        mk_buf(ID_COL_SUB_RB, COL_BYTES, false, true),
        mk_buf(ID_DUMP_MIN, DEPTH_DUMP_BYTES, false, false),
        mk_buf(ID_DUMP_MAX, DEPTH_DUMP_BYTES, false, false),
        mk_buf(ID_DUMP_S0, DEPTH_DUMP_BYTES, false, false),
        mk_buf(ID_DUMP_AVG, DEPTH_DUMP_BYTES, false, false),
        mk_buf(ID_DUMP_SUB, DEPTH_DUMP_BYTES, false, false),
        mk_buf(ID_DUMP_MIN_RB, DEPTH_DUMP_BYTES, false, true),
        mk_buf(ID_DUMP_MAX_RB, DEPTH_DUMP_BYTES, false, true),
        mk_buf(ID_DUMP_S0_RB, DEPTH_DUMP_BYTES, false, true),
        mk_buf(ID_DUMP_AVG_RB, DEPTH_DUMP_BYTES, false, true),
        mk_buf(ID_DUMP_SUB_RB, DEPTH_DUMP_BYTES, false, true),
        D3d12ExecResourceSpec {
            id: ID_STATS_RT,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        mk_buf(
            ID_STATS_VB,
            quad_vb_bytes.len().next_multiple_of(256) as u64,
            true,
            false,
        ),
        mk_buf(ID_STATS_CS_UAV, CS_OUT_BYTES, false, false),
        mk_buf(
            ID_STATS_RB,
            D3D12_PIPELINE_STATISTICS_STRIDE_BYTES * 2,
            false,
            true,
        ),
        mk_buf(ID_TS_RB, 32, false, true),
    ];
    let all_res_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    exec.create_query_heap(QH_STATS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 2)
        .expect("create pipeline statistics query heap");
    exec.create_query_heap(QH_TS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4)
        .expect("create timestamp query heap");

    let has_min = (caps.depth_resolve_modes & VK_RESOLVE_MODE_MIN_BIT) != 0;
    let has_max = (caps.depth_resolve_modes & VK_RESOLVE_MODE_MAX_BIT) != 0;
    let has_avg = (caps.depth_resolve_modes & VK_RESOLVE_MODE_AVERAGE_BIT) != 0;
    let has_s0 = (caps.depth_resolve_modes & VK_RESOLVE_MODE_SAMPLE_ZERO_BIT) != 0;

    let mut cmds = vec![
        // Timestamp 0: start of frame work.
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        },
        // Pre-clear sub-rect targets to known sentinel values so we can prove outside pixels are untouched.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_COL_SUB,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DEPTH_SUB,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        // Render 4x MSAA color + depth with distinct per-sample values.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_MSAA_COL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_MSAA_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MSAA_COL, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_MSAA_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Color full AVERAGE resolve + sub-rect AVERAGE resolve with distinct src/dst offsets.
        D3d12ExecCommand::ResolveSubresource {
            dst_id: ID_COL_AVG,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: ID_MSAA_COL,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: ID_COL_SUB,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [12, 8],
            src_id: ID_MSAA_COL,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [4, 4],
            extent: [12, 12],
            mode: D3d12ExecResolveMode::Average,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_COL_AVG,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_COL_AVG_RB,
            dst_offset: 0,
            row_pitch: COL_PITCH,
            width: W,
            height: H,
            src_tex_id: ID_COL_AVG,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_COL_SUB,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_COL_SUB_RB,
            dst_offset: 0,
            row_pitch: COL_PITCH,
            width: W,
            height: H,
            src_tex_id: ID_COL_SUB,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let mut push_depth_resolve_and_dump =
        |dst_tex: u64,
         dump_uav: u64,
         dump_rb: u64,
         offset: [u32; 2],
         extent: [u32; 2],
         mode: D3d12ExecResolveMode| {
            cmds.push(D3d12ExecCommand::ResolveSubresourceRegion {
                dst_id: dst_tex,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: offset,
                src_id: ID_MSAA_DEPTH,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: offset,
                extent,
                mode,
            });
            cmds.push(D3d12ExecCommand::ResourceBarrier {
                resource_id: dst_tex,
                before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
                after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            });
            cmds.push(D3d12ExecCommand::Dispatch {
                pso_id: PSO_DUMP_CS,
                bindings: vec![
                    slot_tex2d_srv(
                        dump_t_bind,
                        SHADER_STAGE_COMPUTE_BIT,
                        dst_tex,
                        DXGI_FORMAT_R32_FLOAT,
                    ),
                    slot_uav_buf(
                        dump_u_bind,
                        SHADER_STAGE_COMPUTE_BIT,
                        dump_uav,
                        DEPTH_DUMP_BYTES,
                    ),
                ],
                x: W / 8,
                y: H / 8,
                z: 1,
            });
            cmds.push(D3d12ExecCommand::ResourceBarrier {
                resource_id: dump_uav,
                before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            });
            cmds.push(D3d12ExecCommand::CopyBufferRegion {
                dst_id: dump_rb,
                dst_offset: 0,
                src_id: dump_uav,
                src_offset: 0,
                num_bytes: DEPTH_DUMP_BYTES,
            });
        };

    if has_min {
        push_depth_resolve_and_dump(
            ID_DEPTH_MIN,
            ID_DUMP_MIN,
            ID_DUMP_MIN_RB,
            [0, 0],
            [W, H],
            D3d12ExecResolveMode::Min,
        );
        push_depth_resolve_and_dump(
            ID_DEPTH_SUB,
            ID_DUMP_SUB,
            ID_DUMP_SUB_RB,
            [8, 8],
            [16, 16],
            D3d12ExecResolveMode::Min,
        );
    }
    if has_max {
        push_depth_resolve_and_dump(
            ID_DEPTH_MAX,
            ID_DUMP_MAX,
            ID_DUMP_MAX_RB,
            [0, 0],
            [W, H],
            D3d12ExecResolveMode::Max,
        );
    }
    if has_s0 {
        push_depth_resolve_and_dump(
            ID_DEPTH_S0,
            ID_DUMP_S0,
            ID_DUMP_S0_RB,
            [0, 0],
            [W, H],
            D3d12ExecResolveMode::SampleZero,
        );
    }
    if has_avg {
        push_depth_resolve_and_dump(
            ID_DEPTH_AVG,
            ID_DUMP_AVG,
            ID_DUMP_AVG_RB,
            [0, 0],
            [W, H],
            D3d12ExecResolveMode::Average,
        );
    }

    // Timestamp 1: after MSAA renders & resolves, before Pipeline Statistics pass.
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_TS,
        query_type: D3D12_QUERY_TYPE_TIMESTAMP,
        index: 1,
    });

    // Pipeline Statistics Query 0: 2-triangle quad (6 vertices, 2 primitives, 32x32 = 1024 pixels).
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_STATS_RT,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_STATS_RT, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0, 0, W as i32, H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(ID_STATS_VB, 0, 28)],
    });
    cmds.push(D3d12ExecCommand::BeginQuery {
        query_heap_id: QH_STATS,
        query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
        index: 0,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_STATS_GFX,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_STATS,
        query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
        index: 0,
    });

    // Pipeline Statistics Query 1: Compute dispatch(4, 2, 1) * [8, 8, 1] = 512 CSInvocations.
    cmds.push(D3d12ExecCommand::BeginQuery {
        query_heap_id: QH_STATS,
        query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
        index: 1,
    });
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_STATS_CS,
        bindings: vec![slot_uav_buf(
            stats_u_bind,
            SHADER_STAGE_COMPUTE_BIT,
            ID_STATS_CS_UAV,
            CS_OUT_BYTES,
        )],
        x: 4,
        y: 2,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_STATS,
        query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
        index: 1,
    });

    // Timestamp 2: end of GPU work.
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: QH_TS,
        query_type: D3D12_QUERY_TYPE_TIMESTAMP,
        index: 2,
    });

    // Resolve pipeline statistics and timestamps into readback buffers.
    cmds.push(D3d12ExecCommand::ResolveQueryData {
        query_heap_id: QH_STATS,
        query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
        start_index: 0,
        num_queries: 2,
        dst_res_id: ID_STATS_RB,
        aligned_dst_offset: 0,
    });
    cmds.push(D3d12ExecCommand::ResolveQueryData {
        query_heap_id: QH_TS,
        query_type: D3D12_QUERY_TYPE_TIMESTAMP,
        start_index: 0,
        num_queries: 3,
        dst_res_id: ID_TS_RB,
        aligned_dst_offset: 0,
    });

    let mut readbacks = vec![
        (ID_COL_AVG_RB, COL_BYTES as usize),
        (ID_COL_SUB_RB, COL_BYTES as usize),
        (
            ID_STATS_RB,
            (D3D12_PIPELINE_STATISTICS_STRIDE_BYTES * 2) as usize,
        ),
        (ID_TS_RB, 24),
    ];
    if has_min {
        readbacks.push((ID_DUMP_MIN_RB, DEPTH_DUMP_BYTES as usize));
        readbacks.push((ID_DUMP_SUB_RB, DEPTH_DUMP_BYTES as usize));
    }
    if has_max {
        readbacks.push((ID_DUMP_MAX_RB, DEPTH_DUMP_BYTES as usize));
    }
    if has_s0 {
        readbacks.push((ID_DUMP_S0_RB, DEPTH_DUMP_BYTES as usize));
    }
    if has_avg {
        readbacks.push((ID_DUMP_AVG_RB, DEPTH_DUMP_BYTES as usize));
    }

    let res = exec
        .execute_batch(
            &resources,
            &[(ID_STATS_VB, &quad_vb_bytes)],
            &readbacks,
            &[pso_msaa, pso_stats_gfx],
            &[pso_dump_cs, pso_stats_cs],
            &cmds,
            None,
        )
        .expect("msaa resolve + pipeline stats + timestamps execute");

    // 1. Verify color full AVERAGE + sub-rect AVERAGE resolve.
    let col_avg = find_rb(&res.readback_buffers, ID_COL_AVG_RB);
    let col_sub = find_rb(&res.readback_buffers, ID_COL_SUB_RB);
    let expected_col = if caps.sample_rate_shading {
        [100u8, 140, 180, 255]
    } else {
        read_rgba8(col_avg, COL_PITCH as usize, 0, 0)
    };
    let mut col_exact_matches = 0usize;
    for y in 0..H {
        for x in 0..W {
            let p = read_rgba8(col_avg, COL_PITCH as usize, x, y);
            for c in 0..4 {
                assert!(
                    p[c].abs_diff(expected_col[c]) <= 1,
                    "color avg mismatch at ({x},{y}) ch={c}: got={p:?} exp={expected_col:?}"
                );
            }
            if p == expected_col {
                col_exact_matches += 1;
            }
        }
    }
    let sentinel_col = [10u8, 20, 30, 255];
    for y in 0..H {
        for x in 0..W {
            let p = read_rgba8(col_sub, COL_PITCH as usize, x, y);
            let inside = (12..24).contains(&x) && (8..20).contains(&y);
            if inside {
                for c in 0..4 {
                    assert!(
                        p[c].abs_diff(expected_col[c]) <= 1,
                        "color sub-rect inside mismatch at ({x},{y}): got={p:?} exp={expected_col:?}"
                    );
                }
            } else {
                assert_eq!(
                    p, sentinel_col,
                    "color sub-rect outside modified at ({x},{y}): got={p:?}"
                );
            }
        }
    }

    // 2. Verify depth MIN / MAX / SAMPLE_ZERO / AVERAGE + sub-rect MIN resolve bit-exact.
    if caps.sample_rate_shading {
        if has_min {
            let rb = find_rb(&res.readback_buffers, ID_DUMP_MIN_RB);
            for i in 0..(W * H) as usize {
                assert_eq!(
                    read_f32_le(rb, i).to_bits(),
                    0.125f32.to_bits(),
                    "depth MIN mismatch at texel {i}"
                );
            }
            let sub_rb = find_rb(&res.readback_buffers, ID_DUMP_SUB_RB);
            for y in 0..H {
                for x in 0..W {
                    let v = read_f32_le(sub_rb, (y * W + x) as usize);
                    let exp = if (8..24).contains(&x) && (8..24).contains(&y) {
                        0.125f32
                    } else {
                        1.0f32
                    };
                    assert_eq!(
                        v.to_bits(),
                        exp.to_bits(),
                        "depth sub-rect MIN mismatch at ({x},{y}): got={v} exp={exp}"
                    );
                }
            }
        }
        if has_max {
            let rb = find_rb(&res.readback_buffers, ID_DUMP_MAX_RB);
            for i in 0..(W * H) as usize {
                assert_eq!(
                    read_f32_le(rb, i).to_bits(),
                    0.75f32.to_bits(),
                    "depth MAX mismatch at texel {i}"
                );
            }
        }
        if has_s0 {
            let rb = find_rb(&res.readback_buffers, ID_DUMP_S0_RB);
            for i in 0..(W * H) as usize {
                assert_eq!(
                    read_f32_le(rb, i).to_bits(),
                    0.25f32.to_bits(),
                    "depth SAMPLE_ZERO mismatch at texel {i}"
                );
            }
        }
        if has_avg {
            let rb = find_rb(&res.readback_buffers, ID_DUMP_AVG_RB);
            for i in 0..(W * H) as usize {
                let v = read_f32_le(rb, i);
                assert!(
                    (v - 0.40625f32).abs() <= 1e-6,
                    "depth AVERAGE mismatch at texel {i}: got={v} exp=0.40625"
                );
            }
        }
    }

    // 3. Verify Pipeline Statistics (Graphics + Compute).
    let stats_rb = find_rb(&res.readback_buffers, ID_STATS_RB);
    let mut gfx_stats = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
    let mut cs_stats = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
    for i in 0..D3D12_PIPELINE_STATISTICS_FIELD_COUNT {
        gfx_stats[i] = read_u64_le(stats_rb, i);
        cs_stats[i] = read_u64_le(stats_rb, D3D12_PIPELINE_STATISTICS_FIELD_COUNT + i);
    }
    eprintln!(
        "[entry763 stats] `{}` gfx=(IAV={}, IAP={}, VS={}, PS={}, CS={}) cs=(IAV={}, IAP={}, VS={}, PS={}, CS={})",
        caps.device_name,
        gfx_stats[0],
        gfx_stats[1],
        gfx_stats[2],
        gfx_stats[7],
        gfx_stats[10],
        cs_stats[0],
        cs_stats[1],
        cs_stats[2],
        cs_stats[7],
        cs_stats[10],
    );
    if caps.pipeline_stats {
        assert_eq!(gfx_stats[0], 6, "IAVertices must be 6 for 2-triangle quad");
        assert_eq!(
            gfx_stats[1], 2,
            "IAPrimitives must be 2 for 2-triangle quad"
        );
        assert_eq!(gfx_stats[2], 6, "VSInvocations must be 6");
        assert!(
            gfx_stats[7] >= 1024,
            "PSInvocations must be >= 1024 for 32x32 quad, got {}",
            gfx_stats[7]
        );
        assert_eq!(
            gfx_stats[10], 0,
            "CSInvocations must be 0 during graphics pass"
        );

        assert_eq!(cs_stats[0], 0, "IAVertices must be 0 during compute pass");
        assert_eq!(cs_stats[1], 0, "IAPrimitives must be 0 during compute pass");
        assert_eq!(
            cs_stats[2], 0,
            "VSInvocations must be 0 during compute pass"
        );
        assert_eq!(
            cs_stats[7], 0,
            "PSInvocations must be 0 during compute pass"
        );
        assert_eq!(
            cs_stats[10], 512,
            "CSInvocations must be 512 for Dispatch(4,2,1) * [8,8,1]"
        );
    }

    // 4. Verify Calibrated Timestamps.
    let ts_rb = find_rb(&res.readback_buffers, ID_TS_RB);
    let t0 = read_u64_le(ts_rb, 0);
    let t1 = read_u64_le(ts_rb, 1);
    let t2 = read_u64_le(ts_rb, 2);
    let freq = exec.timestamp_frequency(D3d12ExecQueueKind::Direct);
    let valid_bits = exec.queue_timestamp_valid_bits(D3d12ExecQueueKind::Direct);
    let dt_total_ns = ticks_to_ns(t0, t2, caps.timestamp_period_ns, valid_bits);
    let dt_msaa_ns = ticks_to_ns(t0, t1, caps.timestamp_period_ns, valid_bits);
    let dt_stats_ns = ticks_to_ns(t1, t2, caps.timestamp_period_ns, valid_bits);
    eprintln!(
        "[entry763 resolve+ts] `{}` col_exact={col_exact_matches}/1024 depth_modes=(min={has_min},max={has_max},s0={has_s0},avg={has_avg}) ts=({t0}, {t1}, {t2}) freq={freq}Hz valid_bits={valid_bits} dt_msaa_ns={dt_msaa_ns:.1} dt_stats_ns={dt_stats_ns:.1} dt_total_ns={dt_total_ns:.1}",
        caps.device_name,
    );
    assert!(freq > 0, "timestamp frequency must be > 0");
    if valid_bits > 0 {
        assert!(t1 >= t0, "timestamps must be monotonic: t0={t0} t1={t1}");
        assert!(t2 >= t1, "timestamps must be monotonic: t1={t1} t2={t2}");
        assert!(
            dt_total_ns.is_finite() && dt_total_ns >= 0.0,
            "total timestamp delta must be finite and non-negative"
        );
    }

    cleanup_and_check_leaks(
        &mut exec,
        &all_res_ids,
        &[QH_STATS, QH_TS],
        "resolve_stats_ts",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
