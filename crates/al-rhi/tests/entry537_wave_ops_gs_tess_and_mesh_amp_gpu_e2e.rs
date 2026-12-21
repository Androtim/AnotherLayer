//! Entry #537: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. SM 6.6 wave/subgroup intrinsics (`WaveGetLaneCount`, `WaveGetLaneIndex`,
//!    `WaveActiveSum`, `WaveActiveMin`, `WaveActiveMax`, `WaveActiveBitOr`,
//!    `WaveActiveBallot`, `WavePrefixSum`, `WaveReadLaneFirst`, `WaveReadLaneAt`,
//!    `QuadReadAcrossX`, `QuadReadAcrossY`, `QuadReadAcrossDiagonal`) plus
//!    `groupshared` atomic reductions (`InterlockedAdd`, `InterlockedMin`,
//!    `InterlockedMax`, `InterlockedCompareExchange`) verified across all 64 lanes.
//! 2. Geometry shader (`vs` + `gs` + `ps`, expanding 4 point primitives into 4
//!    non-overlapping colored quads via `TriangleStream::Append`, `RestartStrip`,
//!    and per-primitive attributes) and hardware quad tessellation (`vs` + `hs` +
//!    `ds` + `ps`, `quad` domain, `integer` partitioning, `tessfactor = 4.0`,
//!    color from `SV_DomainLocation`) on a `64x64 RGBA8_UNORM` target.
//! 3. Amplification + Mesh shader pipeline (`as_6_5` + `ms_6_5` + `ps_6_6`) with
//!    payload filtering, `DispatchMesh(4, 1, 1, payload)`, `SetMeshOutputCounts(4, 2)`,
//!    4 distinct colored quadrant quads, and `D32_FLOAT` depth testing/rejection
//!    on a `64x64 RGBA8_UNORM` target.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    AS_SPIRV_BINDING_OFFSET, DS_SPIRV_BINDING_OFFSET, GS_SPIRV_BINDING_OFFSET,
    HS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST: u32 = 36;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_BIT_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_BIT_EXT: u32 = 0x80;

const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;
const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry537")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry537_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    has_gs: bool,
    has_tess: bool,
    max_cp: u32,
    has_mesh: bool,
    has_task: bool,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry537 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        has_gs: vk_dev.supports_geometry_shader(),
        has_tess: vk_dev.supports_tessellation_shader(),
        max_cp: vk_dev.max_tessellation_patch_size(),
        has_mesh: vk_dev.supports_mesh_shader(),
        has_task: vk_dev.supports_task_shader(),
    };
    eprintln!(
        "[entry537] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} sg={} gs={} tess={} (max_cp={}) mesh={} task={}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        vk_dev.subgroup_size(),
        caps.has_gs,
        caps.has_tess,
        caps.max_cp,
        caps.has_mesh,
        caps.has_task,
    );
    let cache_dir = temp_cache_dir(label);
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

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        for b in *list {
            if !out.iter().any(|e: &D3d12ExecShaderBindingSpec| {
                e.spirv_binding == b.spirv_binding && e.kind == b.kind
            }) {
                out.push(*b);
            }
        }
    }
    out
}

fn compile_hlsl_opt(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
    binding_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name,
            entry_point,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed for {source_name} ({target}): {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt1, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).unwrap_or_else(|e| {
        panic!("second optimize_spirv_with_stats failed for {source_name}: {e:?}")
    });
    assert_eq!(opt1, opt2, "{source_name}: optimizer must be idempotent");
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt1, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32, space: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == space)
        .unwrap_or_else(|| {
            panic!("missing binding kind={kind} reg={reg} space={space} in {bindings:?}")
        })
        .spirv_binding
}

fn make_buffer_spec(
    id: u64,
    size_bytes: u64,
    is_upload: bool,
    is_readback: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes,
            is_upload,
            is_readback,
        },
        placed_heap: None,
    }
}

fn make_tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs,
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_CMP_ALWAYS,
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
        dst_blend: [1; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn storage_slot(
    stages: u32,
    spirv_binding: u32,
    kind: u32,
    res_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn cbuf_slot(stages: u32, spirv_binding: u32, res_id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 0,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn copy_buf_cmd(dst_id: u64, src_id: u64, num_bytes: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyBufferRegion {
        dst_id,
        dst_offset: 0,
        src_id,
        src_offset: 0,
        num_bytes,
    }
}

fn assert_zero_leaks(exec: &mut D3d12VkExecutor, ids: &[u64]) {
    for &id in ids {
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
    let _ = exec.evict_resources(ids);

    assert_eq!(exec.recycled_slab_stats(), (0, 0));
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    debug_assert!(align.is_power_of_two());
    (val + (align - 1)) & !(align - 1)
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    &readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
        .1
}

fn px(bytes: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * row_pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn assert_px_near(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} mismatch actual={actual:?} expected={expected:?} (diff={diff} > tol={tol})"
        );
    }
}

// ============================================================================
// Test 1: SM 6.6 Wave/Subgroup Intrinsics + Groupshared Atomic Reductions
// ============================================================================

#[test]
fn entry537_wave_subgroup_and_groupshared_atomics_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, _caps, cache_dir)) = open_executor("wave_subgroup_atomics") else {
        return;
    };

    let cs_hlsl = r#"
struct LaneResult {
    uint lane_count;
    uint lane_idx;
    uint wave_first_gtid;
    uint wave_sum;
    uint wave_min;
    uint wave_max;
    uint wave_or;
    uint ballot_x;
    uint ballot_y;
    uint prefix_sum;
    uint read_first;
    uint read_at;
    uint quad_x;
    uint quad_y;
    uint quad_diag;
    uint gs_cas_won;
};

struct GroupAtomics {
    uint sum_val;
    uint min_val;
    uint max_val;
    uint cas_winner;
};

RWStructuredBuffer<LaneResult> gLanes : register(u0);
RWStructuredBuffer<GroupAtomics> gGroup : register(u1);

groupshared uint s_sum;
groupshared uint s_min;
groupshared uint s_max;
groupshared uint s_cas;

[numthreads(64, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint gtid = dtid.x;
    if (gtid == 0u) {
        s_sum = 0u;
        s_min = 0xFFFFFFFFu;
        s_max = 0u;
        s_cas = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Groupshared atomic reductions across all 64 threads.
    uint av = gtid * 3u + 5u;
    uint old_v = 0u;
    InterlockedAdd(s_sum, av, old_v);
    InterlockedMin(s_min, av, old_v);
    InterlockedMax(s_max, av, old_v);
    uint old_cas = 0u;
    InterlockedCompareExchange(s_cas, 0u, gtid + 100u, old_cas);
    uint won = (old_cas == 0u) ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();

    // Wave / subgroup intrinsics.
    uint wc = WaveGetLaneCount();
    uint li = WaveGetLaneIndex();
    uint val = gtid + 10u;
    uint bit_val = 1u << (li & 31u);
    bool pred = ((li % 3u) == 0u) || ((li & 7u) == 5u);
    uint4 bal = WaveActiveBallot(pred);

    uint src_lane = (wc > 3u) ? (wc - 1u - li) : 0u;

    LaneResult r;
    r.lane_count = wc;
    r.lane_idx = li;
    r.wave_first_gtid = WaveReadLaneFirst(gtid);
    r.wave_sum = WaveActiveSum(val);
    r.wave_min = WaveActiveMin(val);
    r.wave_max = WaveActiveMax(val);
    r.wave_or = WaveActiveBitOr(bit_val);
    r.ballot_x = bal.x;
    r.ballot_y = bal.y;
    r.prefix_sum = WavePrefixSum(val);
    r.read_first = WaveReadLaneFirst(val);
    r.read_at = WaveReadLaneAt(val, src_lane);
    r.quad_x = QuadReadAcrossX(gtid);
    r.quad_y = QuadReadAcrossY(gtid);
    r.quad_diag = QuadReadAcrossDiagonal(gtid);
    r.gs_cas_won = won;
    gLanes[gtid] = r;

    if (gtid == 0u) {
        GroupAtomics ga;
        ga.sum_val = s_sum;
        ga.min_val = s_min;
        ga.max_val = s_max;
        ga.cas_winner = s_cas;
        gGroup[0] = ga;
    }
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e537_wave_cs", cs_hlsl, "CSMain", "cs_6_6", 0);
    let b_lanes = find_binding(&cs_b, 4, 0, 0);
    let b_group = find_binding(&cs_b, 4, 1, 0);

    const NUM_LANES: usize = 64;
    const LANE_STRIDE: usize = 16 * 4;
    let lanes_bytes = (NUM_LANES * LANE_STRIDE) as u64;
    let group_bytes = 16u64;

    const LANES_BUF: u64 = 537_100;
    const GROUP_BUF: u64 = 537_101;
    const RB_LANES: u64 = 537_102;
    const RB_GROUP: u64 = 537_103;
    let all_ids = [LANES_BUF, GROUP_BUF, RB_LANES, RB_GROUP];

    let resources = vec![
        make_buffer_spec(LANES_BUF, lanes_bytes, false, false),
        make_buffer_spec(GROUP_BUF, group_bytes, false, false),
        make_buffer_spec(RB_LANES, lanes_bytes, false, true),
        make_buffer_spec(RB_GROUP, group_bytes, false, true),
    ];

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 537_100,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: LANES_BUF,
            before: 0,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: GROUP_BUF,
            before: 0,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 537_100,
            bindings: vec![
                storage_slot(SHADER_STAGE_COMPUTE_BIT, b_lanes, 4, LANES_BUF, lanes_bytes),
                storage_slot(SHADER_STAGE_COMPUTE_BIT, b_group, 4, GROUP_BUF, group_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: LANES_BUF,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: GROUP_BUF,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        copy_buf_cmd(RB_LANES, LANES_BUF, lanes_bytes),
        copy_buf_cmd(RB_GROUP, GROUP_BUF, group_bytes),
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (RB_LANES, lanes_bytes as usize),
                (RB_GROUP, group_bytes as usize),
            ],
            &[],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("entry537 wave/subgroup compute batch");

    let lanes_raw = find_rb(&batch.readback_buffers, RB_LANES);
    let group_raw = find_rb(&batch.readback_buffers, RB_GROUP);

    #[derive(Clone, Copy, Debug)]
    struct LaneRow {
        lane_count: u32,
        lane_idx: u32,
        wave_first_gtid: u32,
        wave_sum: u32,
        wave_min: u32,
        wave_max: u32,
        wave_or: u32,
        ballot_x: u32,
        ballot_y: u32,
        prefix_sum: u32,
        read_first: u32,
        read_at: u32,
        quad_x: u32,
        quad_y: u32,
        quad_diag: u32,
        gs_cas_won: u32,
    }

    let mut rows = Vec::with_capacity(NUM_LANES);
    for gtid in 0..NUM_LANES {
        let base = gtid * LANE_STRIDE;
        rows.push(LaneRow {
            lane_count: read_u32(lanes_raw, base),
            lane_idx: read_u32(lanes_raw, base + 4),
            wave_first_gtid: read_u32(lanes_raw, base + 8),
            wave_sum: read_u32(lanes_raw, base + 12),
            wave_min: read_u32(lanes_raw, base + 16),
            wave_max: read_u32(lanes_raw, base + 20),
            wave_or: read_u32(lanes_raw, base + 24),
            ballot_x: read_u32(lanes_raw, base + 28),
            ballot_y: read_u32(lanes_raw, base + 32),
            prefix_sum: read_u32(lanes_raw, base + 36),
            read_first: read_u32(lanes_raw, base + 40),
            read_at: read_u32(lanes_raw, base + 44),
            quad_x: read_u32(lanes_raw, base + 48),
            quad_y: read_u32(lanes_raw, base + 52),
            quad_diag: read_u32(lanes_raw, base + 56),
            gs_cas_won: read_u32(lanes_raw, base + 60),
        });
    }

    let reported_wc = rows[0].lane_count;
    assert!(
        (4..=64).contains(&reported_wc) && reported_wc.is_power_of_two(),
        "unexpected WaveGetLaneCount()={reported_wc}"
    );

    // Group lanes by wave_first_gtid so expected wave reductions adapt cleanly to any
    // hardware or software subgroup size (Wave4/8/16/32/64).
    let mut waves: BTreeMap<u32, Vec<(usize, LaneRow)>> = BTreeMap::new();
    let mut cas_winners = Vec::new();
    for (gtid, &row) in rows.iter().enumerate() {
        assert_eq!(
            row.lane_count, reported_wc,
            "gtid={gtid}: inconsistent WaveGetLaneCount"
        );
        assert!(
            row.lane_idx < reported_wc,
            "gtid={gtid}: lane_idx={} >= lane_count={reported_wc}",
            row.lane_idx
        );
        waves
            .entry(row.wave_first_gtid)
            .or_default()
            .push((gtid, row));
        if row.gs_cas_won != 0 {
            assert_eq!(row.gs_cas_won, 1, "gtid={gtid}: invalid gs_cas_won");
            cas_winners.push(gtid as u32);
        }
    }

    assert_eq!(
        waves.len(),
        NUM_LANES / (reported_wc as usize),
        "expected {} waves for lane_count={reported_wc}, got {}",
        NUM_LANES / (reported_wc as usize),
        waves.len()
    );

    for (wave_first, members) in &waves {
        assert_eq!(
            members.len(),
            reported_wc as usize,
            "wave starting at gtid={wave_first} has {} members, expected {reported_wc}",
            members.len()
        );

        let mut by_lane: Vec<(u32, LaneRow)> = members
            .iter()
            .map(|(gtid, row)| (*gtid as u32, *row))
            .collect();
        by_lane.sort_by_key(|(_, r)| r.lane_idx);

        let mut expected_sum = 0u32;
        let mut expected_min = u32::MAX;
        let mut expected_max = 0u32;
        let mut expected_or = 0u32;
        let mut expected_bal_x = 0u32;
        let mut expected_bal_y = 0u32;

        for (expect_li, (gtid, row)) in by_lane.iter().enumerate() {
            let li = expect_li as u32;
            assert_eq!(
                row.lane_idx, li,
                "wave_first={wave_first} gtid={gtid}: duplicate/missing lane_idx"
            );
            let val = gtid + 10;
            expected_sum += val;
            expected_min = expected_min.min(val);
            expected_max = expected_max.max(val);
            expected_or |= 1u32 << (li & 31);
            let pred = (li % 3 == 0) || ((li & 7) == 5);
            if pred {
                if li < 32 {
                    expected_bal_x |= 1u32 << li;
                } else {
                    expected_bal_y |= 1u32 << (li - 32);
                }
            }
        }

        let expected_first_val = by_lane[0].0 + 10;
        let mut running_prefix = 0u32;
        for (idx, (gtid, row)) in by_lane.iter().enumerate() {
            let li = idx as u32;
            let val = gtid + 10;
            let src_li = (reported_wc - 1 - li) as usize;
            let expected_read_at = by_lane[src_li].0 + 10;

            let qx_li = idx ^ 1;
            let qy_li = idx ^ 2;
            let qd_li = idx ^ 3;
            let expected_qx = by_lane[qx_li].0;
            let expected_qy = by_lane[qy_li].0;
            let expected_qd = by_lane[qd_li].0;

            assert_eq!(row.wave_sum, expected_sum, "gtid={gtid} WaveActiveSum");
            assert_eq!(row.wave_min, expected_min, "gtid={gtid} WaveActiveMin");
            assert_eq!(row.wave_max, expected_max, "gtid={gtid} WaveActiveMax");
            assert_eq!(row.wave_or, expected_or, "gtid={gtid} WaveActiveBitOr");
            assert_eq!(
                row.ballot_x, expected_bal_x,
                "gtid={gtid} WaveActiveBallot.x"
            );
            assert_eq!(
                row.ballot_y, expected_bal_y,
                "gtid={gtid} WaveActiveBallot.y"
            );
            assert_eq!(row.prefix_sum, running_prefix, "gtid={gtid} WavePrefixSum");
            assert_eq!(
                row.read_first, expected_first_val,
                "gtid={gtid} WaveReadLaneFirst"
            );
            assert_eq!(
                row.read_at, expected_read_at,
                "gtid={gtid} WaveReadLaneAt(lane={li} -> {src_li})"
            );
            assert_eq!(row.quad_x, expected_qx, "gtid={gtid} QuadReadAcrossX");
            assert_eq!(row.quad_y, expected_qy, "gtid={gtid} QuadReadAcrossY");
            assert_eq!(
                row.quad_diag, expected_qd,
                "gtid={gtid} QuadReadAcrossDiagonal"
            );

            running_prefix += val;
        }
    }

    // Verify groupshared atomic reductions across all 64 lanes.
    let expected_gs_sum: u32 = (0..NUM_LANES as u32).map(|g| g * 3 + 5).sum();
    let expected_gs_min: u32 = 5;
    let expected_gs_max: u32 = (NUM_LANES as u32 - 1) * 3 + 5;
    let got_gs_sum = read_u32(group_raw, 0);
    let got_gs_min = read_u32(group_raw, 4);
    let got_gs_max = read_u32(group_raw, 8);
    let got_gs_cas = read_u32(group_raw, 12);

    assert_eq!(got_gs_sum, expected_gs_sum, "groupshared InterlockedAdd");
    assert_eq!(got_gs_min, expected_gs_min, "groupshared InterlockedMin");
    assert_eq!(got_gs_max, expected_gs_max, "groupshared InterlockedMax");
    assert_eq!(
        cas_winners.len(),
        1,
        "exactly one thread must win InterlockedCompareExchange, got {cas_winners:?}"
    );
    assert_eq!(
        got_gs_cas,
        cas_winners[0] + 100,
        "groupshared InterlockedCompareExchange final value must match winning thread"
    );

    eprintln!(
        "[entry537 PASS] wave_subgroup_and_groupshared_atomics: lane_count={reported_wc} waves={} lanes=64/64 gs_sum={got_gs_sum} gs_min={got_gs_min} gs_max={got_gs_max} cas_winner=gtid {}",
        waves.len(),
        cas_winners[0]
    );

    assert_zero_leaks(&mut exec, &all_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Geometry Shader (4 points -> 4 quads) + Quad Hardware Tessellation
// ============================================================================

#[test]
fn entry537_geometry_shader_and_tessellation_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("gs_and_tess") else {
        return;
    };
    let has_gs = caps.has_gs;
    let has_tess = caps.has_tess;
    let max_cp = caps.max_cp;

    let w = 64u32;
    let h = 64u32;
    let row_pitch = align_up_u32(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = (row_pitch * h) as usize;
    let mut created_ids = Vec::new();

    // ------------------------------------------------------------------------
    // Subtest A: Geometry Shader (4 point primitives -> 4 colored quads)
    // ------------------------------------------------------------------------
    if has_gs {
        let gs_vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;

        let gs_hlsl = r#"
struct GsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
struct GsOut {
    float4 pos : SV_Position;
    nointerpolation float4 col : COLOR0;
    uint prim_id : SV_PrimitiveID;
};

[maxvertexcount(4)]
void GSMain(point GsIn inp[1], uint pid : SV_PrimitiveID, inout TriangleStream<GsOut> outStream) {
    float2 center = inp[0].pos.xy;
    float half_s = inp[0].pos.z;
    float4 c = inp[0].col;
    uint base_pid = pid * 2u;

    GsOut v;
    v.col = c;

    v.prim_id = base_pid;
    v.pos = float4(center.x - half_s, center.y - half_s, 0.0, 1.0);
    outStream.Append(v);

    v.prim_id = base_pid;
    v.pos = float4(center.x + half_s, center.y - half_s, 0.0, 1.0);
    outStream.Append(v);

    v.prim_id = base_pid;
    v.pos = float4(center.x - half_s, center.y + half_s, 0.0, 1.0);
    outStream.Append(v);

    v.prim_id = base_pid + 1u;
    v.pos = float4(center.x + half_s, center.y + half_s, 0.0, 1.0);
    outStream.Append(v);

    outStream.RestartStrip();
}
"#;

        let gs_ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    nointerpolation float4 col : COLOR0;
    uint prim_id : SV_PrimitiveID;
};
float4 PSMain(PsIn input) : SV_Target0 {
    // Encode the GS-emitted per-primitive ID into blue so readback verifies both
    // vertex color attributes and SV_PrimitiveID passthrough.
    float pid_b = (float)((input.prim_id + 1u) * 30u) / 255.0;
    return float4(input.col.r, input.col.g, pid_b, 1.0);
}
"#;

        let (vs_spv, vs_b) = compile_hlsl_opt("e537_gs_vs", gs_vs_hlsl, "VSMain", "vs_5_0", 0);
        let (gs_spv, gs_b) = compile_hlsl_opt(
            "e537_gs_gs",
            gs_hlsl,
            "GSMain",
            "gs_5_0",
            GS_SPIRV_BINDING_OFFSET,
        );
        let (ps_spv, ps_b) = compile_hlsl_opt(
            "e537_gs_ps",
            gs_ps_hlsl,
            "PSMain",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let gfx_b = merge_bindings(&[&vs_b, &gs_b, &ps_b]);

        // 4 points (x, y, half_size, 0) + (r, g, b, 1) forming 4 non-overlapping quads
        // inside a 64x64 RT (D3D12 +Y up: +0.5 is upper half, -0.5 is lower half).
        let points: [[f32; 8]; 4] = [
            // pid=0: top-left NDC (-0.5, +0.5), half=0.25 -> screen x=[8..24], y=[8..24]
            [-0.5, 0.5, 0.25, 0.0, 240.0 / 255.0, 40.0 / 255.0, 0.0, 1.0],
            // pid=1: top-right NDC (+0.5, +0.5), half=0.25 -> screen x=[40..56], y=[8..24]
            [0.5, 0.5, 0.25, 0.0, 40.0 / 255.0, 220.0 / 255.0, 0.0, 1.0],
            // pid=2: bottom-left NDC (-0.5, -0.5), half=0.25 -> screen x=[8..24], y=[40..56]
            [
                -0.5,
                -0.5,
                0.25,
                0.0,
                220.0 / 255.0,
                180.0 / 255.0,
                0.0,
                1.0,
            ],
            // pid=3: bottom-right NDC (+0.5, -0.5), half=0.25 -> screen x=[40..56], y=[40..56]
            [0.5, -0.5, 0.25, 0.0, 80.0 / 255.0, 140.0 / 255.0, 0.0, 1.0],
        ];
        let vb_bytes: Vec<u8> = points
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();

        const GS_VB: u64 = 537_200;
        const GS_RT: u64 = 537_201;
        const GS_RB: u64 = 537_202;
        created_ids.extend_from_slice(&[GS_VB, GS_RT, GS_RB]);

        let resources = vec![
            make_buffer_spec(GS_VB, vb_bytes.len() as u64, true, false),
            make_tex2d_spec(GS_RT, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_buffer_spec(GS_RB, rb_bytes as u64, false, true),
        ];

        let mut pso = default_gfx_pso(
            537_200,
            vs_spv,
            ps_spv,
            gfx_b,
            vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)],
            vec![
                D3d12ExecInputElement {
                    semantic_name: "POSITION".to_owned(),
                    semantic_index: 0,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    input_slot: 0,
                    aligned_byte_offset: 0,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
                D3d12ExecInputElement {
                    semantic_name: "COLOR".to_owned(),
                    semantic_index: 0,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    input_slot: 0,
                    aligned_byte_offset: 16,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
            ],
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        pso.gs_spirv = Some(gs_spv);

        let bg = [16u8, 24u8, 32u8, 255u8];
        let cmds = vec![
            D3d12ExecCommand::ResourceBarrier {
                resource_id: GS_VB,
                before: 0,
                after: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: GS_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [
                    f32::from(bg[0]) / 255.0,
                    f32::from(bg[1]) / 255.0,
                    f32::from(bg[2]) / 255.0,
                    1.0,
                ],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(GS_RT, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(GS_VB, 0, 32)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 537_200,
                bindings: Vec::new(),
                vertex_count: 4,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: GS_RB,
                dst_offset: 0,
                row_pitch,
                width: w,
                height: h,
                src_tex_id: GS_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[(GS_VB, vb_bytes.as_slice())],
                &[(GS_RB, rb_bytes)],
                &[pso],
                &[],
                &cmds,
                None,
            )
            .expect("entry537 GS point-to-quad batch");
        assert_eq!(batch.draw_calls, 1);

        let img = find_rb(&batch.readback_buffers, GS_RB);
        let rp = row_pitch as usize;

        // Verify background pixels (corners, center crosshairs).
        for (bx, by) in [
            (0, 0),
            (63, 0),
            (0, 63),
            (63, 63),
            (32, 32),
            (32, 16),
            (16, 32),
            (48, 32),
            (32, 48),
        ] {
            assert_eq!(
                px(img, rp, bx, by),
                bg,
                "GS background pixel ({bx}, {by}) must remain clear color"
            );
        }

        // Verify interior pixels of all 4 GS-expanded quads, including both triangles
        // emitted per strip (per-primitive SV_PrimitiveID encoded in blue).
        let quad_checks = [
            ("TL_p0", 16usize, 16usize, 240u8, 40u8, 0u32),
            ("TR_p1", 48usize, 16usize, 40u8, 220u8, 1u32),
            ("BL_p2", 16usize, 48usize, 220u8, 180u8, 2u32),
            ("BR_p3", 48usize, 48usize, 80u8, 140u8, 3u32),
        ];
        for (label, cx, cy, er, eg, pid) in quad_checks {
            // Check 4 interior sample offsets spanning both triangles of each strip.
            let b_tri0 = ((pid * 2 + 1) * 30) as u8;
            let b_tri1 = ((pid * 2 + 2) * 30) as u8;
            for (dx, dy) in [(-4isize, -4isize), (4, -4), (-4, 4), (4, 4)] {
                let sx = (cx as isize + dx) as usize;
                let sy = (cy as isize + dy) as usize;
                let got = px(img, rp, sx, sy);
                assert_px_near([got[0], got[1], 0, got[3]], [er, eg, 0, 255], 1, label);
                assert!(
                    got[2].abs_diff(b_tri0) <= 1 || got[2].abs_diff(b_tri1) <= 1,
                    "{label} ({sx},{sy}): unexpected SV_PrimitiveID blue={} (expected {b_tri0} or {b_tri1})",
                    got[2]
                );
            }
        }
        eprintln!("[entry537 PASS] geometry_shader: 4 points -> 4 colored quads + background + SV_PrimitiveID verified");
    } else {
        eprintln!("[entry537 skip] geometry_shader: adapter lacks geometryShader");
    }

    // ------------------------------------------------------------------------
    // Subtest B: Hardware Quad Tessellation (quad domain, integer, tess=4.0)
    // ------------------------------------------------------------------------
    if has_tess && max_cp >= 4 {
        let tess_vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION;
};
struct VsOut {
    float4 pos : SV_Position;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    return o;
}
"#;

        let hs_hlsl = r#"
struct CP {
    float4 pos : SV_Position;
};
struct HSConst {
    float edges[4] : SV_TessFactor;
    float inside[2] : SV_InsideTessFactor;
};
HSConst PatchConst(InputPatch<CP, 4> patch) {
    HSConst c;
    c.edges[0] = 4.0f;
    c.edges[1] = 4.0f;
    c.edges[2] = 4.0f;
    c.edges[3] = 4.0f;
    c.inside[0] = 4.0f;
    c.inside[1] = 4.0f;
    return c;
}
[domain("quad")]
[partitioning("integer")]
[outputtopology("triangle_ccw")]
[outputcontrolpoints(4)]
[patchconstantfunc("PatchConst")]
[maxtessfactor(16.0f)]
CP HSMain(InputPatch<CP, 4> patch, uint i : SV_OutputControlPointID) {
    return patch[i];
}
"#;

        let ds_hlsl = r#"
struct CP {
    float4 pos : SV_Position;
};
struct HSConst {
    float edges[4] : SV_TessFactor;
    float inside[2] : SV_InsideTessFactor;
};
struct DSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
[domain("quad")]
DSOut DSMain(HSConst hc, float2 uv : SV_DomainLocation, const OutputPatch<CP, 4> patch) {
    DSOut o;
    float4 row0 = lerp(patch[0].pos, patch[1].pos, uv.x);
    float4 row1 = lerp(patch[2].pos, patch[3].pos, uv.x);
    o.pos = lerp(row0, row1, uv.y);
    o.col = float4(uv.x, uv.y, 0.25f, 1.0f);
    return o;
}
"#;

        let tess_ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

        let (vs_spv, vs_b) = compile_hlsl_opt("e537_tess_vs", tess_vs_hlsl, "VSMain", "vs_5_0", 0);
        let (hs_spv, hs_b) = compile_hlsl_opt(
            "e537_tess_hs",
            hs_hlsl,
            "HSMain",
            "hs_5_0",
            HS_SPIRV_BINDING_OFFSET,
        );
        let (ds_spv, ds_b) = compile_hlsl_opt(
            "e537_tess_ds",
            ds_hlsl,
            "DSMain",
            "ds_5_0",
            DS_SPIRV_BINDING_OFFSET,
        );
        let (ps_spv, ps_b) = compile_hlsl_opt(
            "e537_tess_ps",
            tess_ps_hlsl,
            "PSMain",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let gfx_b = merge_bindings(&[&vs_b, &hs_b, &ds_b, &ps_b]);

        // 4 control points covering NDC [-0.75, 0.75]^2 -> screen [8..56]^2 (with D3D12 +Y up).
        let cps: [[f32; 4]; 4] = [
            [-0.75, -0.75, 0.0, 1.0], // uv=(0,0) -> bottom-left (screen x=8, y=56)
            [0.75, -0.75, 0.0, 1.0],  // uv=(1,0) -> bottom-right (screen x=56, y=56)
            [-0.75, 0.75, 0.0, 1.0],  // uv=(0,1) -> top-left (screen x=8, y=8)
            [0.75, 0.75, 0.0, 1.0],   // uv=(1,1) -> top-right (screen x=56, y=8)
        ];
        let vb_bytes: Vec<u8> = cps
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();

        const TESS_VB: u64 = 537_210;
        const TESS_RT: u64 = 537_211;
        const TESS_RB: u64 = 537_212;
        created_ids.extend_from_slice(&[TESS_VB, TESS_RT, TESS_RB]);

        let resources = vec![
            make_buffer_spec(TESS_VB, vb_bytes.len() as u64, true, false),
            make_tex2d_spec(TESS_RT, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_buffer_spec(TESS_RB, rb_bytes as u64, false, true),
        ];

        let pso_id = 537_210u64;
        let pso = default_gfx_pso(
            pso_id,
            vs_spv,
            ps_spv,
            gfx_b,
            vec![("POSITION".to_owned(), 0, 0)],
            vec![D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            }],
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        exec.set_graphics_pso_tessellation(pso_id, hs_spv, ds_spv, 4);

        let bg = [0u8, 0u8, 0u8, 255u8];
        let cmds = vec![
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TESS_VB,
                before: 0,
                after: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: TESS_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(TESS_RT, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(TESS_VB, 0, 16)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: Vec::new(),
                vertex_count: 4,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: TESS_RB,
                dst_offset: 0,
                row_pitch,
                width: w,
                height: h,
                src_tex_id: TESS_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[(TESS_VB, vb_bytes.as_slice())],
                &[(TESS_RB, rb_bytes)],
                &[pso],
                &[],
                &cmds,
                None,
            )
            .expect("entry537 quad tessellation batch");
        assert_eq!(batch.draw_calls, 1);

        let img = find_rb(&batch.readback_buffers, TESS_RB);
        let rp = row_pitch as usize;

        // Outer border pixels remain cleared black.
        for (bx, by) in [(0, 0), (63, 0), (0, 63), (63, 63), (2, 32), (61, 32)] {
            assert_eq!(
                px(img, rp, bx, by),
                bg,
                "tess border ({bx},{by}) must be black"
            );
        }

        // Verify linear SV_DomainLocation gradient across all 4 quadrants and exact corners.
        // Screen pixel center (sx + 0.5, sy + 0.5) inside [8, 56] maps linearly to:
        //   u = ((sx + 0.5) - 8.0) / 48.0
        //   v = 1.0 - ((sy + 0.5) - 8.0) / 48.0
        let sample_points = [
            ("corner_BL", 8usize, 55usize),
            ("corner_BR", 55usize, 55usize),
            ("corner_TL", 8usize, 8usize),
            ("corner_TR", 55usize, 8usize),
            ("quad_BL", 20usize, 44usize),
            ("quad_BR", 44usize, 44usize),
            ("quad_TL", 20usize, 20usize),
            ("quad_TR", 44usize, 20usize),
            ("center", 32usize, 32usize),
        ];
        for (label, sx, sy) in sample_points {
            let u = ((sx as f32 + 0.5) - 8.0) / 48.0;
            let v = 1.0 - ((sy as f32 + 0.5) - 8.0) / 48.0;
            let er = (u * 255.0).round().clamp(0.0, 255.0) as u8;
            let eg = (v * 255.0).round().clamp(0.0, 255.0) as u8;
            let eb = (0.25f32 * 255.0).round() as u8;
            let got = px(img, rp, sx, sy);
            assert_px_near(got, [er, eg, eb, 255], 2, label);
        }

        // Strict interior coverage check across the entire [10..54]^2 region.
        let mut checked = 0usize;
        for sy in 10..54usize {
            for sx in 10..54usize {
                let u = ((sx as f32 + 0.5) - 8.0) / 48.0;
                let v = 1.0 - ((sy as f32 + 0.5) - 8.0) / 48.0;
                let er = (u * 255.0).round().clamp(0.0, 255.0) as u8;
                let eg = (v * 255.0).round().clamp(0.0, 255.0) as u8;
                let eb = 64u8;
                let got = px(img, rp, sx, sy);
                assert_px_near(got, [er, eg, eb, 255], 3, &format!("tess({sx},{sy})"));
                checked += 1;
            }
        }
        eprintln!(
            "[entry537 PASS] quad_tessellation: tessfactor=4.0 integer, corners + 4 quadrants + {checked}/{checked} interior pixels verified"
        );
    } else {
        eprintln!(
            "[entry537 skip] quad_tessellation: adapter lacks tessellationShader or max_cp={max_cp} < 4"
        );
    }

    assert_zero_leaks(&mut exec, &created_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Amplification (`as_6_5`) + Mesh (`ms_6_5`) + Depth Rejection
// ============================================================================

#[test]
fn entry537_amplification_and_mesh_shader_pipeline_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("amp_mesh_pipeline") else {
        return;
    };

    if !caps.has_mesh || !caps.has_task {
        eprintln!(
            "[entry537 skip] amplification_and_mesh: adapter lacks VK_EXT_mesh_shader task/mesh support"
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let as_hlsl = r#"
struct MeshletInput {
    float4 rect;  // (cx, cy, half_w, half_h)
    float4 color; // (r, g, b, depth)
    uint keep;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MeshPayload {
    float4 rects[4];
    float4 colors[4];
    uint count;
};

cbuffer PassCB : register(b0) {
    uint gInputCount;
    uint gBaseIndex;
    uint gPad0;
    uint gPad1;
};

StructuredBuffer<MeshletInput> gMeshlets : register(t0);

groupshared MeshPayload s_payload;
groupshared uint s_outCount;

[numthreads(8, 1, 1)]
void ASMain(uint gtid : SV_GroupThreadID) {
    if (gtid == 0u) {
        s_outCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (gtid < gInputCount) {
        MeshletInput m = gMeshlets[gBaseIndex + gtid];
        if (m.keep != 0u) {
            uint slot = 0u;
            InterlockedAdd(s_outCount, 1u, slot);
            if (slot < 4u) {
                s_payload.rects[slot] = m.rect;
                s_payload.colors[slot] = m.color;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gtid == 0u) {
        s_payload.count = s_outCount;
    }
    GroupMemoryBarrierWithGroupSync();

    DispatchMesh(s_outCount, 1u, 1u, s_payload);
}
"#;

    let ms_hlsl = r#"
struct MeshPayload {
    float4 rects[4];
    float4 colors[4];
    uint count;
};

struct VertexOut {
    float4 pos : SV_Position;
    nointerpolation float4 col : COLOR0;
};

[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void MSMain(
    uint gtid : SV_GroupThreadID,
    uint gid : SV_GroupID,
    in payload MeshPayload payload,
    out vertices VertexOut verts[4],
    out indices uint3 tris[2]
) {
    SetMeshOutputCounts(4u, 2u);
    float4 rect = payload.rects[gid];
    float4 col_d = payload.colors[gid];
    float cx = rect.x;
    float cy = rect.y;
    float hw = rect.z;
    float hh = rect.w;
    float z = col_d.w;

    float2 corner = float2(
        ((gtid & 1u) != 0u) ? (cx + hw) : (cx - hw),
        ((gtid & 2u) != 0u) ? (cy + hh) : (cy - hh)
    );
    VertexOut v;
    v.pos = float4(corner.x, corner.y, z, 1.0f);
    v.col = float4(col_d.r, col_d.g, col_d.b, 1.0f);
    verts[gtid] = v;

    if (gtid == 0u) {
        tris[0] = uint3(0u, 1u, 2u);
        tris[1] = uint3(1u, 3u, 2u);
    }
}
"#;

    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    nointerpolation float4 col : COLOR0;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (as_spv, as_b) = compile_hlsl_opt(
        "e537_as",
        as_hlsl,
        "ASMain",
        "as_6_5",
        AS_SPIRV_BINDING_OFFSET,
    );
    let (ms_spv, ms_b) = compile_hlsl_opt("e537_ms", ms_hlsl, "MSMain", "ms_6_5", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e537_ms_ps",
        ps_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let gfx_b = merge_bindings(&[&as_b, &ms_b, &ps_b]);

    let b_as_cb = find_binding(&as_b, 0, 0, 0);
    let b_as_srv = find_binding(&as_b, 2, 0, 0);

    // 8 input meshlets:
    //   Pass 1 (base=0, count=6): 4 kept quadrant quads at z=0.50, 2 filtered out (keep=0).
    //   Pass 2 (base=6, count=2): 1 far quad at z=0.85 overlapping TL quadrant (MUST be rejected),
    //                             1 near quad at z=0.20 overlapping TL center (MUST overwrite).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MeshletInput {
        rect: [f32; 4],
        color: [f32; 4],
        keep: u32,
        pad: [u32; 3],
    }

    let c_tl = [240.0 / 255.0, 32.0 / 255.0, 32.0 / 255.0];
    let c_tr = [32.0 / 255.0, 224.0 / 255.0, 48.0 / 255.0];
    let c_bl = [32.0 / 255.0, 96.0 / 255.0, 240.0 / 255.0];
    let c_br = [240.0 / 255.0, 200.0 / 255.0, 32.0 / 255.0];
    let c_near = [224.0 / 255.0, 32.0 / 255.0, 224.0 / 255.0];

    let meshlets: [MeshletInput; 8] = [
        // Culled entry (keep=0)
        MeshletInput {
            rect: [0.0, 0.0, 1.0, 1.0],
            color: [1.0, 1.0, 1.0, 0.05],
            keep: 0,
            pad: [0; 3],
        },
        // Kept 0: TL quadrant (NDC [-0.875..-0.125] x [0.125..0.875]), z=0.50
        MeshletInput {
            rect: [-0.5, 0.5, 0.375, 0.375],
            color: [c_tl[0], c_tl[1], c_tl[2], 0.50],
            keep: 1,
            pad: [0; 3],
        },
        // Kept 1: TR quadrant, z=0.50
        MeshletInput {
            rect: [0.5, 0.5, 0.375, 0.375],
            color: [c_tr[0], c_tr[1], c_tr[2], 0.50],
            keep: 1,
            pad: [0; 3],
        },
        // Culled entry (keep=0)
        MeshletInput {
            rect: [0.0, 0.0, 1.0, 1.0],
            color: [1.0, 1.0, 0.0, 0.05],
            keep: 0,
            pad: [0; 3],
        },
        // Kept 2: BL quadrant, z=0.50
        MeshletInput {
            rect: [-0.5, -0.5, 0.375, 0.375],
            color: [c_bl[0], c_bl[1], c_bl[2], 0.50],
            keep: 1,
            pad: [0; 3],
        },
        // Kept 3: BR quadrant, z=0.50
        MeshletInput {
            rect: [0.5, -0.5, 0.375, 0.375],
            color: [c_br[0], c_br[1], c_br[2], 0.50],
            keep: 1,
            pad: [0; 3],
        },
        // Pass 2, entry 0: FAR quad overlapping TL quadrant (z=0.85 > 0.50, MUST be depth-rejected!)
        MeshletInput {
            rect: [-0.5, 0.5, 0.30, 0.30],
            color: [0.0, 1.0, 1.0, 0.85],
            keep: 1,
            pad: [0; 3],
        },
        // Pass 2, entry 1: NEAR quad overlapping TL center (z=0.20 < 0.50, MUST overwrite!)
        MeshletInput {
            rect: [-0.5, 0.5, 0.15, 0.15],
            color: [c_near[0], c_near[1], c_near[2], 0.20],
            keep: 1,
            pad: [0; 3],
        },
    ];

    let mut meshlet_bytes = Vec::with_capacity(meshlets.len() * 48);
    for m in &meshlets {
        for f in m.rect {
            meshlet_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in m.color {
            meshlet_bytes.extend_from_slice(&f.to_le_bytes());
        }
        meshlet_bytes.extend_from_slice(&m.keep.to_le_bytes());
        for p in m.pad {
            meshlet_bytes.extend_from_slice(&p.to_le_bytes());
        }
    }

    let cb1_bytes: [u8; 16] = {
        let mut b = [0u8; 16];
        b[0..4].copy_from_slice(&6u32.to_le_bytes());
        b[4..8].copy_from_slice(&0u32.to_le_bytes());
        b
    };
    let cb2_bytes: [u8; 16] = {
        let mut b = [0u8; 16];
        b[0..4].copy_from_slice(&2u32.to_le_bytes());
        b[4..8].copy_from_slice(&6u32.to_le_bytes());
        b
    };

    let w = 64u32;
    let h = 64u32;
    let row_pitch = align_up_u32(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = (row_pitch * h) as usize;

    const MESHLET_BUF: u64 = 537_300;
    const CB1: u64 = 537_301;
    const CB2: u64 = 537_302;
    const RT: u64 = 537_303;
    const DSV: u64 = 537_304;
    const RB: u64 = 537_305;
    let all_ids = [MESHLET_BUF, CB1, CB2, RT, DSV, RB];

    let resources = vec![
        make_buffer_spec(MESHLET_BUF, meshlet_bytes.len() as u64, true, false),
        make_buffer_spec(CB1, 256, true, false),
        make_buffer_spec(CB2, 256, true, false),
        make_tex2d_spec(RT, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(DSV, w, h, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(RB, rb_bytes as u64, false, true),
    ];

    let pso = D3d12ExecGraphicsPsoSpec {
        id: 537_300,
        vs_spirv: Vec::new(),
        gs_spirv: None,
        as_spirv: Some(as_spv),
        ms_spirv: Some(ms_spv),
        ps_spirv: Some(ps_spv),
        bindings: gfx_b,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: true,
        depth_write: true,
        depth_func: D3D12_CMP_LESS,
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
        dst_blend: [1; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: DXGI_FORMAT_D32_FLOAT,
    };

    let bg = [12u8, 18u8, 24u8, 255u8];
    let as_stages = SHADER_STAGE_TASK_BIT_EXT | SHADER_STAGE_MESH_BIT_EXT;
    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: MESHLET_BUF,
            before: 0,
            after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: CB1,
            before: 0,
            after: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: CB2,
            before: 0,
            after: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(bg[0]) / 255.0,
                f32::from(bg[1]) / 255.0,
                f32::from(bg[2]) / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        // Pass 1: AS filters 6 -> 4 meshlets and dispatches DispatchMesh(4, 1, 1, payload).
        D3d12ExecCommand::DispatchMesh {
            pso_id: 537_300,
            bindings: vec![
                cbuf_slot(as_stages, b_as_cb, CB1, 256),
                storage_slot(
                    as_stages,
                    b_as_srv,
                    2,
                    MESHLET_BUF,
                    meshlet_bytes.len() as u64,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Pass 2: AS dispatches 2 overlapping meshlets (1 far rejected, 1 near accepted).
        D3d12ExecCommand::DispatchMesh {
            pso_id: 537_300,
            bindings: vec![
                cbuf_slot(as_stages, b_as_cb, CB2, 256),
                storage_slot(
                    as_stages,
                    b_as_srv,
                    2,
                    MESHLET_BUF,
                    meshlet_bytes.len() as u64,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (MESHLET_BUF, meshlet_bytes.as_slice()),
                (CB1, cb1_bytes.as_slice()),
                (CB2, cb2_bytes.as_slice()),
            ],
            &[(RB, rb_bytes)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry537 AS+MS+PS depth-tested batch");
    assert_eq!(batch.draw_calls, 2);

    let img = find_rb(&batch.readback_buffers, RB);
    let rp = row_pitch as usize;

    // Background pixels (corners and center cross) must be untouched (proving culled meshlets
    // were filtered out by the amplification shader).
    for (bx, by) in [
        (0, 0),
        (63, 0),
        (0, 63),
        (63, 63),
        (32, 32),
        (32, 16),
        (16, 32),
    ] {
        assert_eq!(
            px(img, rp, bx, by),
            bg,
            "AS+MS background ({bx},{by}) must remain clear color"
        );
    }

    // All 4 quadrants (with D3D12 +Y up):
    //   TL center=(16, 16), TR center=(48, 16), BL center=(16, 48), BR center=(48, 48).
    assert_px_near(px(img, rp, 48, 16), [32, 224, 48, 255], 1, "mesh TR");
    assert_px_near(px(img, rp, 16, 48), [32, 96, 240, 255], 1, "mesh BL");
    assert_px_near(px(img, rp, 48, 48), [240, 200, 32, 255], 1, "mesh BR");

    // TL depth-rejected ring (around center where far z=0.85 overlapped z=0.50): MUST stay red!
    for (sx, sy) in [(9, 16), (23, 16), (16, 9), (16, 23)] {
        assert_px_near(
            px(img, rp, sx, sy),
            [240, 32, 32, 255],
            1,
            &format!("mesh TL depth-rejected ({sx},{sy})"),
        );
    }

    // TL near center patch (z=0.20 < 0.50): MUST be overwritten with magenta!
    for (sx, sy) in [(16, 16), (14, 14), (18, 18)] {
        assert_px_near(
            px(img, rp, sx, sy),
            [224, 32, 224, 255],
            1,
            &format!("mesh TL depth-accepted ({sx},{sy})"),
        );
    }

    eprintln!(
        "[entry537 PASS] amp_and_mesh: AS filtered 6->4 meshlets, MS emitted 4 quadrant quads + D32_FLOAT depth reject/accept verified"
    );

    assert_zero_leaks(&mut exec, &all_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
