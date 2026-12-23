//! Entry #720: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Hardware DXR BLAS + TLAS build (`ALLOW_UPDATE`), inline `RayQuery` compute shader
//!    writing hit/miss, `InstanceID`, and triangle barycentrics to a `32x32` `RWTexture2D`,
//!    followed by in-place TLAS instance transform refit (`PERFORM_UPDATE`) moving instance 1
//!    to a new quadrant and re-verifying the updated hit region. On adapters without hardware
//!    ray query support, verifies clean capability reporting without crashing or leaking.
//! 2. 3-queue cross-queue timeline fence chain (`Copy` -> `Async Compute` -> `Direct` Graphics
//!    -> Readback) stress across an 8-wave pipelined workload with bit-exact readback.
//! 3. Dynamic multi-root-table CBV/SRV/UAV/Sampler binding rotation and per-batch descriptor
//!    recycling across 32 consecutive graphics+compute batches, verifying zero pool exhaustion,
//!    zero stale binding bleed, and exact readback on batches 1, 16, and 32.
//! 4. Zero-leak teardown assertions (`active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, `recycled=(0, 0)`) on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtGeomSpec, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE, D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
    D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE, PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    ray_tracing_supported: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry720")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry720_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry720 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        ray_tracing_supported: vk_dev.supports_hardware_ray_query(),
    };
    eprintln!(
        "[entry720] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} ray_tracing_supported={}",
        caps.device_name, info.vendor_id, info.device_id, caps.ray_tracing_supported,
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

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
        .spirv_binding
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
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    (opt, convert_bindings(&compiled.bindings, binding_offset))
}

const fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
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
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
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
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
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
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn barrier_cmd(resource_id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id,
        before,
        after,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba32f(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn read_rgba32u(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry720 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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

fn encode_tlas_instance(
    sx: f32,
    sy: f32,
    tx: f32,
    ty: f32,
    instance_id: u32,
    mask: u8,
) -> [u8; 64] {
    let mut desc = [0u8; 64];
    let mat: [f32; 12] = [sx, 0.0, 0.0, tx, 0.0, sy, 0.0, ty, 0.0, 0.0, 1.0, 0.0];
    for (i, v) in mat.iter().enumerate() {
        desc[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    let id_and_mask = (instance_id & 0x00FF_FFFF) | (u32::from(mask) << 24);
    desc[48..52].copy_from_slice(&id_and_mask.to_le_bytes());
    // Bytes 52..56: instanceShaderBindingTableRecordOffset (0) | flags (0)
    // Bytes 56..64: BLAS device address patched by executor from instance_blas_targets
    desc
}

#[test]
fn entry720_dxr_blas_tlas_refit_and_inline_rayquery_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dxr_rayquery") else {
        return;
    };

    const VB_ID: u64 = 720_101;
    const BLAS_ID: u64 = 720_102;
    const TLAS_ID: u64 = 720_103;
    const SCRATCH_ID: u64 = 720_104;
    const INST_ID: u64 = 720_105;
    const OUT_TEX_ID: u64 = 720_106;
    const RB_ID: u64 = 720_107;

    // 2-triangle unit quad in the z = 1.0 plane covering [0,1] x [0,1].
    let verts: [f32; 18] = [
        0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, // triangle 0
        0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, // triangle 1
    ];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: VB_ID,
        vertex_offset: 0,
        vertex_count: 6,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let geom_specs = [D3d12ExecRtGeomSpec::Triangles(tri_spec[0].clone())];

    let build_flags =
        D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE | D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE;
    let blas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(false, &geom_specs, 0, build_flags)
        .expect("query BLAS prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(true, &[], 2, build_flags)
        .expect("query TLAS prebuild info");
    assert!(blas_info.result_data_max_size_bytes > 0);
    assert!(tlas_info.result_data_max_size_bytes > 0);

    if !caps.ray_tracing_supported {
        // Verify clean Unsupported error on adapters without VK_KHR_ray_query / AS support.
        let scratch_sz = blas_info
            .scratch_data_size_bytes
            .max(tlas_info.scratch_data_size_bytes)
            .max(65_536);
        let probe_res = vec![
            make_buffer_spec(VB_ID, 256, true, false),
            make_buffer_spec(
                BLAS_ID,
                blas_info.result_data_max_size_bytes.max(4096),
                false,
                false,
            ),
            make_buffer_spec(SCRATCH_ID, scratch_sz, false, false),
        ];
        let probe_cmds = vec![D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: BLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        }];
        let err = exec
            .execute_batch(
                &probe_res,
                &[(VB_ID, &vb_bytes)],
                &[],
                &[],
                &[],
                &probe_cmds,
                None,
            )
            .expect_err("BuildRaytracingAsEx should cleanly report Unsupported on non-RT adapter");
        assert_eq!(
            err.kind(),
            al_core::ErrorKind::Unsupported,
            "expected ErrorKind::Unsupported on {}, got {err:?}",
            caps.device_name
        );
        eprintln!(
            "[entry720] dxr_rayquery: adapter=`{}` lacks hardware ray_query; verified clean Unsupported capability report",
            caps.device_name
        );
        cleanup_and_check_leaks(&mut exec, &[VB_ID, BLAS_ID, SCRATCH_ID], "dxr_unsupported");
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let cs_hlsl = r#"
RaytracingAccelerationStructure g_scene : register(t0);
RWTexture2D<float4> g_out : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 32u || dtid.y >= 32u) {
        return;
    }
    RayDesc ray;
    ray.Origin = float3(((float)dtid.x + 0.5f) / 32.0f, ((float)dtid.y + 0.5f) / 32.0f, 0.0f);
    ray.TMin = 0.001f;
    ray.Direction = float3(0.0f, 0.0f, 1.0f);
    ray.TMax = 10.0f;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_scene, RAY_FLAG_NONE, 0xFFu, ray);
    while (q.Proceed()) {}

    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float2 bary = q.CommittedTriangleBarycentrics();
        g_out[dtid.xy] = float4(1.0f, (float)q.CommittedInstanceID(), bary.x, bary.y);
    } else {
        g_out[dtid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
"#;
    let (cs_spirv, cs_bindings) =
        compile_hlsl_opt("entry720_rayquery_cs", cs_hlsl, "main", "cs_6_5", 0);
    let tlas_slot = find_binding(&cs_bindings, 11, 0);
    let uav_slot = find_binding(&cs_bindings, 10, 0);

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 720_001,
        cs_spirv,
        bindings: cs_bindings,
    };

    let width = 32u32;
    let height = 32u32;
    let pitch = aligned_pitch(width * 16);
    let rb_bytes = (pitch * height) as usize;
    let scratch_sz = blas_info
        .scratch_data_size_bytes
        .max(tlas_info.scratch_data_size_bytes)
        .max(tlas_info.update_scratch_data_size_bytes)
        .max(65_536);

    let resources = vec![
        make_buffer_spec(VB_ID, 256, true, false),
        make_buffer_spec(
            BLAS_ID,
            blas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(
            TLAS_ID,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(SCRATCH_ID, scratch_sz, false, false),
        make_buffer_spec(INST_ID, 256, true, false),
        make_tex2d_spec(
            OUT_TEX_ID,
            width,
            height,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
        ),
        make_buffer_spec(RB_ID, rb_bytes as u64, false, true),
    ];

    // Pass 1: Instance 0 (ID=10) in left half x=[2..14), y=[4..28);
    //         Instance 1 (ID=20) in top-right quadrant x=[18..30), y=[2..14).
    let mut inst_pass1 = Vec::with_capacity(128);
    inst_pass1.extend_from_slice(&encode_tlas_instance(0.375, 0.75, 0.0625, 0.125, 10, 0xFF));
    inst_pass1.extend_from_slice(&encode_tlas_instance(
        0.375, 0.375, 0.5625, 0.0625, 20, 0xFF,
    ));

    let trace_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: tlas_slot,
            kind: 11,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: TLAS_ID,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: uav_slot,
            kind: 10,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: OUT_TEX_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            },
        },
    ];

    let pass1_cmds = vec![
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: BLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: TLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: None,
            src_offset: 0,
            build_flags,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: INST_ID,
                instance_buf_offset: 0,
                instance_count: 2,
                instance_blas_targets: vec![(BLAS_ID, 0), (BLAS_ID, 0)],
            },
        },
        barrier_cmd(
            OUT_TEX_ID,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: cmp_pso.id,
            bindings: trace_bindings.clone(),
            x: 4,
            y: 4,
            z: 1,
        },
        barrier_cmd(
            OUT_TEX_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width,
            height,
            src_tex_id: OUT_TEX_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res1 = exec
        .execute_batch(
            &resources,
            &[(VB_ID, &vb_bytes), (INST_ID, &inst_pass1)],
            &[(RB_ID, rb_bytes)],
            &[],
            std::slice::from_ref(&cmp_pso),
            &pass1_cmds,
            None,
        )
        .expect("Pass 1 DXR BLAS+TLAS build & RayQuery trace");
    let data1 = find_rb(&res1.readback_buffers, RB_ID);

    let mut pass1_id10_hits = 0u32;
    let mut pass1_id20_hits = 0u32;
    let mut pass1_misses = 0u32;
    for y in 0..height {
        for x in 0..width {
            let [hit, inst_id, bu, bv] = read_rgba32f(data1, pitch as usize, x, y);
            let in_inst0 = (2..14).contains(&x) && (4..28).contains(&y);
            let in_inst1 = (18..30).contains(&x) && (2..14).contains(&y);
            if in_inst0 {
                assert_eq!(hit, 1.0, "pass1 ({x},{y}) expected hit on inst0");
                assert_eq!(inst_id, 10.0, "pass1 ({x},{y}) expected InstanceID=10");
                assert!(
                    (-0.001..=1.001).contains(&bu)
                        && (-0.001..=1.001).contains(&bv)
                        && (bu + bv) <= 1.002,
                    "pass1 ({x},{y}) invalid barycentrics ({bu}, {bv})"
                );
                pass1_id10_hits += 1;
            } else if in_inst1 {
                assert_eq!(hit, 1.0, "pass1 ({x},{y}) expected hit on inst1");
                assert_eq!(inst_id, 20.0, "pass1 ({x},{y}) expected InstanceID=20");
                assert!(
                    (-0.001..=1.001).contains(&bu)
                        && (-0.001..=1.001).contains(&bv)
                        && (bu + bv) <= 1.002,
                    "pass1 ({x},{y}) invalid barycentrics ({bu}, {bv})"
                );
                pass1_id20_hits += 1;
            } else {
                assert_eq!(
                    hit, 0.0,
                    "pass1 ({x},{y}) expected miss, got hit={hit} id={inst_id}"
                );
                assert_eq!(inst_id, 0.0, "pass1 ({x},{y}) expected miss id=0");
                pass1_misses += 1;
            }
        }
    }
    assert_eq!(pass1_id10_hits, 12 * 24);
    assert_eq!(pass1_id20_hits, 12 * 12);
    assert_eq!(pass1_misses, 32 * 32 - 12 * 24 - 12 * 12);

    // Pass 2: In-place TLAS refit (PERFORM_UPDATE) moving Instance 1 (ID=20)
    // from top-right x=[18..30), y=[2..14) to bottom-right x=[18..30), y=[18..30).
    let mut inst_pass2 = Vec::with_capacity(128);
    inst_pass2.extend_from_slice(&encode_tlas_instance(0.375, 0.75, 0.0625, 0.125, 10, 0xFF));
    inst_pass2.extend_from_slice(&encode_tlas_instance(
        0.375, 0.375, 0.5625, 0.5625, 20, 0xFF,
    ));

    let pass2_cmds = vec![
        D3d12ExecCommand::BuildRaytracingAsEx {
            dst_res_id: TLAS_ID,
            dst_offset: 0,
            scratch_res_id: SCRATCH_ID,
            scratch_offset: 0,
            src_res_id: Some(TLAS_ID),
            src_offset: 0,
            build_flags: build_flags | D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: INST_ID,
                instance_buf_offset: 0,
                instance_count: 2,
                instance_blas_targets: vec![(BLAS_ID, 0), (BLAS_ID, 0)],
            },
        },
        barrier_cmd(
            OUT_TEX_ID,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: cmp_pso.id,
            bindings: trace_bindings,
            x: 4,
            y: 4,
            z: 1,
        },
        barrier_cmd(
            OUT_TEX_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width,
            height,
            src_tex_id: OUT_TEX_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res2 = exec
        .execute_batch(
            &[],
            &[(INST_ID, &inst_pass2)],
            &[(RB_ID, rb_bytes)],
            &[],
            &[],
            &pass2_cmds,
            None,
        )
        .expect("Pass 2 TLAS PERFORM_UPDATE refit & RayQuery re-trace");
    let data2 = find_rb(&res2.readback_buffers, RB_ID);

    let mut pass2_id10_hits = 0u32;
    let mut pass2_id20_hits = 0u32;
    let mut pass2_misses = 0u32;
    for y in 0..height {
        for x in 0..width {
            let [hit, inst_id, bu, bv] = read_rgba32f(data2, pitch as usize, x, y);
            let in_inst0 = (2..14).contains(&x) && (4..28).contains(&y);
            let in_inst1_moved = (18..30).contains(&x) && (18..30).contains(&y);
            if in_inst0 {
                assert_eq!(hit, 1.0, "pass2 ({x},{y}) expected hit on inst0");
                assert_eq!(inst_id, 10.0, "pass2 ({x},{y}) expected InstanceID=10");
                assert!(
                    (-0.001..=1.001).contains(&bu)
                        && (-0.001..=1.001).contains(&bv)
                        && (bu + bv) <= 1.002,
                    "pass2 ({x},{y}) invalid barycentrics ({bu}, {bv})"
                );
                pass2_id10_hits += 1;
            } else if in_inst1_moved {
                assert_eq!(hit, 1.0, "pass2 ({x},{y}) expected hit on moved inst1");
                assert_eq!(inst_id, 20.0, "pass2 ({x},{y}) expected InstanceID=20");
                assert!(
                    (-0.001..=1.001).contains(&bu)
                        && (-0.001..=1.001).contains(&bv)
                        && (bu + bv) <= 1.002,
                    "pass2 ({x},{y}) invalid barycentrics ({bu}, {bv})"
                );
                pass2_id20_hits += 1;
            } else {
                assert_eq!(
                    hit, 0.0,
                    "pass2 ({x},{y}) expected miss (old inst1 should be cleared), got hit={hit} id={inst_id}"
                );
                assert_eq!(inst_id, 0.0, "pass2 ({x},{y}) expected miss id=0");
                pass2_misses += 1;
            }
        }
    }
    assert_eq!(pass2_id10_hits, 12 * 24);
    assert_eq!(pass2_id20_hits, 12 * 12);
    assert_eq!(pass2_misses, 32 * 32 - 12 * 24 - 12 * 12);

    eprintln!(
        "[entry720] dxr_rayquery PASS on `{}`: pass1(id10={pass1_id10_hits}, id20={pass1_id20_hits}, miss={pass1_misses}), pass2_refit(id10={pass2_id10_hits}, id20={pass2_id20_hits}, miss={pass2_misses})",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            VB_ID, BLAS_ID, TLAS_ID, SCRATCH_ID, INST_ID, OUT_TEX_ID, RB_ID,
        ],
        "dxr_rayquery",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

fn ref_wave_transform(seed: u32, mul: u32, add: u32, xor_mask: u32) -> [u32; 4] {
    let r = seed.wrapping_mul(mul).wrapping_add(add) ^ xor_mask;
    let g = seed
        .wrapping_add(17)
        .wrapping_mul(mul ^ 3)
        .wrapping_add(add.wrapping_mul(5))
        ^ (xor_mask >> 1);
    let b = (seed.wrapping_mul(31) ^ add).wrapping_add(mul.wrapping_mul(13));
    let a = 0x7200_0000u32 | ((seed & 0xFFFF) ^ (add & 0xFFFF));
    [r, g, b, a]
}

#[test]
fn entry720_three_queue_fence_chain_8wave_stress_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("three_queue_fence_chain") else {
        return;
    };

    const WAVES: u64 = 8;
    const FENCE_COPY_TO_CMP: u64 = 720_201;
    const FENCE_CMP_TO_GFX: u64 = 720_202;
    const FENCE_GFX_DONE: u64 = 720_203;
    const UP_BASE: u64 = 720_210;
    const IN_BASE: u64 = 720_220;
    const CMP_OUT_BASE: u64 = 720_230;
    const RT_ID: u64 = 720_250;
    const RB_ID: u64 = 720_251;

    let cs_hlsl = r#"
StructuredBuffer<uint> g_in : register(t0);
RWStructuredBuffer<uint> g_out : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint seed = g_in[0];
    uint mul = g_in[1];
    uint add = g_in[2];
    uint xor_mask = g_in[3];
    g_out[0] = (seed * mul + add) ^ xor_mask;
    g_out[1] = ((seed + 17u) * (mul ^ 3u) + add * 5u) ^ (xor_mask >> 1u);
    g_out[2] = ((seed * 31u) ^ add) + (mul * 13u);
    g_out[3] = 0x72000000u | ((seed & 0xFFFFu) ^ (add & 0xFFFFu));
}
"#;
    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    return float4(pos, 0.0f, 1.0f);
}
"#;
    let ps_hlsl = r#"
StructuredBuffer<uint> g_tile : register(t0);

uint4 main() : SV_Target0 {
    return uint4(g_tile[0], g_tile[1], g_tile[2], g_tile[3]);
}
"#;

    let (cs_spirv, cs_bindings) = compile_hlsl_opt("entry720_mq_cs", cs_hlsl, "main", "cs_5_0", 0);
    let (vs_spirv, _) = compile_hlsl_opt("entry720_mq_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spirv, ps_bindings) = compile_hlsl_opt(
        "entry720_mq_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_in_slot = find_binding(&cs_bindings, 2, 0);
    let cs_out_slot = find_binding(&cs_bindings, 4, 0);
    let ps_tile_slot = find_binding(&ps_bindings, 2, 0);

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 720_010,
        cs_spirv,
        bindings: cs_bindings,
    };
    let gfx_pso = base_gfx_pso(
        720_011,
        vs_spirv,
        ps_spirv,
        ps_bindings,
        DXGI_FORMAT_R32G32B32A32_UINT,
    );

    let rt_w = 64u32;
    let rt_h = 32u32;
    let pitch = aligned_pitch(rt_w * 16);
    let rb_bytes = (pitch * rt_h) as usize;

    let mut resources = Vec::new();
    let mut all_ids = Vec::new();
    for w in 0..WAVES {
        resources.push(make_buffer_spec(UP_BASE + w, 256, true, false));
        resources.push(make_buffer_spec(IN_BASE + w, 256, false, false));
        resources.push(make_buffer_spec(CMP_OUT_BASE + w, 256, false, false));
        all_ids.extend_from_slice(&[UP_BASE + w, IN_BASE + w, CMP_OUT_BASE + w]);
    }
    resources.push(make_tex2d_spec(
        RT_ID,
        rt_w,
        rt_h,
        DXGI_FORMAT_R32G32B32A32_UINT,
        true,
    ));
    resources.push(make_buffer_spec(RB_ID, rb_bytes as u64, false, true));
    all_ids.extend_from_slice(&[RT_ID, RB_ID]);

    exec.create_fence(FENCE_COPY_TO_CMP, 0)
        .expect("create FENCE_COPY_TO_CMP");
    exec.create_fence(FENCE_CMP_TO_GFX, 0)
        .expect("create FENCE_CMP_TO_GFX");
    exec.create_fence(FENCE_GFX_DONE, 0)
        .expect("create FENCE_GFX_DONE");

    // Pre-create resources, pipelines, and clear RT on Direct queue synchronously.
    let init_cmds = vec![D3d12ExecCommand::ClearRtv {
        resource_id: RT_ID,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 0.0],
        rects: Vec::new(),
    }];
    exec.execute_batch(
        &resources,
        &[],
        &[],
        std::slice::from_ref(&gfx_pso),
        std::slice::from_ref(&cmp_pso),
        &init_cmds,
        None,
    )
    .expect("initialize 3-queue resources");

    let mut expected_tiles = Vec::with_capacity(WAVES as usize);
    for w in 0..WAVES {
        let step = w + 1;
        let seed = 0x1020_3040u32.wrapping_add((w as u32).wrapping_mul(0x0101_0107));
        let mul = 17u32 + (w as u32) * 6;
        let add = 0x0055_AA00u32 ^ ((w as u32) * 0x1234);
        let xor_mask = 0xA55A_00FFu32.rotate_left(w as u32 * 3);
        expected_tiles.push(ref_wave_transform(seed, mul, add, xor_mask));

        let payload: Vec<u8> = [seed, mul, add, xor_mask]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        // Stage 1: Copy queue uploads payload into device-local input buffer and signals FENCE_COPY_TO_CMP.
        let copy_cmds = vec![D3d12ExecCommand::CopyBufferRegion {
            dst_id: IN_BASE + w,
            dst_offset: 0,
            src_id: UP_BASE + w,
            src_offset: 0,
            num_bytes: 16,
        }];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &[],
            &[(UP_BASE + w, &payload)],
            &[],
            &[],
            &[],
            &copy_cmds,
            &[],
            &[(FENCE_COPY_TO_CMP, step)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {w} Copy queue submit failed: {e:?}"));

        // Stage 2: Async Compute queue waits on Copy fence, transforms payload, signals FENCE_CMP_TO_GFX.
        let cmp_cmds = vec![D3d12ExecCommand::Dispatch {
            pso_id: cmp_pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_in_slot,
                    kind: 2,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: IN_BASE + w,
                        offset: 0,
                        size: 16,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_out_slot,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: CMP_OUT_BASE + w,
                        offset: 0,
                        size: 16,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        }];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &[],
            &cmp_cmds,
            &[(FENCE_COPY_TO_CMP, step)],
            &[(FENCE_CMP_TO_GFX, step)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {w} Async Compute queue submit failed: {e:?}"));

        // Stage 3: Direct Graphics queue waits on Compute fence, draws tile into RT, signals FENCE_GFX_DONE.
        let tile_x = ((w % 4) as i32) * 16;
        let tile_y = ((w / 4) as i32) * 16;
        let gfx_cmds = vec![
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[
                tile_x as f32,
                tile_y as f32,
                16.0,
                16.0,
                0.0,
                1.0,
            ]]),
            D3d12ExecCommand::SetScissors(vec![[tile_x, tile_y, tile_x + 16, tile_y + 16]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: gfx_pso.id,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: ps_tile_slot,
                    kind: 2,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: CMP_OUT_BASE + w,
                        offset: 0,
                        size: 16,
                    },
                }],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &[],
            &[],
            &gfx_cmds,
            &[(FENCE_CMP_TO_GFX, step)],
            &[(FENCE_GFX_DONE, step)],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("wave {w} Direct Graphics queue submit failed: {e:?}"));
    }

    // Final readback batch waits on wave 8 completion on Direct queue.
    let rb_cmds = vec![
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: rt_w,
            height: rt_h,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(RB_ID, rb_bytes)],
            &[],
            &[],
            &rb_cmds,
            &[(FENCE_GFX_DONE, WAVES)],
            &[],
            true,
            None,
        )
        .expect("3-queue final readback batch");

    assert_eq!(
        exec.fence_completed_value(FENCE_COPY_TO_CMP)
            .expect("FENCE_COPY_TO_CMP value"),
        WAVES
    );
    assert_eq!(
        exec.fence_completed_value(FENCE_CMP_TO_GFX)
            .expect("FENCE_CMP_TO_GFX value"),
        WAVES
    );
    assert_eq!(
        exec.fence_completed_value(FENCE_GFX_DONE)
            .expect("FENCE_GFX_DONE value"),
        WAVES
    );

    let data = find_rb(&res.readback_buffers, RB_ID);
    for (w_idx, &expected) in expected_tiles.iter().enumerate() {
        let base_x = (w_idx as u32 % 4) * 16;
        let base_y = (w_idx as u32 / 4) * 16;
        for dy in 0..16 {
            for dx in 0..16 {
                let got = read_rgba32u(data, pitch as usize, base_x + dx, base_y + dy);
                assert_eq!(
                    got,
                    expected,
                    "wave {w_idx} pixel ({},{}) mismatch: got {got:#x?}, expected {expected:#x?}",
                    base_x + dx,
                    base_y + dy
                );
            }
        }
    }

    eprintln!(
        "[entry720] three_queue_fence_chain PASS on `{}`: 8 waves (24 async Copy->Compute->Direct submits) bit-exact across 64x32 RGBA32U RT",
        caps.device_name
    );

    exec.destroy_fence(FENCE_COPY_TO_CMP);
    exec.destroy_fence(FENCE_CMP_TO_GFX);
    exec.destroy_fence(FENCE_GFX_DONE);
    cleanup_and_check_leaks(&mut exec, &all_ids, "three_queue_fence_chain");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry720_dynamic_descriptor_table_rotation_32batch_churn_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("desc_churn_32batch") else {
        return;
    };

    const RING: u64 = 4;
    const BATCHES: u32 = 32;
    const CBV_CMP_BASE: u64 = 720_300;
    const CBV_GFX_BASE: u64 = 720_310;
    const SRV_BUF_BASE: u64 = 720_320;
    const SRV_TEX_BASE: u64 = 720_330;
    const SRV_TEX_UP_BASE: u64 = 720_340;
    const UAV_BUF_BASE: u64 = 720_350;
    const RT_BASE: u64 = 720_360;
    const RB_CMP_ID: u64 = 720_370;
    const RB_GFX_ID: u64 = 720_371;

    let cs_hlsl = r#"
cbuffer CmpParams : register(b0) {
    uint g_batch_id;
    uint g_salt;
    uint2 g_pad;
};
StructuredBuffer<uint> g_srv : register(t0);
RWStructuredBuffer<uint> g_uav : register(u0);

[numthreads(4, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    g_uav[i] = (g_srv[i] ^ (g_batch_id * 0x01010101u)) + g_salt + i;
}
"#;
    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    return float4(pos, 0.0f, 1.0f);
}
"#;
    let ps_hlsl = r#"
cbuffer GfxParams : register(b0) {
    float4 g_tint;
};
Texture2D<float4> g_tex : register(t0);
StructuredBuffer<uint> g_cmp_out : register(t1);
SamplerState g_samp : register(s0);

float4 main() : SV_Target0 {
    float4 t = g_tex.SampleLevel(g_samp, float2(0.5f, 0.5f), 0.0f);
    return float4(
        t.r + g_tint.r,
        t.g + g_tint.g,
        (float)(g_cmp_out[0] & 0xFFFFu),
        (float)(g_cmp_out[3] & 0xFFFFu)
    );
}
"#;

    let (cs_spirv, cs_bindings) =
        compile_hlsl_opt("entry720_churn_cs", cs_hlsl, "main", "cs_5_0", 0);
    let (vs_spirv, _) = compile_hlsl_opt("entry720_churn_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spirv, ps_bindings) = compile_hlsl_opt(
        "entry720_churn_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_cbv_slot = find_binding(&cs_bindings, 0, 0);
    let cs_srv_slot = find_binding(&cs_bindings, 2, 0);
    let cs_uav_slot = find_binding(&cs_bindings, 4, 0);
    let ps_cbv_slot = find_binding(&ps_bindings, 0, 0);
    let ps_tex_slot = find_binding(&ps_bindings, 1, 0);
    let ps_buf_slot = find_binding(&ps_bindings, 2, 1);
    let ps_samp_slot = find_binding(&ps_bindings, 3, 0);

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 720_020,
        cs_spirv,
        bindings: cs_bindings,
    };
    let gfx_pso = base_gfx_pso(
        720_021,
        vs_spirv,
        ps_spirv,
        ps_bindings,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );

    let tex_w = 8u32;
    let tex_h = 8u32;
    let tex_up_pitch = aligned_pitch(tex_w * 4);
    let tex_up_bytes = (tex_up_pitch * tex_h) as usize;
    let rt_pitch = aligned_pitch(tex_w * 16);
    let rt_rb_bytes = (rt_pitch * tex_h) as usize;

    let mut resources = Vec::new();
    let mut all_ids = Vec::new();
    for i in 0..RING {
        resources.push(make_buffer_spec(CBV_CMP_BASE + i, 256, true, false));
        resources.push(make_buffer_spec(CBV_GFX_BASE + i, 256, true, false));
        resources.push(make_buffer_spec(SRV_BUF_BASE + i, 256, true, false));
        resources.push(make_tex2d_spec(
            SRV_TEX_BASE + i,
            tex_w,
            tex_h,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ));
        resources.push(make_buffer_spec(
            SRV_TEX_UP_BASE + i,
            tex_up_bytes as u64,
            true,
            false,
        ));
        resources.push(make_buffer_spec(UAV_BUF_BASE + i, 256, false, false));
        all_ids.extend_from_slice(&[
            CBV_CMP_BASE + i,
            CBV_GFX_BASE + i,
            SRV_BUF_BASE + i,
            SRV_TEX_BASE + i,
            SRV_TEX_UP_BASE + i,
            UAV_BUF_BASE + i,
        ]);
    }
    for i in 0..2u64 {
        resources.push(make_tex2d_spec(
            RT_BASE + i,
            tex_w,
            tex_h,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            true,
        ));
        all_ids.push(RT_BASE + i);
    }
    resources.push(make_buffer_spec(RB_CMP_ID, 256, false, true));
    resources.push(make_buffer_spec(RB_GFX_ID, rt_rb_bytes as u64, false, true));
    all_ids.extend_from_slice(&[RB_CMP_ID, RB_GFX_ID]);

    // Distinct SRV buffer contents and SRV texture colors for each of the 4 ring slots.
    let srv_buf_seeds: [[u32; 4]; 4] = [
        [0x1111_0001, 0x1111_0002, 0x1111_0003, 0x1111_0004],
        [0x2222_0010, 0x2222_0020, 0x2222_0030, 0x2222_0040],
        [0x3333_0100, 0x3333_0200, 0x3333_0300, 0x3333_0400],
        [0x4444_1000, 0x4444_2000, 0x4444_3000, 0x4444_4000],
    ];
    let srv_tex_rgba: [[u8; 4]; 4] = [
        [51, 102, 0, 255],
        [102, 153, 0, 255],
        [153, 204, 0, 255],
        [204, 51, 0, 255],
    ];

    let mut srv_buf_bytes: Vec<Vec<u8>> = Vec::new();
    let mut srv_tex_bytes: Vec<Vec<u8>> = Vec::new();
    let mut init_cmds = Vec::new();
    for i in 0..4usize {
        srv_buf_bytes.push(
            srv_buf_seeds[i]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        );
        let mut tex_data = vec![0u8; tex_up_bytes];
        for y in 0..tex_h {
            for x in 0..tex_w {
                let off = y as usize * tex_up_pitch as usize + x as usize * 4;
                tex_data[off..off + 4].copy_from_slice(&srv_tex_rgba[i]);
            }
        }
        srv_tex_bytes.push(tex_data);
        let tid = SRV_TEX_BASE + i as u64;
        init_cmds.push(barrier_cmd(
            tid,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ));
        init_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tid,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: SRV_TEX_UP_BASE + i as u64,
            src_offset: 0,
            row_pitch: tex_up_pitch,
            width: tex_w,
            height: tex_h,
            depth: 1,
        });
        init_cmds.push(barrier_cmd(
            tid,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ));
    }

    let init_uploads: Vec<(u64, &[u8])> = (0..4usize)
        .flat_map(|i| {
            [
                (SRV_BUF_BASE + i as u64, srv_buf_bytes[i].as_slice()),
                (SRV_TEX_UP_BASE + i as u64, srv_tex_bytes[i].as_slice()),
            ]
        })
        .collect();
    exec.execute_batch(
        &resources,
        &init_uploads,
        &[],
        std::slice::from_ref(&gfx_pso),
        std::slice::from_ref(&cmp_pso),
        &init_cmds,
        None,
    )
    .expect("initialize 32-batch descriptor churn resources");

    let mut verified_batches = 0u32;
    for batch in 1..=BATCHES {
        let cbv_idx = u64::from(batch % 4);
        let srv_buf_idx = u64::from((batch + 1) % 4);
        let srv_tex_idx = u64::from((batch + 2) % 4);
        let uav_idx = u64::from((batch + 3) % 4);
        let rt_idx = u64::from(batch % 2);

        let salt = batch.wrapping_mul(37).wrapping_add(11);
        let cmp_cbv: Vec<u8> = [batch, salt, 0u32, 0u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let tint_r = (batch as f32) * 0.25;
        let tint_g = (batch as f32) * 0.5;
        let gfx_cbv: Vec<u8> = [tint_r, tint_g, 0.0f32, 1.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let do_verify = batch == 1 || batch == 16 || batch == 32;
        let uav_res = UAV_BUF_BASE + uav_idx;
        let rt_res = RT_BASE + rt_idx;

        let mut cmds = vec![
            D3d12ExecCommand::Dispatch {
                pso_id: cmp_pso.id,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_cbv_slot,
                        kind: 0,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: CBV_CMP_BASE + cbv_idx,
                            offset: 0,
                            size: 16,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_srv_slot,
                        kind: 2,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: SRV_BUF_BASE + srv_buf_idx,
                            offset: 0,
                            size: 16,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_uav_slot,
                        kind: 4,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: uav_res,
                            offset: 0,
                            size: 16,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            barrier_cmd(
                uav_res,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(rt_res, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, tex_w as f32, tex_h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, tex_w as i32, tex_h as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: gfx_pso.id,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_cbv_slot,
                        kind: 0,
                        stages: SHADER_STAGE_PIXEL_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: CBV_GFX_BASE + cbv_idx,
                            offset: 0,
                            size: 16,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_tex_slot,
                        kind: 1,
                        stages: SHADER_STAGE_PIXEL_BIT,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: SRV_TEX_BASE + srv_tex_idx,
                            most_detailed_mip: 0,
                            mip_levels: 1,
                            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            first_array_slice: 0,
                            array_size: 1,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_buf_slot,
                        kind: 2,
                        stages: SHADER_STAGE_PIXEL_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: uav_res,
                            offset: 0,
                            size: 16,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: ps_samp_slot,
                        kind: 3,
                        stages: SHADER_STAGE_PIXEL_BIT,
                        payload: D3d12ExecResolvedBinding::Sampler {
                            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            mip_lod_bias: 0.0,
                            max_anisotropy: 1,
                            comparison_func: D3D12_COMPARISON_FUNC_NEVER,
                            border_color: 0,
                            custom_border_rgba: None,
                            min_lod: 0.0,
                            max_lod: 1000.0,
                        },
                    },
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ];

        if do_verify {
            cmds.push(barrier_cmd(
                uav_res,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ));
            cmds.push(D3d12ExecCommand::CopyBufferRegion {
                dst_id: RB_CMP_ID,
                dst_offset: 0,
                src_id: uav_res,
                src_offset: 0,
                num_bytes: 16,
            });
            cmds.push(barrier_cmd(
                rt_res,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ));
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_GFX_ID,
                dst_offset: 0,
                row_pitch: rt_pitch,
                width: tex_w,
                height: tex_h,
                src_tex_id: rt_res,
                src_mip: 0,
                src_array_slice: 0,
            });
        }
        cmds.push(barrier_cmd(
            uav_res,
            if do_verify {
                D3D12_RESOURCE_STATE_COPY_SOURCE
            } else {
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
            },
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
        if do_verify {
            cmds.push(barrier_cmd(
                rt_res,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ));
        }

        let rb_targets: Vec<(u64, usize)> = if do_verify {
            vec![(RB_CMP_ID, 16), (RB_GFX_ID, rt_rb_bytes)]
        } else {
            Vec::new()
        };

        let res = exec
            .execute_batch(
                &[],
                &[
                    (CBV_CMP_BASE + cbv_idx, &cmp_cbv),
                    (CBV_GFX_BASE + cbv_idx, &gfx_cbv),
                ],
                &rb_targets,
                &[],
                &[],
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("batch {batch} failed: {e:?}"));

        if do_verify {
            let expected_uav: [u32; 4] = std::array::from_fn(|i| {
                (srv_buf_seeds[srv_buf_idx as usize][i] ^ batch.wrapping_mul(0x0101_0101))
                    .wrapping_add(salt)
                    .wrapping_add(i as u32)
            });
            let cmp_data = find_rb(&res.readback_buffers, RB_CMP_ID);
            for (i, &exp) in expected_uav.iter().enumerate() {
                let got = u32::from_le_bytes(cmp_data[i * 4..(i + 1) * 4].try_into().unwrap());
                assert_eq!(
                    got, exp,
                    "batch {batch} compute UAV[{i}] mismatch: got {got:#x}, expected {exp:#x}"
                );
            }

            let tex_c = srv_tex_rgba[srv_tex_idx as usize];
            let exp_r = f32::from(tex_c[0]) / 255.0 + tint_r;
            let exp_g = f32::from(tex_c[1]) / 255.0 + tint_g;
            let exp_b = (expected_uav[0] & 0xFFFF) as f32;
            let exp_a = (expected_uav[3] & 0xFFFF) as f32;

            let gfx_data = find_rb(&res.readback_buffers, RB_GFX_ID);
            for y in 0..tex_h {
                for x in 0..tex_w {
                    let got = read_rgba32f(gfx_data, rt_pitch as usize, x, y);
                    assert!(
                        (got[0] - exp_r).abs() < 1e-3
                            && (got[1] - exp_g).abs() < 1e-3
                            && (got[2] - exp_b).abs() < 0.5
                            && (got[3] - exp_a).abs() < 0.5,
                        "batch {batch} gfx pixel ({x},{y}) mismatch: got {got:?}, expected [{exp_r}, {exp_g}, {exp_b}, {exp_a}]"
                    );
                }
            }
            verified_batches += 1;
        }
    }
    assert_eq!(verified_batches, 3);

    eprintln!(
        "[entry720] desc_churn_32batch PASS on `{}`: 32 rotating compute+graphics batches verified exact on batches 1, 16, 32",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "desc_churn_32batch");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
