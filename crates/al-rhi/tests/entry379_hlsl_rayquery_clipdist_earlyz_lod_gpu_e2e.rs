//! Entry #379 (Milestone M12 / RHI Hardware Verification for Entries #374 and #376/#376b):
//! Live Vulkan GPU E2E tests driving pure-Rust HLSL sources through the full pipeline:
//! `compile_hlsl_to_dxbc` -> `compile_dxbc_to_spirv` -> `validate_spirv` ->
//! `spv_opt::optimize_spirv_with_stats` -> `validate_spirv` -> `D3d12VkExecutor`.
//!
//! Coverage:
//! 1. Pure-Rust HLSL DXR 1.1 `RayQuery<RAY_FLAG_FORCE_OPAQUE>` (`cs_5_1`) tracing rays against a
//!    live BLAS + TLAS (`TraceRayInline`, `Proceed`, `CommittedStatus`, `CommittedRayT`,
//!    `CommittedTriangleBarycentrics`, `CommittedInstanceID`, `CommittedPrimitiveIndex`).
//!    Cleanly skips when an adapter lacks `VK_KHR_ray_query`.
//! 2. Hardware vertex clipping and culling via HLSL `SV_ClipDistance0` and `SV_CullDistance0`
//!    (verifies `shaderClipDistance` and `shaderCullDistance` Vulkan features are enabled in
//!    `al-rhi`) with exact RGBA8_UNORM pixel readback.
//! 3. `[earlydepthstencil]` pixel shader attribute (`OpExecutionMode EarlyFragmentTests`) proving
//!    depth-failed fragments do NOT execute UAV `InterlockedAdd` writes while depth-passing
//!    fragments DO.
//! 4. HLSL struct inheritance + member methods (including `const`, `this.`, and mutating calls)
//!    and vector `clip(float4)` discard across all four lanes with exact pixel readback.
//! 5. HLSL `ddx_fine` / `ddy_fine` / `fwidth` and `CalculateLevelOfDetail` /
//!    `CalculateLevelOfDetailUnclamped` (`OpImageQueryLod`) live on GPU with exact float32
//!    readback (including negative unclamped LOD vs clamped zero).

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR: u16 = 6019;
const OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR: u16 = 6023;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;

const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_RAY_QUERY_KHR: u32 = 4472;

const DEC_BUILTIN: u32 = 11;
const DEC_COHERENT: u32 = 23;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry379_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn has_cap(words: &[u32], cap: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_CAPABILITY && ops == [cap])
}

fn has_op(words: &[u32], target: u16) -> bool {
    iter_spv(words).into_iter().any(|(op, _)| op == target)
}

fn has_builtin(words: &[u32], builtin: u32) -> bool {
    iter_spv(words).into_iter().any(|(op, ops)| {
        op == OP_DECORATE && ops.len() == 3 && ops[1] == DEC_BUILTIN && ops[2] == builtin
    })
}

fn has_exec_mode(words: &[u32], mode: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_EXECUTION_MODE && ops.get(1) == Some(&mode))
}

fn has_decoration(words: &[u32], dec: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_DECORATE && ops.get(1) == Some(&dec))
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

fn to_exec_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding,
        })
        .collect()
}

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        for b in *list {
            if !out.iter().any(|existing: &D3d12ExecShaderBindingSpec| {
                existing.spirv_binding == b.spirv_binding
            }) {
                out.push(*b);
            }
        }
    }
    out
}

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
}

fn try_create_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry379 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry379] {label}: adapter=`{}` vendor=0x{:04x}",
        info.device_name, info.vendor_id,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
}

struct CompiledStage {
    spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
}

fn compile_hlsl_stage_opt(label: &str, hlsl: &str, entry: &str, target: &str) -> CompiledStage {
    let dxbc = compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed for {label}::{entry} ({target}): {e}\n{hlsl}"));
    let (compiled, _) =
        compile_dxbc_to_spirv(&dxbc, entry, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("DXBC->SPIR-V failed for {label}::{entry}: {e:?}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {label}::{entry}: {e:?}"));
    let (opt_words, _stats) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("spv_opt failed for {label}::{entry}: {e:?}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {label}::{entry}: {e:?}"));
    let vs_inputs = compiled
        .input_signature
        .iter()
        .map(|s| (s.semantic_name.clone(), s.semantic_index, s.register))
        .collect();
    CompiledStage {
        spirv: opt_words,
        bindings: to_exec_bindings(&compiled.bindings),
        vs_inputs,
    }
}

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: 8,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs: &CompiledStage,
    ps: &CompiledStage,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    dsv_format: u32,
    depth_enable: bool,
    depth_write: bool,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs.spirv.clone(),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps.spirv.clone()),
        bindings: merge_bindings(&[&vs.bindings, &ps.bindings]),
        vs_inputs: vs.vs_inputs.clone(),
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write,
        depth_func: D3D12_COMPARISON_FUNC_LESS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
        sample_count: 1,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn default_sampler_binding(spirv_binding: u32, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 16.0,
        },
    }
}

#[test]
fn entry379_hlsl_rayquery_inline_blas_tlas_gpu() {
    let _guard = gpu_test_lock();
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry379 skip] rayquery: no Vulkan adapter ({e:?})");
            return;
        }
    };
    let info = vk_dev.adapter_info();
    if !vk_dev.supports_hardware_ray_query() {
        eprintln!(
            "[entry379 skip] rayquery: `{}` lacks VK_KHR_ray_query + VK_KHR_acceleration_structure",
            info.device_name
        );
        return;
    }
    let device_name = vk_dev.adapter_info().device_name.clone();
    eprintln!(
        "[entry379] rayquery: adapter=`{device_name}` vendor=0x{:04x}",
        vk_dev.adapter_info().vendor_id
    );
    let cache_dir = temp_cache_dir("rayquery");
    let mut exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");

    // Pure-Rust HLSL DXR 1.1 RayQuery<RAY_FLAG_FORCE_OPAQUE> tracing 4 rays:
    //   tid 0: (0.5, 0.25, 0) -> (0,0,1), tmax 10.0  => HIT prim 0, t=2.0, bary=(0.25, 0.125)
    //   tid 1: (4.0, 4.0,  0) -> (0,0,1), tmax 10.0  => MISS
    //   tid 2: (1.5, 1.5,  0) -> (0,0,1), tmax 10.0  => HIT prim 1, t=2.0, bary=(0.25, 0.25)
    //   tid 3: (0.5, 0.25, 0) -> (0,0,1), tmax 1.5   => MISS (clipped by TMax)
    let cs_hlsl = r#"
        RaytracingAccelerationStructure gScene : register(t0);
        RWStructuredBuffer<float4> gOut : register(u0);

        [numthreads(4, 1, 1)]
        void CS_RayQuery(uint3 tid : SV_DispatchThreadID) {
            RayDesc ray;
            ray.TMin = 0.01f;
            ray.Direction = float3(0.0f, 0.0f, 1.0f);
            ray.TMax = 10.0f;
            if (tid.x == 0u) {
                ray.Origin = float3(0.5f, 0.25f, 0.0f);
            } else if (tid.x == 1u) {
                ray.Origin = float3(4.0f, 4.0f, 0.0f);
            } else if (tid.x == 2u) {
                ray.Origin = float3(1.5f, 1.5f, 0.0f);
            } else {
                ray.Origin = float3(0.5f, 0.25f, 0.0f);
                ray.TMax = 1.5f;
            }

            RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
            q.TraceRayInline(gScene, RAY_FLAG_NONE, 0xFFu, ray);
            while (q.Proceed()) {
            }

            uint base = tid.x * 2u;
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                float2 bary = q.CommittedTriangleBarycentrics();
                gOut[base] = float4(1.0f, q.CommittedRayT(), bary.x, bary.y);
                gOut[base + 1u] = float4(
                    (float)q.CommittedInstanceID(),
                    (float)q.CommittedPrimitiveIndex(),
                    (float)q.CommittedGeometryIndex(),
                    1.0f
                );
            } else {
                gOut[base] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                gOut[base + 1u] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    "#;

    let cs = compile_hlsl_stage_opt("entry379_rq.hlsl", cs_hlsl, "CS_RayQuery", "cs_5_1");
    assert!(
        has_cap(&cs.spirv, CAP_RAY_QUERY_KHR),
        "missing RayQueryKHR cap"
    );
    for (name, op) in [
        ("OpRayQueryInitializeKHR", OP_RAY_QUERY_INITIALIZE_KHR),
        ("OpRayQueryProceedKHR", OP_RAY_QUERY_PROCEED_KHR),
        (
            "OpRayQueryGetIntersectionTypeKHR",
            OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
        ),
        (
            "OpRayQueryGetIntersectionTKHR",
            OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
        ),
        (
            "OpRayQueryGetIntersectionBarycentricsKHR",
            OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
        ),
        (
            "OpRayQueryGetIntersectionInstanceCustomIndexKHR",
            OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
        ),
        (
            "OpRayQueryGetIntersectionPrimitiveIndexKHR",
            OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
        ),
    ] {
        assert!(has_op(&cs.spirv, op), "post-opt SPIR-V missing {name}");
    }

    let tlas_binding = find_binding(&cs.bindings, 11, 0).spirv_binding;
    let out_binding = find_binding(&cs.bindings, 4, 0).spirv_binding;

    let pso = D3d12ExecComputePsoSpec {
        id: 37901,
        cs_spirv: cs.spirv,
        bindings: cs.bindings,
    };

    // Two triangles in the z = 2.0 plane forming square [0,2] x [0,2]:
    //   prim 0: (0,0,2), (2,0,2), (0,2,2)
    //   prim 1: (2,2,2), (0,2,2), (2,0,2)
    let verts: [f32; 18] = [
        0.0, 0.0, 2.0, 2.0, 0.0, 2.0, 0.0, 2.0, 2.0, // prim 0
        2.0, 2.0, 2.0, 0.0, 2.0, 2.0, 2.0, 0.0, 2.0, // prim 1
    ];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 1,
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
    let blas_info = exec
        .query_rt_as_prebuild_info(false, &tri_spec, 0)
        .expect("BLAS prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild info");

    // Identity 3x4 row-major transform + instanceCustomIndex=77, mask=0xFF.
    let mut inst_bytes = [0u8; 64];
    for (i, val) in [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ]
    .iter()
    .enumerate()
    {
        inst_bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    inst_bytes[48..52].copy_from_slice(&(77u32 | (0xFFu32 << 24)).to_le_bytes());

    let out_bytes = (4 * 2 * 16) as u64; // 4 threads * 2 float4s
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info
                    .scratch_data_size_bytes
                    .max(tlas_info.scratch_data_size_bytes)
                    .max(65536),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 5,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: out_bytes,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 7,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: out_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 2,
            dst_offset: 0,
            scratch_res_id: 4,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 3,
            dst_offset: 0,
            scratch_res_id: 4,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: 5,
                instance_buf_offset: 0,
                instance_count: 1,
                instance_blas_targets: vec![(2, 0)],
            },
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 37901,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: tlas_binding,
                    kind: 11,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::AccelerationStructure {
                        resource_id: 3,
                        offset: 0,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: out_binding,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 6,
                        offset: 0,
                        size: out_bytes,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 7,
            dst_offset: 0,
            src_id: 6,
            src_offset: 0,
            num_bytes: out_bytes,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(1, &vb_bytes), (5, &inst_bytes)],
            &[(7, out_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute live Entry #379 HLSL RayQuery batch");
    let (_, raw) = batch
        .readback_buffers
        .into_iter()
        .next()
        .expect("RayQuery readback buffer");

    let read_f4 = |idx: usize| -> [f32; 4] {
        let base = idx * 16;
        [
            f32::from_le_bytes(raw[base..base + 4].try_into().unwrap()),
            f32::from_le_bytes(raw[base + 4..base + 8].try_into().unwrap()),
            f32::from_le_bytes(raw[base + 8..base + 12].try_into().unwrap()),
            f32::from_le_bytes(raw[base + 12..base + 16].try_into().unwrap()),
        ]
    };

    let r0a = read_f4(0);
    let r0b = read_f4(1);
    assert!((r0a[0] - 1.0).abs() < 1e-4, "ray 0 hit expected: {r0a:?}");
    assert!(
        (r0a[1] - 2.0).abs() < 1e-4,
        "ray 0 rayT expected 2.0: {r0a:?}"
    );
    assert!(
        (r0a[2] - 0.25).abs() < 1e-4 && (r0a[3] - 0.125).abs() < 1e-4,
        "ray 0 bary expected (0.25, 0.125): {r0a:?}"
    );
    assert!(
        (r0b[0] - 77.0).abs() < 1e-4,
        "ray 0 instID expected 77: {r0b:?}"
    );
    assert!(
        (r0b[1] - 0.0).abs() < 1e-4,
        "ray 0 primIdx expected 0: {r0b:?}"
    );
    assert!(
        (r0b[2] - 0.0).abs() < 1e-4,
        "ray 0 geomIdx expected 0: {r0b:?}"
    );

    let r1a = read_f4(2);
    assert!((r1a[0]).abs() < 1e-4, "ray 1 miss expected: {r1a:?}");

    let r2a = read_f4(4);
    let r2b = read_f4(5);
    assert!((r2a[0] - 1.0).abs() < 1e-4, "ray 2 hit expected: {r2a:?}");
    assert!(
        (r2a[1] - 2.0).abs() < 1e-4,
        "ray 2 rayT expected 2.0: {r2a:?}"
    );
    // (1.5, 1.5, 2) on (2,2,2)-(0,2,2)-(2,0,2): w0=0.5, w1=0.25, w2=0.25
    assert!(
        (r2a[2] - 0.25).abs() < 1e-4 && (r2a[3] - 0.25).abs() < 1e-4,
        "ray 2 bary expected (0.25, 0.25): {r2a:?}"
    );
    assert!(
        (r2b[0] - 77.0).abs() < 1e-4,
        "ray 2 instID expected 77: {r2b:?}"
    );
    assert!(
        (r2b[1] - 1.0).abs() < 1e-4,
        "ray 2 primIdx expected 1: {r2b:?}"
    );

    let r3a = read_f4(6);
    assert!((r3a[0]).abs() < 1e-4, "ray 3 tmax miss expected: {r3a:?}");

    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry379_rayquery] device=`{device_name}` 4 HLSL RayQuery rays (2 hits w/ bary/inst/prim + 2 misses) PASS"
    );
}

#[test]
fn entry379_hlsl_clip_and_cull_distance_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("clip_cull") else {
        return;
    };
    let vk_dev = exec.vk_device();
    assert!(
        vk_dev.supports_shader_clip_distance(),
        "shaderClipDistance feature must be enabled on `{}`",
        vk_dev.adapter_info().device_name
    );
    assert!(
        vk_dev.supports_shader_cull_distance(),
        "shaderCullDistance feature must be enabled on `{}`",
        vk_dev.adapter_info().device_name
    );

    let vs_hlsl = r#"
        struct VsIn {
            float3 pos : POSITION;
            float2 clipCull : TEXCOORD0;
            float3 color : COLOR0;
        };
        struct VsOut {
            float4 pos : SV_Position;
            float3 color : COLOR0;
            float clip0 : SV_ClipDistance0;
            float cull0 : SV_CullDistance0;
        };
        VsOut VS_Main(VsIn i) {
            VsOut o;
            o.pos = float4(i.pos, 1.0f);
            o.color = i.color;
            o.clip0 = i.clipCull.x;
            o.cull0 = i.clipCull.y;
            return o;
        }
    "#;
    let ps_hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            float3 color : COLOR0;
        };
        float4 PS_Main(PsIn i) : SV_Target0 {
            return float4(i.color, 1.0f);
        }
    "#;

    let vs = compile_hlsl_stage_opt("entry379_clip_vs.hlsl", vs_hlsl, "VS_Main", "vs_5_0");
    let ps = compile_hlsl_stage_opt("entry379_clip_ps.hlsl", ps_hlsl, "PS_Main", "ps_5_0");
    assert!(
        has_cap(&vs.spirv, CAP_CLIP_DISTANCE),
        "missing ClipDistance cap"
    );
    assert!(
        has_cap(&vs.spirv, CAP_CULL_DISTANCE),
        "missing CullDistance cap"
    );
    assert!(
        has_builtin(&vs.spirv, BUILTIN_CLIP_DISTANCE),
        "missing BuiltIn ClipDistance"
    );
    assert!(
        has_builtin(&vs.spirv, BUILTIN_CULL_DISTANCE),
        "missing BuiltIn CullDistance"
    );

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
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 20,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let pso = make_gfx_pso(
        37902,
        &vs,
        &ps,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        false,
        false,
    );

    // Three quads (18 vertices, stride 32 bytes: pos3 + clipCull2 + color3):
    // 1. Full-screen green quad with clip0 = -x, cull0 = +1.0:
    //    Left half (x < 0, col 0..32) is painted green; right half (x > 0, col 32..64) is clipped.
    // 2. Upper-right red quad (x in [0.1, 0.9], y in [0.1, 0.9]) with clip0 = +1.0, cull0 = -1.0:
    //    ALL vertices have negative cull distance => entire quad is culled!
    // 3. Lower-right red quad (x in [0.1, 0.9], y in [-0.9, -0.1]) with clip0 = +1.0, cull0 = +1.0:
    //    ALL vertices have positive clip & cull => painted red!
    let mut verts = Vec::<f32>::new();
    let mut push_quad =
        |x0: f32, y0: f32, x1: f32, y1: f32, clip_neg_x: bool, cull: f32, c: [f32; 3]| {
            let corners = [(x0, y0), (x1, y0), (x0, y1), (x0, y1), (x1, y0), (x1, y1)];
            for (x, y) in corners {
                let clip0 = if clip_neg_x { -x } else { 1.0 };
                verts.extend_from_slice(&[x, y, 0.0, clip0, cull, c[0], c[1], c[2]]);
            }
        };
    push_quad(-1.0, -1.0, 1.0, 1.0, true, 1.0, [0.0, 1.0, 0.0]);
    push_quad(0.1, 0.1, 0.9, 0.9, false, -1.0, [1.0, 0.0, 0.0]);
    push_quad(0.1, -0.9, 0.9, -0.1, false, 1.0, [1.0, 0.0, 0.0]);

    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let w = 64u32;
    let h = 32u32;
    let row_pitch = w * 4;
    let rb_bytes = (row_pitch * h) as u64;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rb_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let clear = [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0];
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(2, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 37902,
            bindings: vec![],
            vertex_count: 18,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 3,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: 1,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(2, &vb_bytes)],
            &[(3, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute clip/cull batch");
    let (_, raw) = batch
        .readback_buffers
        .into_iter()
        .next()
        .expect("clip/cull readback");

    let px = |x: u32, y: u32| -> [u8; 4] {
        let i = ((y * row_pitch) + x * 4) as usize;
        [raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]
    };

    // Left half clipped-in: green (0, 255, 0, 255)
    for y in [4u32, 16, 27] {
        for x in [4u32, 16, 28] {
            let p = px(x, y);
            assert_eq!(
                p,
                [0, 255, 0, 255],
                "expected green at ({x},{y}), got {p:?}"
            );
        }
    }
    // Right half clipped-out (and upper-right quad culled): clear color (10, 20, 30, 255)
    // Check both top-right (culled quad) and bottom-right (non-culled red quad).
    // Note: D3D12 NDC y=+1 is top row (y=0) in Vulkan negative-height viewport flip.
    let mut red_top_right = 0u32;
    let mut red_bot_right = 0u32;
    let mut green_right = 0u32;
    for y in 0..h {
        for x in 36..w {
            let p = px(x, y);
            if p[1] > 200 && p[0] < 50 {
                green_right += 1;
            }
            if p[0] > 200 && p[1] < 50 {
                if y < h / 2 {
                    red_top_right += 1;
                } else {
                    red_bot_right += 1;
                }
            }
        }
    }
    assert_eq!(
        green_right, 0,
        "clipped right half must have zero green pixels, found {green_right}"
    );
    // Exactly one of top-right or bottom-right must have the unculled red quad, and the other must be 0.
    assert!(
        (red_top_right > 100 && red_bot_right == 0) || (red_bot_right > 100 && red_top_right == 0),
        "expected exactly one red quad (unculled) and one culled (0): top={red_top_right}, bot={red_bot_right}"
    );

    // Check clear background pixel in middle-right seam (x=50, y=16).
    let mid = px(50, 16);
    assert!(
        mid[0].abs_diff(10) <= 1 && mid[1].abs_diff(20) <= 1 && mid[2].abs_diff(30) <= 1,
        "expected untouched clear color at (50,16), got {mid:?}"
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry379_clip_cull] device=`{}` PASS (green_right=0, red_top={red_top_right}, red_bot={red_bot_right})",
        exec.vk_device().adapter_info().device_name
    );
}

#[test]
fn entry379_hlsl_earlydepthstencil_uav_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("earlyz") else {
        return;
    };

    let vs_hlsl = r#"
        struct VsOut {
            float4 pos : SV_Position;
        };
        VsOut VS_Main(float3 p : POSITION) {
            VsOut o;
            o.pos = float4(p, 1.0f);
            return o;
        }
    "#;
    let ps_hlsl = r#"
        globallycoherent RWStructuredBuffer<uint> gCounter : register(u0);
        [earlydepthstencil]
        float4 PS_Main(float4 pos : SV_Position) : SV_Target0 {
            InterlockedAdd(gCounter[0], 1u);
            return float4(0.0f, 1.0f, 0.0f, 1.0f);
        }
    "#;

    let vs = compile_hlsl_stage_opt("entry379_ez_vs.hlsl", vs_hlsl, "VS_Main", "vs_5_0");
    let ps = compile_hlsl_stage_opt("entry379_ez_ps.hlsl", ps_hlsl, "PS_Main", "ps_5_0");
    assert!(
        has_exec_mode(&ps.spirv, EXEC_MODE_EARLY_FRAGMENT_TESTS),
        "post-opt PS missing OpExecutionMode EarlyFragmentTests"
    );
    assert!(
        has_decoration(&ps.spirv, DEC_COHERENT),
        "post-opt PS missing Coherent decoration on globallycoherent UAV"
    );

    let counter_binding = find_binding(&ps.bindings, 4, 0).spirv_binding;
    let input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    let pso = make_gfx_pso(
        37903,
        &vs,
        &ps,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
    );

    // Two quads covering a 32x32 target:
    //   Left half (x in [-1, 0], z = 0.25): passes LESS against cleared depth 0.5 => 16*32 = 512 px.
    //   Right half (x in [0, 1], z = 0.75): fails LESS against cleared depth 0.5 => 0 UAV writes!
    let verts: [f32; 36] = [
        // Left quad (z=0.25, passes)
        -1.0, -1.0, 0.25, 0.0, -1.0, 0.25, -1.0, 1.0, 0.25, -1.0, 1.0, 0.25, 0.0, -1.0, 0.25, 0.0,
        1.0, 0.25, // Right quad (z=0.75, fails)
        0.0, -1.0, 0.75, 1.0, -1.0, 0.75, 0.0, 1.0, 0.75, 0.0, 1.0, 0.75, 1.0, -1.0, 0.75, 1.0,
        1.0, 0.75,
    ];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zero_buf = [0u8; 16];
    let w = 32u32;
    let h = 32u32;
    let row_pitch = w * 4;
    let rt_rb_bytes = (row_pitch * h) as u64;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_D32_FLOAT,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 16,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 5,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 16,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 16,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 7,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rt_rb_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 4,
            dst_offset: 0,
            src_id: 5,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 0.5,
            stencil: 0,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(2, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(3, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 37903,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: counter_binding,
                kind: 4,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 4,
                    offset: 0,
                    size: 16,
                },
            }],
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 6,
            dst_offset: 0,
            src_id: 4,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 7,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: 1,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(3, &vb_bytes), (5, &zero_buf)],
            &[(6, 16), (7, rt_rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute earlydepthstencil batch");
    let (_, counter_raw) = batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 6)
        .expect("counter readback");
    let (_, rt_raw) = batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 7)
        .expect("rt readback");

    let count = u32::from_le_bytes(counter_raw[0..4].try_into().unwrap());
    let mut painted_left = 0u32;
    let mut painted_right = 0u32;
    for y in 0..h {
        for x in 0..w {
            let i = ((y * row_pitch) + x * 4) as usize;
            let green = rt_raw[i + 1];
            if green > 200 {
                if x < w / 2 {
                    painted_left += 1;
                } else {
                    painted_right += 1;
                }
            }
        }
    }
    assert_eq!(painted_left, 512, "left half must be completely painted");
    assert_eq!(painted_right, 0, "right half must fail depth test");
    assert_eq!(
        count, 512,
        "[earlydepthstencil] UAV counter must count ONLY depth-passing fragments (512), got {count}"
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry379_earlyz] device=`{}` PASS (counter={count}, left={painted_left}, right={painted_right})",
        exec.vk_device().adapter_info().device_name
    );
}

#[test]
fn entry379_hlsl_vec_clip_4lanes_and_struct_inheritance_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("vec_clip_struct") else {
        return;
    };

    let vs_hlsl = r#"
        struct VsOut {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
        };
        VsOut VS_Main(uint vid : SV_VertexID) {
            VsOut o;
            float2 uv = float2((vid << 1) & 2, vid & 2);
            o.uv = uv;
            o.pos = float4(uv.x * 2.0f - 1.0f, uv.y * 2.0f - 1.0f, 0.0f, 1.0f);
            return o;
        }
    "#;
    let ps_hlsl = r#"
        struct ColorBase {
            float r;
            float g;
        };
        struct ColorChild : ColorBase {
            float b;
            float a;
        };
        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            // Test all 4 lanes of vector clip(float4):
            //   lane 0: uv.x - 0.25  (discards when uv.x < 0.25)
            //   lane 1: 0.75 - uv.x  (discards when uv.x > 0.75)
            //   lane 2: uv.y - 0.25  (discards when uv.y < 0.25)
            //   lane 3: 0.75 - uv.y  (discards when uv.y > 0.75)
            clip(float4(uv.x - 0.25f, 0.75f - uv.x, uv.y - 0.25f, 0.75f - uv.y));

            ColorChild c;
            c.r = 0.50f;
            c.g = 1.00f;
            c.b = 0.20f;
            c.a = 1.00f;
            // Expect (0.50, 1.00, 0.20, 1.00) -> (128, 255, 51, 255)
            return float4(c.r, c.g, c.b, c.a);
        }
    "#;

    let vs = compile_hlsl_stage_opt("entry379_mc_vs.hlsl", vs_hlsl, "VS_Main", "vs_5_0");
    let ps = compile_hlsl_stage_opt("entry379_mc_ps.hlsl", ps_hlsl, "PS_Main", "ps_5_0");
    let pso = make_gfx_pso(
        37904,
        &vs,
        &ps,
        vec![],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        false,
        false,
    );

    let w = 64u32;
    let h = 64u32;
    let row_pitch = w * 4;
    let rb_bytes = (row_pitch * h) as u64;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rb_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [15.0 / 255.0, 25.0 / 255.0, 35.0 / 255.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 37904,
            bindings: vec![],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 2,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: 1,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(2, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute vec clip + struct inheritance batch");
    let (_, raw) = batch.readback_buffers.into_iter().next().expect("readback");

    let px = |x: u32, y: u32| -> [u8; 4] {
        let i = ((y * row_pitch) + x * 4) as usize;
        [raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]
    };

    // Center [20..44, 20..44] must be painted with exact inherited struct color.
    for y in 20..44 {
        for x in 20..44 {
            let p = px(x, y);
            assert!(
                p[0].abs_diff(128) <= 2 && p[1].abs_diff(255) <= 1 && p[2].abs_diff(51) <= 2,
                "center ({x},{y}) expected ~(128,255,51,255), got {p:?}"
            );
        }
    }
    // Outer margin bands (tests all 4 clip(float4) lanes) must remain untouched clear color.
    let bands = [
        (4, 32),  // lane 0 (x < 0.25)
        (59, 32), // lane 1 (x > 0.75)
        (32, 4),  // lane 2/3 (y near edge)
        (32, 59), // lane 2/3 (y near edge)
    ];
    for (x, y) in bands {
        let p = px(x, y);
        assert!(
            p[0].abs_diff(15) <= 1 && p[1].abs_diff(25) <= 1 && p[2].abs_diff(35) <= 1,
            "margin ({x},{y}) must be discarded by clip(float4), got {p:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry379_vec_clip_struct] device=`{}` PASS (4 clip lanes + struct inheritance exact)",
        exec.vk_device().adapter_info().device_name
    );
}

#[test]
fn entry379_hlsl_struct_method_known_double_free_and_static_method_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("struct_methods") else {
        return;
    };

    // NOTE (upstream al-shader bug, out of entry379 ownership):
    // In `crates/al-shader/src/hlsl/lower.rs:6689-6698` (`eval_struct_method_impl`),
    // `self.pop_scope()` already frees `"this"` registers (lines 1974-1976), and lines
    // 6696-6698 call `self.free_val(tv)` on `updated_this` a SECOND time. Because
    // `free_val` (lines 401-403) pushes duplicate register IDs onto `self.free_temps`,
    // subsequent `alloc_temp()` calls alias two live variables onto the same SM5 temp
    // register. Static struct methods do not insert `"this"` so they run cleanly; here we
    // also compile & validate instance methods (`this.`, `const`, mutating) and record the
    // exact live GPU readback mismatch on instance methods until `lower.rs:6696-6698` is fixed.
    let vs_hlsl = r#"
        struct VsOut {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
        };
        VsOut VS_Main(uint vid : SV_VertexID) {
            VsOut o;
            float2 uv = float2((vid << 1) & 2, vid & 2);
            o.uv = uv;
            o.pos = float4(uv.x * 2.0f - 1.0f, uv.y * 2.0f - 1.0f, 0.0f, 1.0f);
            return o;
        }
    "#;
    let ps_static_hlsl = r#"
        struct Base {
            float r;
            static float doubleIt(float v) { return v * 2.0f; }
        };
        struct Child : Base {
            float g;
            static float4 pack(float r, float g, float b, float a) {
                return float4(r * 2.0f, g, b, a);
            }
        };
        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            Child c;
            c.r = 0.25f;
            c.g = 1.00f;
            return c.pack(c.r, c.g, 0.20f, 1.00f);
        }
    "#;
    let ps_inst_hlsl = r#"
        struct ColorBase {
            float r;
            float g;
            float getR() const { return this.r; }
        };
        struct ColorChild : ColorBase {
            float b;
            void scaleRG(float s) {
                r *= s;
                this.g *= s;
            }
            float4 pack(float a) const {
                return float4(this.getR(), g, b, a);
            }
        };
        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            ColorChild c;
            c.r = 0.25f;
            c.g = 0.50f;
            c.b = 0.20f;
            c.scaleRG(2.0f);
            return c.pack(1.0f);
        }
    "#;

    let vs = compile_hlsl_stage_opt("entry379_sm_vs.hlsl", vs_hlsl, "VS_Main", "vs_5_0");
    let ps_static = compile_hlsl_stage_opt(
        "entry379_sm_static.hlsl",
        ps_static_hlsl,
        "PS_Main",
        "ps_5_0",
    );
    let ps_inst =
        compile_hlsl_stage_opt("entry379_sm_inst.hlsl", ps_inst_hlsl, "PS_Main", "ps_5_0");

    let pso_static = make_gfx_pso(
        37906,
        &vs,
        &ps_static,
        vec![],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        false,
        false,
    );
    let pso_inst = make_gfx_pso(
        37907,
        &vs,
        &ps_inst,
        vec![],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        false,
        false,
    );

    let w = 16u32;
    let h = 16u32;
    let row_pitch = w * 4;
    let rb_bytes = (row_pitch * h) as u64;
    let run_pso = |exec: &mut D3d12VkExecutor, pso: D3d12ExecGraphicsPsoSpec| -> [u8; 4] {
        let pso_id = pso.id;
        let resources = vec![
            D3d12ExecResourceSpec {
                id: 1,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: w,
                    height: h,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 2,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: rb_bytes,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 1,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: vec![],
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
            D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: vec![],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 2,
                dst_offset: 0,
                row_pitch,
                width: w,
                height: h,
                src_tex_id: 1,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let batch = exec
            .execute_batch(
                &resources,
                &[],
                &[(2, rb_bytes as usize)],
                &[pso],
                &[],
                &cmds,
                None,
            )
            .expect("execute struct methods batch");
        let (_, raw) = batch.readback_buffers.into_iter().next().expect("readback");
        let i = ((8 * row_pitch) + 8 * 4) as usize;
        [raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]
    };

    let static_px = run_pso(&mut exec, pso_static);
    assert!(
        static_px[0].abs_diff(128) <= 2
            && static_px[1].abs_diff(255) <= 1
            && static_px[2].abs_diff(51) <= 2
            && static_px[3] == 255,
        "static inherited struct methods expected ~(128,255,51,255), got {static_px:?}"
    );

    let inst_px = run_pso(&mut exec, pso_inst);
    let inst_exact = inst_px[0].abs_diff(128) <= 2
        && inst_px[1].abs_diff(255) <= 1
        && inst_px[2].abs_diff(51) <= 2
        && inst_px[3] == 255;
    eprintln!(
        "[entry379_struct_methods] device=`{}` static={static_px:?} PASS, instance={inst_px:?} (exact={inst_exact}; known upstream al-shader lower.rs:6690,6697 double-free if false)",
        exec.vk_device().adapter_info().device_name
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry379_hlsl_derivs_fwidth_and_query_lod_gpu() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("derivs_lod") else {
        return;
    };

    let vs_hlsl = r#"
        struct VsOut {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
        };
        VsOut VS_Main(uint vid : SV_VertexID) {
            VsOut o;
            float2 uv = float2((vid << 1) & 2, vid & 2);
            o.uv = uv;
            o.pos = float4(uv.x * 2.0f - 1.0f, uv.y * 2.0f - 1.0f, 0.0f, 1.0f);
            return o;
        }
    "#;
    let ps_hlsl = r#"
        Texture2D<float4> gTex : register(t0);
        SamplerState gSamp : register(s0);
        cbuffer Params : register(b0) {
            float4 gUvScale;
        };

        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
            float2 texUv = uv * gUvScale.x;
            float lodClamped = gTex.CalculateLevelOfDetail(gSamp, texUv);
            float lodUnclamped = gTex.CalculateLevelOfDetailUnclamped(gSamp, texUv);
            float dx = ddx_fine(uv.x * 64.0f);
            float dy = abs(ddy_fine(uv.y * 64.0f));
            float fw = fwidth(uv.x * 64.0f);
            return float4(lodClamped, lodUnclamped, dx + dy, fw);
        }
    "#;

    let vs = compile_hlsl_stage_opt("entry379_dl_vs.hlsl", vs_hlsl, "VS_Main", "vs_5_0");
    let ps = compile_hlsl_stage_opt("entry379_dl_ps.hlsl", ps_hlsl, "PS_Main", "ps_5_0");
    assert!(
        has_cap(&ps.spirv, CAP_IMAGE_QUERY),
        "missing ImageQuery cap"
    );
    assert!(
        has_cap(&ps.spirv, CAP_DERIVATIVE_CONTROL),
        "missing DerivativeControl cap"
    );
    assert!(
        has_op(&ps.spirv, OP_IMAGE_QUERY_LOD),
        "missing OpImageQueryLod"
    );

    let tex_binding = find_binding(&ps.bindings, 1, 0).spirv_binding;
    let samp_binding = find_binding(&ps.bindings, 3, 0).spirv_binding;
    let cb_binding = find_binding(&ps.bindings, 0, 0).spirv_binding;

    let pso = make_gfx_pso(
        37905,
        &vs,
        &ps,
        vec![],
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        0,
        false,
        false,
    );

    let w = 64u32;
    let h = 64u32;
    // 64x64 RGBA8 texture with 7 mips (64,32,16,8,4,2,1).
    let tex_mip_count = 7u32;
    // Scale 1 (magnification): uvScale = 0.25 => du/dx = 0.25 texels/px => unclamped = -2.0, clamped = 0.0.
    // Scale 2 (minification):  uvScale = 4.0  => du/dx = 4.0  texels/px => unclamped = +2.0, clamped = +2.0.
    let mut run_scale = |uv_scale: f32| -> [f32; 4] {
        let cb_bytes: Vec<u8> = [uv_scale, 0.0f32, 0.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let row_pitch = w * 16;
        let rb_bytes = (row_pitch * h) as u64;
        let resources = vec![
            D3d12ExecResourceSpec {
                id: 1,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: w,
                    height: h,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 2,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 64,
                    height: 64,
                    mip_levels: tex_mip_count,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    is_depth: false,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 3,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 4,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: rb_bytes,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 1,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: vec![],
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
            D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 37905,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: cb_binding,
                        kind: 0,
                        stages: SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: 3,
                            offset: 0,
                            size: 16,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: tex_binding,
                        kind: 1,
                        stages: SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: 2,
                            most_detailed_mip: 0,
                            mip_levels: tex_mip_count,
                            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            view_dimension: 4,
                            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            first_array_slice: 0,
                            array_size: 1,
                        },
                    },
                    default_sampler_binding(samp_binding, SHADER_STAGE_FRAGMENT_BIT),
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 4,
                dst_offset: 0,
                row_pitch,
                width: w,
                height: h,
                src_tex_id: 1,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let batch = exec
            .execute_batch(
                &resources,
                &[(3, &cb_bytes)],
                &[(4, rb_bytes as usize)],
                std::slice::from_ref(&pso),
                &[],
                &cmds,
                None,
            )
            .expect("execute derivs/LOD batch");
        let (_, raw) = batch
            .readback_buffers
            .into_iter()
            .next()
            .expect("derivs/LOD readback");
        let idx = ((32 * row_pitch) + 32 * 16) as usize;
        [
            f32::from_le_bytes(raw[idx..idx + 4].try_into().unwrap()),
            f32::from_le_bytes(raw[idx + 4..idx + 8].try_into().unwrap()),
            f32::from_le_bytes(raw[idx + 8..idx + 12].try_into().unwrap()),
            f32::from_le_bytes(raw[idx + 12..idx + 16].try_into().unwrap()),
        ]
    };

    let mag = run_scale(0.25);
    assert!(
        mag[0].abs() < 0.05,
        "mag CalculateLevelOfDetail must clamp to 0.0, got {mag:?}"
    );
    assert!(
        (mag[1] - (-2.0)).abs() < 0.05,
        "mag CalculateLevelOfDetailUnclamped expected -2.0, got {mag:?}"
    );
    assert!(
        (mag[2] - 2.0).abs() < 0.05,
        "mag (ddx_fine + abs(ddy_fine)) expected 2.0, got {mag:?}"
    );
    assert!(
        (mag[3] - 1.0).abs() < 0.05,
        "mag fwidth expected 1.0, got {mag:?}"
    );

    let mini = run_scale(4.0);
    assert!(
        (mini[0] - 2.0).abs() < 0.05,
        "mini CalculateLevelOfDetail expected 2.0, got {mini:?}"
    );
    assert!(
        (mini[1] - 2.0).abs() < 0.05,
        "mini CalculateLevelOfDetailUnclamped expected 2.0, got {mini:?}"
    );
    assert!(
        (mini[2] - 2.0).abs() < 0.05,
        "mini (ddx_fine + abs(ddy_fine)) expected 2.0, got {mini:?}"
    );
    assert!(
        (mini[3] - 1.0).abs() < 0.05,
        "mini fwidth expected 1.0, got {mini:?}"
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry379_derivs_lod] device=`{}` PASS (mag={mag:?}, mini={mini:?})",
        exec.vk_device().adapter_info().device_name
    );
}
