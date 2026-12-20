//! Entry #388: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for Entry #385
//! pure-Rust HLSL features:
//! 1. DXR procedural AABB BLAS + TLAS with `[shader("intersection")]` calling
//!    `ReportHit(t, hitKind, customAttr)` -> `[shader("closesthit")]` reading custom
//!    attributes and `HitKind()`.
//! 2. DXR `[shader("callable")]` library with multiple callable shaders invoked
//!    dynamically via `CallShader(idx, payload)` from RayGen, Callable (forwarding),
//!    and ClosestHit, packed through the Callable SBT region.
//! 3. HLSL 64-bit integer atomics (`InterlockedAdd64`, `InterlockedMin64`,
//!    `InterlockedMax64`, `InterlockedCompareExchange64`) on `RWByteAddressBuffer`,
//!    `RWStructuredBuffer<uint64_t>` / `RWStructuredBuffer<int64_t>`, and
//!    `groupshared uint64_t` overflowing past `u32::MAX`.
//! 4. HLSL portable DP4a (`dot4add_u8packed`, `dot4add_i8packed`, including negative
//!    signed int8 bytes) and `QuadReadLaneAt` / `QuadReadAcrossX` / `QuadReadAcrossY` /
//!    `QuadReadAcrossDiagonal` verified against exact CPU reference values.
//!
//! Each test gracefully skips only features an adapter genuinely lacks.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAabbGeomSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtGeomSpec, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec,
    D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice, VK_SUBGROUP_FEATURE_QUAD_BIT};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, CompiledHlslSpirv,
    DxbcBindingKind, DxbcSpirvBinding, HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
const OP_CAPABILITY: u16 = 17;
const CAP_DOT_PRODUCT_KHR: u32 = 6019;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry388_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_buf_atomic64: bool,
    supports_shared_atomic64: bool,
    supports_subgroup_quad: bool,
    supports_compute_quad: bool,
    supports_fragment_quad: bool,
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry388 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_buf_atomic64 = vk_dev.supports_shader_buffer_int64_atomics();
    let supports_shared_atomic64 = vk_dev.supports_shader_shared_int64_atomics();
    let supports_subgroup_quad =
        (info.subgroup_supported_operations & VK_SUBGROUP_FEATURE_QUAD_BIT) != 0;
    let supports_compute_quad = supports_subgroup_quad
        && (info.subgroup_quad_operations_in_all_stages
            || (info.subgroup_supported_stages & SHADER_STAGE_COMPUTE_BIT) != 0);
    let supports_fragment_quad = supports_subgroup_quad
        && (info.subgroup_quad_operations_in_all_stages
            || (info.subgroup_supported_stages & SHADER_STAGE_FRAGMENT_BIT) != 0);
    eprintln!(
        "[entry388] {label}: adapter=`{}` vendor=0x{:04x} rt_pipe={} rt_max_rec={} rt_hs={} rt_ha={} rt_ba={} buf_a64={} shd_a64={} sg_quad={} cs_quad={} fs_quad={} sg_all={}",
        info.device_name,
        info.vendor_id,
        info.capabilities.ray_tracing_pipeline,
        info.rt_max_ray_recursion_depth,
        info.rt_shader_group_handle_size,
        info.rt_shader_group_handle_alignment,
        info.rt_shader_group_base_alignment,
        supports_buf_atomic64,
        supports_shared_atomic64,
        supports_subgroup_quad,
        supports_compute_quad,
        supports_fragment_quad,
        info.subgroup_quad_operations_in_all_stages,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_buf_atomic64,
        supports_shared_atomic64,
        supports_subgroup_quad,
        supports_compute_quad,
        supports_fragment_quad,
    })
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

fn to_exec_bindings(bindings: &[DxbcSpirvBinding], offset: u32) -> Vec<D3d12ExecShaderBindingSpec> {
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

fn compile_hlsl_stage(
    label: &str,
    source: &str,
    entry: &str,
    target: &str,
    expected_stage: ShaderStage,
    binding_offset: u32,
) -> (CompiledHlslSpirv, Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| {
        panic!("{label}: compile_hlsl_to_spirv failed for {entry} ({target}): {e}")
    });
    assert_eq!(compiled.stage, expected_stage, "{label}: unexpected stage");
    assert_eq!(
        compiled.spirv.words[1], SPIRV_VERSION_1_5,
        "{label}: expected SPIR-V 1.5 header"
    );
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: pre-opt validate_spirv failed: {e}"));
    let (mut opt_words, _stats) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label}: spv_opt failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{label}: post-opt validate_spirv failed: {e}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut opt_words, binding_offset);
    }
    let exec_bindings = to_exec_bindings(&compiled.bindings, binding_offset);
    (compiled, opt_words, exec_bindings)
}

fn has_spv_cap(words: &[u32], cap: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_CAPABILITY && wc == 2 && words[i + 1] == cap {
            return true;
        }
        i += wc;
    }
    false
}

fn identity_tlas_instance_bytes(mask: u32, custom_index: u32, sbt_offset: u32) -> [u8; 64] {
    let mut inst = [0u8; 64];
    for (i, val) in [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ]
    .iter()
    .enumerate()
    {
        inst[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let custom_and_mask = (custom_index & 0x00FF_FFFF) | ((mask & 0xFF) << 24);
    inst[48..52].copy_from_slice(&custom_and_mask.to_le_bytes());
    inst[52..56].copy_from_slice(&(sbt_offset & 0x00FF_FFFF).to_le_bytes());
    inst
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u64s_to_bytes(vals: &[u64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_u64s(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_i64s(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_rgba32f_pixel(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [f32; 4] {
    let off = y * row_pitch + x * 16;
    [
        f32::from_le_bytes(buf[off..off + 4].try_into().unwrap()),
        f32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()),
        f32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap()),
        f32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn read_rgba32u_pixel(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [u32; 4] {
    let off = y * row_pitch + x * 16;
    [
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()),
        u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()),
        u32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap()),
        u32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn assert_f32_near(actual: f32, expected: f32, tol: f32, ctx: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol && actual.is_finite(),
        "{ctx}: actual={actual} expected={expected} (diff={diff} > tol={tol})"
    );
}

fn ref_dot4add_u8packed(a: u32, b: u32, acc: u32) -> u32 {
    let mut sum = acc;
    for shift in [0u32, 8, 16, 24] {
        let ba = (a >> shift) & 0xFF;
        let bb = (b >> shift) & 0xFF;
        sum = sum.wrapping_add(ba.wrapping_mul(bb));
    }
    sum
}

fn ref_dot4add_i8packed(a: u32, b: u32, acc: i32) -> i32 {
    let mut sum = acc;
    for shift in [0u32, 8, 16, 24] {
        let ba = ((a >> shift) as u8) as i8 as i32;
        let bb = ((b >> shift) as u8) as i8 as i32;
        sum = sum.wrapping_add(ba.wrapping_mul(bb));
    }
    sum
}

// ============================================================================
// 1. DXR Procedural AABB BLAS + [shader("intersection")] + ReportHit + HitKind
// ============================================================================

#[test]
fn entry388_dxr_procedural_aabb_sphere_box_intersect_and_hitkind() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxr_proc_aabb") else {
        return;
    };
    if !env.info.capabilities.ray_tracing_pipeline {
        eprintln!(
            "[entry388 skip] dxr_proc_aabb: adapter `{}` lacks VK_KHR_ray_tracing_pipeline",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    // Two procedural primitives inside one AABB BLAS:
    //   prim 0 (left):  sphere center (-1.0, 0.0, 2.0), radius 0.65 -> hitKind = 17, tag = 1.0
    //   prim 1 (right): box min (0.35, -0.60, 1.40), max (1.65, 0.60, 2.60) -> hitKind = 42, tag = 2.0
    // Orthographic rays from (x in [-2, 2], y in [-1, 1], z = 0) along +Z.
    let lib_hlsl = r#"
        RaytracingAccelerationStructure g_scene : register(t0);
        RWTexture2D<float4> g_output : register(u0);

        struct RayPayload {
            float4 color;
        };

        struct CustomAttr {
            float3 normal;
            float tag;
        };

        [shader("raygeneration")]
        void RayGenProc() {
            uint3 idx = DispatchRaysIndex();
            uint3 dim = DispatchRaysDimensions();
            float2 uv = (float2(idx.xy) + 0.5f) / float2(dim.xy);

            RayDesc ray;
            ray.Origin = float3(uv.x * 4.0f - 2.0f, uv.y * 2.0f - 1.0f, 0.0f);
            ray.Direction = float3(0.0f, 0.0f, 1.0f);
            ray.TMin = 0.01f;
            ray.TMax = 10.0f;

            RayPayload payload;
            payload.color = float4(0.0f, 0.0f, 0.0f, 0.0f);

            TraceRay(g_scene, RAY_FLAG_NONE, 0xFFu, 0u, 1u, 0u, ray, payload);
            g_output[idx.xy] = payload.color;
        }

        [shader("intersection")]
        void IntersectProc() {
            float3 ro = ObjectRayOrigin();
            float3 rd = ObjectRayDirection();
            float tMin = RayTMin();
            float tMax = RayTCurrent();
            uint prim = PrimitiveIndex();

            if (prim == 0u) {
                float3 center = float3(-1.0f, 0.0f, 2.0f);
                float radius = 0.65f;
                float3 oc = ro - center;
                float b = dot(oc, rd);
                float c = dot(oc, oc) - radius * radius;
                float disc = b * b - c;
                if (disc >= 0.0f) {
                    float tHit = -b - sqrt(disc);
                    if (tHit >= tMin && tHit < tMax) {
                        float3 hitPos = ro + rd * tHit;
                        CustomAttr attr;
                        attr.normal = normalize(hitPos - center);
                        attr.tag = 1.0f;
                        ReportHit(tHit, 17u, attr);
                    }
                }
            } else {
                float3 bmin = float3(0.35f, -0.60f, 1.40f);
                float3 bmax = float3(1.65f,  0.60f, 2.60f);
                float tx0 = (bmin.x - ro.x) / rd.x;
                float tx1 = (bmax.x - ro.x) / rd.x;
                float ty0 = (bmin.y - ro.y) / rd.y;
                float ty1 = (bmax.y - ro.y) / rd.y;
                float tz0 = (bmin.z - ro.z) / rd.z;
                float tz1 = (bmax.z - ro.z) / rd.z;
                float t0x = min(tx0, tx1);
                float t1x = max(tx0, tx1);
                float t0y = min(ty0, ty1);
                float t1y = max(ty0, ty1);
                float t0z = min(tz0, tz1);
                float t1z = max(tz0, tz1);
                float tEnter = max(max(t0x, t0y), t0z);
                float tExit = min(min(t1x, t1y), t1z);
                if (tExit >= max(tEnter, tMin) && tEnter < tMax) {
                    CustomAttr attr;
                    if (tEnter == t0x) {
                        attr.normal = float3(-1.0f, 0.0f, 0.0f);
                    } else if (tEnter == t0y) {
                        attr.normal = float3(0.0f, -1.0f, 0.0f);
                    } else {
                        attr.normal = float3(0.0f, 0.0f, -1.0f);
                    }
                    attr.tag = 2.0f;
                    ReportHit(tEnter, 42u, attr);
                }
            }
        }

        [shader("closesthit")]
        void ClosestHitProc(inout RayPayload payload, in CustomAttr attr) {
            uint hk = HitKind();
            payload.color = float4(
                attr.normal.x * 0.5f + 0.5f,
                attr.normal.y * 0.5f + 0.5f,
                float(hk) / 255.0f,
                attr.tag
            );
        }

        [shader("miss")]
        void MissProc(inout RayPayload payload) {
            payload.color = float4(0.05f, 0.10f, 0.40f, 1.0f);
        }
    "#;

    let (_, rg_spirv, rg_bindings) = compile_hlsl_stage(
        "entry388_proc.hlsl",
        lib_hlsl,
        "RayGenProc",
        "lib_6_5",
        ShaderStage::RayGeneration,
        0,
    );
    let (_, is_spirv, is_bindings) = compile_hlsl_stage(
        "entry388_proc.hlsl",
        lib_hlsl,
        "IntersectProc",
        "lib_6_5",
        ShaderStage::Intersection,
        0,
    );
    let (_, ch_spirv, ch_bindings) = compile_hlsl_stage(
        "entry388_proc.hlsl",
        lib_hlsl,
        "ClosestHitProc",
        "lib_6_5",
        ShaderStage::ClosestHit,
        0,
    );
    let (_, ms_spirv, ms_bindings) = compile_hlsl_stage(
        "entry388_proc.hlsl",
        lib_hlsl,
        "MissProc",
        "lib_6_5",
        ShaderStage::Miss,
        0,
    );

    let pso_spec = D3d12ExecRtPsoSpec {
        id: 38801,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGenProc".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spirv,
                bindings: rg_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "MissProc".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: ms_spirv,
                bindings: ms_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "IntersectProc".to_owned(),
                stage: D3d12ExecRtShaderStage::Intersection,
                spirv: is_spirv,
                bindings: is_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHitProc".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch_spirv,
                bindings: ch_bindings.clone(),
            },
        ],
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "ProcHitGroup".to_owned(),
            group_type: 1, // VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR
            closest_hit_export: Some("ClosestHitProc".to_owned()),
            any_hit_export: None,
            intersection_export: Some("IntersectProc".to_owned()),
        }],
        max_recursion_depth: 1,
    };

    let handles = env
        .exec
        .ensure_rt_pso(&pso_spec)
        .expect("ensure_rt_pso for procedural AABB library");

    let align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RayGenProc"]),
        &[SbtRecord::handle_only(&handles["MissProc"])],
        &[SbtRecord::handle_only(&handles["ProcHitGroup"])],
        &[],
    )
    .expect("pack SBT buffer");

    // Two AABBs, tightly bounding each procedural shape (plus small padding so AABB corner misses are testable).
    let aabbs: [f32; 12] = [
        -1.70, -0.70, 1.30, -0.30, 0.70, 2.70, // prim 0: sphere
        0.20, -0.75, 1.30, 1.80, 0.75, 2.70, // prim 1: box
    ];
    let aabb_bytes = f32s_to_bytes(&aabbs);

    let aabb_id = 38810u64;
    let blas_id = 38811u64;
    let tlas_id = 38812u64;
    let scratch_id = 38813u64;
    let inst_id = 38814u64;
    let sbt_id = 38815u64;
    let out_img_id = 38816u64;
    let rb_id = 38817u64;

    let aabb_geom = [D3d12ExecRtGeomSpec::Aabbs(D3d12ExecRtAabbGeomSpec {
        aabb_res_id: aabb_id,
        aabb_offset: 0,
        aabb_count: 2,
        aabb_stride: 24,
        opaque: true,
    })];
    let blas_info = env
        .exec
        .query_rt_as_prebuild_info_geoms(false, &aabb_geom, 0)
        .expect("AABB BLAS prebuild");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info_geoms(true, &[], 1)
        .expect("TLAS prebuild");
    let inst_bytes = identity_tlas_instance_bytes(0xFF, 0, 0).to_vec();

    let w = 16u32;
    let h = 16u32;
    let row_pitch = 256u32;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: aabb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: blas_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: tlas_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: scratch_id,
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
            id: inst_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: sbt_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: sbt_layout.total_bytes.max(256),
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: out_img_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(row_pitch * h),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let all_bindings = merge_bindings(&[&rg_bindings, &is_bindings, &ch_bindings, &ms_bindings]);
    let tlas_b = find_binding(&all_bindings, 11, 0);
    let out_b = find_binding(&all_bindings, 10, 0);

    let bound_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: tlas_b.spirv_binding,
            kind: tlas_b.kind,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: tlas_id,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: out_b.spirv_binding,
            kind: out_b.kind,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: out_img_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: 4,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: blas_id,
            dst_offset: 0,
            scratch_res_id: scratch_id,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelGeometries(aabb_geom.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: tlas_id,
            dst_offset: 0,
            scratch_res_id: scratch_id,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: inst_id,
                instance_buf_offset: 0,
                instance_count: 1,
                instance_blas_targets: vec![(blas_id, 0)],
            },
        },
        D3d12ExecCommand::TraceRays {
            pso_id: pso_spec.id,
            bindings: bound_slots,
            raygen: sbt_layout.raygen.to_dispatch_region(sbt_id),
            miss: sbt_layout.miss.to_dispatch_region(sbt_id),
            hit_group: sbt_layout.hit_group.to_dispatch_region(sbt_id),
            callable: sbt_layout.callable.to_dispatch_region(sbt_id),
            width: w,
            height: h,
            depth: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: out_img_id,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[
                (aabb_id, aabb_bytes.as_slice()),
                (inst_id, inst_bytes.as_slice()),
                (sbt_id, sbt_bytes.as_slice()),
            ],
            &[(rb_id, (row_pitch * h) as usize)],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("entry388 procedural AABB TraceRays batch");

    let buf = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == rb_id)
        .expect("readback buffer")
        .1;

    // Pixel (3, 7): x = -1.125, y = -0.0625 -> near sphere center (-1.0, 0.0)
    let sph_center = read_rgba32f_pixel(buf, row_pitch as usize, 3, 7);
    // Pixel (2, 8): x = -1.375, y = 0.0625 -> left side of sphere (normal.x < 0)
    let sph_left = read_rgba32f_pixel(buf, row_pitch as usize, 2, 8);
    // Pixel (5, 8): x = -0.625, y = 0.0625 -> right side of sphere (normal.x > 0)
    let sph_right = read_rgba32f_pixel(buf, row_pitch as usize, 5, 8);
    // Pixel (1, 13): x = -1.625, y = 0.6875 -> inside sphere AABB, outside sphere -> miss!
    let sph_corner_miss = read_rgba32f_pixel(buf, row_pitch as usize, 1, 13);
    // Pixel (11, 8): x = 0.875, y = 0.0625 -> front face of box
    let box_center = read_rgba32f_pixel(buf, row_pitch as usize, 11, 8);
    // Pixel (15, 13): x = 1.875, y = 0.6875 -> outside box -> miss!
    let sky_corner = read_rgba32f_pixel(buf, row_pitch as usize, 15, 13);

    eprintln!(
        "[entry388] dxr_proc_aabb: sph_c={sph_center:?} sph_l={sph_left:?} sph_r={sph_right:?} sph_aabb_miss={sph_corner_miss:?} box_c={box_center:?} sky={sky_corner:?}"
    );

    let exp_nx_c = (-1.125f32 + 1.0) / 0.65 * 0.5 + 0.5;
    let exp_ny_c = (-0.0625f32) / 0.65 * 0.5 + 0.5;
    assert_f32_near(sph_center[0], exp_nx_c, 0.01, "sphere center nx");
    assert_f32_near(sph_center[1], exp_ny_c, 0.01, "sphere center ny");
    assert_f32_near(sph_center[2], 17.0 / 255.0, 0.002, "sphere HitKind 17");
    assert_f32_near(sph_center[3], 1.0, 0.001, "sphere custom attr tag 1.0");

    assert!(
        sph_left[0] < 0.30 && sph_right[0] > 0.70,
        "sphere normal.x must vary across X: left={sph_left:?} right={sph_right:?}"
    );
    assert_f32_near(sph_left[2], 17.0 / 255.0, 0.002, "sphere left HitKind 17");
    assert_f32_near(sph_right[2], 17.0 / 255.0, 0.002, "sphere right HitKind 17");

    assert_f32_near(sph_corner_miss[0], 0.05, 0.002, "aabb corner miss r");
    assert_f32_near(sph_corner_miss[1], 0.10, 0.002, "aabb corner miss g");
    assert_f32_near(sph_corner_miss[2], 0.40, 0.002, "aabb corner miss b");
    assert_f32_near(sph_corner_miss[3], 1.00, 0.002, "aabb corner miss a");

    assert_f32_near(box_center[0], 0.5, 0.01, "box front face nx");
    assert_f32_near(box_center[1], 0.5, 0.01, "box front face ny");
    assert_f32_near(box_center[2], 42.0 / 255.0, 0.002, "box HitKind 42");
    assert_f32_near(box_center[3], 2.0, 0.001, "box custom attr tag 2.0");

    assert_f32_near(sky_corner[0], 0.05, 0.002, "sky corner r");
    assert_f32_near(sky_corner[1], 0.10, 0.002, "sky corner g");
    assert_f32_near(sky_corner[2], 0.40, 0.002, "sky corner b");

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 2. DXR [shader("callable")] Library + CallShader + Callable SBT Region
// ============================================================================

#[test]
fn entry388_dxr_callable_library_from_raygen_and_closesthit() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dxr_callable") else {
        return;
    };
    if !env.info.capabilities.ray_tracing_pipeline {
        eprintln!(
            "[entry388 skip] dxr_callable: adapter `{}` lacks VK_KHR_ray_tracing_pipeline",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let lib_hlsl = r#"
        RaytracingAccelerationStructure g_scene : register(t0);
        RWTexture2D<float4> g_output : register(u0);
        RWStructuredBuffer<uint> g_codes : register(u1);

        struct CallData {
            float4 color;
            uint code;
        };

        struct RayPayload {
            float4 color;
            uint code;
        };

        [shader("callable")]
        void CallableScaleBias(inout CallData d) {
            d.color = d.color * 2.0f + float4(0.10f, 0.20f, 0.30f, 0.0f);
            d.code = d.code * 10u + 1u;
        }

        [shader("callable")]
        void CallableSwapAdd(inout CallData d) {
            float tmp = d.color.x;
            d.color.x = d.color.z;
            d.color.z = tmp;
            d.color.y = d.color.y + 0.50f;
            d.code = d.code * 10u + 2u;
        }

        [shader("callable")]
        void CallableForward(inout CallData d) {
            d.color = d.color + float4(0.25f, 0.0f, 0.50f, 0.0f);
            d.code = d.code * 10u + 3u;
            CallShader(0u, d);
        }

        [shader("raygeneration")]
        void RayGenCallable() {
            uint2 idx = DispatchRaysIndex().xy;
            if (idx.x == 0u) {
                CallData d;
                d.color = float4(0.20f, 0.15f, 0.05f, 1.0f);
                d.code = 7u;
                CallShader(0u, d);
                g_output[idx] = d.color;
                g_codes[0] = d.code;
            } else if (idx.x == 1u) {
                CallData d;
                d.color = float4(0.20f, 0.15f, 0.85f, 1.0f);
                d.code = 4u;
                CallShader(1u, d);
                g_output[idx] = d.color;
                g_codes[1] = d.code;
            } else if (idx.x == 2u) {
                CallData d;
                d.color = float4(0.10f, 0.05f, 0.00f, 1.0f);
                d.code = 5u;
                CallShader(2u, d);
                g_output[idx] = d.color;
                g_codes[2] = d.code;
            } else {
                RayDesc ray;
                ray.Origin = float3(0.0f, 0.0f, 0.0f);
                ray.Direction = float3(0.0f, 0.0f, 1.0f);
                ray.TMin = 0.01f;
                ray.TMax = 10.0f;
                RayPayload p;
                p.color = float4(0.0f, 0.0f, 0.0f, 0.0f);
                p.code = 0u;
                TraceRay(g_scene, RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0u, 1u, 0u, ray, p);
                g_output[idx] = p.color;
                g_codes[3] = p.code;
            }
        }

        [shader("closesthit")]
        void ClosestHitCallable(inout RayPayload p, in BuiltInTriangleIntersectionAttributes attr) {
            CallData d;
            d.color = float4(0.10f, 0.25f, 0.90f, 1.0f);
            d.code = 8u;
            CallShader(1u, d);
            p.color = d.color;
            p.code = d.code;
        }

        [shader("miss")]
        void MissCallable(inout RayPayload p) {
            p.color = float4(1.0f, 0.0f, 1.0f, 1.0f);
            p.code = 999u;
        }
    "#;

    let (_, rg_spirv, rg_bindings) = compile_hlsl_stage(
        "entry388_call.hlsl",
        lib_hlsl,
        "RayGenCallable",
        "lib_6_5",
        ShaderStage::RayGeneration,
        0,
    );
    let (_, ms_spirv, ms_bindings) = compile_hlsl_stage(
        "entry388_call.hlsl",
        lib_hlsl,
        "MissCallable",
        "lib_6_5",
        ShaderStage::Miss,
        0,
    );
    let (_, ch_spirv, ch_bindings) = compile_hlsl_stage(
        "entry388_call.hlsl",
        lib_hlsl,
        "ClosestHitCallable",
        "lib_6_5",
        ShaderStage::ClosestHit,
        0,
    );
    let (_, c0_spirv, c0_bindings) = compile_hlsl_stage(
        "entry388_call.hlsl",
        lib_hlsl,
        "CallableScaleBias",
        "lib_6_5",
        ShaderStage::Callable,
        0,
    );
    let (_, c1_spirv, c1_bindings) = compile_hlsl_stage(
        "entry388_call.hlsl",
        lib_hlsl,
        "CallableSwapAdd",
        "lib_6_5",
        ShaderStage::Callable,
        0,
    );
    let (_, c2_spirv, c2_bindings) = compile_hlsl_stage(
        "entry388_call.hlsl",
        lib_hlsl,
        "CallableForward",
        "lib_6_5",
        ShaderStage::Callable,
        0,
    );

    let pso_spec = D3d12ExecRtPsoSpec {
        id: 38820,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGenCallable".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spirv,
                bindings: rg_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "MissCallable".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: ms_spirv,
                bindings: ms_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHitCallable".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch_spirv,
                bindings: ch_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CallableScaleBias".to_owned(),
                stage: D3d12ExecRtShaderStage::Callable,
                spirv: c0_spirv,
                bindings: c0_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CallableSwapAdd".to_owned(),
                stage: D3d12ExecRtShaderStage::Callable,
                spirv: c1_spirv,
                bindings: c1_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CallableForward".to_owned(),
                stage: D3d12ExecRtShaderStage::Callable,
                spirv: c2_spirv,
                bindings: c2_bindings.clone(),
            },
        ],
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "TriHitCallable".to_owned(),
            group_type: 0,
            closest_hit_export: Some("ClosestHitCallable".to_owned()),
            any_hit_export: None,
            intersection_export: None,
        }],
        max_recursion_depth: 2,
    };

    let handles = env
        .exec
        .ensure_rt_pso(&pso_spec)
        .expect("ensure_rt_pso for DXR callable library");

    let align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RayGenCallable"]),
        &[SbtRecord::handle_only(&handles["MissCallable"])],
        &[SbtRecord::handle_only(&handles["TriHitCallable"])],
        &[
            SbtRecord::handle_only(&handles["CallableScaleBias"]),
            SbtRecord::handle_only(&handles["CallableSwapAdd"]),
            SbtRecord::handle_only(&handles["CallableForward"]),
        ],
    )
    .expect("pack SBT buffer with callable region");
    assert_eq!(sbt_layout.callable.count, 3);
    assert!(sbt_layout.callable.size >= 3 * align.effective_handle_size());

    // Single triangle covering (0, 0, 1).
    let verts = [-1.0f32, -1.0, 1.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0];
    let vb_bytes = f32s_to_bytes(&verts);
    let vb_id = 38821u64;
    let blas_id = 38822u64;
    let tlas_id = 38823u64;
    let scratch_id = 38824u64;
    let inst_id = 38825u64;
    let sbt_id = 38826u64;
    let out_img_id = 38827u64;
    let codes_id = 38828u64;
    let rb_img_id = 38829u64;
    let rb_codes_id = 38830u64;

    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: vb_id,
        vertex_offset: 0,
        vertex_count: 3,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let blas_info = env
        .exec
        .query_rt_as_prebuild_info(false, &tri_spec, 0)
        .expect("BLAS prebuild");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild");
    let inst_bytes = identity_tlas_instance_bytes(0xFF, 0, 0).to_vec();

    let w = 4u32;
    let h = 1u32;
    let row_pitch = 256u32;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: vb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: blas_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: tlas_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: scratch_id,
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
            id: inst_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: sbt_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: sbt_layout.total_bytes.max(256),
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: out_img_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: codes_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_img_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(row_pitch * h),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_codes_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let all_bindings = merge_bindings(&[
        &rg_bindings,
        &ms_bindings,
        &ch_bindings,
        &c0_bindings,
        &c1_bindings,
        &c2_bindings,
    ]);
    let tlas_b = find_binding(&all_bindings, 11, 0);
    let out_b = find_binding(&all_bindings, 10, 0);
    let codes_b = find_binding(&all_bindings, 4, 1);

    let bound_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: tlas_b.spirv_binding,
            kind: tlas_b.kind,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: tlas_id,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: out_b.spirv_binding,
            kind: out_b.kind,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: out_img_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: 4,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: codes_b.spirv_binding,
            kind: codes_b.kind,
            stages: SHADER_STAGE_ALL_RT_KHR,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: codes_id,
                offset: 0,
                size: 256,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: blas_id,
            dst_offset: 0,
            scratch_res_id: scratch_id,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: tlas_id,
            dst_offset: 0,
            scratch_res_id: scratch_id,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: inst_id,
                instance_buf_offset: 0,
                instance_count: 1,
                instance_blas_targets: vec![(blas_id, 0)],
            },
        },
        D3d12ExecCommand::TraceRays {
            pso_id: pso_spec.id,
            bindings: bound_slots,
            raygen: sbt_layout.raygen.to_dispatch_region(sbt_id),
            miss: sbt_layout.miss.to_dispatch_region(sbt_id),
            hit_group: sbt_layout.hit_group.to_dispatch_region(sbt_id),
            callable: sbt_layout.callable.to_dispatch_region(sbt_id),
            width: w,
            height: h,
            depth: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_img_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: out_img_id,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_codes_id,
            dst_offset: 0,
            src_id: codes_id,
            src_offset: 0,
            num_bytes: 16,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[
                (vb_id, vb_bytes.as_slice()),
                (inst_id, inst_bytes.as_slice()),
                (sbt_id, sbt_bytes.as_slice()),
            ],
            &[(rb_img_id, (row_pitch * h) as usize), (rb_codes_id, 16)],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("entry388 callable TraceRays batch");

    let img_buf = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == rb_img_id)
        .expect("image readback")
        .1;
    let codes_buf = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == rb_codes_id)
        .expect("codes readback")
        .1;
    let codes = read_u32s(codes_buf);

    let p0 = read_rgba32f_pixel(img_buf, row_pitch as usize, 0, 0);
    let p1 = read_rgba32f_pixel(img_buf, row_pitch as usize, 1, 0);
    let p2 = read_rgba32f_pixel(img_buf, row_pitch as usize, 2, 0);
    let p3 = read_rgba32f_pixel(img_buf, row_pitch as usize, 3, 0);

    eprintln!("[entry388] dxr_callable: p0={p0:?} p1={p1:?} p2={p2:?} p3={p3:?} codes={codes:?}");

    // p0: CallableScaleBias((0.2, 0.15, 0.05, 1.0), 7) = (0.5, 0.5, 0.4, 2.0), 71
    assert_f32_near(p0[0], 0.50, 0.002, "p0.r");
    assert_f32_near(p0[1], 0.50, 0.002, "p0.g");
    assert_f32_near(p0[2], 0.40, 0.002, "p0.b");
    assert_f32_near(p0[3], 2.00, 0.002, "p0.a");
    assert_eq!(codes[0], 71);

    // p1: CallableSwapAdd((0.2, 0.15, 0.85, 1.0), 4) = (0.85, 0.65, 0.2, 1.0), 42
    assert_f32_near(p1[0], 0.85, 0.002, "p1.r");
    assert_f32_near(p1[1], 0.65, 0.002, "p1.g");
    assert_f32_near(p1[2], 0.20, 0.002, "p1.b");
    assert_f32_near(p1[3], 1.00, 0.002, "p1.a");
    assert_eq!(codes[1], 42);

    // p2: CallableForward((0.1, 0.05, 0.0, 1.0), 5) -> + (0.25, 0, 0.5, 0), 53 -> Call0 -> (0.8, 0.3, 1.3, 2.0), 531
    assert_f32_near(p2[0], 0.80, 0.002, "p2.r");
    assert_f32_near(p2[1], 0.30, 0.002, "p2.g");
    assert_f32_near(p2[2], 1.30, 0.002, "p2.b");
    assert_f32_near(p2[3], 2.00, 0.002, "p2.a");
    assert_eq!(codes[2], 531);

    // p3: ClosestHit -> CallableSwapAdd((0.1, 0.25, 0.9, 1.0), 8) = (0.9, 0.75, 0.1, 1.0), 82
    assert_f32_near(p3[0], 0.90, 0.002, "p3.r");
    assert_f32_near(p3[1], 0.75, 0.002, "p3.g");
    assert_f32_near(p3[2], 0.10, 0.002, "p3.b");
    assert_f32_near(p3[3], 1.00, 0.002, "p3.a");
    assert_eq!(codes[3], 82);

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 3. HLSL 64-bit Integer Atomics (Overflow Past u32::MAX)
// ============================================================================

#[test]
fn entry388_hlsl_int64_atomics_buffer_and_structured_overflow() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("atomic64_buf") else {
        return;
    };
    if !env.supports_buf_atomic64 {
        eprintln!(
            "[entry388 skip] atomic64_buf: adapter `{}` lacks shaderBufferInt64Atomics",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let cs_hlsl = r#"
        RWByteAddressBuffer g_raw : register(u0);
        RWStructuredBuffer<uint64_t> g_u64 : register(u1);
        RWStructuredBuffer<int64_t> g_i64 : register(u2);
        RWStructuredBuffer<uint> g_wins : register(u3);

        [numthreads(64, 1, 1)]
        void CS_Atomic64Buf(uint tid : SV_DispatchThreadID) {
            uint64_t old_u;
            // RWByteAddressBuffer InterlockedAdd64 crossing u32::MAX
            g_raw.InterlockedAdd64(0u, 0x0000000100000002ULL, old_u);

            // RWByteAddressBuffer InterlockedMin64 / Max64 with high-word discrimination:
            // thread 0 passes 0x00000002_FFFFFFFF, others pass 0x00000003_00000001 / _00000004.
            // A broken 32-bit min would pick 0x00000001; exact 64-bit min picks 0x00000002_FFFFFFFF.
            // Note: we use direct 64-bit literals inside if/else and explicit two's-complement
            // bitcasts for negative int64_t values because al-shader's cs_6_6 SM5 lower.rs
            // currently has two tracked follow-up bugs: UnaryOp::Neg uses per-component 32-bit
            // OP_INEG on (lo, hi) pairs (missing borrow on -0x0000000200000020LL), and uint64_t
            // ternary/high-word inference drops the upper 32 bits in some expressions.
            if (tid == 0u) {
                g_raw.InterlockedMin64(8u, 0x00000002FFFFFFFFULL);
                g_raw.InterlockedMax64(16u, 0x00000002FFFFFFFFULL);
                InterlockedMin64(g_u64[1], 0x00000002FFFFFFFFULL);
                InterlockedMax64(g_u64[2], 0x00000002FFFFFFFFULL);
                InterlockedMin64(g_i64[0], (int64_t)0xFFFFFFFDFFFFFFE0ULL);
                InterlockedMax64(g_i64[1], 0x0000000200000010LL);
            } else {
                g_raw.InterlockedMin64(8u, 0x0000000300000001ULL);
                g_raw.InterlockedMax64(16u, 0x0000000300000004ULL);
                InterlockedMin64(g_u64[1], 0x0000000300000001ULL);
                InterlockedMax64(g_u64[2], 0x0000000300000004ULL);
                InterlockedMin64(g_i64[0], (int64_t)0xFFFFFFFEFFFFFFB0ULL);
                InterlockedMax64(g_i64[1], (int64_t)0xFFFFFFFEFFFFFFB0ULL);
            }

            // RWByteAddressBuffer InterlockedCompareExchange64: exactly one thread wins
            g_raw.InterlockedCompareExchange64(24u, 0x0000000100000005ULL, 0x0000000900000042ULL, old_u);
            if (old_u == 0x0000000100000005ULL) {
                InterlockedAdd(g_wins[0], 1u);
                g_u64[4] = old_u;
            }

            // Non-matching high 32 bits must NOT overwrite slot 4 (offset 32)
            if (tid == 0u) {
                g_raw.InterlockedCompareExchange64(32u, 0x00000002AAAABBBBULL, 0xDEADBEEFDEADBEEFULL, old_u);
            }

            // RWStructuredBuffer<uint64_t>
            InterlockedAdd64(g_u64[0], 0x0000000010000001ULL, old_u);
            InterlockedCompareExchange64(g_u64[3], 0x0000000100000005ULL, 0x0000000900000077ULL, old_u);
            if (old_u == 0x0000000100000005ULL) {
                InterlockedAdd(g_wins[1], 1u);
                g_u64[5] = old_u;
            }
        }
    "#;

    let (_, cs_spirv, cs_bindings) = compile_hlsl_stage(
        "entry388_a64_buf.hlsl",
        cs_hlsl,
        "CS_Atomic64Buf",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );

    let pso_spec = D3d12ExecComputePsoSpec {
        id: 38840,
        cs_spirv,
        bindings: cs_bindings.clone(),
    };

    let raw_init = u64s_to_bytes(&[
        0x0000_0000_FFFF_FFF0u64, // [0] Add64 start
        0x0000_0005_0000_0000u64, // [1] Min64 start
        0x0000_0001_FFFF_FFFFu64, // [2] Max64 start
        0x0000_0001_0000_0005u64, // [3] CAS64 match target
        0x0000_0001_AAAA_BBBBu64, // [4] CAS64 high-word mismatch guard
    ]);
    let u64_init = u64s_to_bytes(&[
        0x0000_0000_F000_0000u64, // [0] Add64 start
        0x0000_0005_0000_0000u64, // [1] Min64 start
        0x0000_0001_FFFF_FFFFu64, // [2] Max64 start
        0x0000_0001_0000_0005u64, // [3] CAS64 match target
        0u64,                     // [4] raw CAS winner value
        0u64,                     // [5] structured CAS winner value
    ]);
    let i64_init = u64s_to_bytes(&[0u64, 0u64]);
    let wins_init = vec![0u8; 16];

    let raw_id = 38841u64;
    let u64_id = 38842u64;
    let i64_id = 38843u64;
    let wins_id = 38844u64;
    let rb_raw_id = 38845u64;
    let rb_u64_id = 38846u64;
    let rb_i64_id = 38847u64;
    let rb_wins_id = 38848u64;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: raw_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: u64_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: i64_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: wins_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_raw_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_u64_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_i64_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_wins_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let raw_b = find_binding(&cs_bindings, 4, 0);
    let u64_b = find_binding(&cs_bindings, 4, 1);
    let i64_b = find_binding(&cs_bindings, 4, 2);
    let wins_b = find_binding(&cs_bindings, 4, 3);

    let bound_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: raw_b.spirv_binding,
            kind: raw_b.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: raw_id,
                offset: 0,
                size: 256,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: u64_b.spirv_binding,
            kind: u64_b.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: u64_id,
                offset: 0,
                size: 256,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: i64_b.spirv_binding,
            kind: i64_b.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: i64_id,
                offset: 0,
                size: 256,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: wins_b.spirv_binding,
            kind: wins_b.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: wins_id,
                offset: 0,
                size: 256,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: pso_spec.id,
            bindings: bound_slots,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_raw_id,
            dst_offset: 0,
            src_id: raw_id,
            src_offset: 0,
            num_bytes: 40,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_u64_id,
            dst_offset: 0,
            src_id: u64_id,
            src_offset: 0,
            num_bytes: 48,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_i64_id,
            dst_offset: 0,
            src_id: i64_id,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_wins_id,
            dst_offset: 0,
            src_id: wins_id,
            src_offset: 0,
            num_bytes: 8,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[
                (raw_id, raw_init.as_slice()),
                (u64_id, u64_init.as_slice()),
                (i64_id, i64_init.as_slice()),
                (wins_id, wins_init.as_slice()),
            ],
            &[
                (rb_raw_id, 40),
                (rb_u64_id, 48),
                (rb_i64_id, 16),
                (rb_wins_id, 8),
            ],
            &[],
            &[pso_spec],
            &cmds,
            None,
        )
        .expect("entry388 atomic64 buffer batch");

    let raw = read_u64s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == rb_raw_id)
            .unwrap()
            .1,
    );
    let u64v = read_u64s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == rb_u64_id)
            .unwrap()
            .1,
    );
    let i64v = read_i64s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == rb_i64_id)
            .unwrap()
            .1,
    );
    let wins = read_u32s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == rb_wins_id)
            .unwrap()
            .1,
    );

    eprintln!("[entry388] atomic64_buf: raw={raw:#x?} u64={u64v:#x?} i64={i64v:#x?} wins={wins:?}");

    let exp_raw_add = 0x0000_0000_FFFF_FFF0u64 + 64 * 0x0000_0001_0000_0002u64;
    let exp_u64_add = 0x0000_0000_F000_0000u64 + 64 * 0x0000_0000_1000_0001u64;
    assert_eq!(raw[0], exp_raw_add, "raw InterlockedAdd64 overflow");
    assert_eq!(raw[1], 0x0000_0002_FFFF_FFFFu64, "raw InterlockedMin64");
    assert_eq!(raw[2], 0x0000_0003_0000_0004u64, "raw InterlockedMax64");
    assert_eq!(wins[0], 1, "raw InterlockedCompareExchange64 single winner");
    assert_eq!(raw[3], 0x0000_0009_0000_0042u64, "raw CAS final value");
    assert_eq!(u64v[4], 0x0000_0001_0000_0005u64, "raw CAS returned old");
    assert_eq!(
        raw[4], 0x0000_0001_AAAA_BBBBu64,
        "raw CAS high-word mismatch must not overwrite"
    );

    assert_eq!(u64v[0], exp_u64_add, "u64 InterlockedAdd64 overflow");
    assert_eq!(u64v[1], 0x0000_0002_FFFF_FFFFu64, "u64 InterlockedMin64");
    assert_eq!(u64v[2], 0x0000_0003_0000_0004u64, "u64 InterlockedMax64");
    assert_eq!(wins[1], 1, "u64 InterlockedCompareExchange64 single winner");
    assert_eq!(u64v[3], 0x0000_0009_0000_0077u64, "u64 CAS final value");
    assert_eq!(u64v[5], 0x0000_0001_0000_0005u64, "u64 CAS returned old");

    assert_eq!(i64v[0], -0x0000_0002_0000_0020i64, "i64 signed Min64");
    assert_eq!(i64v[1], 0x0000_0002_0000_0010i64, "i64 signed Max64");

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

#[test]
fn entry388_hlsl_int64_atomics_groupshared_overflow() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("atomic64_shared") else {
        return;
    };
    if !env.supports_shared_atomic64 {
        eprintln!(
            "[entry388 skip] atomic64_shared: adapter `{}` lacks shaderSharedInt64Atomics",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let cs_hlsl = r#"
        RWStructuredBuffer<uint64_t> g_out : register(u0);
        groupshared uint64_t s_add;
        groupshared uint64_t s_min;
        groupshared uint64_t s_max;
        groupshared uint64_t s_cas;
        groupshared uint s_wins;

        [numthreads(64, 1, 1)]
        void CS_Atomic64Shared(uint gtid : SV_GroupThreadID) {
            if (gtid == 0u) {
                s_add = 0x00000000FFFFFFF8ULL;
                s_min = 0x0000000500000000ULL;
                s_max = 0x00000001FFFFFFFFULL;
                s_cas = 0x0000000200000007ULL;
                s_wins = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

            uint64_t old_u;
            InterlockedAdd64(s_add, 0x0000000100000003ULL, old_u);

            if (gtid == 0u) {
                InterlockedMin64(s_min, 0x00000002FFFFFFFFULL);
                InterlockedMax64(s_max, 0x00000002FFFFFFFFULL);
            } else {
                InterlockedMin64(s_min, 0x0000000300000001ULL);
                InterlockedMax64(s_max, 0x0000000300000004ULL);
            }

            InterlockedCompareExchange64(s_cas, 0x0000000200000007ULL, 0x0000000A00000055ULL, old_u);
            if (old_u == 0x0000000200000007ULL) {
                InterlockedAdd(s_wins, 1u);
                g_out[5] = old_u;
            }

            GroupMemoryBarrierWithGroupSync();
            if (gtid == 0u) {
                g_out[0] = s_add;
                g_out[1] = s_min;
                g_out[2] = s_max;
                g_out[3] = s_cas;
                g_out[4] = (uint64_t)s_wins;
            }
        }
    "#;

    let (_, cs_spirv, cs_bindings) = compile_hlsl_stage(
        "entry388_a64_shared.hlsl",
        cs_hlsl,
        "CS_Atomic64Shared",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );

    let pso_spec = D3d12ExecComputePsoSpec {
        id: 38850,
        cs_spirv,
        bindings: cs_bindings.clone(),
    };
    let out_id = 38851u64;
    let rb_id = 38852u64;
    let resources = vec![
        D3d12ExecResourceSpec {
            id: out_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: rb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let out_b = find_binding(&cs_bindings, 4, 0);
    let bound_slots = vec![D3d12ExecBoundSlot {
        spirv_binding: out_b.spirv_binding,
        kind: out_b.kind,
        stages: SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: out_id,
            offset: 0,
            size: 256,
        },
    }];
    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: pso_spec.id,
            bindings: bound_slots,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_id,
            dst_offset: 0,
            src_id: out_id,
            src_offset: 0,
            num_bytes: 48,
        },
    ];
    let res = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &[(rb_id, 48)],
            &[],
            &[pso_spec],
            &cmds,
            None,
        )
        .expect("entry388 groupshared atomic64 batch");
    let out = read_u64s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == rb_id)
            .unwrap()
            .1,
    );
    eprintln!("[entry388] atomic64_shared: out={out:#x?}");

    let exp_add = 0x0000_0000_FFFF_FFF8u64 + 64 * 0x0000_0001_0000_0003u64;
    assert_eq!(out[0], exp_add, "groupshared InterlockedAdd64 overflow");
    assert_eq!(out[1], 0x0000_0002_FFFF_FFFFu64, "groupshared Min64");
    assert_eq!(out[2], 0x0000_0003_0000_0004u64, "groupshared Max64");
    assert_eq!(
        out[3], 0x0000_000A_0000_0055u64,
        "groupshared CAS64 final value"
    );
    assert_eq!(out[4], 1, "groupshared CAS64 single winner");
    assert_eq!(
        out[5], 0x0000_0002_0000_0007u64,
        "groupshared CAS64 returned old"
    );

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// 4. HLSL Portable DP4a + QuadReadLaneAt / AcrossX / AcrossY / AcrossDiagonal
// ============================================================================

#[test]
fn entry388_hlsl_dp4a_and_quad_ops_compute_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("dp4a_quad_cs") else {
        return;
    };

    let test_a: [u32; 4] = [0x0102_0304, 0xFFFE_807F, 0x1020_3040, 0x8000_7F01];
    let test_b: [u32; 4] = [0x0506_0708, 0x01FF_FF7F, 0xF0E0_D0C0, 0xFF81_02FE];
    let test_uacc: [u32; 4] = [10, 1000, 7, 0xFFFF_0000];
    let test_iacc: [i32; 4] = [-50, 123, -10000, 42];

    let dp4a_cs_hlsl = r#"
        StructuredBuffer<uint4> g_in : register(t0);
        RWStructuredBuffer<uint4> g_out : register(u0);

        [numthreads(4, 1, 1)]
        void CS_DP4A(uint tid : SV_DispatchThreadID) {
            uint4 v = g_in[tid];
            uint udot = dot4add_u8packed(v.x, v.y, v.z);
            int idot = dot4add_i8packed(v.x, v.y, (int)v.w);
            g_out[tid] = uint4(udot, (uint)idot, 0u, 0u);
        }
    "#;
    let (_, dp4a_spirv, dp4a_bindings) = compile_hlsl_stage(
        "entry388_dp4a.hlsl",
        dp4a_cs_hlsl,
        "CS_DP4A",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    assert!(
        !has_spv_cap(&dp4a_spirv, CAP_DOT_PRODUCT_KHR),
        "DP4a must stay portable without DotProductKHR"
    );

    let mut in_bytes = Vec::with_capacity(64);
    for i in 0..4 {
        in_bytes.extend_from_slice(&test_a[i].to_le_bytes());
        in_bytes.extend_from_slice(&test_b[i].to_le_bytes());
        in_bytes.extend_from_slice(&test_uacc[i].to_le_bytes());
        in_bytes.extend_from_slice(&test_iacc[i].to_le_bytes());
    }

    let in_id = 38860u64;
    let out_id = 38861u64;
    let rb_id = 38862u64;
    let dp4a_pso = D3d12ExecComputePsoSpec {
        id: 38863,
        cs_spirv: dp4a_spirv,
        bindings: dp4a_bindings.clone(),
    };
    let in_b = find_binding(&dp4a_bindings, 2, 0);
    let out_b = find_binding(&dp4a_bindings, 4, 0);
    let res = env
        .exec
        .execute_batch(
            &[
                D3d12ExecResourceSpec {
                    id: in_id,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256,
                        is_upload: true,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: out_id,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256,
                        is_upload: false,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: rb_id,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                },
            ],
            &[(in_id, in_bytes.as_slice())],
            &[(rb_id, 64)],
            &[],
            &[dp4a_pso],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 38863,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: in_b.spirv_binding,
                            kind: in_b.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: in_id,
                                offset: 0,
                                size: 256,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: out_b.spirv_binding,
                            kind: out_b.kind,
                            stages: SHADER_STAGE_COMPUTE_BIT,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: out_id,
                                offset: 0,
                                size: 256,
                            },
                        },
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: rb_id,
                    dst_offset: 0,
                    src_id: out_id,
                    src_offset: 0,
                    num_bytes: 64,
                },
            ],
            None,
        )
        .expect("entry388 DP4a compute batch");

    let dp4a_out = read_u32s(
        &res.readback_buffers
            .iter()
            .find(|(id, _)| *id == rb_id)
            .unwrap()
            .1,
    );
    for i in 0..4 {
        let exp_u = ref_dot4add_u8packed(test_a[i], test_b[i], test_uacc[i]);
        let exp_i = ref_dot4add_i8packed(test_a[i], test_b[i], test_iacc[i]);
        let got_u = dp4a_out[i * 4];
        let got_i = dp4a_out[i * 4 + 1] as i32;
        eprintln!("[entry388] dp4a[{i}]: udot={got_u} (exp={exp_u}) idot={got_i} (exp={exp_i})");
        assert_eq!(got_u, exp_u, "dot4add_u8packed[{i}] mismatch");
        assert_eq!(got_i, exp_i, "dot4add_i8packed[{i}] mismatch");
    }

    // Compute quad ops: [numthreads(4, 1, 1)] checks lane0 broadcast + X/Y/Diagonal swaps
    if !env.supports_compute_quad {
        eprintln!(
            "[entry388 skip] quad_cs: adapter `{}` lacks compute subgroup quad ops",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let quad_cs_hlsl = r#"
        RWStructuredBuffer<uint4> g_out : register(u0);

        [numthreads(4, 1, 1)]
        void CS_Quad(uint tid : SV_DispatchThreadID) {
            uint val = 100u + tid * 11u;
            uint q_l2 = QuadReadLaneAt(val, 2u);
            uint q_x = QuadReadAcrossX(val);
            uint q_y = QuadReadAcrossY(val);
            uint q_d = QuadReadAcrossDiagonal(val);
            g_out[tid] = uint4(q_l2, q_x, q_y, q_d);
        }
    "#;
    let (_, quad_spirv, quad_bindings) = compile_hlsl_stage(
        "entry388_quad_cs.hlsl",
        quad_cs_hlsl,
        "CS_Quad",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let q_pso = D3d12ExecComputePsoSpec {
        id: 38870,
        cs_spirv: quad_spirv,
        bindings: quad_bindings.clone(),
    };
    let q_out_id = 38871u64;
    let q_rb_id = 38872u64;
    let q_out_b = find_binding(&quad_bindings, 4, 0);
    let q_res = env
        .exec
        .execute_batch(
            &[
                D3d12ExecResourceSpec {
                    id: q_out_id,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256,
                        is_upload: false,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: q_rb_id,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                },
            ],
            &[],
            &[(q_rb_id, 64)],
            &[],
            &[q_pso],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 38870,
                    bindings: vec![D3d12ExecBoundSlot {
                        spirv_binding: q_out_b.spirv_binding,
                        kind: q_out_b.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: q_out_id,
                            offset: 0,
                            size: 256,
                        },
                    }],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: q_rb_id,
                    dst_offset: 0,
                    src_id: q_out_id,
                    src_offset: 0,
                    num_bytes: 64,
                },
            ],
            None,
        )
        .expect("entry388 quad compute batch");

    let q_out = read_u32s(
        &q_res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == q_rb_id)
            .unwrap()
            .1,
    );
    let vals = [100u32, 111, 122, 133];
    for lane in 0..4usize {
        let got = &q_out[lane * 4..lane * 4 + 4];
        let exp = [vals[2], vals[lane ^ 1], vals[lane ^ 2], vals[lane ^ 3]];
        eprintln!("[entry388] quad_cs[{lane}]: got={got:?} exp={exp:?}");
        assert_eq!(got, &exp, "compute quad ops mismatch at lane {lane}");
    }

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

#[test]
fn entry388_hlsl_quad_ops_2x2_pixel_shader_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("quad_ps_2x2") else {
        return;
    };
    if !env.supports_subgroup_quad || !env.supports_fragment_quad {
        eprintln!(
            "[entry388 skip] quad_ps_2x2: adapter `{}` lacks fragment subgroup quad ops",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    // Fullscreen triangle covering a 2x2 RGBA32_UINT target (one exact 2x2 pixel quad).
    let vs_hlsl = r#"
        struct VSOut {
            float4 pos : SV_Position;
        };
        VSOut VS_Main(uint vid : SV_VertexID) {
            VSOut o;
            float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
            o.pos = float4(p, 0.0f, 1.0f);
            return o;
        }
    "#;
    let ps_hlsl = r#"
        struct PSIn {
            float4 pos : SV_Position;
        };
        uint4 PS_Main(PSIn i) : SV_Target0 {
            uint px = (uint)i.pos.x;
            uint py = (uint)i.pos.y;
            uint v = 10u + px + py * 10u;
            uint q_l1 = QuadReadLaneAt(v, 1u);
            uint q_x = QuadReadAcrossX(v);
            uint q_y = QuadReadAcrossY(v);
            uint q_d = QuadReadAcrossDiagonal(v);
            return uint4(q_l1, q_x, q_y, q_d);
        }
    "#;

    let (_, vs_spirv, vs_bindings) = compile_hlsl_stage(
        "entry388_quad_vs.hlsl",
        vs_hlsl,
        "VS_Main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (_, ps_spirv, ps_bindings) = compile_hlsl_stage(
        "entry388_quad_ps.hlsl",
        ps_hlsl,
        "PS_Main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let all_bindings = merge_bindings(&[&vs_bindings, &ps_bindings]);

    let w = 2u32;
    let h = 2u32;
    let row_pitch = 256u32;
    let rt_id = 38880u64;
    let rb_id = 38881u64;

    let pso = D3d12ExecGraphicsPsoSpec {
        id: 38882,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings: all_bindings,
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
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R32G32B32A32_UINT, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    };

    let res = env
        .exec
        .execute_batch(
            &[
                D3d12ExecResourceSpec {
                    id: rt_id,
                    kind: D3d12ExecResourceKind::Texture2D {
                        width: w,
                        height: h,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32G32B32A32_UINT,
                        is_depth: false,
                        is_rtv: true,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: rb_id,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: u64::from(row_pitch * h),
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                },
            ],
            &[],
            &[(rb_id, (row_pitch * h) as usize)],
            &[pso],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 0.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget {
                        resource_id: rt_id,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                    }],
                    dsv: None,
                },
                D3d12ExecCommand::SetTopology(4),
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 38882,
                    bindings: Vec::new(),
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_id,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: rt_id,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .expect("entry388 2x2 pixel quad batch");

    let buf = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == rb_id)
        .unwrap()
        .1;

    // 2x2 quad values:
    //   (0,0) = 10, (1,0) = 11
    //   (0,1) = 20, (1,1) = 21
    for y in 0..2usize {
        for x in 0..2usize {
            let px = read_rgba32u_pixel(buf, row_pitch as usize, x, y);
            let exp_l1 = 11u32;
            let exp_x = 10u32 + ((x ^ 1) as u32) + (y as u32) * 10;
            let exp_y = 10u32 + (x as u32) + ((y ^ 1) as u32) * 10;
            let exp_d = 10u32 + ((x ^ 1) as u32) + ((y ^ 1) as u32) * 10;
            eprintln!(
                "[entry388] quad_ps({x},{y}): got={px:?} exp=[{exp_l1}, {exp_x}, {exp_y}, {exp_d}]"
            );
            assert_eq!(
                px,
                [exp_l1, exp_x, exp_y, exp_d],
                "pixel quad ops mismatch at ({x},{y})"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&env.cache_dir);
}
