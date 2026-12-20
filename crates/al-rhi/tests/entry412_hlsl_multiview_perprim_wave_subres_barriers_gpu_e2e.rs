//! Entry #412: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for:
//! 1. Unmodified HLSL `ms_6_5` + `ps_6_5` with both vertex attributes and custom
//!    `PerPrimitiveEXT` primitive attributes (compiled via `al-shader`, zero hand-coded SPIR-V).
//! 2. Pure HLSL `SV_ViewID` multiview (`vs_6_5` + `ps_6_5`, plus `ms_6_5` when
//!    `supports_multiview_mesh_shader()` is true) with `view_mask = 0b1111`, sparse `0b0101`,
//!    and `ExecuteBundle`.
//! 3. SM 6.x Wave intrinsics (`WaveActiveAllEqual`, `WaveActiveCountBits`, `WavePrefixProduct`,
//!    `WaveActiveSum`, `WaveActiveBallot`) across `cs_6_5`, `ms_6_5`, `as_6_5 -> ms_6_5`, and
//!    DXR `lib_6_5`.
//! 4. Per-subresource partial `EnhancedBarriers` ping-pong across a 4-mip x 2-slice 2D array
//!    texture, verifying bit-exact readback on every mip/slice plus split/coalesce convergence.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecEnhancedBarrier, D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtHitGroupSpec,
    D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord,
    AS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE,
    D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_RENDER_TARGET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry412_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_task: bool,
    supports_multiview: bool,
    supports_multiview_mesh: bool,
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry412 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    let supports_multiview = vk_dev.supports_multiview();
    let supports_multiview_mesh = vk_dev.supports_multiview_mesh_shader();
    eprintln!(
        "[entry412] {label}: adapter=`{}` vendor=0x{:04x} mesh={} task={} mv={} mv_mesh={} rt_pipe={}",
        info.device_name,
        info.vendor_id,
        supports_mesh,
        supports_task,
        supports_multiview,
        supports_multiview_mesh,
        info.capabilities.ray_tracing_pipeline,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_mesh,
        supports_task,
        supports_multiview,
        supports_multiview_mesh,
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
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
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
    assert_eq!(
        compiled.stage, expected_stage,
        "{label}: unexpected stage for {entry} ({target})"
    );
    validate_spirv(&compiled.spirv.words).unwrap_or_else(|e| {
        panic!("{label}: pre-opt validate_spirv failed for {entry} ({target}): {e:?}")
    });
    let (mut words, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: spv_opt failed for {entry} ({target}): {e:?}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words).unwrap_or_else(|e| {
        panic!("{label}: post-opt validate_spirv failed for {entry} ({target}): {e:?}")
    });
    let bindings = to_exec_bindings(&compiled.bindings, binding_offset);
    (words, bindings)
}

fn tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    mip_levels: u32,
    array_layers: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: array_layers,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn buf_spec(id: u64, size_bytes: u64, is_upload: bool, is_readback: bool) -> D3d12ExecResourceSpec {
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

fn aligned_pitch(width: u32, bpp: u32) -> u32 {
    let raw = width * bpp;
    raw.div_ceil(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
}

fn read_rgba8(buf: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn read_rgba32f(buf: &[u8], pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        f32::from_le_bytes(buf[off..off + 4].try_into().unwrap()),
        f32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()),
        f32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap()),
        f32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn read_u32_vec(buf: &[u8], count: usize) -> Vec<u32> {
    (0..count)
        .map(|i| u32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap()))
        .collect()
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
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
        src_blend: [1; 8],
        dst_blend: [0; 8],
        blend_op: [1; 8],
        src_blend_alpha: [1; 8],
        dst_blend_alpha: [0; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0x0F; 8],
        num_rts: 1,
        rtv_formats,
        dsv_format: 0,
    }
}

fn make_mesh_pso(
    id: u64,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
) -> D3d12ExecGraphicsPsoSpec {
    let mut pso = make_gfx_pso(id, Vec::new(), ps_spirv, bindings);
    pso.as_spirv = as_spirv;
    pso.ms_spirv = Some(ms_spirv);
    pso
}

fn assert_u8_near(actual: u8, expected: u8, tol: u8, label: &str) {
    let diff = actual.abs_diff(expected);
    assert!(
        diff <= tol,
        "{label}: actual={actual} expected={expected} (diff={diff} > tol={tol})"
    );
}

fn assert_px_near(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        assert_u8_near(actual[c], expected[c], tol, &format!("{label}[{c}]"));
    }
}

// ============================================================================
// Test 1: Pure HLSL PerPrimitiveEXT Mesh -> PS
// ============================================================================

#[test]
fn entry412_hlsl_per_primitive_ext_mesh_to_ps_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("perprim_mesh") else {
        return;
    };
    if !env.supports_mesh {
        eprintln!(
            "[entry412 skip] perprim_mesh: adapter `{}` lacks VK_EXT_mesh_shader",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let ms_hlsl = r#"
struct VertOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
    uint vtag  : TEXCOORD1;
};

struct PrimOut {
    bool cull   : SV_CullPrimitive;
    float4 tint : COLOR0;
    uint mat_id : TEXCOORD2;
};

[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void MS_PerPrim(
    uint gtid : SV_GroupThreadID,
    out vertices VertOut verts[8],
    out indices uint3 tris[4],
    out primitives PrimOut prims[4]
) {
    SetMeshOutputCounts(8, 4);
    if (gtid == 0u) {
        // Left quad covers x in [-1, 0], y in [-1, 1] with uv.x in [0, 0.5].
        verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0); verts[0].uv = float2(0.0, 0.0); verts[0].vtag = 1u;
        verts[1].pos = float4( 0.0, -1.0, 0.0, 1.0); verts[1].uv = float2(0.5, 0.0); verts[1].vtag = 1u;
        verts[2].pos = float4( 0.0,  1.0, 0.0, 1.0); verts[2].uv = float2(0.5, 1.0); verts[2].vtag = 1u;
        verts[3].pos = float4(-1.0,  1.0, 0.0, 1.0); verts[3].uv = float2(0.0, 1.0); verts[3].vtag = 1u;

        // Right quad covers x in [0, 1], y in [-1, 1] with uv.x in [0.5, 1.0].
        verts[4].pos = float4(0.0, -1.0, 0.0, 1.0); verts[4].uv = float2(0.5, 0.0); verts[4].vtag = 2u;
        verts[5].pos = float4(1.0, -1.0, 0.0, 1.0); verts[5].uv = float2(1.0, 0.0); verts[5].vtag = 2u;
        verts[6].pos = float4(1.0,  1.0, 0.0, 1.0); verts[6].uv = float2(1.0, 1.0); verts[6].vtag = 2u;
        verts[7].pos = float4(0.0,  1.0, 0.0, 1.0); verts[7].uv = float2(0.5, 1.0); verts[7].vtag = 2u;

        tris[0] = uint3(0, 1, 2);
        tris[1] = uint3(0, 2, 3);
        tris[2] = uint3(4, 5, 6);
        tris[3] = uint3(4, 6, 7);

        // Distinct per-primitive color and material IDs across all 4 triangles.
        prims[0].cull = false; prims[0].tint = float4(0.8, 0.2, 0.0, 1.0); prims[0].mat_id = 1u;
        prims[1].cull = false; prims[1].tint = float4(0.8, 0.2, 0.0, 1.0); prims[1].mat_id = 1u;
        prims[2].cull = false; prims[2].tint = float4(0.2, 0.9, 0.0, 1.0); prims[2].mat_id = 3u;
        prims[3].cull = false; prims[3].tint = float4(0.2, 0.9, 0.0, 1.0); prims[3].mat_id = 3u;
    }
}
"#;

    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
    nointerpolation uint vtag : TEXCOORD1;
    perprimitive float4 tint : COLOR0;
    [PerPrimitive] uint mat_id : TEXCOORD2;
};

float4 PS_PerPrim(PSIn inp) : SV_Target {
    float b = (float(inp.mat_id) * 0.2) + (float(inp.vtag) * 0.05);
    return float4(inp.tint.r, inp.uv.x, b, inp.tint.g);
}
"#;

    let (ms_spv, ms_bind) = compile_hlsl_stage(
        "entry412_perprim_ms.hlsl",
        ms_hlsl,
        "MS_PerPrim",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, ps_bind) = compile_hlsl_stage(
        "entry412_perprim_ps.hlsl",
        ps_hlsl,
        "PS_PerPrim",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let bindings = merge_bindings(&[&ms_bind, &ps_bind]);
    let pso = make_mesh_pso(41201, None, ms_spv, ps_spv, bindings);

    let sz = 16u32;
    let pitch = aligned_pitch(sz, 4);
    let id_rt = 41201u64;
    let id_rb = 41202u64;
    let resources = [
        tex2d_spec(id_rt, sz, sz, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buf_spec(id_rb, u64::from(pitch * sz), false, true),
    ];
    let cmds = [
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DispatchMesh {
            pso_id: pso.id,
            bindings: Vec::new(),
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb,
            dst_offset: 0,
            row_pitch: pitch,
            width: sz,
            height: sz,
            src_tex_id: id_rt,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let res = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &[(id_rb, (pitch * sz) as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry412 PerPrimitiveEXT mesh batch");
    let rb = &res.readback_buffers[0].1;

    for y in [3u32, 8, 12] {
        let lp = read_rgba8(rb, pitch as usize, 3, y);
        let rp = read_rgba8(rb, pitch as usize, 12, y);
        let l_uv_x = ((3.5f32 / sz as f32) * 255.0).round() as u8;
        let r_uv_x = ((12.5f32 / sz as f32) * 255.0).round() as u8;
        // Left: tint=(0.8,0.2), mat_id=1, vtag=1 => b = 0.25 -> 64
        assert_px_near(lp, [204, l_uv_x, 64, 51], 2, &format!("left(3,{y})"));
        // Right: tint=(0.2,0.9), mat_id=3, vtag=2 => b = 0.70 -> 179
        assert_px_near(rp, [51, r_uv_x, 179, 230], 2, &format!("right(12,{y})"));
    }
    eprintln!(
        "[entry412 pass] perprim_mesh on `{}`: left(3,8)={:?} right(12,8)={:?}",
        env.info.device_name,
        read_rgba8(rb, pitch as usize, 3, 8),
        read_rgba8(rb, pitch as usize, 12, 8)
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// Test 2: Pure HLSL SV_ViewID Multiview (VS+PS and Mesh when supported)
// ============================================================================

#[test]
fn entry412_hlsl_sv_view_id_multiview_and_mesh_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("sv_viewid_mv") else {
        return;
    };
    if !env.supports_multiview {
        eprintln!(
            "[entry412 skip] sv_viewid_mv: adapter `{}` lacks Vulkan 1.1 multiview",
            env.info.device_name
        );
        let _ = std::fs::remove_dir_all(&env.cache_dir);
        return;
    }

    let vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    uint vs_vid : TEXCOORD0;
};

VSOut VS_View(uint vert_id : SV_VertexID, uint view_id : SV_ViewID) {
    uint qx = view_id & 1u;
    uint qy = (view_id >> 1u) & 1u;
    float x0 = (qx == 0u) ? -1.0 : 0.0;
    float x1 = x0 + 1.0;
    float y0 = (qy == 0u) ? -1.0 : 0.0;
    float y1 = y0 + 1.0;

    float2 p;
    if (vert_id == 0u)      { p = float2(x0, y0); }
    else if (vert_id == 1u) { p = float2(x1, y0); }
    else if (vert_id == 2u) { p = float2(x1, y1); }
    else if (vert_id == 3u) { p = float2(x0, y0); }
    else if (vert_id == 4u) { p = float2(x1, y1); }
    else                    { p = float2(x0, y1); }

    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.vs_vid = view_id;
    return o;
}
"#;

    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    nointerpolation uint vs_vid : TEXCOORD0;
};

float4 PS_View(PSIn inp, uint ps_vid : SV_ViewID) : SV_Target {
    float r = float(inp.vs_vid + 1u) * 0.2;
    float g = float(ps_vid + 1u) * 0.15 + 0.1;
    float b = (inp.vs_vid == ps_vid) ? 1.0 : 0.0;
    return float4(r, g, b, 1.0);
}
"#;

    let (vs_spv, vs_bind) = compile_hlsl_stage(
        "entry412_mv_vs.hlsl",
        vs_hlsl,
        "VS_View",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bind) = compile_hlsl_stage(
        "entry412_mv_ps.hlsl",
        ps_hlsl,
        "PS_View",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let vs_ps_bindings = merge_bindings(&[&vs_bind, &ps_bind]);

    let mut gfx_psos = vec![
        make_gfx_pso(
            41210,
            vs_spv.clone(),
            ps_spv.clone(),
            vs_ps_bindings.clone(),
        ),
        make_gfx_pso(41211, vs_spv, ps_spv.clone(), vs_ps_bindings),
    ];
    env.exec.set_graphics_pso_ext(
        41210,
        D3d12ExecGraphicsPsoExt::default().with_view_mask(0b1111),
    );
    env.exec.set_graphics_pso_view_mask(41211, 0b0101);

    let sz = 16u32;
    let pitch = aligned_pitch(sz, 4);
    let slice_bytes = u64::from(pitch * sz);
    let sentinel_f = [42.0 / 255.0, 42.0 / 255.0, 42.0 / 255.0, 1.0];
    let sentinel_u8 = [42u8, 42, 42, 255];

    let id_arr_full = 41210u64;
    let id_arr_sparse = 41211u64;
    let id_arr_bundle = 41212u64;
    let id_rb_full = 41220u64;
    let id_rb_sparse = 41221u64;
    let id_rb_bundle = 41222u64;

    let mut resources = vec![
        tex2d_spec(id_arr_full, sz, sz, 1, 4, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        tex2d_spec(
            id_arr_sparse,
            sz,
            sz,
            1,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        tex2d_spec(
            id_arr_bundle,
            sz,
            sz,
            1,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        buf_spec(id_rb_full, slice_bytes * 4, false, true),
        buf_spec(id_rb_sparse, slice_bytes * 4, false, true),
        buf_spec(id_rb_bundle, slice_bytes * 4, false, true),
    ];

    let full_rtv = |id: u64| D3d12ExecRenderTarget {
        resource_id: id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 4,
    };

    let mut cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: id_arr_full,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 4,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(id_arr_full)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 41210,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: id_arr_sparse,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 4,
            color: sentinel_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(id_arr_sparse)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 41211,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: id_arr_bundle,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 4,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![full_rtv(id_arr_bundle)],
            dsv: None,
        },
        D3d12ExecCommand::ExecuteBundle(vec![D3d12ExecCommand::DrawInstanced {
            pso_id: 41210,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }]),
    ];

    let mut readbacks = vec![
        (id_rb_full, (slice_bytes * 4) as usize),
        (id_rb_sparse, (slice_bytes * 4) as usize),
        (id_rb_bundle, (slice_bytes * 4) as usize),
    ];

    let id_arr_ms_full = 41213u64;
    let id_arr_ms_sparse = 41214u64;
    let id_arr_ms_bundle = 41215u64;
    let id_rb_ms_full = 41223u64;
    let id_rb_ms_sparse = 41224u64;
    let id_rb_ms_bundle = 41225u64;
    if env.supports_multiview_mesh {
        let ms_hlsl = r#"
struct VertOut {
    float4 pos : SV_Position;
    uint vs_vid : TEXCOORD0;
};

[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void MS_View(
    uint gtid : SV_GroupThreadID,
    uint view_id : SV_ViewID,
    out vertices VertOut verts[4],
    out indices uint3 tris[2]
) {
    SetMeshOutputCounts(4, 2);
    if (gtid == 0u) {
        uint qx = view_id & 1u;
        uint qy = (view_id >> 1u) & 1u;
        float x0 = (qx == 0u) ? -1.0 : 0.0;
        float x1 = x0 + 1.0;
        float y0 = (qy == 0u) ? -1.0 : 0.0;
        float y1 = y0 + 1.0;
        verts[0].pos = float4(x0, y0, 0.0, 1.0); verts[0].vs_vid = view_id;
        verts[1].pos = float4(x1, y0, 0.0, 1.0); verts[1].vs_vid = view_id;
        verts[2].pos = float4(x1, y1, 0.0, 1.0); verts[2].vs_vid = view_id;
        verts[3].pos = float4(x0, y1, 0.0, 1.0); verts[3].vs_vid = view_id;
        tris[0] = uint3(0, 1, 2);
        tris[1] = uint3(0, 2, 3);
    }
}
"#;
        let (ms_spv, ms_bind) = compile_hlsl_stage(
            "entry412_mv_ms.hlsl",
            ms_hlsl,
            "MS_View",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let ms_bindings = merge_bindings(&[&ms_bind, &ps_bind]);
        gfx_psos.push(make_mesh_pso(
            41212,
            None,
            ms_spv.clone(),
            ps_spv.clone(),
            ms_bindings.clone(),
        ));
        gfx_psos.push(make_mesh_pso(41213, None, ms_spv, ps_spv, ms_bindings));
        env.exec.set_graphics_pso_view_mask(41212, 0b1111);
        env.exec.set_graphics_pso_view_mask(41213, 0b0101);

        resources.extend([
            tex2d_spec(
                id_arr_ms_full,
                sz,
                sz,
                1,
                4,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                true,
            ),
            tex2d_spec(
                id_arr_ms_sparse,
                sz,
                sz,
                1,
                4,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                true,
            ),
            tex2d_spec(
                id_arr_ms_bundle,
                sz,
                sz,
                1,
                4,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                true,
            ),
            buf_spec(id_rb_ms_full, slice_bytes * 4, false, true),
            buf_spec(id_rb_ms_sparse, slice_bytes * 4, false, true),
            buf_spec(id_rb_ms_bundle, slice_bytes * 4, false, true),
        ]);
        readbacks.extend([
            (id_rb_ms_full, (slice_bytes * 4) as usize),
            (id_rb_ms_sparse, (slice_bytes * 4) as usize),
            (id_rb_ms_bundle, (slice_bytes * 4) as usize),
        ]);
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: id_arr_ms_full,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 4,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![full_rtv(id_arr_ms_full)],
                dsv: None,
            },
            D3d12ExecCommand::DispatchMesh {
                pso_id: 41212,
                bindings: Vec::new(),
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: id_arr_ms_sparse,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 4,
                color: sentinel_f,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![full_rtv(id_arr_ms_sparse)],
                dsv: None,
            },
            D3d12ExecCommand::DispatchMesh {
                pso_id: 41213,
                bindings: Vec::new(),
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: id_arr_ms_bundle,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 4,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![full_rtv(id_arr_ms_bundle)],
                dsv: None,
            },
            D3d12ExecCommand::ExecuteBundle(vec![D3d12ExecCommand::DispatchMesh {
                pso_id: 41212,
                bindings: Vec::new(),
                x: 1,
                y: 1,
                z: 1,
            }]),
        ]);
    }

    for s in 0..4u32 {
        let off = u64::from(s) * slice_bytes;
        for (dst, src) in [
            (id_rb_full, id_arr_full),
            (id_rb_sparse, id_arr_sparse),
            (id_rb_bundle, id_arr_bundle),
        ] {
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: dst,
                dst_offset: off,
                row_pitch: pitch,
                width: sz,
                height: sz,
                src_tex_id: src,
                src_mip: 0,
                src_array_slice: s,
            });
        }
        if env.supports_multiview_mesh {
            for (dst, src) in [
                (id_rb_ms_full, id_arr_ms_full),
                (id_rb_ms_sparse, id_arr_ms_sparse),
                (id_rb_ms_bundle, id_arr_ms_bundle),
            ] {
                cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: dst,
                    dst_offset: off,
                    row_pitch: pitch,
                    width: sz,
                    height: sz,
                    src_tex_id: src,
                    src_mip: 0,
                    src_array_slice: s,
                });
            }
        }
    }

    let res = env
        .exec
        .execute_batch(&resources, &[], &readbacks, &gfx_psos, &[], &cmds, None)
        .expect("entry412 SV_ViewID multiview batch");

    let expected_layer_color = |s: u32| -> [u8; 4] {
        let r = (((s + 1) as f32 * 0.2) * 255.0).round() as u8;
        let g = (((s + 1) as f32 * 0.15 + 0.1) * 255.0).round() as u8;
        [r, g, 255, 255]
    };

    let verify_arr = |buf: &[u8], mask: u32, bg: [u8; 4], tag: &str| {
        for s in 0..4u32 {
            let slice = &buf[(s as usize * slice_bytes as usize)..];
            let active = ((mask >> s) & 1) != 0;
            let sample_pts = [(3u32, 3u32), (12, 3), (3, 12), (12, 12)];
            let mut matched = 0u32;
            for (px, py) in sample_pts {
                let c = read_rgba8(slice, pitch as usize, px, py);
                if active {
                    if c[2] == 255 {
                        assert_px_near(
                            c,
                            expected_layer_color(s),
                            2,
                            &format!("{tag} slice={s} ({px},{py})"),
                        );
                        matched += 1;
                    } else {
                        assert_px_near(c, bg, 1, &format!("{tag} bg slice={s} ({px},{py})"));
                    }
                } else {
                    assert_px_near(c, bg, 1, &format!("{tag} untouched slice={s} ({px},{py})"));
                }
            }
            if active {
                assert_eq!(matched, 1, "{tag} slice={s} must hit exactly 1 quadrant");
            }
        }
    };

    let get_rb = |id: u64| -> &[u8] {
        res.readback_buffers
            .iter()
            .find(|(rid, _)| *rid == id)
            .unwrap()
            .1
            .as_slice()
    };

    verify_arr(get_rb(id_rb_full), 0b1111, [0, 0, 0, 255], "vs_full");
    verify_arr(get_rb(id_rb_sparse), 0b0101, sentinel_u8, "vs_sparse");
    verify_arr(get_rb(id_rb_bundle), 0b1111, [0, 0, 0, 255], "vs_bundle");
    if env.supports_multiview_mesh {
        verify_arr(get_rb(id_rb_ms_full), 0b1111, [0, 0, 0, 255], "ms_full");
        verify_arr(get_rb(id_rb_ms_sparse), 0b0101, sentinel_u8, "ms_sparse");
        verify_arr(get_rb(id_rb_ms_bundle), 0b1111, [0, 0, 0, 255], "ms_bundle");
    }
    eprintln!(
        "[entry412 pass] sv_viewid_mv on `{}` (mesh_mv={})",
        env.info.device_name, env.supports_multiview_mesh
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// Test 3: SM 6.x Wave Intrinsics across CS, MS, AS->MS, and DXR lib_6_5
// ============================================================================

#[test]
fn entry412_sm6_wave_intrinsics_cs_ms_as_dxr_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("wave_intrinsics") else {
        return;
    };

    // --- 3A. Compute (cs_6_5) ---
    let cs_hlsl = r#"
RWStructuredBuffer<uint> g_out : register(u0);

[numthreads(32, 1, 1)]
void CS_Wave(uint gtid : SV_GroupThreadID) {
    uint lane = WaveGetLaneIndex();
    uint wsize = WaveGetLaneCount();
    bool eq_const = WaveActiveAllEqual(7u);
    bool eq_lane = WaveActiveAllEqual(lane);
    uint cnt_even = WaveActiveCountBits((lane & 1u) == 0u);
    uint pprod_in = (lane < 6u) ? 2u : 1u;
    uint pprod = WavePrefixProduct(pprod_in);
    uint sum_ones = WaveActiveSum(1u);
    uint sum_lane = WaveActiveSum(lane);
    uint4 bal = WaveActiveBallot((lane & 3u) == 0u);

    uint base = gtid * 8u;
    g_out[base + 0u] = lane;
    g_out[base + 1u] = wsize;
    g_out[base + 2u] = (eq_const ? 1u : 0u) | (eq_lane ? 2u : 0u);
    g_out[base + 3u] = cnt_even;
    g_out[base + 4u] = pprod;
    g_out[base + 5u] = sum_ones;
    g_out[base + 6u] = sum_lane;
    g_out[base + 7u] = bal.x;
}
"#;
    let (cs_spv, cs_bind) = compile_hlsl_stage(
        "entry412_wave_cs.hlsl",
        cs_hlsl,
        "CS_Wave",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let cs_u0 = find_binding(&cs_bind, 4, 0);
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 41230,
        cs_spirv: cs_spv,
        bindings: cs_bind,
    };

    let cs_buf_bytes = 32usize * 8 * 4;
    let id_cs_uav = 41230u64;
    let id_cs_rb = 41231u64;
    let cs_res = env
        .exec
        .execute_batch(
            &[
                buf_spec(id_cs_uav, cs_buf_bytes as u64, false, false),
                buf_spec(id_cs_rb, cs_buf_bytes as u64, false, true),
            ],
            &[],
            &[(id_cs_rb, cs_buf_bytes)],
            &[],
            &[cs_pso],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 41230,
                    bindings: vec![D3d12ExecBoundSlot {
                        spirv_binding: cs_u0.spirv_binding,
                        kind: cs_u0.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: id_cs_uav,
                            offset: 0,
                            size: cs_buf_bytes as u64,
                        },
                    }],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: id_cs_rb,
                    dst_offset: 0,
                    src_id: id_cs_uav,
                    src_offset: 0,
                    num_bytes: cs_buf_bytes as u64,
                },
            ],
            None,
        )
        .expect("CS_Wave batch");
    let cs_words = read_u32_vec(&cs_res.readback_buffers[0].1, 32 * 8);
    let mut cs_wsize = 0u32;
    for t in 0..32usize {
        let base = t * 8;
        let lane = cs_words[base];
        let wsize = cs_words[base + 1];
        cs_wsize = wsize;
        let eq_flags = cs_words[base + 2];
        let cnt_even = cs_words[base + 3];
        let pprod = cs_words[base + 4];
        let sum_ones = cs_words[base + 5];
        let sum_lane = cs_words[base + 6];
        let bal_x = cs_words[base + 7];

        assert!(
            (1..=128).contains(&wsize),
            "cs t={t}: invalid wsize={wsize}"
        );
        let exp_eq = if wsize == 1 { 3u32 } else { 1u32 };
        assert_eq!(eq_flags, exp_eq, "cs t={t}: WaveActiveAllEqual mismatch");
        assert_eq!(cnt_even, wsize.div_ceil(2), "cs t={t}: WaveActiveCountBits");
        let exp_pprod = 1u32 << lane.min(6);
        assert_eq!(pprod, exp_pprod, "cs t={t}: WavePrefixProduct lane={lane}");
        assert_eq!(sum_ones, wsize, "cs t={t}: WaveActiveSum(1)");
        assert_eq!(
            sum_lane,
            wsize * (wsize - 1) / 2,
            "cs t={t}: WaveActiveSum(lane)"
        );
        let mut exp_bal = 0u32;
        for l in 0..wsize.min(32) {
            if (l & 3) == 0 {
                exp_bal |= 1u32 << l;
            }
        }
        assert_eq!(bal_x, exp_bal, "cs t={t}: WaveActiveBallot");
    }
    eprintln!(
        "[entry412 pass] wave cs_6_5 on `{}` (wsize={cs_wsize})",
        env.info.device_name
    );

    // --- 3B & 3C. Mesh (ms_6_5) and Amplification -> Mesh (as_6_5 -> ms_6_5) ---
    if env.supports_mesh {
        let wave_check_fn = r#"
uint CheckWaveIntrinsics() {
    uint lane = WaveGetLaneIndex();
    uint wsize = WaveGetLaneCount();
    uint ok = 0u;
    bool eq_const = WaveActiveAllEqual(7u);
    bool eq_lane = WaveActiveAllEqual(lane);
    if (eq_const && (wsize == 1u ? eq_lane : !eq_lane)) { ok |= 1u; }
    uint cnt_even = WaveActiveCountBits((lane & 1u) == 0u);
    if (cnt_even == ((wsize + 1u) >> 1u)) { ok |= 2u; }
    uint pprod = WavePrefixProduct((lane < 6u) ? 2u : 1u);
    uint exp_pp = 1u << min(lane, 6u);
    if (pprod == exp_pp) { ok |= 4u; }
    uint sum_ones = WaveActiveSum(1u);
    uint sum_lane = WaveActiveSum(lane);
    if (sum_ones == wsize && sum_lane == (wsize * (wsize - 1u) / 2u)) { ok |= 8u; }
    uint4 bal = WaveActiveBallot((lane & 3u) == 0u);
    uint exp_bal = 0u;
    for (uint l = 0u; l < min(wsize, 32u); l++) {
        if ((l & 3u) == 0u) { exp_bal |= (1u << l); }
    }
    if (bal.x == exp_bal) { ok |= 16u; }
    return ok;
}
"#;
        let ms_wave_hlsl = format!(
            r#"
{wave_check_fn}
struct V {{ float4 pos : SV_Position; uint mask : TEXCOORD0; uint wsize : TEXCOORD1; }};
[numthreads(32, 1, 1)]
[outputtopology("triangle")]
void MS_Wave(uint gtid : SV_GroupThreadID, out vertices V v[4], out indices uint3 t[2]) {{
    uint ok = CheckWaveIntrinsics();
    uint wsize = WaveGetLaneCount();
    SetMeshOutputCounts(4, 2);
    if (gtid == 0u) {{
        v[0].pos = float4(-1.0, -1.0, 0.0, 1.0); v[0].mask = ok; v[0].wsize = wsize;
        v[1].pos = float4( 1.0, -1.0, 0.0, 1.0); v[1].mask = ok; v[1].wsize = wsize;
        v[2].pos = float4( 1.0,  1.0, 0.0, 1.0); v[2].mask = ok; v[2].wsize = wsize;
        v[3].pos = float4(-1.0,  1.0, 0.0, 1.0); v[3].mask = ok; v[3].wsize = wsize;
        t[0] = uint3(0, 1, 2);
        t[1] = uint3(0, 2, 3);
    }}
}}
"#
        );
        let ps_wave_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    nointerpolation uint mask : TEXCOORD0;
    nointerpolation uint wsize : TEXCOORD1;
};
float4 PS_Wave(PSIn inp) : SV_Target {
    return float4(float(inp.mask) / 255.0, float(min(inp.wsize, 255u)) / 255.0, 1.0, 1.0);
}
"#;
        let (ms_spv, ms_bind) = compile_hlsl_stage(
            "entry412_wave_ms.hlsl",
            &ms_wave_hlsl,
            "MS_Wave",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let (ps_spv, ps_bind) = compile_hlsl_stage(
            "entry412_wave_ps.hlsl",
            ps_wave_hlsl,
            "PS_Wave",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let pso_ms = make_mesh_pso(
            41231,
            None,
            ms_spv,
            ps_spv.clone(),
            merge_bindings(&[&ms_bind, &ps_bind]),
        );

        let sz = 4u32;
        let pitch = aligned_pitch(sz, 4);
        let id_rt_ms = 41232u64;
        let id_rb_ms = 41233u64;
        let ms_res = env
            .exec
            .execute_batch(
                &[
                    tex2d_spec(id_rt_ms, sz, sz, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
                    buf_spec(id_rb_ms, u64::from(pitch * sz), false, true),
                ],
                &[],
                &[(id_rb_ms, (pitch * sz) as usize)],
                &[pso_ms],
                &[],
                &[
                    D3d12ExecCommand::ClearRtv {
                        resource_id: id_rt_ms,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        color: [0.0, 0.0, 0.0, 0.0],
                        rects: Vec::new(),
                    },
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(id_rt_ms, 0)],
                        dsv: None,
                    },
                    D3d12ExecCommand::DispatchMesh {
                        pso_id: 41231,
                        bindings: Vec::new(),
                        x: 1,
                        y: 1,
                        z: 1,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: id_rb_ms,
                        dst_offset: 0,
                        row_pitch: pitch,
                        width: sz,
                        height: sz,
                        src_tex_id: id_rt_ms,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .expect("MS_Wave batch");
        let ms_px = read_rgba8(&ms_res.readback_buffers[0].1, pitch as usize, 1, 1);
        assert_eq!(
            ms_px[0], 31,
            "ms_6_5 wave check mask must be 0b11111: {ms_px:?}"
        );
        assert!(ms_px[1] >= 1, "ms_6_5 wave size must be >= 1: {ms_px:?}");
        assert_eq!(ms_px[2], 255);
        assert_eq!(ms_px[3], 255);
        eprintln!(
            "[entry412 pass] wave ms_6_5 on `{}`: px={ms_px:?}",
            env.info.device_name
        );

        if env.supports_task {
            let as_wave_hlsl = format!(
                r#"
{wave_check_fn}
struct Payload {{ uint ok; uint wsize; }};
groupshared Payload s_p;
[numthreads(32, 1, 1)]
void AS_Wave(uint gtid : SV_GroupThreadID) {{
    uint ok = CheckWaveIntrinsics();
    uint wsize = WaveGetLaneCount();
    if (gtid == 0u) {{
        s_p.ok = ok;
        s_p.wsize = wsize;
    }}
    GroupMemoryBarrierWithGroupSync();
    DispatchMesh(1u, 1u, 1u, s_p);
}}
"#
            );
            let ms_from_as_hlsl = r#"
struct Payload { uint ok; uint wsize; };
struct V { float4 pos : SV_Position; uint mask : TEXCOORD0; uint wsize : TEXCOORD1; };
[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void MS_FromAS(
    uint gtid : SV_GroupThreadID,
    in payload Payload p,
    out vertices V v[4],
    out indices uint3 t[2]
) {
    SetMeshOutputCounts(4, 2);
    if (gtid == 0u) {
        v[0].pos = float4(-1.0, -1.0, 0.0, 1.0); v[0].mask = p.ok; v[0].wsize = p.wsize;
        v[1].pos = float4( 1.0, -1.0, 0.0, 1.0); v[1].mask = p.ok; v[1].wsize = p.wsize;
        v[2].pos = float4( 1.0,  1.0, 0.0, 1.0); v[2].mask = p.ok; v[2].wsize = p.wsize;
        v[3].pos = float4(-1.0,  1.0, 0.0, 1.0); v[3].mask = p.ok; v[3].wsize = p.wsize;
        t[0] = uint3(0, 1, 2);
        t[1] = uint3(0, 2, 3);
    }
}
"#;
            let (as_spv, as_bind) = compile_hlsl_stage(
                "entry412_wave_as.hlsl",
                &as_wave_hlsl,
                "AS_Wave",
                "as_6_5",
                ShaderStage::Amplification,
                AS_SPIRV_BINDING_OFFSET,
            );
            let (ms2_spv, ms2_bind) = compile_hlsl_stage(
                "entry412_wave_ms_from_as.hlsl",
                ms_from_as_hlsl,
                "MS_FromAS",
                "ms_6_5",
                ShaderStage::Mesh,
                0,
            );
            let pso_as = make_mesh_pso(
                41234,
                Some(as_spv),
                ms2_spv,
                ps_spv,
                merge_bindings(&[&as_bind, &ms2_bind, &ps_bind]),
            );

            let id_rt_as = 41234u64;
            let id_rb_as = 41235u64;
            let as_res = env
                .exec
                .execute_batch(
                    &[
                        tex2d_spec(id_rt_as, sz, sz, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
                        buf_spec(id_rb_as, u64::from(pitch * sz), false, true),
                    ],
                    &[],
                    &[(id_rb_as, (pitch * sz) as usize)],
                    &[pso_as],
                    &[],
                    &[
                        D3d12ExecCommand::ClearRtv {
                            resource_id: id_rt_as,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            color: [0.0, 0.0, 0.0, 0.0],
                            rects: Vec::new(),
                        },
                        D3d12ExecCommand::SetRenderTargets {
                            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt_as, 0)],
                            dsv: None,
                        },
                        D3d12ExecCommand::DispatchMesh {
                            pso_id: 41234,
                            bindings: Vec::new(),
                            x: 1,
                            y: 1,
                            z: 1,
                        },
                        D3d12ExecCommand::CopyTextureToBuffer {
                            dst_buf_id: id_rb_as,
                            dst_offset: 0,
                            row_pitch: pitch,
                            width: sz,
                            height: sz,
                            src_tex_id: id_rt_as,
                            src_mip: 0,
                            src_array_slice: 0,
                        },
                    ],
                    None,
                )
                .expect("AS_Wave -> MS_FromAS batch");
            let as_px = read_rgba8(&as_res.readback_buffers[0].1, pitch as usize, 1, 1);
            assert_eq!(
                as_px[0], 31,
                "as_6_5->ms_6_5 wave check mask must be 0b11111: {as_px:?}"
            );
            assert!(as_px[1] >= 1, "as_6_5 wave size must be >= 1: {as_px:?}");
            eprintln!(
                "[entry412 pass] wave as_6_5->ms_6_5 on `{}`: px={as_px:?}",
                env.info.device_name
            );
        }
    }

    // --- 3D. DXR lib_6_5 ---
    if env.info.capabilities.ray_tracing_pipeline {
        let rt_hlsl = r#"
RaytracingAccelerationStructure g_scene : register(t0);
RWTexture2D<float4> g_output : register(u0);

struct RayPayload { float hit; };

[shader("raygeneration")]
void RayGenWave() {
    uint3 idx = DispatchRaysIndex();
    bool eq_const = WaveActiveAllEqual(42u);
    uint4 bal_all = WaveActiveBallot(true);
    uint active_cnt = WaveActiveCountBits(true);
    uint sum_ones = WaveActiveSum(1u);
    uint pcnt = WavePrefixCountBits(true);
    uint pprod = WavePrefixProduct((pcnt < 6u) ? 2u : 1u);
    uint exp_pp = 1u << min(pcnt, 6u);
    uint bal_bits = countbits(bal_all.x) + countbits(bal_all.y) + countbits(bal_all.z) + countbits(bal_all.w);

    uint ok = 0u;
    if (eq_const) { ok |= 1u; }
    if (active_cnt == bal_bits && active_cnt >= 1u) { ok |= 2u; }
    if (sum_ones == active_cnt) { ok |= 4u; }
    if (pprod == exp_pp) { ok |= 8u; }

    RayDesc ray;
    ray.Origin = float3(0.25, 0.25, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.01;
    ray.TMax = 5.0;
    RayPayload p;
    p.hit = 0.0;
    TraceRay(g_scene, RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0u, 1u, 0u, ray, p);
    if (p.hit > 0.5) { ok |= 16u; }

    g_output[idx.xy] = float4(float(ok), float(active_cnt), float(sum_ones), float(pprod));
}

[shader("closesthit")]
void ClosestHitWave(inout RayPayload p, in BuiltInTriangleIntersectionAttributes attr) {
    p.hit = 1.0;
}

[shader("miss")]
void MissWave(inout RayPayload p) {
    p.hit = 0.0;
}
"#;
        let (rg_spv, rg_bind) = compile_hlsl_stage(
            "entry412_wave_dxr.hlsl",
            rt_hlsl,
            "RayGenWave",
            "lib_6_5",
            ShaderStage::RayGeneration,
            0,
        );
        let (ch_spv, ch_bind) = compile_hlsl_stage(
            "entry412_wave_dxr.hlsl",
            rt_hlsl,
            "ClosestHitWave",
            "lib_6_5",
            ShaderStage::ClosestHit,
            0,
        );
        let (ms_spv, ms_bind) = compile_hlsl_stage(
            "entry412_wave_dxr.hlsl",
            rt_hlsl,
            "MissWave",
            "lib_6_5",
            ShaderStage::Miss,
            0,
        );
        let pso_spec = D3d12ExecRtPsoSpec {
            id: 41240,
            shaders: vec![
                D3d12ExecRtShaderSpec {
                    export_name: "RayGenWave".to_owned(),
                    stage: D3d12ExecRtShaderStage::RayGeneration,
                    spirv: rg_spv,
                    bindings: rg_bind.clone(),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "MissWave".to_owned(),
                    stage: D3d12ExecRtShaderStage::Miss,
                    spirv: ms_spv,
                    bindings: ms_bind,
                },
                D3d12ExecRtShaderSpec {
                    export_name: "ClosestHitWave".to_owned(),
                    stage: D3d12ExecRtShaderStage::ClosestHit,
                    spirv: ch_spv,
                    bindings: ch_bind,
                },
            ],
            hit_groups: vec![D3d12ExecRtHitGroupSpec {
                name: "TriHit".to_owned(),
                group_type: 0,
                closest_hit_export: Some("ClosestHitWave".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            }],
            max_recursion_depth: 1,
        };
        let handles = env
            .exec
            .ensure_rt_pso(&pso_spec)
            .expect("ensure_rt_pso wave");
        let align = SbtAlignment::from_adapter_props(
            env.info.rt_shader_group_handle_size,
            env.info.rt_shader_group_handle_alignment,
            env.info.rt_shader_group_base_alignment,
        );
        let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
            align,
            SbtRecord::handle_only(&handles["RayGenWave"]),
            &[SbtRecord::handle_only(&handles["MissWave"])],
            &[SbtRecord::handle_only(&handles["TriHit"])],
            &[],
        )
        .expect("pack SBT");

        let vb_bytes = f32s_to_bytes(&[0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
        let tri_spec = [D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: 41241,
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

        let mut inst_bytes = [0u8; 64];
        inst_bytes[0..4].copy_from_slice(&1.0f32.to_le_bytes());
        inst_bytes[20..24].copy_from_slice(&1.0f32.to_le_bytes());
        inst_bytes[40..44].copy_from_slice(&1.0f32.to_le_bytes());
        inst_bytes[48..52].copy_from_slice(&(0xFFu32 << 24).to_le_bytes());
        inst_bytes[52..56].copy_from_slice(&(0x01u32 << 24).to_le_bytes());

        let w = 8u32;
        let h = 1u32;
        let pitch = 256u32;
        let vb_id = 41241u64;
        let inst_id = 41242u64;
        let sbt_id = 41243u64;
        let blas_id = 41244u64;
        let tlas_id = 41245u64;
        let scratch_id = 41246u64;
        let out_id = 41247u64;
        let rb_id = 41248u64;

        let t0_b = find_binding(&rg_bind, 11, 0);
        let u0_b = find_binding(&rg_bind, 10, 0);
        let rt_res = env
            .exec
            .execute_batch(
                &[
                    buf_spec(vb_id, 256, true, false),
                    buf_spec(inst_id, 256, true, false),
                    buf_spec(sbt_id, sbt_layout.total_bytes.max(256), true, false),
                    buf_spec(
                        blas_id,
                        blas_info.result_data_max_size_bytes.max(4096),
                        false,
                        false,
                    ),
                    buf_spec(
                        tlas_id,
                        tlas_info.result_data_max_size_bytes.max(4096),
                        false,
                        false,
                    ),
                    buf_spec(
                        scratch_id,
                        blas_info
                            .scratch_data_size_bytes
                            .max(tlas_info.scratch_data_size_bytes)
                            .max(65536),
                        false,
                        false,
                    ),
                    D3d12ExecResourceSpec {
                        id: out_id,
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
                    buf_spec(rb_id, u64::from(pitch * h), false, true),
                ],
                &[
                    (vb_id, vb_bytes.as_slice()),
                    (inst_id, inst_bytes.as_slice()),
                    (sbt_id, sbt_bytes.as_slice()),
                ],
                &[(rb_id, (pitch * h) as usize)],
                &[],
                &[],
                &[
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
                        bindings: vec![
                            D3d12ExecBoundSlot {
                                spirv_binding: t0_b.spirv_binding,
                                kind: t0_b.kind,
                                stages: SHADER_STAGE_ALL_RT_KHR,
                                payload: D3d12ExecResolvedBinding::AccelerationStructure {
                                    resource_id: tlas_id,
                                    offset: 0,
                                },
                            },
                            D3d12ExecBoundSlot {
                                spirv_binding: u0_b.spirv_binding,
                                kind: u0_b.kind,
                                stages: SHADER_STAGE_ALL_RT_KHR,
                                payload: D3d12ExecResolvedBinding::StorageImage {
                                    resource_id: out_id,
                                    mip_slice: 0,
                                    first_array_slice: 0,
                                    array_size: 1,
                                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                                },
                            },
                        ],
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
                        row_pitch: pitch,
                        width: w,
                        height: h,
                        src_tex_id: out_id,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .expect("DXR lib_6_5 wave batch");
        let rb = &rt_res.readback_buffers[0].1;
        for x in 0..w {
            let px = read_rgba32f(rb, pitch as usize, x, 0);
            assert_eq!(
                px[0] as u32, 31,
                "dxr lib_6_5 x={x}: ok mask must be 31: {px:?}"
            );
            assert!(
                px[1] >= 1.0 && px[1] == px[2],
                "dxr lib_6_5 x={x}: active_cnt != sum_ones: {px:?}"
            );
        }
        eprintln!(
            "[entry412 pass] wave lib_6_5 DXR on `{}`: px0={:?}",
            env.info.device_name,
            read_rgba32f(rb, pitch as usize, 0, 0)
        );
    }
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}

// ============================================================================
// Test 4: Per-subresource partial EnhancedBarriers ping-pong (4-mip x 2-slice)
// ============================================================================

#[test]
fn entry412_per_subresource_enhanced_barriers_ping_pong_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("subres_barriers") else {
        return;
    };

    let write_hlsl = r#"
cbuffer Params : register(b0) { float4 u_color; };
RWTexture2DArray<float4> g_dst : register(u0);

[numthreads(8, 8, 1)]
void CS_Write(uint3 tid : SV_DispatchThreadID) {
    uint w, h, layers;
    g_dst.GetDimensions(w, h, layers);
    if (tid.x < w && tid.y < h) {
        g_dst[uint3(tid.xy, 0u)] = u_color;
    }
}
"#;
    let add_hlsl = r#"
Texture2DArray<float4> g_src : register(t0);
RWTexture2DArray<float4> g_dst : register(u0);

[numthreads(8, 8, 1)]
void CS_Add(uint3 tid : SV_DispatchThreadID) {
    uint w, h, layers;
    g_dst.GetDimensions(w, h, layers);
    if (tid.x < w && tid.y < h) {
        float4 s = g_src.Load(int4(0, 0, 0, 0));
        g_dst[uint3(tid.xy, 0u)] = float4(s.r + (16.0 / 255.0), s.g + (16.0 / 255.0), s.b + (16.0 / 255.0), 1.0);
    }
}
"#;
    let (w_spv, w_bind) = compile_hlsl_stage(
        "entry412_subres_write.hlsl",
        write_hlsl,
        "CS_Write",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let (a_spv, a_bind) = compile_hlsl_stage(
        "entry412_subres_add.hlsl",
        add_hlsl,
        "CS_Add",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let w_b0 = find_binding(&w_bind, 0, 0);
    let w_u0 = find_binding(&w_bind, 10, 0);
    let a_t0 = find_binding(&a_bind, 1, 0);
    let a_u0 = find_binding(&a_bind, 10, 0);

    let cmp_psos = [
        D3d12ExecComputePsoSpec {
            id: 41250,
            cs_spirv: w_spv,
            bindings: w_bind,
        },
        D3d12ExecComputePsoSpec {
            id: 41251,
            cs_spirv: a_spv,
            bindings: a_bind,
        },
    ];

    let mips = 4u32;
    let layers = 2u32;
    let base_sz = 16u32;
    let mip_dim = |m: u32| (base_sz >> m).max(1);
    let pitch = 256u32;

    let id_tex = 41250u64;
    let id_cb = 41251u64;
    let id_up_init = 41252u64;
    let id_up_s1m2 = 41253u64;
    let id_rb1 = 41254u64;
    let id_rb2 = 41255u64;

    let marker = |m: u32, s: u32| -> [u8; 4] { [10 + m as u8 * 20, 30 + s as u8 * 80, 90, 255] };
    let fill_mip_bytes = |m: u32, rgba: [u8; 4]| -> Vec<u8> {
        let d = mip_dim(m) as usize;
        let mut out = vec![0u8; pitch as usize * d];
        for y in 0..d {
            for x in 0..d {
                let off = y * pitch as usize + x * 4;
                out[off..off + 4].copy_from_slice(&rgba);
            }
        }
        out
    };

    let mut init_bytes = Vec::new();
    let mut init_offsets = [[0u64; 4]; 2];
    for s in 0..layers {
        for m in 0..mips {
            init_offsets[s as usize][m as usize] = init_bytes.len() as u64;
            init_bytes.extend_from_slice(&fill_mip_bytes(m, marker(m, s)));
        }
    }
    let s1m2_bytes = fill_mip_bytes(2, [0x00, 0xCC, 0x77, 0xFF]);
    let uav_m0_color = [0x11u8, 0x22, 0x33, 0xFF];
    let cb_bytes = f32s_to_bytes(&[
        f32::from(uav_m0_color[0]) / 255.0,
        f32::from(uav_m0_color[1]) / 255.0,
        f32::from(uav_m0_color[2]) / 255.0,
        1.0,
    ]);
    let rb_total = init_bytes.len();

    #[allow(clippy::too_many_arguments)]
    let eb_tex =
        |m: u32, mc: u32, s: u32, sc: u32, sb: u32, sa: u32, ab: u32, aa: u32, lb: u32, la: u32| {
            D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                sync_before: sb,
                sync_after: sa,
                access_before: ab,
                access_after: aa,
                layout_before: lb,
                layout_after: la,
                resource_id: id_tex,
                subresources: [m, mc, s, sc, 0, 1],
                flags: 0,
            })
        };

    let mut cmds = Vec::new();
    for s in 0..layers {
        for m in 0..mips {
            let d = mip_dim(m);
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: id_tex,
                dst_mip: m,
                dst_array_slice: s,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: id_up_init,
                src_offset: init_offsets[s as usize][m as usize],
                row_pitch: pitch,
                width: d,
                height: d,
                depth: 1,
            });
        }
    }

    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        eb_tex(
            0,
            1,
            0,
            1,
            D3D12_BARRIER_SYNC_COPY.0,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
            D3D12_BARRIER_ACCESS_COPY_DEST.0,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
            D3D12_BARRIER_LAYOUT_COPY_DEST.0,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
        ),
        eb_tex(
            1,
            1,
            0,
            1,
            D3D12_BARRIER_SYNC_COPY.0,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
            D3D12_BARRIER_ACCESS_COPY_DEST.0,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
            D3D12_BARRIER_LAYOUT_COPY_DEST.0,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
        ),
        eb_tex(
            0,
            1,
            1,
            1,
            D3D12_BARRIER_SYNC_COPY.0,
            D3D12_BARRIER_SYNC_RENDER_TARGET.0,
            D3D12_BARRIER_ACCESS_COPY_DEST.0,
            D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
            D3D12_BARRIER_LAYOUT_COPY_DEST.0,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET.0,
        ),
    ]));

    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 41250,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: w_b0.spirv_binding,
                kind: w_b0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: id_cb,
                    offset: 0,
                    size: 16,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: w_u0.spirv_binding,
                kind: w_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: id_tex,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                },
            },
        ],
        x: 2,
        y: 2,
        z: 1,
    });

    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![eb_tex(
        0,
        1,
        0,
        1,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
    )]));

    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 41251,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: a_t0.spirv_binding,
                kind: a_t0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: id_tex,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 1,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: a_u0.spirv_binding,
                kind: a_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: id_tex,
                    mip_slice: 1,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                },
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: id_tex,
        mip_slice: 0,
        first_array_slice: 1,
        array_size: 1,
        color: [170.0 / 255.0, 85.0 / 255.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: id_tex,
        dst_mip: 2,
        dst_array_slice: 1,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        src_buf_id: id_up_s1m2,
        src_offset: 0,
        row_pitch: pitch,
        width: mip_dim(2),
        height: mip_dim(2),
        depth: 1,
    });

    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![
        eb_tex(
            0,
            1,
            0,
            1,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
            D3D12_BARRIER_SYNC_COPY.0,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
            D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
            D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
        ),
        eb_tex(
            1,
            1,
            0,
            1,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
            D3D12_BARRIER_SYNC_COPY.0,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
            D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
            D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
        ),
        eb_tex(
            0,
            1,
            1,
            1,
            D3D12_BARRIER_SYNC_RENDER_TARGET.0,
            D3D12_BARRIER_SYNC_COPY.0,
            D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
            D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET.0,
            D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
        ),
        eb_tex(
            2,
            1,
            1,
            1,
            D3D12_BARRIER_SYNC_COPY.0,
            D3D12_BARRIER_SYNC_COPY.0,
            D3D12_BARRIER_ACCESS_COPY_DEST.0,
            D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
            D3D12_BARRIER_LAYOUT_COPY_DEST.0,
            D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
        ),
    ]));
    for s in 0..layers {
        for m in 0..mips {
            let d = mip_dim(m);
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb1,
                dst_offset: init_offsets[s as usize][m as usize],
                row_pitch: pitch,
                width: d,
                height: d,
                src_tex_id: id_tex,
                src_mip: m,
                src_array_slice: s,
            });
        }
    }

    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![eb_tex(
        0,
        1,
        0,
        1,
        D3D12_BARRIER_SYNC_COPY.0,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
        D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
    )]));
    cmds.push(D3d12ExecCommand::EnhancedBarriers(vec![eb_tex(
        u32::MAX,
        0,
        0,
        0,
        D3D12_BARRIER_SYNC_COPY.0 | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
        D3D12_BARRIER_SYNC_COPY.0,
        D3D12_BARRIER_ACCESS_COPY_SOURCE.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
        D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
    )]));
    for s in 0..layers {
        for m in 0..mips {
            let d = mip_dim(m);
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: id_rb2,
                dst_offset: init_offsets[s as usize][m as usize],
                row_pitch: pitch,
                width: d,
                height: d,
                src_tex_id: id_tex,
                src_mip: m,
                src_array_slice: s,
            });
        }
    }

    let res = env
        .exec
        .execute_batch(
            &[
                tex2d_spec(
                    id_tex,
                    base_sz,
                    base_sz,
                    mips,
                    layers,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    true,
                ),
                buf_spec(id_cb, 256, true, false),
                buf_spec(id_up_init, init_bytes.len() as u64, true, false),
                buf_spec(id_up_s1m2, s1m2_bytes.len() as u64, true, false),
                buf_spec(id_rb1, rb_total as u64, false, true),
                buf_spec(id_rb2, rb_total as u64, false, true),
            ],
            &[
                (id_cb, cb_bytes.as_slice()),
                (id_up_init, init_bytes.as_slice()),
                (id_up_s1m2, s1m2_bytes.as_slice()),
            ],
            &[(id_rb1, rb_total), (id_rb2, rb_total)],
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("entry412 per-subresource EnhancedBarriers batch");

    let expected = |m: u32, s: u32| -> [u8; 4] {
        match (s, m) {
            (0, 0) => [0x11, 0x22, 0x33, 0xFF],
            (0, 1) => [0x21, 0x32, 0x43, 0xFF],
            (1, 0) => [0xAA, 0x55, 0x00, 0xFF],
            (1, 2) => [0x00, 0xCC, 0x77, 0xFF],
            _ => marker(m, s),
        }
    };
    for (round_idx, rb_id) in [id_rb1, id_rb2].iter().enumerate() {
        let rb = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| id == rb_id)
            .unwrap()
            .1;
        for s in 0..layers {
            for m in 0..mips {
                let d = mip_dim(m);
                let exp = expected(m, s);
                let base = init_offsets[s as usize][m as usize] as usize;
                for y in 0..d {
                    for x in 0..d {
                        let px = read_rgba8(&rb[base..], pitch as usize, x, y);
                        assert_eq!(
                            px, exp,
                            "round={round_idx} slice={s} mip={m} ({x},{y}): got {px:?} expected {exp:?}"
                        );
                    }
                }
            }
        }
    }
    eprintln!(
        "[entry412 pass] subres_barriers (4 mips x 2 slices x 2 rounds bit-exact) on `{}`",
        env.info.device_name
    );
    let _ = std::fs::remove_dir_all(&env.cache_dir);
}
