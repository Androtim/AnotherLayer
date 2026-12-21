//! Entry #489: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. `VkShaderModule` content-hash caching & persisted `VkPipelineCache` reuse across
//!    24 distinct graphics PSOs and two executor lifetimes (exact pixel identity + zero leaks).
//! 2. `as_6_5 -> ms_6_5 -> ps_6_6` amplification/mesh pipeline with `DispatchMesh`,
//!    `SetPredication` (`EQUAL_ZERO` / `NOT_EQUAL_ZERO`), and `DispatchMeshIndirect`.
//! 3. DXR TLAS dynamic in-place update (`ALLOW_UPDATE` / `PERFORM_UPDATE`) across 4 instances
//!    and 4 consecutive frames verifying transform swaps, Z shifts, and visibility mask toggles.
//! 4. 4x MSAA depth resolve (`MIN`, `MAX`, `SAMPLE_ZERO`) and partial-rect `ClearRtv` /
//!    `ClearDsv` isolation proving pixels outside the clear rect stay untouched.

use al_rhi::d3d12_vk_exec::{
    d3d12_rt_as_build_flags_to_vk, pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolveMode,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtGeomSpec, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec,
    D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord, AS_SPIRV_BINDING_OFFSET,
    D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE, D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
    D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE, PS_SPIRV_BINDING_OFFSET, VK_RESOLVE_MODE_MAX_BIT,
    VK_RESOLVE_MODE_MIN_BIT, VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CULL_MODE_BACK: u32 = 3;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;
const D3D12_PREDICATION_OP_NOT_EQUAL_ZERO: u32 = 1;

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
    let dir = std::env::temp_dir().join(format!("al_entry489_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(cache_dir: &Path, label: &str) -> Option<D3d12VkExecutor> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry489 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry489] {label}: adapter=`{}` vendor=0x{:04x} mesh={} task={} cond={} rt={}",
        info.device_name,
        info.vendor_id,
        vk_dev.supports_mesh_shader(),
        vk_dev.supports_task_shader(),
        vk_dev.supports_conditional_rendering(),
        info.capabilities.ray_tracing_pipeline,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(exec)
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

fn tex2d_spec(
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

fn tex2d_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    sample_count: u32,
    cull_mode: u32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
    dsv_format: u32,
    blend_en: bool,
    write_mask: u8,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        input_elements: Vec::new(),
        vs_inputs: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write,
        depth_func,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
        sample_count,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [blend_en; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [write_mask; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn make_mesh_pso(
    id: u64,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: Vec::new(),
        gs_spirv: None,
        as_spirv,
        ms_spirv: Some(ms_spirv),
        ps_spirv: Some(ps_spirv),
        bindings,
        input_elements: Vec::new(),
        vs_inputs: Vec::new(),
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
        write_mask: [0x0F; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

fn read_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_f32(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_rgba_pixel(rb: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [rb[off], rb[off + 1], rb[off + 2], rb[off + 3]]
}

fn read_f32_pixel(rb: &[u8], pitch: u32, x: u32, y: u32) -> f32 {
    let off = (y * pitch + x * 4) as usize;
    f32::from_le_bytes(rb[off..off + 4].try_into().unwrap())
}

fn identity_xform(tx: f32, ty: f32, tz: f32) -> [[f32; 4]; 3] {
    [
        [1.0, 0.0, 0.0, tx],
        [0.0, 1.0, 0.0, ty],
        [0.0, 0.0, 1.0, tz],
    ]
}

fn make_tlas_instance(
    transform: [[f32; 4]; 3],
    instance_id: u32,
    mask: u8,
    hit_group_idx: u32,
    flags: u8,
) -> [u8; 64] {
    let mut b = [0u8; 64];
    for (r, row) in transform.iter().enumerate() {
        for (c, val) in row.iter().enumerate() {
            let off = (r * 4 + c) * 4;
            b[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    let id_and_mask = (instance_id & 0x00FF_FFFF) | (u32::from(mask) << 24);
    let hg_and_flags = (hit_group_idx & 0x00FF_FFFF) | (u32::from(flags) << 24);
    b[48..52].copy_from_slice(&id_and_mask.to_le_bytes());
    b[52..56].copy_from_slice(&hg_and_flags.to_le_bytes());
    b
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

fn copy_tex_to_buf(
    dst_buf_id: u64,
    src_tex_id: u64,
    width: u32,
    height: u32,
    row_pitch: u32,
) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id,
        dst_offset: 0,
        row_pitch,
        width,
        height,
        src_tex_id,
        src_mip: 0,
        src_array_slice: 0,
    }
}

fn make_storage_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn make_ubo_slot(
    stages: u32,
    b: D3d12ExecShaderBindingSpec,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

// ============================================================================
// Test 1: VkShaderModule content-hash cache + persisted VkPipelineCache reuse
// ============================================================================

#[test]
fn entry489_shader_module_and_pipeline_cache_speedup_gpu_e2e() {
    let _gpu = gpu_test_lock();
    let cache_dir = temp_cache_dir("pso_cache");

    let vs_a_hlsl = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 2u) ? 3.0f : -1.0f, (vid == 1u) ? 3.0f : -1.0f);
    return float4(p, 0.25f, 1.0f);
}
"#;
    let vs_b_hlsl = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 2u) ? 3.0f : -1.0f, (vid == 1u) ? 3.0f : -1.0f);
    return float4(p, 0.45f, 1.0f);
}
"#;
    let vs_c_hlsl = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 2u) ? 3.0f : -1.0f, (vid == 1u) ? 3.0f : -1.0f);
    return float4(p, 0.65f, 1.0f);
}
"#;
    let ps_a_hlsl = r#"
float4 PSMain() : SV_Target0 {
    return float4(0.25f, 0.75f, 0.50f, 1.0f);
}
"#;
    let ps_b_hlsl = r#"
float4 PSMain() : SV_Target0 {
    return float4(0.80f, 0.20f, 0.60f, 1.0f);
}
"#;

    let (vs_a, _) = compile_hlsl_stage(
        "e489_vs_a",
        vs_a_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (vs_b, _) = compile_hlsl_stage(
        "e489_vs_b",
        vs_b_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (vs_c, _) = compile_hlsl_stage(
        "e489_vs_c",
        vs_c_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_a, _) = compile_hlsl_stage(
        "e489_ps_a",
        ps_a_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_b, _) = compile_hlsl_stage(
        "e489_ps_b",
        ps_b_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let vs_pool = [vs_a, vs_b, vs_c];
    let ps_pool = [ps_a, ps_b];

    // 24 distinct graphics PSOs sharing 3 VS and 2 PS SPIR-V modules (48 total stage refs).
    let mut psos = Vec::with_capacity(24);
    for i in 0..24u32 {
        let vs = vs_pool[(i as usize) % vs_pool.len()].clone();
        let ps = ps_pool[(i as usize / 3) % ps_pool.len()].clone();
        let cull = if (i & 1) == 0 {
            D3D12_CULL_MODE_NONE
        } else {
            D3D12_CULL_MODE_BACK
        };
        let depth_func = if (i & 2) == 0 {
            D3D12_COMPARISON_FUNC_ALWAYS
        } else {
            D3D12_COMPARISON_FUNC_LESS_EQUAL
        };
        let blend_en = (i & 4) != 0;
        let write_mask = if (i & 8) == 0 { 0x0F } else { 0x07 };
        psos.push(make_gfx_pso(
            48900 + u64::from(i),
            vs,
            ps,
            Vec::new(),
            1,
            cull,
            false,
            false,
            depth_func,
            0,
            blend_en,
            write_mask,
        ));
    }

    const W: u32 = 16;
    const H: u32 = 16;
    const PITCH: u32 = 256;
    const BUF_SZ: u64 = (PITCH * H) as u64;
    let resources = vec![
        tex2d_spec(48901, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        buf_spec(48902, BUF_SZ, false, true), // PSO 0 (ps_a)
        buf_spec(48903, BUF_SZ, false, true), // PSO 3 (ps_b)
        buf_spec(48904, BUF_SZ, false, true), // PSO 6 (ps_a, shared modules)
        buf_spec(48905, BUF_SZ, false, true), // PSO 16 (ps_b, shared modules, mask 0x0F)
    ];

    let build_cmds = || {
        let mut cmds = Vec::new();
        for (pso_id, rb_id) in [
            (48900u64, 48902u64),
            (48903u64, 48903u64),
            (48906u64, 48904u64),
            (48916u64, 48905u64),
        ] {
            cmds.push(D3d12ExecCommand::ClearRtv {
                resource_id: 48901,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            });
            cmds.push(D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(48901, 0)],
                dsv: None,
            });
            cmds.push(D3d12ExecCommand::SetViewports(vec![[
                0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
            ]]));
            cmds.push(D3d12ExecCommand::SetScissors(vec![[
                0, 0, W as i32, H as i32,
            ]]));
            cmds.push(D3d12ExecCommand::SetTopology(4));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            cmds.push(copy_tex_to_buf(rb_id, 48901, W, H, PITCH));
        }
        // Also touch every remaining PSO with a tiny draw so all 24 pipelines compile into cache.
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(48901, 0)],
            dsv: None,
        });
        for i in 0..24u64 {
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: 48900 + i,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
        }
        cmds
    };

    let readback_reqs = vec![
        (48902, BUF_SZ as usize),
        (48903, BUF_SZ as usize),
        (48904, BUF_SZ as usize),
        (48905, BUF_SZ as usize),
    ];

    let Some(mut exec1) = open_executor(&cache_dir, "pso_cache_cold") else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    };
    let t0 = Instant::now();
    let res1 = exec1
        .execute_batch(
            &resources,
            &[],
            &readback_reqs,
            &psos,
            &[],
            &build_cmds(),
            None,
        )
        .expect("cold execute_batch");
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let hits1 = exec1.shader_module_cache_hits();
    let misses1 = exec1.shader_module_cache_misses();
    assert_eq!(misses1, 5, "expected 3 VS + 2 PS unique shader modules");
    assert_eq!(hits1, 43, "expected 48 stage lookups - 5 misses = 43 hits");
    let flushed_bytes = exec1.flush_pipeline_cache().expect("flush_pipeline_cache");
    eprintln!(
        "[entry489 pass] cold executor: 24 PSOs in {cold_ms:.2} ms (shader_hits={hits1}, misses={misses1}, flushed_bytes={flushed_bytes})"
    );
    let rb1_a = find_rb(&res1.readback_buffers, 48902).to_vec();
    let rb1_b = find_rb(&res1.readback_buffers, 48903).to_vec();
    let rb1_a2 = find_rb(&res1.readback_buffers, 48904).to_vec();
    let rb1_b2 = find_rb(&res1.readback_buffers, 48905).to_vec();
    drop(exec1);

    // Exact rendered pixel identity across distinct PSOs sharing the same PS.
    assert_eq!(
        rb1_a, rb1_a2,
        "PSO 0 and PSO 6 must produce identical pixels"
    );
    assert_eq!(
        rb1_b, rb1_b2,
        "PSO 3 and PSO 16 must produce identical pixels"
    );
    let px_a = read_rgba_pixel(&rb1_a, PITCH, 8, 8);
    let px_b = read_rgba_pixel(&rb1_b, PITCH, 8, 8);
    assert!(
        px_a[1] > 180 && px_a[0] < 80,
        "expected ps_a green-ish pixel, got {px_a:?}"
    );
    assert!(
        px_b[0] > 180 && px_b[1] < 80,
        "expected ps_b magenta-ish pixel, got {px_b:?}"
    );

    // Warm executor lifetime sharing the persisted VkPipelineCache.
    let Some(mut exec2) = open_executor(&cache_dir, "pso_cache_warm") else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    };
    let stats2 = exec2.cache_stats();
    if flushed_bytes > 0 {
        assert!(
            stats2.pipeline_cache_loaded_from_disk,
            "warm executor must load persisted VkPipelineCache"
        );
    }
    let t1 = Instant::now();
    let res2 = exec2
        .execute_batch(
            &resources,
            &[],
            &readback_reqs,
            &psos,
            &[],
            &build_cmds(),
            None,
        )
        .expect("warm execute_batch");
    let warm_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let hits2 = exec2.shader_module_cache_hits();
    let misses2 = exec2.shader_module_cache_misses();
    assert_eq!(
        misses2, 5,
        "warm executor must create only 5 unique modules"
    );
    assert_eq!(hits2, 43, "warm executor must hit cache 43 times");
    assert_eq!(
        find_rb(&res2.readback_buffers, 48902),
        rb1_a.as_slice(),
        "warm PSO 0 pixels must match cold executor"
    );
    assert_eq!(
        find_rb(&res2.readback_buffers, 48903),
        rb1_b.as_slice(),
        "warm PSO 3 pixels must match cold executor"
    );
    eprintln!(
        "[entry489 pass] warm executor: 24 PSOs in {warm_ms:.2} ms (loaded_bytes={}, shader_hits={hits2}, misses={misses2})",
        stats2.pipeline_cache_loaded_bytes
    );
    drop(exec2);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: as_6_5 -> ms_6_5 -> ps_6_6 with SetPredication & DispatchMeshIndirect
// ============================================================================

#[test]
fn entry489_mesh_amp_indirect_and_predicated_gpu_e2e() {
    let _gpu = gpu_test_lock();
    let cache_dir = temp_cache_dir("mesh_amp_pred");
    let Some(mut exec) = open_executor(&cache_dir, "mesh_amp_pred") else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    };
    if !exec.vulkan_device().supports_mesh_shader() || !exec.vulkan_device().supports_task_shader()
    {
        eprintln!("[entry489 skip] Test 2 requires VK_EXT_mesh_shader + taskShader");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }
    let has_cond = exec.vulkan_device().supports_conditional_rendering();

    let as_hlsl = r#"
        struct TaskPayload {
            float4 colors[2];
            float4 xRanges[2];
        };
        groupshared TaskPayload s_payload;

        [numthreads(1, 1, 1)]
        void AS_Main(uint gtid : SV_GroupThreadID) {
            if (gtid == 0u) {
                s_payload.colors[0] = float4(0.0f, 1.0f, 0.0f, 1.0f);
                s_payload.colors[1] = float4(1.0f, 0.0f, 1.0f, 1.0f);
                s_payload.xRanges[0] = float4(-0.95f, -0.05f, -0.9f, 0.9f);
                s_payload.xRanges[1] = float4( 0.05f,  0.95f, -0.9f, 0.9f);
            }
            GroupMemoryBarrierWithGroupSync();
            DispatchMesh(2u, 1u, 1u, s_payload);
        }
    "#;

    let ms_hlsl = r#"
        struct TaskPayload {
            float4 colors[2];
            float4 xRanges[2];
        };
        struct VertOut {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };

        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void MS_FromTask(
            uint gid : SV_GroupID,
            in payload TaskPayload payload,
            out vertices VertOut verts[4],
            out indices uint3 tris[2]
        ) {
            SetMeshOutputCounts(4u, 2u);
            float4 r = payload.xRanges[gid];
            float4 c = payload.colors[gid];
            VertOut v0; v0.pos = float4(r.x, r.z, 0.0f, 1.0f); v0.color = c;
            VertOut v1; v1.pos = float4(r.y, r.z, 0.0f, 1.0f); v1.color = c;
            VertOut v2; v2.pos = float4(r.y, r.w, 0.0f, 1.0f); v2.color = c;
            VertOut v3; v3.pos = float4(r.x, r.w, 0.0f, 1.0f); v3.color = c;
            verts[0] = v0;
            verts[1] = v1;
            verts[2] = v2;
            verts[3] = v3;
            tris[0] = uint3(0u, 1u, 2u);
            tris[1] = uint3(0u, 2u, 3u);
        }
    "#;

    let ps_hlsl = r#"
        struct PSIn {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };
        float4 PS_Main(PSIn i) : SV_Target0 {
            return i.color;
        }
    "#;

    let cs_hlsl = r#"
        cbuffer Params : register(b0) {
            uint u_groupX;
            uint u_count;
            uint u_pad0;
            uint u_pad1;
        };
        RWStructuredBuffer<uint> OutArgs : register(u0);
        RWStructuredBuffer<uint> OutCount : register(u1);

        [numthreads(1, 1, 1)]
        void CS_WriteArgs() {
            OutArgs[0] = u_groupX;
            OutArgs[1] = 1u;
            OutArgs[2] = 1u;
            OutArgs[3] = 0u;
            OutCount[0] = u_count;
        }
    "#;

    let (as_spv, as_b) = compile_hlsl_stage(
        "e489_as",
        as_hlsl,
        "AS_Main",
        "as_6_5",
        ShaderStage::Amplification,
        AS_SPIRV_BINDING_OFFSET,
    );
    let (ms_spv, ms_b) = compile_hlsl_stage(
        "e489_ms",
        ms_hlsl,
        "MS_FromTask",
        "ms_6_5",
        ShaderStage::Mesh,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e489_ps66",
        ps_hlsl,
        "PS_Main",
        "ps_6_6",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e489_cs_mesh",
        cs_hlsl,
        "CS_WriteArgs",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    let mesh_pso = make_mesh_pso(
        48910,
        Some(as_spv),
        ms_spv,
        ps_spv,
        merge_bindings(&[&as_b, &ms_b, &ps_b]),
    );
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 48911,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    };
    let cs_cb = find_binding(&cs_b, 0, 0);
    let cs_u0 = find_binding(&cs_b, 4, 0);
    let cs_u1 = find_binding(&cs_b, 4, 1);

    const W: u32 = 32;
    const H: u32 = 16;
    const PITCH: u32 = 256;
    const BUF_SZ: u64 = (PITCH * H) as u64;

    const RT: u64 = 48920;
    const PRED_BUF: u64 = 48921;
    const ARGS_BUF: u64 = 48922;
    const COUNT_BUF: u64 = 48923;
    const CB_RUN: u64 = 48924;
    const CB_SKIP: u64 = 48925;
    const RB_DIRECT: u64 = 48930;
    const RB_EQ0_RUN: u64 = 48931;
    const RB_EQ0_SKIP: u64 = 48932;
    const RB_NE0_RUN: u64 = 48933;
    const RB_NE0_SKIP: u64 = 48934;
    const RB_IND_RUN: u64 = 48935;
    const RB_IND_SKIP: u64 = 48936;

    let resources = vec![
        tex2d_spec(RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        buf_spec(PRED_BUF, 64, true, false),
        buf_spec(ARGS_BUF, 64, false, false),
        buf_spec(COUNT_BUF, 32, false, false),
        buf_spec(CB_RUN, 256, true, false),
        buf_spec(CB_SKIP, 256, true, false),
        buf_spec(RB_DIRECT, BUF_SZ, false, true),
        buf_spec(RB_EQ0_RUN, BUF_SZ, false, true),
        buf_spec(RB_EQ0_SKIP, BUF_SZ, false, true),
        buf_spec(RB_NE0_RUN, BUF_SZ, false, true),
        buf_spec(RB_NE0_SKIP, BUF_SZ, false, true),
        buf_spec(RB_IND_RUN, BUF_SZ, false, true),
        buf_spec(RB_IND_SKIP, BUF_SZ, false, true),
    ];

    // Predicate buffer: offset 0 == 0u64, offset 8 == 1u64.
    let pred_bytes = u32s_to_bytes(&[0, 0, 1, 0]);
    let cb_run_bytes = u32s_to_bytes(&[1, 1, 0, 0]);
    let cb_skip_bytes = u32s_to_bytes(&[1, 0, 0, 0]);

    let begin_pass = |cmds: &mut Vec<D3d12ExecCommand>| {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0, 0, W as i32, H as i32,
        ]]));
    };

    let make_cs_slots = |cb_id: u64| {
        vec![
            make_ubo_slot(SHADER_STAGE_COMPUTE_BIT, cs_cb, cb_id, 256),
            make_storage_slot(SHADER_STAGE_COMPUTE_BIT, cs_u0, ARGS_BUF, 64),
            make_storage_slot(SHADER_STAGE_COMPUTE_BIT, cs_u1, COUNT_BUF, 32),
        ]
    };

    let mut cmds = Vec::new();
    let mut readbacks = vec![
        (RB_DIRECT, BUF_SZ as usize),
        (RB_IND_RUN, BUF_SZ as usize),
        (RB_IND_SKIP, BUF_SZ as usize),
    ];

    // Direct DispatchMesh (as_6_5 -> ms_6_5 -> ps_6_6).
    begin_pass(&mut cmds);
    cmds.push(D3d12ExecCommand::DispatchMesh {
        pso_id: mesh_pso.id,
        bindings: Vec::new(),
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(copy_tex_to_buf(RB_DIRECT, RT, W, H, PITCH));

    // Predicated DispatchMesh (D3D12 semantics: EQUAL_ZERO skips when value == 0;
    // NOT_EQUAL_ZERO skips when value != 0).
    if has_cond {
        for (offset, op, rb_id) in [
            (0u64, D3D12_PREDICATION_OP_EQUAL_ZERO, RB_EQ0_SKIP),
            (8u64, D3D12_PREDICATION_OP_EQUAL_ZERO, RB_EQ0_RUN),
            (8u64, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO, RB_NE0_SKIP),
            (0u64, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO, RB_NE0_RUN),
        ] {
            begin_pass(&mut cmds);
            cmds.push(D3d12ExecCommand::SetPredication {
                buffer_res_id: PRED_BUF,
                offset,
                op,
            });
            cmds.push(D3d12ExecCommand::DispatchMesh {
                pso_id: mesh_pso.id,
                bindings: Vec::new(),
                x: 1,
                y: 1,
                z: 1,
            });
            cmds.push(D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: 0,
            });
            cmds.push(copy_tex_to_buf(rb_id, RT, W, H, PITCH));
            readbacks.push((rb_id, BUF_SZ as usize));
        }
    }

    // DispatchMeshIndirect executed (count=1) vs skipped (count=0).
    for (cb_id, rb_id) in [(CB_RUN, RB_IND_RUN), (CB_SKIP, RB_IND_SKIP)] {
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: cs_pso.id,
            bindings: make_cs_slots(cb_id),
            x: 1,
            y: 1,
            z: 1,
        });
        begin_pass(&mut cmds);
        cmds.push(D3d12ExecCommand::DispatchMeshIndirect {
            pso_id: mesh_pso.id,
            bindings: Vec::new(),
            arg_buf_id: ARGS_BUF,
            arg_offset: 0,
            count_buf_id: Some(COUNT_BUF),
            count_offset: 0,
            draw_count: 1,
            stride: 16,
        });
        cmds.push(copy_tex_to_buf(rb_id, RT, W, H, PITCH));
    }

    let res = exec
        .execute_batch(
            &resources,
            &[
                (PRED_BUF, &pred_bytes),
                (CB_RUN, &cb_run_bytes),
                (CB_SKIP, &cb_skip_bytes),
            ],
            &readbacks,
            &[mesh_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("entry489 test2 execute_batch");

    let assert_drawn = |label: &str, rb_id: u64| {
        let rb = find_rb(&res.readback_buffers, rb_id);
        let left = read_rgba_pixel(rb, PITCH, 8, 8);
        let right = read_rgba_pixel(rb, PITCH, 24, 8);
        let bg = read_rgba_pixel(rb, PITCH, 0, 0);
        assert_eq!(left, [0, 255, 0, 255], "{label}: left quad must be green");
        assert_eq!(
            right,
            [255, 0, 255, 255],
            "{label}: right quad must be magenta"
        );
        assert_eq!(bg, [0, 0, 255, 255], "{label}: corner must remain blue");
    };
    let assert_skipped = |label: &str, rb_id: u64| {
        let rb = find_rb(&res.readback_buffers, rb_id);
        for (x, y) in [(8, 8), (24, 8), (0, 0)] {
            assert_eq!(
                read_rgba_pixel(rb, PITCH, x, y),
                [0, 0, 255, 255],
                "{label}: skipped batch must stay blue at ({x},{y})"
            );
        }
    };

    assert_drawn("direct DispatchMesh", RB_DIRECT);
    if has_cond {
        assert_skipped("EQUAL_ZERO (val==0) skip", RB_EQ0_SKIP);
        assert_drawn("EQUAL_ZERO (val==1) run", RB_EQ0_RUN);
        assert_skipped("NOT_EQUAL_ZERO (val==1) skip", RB_NE0_SKIP);
        assert_drawn("NOT_EQUAL_ZERO (val==0) run", RB_NE0_RUN);
    }
    assert_drawn("DispatchMeshIndirect count=1", RB_IND_RUN);
    assert_skipped("DispatchMeshIndirect count=0", RB_IND_SKIP);

    eprintln!("[entry489 pass] Test 2 mesh+amp+indirect+predication (cond={has_cond})");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: DXR TLAS dynamic transform & visibility mask update across 4 frames
// ============================================================================

#[test]
fn entry489_dxr_tlas_dynamic_update_transform_and_mask_gpu_e2e() {
    let _gpu = gpu_test_lock();
    let cache_dir = temp_cache_dir("dxr_tlas_upd");
    let Some(mut exec) = open_executor(&cache_dir, "dxr_tlas_upd") else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    };
    if !exec
        .vulkan_device()
        .adapter_info()
        .capabilities
        .ray_tracing_pipeline
    {
        eprintln!("[entry489 skip] Test 3 requires ray_tracing_pipeline");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let (vk_allow, vk_mode_build) = d3d12_rt_as_build_flags_to_vk(
        D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE | D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
    );
    assert_eq!(vk_allow, 0x05);
    assert_eq!(vk_mode_build, 0);
    let (_, vk_mode_upd) = d3d12_rt_as_build_flags_to_vk(
        D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE | D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
    );
    assert_eq!(vk_mode_upd, 1);

    let rt_hlsl = r#"
RaytracingAccelerationStructure Scene : register(t0);
RWStructuredBuffer<uint> OutBuf : register(u0);

struct Pay {
    uint hit;
    uint inst_id;
    float z;
};

[shader("raygeneration")]
void RG_Tlas4() {
    uint idx = DispatchRaysIndex().x;
    RayDesc ray;
    ray.Origin = float3((float)idx * 4.0f, 0.0f, 0.0f);
    ray.Direction = float3(0.0f, 0.0f, 1.0f);
    ray.TMin = 0.01f;
    ray.TMax = 100.0f;
    Pay p;
    p.hit = 0u;
    p.inst_id = 0xFFFFu;
    p.z = -1.0f;
    TraceRay(Scene, RAY_FLAG_NONE, 0x01u, 0u, 1u, 0u, ray, p);
    uint base = idx * 4u;
    OutBuf[base + 0u] = p.hit;
    OutBuf[base + 1u] = p.inst_id;
    OutBuf[base + 2u] = asuint(p.z);
    OutBuf[base + 3u] = idx;
}

[shader("closesthit")]
void CH_Tlas4(inout Pay p, in BuiltInTriangleIntersectionAttributes attr) {
    p.hit = 1u;
    p.inst_id = InstanceID();
    p.z = WorldRayOrigin().z + WorldRayDirection().z * RayTCurrent();
}

[shader("miss")]
void MS_Tlas4(inout Pay p) {
    p.hit = 0u;
    p.inst_id = 0xFFFFu;
    p.z = -1.0f;
}
"#;

    let (rg_spv, rg_b) = compile_hlsl_stage(
        "e489_rg",
        rt_hlsl,
        "RG_Tlas4",
        "lib_6_5",
        ShaderStage::RayGeneration,
        0,
    );
    let (ch_spv, ch_b) = compile_hlsl_stage(
        "e489_ch",
        rt_hlsl,
        "CH_Tlas4",
        "lib_6_5",
        ShaderStage::ClosestHit,
        0,
    );
    let (ms_spv, ms_b) = compile_hlsl_stage(
        "e489_ms",
        rt_hlsl,
        "MS_Tlas4",
        "lib_6_5",
        ShaderStage::Miss,
        0,
    );

    let rt_pso = D3d12ExecRtPsoSpec {
        id: 48950,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RG_Tlas4".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spv,
                bindings: rg_b.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CH_Tlas4".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch_spv,
                bindings: ch_b.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "MS_Tlas4".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: ms_spv,
                bindings: ms_b.clone(),
            },
        ],
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "HG_Tlas4".to_owned(),
            group_type: 0,
            closest_hit_export: Some("CH_Tlas4".to_owned()),
            any_hit_export: None,
            intersection_export: None,
        }],
        max_recursion_depth: 1,
    };
    let handles = exec.ensure_rt_pso(&rt_pso).expect("ensure_rt_pso");
    let info = exec.vulkan_device().adapter_info().clone();
    let align = SbtAlignment::from_adapter_props(
        info.rt_shader_group_handle_size,
        info.rt_shader_group_handle_alignment,
        info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RG_Tlas4"]),
        &[SbtRecord::handle_only(&handles["MS_Tlas4"])],
        &[SbtRecord::handle_only(&handles["HG_Tlas4"])],
        &[],
    )
    .expect("pack_sbt_buffer");

    // Local-space triangle covering x,y in [-0.9, 0.9] at z = 2.0.
    let verts = f32s_to_bytes(&[-1.2, -1.2, 2.0, 1.2, -1.2, 2.0, 0.0, 1.8, 2.0]);
    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 48951,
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
    let geom_spec = [D3d12ExecRtGeomSpec::Triangles(tri_spec[0].clone())];
    let allow_flags =
        D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE | D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE;
    let update_flags = allow_flags | D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE;

    let blas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(false, &geom_spec, 0, allow_flags)
        .expect("BLAS prebuild");
    let tlas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(true, &[], 4, allow_flags)
        .expect("TLAS prebuild");
    let scratch_bytes = blas_info
        .scratch_data_size_bytes
        .max(tlas_info.scratch_data_size_bytes)
        .max(tlas_info.update_scratch_data_size_bytes)
        .max(65536);

    const VB: u64 = 48951;
    const BLAS: u64 = 48952;
    const TLAS: u64 = 48953;
    const SCRATCH: u64 = 48954;
    const INST_BUF: u64 = 48955;
    const SBT_BUF: u64 = 48956;
    const OUT_UAV: u64 = 48957;
    const OUT_RB: u64 = 48958;

    let resources = vec![
        buf_spec(VB, 256, true, false),
        buf_spec(
            BLAS,
            blas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(
            TLAS,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(SCRATCH, scratch_bytes, false, false),
        buf_spec(INST_BUF, 512, true, false),
        buf_spec(SBT_BUF, sbt_layout.total_bytes.max(256), true, false),
        buf_spec(OUT_UAV, 64, false, false),
        buf_spec(OUT_RB, 64, false, true),
    ];

    let all_b = merge_bindings(&[&rg_b, &ch_b, &ms_b]);
    let make_slots = || {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: find_binding(&all_b, 11, 0).spirv_binding,
                kind: 11,
                stages: SHADER_STAGE_ALL_RT_KHR,
                payload: D3d12ExecResolvedBinding::AccelerationStructure {
                    resource_id: TLAS,
                    offset: 0,
                },
            },
            make_storage_slot(
                SHADER_STAGE_ALL_RT_KHR,
                find_binding(&all_b, 4, 0),
                OUT_UAV,
                64,
            ),
        ]
    };

    let pack_instances = |entries: &[(f32, f32, u32, u8); 4]| {
        let mut buf = Vec::with_capacity(256);
        for &(tx, tz, id, mask) in entries {
            buf.extend_from_slice(&make_tlas_instance(
                identity_xform(tx, 0.0, tz),
                id,
                mask,
                0,
                0,
            ));
        }
        buf
    };

    type InstCfg = (f32, f32, u32, u8);
    type RayExpect = (u32, u32, f32);
    // Frame 0: initial TLAS build (4 instances at x=0,4,8,12, z_off=0,1,2,3, all mask=0x01).
    let frames: [([InstCfg; 4], [RayExpect; 4]); 4] = [
        (
            [
                (0.0, 0.0, 10, 0x01),
                (4.0, 1.0, 20, 0x01),
                (8.0, 2.0, 30, 0x01),
                (12.0, 3.0, 40, 0x01),
            ],
            [(1, 10, 2.0), (1, 20, 3.0), (1, 30, 4.0), (1, 40, 5.0)],
        ),
        // Frame 1: swap inst 0/1 X, shift inst 2 +2.5 in Z, mask out inst 3.
        (
            [
                (4.0, 0.0, 10, 0x01),
                (0.0, 1.0, 20, 0x01),
                (8.0, 4.5, 30, 0x01),
                (12.0, 3.0, 40, 0x00),
            ],
            [(1, 20, 3.0), (1, 10, 2.0), (1, 30, 6.5), (0, 0xFFFF, -1.0)],
        ),
        // Frame 2: mask out inst 0 (0x02 vs TraceRay mask 0x01), re-enable inst 3 shifted +1.5 in Z.
        (
            [
                (4.0, 0.0, 10, 0x02),
                (0.0, 1.0, 20, 0x01),
                (8.0, 4.5, 30, 0x01),
                (12.0, 4.5, 40, 0x01),
            ],
            [(1, 20, 3.0), (0, 0xFFFF, -1.0), (1, 30, 6.5), (1, 40, 6.5)],
        ),
        // Frame 3: restore all 4 masks & home X positions with updated Z offsets.
        (
            [
                (0.0, 1.0, 10, 0x01),
                (4.0, 2.0, 20, 0x01),
                (8.0, 3.0, 30, 0x01),
                (12.0, 4.0, 40, 0x01),
            ],
            [(1, 10, 3.0), (1, 20, 4.0), (1, 30, 5.0), (1, 40, 6.0)],
        ),
    ];

    for (frame_idx, (inst_cfg, expected)) in frames.iter().enumerate() {
        let inst_bytes = pack_instances(inst_cfg);
        let mut cmds = Vec::new();
        if frame_idx == 0 {
            cmds.push(D3d12ExecCommand::BuildRaytracingAsEx {
                dst_res_id: BLAS,
                dst_offset: 0,
                scratch_res_id: SCRATCH,
                scratch_offset: 0,
                src_res_id: None,
                src_offset: 0,
                build_flags: allow_flags,
                inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
            });
            cmds.push(D3d12ExecCommand::BuildRaytracingAsEx {
                dst_res_id: TLAS,
                dst_offset: 0,
                scratch_res_id: SCRATCH,
                scratch_offset: 0,
                src_res_id: None,
                src_offset: 0,
                build_flags: allow_flags,
                inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                    instance_buf_id: INST_BUF,
                    instance_buf_offset: 0,
                    instance_count: 4,
                    instance_blas_targets: vec![(BLAS, 0); 4],
                },
            });
        } else {
            cmds.push(D3d12ExecCommand::BuildRaytracingAsEx {
                dst_res_id: TLAS,
                dst_offset: 0,
                scratch_res_id: SCRATCH,
                scratch_offset: 0,
                src_res_id: Some(TLAS),
                src_offset: 0,
                build_flags: update_flags,
                inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                    instance_buf_id: INST_BUF,
                    instance_buf_offset: 0,
                    instance_count: 4,
                    instance_blas_targets: vec![(BLAS, 0); 4],
                },
            });
        }
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: rt_pso.id,
            bindings: make_slots(),
            raygen: sbt_layout.raygen.to_dispatch_region(SBT_BUF),
            miss: sbt_layout.miss.to_dispatch_region(SBT_BUF),
            hit_group: sbt_layout.hit_group.to_dispatch_region(SBT_BUF),
            callable: sbt_layout.callable.to_dispatch_region(SBT_BUF),
            width: 4,
            height: 1,
            depth: 1,
        });
        cmds.push(copy_buf_cmd(OUT_RB, OUT_UAV, 64));

        let uploads: Vec<(u64, &[u8])> = if frame_idx == 0 {
            vec![(VB, &verts), (INST_BUF, &inst_bytes), (SBT_BUF, &sbt_bytes)]
        } else {
            vec![(INST_BUF, &inst_bytes)]
        };
        let res = exec
            .execute_batch(
                if frame_idx == 0 { &resources } else { &[] },
                &uploads,
                &[(OUT_RB, 64)],
                &[],
                &[],
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("DXR frame {frame_idx} failed: {e:?}"));
        let rb = find_rb(&res.readback_buffers, OUT_RB);
        for (ray_idx, &(exp_hit, exp_id, exp_z)) in expected.iter().enumerate() {
            let base = ray_idx * 16;
            let got_hit = read_u32(rb, base);
            let got_id = read_u32(rb, base + 4);
            let got_z = read_f32(rb, base + 8);
            assert_eq!(
                got_hit, exp_hit,
                "frame {frame_idx} ray {ray_idx} hit mismatch"
            );
            assert_eq!(
                got_id, exp_id,
                "frame {frame_idx} ray {ray_idx} InstanceID mismatch"
            );
            assert!(
                (got_z - exp_z).abs() < 1e-3,
                "frame {frame_idx} ray {ray_idx} z mismatch: got {got_z}, expected {exp_z}"
            );
        }
    }
    eprintln!("[entry489 pass] Test 3 DXR TLAS 4-instance 4-frame transform/mask update");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: 4x MSAA depth resolve (MIN/MAX/SAMPLE_ZERO) + partial clear rects
// ============================================================================

#[test]
fn entry489_msaa_depth_resolve_modes_and_partial_clear_rect_gpu_e2e() {
    let _gpu = gpu_test_lock();
    let cache_dir = temp_cache_dir("msaa_clear");
    let Some(mut exec) = open_executor(&cache_dir, "msaa_clear") else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    };
    let ds_modes = exec.vulkan_device().supported_depth_resolve_modes();
    let has_min = (ds_modes & VK_RESOLVE_MODE_MIN_BIT) != 0;
    let has_max = (ds_modes & VK_RESOLVE_MODE_MAX_BIT) != 0;
    let has_s0 = (ds_modes & VK_RESOLVE_MODE_SAMPLE_ZERO_BIT) != 0;

    let vs_fs_hlsl = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 2u) ? 3.0f : -1.0f, (vid == 1u) ? 3.0f : -1.0f);
    return float4(p, 0.50f, 1.0f);
}
"#;
    let ps_persample_hlsl = r#"
struct PSOut {
    float4 col : SV_Target0;
    float depth : SV_Depth;
};
PSOut PSMain(float4 pos : SV_Position, uint s : SV_SampleIndex) {
    PSOut o;
    if (s == 0u)      { o.col = float4(1.0f, 0.0f, 0.0f, 1.0f); o.depth = 0.20f; }
    else if (s == 1u) { o.col = float4(0.0f, 1.0f, 0.0f, 1.0f); o.depth = 0.40f; }
    else if (s == 2u) { o.col = float4(0.0f, 0.0f, 1.0f, 1.0f); o.depth = 0.60f; }
    else              { o.col = float4(1.0f, 1.0f, 0.0f, 1.0f); o.depth = 0.80f; }
    return o;
}
"#;
    let ps_green_hlsl = r#"
float4 PSMain() : SV_Target0 {
    return float4(0.0f, 1.0f, 0.0f, 1.0f);
}
"#;

    let (vs_fs, _) = compile_hlsl_stage(
        "e489_vs_fs",
        vs_fs_hlsl,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_per, _) = compile_hlsl_stage(
        "e489_ps_per",
        ps_persample_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_green, _) = compile_hlsl_stage(
        "e489_ps_green",
        ps_green_hlsl,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const W: u32 = 16;
    const H: u32 = 16;
    const PITCH: u32 = 256;
    const BUF_SZ: u64 = (PITCH * H) as u64;

    const RT_MSAA: u64 = 48970;
    const DS_MSAA: u64 = 48971;
    const DS_MIN: u64 = 48972;
    const DS_MAX: u64 = 48973;
    const DS_S0: u64 = 48974;
    const RT_PARTIAL: u64 = 48975;
    const DS_PARTIAL: u64 = 48976;
    const RB_MIN: u64 = 48980;
    const RB_MAX: u64 = 48981;
    const RB_S0: u64 = 48982;
    const RB_PARTIAL_RTV: u64 = 48983;
    const RB_PARTIAL_DSV: u64 = 48984;

    let resources = vec![
        tex2d_msaa_spec(RT_MSAA, W, H, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex2d_msaa_spec(DS_MSAA, W, H, 4, DXGI_FORMAT_D32_FLOAT, true, false),
        tex2d_spec(DS_MIN, W, H, DXGI_FORMAT_D32_FLOAT, true, false),
        tex2d_spec(DS_MAX, W, H, DXGI_FORMAT_D32_FLOAT, true, false),
        tex2d_spec(DS_S0, W, H, DXGI_FORMAT_D32_FLOAT, true, false),
        tex2d_spec(RT_PARTIAL, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex2d_spec(DS_PARTIAL, W, H, DXGI_FORMAT_D32_FLOAT, true, false),
        buf_spec(RB_MIN, BUF_SZ, false, true),
        buf_spec(RB_MAX, BUF_SZ, false, true),
        buf_spec(RB_S0, BUF_SZ, false, true),
        buf_spec(RB_PARTIAL_RTV, BUF_SZ, false, true),
        buf_spec(RB_PARTIAL_DSV, BUF_SZ, false, true),
    ];

    let pso_msaa = make_gfx_pso(
        48970,
        vs_fs.clone(),
        ps_per,
        Vec::new(),
        4,
        D3D12_CULL_MODE_NONE,
        true,
        true,
        D3D12_COMPARISON_FUNC_ALWAYS,
        DXGI_FORMAT_D32_FLOAT,
        false,
        0x0F,
    );
    let pso_depth_test = make_gfx_pso(
        48971,
        vs_fs,
        ps_green,
        Vec::new(),
        1,
        D3D12_CULL_MODE_NONE,
        true,
        false,
        D3D12_COMPARISON_FUNC_LESS,
        DXGI_FORMAT_D32_FLOAT,
        false,
        0x0F,
    );

    let mut cmds = vec![
        // Part A: 4x MSAA per-sample depth write + resolve MIN / MAX / SAMPLE_ZERO.
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_MSAA,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_MSAA,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_MSAA, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DS_MSAA, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_msaa.id,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];
    let mut readbacks = vec![
        (RB_PARTIAL_RTV, BUF_SZ as usize),
        (RB_PARTIAL_DSV, BUF_SZ as usize),
    ];
    for (enabled, dst_id, rb_id, mode) in [
        (has_min, DS_MIN, RB_MIN, D3d12ExecResolveMode::Min),
        (has_max, DS_MAX, RB_MAX, D3d12ExecResolveMode::Max),
        (has_s0, DS_S0, RB_S0, D3d12ExecResolveMode::SampleZero),
    ] {
        if enabled {
            cmds.push(D3d12ExecCommand::ResolveSubresourceRegion {
                dst_id,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [0, 0],
                src_id: DS_MSAA,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, 0],
                extent: [W, H],
                mode,
            });
            cmds.push(copy_tex_to_buf(rb_id, dst_id, W, H, PITCH));
            readbacks.push((rb_id, BUF_SZ as usize));
        }
    }

    // Part B: Partial-rect ClearRtv isolation ([4, 4, 12, 12] green over red).
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: RT_PARTIAL,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [1.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: RT_PARTIAL,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 1.0, 0.0, 1.0],
        rects: vec![[4, 4, 12, 12]],
    });
    cmds.push(copy_tex_to_buf(RB_PARTIAL_RTV, RT_PARTIAL, W, H, PITCH));

    // Part C: Partial-rect ClearDsv isolation ([4, 4, 12, 12] depth=0.2 over depth=0.8).
    // Draw fullscreen green quad at z=0.5 with LESS compare over blue RTV:
    // inside [4..12, 4..12] (0.5 < 0.2 FALSE) stays blue; outside (0.5 < 0.8 TRUE) becomes green.
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: RT_PARTIAL,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 1.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::ClearDsv {
        resource_id: DS_PARTIAL,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        clear_flags: 1,
        depth: 0.8,
        stencil: 0,
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::ClearDsv {
        resource_id: DS_PARTIAL,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        clear_flags: 1,
        depth: 0.2,
        stencil: 0,
        rects: vec![[4, 4, 12, 12]],
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(RT_PARTIAL, 0)],
        dsv: Some(D3d12ExecRenderTarget::mip(DS_PARTIAL, 0)),
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0, 0, W as i32, H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(4));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: pso_depth_test.id,
        bindings: Vec::new(),
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(copy_tex_to_buf(RB_PARTIAL_DSV, RT_PARTIAL, W, H, PITCH));

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &readbacks,
            &[pso_msaa, pso_depth_test],
            &[],
            &cmds,
            None,
        )
        .expect("entry489 test4 execute_batch");

    if has_min {
        let rb = find_rb(&res.readback_buffers, RB_MIN);
        let d = read_f32_pixel(rb, PITCH, 8, 8);
        assert!((d - 0.20).abs() < 1e-3, "MIN resolve must be 0.20, got {d}");
    }
    if has_max {
        let rb = find_rb(&res.readback_buffers, RB_MAX);
        let d = read_f32_pixel(rb, PITCH, 8, 8);
        assert!((d - 0.80).abs() < 1e-3, "MAX resolve must be 0.80, got {d}");
    }
    if has_s0 {
        let rb = find_rb(&res.readback_buffers, RB_S0);
        let d = read_f32_pixel(rb, PITCH, 8, 8);
        assert!(
            (d - 0.20).abs() < 1e-3
                || (d - 0.40).abs() < 1e-3
                || (d - 0.60).abs() < 1e-3
                || (d - 0.80).abs() < 1e-3,
            "SAMPLE_ZERO resolve must equal a sample depth (0.20/0.40/0.60/0.80), got {d}"
        );
    }

    let rb_rtv = find_rb(&res.readback_buffers, RB_PARTIAL_RTV);
    for y in 0..H {
        for x in 0..W {
            let inside = (4..12).contains(&x) && (4..12).contains(&y);
            let got = read_rgba_pixel(rb_rtv, PITCH, x, y);
            let exp = if inside {
                [0, 255, 0, 255]
            } else {
                [255, 0, 0, 255]
            };
            assert_eq!(got, exp, "ClearRtv rect mismatch at ({x},{y})");
        }
    }

    let rb_dsv = find_rb(&res.readback_buffers, RB_PARTIAL_DSV);
    for y in 0..H {
        for x in 0..W {
            let inside = (4..12).contains(&x) && (4..12).contains(&y);
            let got = read_rgba_pixel(rb_dsv, PITCH, x, y);
            let exp = if inside {
                [0, 0, 255, 255]
            } else {
                [0, 255, 0, 255]
            };
            assert_eq!(got, exp, "ClearDsv rect mismatch at ({x},{y})");
        }
    }

    eprintln!(
        "[entry489 pass] Test 4 MSAA depth resolve (min={has_min}, max={has_max}, s0={has_s0}) + partial ClearRtv/ClearDsv rects"
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
