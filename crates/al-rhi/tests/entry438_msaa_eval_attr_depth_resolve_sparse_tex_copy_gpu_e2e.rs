//! Entry #438: Live RTX 4060 Ti + WSL Lavapipe GPU E2E suite covering:
//! 1. Entry #435 MSAA sample queries and attribute evaluation intrinsics in unmodified HLSL:
//!    `Texture2DMS.GetSamplePosition(idx)`, `GetRenderTargetSampleCount()`,
//!    `GetRenderTargetSamplePosition(idx)`, `EvaluateAttributeAtCentroid(val)`,
//!    `EvaluateAttributeAtSample(val, idx)`, and `EvaluateAttributeSnapped(val, int2(dx, dy))`
//!    on 4x MSAA targets (both `vs_6_6 -> ps_6_6` and `ms_6_5 -> ps_6_6`), plus dynamic
//!    `SpecId 0` switching between 1x and 4x on the same pixel shader SPIR-V.
//! 2. MSAA 4x depth-stencil resolve modes (`Min`, `Max`, `Average`, `SampleZero`) on sloped
//!    geometry into `D32_FLOAT` plus sub-rectangle `ResolveSubresourceRegion` on both depth and
//!    `R8G8B8A8_UNORM` color targets.
//! 3. Sparse 2D reserved texture (2x2 tiles of adapter native granularity, `R8G8B8A8_UNORM`):
//!    checkerboard partial heap mapping, unmapped null-tile zero readback, tile-to-buffer
//!    round-trip, GPU tile-to-tile duplication via `CopyTextureToTextureRegion`, live heap slot
//!    swap, `copy_tile_mappings`, and `CheckAccessFullyMapped` residency verification.
//! 4. Multi-frame async timeline ring and back-to-back pipeline barrier stress across 32
//!    consecutive frames alternating Compute -> Graphics -> 4x MSAA Resolve -> Copy Readback
//!    with dynamic upload ring buffer offsets, timeline fence signaling, retirement stability
//!    checks, and 32/32 bit-exact frame readback.

use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecQueueKind,
    D3d12ExecRenderTarget, D3d12ExecResolveMode, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ExecTileCoordinate, D3d12ExecTileRange, D3d12ExecTileRangeFlag, D3d12ExecTileRegion,
    D3d12VkExecutor, D3D12_STANDARD_TILE_SIZE_BYTES,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    build_dxbc_container, compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv,
    wrap_bitcode_as_dxil_chunk, BitcodeWriter, DxbcBindingKind, DxbcProgramStage, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x4;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x80;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;
const D3D12_RESOURCE_STATE_RESOLVE_DEST: u32 = 0x1000;
const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: u32 = 0x2000;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const STANDARD_4X_OFFSETS: [[f32; 2]; 4] = [
    [-0.125, -0.375],
    [0.375, -0.125],
    [-0.375, 0.125],
    [0.125, 0.375],
];

const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;

fn spv_has_op(words: &[u32], target: u16) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == target {
            return true;
        }
        i += wc;
    }
    false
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
    let dir = std::env::temp_dir().join(format!("al_entry438_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.cache_dir);
    }
}

fn try_create_executor(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry438 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    eprintln!(
        "[entry438] {label}: adapter=`{}` vendor=0x{:04x} mesh={} sample_rate={} sparse_bind={} sparse_img2d={} shader_residency={} depth_modes=0x{:x}",
        info.device_name,
        info.vendor_id,
        vk_dev.supports_mesh_shader(),
        vk_dev.supports_sample_rate_shading(),
        vk_dev.supports_sparse_binding(),
        vk_dev.supports_sparse_residency_image_2d(),
        vk_dev.supports_shader_resource_residency(),
        vk_dev.supported_depth_resolve_modes(),
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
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

struct CompiledStage {
    spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
}

fn compile_hlsl_modern_stage(
    label: &str,
    source: &str,
    entry: &str,
    target: &str,
    expected_stage: ShaderStage,
    binding_offset: u32,
) -> CompiledStage {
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
    assert_eq!(compiled.stage, expected_stage, "{label}: stage mismatch");
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: pre-opt validate_spirv failed ({target}): {e:?}"));
    let (mut words, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: spv_opt failed ({target}): {e:?}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("{label}: post-opt validate_spirv failed ({target}): {e:?}"));
    CompiledStage {
        spirv: words,
        bindings: to_exec_bindings(&compiled.bindings, binding_offset),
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

fn tex2dms_spec(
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

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs: Option<&CompiledStage>,
    ms: Option<&CompiledStage>,
    ps: &CompiledStage,
    rtv_format: u32,
    dsv_format: u32,
    sample_count: u32,
    depth_enable: bool,
    depth_write: bool,
) -> D3d12ExecGraphicsPsoSpec {
    let mut bindings = Vec::new();
    if let Some(v) = vs {
        bindings.extend_from_slice(&v.bindings);
    }
    if let Some(m) = ms {
        for b in &m.bindings {
            if !bindings.iter().any(|e| e.spirv_binding == b.spirv_binding) {
                bindings.push(*b);
            }
        }
    }
    for b in &ps.bindings {
        if !bindings.iter().any(|e| e.spirv_binding == b.spirv_binding) {
            bindings.push(*b);
        }
    }
    let num_rts = u32::from(rtv_format != 0);
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs.map_or_else(Vec::new, |v| v.spirv.clone()),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: ms.map(|m| m.spirv.clone()),
        ps_spirv: Some(ps.spirv.clone()),
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write,
        depth_func: D3D12_CMP_ALWAYS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [0xF; 8],
        num_rts,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn slot_ubo(
    b: D3d12ExecShaderBindingSpec,
    stages: u32,
    id: u64,
    offset: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id: id,
            offset,
            size,
        },
    }
}

fn slot_sb(b: D3d12ExecShaderBindingSpec, stages: u32, id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: id,
            offset: 0,
            size,
        },
    }
}

fn slot_tex_srv(
    b: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
    view_dimension: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension,
            shader_4_component_mapping: 0x1688,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn slot_storage_image(
    b: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        },
    }
}

fn slot_point_sampler(b: D3d12ExecShaderBindingSpec, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_ADDRESS_MODE_CLAMP,
            address_v: D3D12_ADDRESS_MODE_CLAMP,
            address_w: D3D12_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 0,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
        },
    }
}

fn read_u32_vec(bytes: &[u8], count: usize) -> Vec<u32> {
    assert!(bytes.len() >= count * 4, "short u32 readback");
    (0..count)
        .map(|i| {
            u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])
        })
        .collect()
}

fn read_f32_vec(bytes: &[u8], count: usize) -> Vec<f32> {
    read_u32_vec(bytes, count)
        .into_iter()
        .map(f32::from_bits)
        .collect()
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pixel_rgba8(bytes: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, b)| b.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

#[allow(clippy::too_many_arguments)]
fn run_batch(
    exec: &mut D3d12VkExecutor,
    resources: &[D3d12ExecResourceSpec],
    uploads: &[(u64, &[u8])],
    readbacks: &[(u64, usize)],
    gfx_psos: &[D3d12ExecGraphicsPsoSpec],
    cs_psos: &[D3d12ExecComputePsoSpec],
    cmds: &[D3d12ExecCommand],
    label: &str,
) -> Vec<(u64, Vec<u8>)> {
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        resources,
        uploads,
        readbacks,
        gfx_psos,
        cs_psos,
        cmds,
        &[],
        &[],
        true,
        None,
    )
    .unwrap_or_else(|e| panic!("{label}: execute_batch_on_queue failed: {e:?}"))
    .readback_buffers
}

fn assert_vec2_near(label: &str, got: [f32; 2], expected: [f32; 2], tol: f32) {
    let dx = (got[0] - expected[0]).abs();
    let dy = (got[1] - expected[1]).abs();
    assert!(
        dx <= tol && dy <= tol,
        "{label}: got={got:?} expected={expected:?} delta=({dx}, {dy}) > tol={tol}"
    );
}

// ============================================================================
// Test 1: Entry #435 MSAA Sample Queries & Attribute Evaluation Intrinsics
// ============================================================================

const TEST1_FS_VS: &str = r#"
struct VsOut {
    float4 pos  : SV_Position;
    float2 attr : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.attr = uv * 8.0;
    return o;
}
"#;

const TEST1_FS_MS: &str = r#"
struct VsOut {
    float4 pos  : SV_Position;
    float2 attr : TEXCOORD0;
};
[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void main(out vertices VsOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    float2 uvs[3] = {
        float2(0.0, 0.0),
        float2(2.0, 0.0),
        float2(0.0, 2.0)
    };
    for (uint i = 0; i < 3; ++i) {
        VsOut o;
        o.pos = float4(uvs[i] * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
        o.attr = uvs[i] * 8.0;
        verts[i] = o;
    }
    tris[0] = uint3(0, 1, 2);
}
"#;

const TEST1_EVAL_PS: &str = r#"
RWStructuredBuffer<float4> outBuf : register(u0);

struct PsIn {
    float4 pos  : SV_Position;
    float2 attr : TEXCOORD0;
};

float4 main(PsIn i) : SV_Target0 {
    uint px = (uint)i.pos.x;
    uint py = (uint)i.pos.y;
    if (px == 3 && py == 4) {
        uint sc = GetRenderTargetSampleCount();
        float2 p0 = GetRenderTargetSamplePosition(0);
        float2 p1 = GetRenderTargetSamplePosition(1);
        float2 p2 = GetRenderTargetSamplePosition(2);
        float2 p3 = GetRenderTargetSamplePosition(3);
        float2 ec = EvaluateAttributeAtCentroid(i.attr);
        float2 es0 = EvaluateAttributeAtSample(i.attr, 0);
        float2 es1 = EvaluateAttributeAtSample(i.attr, 1);
        float2 es2 = EvaluateAttributeAtSample(i.attr, 2);
        float2 es3 = EvaluateAttributeAtSample(i.attr, 3);
        float2 esn = EvaluateAttributeSnapped(i.attr, int2(-4, 4));
        outBuf[0] = float4((float)sc, i.pos.x, i.pos.y, 0.0);
        outBuf[1] = float4(p0, p1);
        outBuf[2] = float4(p2, p3);
        outBuf[3] = float4(ec, esn);
        outBuf[4] = float4(es0, es1);
        outBuf[5] = float4(es2, es3);
    }
    return float4(0.25, 0.5, 0.75, 1.0);
}
"#;

const TEST1_TEX2DMS_POS_CS: &str = r#"
Texture2DMS<float4> msTex : register(t0);
RWStructuredBuffer<float4> outBuf : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    float2 s0 = msTex.GetSamplePosition(0);
    float2 s1 = msTex.GetSamplePosition(1);
    float2 s2 = msTex.GetSamplePosition(2);
    float2 s3 = msTex.GetSamplePosition(3);
    float4 c0 = msTex.Load(int2(3, 4), 0);
    outBuf[0] = float4(s0, s1);
    outBuf[1] = float4(s2, s3);
    outBuf[2] = c0;
}
"#;

fn verify_eval_attr_slots(label: &str, data: &[f32], expected_sc: u32) {
    assert_eq!(
        data[0].round() as u32,
        expected_sc,
        "{label}: GetRenderTargetSampleCount mismatch (got {}, expected {expected_sc})",
        data[0]
    );
    let px = data[1];
    let py = data[2];
    if expected_sc == 4 {
        let p = [
            [data[4], data[5]],
            [data[6], data[7]],
            [data[8], data[9]],
            [data[10], data[11]],
        ];
        for (idx, got) in p.iter().enumerate() {
            assert_vec2_near(
                &format!("{label} rt_sample_pos[{idx}]"),
                *got,
                STANDARD_4X_OFFSETS[idx],
                1e-5,
            );
        }
        let ec = [data[12], data[13]];
        let esn = [data[14], data[15]];
        let es = [
            [data[16], data[17]],
            [data[18], data[19]],
            [data[20], data[21]],
            [data[22], data[23]],
        ];
        eprintln!(
            "[entry438] {label}: sc={} pos=({px},{py}) ec={ec:?} esn={esn:?} es={es:?}",
            data[0]
        );
        // On a fully covered pixel, centroid equals the pixel center.
        assert_vec2_near(&format!("{label} centroid"), ec, [px, py], 1e-4);
        // EvaluateAttributeSnapped(attr, int2(-4, 4)) evaluates at (-4/16, +4/16) = (-0.25, +0.25).
        assert_vec2_near(
            &format!("{label} snapped(-4,4)"),
            esn,
            [px - 0.25, py + 0.25],
            1e-3,
        );
        // Per-sample evaluation matches standard D3D12 4x MSAA sample positions.
        for (idx, got) in es.iter().enumerate() {
            let exp = [
                px + STANDARD_4X_OFFSETS[idx][0],
                py + STANDARD_4X_OFFSETS[idx][1],
            ];
            assert_vec2_near(&format!("{label} eval_at_sample[{idx}]"), *got, exp, 1e-3);
        }
    } else {
        assert_vec2_near(
            &format!("{label} 1x rt_sample_pos[0]"),
            [data[4], data[5]],
            [0.0, 0.0],
            1e-5,
        );
        assert_vec2_near(
            &format!("{label} 1x centroid"),
            [data[12], data[13]],
            [px, py],
            1e-4,
        );
    }
}

#[test]
fn entry438_msaa_sample_queries_and_eval_attr_ps_and_mesh_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("test1_msaa_eval_attr") else {
        return;
    };
    if !env.exec.vk_device().supports_sample_rate_shading() {
        eprintln!(
            "[entry438 skip] test1: sampleRateShading unsupported on {}",
            env.info.device_name
        );
        return;
    }

    let vs = compile_hlsl_modern_stage(
        "e438_t1_vs",
        TEST1_FS_VS,
        "main",
        "vs_6_6",
        ShaderStage::Vertex,
        0,
    );
    let ps = compile_hlsl_modern_stage(
        "e438_t1_ps",
        TEST1_EVAL_PS,
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        0,
    );
    let cs_pos = compile_hlsl_modern_stage(
        "e438_t1_cs_pos",
        TEST1_TEX2DMS_POS_CS,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let ps_uav = find_binding(&ps.bindings, 4, 0);
    let cs_tex = find_binding(&cs_pos.bindings, 1, 0);
    let cs_uav = find_binding(&cs_pos.bindings, 4, 0);

    const W: u32 = 8;
    const H: u32 = 8;
    const OUT_BYTES: u64 = 6 * 16;
    const CS_OUT_BYTES: u64 = 3 * 16;

    let resources = vec![
        tex2dms_spec(43810, W, H, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex2d_spec(43811, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        buf_spec(43812, OUT_BYTES, false, true),
        buf_spec(43813, OUT_BYTES, false, true),
        buf_spec(43814, CS_OUT_BYTES, false, true),
    ];
    let pso_vs_4x = make_gfx_pso(
        438100,
        Some(&vs),
        None,
        &ps,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        4,
        false,
        false,
    );
    let pso_vs_1x = make_gfx_pso(
        438101,
        Some(&vs),
        None,
        &ps,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        1,
        false,
        false,
    );
    let cs_pso = D3d12ExecComputePsoSpec {
        id: 438102,
        cs_spirv: cs_pos.spirv.clone(),
        bindings: cs_pos.bindings.clone(),
    };
    let cmds = vec![
        // 4x MSAA VS->PS pass
        D3d12ExecCommand::FillBuffer {
            dst_id: 43812,
            dst_offset: 0,
            num_bytes: OUT_BYTES,
            pattern: vec![0; 4],
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 43810,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 43810,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 438100,
            bindings: vec![slot_sb(ps_uav, SHADER_STAGE_FRAGMENT_BIT, 43812, OUT_BYTES)],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // 1x non-MSAA VS->PS pass using the exact same ps_6_6 SPIR-V (SpecId 0 -> 1)
        D3d12ExecCommand::FillBuffer {
            dst_id: 43813,
            dst_offset: 0,
            num_bytes: OUT_BYTES,
            pattern: vec![0; 4],
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 43811,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 43811,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 438101,
            bindings: vec![slot_sb(ps_uav, SHADER_STAGE_FRAGMENT_BIT, 43813, OUT_BYTES)],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Texture2DMS.GetSamplePosition(0..3) + sample 0 Load in cs_6_6
        D3d12ExecCommand::ResourceBarrier {
            resource_id: 43810,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 438102,
            bindings: vec![
                slot_tex_srv(
                    cs_tex,
                    SHADER_STAGE_COMPUTE_BIT,
                    43810,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_SRV_DIMENSION_TEXTURE2DMS,
                ),
                slot_sb(cs_uav, SHADER_STAGE_COMPUTE_BIT, 43814, CS_OUT_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
    ];
    let rbs = run_batch(
        &mut env.exec,
        &resources,
        &[],
        &[
            (43812, OUT_BYTES as usize),
            (43813, OUT_BYTES as usize),
            (43814, CS_OUT_BYTES as usize),
        ],
        &[pso_vs_4x, pso_vs_1x],
        &[cs_pso],
        &cmds,
        "test1_vs_ps",
    );
    let data_4x = read_f32_vec(find_rb(&rbs, 43812), 24);
    let data_1x = read_f32_vec(find_rb(&rbs, 43813), 24);
    let cs_data = read_f32_vec(find_rb(&rbs, 43814), 12);

    verify_eval_attr_slots("vs_6_6->ps_6_6 4x", &data_4x, 4);
    verify_eval_attr_slots("vs_6_6->ps_6_6 1x", &data_1x, 1);
    for idx in 0..4 {
        assert_vec2_near(
            &format!("Texture2DMS.GetSamplePosition({idx})"),
            [cs_data[idx * 2], cs_data[idx * 2 + 1]],
            STANDARD_4X_OFFSETS[idx],
            1e-5,
        );
    }
    assert!(
        (cs_data[8] - 0.25).abs() < 0.02
            && (cs_data[9] - 0.5).abs() < 0.02
            && (cs_data[10] - 0.75).abs() < 0.02
            && (cs_data[11] - 1.0).abs() < 0.02,
        "Texture2DMS.Load sample 0 color mismatch: {:?}",
        &cs_data[8..12]
    );

    // Part B: ms_6_5 -> ps_6_6 mesh pipeline on 4x MSAA target
    if env.exec.vk_device().supports_mesh_shader() {
        let ms = compile_hlsl_modern_stage(
            "e438_t1_ms",
            TEST1_FS_MS,
            "main",
            "ms_6_5",
            ShaderStage::Mesh,
            0,
        );
        let pso_ms_4x = make_gfx_pso(
            438103,
            None,
            Some(&ms),
            &ps,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
            4,
            false,
            false,
        );
        let ms_res = vec![buf_spec(43815, OUT_BYTES, false, true)];
        let ms_cmds = vec![
            D3d12ExecCommand::FillBuffer {
                dst_id: 43815,
                dst_offset: 0,
                num_bytes: OUT_BYTES,
                pattern: vec![0; 4],
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 43810,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget {
                    resource_id: 43810,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                }],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::DispatchMesh {
                pso_id: 438103,
                bindings: vec![slot_sb(ps_uav, SHADER_STAGE_FRAGMENT_BIT, 43815, OUT_BYTES)],
                x: 1,
                y: 1,
                z: 1,
            },
        ];
        let ms_rbs = run_batch(
            &mut env.exec,
            &ms_res,
            &[],
            &[(43815, OUT_BYTES as usize)],
            &[pso_ms_4x],
            &[],
            &ms_cmds,
            "test1_ms_ps",
        );
        let data_ms = read_f32_vec(find_rb(&ms_rbs, 43815), 24);
        verify_eval_attr_slots("ms_6_5->ps_6_6 4x", &data_ms, 4);
    } else {
        eprintln!(
            "[entry438] test1 mesh part skipped: VK_EXT_mesh_shader unavailable on {}",
            env.info.device_name
        );
    }
}

// ============================================================================
// Test 2: MSAA 4x Depth Resolve Modes + Sub-Rect ResolveSubresourceRegion
// ============================================================================

const TEST2_SLOPE_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    float z = 0.20 + 0.35 * uv.x + 0.15 * uv.y;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), z, 1.0);
    o.uv = uv;
    return o;
}
"#;

const TEST2_SLOPE_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn i) : SV_Target0 {
    return float4(saturate(i.uv.x), saturate(i.uv.y), saturate(i.pos.z), 1.0);
}
"#;

const TEST2_DUMP_DEPTH_MS_CS: &str = r#"
Texture2DMS<float> msDepth : register(t0);
RWStructuredBuffer<float4> outSamples : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 16 || dtid.y >= 16) {
        return;
    }
    int2 p = int2(dtid.xy);
    float d0 = msDepth.Load(p, 0);
    float d1 = msDepth.Load(p, 1);
    float d2 = msDepth.Load(p, 2);
    float d3 = msDepth.Load(p, 3);
    outSamples[dtid.y * 16 + dtid.x] = float4(d0, d1, d2, d3);
}
"#;

const TEST2_DUMP_DEPTH_1X_CS: &str = r#"
Texture2D<float> texDepth : register(t0);
RWStructuredBuffer<float> outDepth : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 16 || dtid.y >= 16) {
        return;
    }
    outDepth[dtid.y * 16 + dtid.x] = texDepth.Load(int3(dtid.xy, 0));
}
"#;

#[test]
fn entry438_msaa4x_depth_resolve_modes_and_subrect_region_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("test2_depth_resolve") else {
        return;
    };

    const W: u32 = 16;
    const H: u32 = 16;
    const SAMPLE_BYTES: u64 = (W * H * 16) as u64;
    const DEPTH1X_BYTES: u64 = (W * H * 4) as u64;
    const COL_PITCH: u32 = 256;
    const COL_BUF_BYTES: u64 = (COL_PITCH * H) as u64;

    let modes = env.exec.vk_device().supported_depth_resolve_modes();
    let has_s0 = (modes & 0x1) != 0;
    let has_avg = (modes & 0x2) != 0;
    let has_min = (modes & 0x4) != 0;
    let has_max = (modes & 0x8) != 0;
    eprintln!(
        "[entry438] test2 depth resolve modes: mask=0x{modes:x} (s0={has_s0}, avg={has_avg}, min={has_min}, max={has_max})"
    );
    assert!(
        has_s0,
        "adapter missing baseline SampleZero depth resolve mode: 0x{modes:x}"
    );

    let vs = compile_hlsl_modern_stage(
        "e438_t2_vs",
        TEST2_SLOPE_VS,
        "main",
        "vs_6_6",
        ShaderStage::Vertex,
        0,
    );
    let ps = compile_hlsl_modern_stage(
        "e438_t2_ps",
        TEST2_SLOPE_PS,
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        0,
    );
    let cs_ms = compile_hlsl_modern_stage(
        "e438_t2_cs_ms",
        TEST2_DUMP_DEPTH_MS_CS,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let cs_1x = compile_hlsl_modern_stage(
        "e438_t2_cs_1x",
        TEST2_DUMP_DEPTH_1X_CS,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let ms_t = find_binding(&cs_ms.bindings, 1, 0);
    let ms_u = find_binding(&cs_ms.bindings, 4, 0);
    let d1_t = find_binding(&cs_1x.bindings, 1, 0);
    let d1_u = find_binding(&cs_1x.bindings, 4, 0);

    let resources = vec![
        tex2dms_spec(43820, W, H, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex2dms_spec(43821, W, H, 4, DXGI_FORMAT_D32_FLOAT, true, false),
        tex2d_spec(43822, W, H, DXGI_FORMAT_D32_FLOAT, true, false), // Min
        tex2d_spec(43823, W, H, DXGI_FORMAT_D32_FLOAT, true, false), // Max
        tex2d_spec(43824, W, H, DXGI_FORMAT_D32_FLOAT, true, false), // Average
        tex2d_spec(43825, W, H, DXGI_FORMAT_D32_FLOAT, true, false), // SampleZero
        tex2d_spec(43826, W, H, DXGI_FORMAT_D32_FLOAT, true, false), // Sub-rect Min
        tex2d_spec(43827, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true), // Color full
        tex2d_spec(43828, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true), // Color sub-rect
        buf_spec(43830, SAMPLE_BYTES, false, true),
        buf_spec(43831, DEPTH1X_BYTES, false, true),
        buf_spec(43832, DEPTH1X_BYTES, false, true),
        buf_spec(43833, DEPTH1X_BYTES, false, true),
        buf_spec(43834, DEPTH1X_BYTES, false, true),
        buf_spec(43835, DEPTH1X_BYTES, false, true),
        buf_spec(43836, COL_BUF_BYTES, false, true),
        buf_spec(43837, COL_BUF_BYTES, false, true),
    ];

    let gfx_pso = make_gfx_pso(
        438200,
        Some(&vs),
        None,
        &ps,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
        4,
        true,
        true,
    );
    let cs_ms_pso = D3d12ExecComputePsoSpec {
        id: 438201,
        cs_spirv: cs_ms.spirv.clone(),
        bindings: cs_ms.bindings.clone(),
    };
    let cs_1x_pso = D3d12ExecComputePsoSpec {
        id: 438202,
        cs_spirv: cs_1x.spirv.clone(),
        bindings: cs_1x.bindings.clone(),
    };

    let mut cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 43820,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 43821,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        // Pre-clear sub-rect depth target to 0.95 and color targets to sentinel [17, 34, 51, 255]
        D3d12ExecCommand::ClearDsv {
            resource_id: 43826,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 0.95,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 43828,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [17.0 / 255.0, 34.0 / 255.0, 51.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 43820,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: 43821,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 438200,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Full resolves for Min, Max, SampleZero, and optional Average
        D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 43822,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 43821,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
            mode: D3d12ExecResolveMode::Min,
        },
        D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 43823,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 43821,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
            mode: D3d12ExecResolveMode::Max,
        },
        D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 43825,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 43821,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
            mode: D3d12ExecResolveMode::SampleZero,
        },
        // Sub-rect depth resolve (same offset [4, 4], extent [8, 8])
        D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 43826,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [4, 4],
            src_id: 43821,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [4, 4],
            extent: [8, 8],
            mode: D3d12ExecResolveMode::Min,
        },
        // Full color resolve + sub-rect color resolve with distinct src/dst offsets
        D3d12ExecCommand::ResolveSubresource {
            dst_id: 43827,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 43820,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 43828,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [6, 5],
            src_id: 43820,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [2, 3],
            extent: [6, 6],
            mode: D3d12ExecResolveMode::Average,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 43836,
            dst_offset: 0,
            row_pitch: COL_PITCH,
            width: W,
            height: H,
            src_tex_id: 43827,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 43837,
            dst_offset: 0,
            row_pitch: COL_PITCH,
            width: W,
            height: H,
            src_tex_id: 43828,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let mut readbacks = vec![
        (43830, SAMPLE_BYTES as usize),
        (43831, DEPTH1X_BYTES as usize),
        (43832, DEPTH1X_BYTES as usize),
        (43834, DEPTH1X_BYTES as usize),
        (43835, DEPTH1X_BYTES as usize),
        (43836, COL_BUF_BYTES as usize),
        (43837, COL_BUF_BYTES as usize),
    ];
    if has_avg {
        cmds.push(D3d12ExecCommand::ResolveSubresourceRegion {
            dst_id: 43824,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 43821,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
            mode: D3d12ExecResolveMode::Average,
        });
        readbacks.push((43833, DEPTH1X_BYTES as usize));
    }

    // Dump 4x MSAA depth samples and each 1x resolved depth buffer via compute
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 438201,
        bindings: vec![
            slot_tex_srv(
                ms_t,
                SHADER_STAGE_COMPUTE_BIT,
                43821,
                DXGI_FORMAT_R32_FLOAT,
                D3D12_SRV_DIMENSION_TEXTURE2DMS,
            ),
            slot_sb(ms_u, SHADER_STAGE_COMPUTE_BIT, 43830, SAMPLE_BYTES),
        ],
        x: 1,
        y: 1,
        z: 1,
    });
    for &(tex_id, buf_id) in &[
        (43822u64, 43831u64),
        (43823, 43832),
        (43825, 43834),
        (43826, 43835),
    ] {
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: 438202,
            bindings: vec![
                slot_tex_srv(
                    d1_t,
                    SHADER_STAGE_COMPUTE_BIT,
                    tex_id,
                    DXGI_FORMAT_R32_FLOAT,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                ),
                slot_sb(d1_u, SHADER_STAGE_COMPUTE_BIT, buf_id, DEPTH1X_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
    }
    if has_avg {
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: 438202,
            bindings: vec![
                slot_tex_srv(
                    d1_t,
                    SHADER_STAGE_COMPUTE_BIT,
                    43824,
                    DXGI_FORMAT_R32_FLOAT,
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                ),
                slot_sb(d1_u, SHADER_STAGE_COMPUTE_BIT, 43833, DEPTH1X_BYTES),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    let rbs = run_batch(
        &mut env.exec,
        &resources,
        &[],
        &readbacks,
        &[gfx_pso],
        &[cs_ms_pso, cs_1x_pso],
        &cmds,
        "test2_depth_resolve",
    );

    let samples = read_f32_vec(find_rb(&rbs, 43830), (W * H * 4) as usize);
    let d_min = read_f32_vec(find_rb(&rbs, 43831), (W * H) as usize);
    let d_max = read_f32_vec(find_rb(&rbs, 43832), (W * H) as usize);
    let d_s0 = read_f32_vec(find_rb(&rbs, 43834), (W * H) as usize);
    let d_sub = read_f32_vec(find_rb(&rbs, 43835), (W * H) as usize);
    let d_avg = has_avg.then(|| read_f32_vec(find_rb(&rbs, 43833), (W * H) as usize));

    let mut distinct_pixels = 0usize;
    for y in 0..H as usize {
        for x in 0..W as usize {
            let idx = y * W as usize + x;
            let s = [
                samples[idx * 4],
                samples[idx * 4 + 1],
                samples[idx * 4 + 2],
                samples[idx * 4 + 3],
            ];
            let exp_min = s[0].min(s[1]).min(s[2]).min(s[3]);
            let exp_max = s[0].max(s[1]).max(s[2]).max(s[3]);
            let exp_avg = 0.25 * (s[0] + s[1] + s[2] + s[3]);
            if (exp_max - exp_min) > 1e-4 {
                distinct_pixels += 1;
            }
            let exp_sub_mode_val = if has_min { exp_min } else { s[0] };
            let exp_min_fb = if has_min { exp_min } else { s[0] };
            let exp_max_fb = if has_max { exp_max } else { s[0] };
            assert!(
                (d_min[idx] - exp_min_fb).abs() <= 1e-5,
                "Min depth mismatch at ({x},{y}) has_min={has_min}: got={} exp={exp_min_fb} s={s:?}",
                d_min[idx]
            );
            assert!(
                (d_max[idx] - exp_max_fb).abs() <= 1e-5,
                "Max depth mismatch at ({x},{y}) has_max={has_max}: got={} exp={exp_max_fb} s={s:?}",
                d_max[idx]
            );
            assert!(
                (d_s0[idx] - s[0]).abs() <= 1e-5,
                "SampleZero depth mismatch at ({x},{y}): got={} exp={} s={s:?}",
                d_s0[idx],
                s[0]
            );
            if let Some(avg_buf) = d_avg.as_deref() {
                assert!(
                    (avg_buf[idx] - exp_avg).abs() <= 2e-5,
                    "Average depth mismatch at ({x},{y}): got={} exp={exp_avg} s={s:?}",
                    avg_buf[idx]
                );
            }
            // Sub-rect depth check: [4..12, 4..12] resolved, outside remains 0.95
            let in_depth_sub = (4..12).contains(&x) && (4..12).contains(&y);
            let exp_sub = if in_depth_sub { exp_sub_mode_val } else { 0.95 };
            assert!(
                (d_sub[idx] - exp_sub).abs() <= 1e-4,
                "Sub-rect depth mismatch at ({x},{y}) in_sub={in_depth_sub}: got={} exp={exp_sub}",
                d_sub[idx]
            );
        }
    }
    assert_eq!(
        distinct_pixels,
        (W * H) as usize,
        "expected every pixel on the sloped plane to have distinct 4x MSAA sample depths"
    );

    // Sub-rect color resolve check: src [2,3] -> dst [6,5] extent [6,6]
    let col_full = find_rb(&rbs, 43836);
    let col_sub = find_rb(&rbs, 43837);
    let sentinel = [17u8, 34, 51, 255];
    for y in 0..H as usize {
        for x in 0..W as usize {
            let got = pixel_rgba8(col_sub, COL_PITCH as usize, x, y);
            let in_col_sub = (6..12).contains(&x) && (5..11).contains(&y);
            if in_col_sub {
                let sx = x - 6 + 2;
                let sy = y - 5 + 3;
                let exp = pixel_rgba8(col_full, COL_PITCH as usize, sx, sy);
                assert_eq!(
                    got, exp,
                    "Sub-rect color mismatch at dst({x},{y}) <- src({sx},{sy}): got={got:?} exp={exp:?}"
                );
            } else {
                assert_eq!(
                    got, sentinel,
                    "Sub-rect color leaked outside dst rect at ({x},{y}): got={got:?}"
                );
            }
        }
    }
    eprintln!(
        "[entry438] test2 verified: {distinct_pixels}/256 sloped pixels distinct modes(s0={has_s0}, min={has_min}, max={has_max}, avg={has_avg}) + depth/color sub-rects"
    );
}

// ============================================================================
// Test 3: Sparse 2D Texture Partial Mapping + Tile Copy + Remap + Residency
// ============================================================================

fn encode_svbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev_w: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev_w, code, &ops);
}

fn write_metadata_header(w: &mut BitcodeWriter) {
    let bi = w.enter_subblock(2, 0, 3); // BLOCKINFO_BLOCK_ID = 0
    w.write_unabbrev(3, 1, &[15]); // BLOCKINFO_CODE_SETBID = 1, METADATA_BLOCK_ID = 15
    w.end_subblock(3, bi);
}

fn build_dxil_2x2_sparse_probe_cs(tile_w: u32, tile_h: u32) -> Vec<u8> {
    const MODULE_BLOCK_ID: u32 = 8;
    const CONSTANTS_BLOCK_ID: u32 = 11;
    const FUNCTION_BLOCK_ID: u32 = 12;
    const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
    const METADATA_BLOCK_ID: u32 = 15;
    const TYPE_BLOCK_ID_NEW: u32 = 17;

    const MODULE_CODE_VERSION: u32 = 1;
    const MODULE_CODE_FUNCTION: u32 = 8;

    const TYPE_CODE_NUMENTRY: u32 = 1;
    const TYPE_CODE_VOID: u32 = 2;
    const TYPE_CODE_FLOAT: u32 = 3;
    const TYPE_CODE_INTEGER: u32 = 7;
    const TYPE_CODE_STRUCT_NAME: u32 = 19;
    const TYPE_CODE_STRUCT_NAMED: u32 = 20;
    const TYPE_CODE_FUNCTION: u32 = 21;

    const CST_CODE_SETTYPE: u32 = 1;
    const CST_CODE_INTEGER: u32 = 4;

    const VST_CODE_ENTRY: u32 = 1;

    const METADATA_STRING: u32 = 1;
    const METADATA_VALUE: u32 = 2;
    const METADATA_NODE: u32 = 3;
    const METADATA_NAME: u32 = 4;
    const METADATA_NAMED_NODE: u32 = 10;

    const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
    const FUNC_CODE_INST_BINOP: u32 = 2;
    const FUNC_CODE_INST_RET: u32 = 10;
    const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
    const FUNC_CODE_INST_VSELECT: u32 = 29;
    const FUNC_CODE_INST_CALL: u32 = 34;

    const DXOP_CREATE_HANDLE: i64 = 57;
    const DXOP_TEXTURE_LOAD: i64 = 66;
    const DXOP_CHECK_ACCESS_FULLY_MAPPED: i64 = 71;
    const DXOP_THREAD_ID: i64 = 93;
    const DXOP_RAW_BUFFER_STORE: i64 = 140;

    // 4 threads probe each tile center in a 2x2 grid:
    //   tid=0 -> (tile_w/2, tile_h/2)
    //   tid=1 -> (tile_w + tile_w/2, tile_h/2)
    //   tid=2 -> (tile_w/2, tile_h + tile_h/2)
    //   tid=3 -> (tile_w + tile_w/2, tile_h + tile_h/2)
    // Stores resident flag (0 or 1) at byte offset tid * 16 + 12.
    let mut w = BitcodeWriter::new();
    write_metadata_header(&mut w);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[14]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4: f32
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5: Handle
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4, 4, 4, 4, 1]); // 6: ResRet.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: main()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 3]); // 8: threadId(op, comp)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 2]); // 9: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 5, 1, 1, 1, 1, 1, 1, 1]); // 10: textureLoad.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 1]); // 11: checkAccessFullyMapped
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 3, 1]); // 12: rawBufferStore.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 13: placeholder
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: threadId
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: textureLoad.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: checkAccessFullyMapped
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 5: rawBufferStore.i32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(6)]); // 6: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(4)]); // 7: i32 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(1)]); // 8: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 9: i32 0
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "main"),
        (1, "dx.op.threadId"),
        (2, "dx.op.createHandle"),
        (3, "dx.op.textureLoad.f32"),
        (4, "dx.op.checkAccessFullyMapped"),
        (5, "dx.op.rawBufferStore.i32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 1 (idx 0)
    w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // md 2 (idx 1): i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // md 3 (idx 2): i32 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 4 (idx 3): i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // md 5 (idx 4): i32 4
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 6 (idx 5): !{"cs", 6, 0}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[5]);
    w.write_unabbrev(4, METADATA_NODE, &[2, 3]); // md 7 (idx 6): !{6, 0}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.version");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[6]);
    w.write_unabbrev(4, METADATA_VALUE, &[7, 0]); // md 8 (idx 7): ptr @main
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 9 (idx 8)
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 4]); // md 10 (idx 9): numthreads !{4, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[5, 10]); // md 11 (idx 10): props !{4, !{4, 1, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[8, 9, 0, 0, 11]); // md 12 (idx 11): entry point
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[11]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(DXOP_THREAD_ID)]); // 10
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(DXOP_CREATE_HANDLE)]); // 11
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(DXOP_TEXTURE_LOAD)]); // 12
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_svbr(DXOP_CHECK_ACCESS_FULLY_MAPPED)],
    ); // 13
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(DXOP_RAW_BUFFER_STORE)]); // 14
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(i64::from(tile_w))]); // 15: tile_w
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(i64::from(tile_h))]); // 16: tile_h
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(i64::from(tile_w / 2))]); // 17: half_w
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(i64::from(tile_h / 2))]); // 18: half_h
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(16)]); // 19: stride 16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(12)]); // 20: offset +12
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 21: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(1)]); // 22: 1
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 23: false
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 24: i8 0 (SRV)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(1)]); // 25: i8 1 (UAV / mask 1)
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 26: tid_x = threadId(93, i8 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(26, 1), rel(26, 10), rel(26, 24)],
    );
    // 27: tx = and tid_x, 1 (LLVM binop 10 = And)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(27, 26), rel(27, 22), 10]);
    // 28: ty = lshr tid_x, 1 (LLVM binop 8 = LShr)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(28, 26), rel(28, 22), 8]);
    // 29: x_base = mul tx, tile_w (binop 2 = Mul)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(29, 27), rel(29, 15), 2]);
    // 30: y_base = mul ty, tile_h (binop 2 = Mul)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(30, 28), rel(30, 16), 2]);
    // 31: x = add x_base, half_w (binop 0 = Add)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(31, 29), rel(31, 17), 0]);
    // 32: y = add y_base, half_h (binop 0 = Add)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(32, 30), rel(32, 18), 0]);
    // 33: tex_h = createHandle(57, SRV=0, range=0, idx=0, nu=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(33, 2),
            rel(33, 11),
            rel(33, 24),
            rel(33, 21),
            rel(33, 21),
            rel(33, 23),
        ],
    );
    // 34: uav_h = createHandle(57, UAV=1, range=0, idx=0, nu=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(34, 2),
            rel(34, 11),
            rel(34, 25),
            rel(34, 21),
            rel(34, 21),
            rel(34, 23),
        ],
    );
    // 35: res = textureLoad.f32(66, tex_h, mip=0, x, y, 0, 0, 0, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(35, 3),
            rel(35, 12),
            rel(35, 33),
            rel(35, 21),
            rel(35, 31),
            rel(35, 32),
            rel(35, 21),
            rel(35, 21),
            rel(35, 21),
            rel(35, 21),
        ],
    );
    // 36: status = extractvalue res, 4
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(36, 35), 4]);
    // 37: mapped = checkAccessFullyMapped(71, status)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(37, 4), rel(37, 13), rel(37, 36)],
    );
    // 38: mapped_u = select mapped, 1, 0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(38, 22), rel(38, 21), rel(38, 37)],
    );
    // 39: base_off = mul tid_x, 16
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(39, 26), rel(39, 19), 2]);
    // 40: flag_off = add base_off, 12
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(40, 39), rel(40, 20), 0]);
    // rawBufferStore(140, uav_h, flag_off, 0, mapped_u, 0, 0, 0, mask=1, align=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(41, 5),
            rel(41, 14),
            rel(41, 34),
            rel(41, 40),
            rel(41, 21),
            rel(41, 38),
            rel(41, 21),
            rel(41, 21),
            rel(41, 21),
            rel(41, 25),
            rel(41, 21),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bc = w.finish();
    let dxil = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

fn fill_solid_tile_bytes(tile_w: u32, tile_h: u32, row_pitch: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut data = vec![0u8; (row_pitch * tile_h) as usize];
    for y in 0..tile_h as usize {
        for x in 0..tile_w as usize {
            let off = y * row_pitch as usize + x * 4;
            data[off..off + 4].copy_from_slice(&rgba);
        }
    }
    data
}

#[test]
fn entry438_sparse_tex2d_partial_map_copy_remap_residency_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("test3_sparse_tex2d") else {
        return;
    };
    if !env.exec.vk_device().supports_sparse_residency_image_2d() {
        eprintln!(
            "[entry438 skip] test3: sparseResidencyImage2D unsupported on {}",
            env.info.device_name
        );
        return;
    }

    // Probe native sparse 2D tile granularity for R8G8B8A8_UNORM.
    let probe_kind = D3d12ExecResourceKind::Texture2D {
        width: 512,
        height: 512,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: false,
    };
    let probe_tiling = env
        .exec
        .create_reserved_resource(43840, &probe_kind)
        .expect("probe sparse 2D texture");
    let tile_w = probe_tiling.tile_shape.width_in_texels.max(1);
    let tile_h = probe_tiling.tile_shape.height_in_texels.max(1);
    env.exec.destroy_resource(43840);

    let img_w = tile_w * 2;
    let img_h = tile_h * 2;
    let sparse_kind = D3d12ExecResourceKind::Texture2D {
        width: img_w,
        height: img_h,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: false,
    };
    let tiling = env
        .exec
        .create_reserved_resource(43841, &sparse_kind)
        .expect("create 2x2 sparse 2D texture");
    assert!(
        env.exec.reserved_resource_is_gpu_backed(43841),
        "sparse 2D texture must be GPU-backed"
    );
    assert_eq!(tiling.num_tiles_for_entire_resource, 4);
    eprintln!(
        "[entry438] test3 sparse tex2d {img_w}x{img_h}: tile={tile_w}x{tile_h} total_tiles={}",
        tiling.num_tiles_for_entire_resource
    );

    // Two device-local heaps: Heap A (2 tiles), Heap B (2 tiles)
    env.exec
        .create_heap(D3d12ExecHeapSpec {
            id: 43842,
            size_bytes: D3D12_STANDARD_TILE_SIZE_BYTES * 2,
            host_visible: false,
        })
        .expect("create heap A");
    env.exec
        .create_heap(D3d12ExecHeapSpec {
            id: 43843,
            size_bytes: D3D12_STANDARD_TILE_SIZE_BYTES * 2,
            host_visible: false,
        })
        .expect("create heap B");

    let one_tile = D3d12ExecTileRegion {
        num_tiles: 1,
        use_box: true,
        width: 1,
        height: 1,
        depth: 1,
    };
    let t00 = D3d12ExecTileCoordinate {
        x: 0,
        y: 0,
        z: 0,
        subresource: 0,
    };
    let t10 = D3d12ExecTileCoordinate {
        x: 1,
        y: 0,
        z: 0,
        subresource: 0,
    };
    let t01 = D3d12ExecTileCoordinate {
        x: 0,
        y: 1,
        z: 0,
        subresource: 0,
    };
    let t11 = D3d12ExecTileCoordinate {
        x: 1,
        y: 1,
        z: 0,
        subresource: 0,
    };

    // Phase 1: Checkerboard map (0,0) -> (A,0), (1,1) -> (A,1); leave (1,0) and (0,1) null.
    env.exec
        .update_tile_mappings(
            43841,
            &[(t00, one_tile)],
            Some(43842),
            &[D3d12ExecTileRange {
                flag: D3d12ExecTileRangeFlag::None,
                heap_tile_offset: 0,
                tile_count: 1,
            }],
        )
        .expect("map tile (0,0)");
    env.exec
        .update_tile_mappings(
            43841,
            &[(t11, one_tile)],
            Some(43842),
            &[D3d12ExecTileRange {
                flag: D3d12ExecTileRangeFlag::None,
                heap_tile_offset: 1,
                tile_count: 1,
            }],
        )
        .expect("map tile (1,1)");
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(43841, 0),
        Some(Some((43842, 0)))
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(43841, 1),
        Some(None)
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(43841, 2),
        Some(None)
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(43841, 3),
        Some(Some((43842, 1)))
    );

    let color_a = [0x11u8, 0xAA, 0x33, 0xFF];
    let color_d = [0xDDu8, 0x44, 0x88, 0xFF];
    let tile_pitch = (tile_w * 4).div_ceil(256) * 256;
    let tile_bytes_a = fill_solid_tile_bytes(tile_w, tile_h, tile_pitch, color_a);
    let tile_bytes_d = fill_solid_tile_bytes(tile_w, tile_h, tile_pitch, color_d);
    let full_pitch = (img_w * 4).div_ceil(256) * 256;
    let full_buf_bytes = (full_pitch * img_h) as u64;

    let res_p1 = vec![
        buf_spec(43844, tile_bytes_a.len() as u64, true, false),
        buf_spec(43845, tile_bytes_d.len() as u64, true, false),
        buf_spec(43846, full_buf_bytes, false, true),
    ];
    let cmds_p1 = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 43841,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 43844,
            src_offset: 0,
            row_pitch: tile_pitch,
            width: tile_w,
            height: tile_h,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 43841,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: tile_w,
            dst_y: tile_h,
            dst_z: 0,
            src_buf_id: 43845,
            src_offset: 0,
            row_pitch: tile_pitch,
            width: tile_w,
            height: tile_h,
            depth: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 43846,
            dst_offset: 0,
            row_pitch: full_pitch,
            width: img_w,
            height: img_h,
            src_tex_id: 43841,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let rbs_p1 = run_batch(
        &mut env.exec,
        &res_p1,
        &[(43844, &tile_bytes_a), (43845, &tile_bytes_d)],
        &[(43846, full_buf_bytes as usize)],
        &[],
        &[],
        &cmds_p1,
        "test3_phase1_roundtrip",
    );
    let rb1 = find_rb(&rbs_p1, 43846);
    assert_eq!(pixel_rgba8(rb1, full_pitch as usize, 0, 0), color_a);
    assert_eq!(
        pixel_rgba8(
            rb1,
            full_pitch as usize,
            (tile_w - 1) as usize,
            (tile_h - 1) as usize
        ),
        color_a
    );
    assert_eq!(
        pixel_rgba8(rb1, full_pitch as usize, tile_w as usize, tile_h as usize),
        color_d
    );
    assert_eq!(
        pixel_rgba8(
            rb1,
            full_pitch as usize,
            (img_w - 1) as usize,
            (img_h - 1) as usize
        ),
        color_d
    );
    // Unmapped null tiles (1,0) and (0,1) must read back as zero cleanly.
    assert_eq!(
        pixel_rgba8(
            rb1,
            full_pitch as usize,
            (tile_w + tile_w / 2) as usize,
            (tile_h / 2) as usize
        ),
        [0, 0, 0, 0]
    );
    assert_eq!(
        pixel_rgba8(
            rb1,
            full_pitch as usize,
            (tile_w / 2) as usize,
            (tile_h + tile_h / 2) as usize
        ),
        [0, 0, 0, 0]
    );

    // Optional CheckAccessFullyMapped residency probe via DXIL when supported.
    let probe_cs = if env.exec.vk_device().supports_shader_resource_residency() {
        let dxil = build_dxil_2x2_sparse_probe_cs(tile_w, tile_h);
        let (_, compiled, _) = compile_shader_container_to_spirv(
            &dxil,
            "e438_sparse_probe",
            WaveTarget::Wave32,
            None,
            (env.info.vendor_id, env.info.device_id, 1),
            None,
        )
        .expect("compile DXIL sparse probe");
        let opt_words = compiled.spirv.words;
        validate_spirv(&opt_words).expect("validate sparse probe");
        let has_sparse_fetch = spv_has_op(&opt_words, OP_IMAGE_SPARSE_FETCH);
        let has_resident = spv_has_op(&opt_words, OP_IMAGE_SPARSE_TEXELS_RESIDENT);
        assert!(
            has_sparse_fetch && has_resident,
            "expected sparse fetch + resident ops"
        );
        let exec_bindings = to_exec_bindings(&compiled.bindings, 0);
        let tex_b = find_binding(&exec_bindings, 1, 0);
        let uav_b = find_binding(&exec_bindings, 4, 0);
        let cs_pso = D3d12ExecComputePsoSpec {
            id: 438400,
            cs_spirv: opt_words,
            bindings: exec_bindings,
        };
        let rbs = run_batch(
            &mut env.exec,
            &[buf_spec(43847, 64, false, true)],
            &[],
            &[(43847, 64)],
            &[],
            std::slice::from_ref(&cs_pso),
            &[
                D3d12ExecCommand::FillBuffer {
                    dst_id: 43847,
                    dst_offset: 0,
                    num_bytes: 64,
                    pattern: vec![0; 4],
                },
                D3d12ExecCommand::Dispatch {
                    pso_id: 438400,
                    bindings: vec![
                        slot_tex_srv(
                            tex_b,
                            SHADER_STAGE_COMPUTE_BIT,
                            43841,
                            DXGI_FORMAT_R8G8B8A8_UNORM,
                            D3D12_SRV_DIMENSION_TEXTURE2D,
                        ),
                        slot_sb(uav_b, SHADER_STAGE_COMPUTE_BIT, 43847, 64),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                },
            ],
            "test3_phase1_residency",
        );
        let vals = read_u32_vec(find_rb(&rbs, 43847), 16);
        assert_eq!(vals[3], 1, "tile (0,0) must be resident");
        assert_eq!(vals[7], 0, "tile (1,0) must be unmapped");
        assert_eq!(vals[11], 0, "tile (0,1) must be unmapped");
        assert_eq!(vals[15], 1, "tile (1,1) must be resident");
        Some((cs_pso, tex_b, uav_b))
    } else {
        None
    };

    // Phase 2: Map (1,0) -> (Heap B, 0), Copy tile (0,0) -> (1,0), swap (0,0) <-> (1,1) on Heap A,
    // and leave (0,1) unmapped!
    env.exec
        .update_tile_mappings(
            43841,
            &[(t10, one_tile)],
            Some(43843),
            &[D3d12ExecTileRange {
                flag: D3d12ExecTileRangeFlag::None,
                heap_tile_offset: 0,
                tile_count: 1,
            }],
        )
        .expect("map tile (1,0) to heap B");

    run_batch(
        &mut env.exec,
        &[],
        &[],
        &[],
        &[],
        &[],
        &[D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: 43841,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [tile_w, 0, 0],
            src_id: 43841,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0, 0],
            extent: [tile_w, tile_h, 1],
        }],
        "test3_phase2_copy_tile",
    );

    // Unbind (0,0) and (1,1) before swapping to avoid overlapping aliases.
    env.exec
        .update_tile_mappings(
            43841,
            &[(t00, one_tile), (t11, one_tile)],
            None,
            &[D3d12ExecTileRange {
                flag: D3d12ExecTileRangeFlag::Null,
                heap_tile_offset: 0,
                tile_count: 2,
            }],
        )
        .expect("unbind (0,0) and (1,1)");
    env.exec
        .update_tile_mappings(
            43841,
            &[(t00, one_tile)],
            Some(43842),
            &[D3d12ExecTileRange {
                flag: D3d12ExecTileRangeFlag::None,
                heap_tile_offset: 1,
                tile_count: 1,
            }],
        )
        .expect("remap (0,0) -> (A,1)");
    env.exec
        .update_tile_mappings(
            43841,
            &[(t11, one_tile)],
            Some(43842),
            &[D3d12ExecTileRange {
                flag: D3d12ExecTileRangeFlag::None,
                heap_tile_offset: 0,
                tile_count: 1,
            }],
        )
        .expect("remap (1,1) -> (A,0)");

    // Copy tile mappings into a second reserved 2D texture and verify cache parity.
    env.exec
        .create_reserved_resource(43848, &sparse_kind)
        .expect("create secondary reserved tex2d");
    env.exec
        .copy_tile_mappings(
            43848,
            t00,
            43841,
            t00,
            D3d12ExecTileRegion {
                num_tiles: 4,
                use_box: true,
                width: 2,
                height: 2,
                depth: 1,
            },
        )
        .expect("copy_tile_mappings");
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(43848, 0),
        Some(Some((43842, 1)))
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(43848, 1),
        Some(Some((43843, 0)))
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(43848, 2),
        Some(None)
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(43848, 3),
        Some(Some((43842, 0)))
    );

    // Verify swapped & copied contents via CopyTextureToBuffer on primary sparse texture.
    let rbs_p2 = run_batch(
        &mut env.exec,
        &[],
        &[],
        &[(43846, full_buf_bytes as usize)],
        &[],
        &[],
        &[D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 43846,
            dst_offset: 0,
            row_pitch: full_pitch,
            width: img_w,
            height: img_h,
            src_tex_id: 43841,
            src_mip: 0,
            src_array_slice: 0,
        }],
        "test3_phase2_readback",
    );
    let rb2 = find_rb(&rbs_p2, 43846);
    assert_eq!(
        pixel_rgba8(
            rb2,
            full_pitch as usize,
            (tile_w / 2) as usize,
            (tile_h / 2) as usize
        ),
        color_d,
        "(0,0) must now hold swapped color_d"
    );
    assert_eq!(
        pixel_rgba8(
            rb2,
            full_pitch as usize,
            (tile_w + tile_w / 2) as usize,
            (tile_h / 2) as usize
        ),
        color_a,
        "(1,0) must hold copied color_a on heap B"
    );
    assert_eq!(
        pixel_rgba8(
            rb2,
            full_pitch as usize,
            (tile_w / 2) as usize,
            (tile_h + tile_h / 2) as usize
        ),
        [0, 0, 0, 0],
        "(0,1) must remain null zero"
    );
    assert_eq!(
        pixel_rgba8(
            rb2,
            full_pitch as usize,
            (tile_w + tile_w / 2) as usize,
            (tile_h + tile_h / 2) as usize
        ),
        color_a,
        "(1,1) must now hold swapped color_a"
    );

    if let Some((cs_pso, tex_b, uav_b)) = probe_cs {
        let rbs = run_batch(
            &mut env.exec,
            &[],
            &[],
            &[(43847, 64)],
            &[],
            &[cs_pso],
            &[D3d12ExecCommand::Dispatch {
                pso_id: 438400,
                bindings: vec![
                    slot_tex_srv(
                        tex_b,
                        SHADER_STAGE_COMPUTE_BIT,
                        43841,
                        DXGI_FORMAT_R8G8B8A8_UNORM,
                        D3D12_SRV_DIMENSION_TEXTURE2D,
                    ),
                    slot_sb(uav_b, SHADER_STAGE_COMPUTE_BIT, 43847, 64),
                ],
                x: 1,
                y: 1,
                z: 1,
            }],
            "test3_phase2_residency",
        );
        let vals = read_u32_vec(find_rb(&rbs, 43847), 16);
        assert_eq!(vals[3], 1, "phase2 (0,0) resident");
        assert_eq!(vals[7], 1, "phase2 (1,0) resident");
        assert_eq!(vals[11], 0, "phase2 (0,1) unmapped");
        assert_eq!(vals[15], 1, "phase2 (1,1) resident");
    }
    let _ = t01;
    eprintln!(
        "[entry438] test3 verified: sparse 2D {img_w}x{img_h} ({tile_w}x{tile_h} tiles) phase1 checkerboard + phase2 copy/swap/copy_tile_mappings + residency"
    );
}

// ============================================================================
// Test 4: 32-Frame Async Timeline Ring + Back-to-Back Barrier Stress
// ============================================================================

const TEST4_FILL_CS: &str = r#"
cbuffer FrameParams : register(b0) {
    uint4 frameData;
};
RWTexture2D<float4> dstImg : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 8 || dtid.y >= 8) {
        return;
    }
    uint f = frameData.x;
    uint r = (f * 7u + dtid.x * 29u + 13u) & 0xFFu;
    uint g = (f * 13u + dtid.y * 31u + 53u) & 0xFFu;
    uint b = (f * 19u + (dtid.x ^ dtid.y) * 17u + 97u) & 0xFFu;
    dstImg[dtid.xy] = float4((float)r / 255.0, (float)g / 255.0, (float)b / 255.0, 1.0);
}
"#;

const TEST4_FS_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv = uv;
    return o;
}
"#;

const TEST4_COPY_PS: &str = r#"
Texture2D<float4> srcImg : register(t0);
SamplerState samp0 : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn i) : SV_Target0 {
    return srcImg.SampleLevel(samp0, i.uv, 0.0);
}
"#;

#[test]
fn entry438_multiframe_timeline_ring_barrier_stress_32_frames_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("test4_32frame_ring") else {
        return;
    };

    const FRAMES: u32 = 32;
    const W: u32 = 8;
    const H: u32 = 8;
    const ROW_PITCH: u32 = 256;
    const FRAME_BYTES: usize = (ROW_PITCH * H) as usize;
    const RING_STRIDE: u64 = 256;
    const RING_BYTES: u64 = RING_STRIDE * (FRAMES as u64);
    const RB_BYTES: u64 = (FRAME_BYTES as u64) * (FRAMES as u64);
    const FENCE_ID: u64 = 43890;

    let cs = compile_hlsl_modern_stage(
        "e438_t4_cs",
        TEST4_FILL_CS,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let vs = compile_hlsl_modern_stage(
        "e438_t4_vs",
        TEST4_FS_VS,
        "main",
        "vs_6_6",
        ShaderStage::Vertex,
        0,
    );
    let ps = compile_hlsl_modern_stage(
        "e438_t4_ps",
        TEST4_COPY_PS,
        "main",
        "ps_6_6",
        ShaderStage::Fragment,
        0,
    );

    let cs_cb = find_binding(&cs.bindings, 0, 0);
    let cs_uav = find_binding(&cs.bindings, 10, 0);
    let ps_tex = find_binding(&ps.bindings, 1, 0);
    let ps_smp = find_binding(&ps.bindings, 3, 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 438900,
        cs_spirv: cs.spirv.clone(),
        bindings: cs.bindings.clone(),
    };
    let gfx_pso = make_gfx_pso(
        438901,
        Some(&vs),
        None,
        &ps,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        4,
        false,
        false,
    );

    // Build upload ring buffer containing 32 distinct 256-byte-aligned frame constants.
    let mut ring_upload = vec![0u8; RING_BYTES as usize];
    for f in 0..FRAMES {
        let base = (f as u64 * RING_STRIDE) as usize;
        ring_upload[base..base + 16].copy_from_slice(&u32s_to_bytes(&[f, 0, 0, 0]));
    }

    let resources = vec![
        buf_spec(43891, RING_BYTES, true, false),
        tex2d_spec(43892, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex2dms_spec(43893, W, H, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        tex2d_spec(43894, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        buf_spec(43895, RB_BYTES, false, true),
    ];

    env.exec
        .create_fence(FENCE_ID, 0)
        .expect("create timeline fence");

    // Seed resources and upload ring buffer once.
    env.exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(43891, &ring_upload)],
            &[],
            &[gfx_pso],
            &[cs_pso],
            &[],
            &[],
            &[],
            true,
            None,
        )
        .expect("seed test4 resources");

    let mut steady_slabs = None;
    let mut steady_ubo_bufs = None;
    let mut max_pending_seen = 0usize;

    for f in 0..FRAMES {
        let wait_val = u64::from(f);
        let sig_val = wait_val + 1;
        let cmds = vec![
            // Compute -> UAV barrier -> Graphics -> 4x MSAA Resolve -> Copy Readback
            D3d12ExecCommand::ResourceBarrier {
                resource_id: 43892,
                before: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            },
            D3d12ExecCommand::Dispatch {
                pso_id: 438900,
                bindings: vec![
                    slot_ubo(
                        cs_cb,
                        SHADER_STAGE_COMPUTE_BIT,
                        43891,
                        u64::from(f) * RING_STRIDE,
                        256,
                    ),
                    slot_storage_image(cs_uav, SHADER_STAGE_COMPUTE_BIT, 43892),
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: 43892,
                before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: 43893,
                before: D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
                after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget {
                    resource_id: 43893,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                }],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 438901,
                bindings: vec![
                    slot_tex_srv(
                        ps_tex,
                        SHADER_STAGE_FRAGMENT_BIT,
                        43892,
                        DXGI_FORMAT_R8G8B8A8_UNORM,
                        D3D12_SRV_DIMENSION_TEXTURE2D,
                    ),
                    slot_point_sampler(ps_smp, SHADER_STAGE_FRAGMENT_BIT),
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: 43893,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: 43894,
                before: D3D12_RESOURCE_STATE_COPY_SOURCE,
                after: D3D12_RESOURCE_STATE_RESOLVE_DEST,
            },
            D3d12ExecCommand::ResolveSubresource {
                dst_id: 43894,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [0, 0],
                src_id: 43893,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, 0],
                extent: [W, H],
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: 43894,
                before: D3D12_RESOURCE_STATE_RESOLVE_DEST,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 43895,
                dst_offset: (f as usize * FRAME_BYTES) as u64,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 43894,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &[],
                &[],
                &[],
                &[],
                &[],
                &cmds,
                &[(FENCE_ID, wait_val)],
                &[(FENCE_ID, sig_val)],
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("frame {f} submit failed: {e:?}"));
        let st = env.exec.ring_retirement_stats();
        max_pending_seen = max_pending_seen.max(st.pending_submits);
        if f == 4 {
            steady_slabs = Some((st.active_slab_count, st.resident_slab_bytes));
            steady_ubo_bufs = Some(st.inline_ubo_bufs);
        }
    }

    env.exec
        .fence_wait_cpu(FENCE_ID, u64::from(FRAMES))
        .expect("wait timeline fence 32");
    assert_eq!(
        env.exec.fence_completed_value(FENCE_ID).expect("fence val"),
        u64::from(FRAMES)
    );

    // Final sync drain and readback of all 32 frames at once.
    let final_res = env
        .exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(43895, RB_BYTES as usize)],
            &[],
            &[],
            &[],
            &[],
            &[],
            true,
            None,
        )
        .expect("readback all 32 frames");
    let st_end = env.exec.ring_retirement_stats();
    assert_eq!(st_end.pending_submits, 0, "pending_submits must drain to 0");
    assert_eq!(
        st_end.pending_res_destroys, 0,
        "pending_res_destroys must drain to 0"
    );
    assert_eq!(
        st_end.pending_slab_retires, 0,
        "pending_slab_retires must drain to 0"
    );
    if let Some((s_cnt, s_bytes)) = steady_slabs {
        assert_eq!(
            (st_end.active_slab_count, st_end.resident_slab_bytes),
            (s_cnt, s_bytes),
            "slab memory grew after steady-state frame 4"
        );
    }
    if let Some(ubo_cnt) = steady_ubo_bufs {
        assert_eq!(
            st_end.inline_ubo_bufs, ubo_cnt,
            "inline UBO buffer count grew after steady-state frame 4"
        );
    }

    let rb = find_rb(&final_res.readback_buffers, 43895);
    let mut verified_frames = 0u32;
    for f in 0..FRAMES {
        let base = f as usize * FRAME_BYTES;
        let slice = &rb[base..base + FRAME_BYTES];
        for y in 0..H {
            for x in 0..W {
                let got = pixel_rgba8(slice, ROW_PITCH as usize, x as usize, y as usize);
                let exp = [
                    ((f * 7 + x * 29 + 13) & 0xFF) as u8,
                    ((f * 13 + y * 31 + 53) & 0xFF) as u8,
                    ((f * 19 + (x ^ y) * 17 + 97) & 0xFF) as u8,
                    255u8,
                ];
                assert_eq!(
                    got, exp,
                    "frame {f} pixel ({x},{y}) mismatch: got={got:?} exp={exp:?}"
                );
            }
        }
        verified_frames += 1;
    }
    assert_eq!(verified_frames, FRAMES);
    eprintln!(
        "[entry438] test4 verified: {verified_frames}/32 bit-exact frames max_pending={max_pending_seen} slabs={} bytes={} ubo_bufs={}",
        st_end.active_slab_count, st_end.resident_slab_bytes, st_end.inline_ubo_bufs
    );
    env.exec.destroy_fence(FENCE_ID);
}
