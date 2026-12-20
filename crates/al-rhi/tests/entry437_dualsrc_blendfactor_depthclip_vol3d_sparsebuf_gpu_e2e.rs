//! Entry #437: Live RTX 4060 Ti + WSL Lavapipe GPU E2E suite covering:
//! 1. Dual-source color blending (`SRC1_COLOR`, `INV_SRC1_COLOR`, `SRC1_ALPHA`, `INV_SRC1_ALPHA`),
//!    dynamic `OMSetBlendFactor` (`BLEND_FACTOR` / `INV_BLEND_FACTOR`) switched mid-batch on one
//!    PSO, output-merger `LogicOp` (`XOR`, `AND`, `OR`, `COPY_INVERTED`), and 4x MSAA
//!    `AlphaToCoverageEnable` across alpha levels `0.0 / 0.25 / 0.5 / 0.75 / 1.0`.
//! 2. `DepthClipEnable = false` depth clamping vs `DepthClipEnable = true` clipping for
//!    geometry outside `[0.0, 1.0]` (`z = -0.5` and `z = +1.5`), `FrontCounterClockwise` winding
//!    flip across `CULL_MODE_NONE / FRONT / BACK`, and wireframe (`FILL_MODE_WIREFRAME`) edge
//!    rendering without filling triangle interiors.
//! 3. `Texture3D` (`R16G16B16A16_FLOAT`) per-slice rendering and hardware trilinear filtering at
//!    fractional `(u, v, w)` coordinates (including `w = 0.375`, `0.25`, `0.4375`, `0.5`, `0.75`),
//!    plus 12-face `TextureCubeArray` (2 cubes x 6 faces) per-face rendering and sampling.
//! 4. Sparse / tiled reserved buffer (256 KiB = 4 x 64 KiB tiles): partial heap mapping (tiles 0
//!    and 2 mapped to heap A, tiles 1 and 3 unmapped), unmapped null-tile readback verification,
//!    and live remapping (tile 1 mapped to heap B, tile 0 <-> tile 2 swapped) via
//!    `update_tile_mappings` with bit-exact compute readback.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecInputElement, D3d12ExecLogicOp,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ExecTileCoordinate, D3d12ExecTileRange, D3d12ExecTileRangeFlag, D3d12ExecTileRegion,
    D3d12VkExecutor, D3D12_STANDARD_TILE_SIZE_BYTES,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, compile_hlsl_to_spirv, shift_spirv_bindings,
    validate_spirv, DxbcBindingKind, DxbcSpirvBinding, HlslCompileOptions, ShaderStage, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D12_FILL_MODE_WIREFRAME: u32 = 2;
const D3D12_FILL_MODE_SOLID: u32 = 3;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CULL_MODE_FRONT: u32 = 2;
const D3D12_CULL_MODE_BACK: u32 = 3;

const D3D12_CMP_ALWAYS: u32 = 8;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
const D3D12_BLEND_INV_BLEND_FACTOR: u32 = 15;
const D3D12_BLEND_SRC1_COLOR: u32 = 16;
const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
const D3D12_BLEND_SRC1_ALPHA: u32 = 18;
const D3D12_BLEND_INV_SRC1_ALPHA: u32 = 19;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const FULLSCREEN_TRI_VS: &str = r#"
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

const POS_COL_VS: &str = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 col : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
VsOut main(VsIn v) {
    VsOut o;
    o.pos = v.pos;
    o.col = v.col;
    return o;
}
"#;

const POS_COL_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 main(PsIn i) : SV_Target0 {
    return i.col;
}
"#;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry437_{label}_{nanos}"));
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
            eprintln!("[entry437 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    eprintln!(
        "[entry437] {label}: adapter=`{}` vendor=0x{:04x} dual_src={} logic_op={} depth_clamp={} depth_clip_en={} wire={} sparse_bind={} sparse_res_buf={}",
        info.device_name,
        info.vendor_id,
        vk_dev.supports_dual_src_blend(),
        vk_dev.supports_logic_op(),
        vk_dev.supports_depth_clamp(),
        vk_dev.supports_depth_clip_enable(),
        vk_dev.supports_fill_mode_non_solid(),
        vk_dev.supports_sparse_binding(),
        vk_dev.supports_sparse_residency_buffer(),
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
    vs_inputs: Vec<(String, u32, u32)>,
}

fn compile_hlsl_dxbc_stage(label: &str, source: &str, entry: &str, target: &str) -> CompiledStage {
    let dxbc = compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label}: compile_hlsl_to_dxbc failed ({target}): {e}"));
    let (compiled, _) =
        compile_dxbc_to_spirv(&dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("{label}: DXBC->SPIR-V failed ({target}): {e:?}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: pre-opt validate_spirv failed ({target}): {e:?}"));
    let (words, _) = optimize_spirv_with_stats(compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label}: spv_opt failed ({target}): {e:?}"));
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("{label}: post-opt validate_spirv failed ({target}): {e:?}"));
    let vs_inputs = compiled
        .input_signature
        .iter()
        .map(|s| (s.semantic_name.clone(), s.semantic_index, s.register))
        .collect();
    CompiledStage {
        spirv: words,
        bindings: to_exec_bindings(&compiled.bindings, 0),
        vs_inputs,
    }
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
        vs_inputs: Vec::new(),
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

fn tex2d_rtv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn pos_col_elements() -> Vec<D3d12ExecInputElement> {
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
    ]
}

fn default_gfx_pso(
    id: u64,
    vs: &CompiledStage,
    ps: &CompiledStage,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut bindings = vs.bindings.clone();
    for b in &ps.bindings {
        if !bindings.iter().any(|e| e.spirv_binding == b.spirv_binding) {
            bindings.push(*b);
        }
    }
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs.spirv.clone(),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps.spirv.clone()),
        bindings,
        vs_inputs: vs.vs_inputs.clone(),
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
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn push_vertex(dst: &mut Vec<f32>, pos: [f32; 4], col: [f32; 4]) {
    dst.extend_from_slice(&pos);
    dst.extend_from_slice(&col);
}

fn push_quad(dst: &mut Vec<f32>, x0: f32, y0: f32, x1: f32, y1: f32, z: f32, col: [f32; 4]) {
    push_vertex(dst, [x0, y0, z, 1.0], col);
    push_vertex(dst, [x1, y0, z, 1.0], col);
    push_vertex(dst, [x1, y1, z, 1.0], col);
    push_vertex(dst, [x0, y0, z, 1.0], col);
    push_vertex(dst, [x1, y1, z, 1.0], col);
    push_vertex(dst, [x0, y1, z, 1.0], col);
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32s_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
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

fn pixel_rgba8(bytes: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn assert_rgba8_near(label: &str, got: [u8; 4], expected: [u8; 4], tol: u8) {
    for ch in 0..4 {
        let diff = got[ch].abs_diff(expected[ch]);
        assert!(
            diff <= tol,
            "{label}: ch={ch} got={got:?} expected={expected:?} diff={diff} > tol={tol}"
        );
    }
}

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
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

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, b)| b.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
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

fn slot_sampler(
    b: D3d12ExecShaderBindingSpec,
    stages: u32,
    filter: u32,
    max_lod: f32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: b.spirv_binding,
        kind: b.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u: D3D12_ADDRESS_MODE_CLAMP,
            address_v: D3D12_ADDRESS_MODE_CLAMP,
            address_w: D3D12_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 0,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod,
        },
    }
}

fn slot_tex_srv(
    b: D3d12ExecShaderBindingSpec,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
    view_dimension: u32,
    first_array_slice: u32,
    array_size: u32,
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
            first_array_slice,
            array_size,
        },
    }
}

// ============================================================================
// Test 1: Dual-Source Blending + Dynamic BlendFactor + LogicOp + Alpha-to-Coverage MSAA 4x
// ============================================================================

#[test]
fn entry437_dualsrc_blendfactor_logicop_alpha2cov_msaa4x_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("test1_blend_logic_a2c") else {
        return;
    };
    let dual_src_ok = env.exec.vk_device().supports_dual_src_blend();
    let logic_op_ok = env.exec.vk_device().supports_logic_op();
    assert!(
        dual_src_ok,
        "adapter `{}` missing dualSrcBlend",
        env.info.device_name
    );
    assert!(
        logic_op_ok,
        "adapter `{}` missing logicOp",
        env.info.device_name
    );

    const W: u32 = 80;
    const H: u32 = 16;
    const PITCH: u32 = 512; // 80 * 4 = 320, rounded up to 256 alignment

    let dual_ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
struct DualOut {
    float4 src0 : SV_Target0;
    float4 src1 : SV_Target1;
};
DualOut main(PsIn i) {
    DualOut o;
    // src0 is the primary tint, src1 carries per-channel blend weights and alpha coverage.
    o.src0 = float4(0.80, 0.40, 0.20, 0.90);
    o.src1 = i.col;
    return o;
}
"#;

    let vs = compile_hlsl_dxbc_stage("e437_vs", POS_COL_VS, "main", "vs_5_1");
    let dual_ps = compile_hlsl_dxbc_stage("e437_dual_ps", dual_ps_hlsl, "main", "ps_5_1");
    let solid_ps = compile_hlsl_dxbc_stage("e437_solid_ps", POS_COL_PS, "main", "ps_5_1");

    // 1A: Dual-source blending (left half: SRC1_COLOR/INV_SRC1_COLOR, right half: SRC1_ALPHA/INV_SRC1_ALPHA)
    let mut pso_dual_col = default_gfx_pso(
        43710,
        &vs,
        &dual_ps,
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_dual_col.blend_enable[0] = true;
    pso_dual_col.src_blend[0] = D3D12_BLEND_SRC1_COLOR;
    pso_dual_col.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
    pso_dual_col.src_blend_alpha[0] = D3D12_BLEND_SRC1_ALPHA;
    pso_dual_col.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;

    let mut pso_dual_alpha = default_gfx_pso(
        43711,
        &vs,
        &dual_ps,
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_dual_alpha.blend_enable[0] = true;
    pso_dual_alpha.src_blend[0] = D3D12_BLEND_SRC1_ALPHA;
    pso_dual_alpha.dst_blend[0] = D3D12_BLEND_INV_SRC1_ALPHA;
    pso_dual_alpha.src_blend_alpha[0] = D3D12_BLEND_SRC1_ALPHA;
    pso_dual_alpha.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;

    // 1B: Dynamic OMSetBlendFactor on one PSO (left/right quads use different blend constants)
    let mut pso_bf = default_gfx_pso(
        43712,
        &vs,
        &solid_ps,
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_bf.blend_enable[0] = true;
    pso_bf.src_blend[0] = D3D12_BLEND_BLEND_FACTOR;
    pso_bf.dst_blend[0] = D3D12_BLEND_INV_BLEND_FACTOR;
    pso_bf.src_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_bf.dst_blend_alpha[0] = D3D12_BLEND_ZERO;

    // 1C: LogicOp PSOs (XOR, AND, OR, COPY_INVERTED)
    let pso_xor = default_gfx_pso(
        43713,
        &vs,
        &solid_ps,
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let pso_and = default_gfx_pso(
        43714,
        &vs,
        &solid_ps,
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let pso_or = default_gfx_pso(
        43715,
        &vs,
        &solid_ps,
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let pso_cinv = default_gfx_pso(
        43716,
        &vs,
        &solid_ps,
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    env.exec.set_graphics_pso_ext(
        43713,
        D3d12ExecGraphicsPsoExt::default().with_logic_op(true, D3d12ExecLogicOp::Xor),
    );
    env.exec.set_graphics_pso_ext(
        43714,
        D3d12ExecGraphicsPsoExt::default().with_logic_op(true, D3d12ExecLogicOp::And),
    );
    env.exec.set_graphics_pso_ext(
        43715,
        D3d12ExecGraphicsPsoExt::default().with_logic_op(true, D3d12ExecLogicOp::Or),
    );
    env.exec.set_graphics_pso_ext(
        43716,
        D3d12ExecGraphicsPsoExt::default().with_logic_op(true, D3d12ExecLogicOp::CopyInverted),
    );

    // 1D: Alpha-to-coverage 4x MSAA PSO
    let mut pso_a2c = default_gfx_pso(
        43717,
        &vs,
        &solid_ps,
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_a2c.sample_count = 4;
    pso_a2c.alpha_to_coverage_enable = true;

    let src1_val = [0.25_f32, 0.50, 0.75, 0.40];
    let bf_left = [0.25_f32, 0.50, 0.75, 1.0];
    let bf_right = [0.80_f32, 0.20, 0.40, 1.0];
    let dst_dual = [0.20_f32, 0.60, 0.80, 0.50];
    let logic_dst_u8 = [0xAA_u8, 0xCC, 0xF0, 0xFF];
    let logic_src_u8 = [0x55_u8, 0xAA, 0x0F, 0xFF];
    let logic_dst = logic_dst_u8.map(|b| f32::from(b) / 255.0);
    let logic_src = logic_src_u8.map(|b| f32::from(b) / 255.0);

    let mut verts: Vec<f32> = Vec::new();
    // [0..6]: Dual-source left quad (NDC x in [-1, 0])
    push_quad(&mut verts, -1.0, -1.0, 0.0, 1.0, 0.0, src1_val);
    // [6..12]: Dual-source right quad (NDC x in [0, 1])
    push_quad(&mut verts, 0.0, -1.0, 1.0, 1.0, 0.0, src1_val);
    // [12..18]: Dynamic BlendFactor left quad
    let bf_src = [1.0_f32, 0.80, 0.60, 1.0];
    push_quad(&mut verts, -1.0, -1.0, 0.0, 1.0, 0.0, bf_src);
    // [18..24]: Dynamic BlendFactor right quad
    push_quad(&mut verts, 0.0, -1.0, 1.0, 1.0, 0.0, bf_src);
    // [24..48]: 4 LogicOp quads (each spans 1/4 width)
    for i in 0..4 {
        let x0 = -1.0 + i as f32 * 0.5;
        let x1 = x0 + 0.5;
        push_quad(&mut verts, x0, -1.0, x1, 1.0, 0.0, logic_src);
    }
    // [48..78]: 5 alpha-to-coverage strips (alpha = 0.0, 0.25, 0.5, 0.75, 1.0)
    let a2c_alphas = [0.0_f32, 0.25, 0.50, 0.75, 1.0];
    for (i, &a) in a2c_alphas.iter().enumerate() {
        let x0 = -1.0 + i as f32 * 0.4;
        let x1 = x0 + 0.4;
        push_quad(&mut verts, x0, -1.0, x1, 1.0, 0.0, [1.0, 1.0, 1.0, a]);
    }
    let vb_bytes = f32s_to_bytes(&verts);

    let rb_bytes = (PITCH * H) as usize;
    let resources = vec![
        buf_spec(43701, vb_bytes.len() as u64, true, false),
        tex2d_rtv_spec(43702, W, H, DXGI_FORMAT_R8G8B8A8_UNORM), // dual-src RT
        tex2d_rtv_spec(43703, W, H, DXGI_FORMAT_R8G8B8A8_UNORM), // blend-factor RT
        tex2d_rtv_spec(43704, W, H, DXGI_FORMAT_R8G8B8A8_UNORM), // logic-op RT
        D3d12ExecResourceSpec {
            id: 43705,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W,
                height: H,
                mip_levels: 1,
                sample_count: 4,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        tex2d_rtv_spec(43706, W, H, DXGI_FORMAT_R8G8B8A8_UNORM), // MSAA resolve RT
        buf_spec(43707, rb_bytes as u64, false, true),
        buf_spec(43708, rb_bytes as u64, false, true),
        buf_spec(43709, rb_bytes as u64, false, true),
        buf_spec(43719, rb_bytes as u64, false, true),
    ];

    let full_vp = vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]];
    let full_sc = vec![[0, 0, W as i32, H as i32]];
    let cmds = vec![
        D3d12ExecCommand::SetViewports(full_vp),
        D3d12ExecCommand::SetScissors(full_sc),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(43701, 0, 32)],
        },
        // 1A: Dual-source blend
        D3d12ExecCommand::ClearRtv {
            resource_id: 43702,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: dst_dual,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(43702, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 43710,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 43711,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // 1B: Dynamic BlendFactor switched mid-pass on the same PSO
        D3d12ExecCommand::ClearRtv {
            resource_id: 43703,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: dst_dual,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(43703, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetBlendFactor(bf_left),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 43712,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        D3d12ExecCommand::SetBlendFactor(bf_right),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 43712,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        // 1C: LogicOp XOR, AND, OR, COPY_INVERTED
        D3d12ExecCommand::ClearRtv {
            resource_id: 43704,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: logic_dst,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(43704, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 43713,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 43714,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 30,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 43715,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 36,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 43716,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 42,
            first_instance: 0,
        },
        // 1D: Alpha-to-coverage 4x MSAA -> ResolveSubresource
        D3d12ExecCommand::ClearRtv {
            resource_id: 43705,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(43705, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 43717,
            bindings: Vec::new(),
            vertex_count: 30,
            instance_count: 1,
            first_vertex: 48,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: 43706,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 43705,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        // Readbacks
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 43707,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: 43702,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 43708,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: 43703,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 43709,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: 43704,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 43719,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: 43706,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rbs = run_batch(
        &mut env.exec,
        &resources,
        &[(43701, vb_bytes.as_slice())],
        &[
            (43707, rb_bytes),
            (43708, rb_bytes),
            (43709, rb_bytes),
            (43719, rb_bytes),
        ],
        &[
            pso_dual_col,
            pso_dual_alpha,
            pso_bf,
            pso_xor,
            pso_and,
            pso_or,
            pso_cinv,
            pso_a2c,
        ],
        &[],
        &cmds,
        "entry437_test1",
    );

    // Verify 1A: Dual-source blending
    let dual_bytes = find_rb(&rbs, 43707);
    let src0 = [0.80_f32, 0.40, 0.20, 0.90];
    let exp_dual_col = [
        to_u8(src0[0] * src1_val[0] + dst_dual[0] * (1.0 - src1_val[0])),
        to_u8(src0[1] * src1_val[1] + dst_dual[1] * (1.0 - src1_val[1])),
        to_u8(src0[2] * src1_val[2] + dst_dual[2] * (1.0 - src1_val[2])),
        to_u8(src0[3] * src1_val[3] + dst_dual[3] * (1.0 - src1_val[3])),
    ];
    let exp_dual_alpha = [
        to_u8(src0[0] * src1_val[3] + dst_dual[0] * (1.0 - src1_val[3])),
        to_u8(src0[1] * src1_val[3] + dst_dual[1] * (1.0 - src1_val[3])),
        to_u8(src0[2] * src1_val[3] + dst_dual[2] * (1.0 - src1_val[3])),
        to_u8(src0[3] * src1_val[3] + dst_dual[3] * (1.0 - src1_val[3])),
    ];
    let got_dual_col = pixel_rgba8(dual_bytes, PITCH as usize, 20, 8);
    let got_dual_alpha = pixel_rgba8(dual_bytes, PITCH as usize, 60, 8);
    assert_rgba8_near("dual_src_color", got_dual_col, exp_dual_col, 2);
    assert_rgba8_near("dual_src_alpha", got_dual_alpha, exp_dual_alpha, 2);

    // Verify 1B: Dynamic BlendFactor
    let bf_bytes = find_rb(&rbs, 43708);
    let exp_bf_left = [
        to_u8(bf_src[0] * bf_left[0] + dst_dual[0] * (1.0 - bf_left[0])),
        to_u8(bf_src[1] * bf_left[1] + dst_dual[1] * (1.0 - bf_left[1])),
        to_u8(bf_src[2] * bf_left[2] + dst_dual[2] * (1.0 - bf_left[2])),
        to_u8(bf_src[3]),
    ];
    let exp_bf_right = [
        to_u8(bf_src[0] * bf_right[0] + dst_dual[0] * (1.0 - bf_right[0])),
        to_u8(bf_src[1] * bf_right[1] + dst_dual[1] * (1.0 - bf_right[1])),
        to_u8(bf_src[2] * bf_right[2] + dst_dual[2] * (1.0 - bf_right[2])),
        to_u8(bf_src[3]),
    ];
    let got_bf_left = pixel_rgba8(bf_bytes, PITCH as usize, 20, 8);
    let got_bf_right = pixel_rgba8(bf_bytes, PITCH as usize, 60, 8);
    assert_rgba8_near("blend_factor_left", got_bf_left, exp_bf_left, 2);
    assert_rgba8_near("blend_factor_right", got_bf_right, exp_bf_right, 2);

    // Verify 1C: LogicOp XOR, AND, OR, COPY_INVERTED
    let logic_bytes = find_rb(&rbs, 43709);
    let exp_xor: [u8; 4] = std::array::from_fn(|c| logic_src_u8[c] ^ logic_dst_u8[c]);
    let exp_and: [u8; 4] = std::array::from_fn(|c| logic_src_u8[c] & logic_dst_u8[c]);
    let exp_or: [u8; 4] = std::array::from_fn(|c| logic_src_u8[c] | logic_dst_u8[c]);
    let exp_cinv: [u8; 4] = std::array::from_fn(|c| !logic_src_u8[c]);
    let got_xor = pixel_rgba8(logic_bytes, PITCH as usize, 10, 8);
    let got_and = pixel_rgba8(logic_bytes, PITCH as usize, 30, 8);
    let got_or = pixel_rgba8(logic_bytes, PITCH as usize, 50, 8);
    let got_cinv = pixel_rgba8(logic_bytes, PITCH as usize, 70, 8);
    assert_rgba8_near("logic_op_xor", got_xor, exp_xor, 1);
    assert_rgba8_near("logic_op_and", got_and, exp_and, 1);
    assert_rgba8_near("logic_op_or", got_or, exp_or, 1);
    assert_rgba8_near("logic_op_copy_inverted", got_cinv, exp_cinv, 1);

    // Verify 1D: Alpha-to-coverage 4x MSAA (average across interior of each 16x16 strip)
    let a2c_bytes = find_rb(&rbs, 43719);
    let mut strip_avgs = [0.0_f32; 5];
    for (s, avg) in strip_avgs.iter_mut().enumerate() {
        let x_start = s * 16 + 2;
        let x_end = s * 16 + 14;
        let mut sum = 0u32;
        let mut count = 0u32;
        for y in 2..14 {
            for x in x_start..x_end {
                let p = pixel_rgba8(a2c_bytes, PITCH as usize, x, y);
                sum += u32::from(p[0]);
                count += 1;
            }
        }
        *avg = sum as f32 / count as f32;
    }
    eprintln!(
        "[entry437 test1] adapter=`{}` dual_col={got_dual_col:?} dual_alpha={got_dual_alpha:?} bf_l={got_bf_left:?} bf_r={got_bf_right:?} xor={got_xor:?} and={got_and:?} or={got_or:?} cinv={got_cinv:?} a2c_avgs={strip_avgs:?}",
        env.info.device_name
    );
    assert!(
        strip_avgs[0] < 1.0,
        "a2c alpha=0.0 must be 0, got {}",
        strip_avgs[0]
    );
    assert!(
        strip_avgs[4] > 254.0,
        "a2c alpha=1.0 must be 255, got {}",
        strip_avgs[4]
    );
    let exp_cov = [0.0_f32, 63.75, 127.5, 191.25, 255.0];
    for i in 1..4 {
        assert!(
            strip_avgs[i] > strip_avgs[i - 1],
            "a2c coverage must increase monotonically: {strip_avgs:?}"
        );
        assert!(
            (strip_avgs[i] - exp_cov[i]).abs() <= 20.0,
            "a2c strip {i} avg={} far from expected {} ({strip_avgs:?})",
            strip_avgs[i],
            exp_cov[i]
        );
    }
    assert!(
        strip_avgs[4] > strip_avgs[3],
        "a2c coverage must reach max at 1.0: {strip_avgs:?}"
    );
}

// ============================================================================
// Test 2: DepthClipEnable=false Clamping + FrontCounterClockwise Winding & Cull + Wireframe
// ============================================================================

#[test]
fn entry437_depthclip_winding_cull_wireframe_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("test2_depthclip_winding_wire") else {
        return;
    };
    assert!(
        env.exec.vk_device().supports_depth_clamp(),
        "adapter `{}` missing depthClamp",
        env.info.device_name
    );
    assert!(
        env.exec.vk_device().supports_fill_mode_non_solid(),
        "adapter `{}` missing fillModeNonSolid",
        env.info.device_name
    );

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = 256;

    let vs = compile_hlsl_dxbc_stage("e437_t2_vs", POS_COL_VS, "main", "vs_5_1");
    let ps = compile_hlsl_dxbc_stage("e437_t2_ps", POS_COL_PS, "main", "ps_5_1");

    let depth_read_cs_hlsl = r#"
Texture2D<float> gDepth : register(t0);
RWStructuredBuffer<float> gOut : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < 64 && tid.y < 64) {
        gOut[tid.y * 64 + tid.x] = gDepth.Load(int3(tid.x, tid.y, 0));
    }
}
"#;
    let depth_cs = compile_hlsl_modern_stage(
        "e437_depth_cs",
        depth_read_cs_hlsl,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_depth_t0 = find_binding(&depth_cs.bindings, 1, 0);
    let b_depth_u0 = find_binding(&depth_cs.bindings, 4, 0);

    // DepthClipEnable = true (depth_clamp_enable = false)
    let mut pso_clip = default_gfx_pso(
        43720,
        &vs,
        &ps,
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_clip.depth_enable = true;
    pso_clip.depth_write = true;
    pso_clip.depth_func = D3D12_CMP_ALWAYS;
    pso_clip.dsv_format = DXGI_FORMAT_D32_FLOAT;
    pso_clip.depth_clamp_enable = false;

    // DepthClipEnable = false (depth_clamp_enable = true)
    let mut pso_clamp = pso_clip.clone();
    pso_clamp.id = 43721;
    pso_clamp.depth_clamp_enable = true;

    // Winding + cull mode matrix: (front_ccw, cull_mode)
    let make_cull_pso = |id: u64, front_ccw: bool, cull_mode: u32| {
        let mut p = default_gfx_pso(id, &vs, &ps, pos_col_elements(), DXGI_FORMAT_R8G8B8A8_UNORM);
        p.front_ccw = front_ccw;
        p.cull_mode = cull_mode;
        p
    };
    let pso_cw_back = make_cull_pso(43722, false, D3D12_CULL_MODE_BACK);
    let pso_cw_front = make_cull_pso(43723, false, D3D12_CULL_MODE_FRONT);
    let pso_ccw_back = make_cull_pso(43724, true, D3D12_CULL_MODE_BACK);
    let pso_ccw_front = make_cull_pso(43725, true, D3D12_CULL_MODE_FRONT);

    // Wireframe PSO
    let mut pso_wire = default_gfx_pso(
        43726,
        &vs,
        &ps,
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_wire.fill_mode = D3D12_FILL_MODE_WIREFRAME;

    let mut verts: Vec<f32> = Vec::new();
    // [0..6]: z = -0.5 (behind near plane), left third x in [-1.0, -0.33]
    push_quad(
        &mut verts,
        -1.0,
        -1.0,
        -0.33,
        1.0,
        -0.5,
        [1.0, 0.0, 0.0, 1.0],
    );
    // [6..12]: z = +1.5 (beyond far plane), middle third x in [-0.33, 0.33]
    push_quad(
        &mut verts,
        -0.33,
        -1.0,
        0.33,
        1.0,
        1.5,
        [0.0, 1.0, 0.0, 1.0],
    );
    // [12..18]: z = +0.25 (inside [0,1]), right third x in [0.33, 1.0]
    push_quad(&mut verts, 0.33, -1.0, 1.0, 1.0, 0.25, [0.0, 0.0, 1.0, 1.0]);

    // [18..24]: Two large triangles with OPPOSITE winding.
    // Left half triangle A (red)
    push_vertex(&mut verts, [-0.9, -0.8, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
    push_vertex(&mut verts, [-0.1, -0.8, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
    push_vertex(&mut verts, [-0.5, 0.8, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
    // Right half triangle B (green) - reversed winding order
    push_vertex(&mut verts, [0.1, -0.8, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
    push_vertex(&mut verts, [0.5, 0.8, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
    push_vertex(&mut verts, [0.9, -0.8, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);

    // [24..27]: Large centered triangle for wireframe fill mode
    push_vertex(&mut verts, [-0.8, -0.8, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]);
    push_vertex(&mut verts, [0.8, -0.8, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]);
    push_vertex(&mut verts, [0.0, 0.8, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]);

    let vb_bytes = f32s_to_bytes(&verts);
    let rb_color_len = (PITCH * H) as usize;
    let rb_depth_len = (W * H * 4) as usize;

    let resources = vec![
        buf_spec(43730, vb_bytes.len() as u64, true, false),
        tex2d_rtv_spec(43731, W, H, DXGI_FORMAT_R8G8B8A8_UNORM), // clip color
        tex2d_rtv_spec(43732, W, H, DXGI_FORMAT_R8G8B8A8_UNORM), // clamp color
        D3d12ExecResourceSpec {
            id: 43733,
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
            id: 43734,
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
        tex2d_rtv_spec(43735, W, H, DXGI_FORMAT_R8G8B8A8_UNORM), // cw back
        tex2d_rtv_spec(43736, W, H, DXGI_FORMAT_R8G8B8A8_UNORM), // cw front
        tex2d_rtv_spec(43737, W, H, DXGI_FORMAT_R8G8B8A8_UNORM), // ccw back
        tex2d_rtv_spec(43738, W, H, DXGI_FORMAT_R8G8B8A8_UNORM), // ccw front
        tex2d_rtv_spec(43739, W, H, DXGI_FORMAT_R8G8B8A8_UNORM), // wireframe
        buf_spec(43740, rb_color_len as u64, false, true),
        buf_spec(43741, rb_color_len as u64, false, true),
        buf_spec(43742, rb_depth_len as u64, false, true),
        buf_spec(43743, rb_depth_len as u64, false, true),
        buf_spec(43744, rb_color_len as u64, false, true),
        buf_spec(43745, rb_color_len as u64, false, true),
        buf_spec(43746, rb_color_len as u64, false, true),
        buf_spec(43747, rb_color_len as u64, false, true),
        buf_spec(43748, rb_color_len as u64, false, true),
    ];

    let vp = vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]];
    let sc = vec![[0, 0, W as i32, H as i32]];
    let mut cmds = vec![
        D3d12ExecCommand::SetViewports(vp),
        D3d12ExecCommand::SetScissors(sc),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(43730, 0, 32)],
        },
        // Clip pass
        D3d12ExecCommand::ClearRtv {
            resource_id: 43731,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 43733,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 0.5,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(43731, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(43733, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 43720,
            bindings: Vec::new(),
            vertex_count: 18,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Clamp pass
        D3d12ExecCommand::ClearRtv {
            resource_id: 43732,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 43734,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 0.5,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(43732, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(43734, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 43721,
            bindings: Vec::new(),
            vertex_count: 18,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];

    // 4 winding/cull passes
    for (rt_id, pso_id) in [
        (43735_u64, 43722_u64),
        (43736, 43723),
        (43737, 43724),
        (43738, 43725),
    ] {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        });
    }

    // Wireframe pass
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: 43739,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(43739, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 43726,
        bindings: Vec::new(),
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 24,
        first_instance: 0,
    });

    // Compute readbacks for both depth targets
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 43729,
        bindings: vec![
            slot_tex_srv(
                b_depth_t0,
                SHADER_STAGE_COMPUTE_BIT,
                43733,
                DXGI_FORMAT_R32_FLOAT,
                D3D12_SRV_DIMENSION_TEXTURE2D,
                0,
                1,
            ),
            slot_sb(
                b_depth_u0,
                SHADER_STAGE_COMPUTE_BIT,
                43742,
                rb_depth_len as u64,
            ),
        ],
        x: 8,
        y: 8,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 43729,
        bindings: vec![
            slot_tex_srv(
                b_depth_t0,
                SHADER_STAGE_COMPUTE_BIT,
                43734,
                DXGI_FORMAT_R32_FLOAT,
                D3D12_SRV_DIMENSION_TEXTURE2D,
                0,
                1,
            ),
            slot_sb(
                b_depth_u0,
                SHADER_STAGE_COMPUTE_BIT,
                43743,
                rb_depth_len as u64,
            ),
        ],
        x: 8,
        y: 8,
        z: 1,
    });

    for (src_tex_id, dst_buf_id) in [
        (43731_u64, 43740_u64),
        (43732, 43741),
        (43735, 43744),
        (43736, 43745),
        (43737, 43746),
        (43738, 43747),
        (43739, 43748),
    ] {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 43729,
        cs_spirv: depth_cs.spirv,
        bindings: depth_cs.bindings,
    };

    let rbs = run_batch(
        &mut env.exec,
        &resources,
        &[(43730, vb_bytes.as_slice())],
        &[
            (43740, rb_color_len),
            (43741, rb_color_len),
            (43742, rb_depth_len),
            (43743, rb_depth_len),
            (43744, rb_color_len),
            (43745, rb_color_len),
            (43746, rb_color_len),
            (43747, rb_color_len),
            (43748, rb_color_len),
        ],
        &[
            pso_clip,
            pso_clamp,
            pso_cw_back,
            pso_cw_front,
            pso_ccw_back,
            pso_ccw_front,
            pso_wire,
        ],
        &[cs_pso],
        &cmds,
        "entry437_test2",
    );

    // 2A: DepthClipEnable = true vs false
    let clip_c = find_rb(&rbs, 43740);
    let clamp_c = find_rb(&rbs, 43741);
    let clip_d = read_f32_vec(find_rb(&rbs, 43742), (W * H) as usize);
    let clamp_d = read_f32_vec(find_rb(&rbs, 43743), (W * H) as usize);
    let d_at = |d: &[f32], x: usize, y: usize| d[y * W as usize + x];

    // Clip pass: z=-0.5 and z=+1.5 must be clipped (black color, depth=0.5); z=0.25 rendered
    assert_eq!(
        pixel_rgba8(clip_c, PITCH as usize, 10, 32),
        [0, 0, 0, 255],
        "clip z=-0.5 must be clipped"
    );
    assert_eq!(
        pixel_rgba8(clip_c, PITCH as usize, 32, 32),
        [0, 0, 0, 255],
        "clip z=+1.5 must be clipped"
    );
    assert_eq!(
        pixel_rgba8(clip_c, PITCH as usize, 54, 32),
        [0, 0, 255, 255],
        "clip z=0.25 must render"
    );
    assert!((d_at(&clip_d, 10, 32) - 0.5).abs() < 1e-4);
    assert!((d_at(&clip_d, 32, 32) - 0.5).abs() < 1e-4);
    assert!((d_at(&clip_d, 54, 32) - 0.25).abs() < 1e-4);

    // Clamp pass: z=-0.5 clamps to 0.0, z=+1.5 clamps to 1.0, z=0.25 writes 0.25
    assert_eq!(
        pixel_rgba8(clamp_c, PITCH as usize, 10, 32),
        [255, 0, 0, 255],
        "clamp z=-0.5 must render"
    );
    assert_eq!(
        pixel_rgba8(clamp_c, PITCH as usize, 32, 32),
        [0, 255, 0, 255],
        "clamp z=+1.5 must render"
    );
    assert_eq!(
        pixel_rgba8(clamp_c, PITCH as usize, 54, 32),
        [0, 0, 255, 255],
        "clamp z=0.25 must render"
    );
    assert!(
        (d_at(&clamp_d, 10, 32) - 0.0).abs() < 1e-4,
        "z=-0.5 must clamp depth to 0.0, got {}",
        d_at(&clamp_d, 10, 32)
    );
    assert!(
        (d_at(&clamp_d, 32, 32) - 1.0).abs() < 1e-4,
        "z=+1.5 must clamp depth to 1.0, got {}",
        d_at(&clamp_d, 32, 32)
    );
    assert!(
        (d_at(&clamp_d, 54, 32) - 0.25).abs() < 1e-4,
        "z=0.25 must write depth 0.25, got {}",
        d_at(&clamp_d, 54, 32)
    );

    // 2B: Winding & cull mode flips
    let sample_pair = |rb_id: u64| {
        let b = find_rb(&rbs, rb_id);
        let left_lit = pixel_rgba8(b, PITCH as usize, 16, 36)[0] > 200;
        let right_lit = pixel_rgba8(b, PITCH as usize, 48, 36)[1] > 200;
        (left_lit, right_lit)
    };
    let cw_back = sample_pair(43744);
    let cw_front = sample_pair(43745);
    let ccw_back = sample_pair(43746);
    let ccw_front = sample_pair(43747);
    assert_ne!(
        cw_back.0, cw_back.1,
        "cw_back must show exactly one face: {cw_back:?}"
    );
    assert_eq!(
        cw_front,
        (!cw_back.0, !cw_back.1),
        "cw_front must be exact inverse of cw_back"
    );
    assert_eq!(
        ccw_back,
        (!cw_back.0, !cw_back.1),
        "ccw_back must flip visible faces relative to cw_back"
    );
    assert_eq!(
        ccw_front, cw_back,
        "ccw_front must match cw_back (double flip)"
    );

    // 2C: Wireframe fill mode
    let wire_b = find_rb(&rbs, 43748);
    let mut lit_count = 0usize;
    for y in 0..H as usize {
        for x in 0..W as usize {
            let p = pixel_rgba8(wire_b, PITCH as usize, x, y);
            if p[0] > 128 && p[1] > 128 {
                lit_count += 1;
            }
        }
    }
    let interior_px = pixel_rgba8(wire_b, PITCH as usize, 32, 38);
    eprintln!(
        "[entry437 test2] adapter=`{}` cw_back={cw_back:?} cw_front={cw_front:?} ccw_back={ccw_back:?} ccw_front={ccw_front:?} wire_lit={lit_count} wire_interior={interior_px:?}",
        env.info.device_name
    );
    assert_eq!(
        interior_px,
        [0, 0, 0, 255],
        "wireframe interior must remain clear black"
    );
    assert!(
        lit_count > 40 && lit_count < 450,
        "wireframe must draw triangle edges without filling interior, lit_count={lit_count}"
    );
}

// ============================================================================
// Test 3: 3D Volume Texture Slice Rendering & Trilinear Filtering + 12-Face CubeArray
// ============================================================================

#[test]
fn entry437_vol3d_trilinear_and_cubearray12_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("test3_vol3d_cubearr") else {
        return;
    };

    const VOL_W: u32 = 16;
    const VOL_H: u32 = 16;
    const VOL_D: u32 = 4;
    const CUBE_SZ: u32 = 16;

    // Non-linear Z slice values so hardware trilinear interpolation is unmistakable.
    let slice_z_vals = [0.0_f32, 0.25, 0.75, 1.0];

    let vs_fs = compile_hlsl_modern_stage(
        "e437_fs_vs",
        FULLSCREEN_TRI_VS,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let vol_fill_ps_hlsl = r#"
cbuffer SliceCB : register(b0) {
    float gSliceVal;
    float3 _pad;
};
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn i) : SV_Target0 {
    return float4(i.uv.x, i.uv.y, gSliceVal, 1.0);
}
"#;
    let vol_fill_ps = compile_hlsl_modern_stage(
        "e437_vol_fill_ps",
        vol_fill_ps_hlsl,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        0,
    );
    let b_vol_cb = find_binding(&vol_fill_ps.bindings, 0, 0);

    let cube_fill_ps_hlsl = r#"
cbuffer FaceCB : register(b0) {
    float4 gFaceColor;
};
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn i) : SV_Target0 {
    return gFaceColor;
}
"#;
    let cube_fill_ps = compile_hlsl_modern_stage(
        "e437_cube_fill_ps",
        cube_fill_ps_hlsl,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        0,
    );
    let b_cube_cb = find_binding(&cube_fill_ps.bindings, 0, 0);

    // Compute shader to sample Texture3D with hardware trilinear filtering
    let vol_sample_cs_hlsl = r#"
Texture3D<float4> gVol : register(t0);
SamplerState gLinSamp : register(s0);
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float3 coords[8];
    coords[0] = float3(0.5, 0.5, 0.125);   // exact slice 0 center
    coords[1] = float3(0.5, 0.5, 0.375);   // exact slice 1 center
    coords[2] = float3(0.5, 0.5, 0.625);   // exact slice 2 center
    coords[3] = float3(0.5, 0.5, 0.875);   // exact slice 3 center
    coords[4] = float3(0.25, 0.75, 0.25);  // 50/50 between slice 0 & 1, fractional XY
    coords[5] = float3(0.625, 0.375, 0.5); // 50/50 between slice 1 & 2, fractional XY
    coords[6] = float3(0.3, 0.7, 0.4375);  // 75% slice 1 + 25% slice 2
    coords[7] = float3(0.8, 0.2, 0.75);    // 50/50 between slice 2 & 3
    gOut[tid.x] = gVol.SampleLevel(gLinSamp, coords[tid.x], 0.0);
}
"#;
    let vol_sample_cs = compile_hlsl_modern_stage(
        "e437_vol_sample_cs",
        vol_sample_cs_hlsl,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_vol_t0 = find_binding(&vol_sample_cs.bindings, 1, 0);
    let b_vol_s0 = find_binding(&vol_sample_cs.bindings, 3, 0);
    let b_vol_u0 = find_binding(&vol_sample_cs.bindings, 4, 0);

    // Compute shader to sample all 12 faces of TextureCubeArray (2 cubes x 6 faces)
    let cube_sample_cs_hlsl = r#"
TextureCubeArray<float4> gCubes : register(t0);
SamplerState gPtSamp : register(s0);
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(12, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint cubeIdx = tid.x / 6;
    uint face = tid.x % 6;
    float3 dir = float3(0.0, 0.0, 0.0);
    if (face == 0) dir = float3( 1.0,  0.0,  0.0); // +X
    else if (face == 1) dir = float3(-1.0,  0.0,  0.0); // -X
    else if (face == 2) dir = float3( 0.0,  1.0,  0.0); // +Y
    else if (face == 3) dir = float3( 0.0, -1.0,  0.0); // -Y
    else if (face == 4) dir = float3( 0.0,  0.0,  1.0); // +Z
    else dir = float3( 0.0,  0.0, -1.0); // -Z
    gOut[tid.x] = gCubes.SampleLevel(gPtSamp, float4(dir, float(cubeIdx)), 0.0);
}
"#;
    let cube_sample_cs = compile_hlsl_modern_stage(
        "e437_cube_sample_cs",
        cube_sample_cs_hlsl,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_cube_t0 = find_binding(&cube_sample_cs.bindings, 1, 0);
    let b_cube_s0 = find_binding(&cube_sample_cs.bindings, 3, 0);
    let b_cube_u0 = find_binding(&cube_sample_cs.bindings, 4, 0);

    let pso_vol_fill = default_gfx_pso(
        43750,
        &vs_fs,
        &vol_fill_ps,
        Vec::new(),
        DXGI_FORMAT_R16G16B16A16_FLOAT,
    );
    let pso_cube_fill = default_gfx_pso(
        43751,
        &vs_fs,
        &cube_fill_ps,
        Vec::new(),
        DXGI_FORMAT_R16G16B16A16_FLOAT,
    );
    let cs_vol = D3d12ExecComputePsoSpec {
        id: 43752,
        cs_spirv: vol_sample_cs.spirv,
        bindings: vol_sample_cs.bindings,
    };
    let cs_cube = D3d12ExecComputePsoSpec {
        id: 43753,
        cs_spirv: cube_sample_cs.spirv,
        bindings: cube_sample_cs.bindings,
    };

    // 12 distinct colors for 2 cubes x 6 faces
    let face_colors: [[f32; 4]; 12] = std::array::from_fn(|i| {
        let cube = (i / 6) as f32;
        let face = (i % 6) as f32;
        [
            (face + 1.0) / 8.0,
            if cube < 0.5 { 0.25 } else { 0.875 },
            ((i as f32) + 0.5) / 16.0,
            1.0,
        ]
    });

    let mut resources = vec![
        D3d12ExecResourceSpec {
            id: 43760,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 4, // TEXTURE3D
                width: VOL_W,
                height: VOL_H,
                depth_or_array_size: VOL_D,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 43761,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3, // TEXTURE2D array (12 layers = 2 cubes)
                width: CUBE_SZ,
                height: CUBE_SZ,
                depth_or_array_size: 12,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        buf_spec(43762, (8 * 16) as u64, false, true), // vol sample out
        buf_spec(43763, (12 * 16) as u64, false, true), // cube sample out
        buf_spec(43764, (8 * 16) as u64, false, true), // vol after slice-2 ClearRtv
    ];

    let mut cb_uploads_storage: Vec<(u64, Vec<u8>)> = Vec::new();
    for (z, &zv) in slice_z_vals.iter().enumerate() {
        let id = 43770 + z as u64;
        resources.push(buf_spec(id, 256, true, false));
        let mut data = vec![0u8; 256];
        data[0..4].copy_from_slice(&zv.to_le_bytes());
        cb_uploads_storage.push((id, data));
    }
    for (f, col) in face_colors.iter().enumerate() {
        let id = 43780 + f as u64;
        resources.push(buf_spec(id, 256, true, false));
        let mut data = vec![0u8; 256];
        let col_bytes = f32s_to_bytes(col);
        data[0..16].copy_from_slice(&col_bytes);
        cb_uploads_storage.push((id, data));
    }
    let uploads: Vec<(u64, &[u8])> = cb_uploads_storage
        .iter()
        .map(|(id, v)| (*id, v.as_slice()))
        .collect();

    let mut cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, VOL_W as f32, VOL_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, VOL_W as i32, VOL_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
    ];

    // Render all 4 slices of Texture3D
    for z in 0..VOL_D {
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 43760,
                mip_slice: 0,
                first_array_slice: z,
                array_size: 1,
            }],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 43750,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_vol_cb.spirv_binding,
                kind: b_vol_cb.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 43770 + u64::from(z),
                    offset: 0,
                    size: 256,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    // Verify per-slice ClearRtv on Texture3D clears ONLY slice 2 without wiping slices 0, 1, 3,
    // then re-render slice 2 with its gradient before sampling.
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: 43760,
        mip_slice: 0,
        first_array_slice: 2,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 43752,
        bindings: vec![
            slot_tex_srv(
                b_vol_t0,
                SHADER_STAGE_COMPUTE_BIT,
                43760,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D12_SRV_DIMENSION_TEXTURE3D,
                0,
                1,
            ),
            slot_sampler(
                b_vol_s0,
                SHADER_STAGE_COMPUTE_BIT,
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                0.0,
            ),
            slot_sb(b_vol_u0, SHADER_STAGE_COMPUTE_BIT, 43764, 8 * 16),
        ],
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget {
            resource_id: 43760,
            mip_slice: 0,
            first_array_slice: 2,
            array_size: 1,
        }],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 43750,
        bindings: vec![D3d12ExecBoundSlot {
            spirv_binding: b_vol_cb.spirv_binding,
            kind: b_vol_cb.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: 43772,
                offset: 0,
                size: 256,
            },
        }],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });

    // Render all 12 faces of TextureCubeArray
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        CUBE_SZ as f32,
        CUBE_SZ as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        CUBE_SZ as i32,
        CUBE_SZ as i32,
    ]]));
    for f in 0..12u32 {
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: 43761,
                mip_slice: 0,
                first_array_slice: f,
                array_size: 1,
            }],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 43751,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_cube_cb.spirv_binding,
                kind: b_cube_cb.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 43780 + u64::from(f),
                    offset: 0,
                    size: 256,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    // Sample Texture3D with hardware trilinear filtering
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 43752,
        bindings: vec![
            slot_tex_srv(
                b_vol_t0,
                SHADER_STAGE_COMPUTE_BIT,
                43760,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D12_SRV_DIMENSION_TEXTURE3D,
                0,
                1,
            ),
            slot_sampler(
                b_vol_s0,
                SHADER_STAGE_COMPUTE_BIT,
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                0.0,
            ),
            slot_sb(b_vol_u0, SHADER_STAGE_COMPUTE_BIT, 43762, 8 * 16),
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    // Sample all 12 faces of TextureCubeArray
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 43753,
        bindings: vec![
            slot_tex_srv(
                b_cube_t0,
                SHADER_STAGE_COMPUTE_BIT,
                43761,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                0,
                12,
            ),
            slot_sampler(
                b_cube_s0,
                SHADER_STAGE_COMPUTE_BIT,
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                0.0,
            ),
            slot_sb(b_cube_u0, SHADER_STAGE_COMPUTE_BIT, 43763, 12 * 16),
        ],
        x: 1,
        y: 1,
        z: 1,
    });

    let rbs = run_batch(
        &mut env.exec,
        &resources,
        &uploads,
        &[(43762, 8 * 16), (43763, 12 * 16), (43764, 8 * 16)],
        &[pso_vol_fill, pso_cube_fill],
        &[cs_vol, cs_cube],
        &cmds,
        "entry437_test3",
    );

    // Verify per-slice ClearRtv on slice 2 cleared only slice 2 and kept slices 0, 1, 3 intact.
    let vol_clear_out = read_f32_vec(find_rb(&rbs, 43764), 8 * 4);
    let exp_after_clear_s2: [[f32; 4]; 4] = [
        [0.5, 0.5, 0.0, 1.0],
        [0.5, 0.5, 0.25, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.5, 0.5, 1.0, 1.0],
    ];
    for (s, exp) in exp_after_clear_s2.iter().enumerate() {
        let got = [
            vol_clear_out[s * 4],
            vol_clear_out[s * 4 + 1],
            vol_clear_out[s * 4 + 2],
            vol_clear_out[s * 4 + 3],
        ];
        for ch in 0..4 {
            let diff = (got[ch] - exp[ch]).abs();
            assert!(
                diff <= 0.01,
                "vol3d after clear slice 2, slice[{s}] ch={ch} got={got:?} expected={exp:?} diff={diff}"
            );
        }
    }

    let vol_out = read_f32_vec(find_rb(&rbs, 43762), 8 * 4);
    let expected_vol: [[f32; 4]; 8] = [
        [0.5, 0.5, 0.0, 1.0],
        [0.5, 0.5, 0.25, 1.0],
        [0.5, 0.5, 0.75, 1.0],
        [0.5, 0.5, 1.0, 1.0],
        [0.25, 0.75, 0.125, 1.0], // 0.5 * 0.0 + 0.5 * 0.25
        [0.625, 0.375, 0.5, 1.0], // 0.5 * 0.25 + 0.5 * 0.75
        [0.3, 0.7, 0.375, 1.0],   // 0.75 * 0.25 + 0.25 * 0.75
        [0.8, 0.2, 0.875, 1.0],   // 0.5 * 0.75 + 0.5 * 1.0
    ];
    for (i, exp) in expected_vol.iter().enumerate() {
        let got = [
            vol_out[i * 4],
            vol_out[i * 4 + 1],
            vol_out[i * 4 + 2],
            vol_out[i * 4 + 3],
        ];
        for ch in 0..4 {
            let diff = (got[ch] - exp[ch]).abs();
            assert!(
                diff <= 0.01,
                "vol3d sample[{i}] ch={ch} got={got:?} expected={exp:?} diff={diff}"
            );
        }
    }

    let cube_out = read_f32_vec(find_rb(&rbs, 43763), 12 * 4);
    for (f, exp) in face_colors.iter().enumerate() {
        let got = [
            cube_out[f * 4],
            cube_out[f * 4 + 1],
            cube_out[f * 4 + 2],
            cube_out[f * 4 + 3],
        ];
        for ch in 0..4 {
            let diff = (got[ch] - exp[ch]).abs();
            assert!(
                diff <= 0.005,
                "cubearray face[{f}] ch={ch} got={got:?} expected={exp:?} diff={diff}"
            );
        }
    }
    eprintln!(
        "[entry437 test3] adapter=`{}` vol3d_trilinear=8/8 cubearray_12faces=12/12 PASS",
        env.info.device_name
    );
}

// ============================================================================
// Test 4: Sparse / Tiled Reserved Buffer 64 KiB Tile Mapping & Live Remapping
// ============================================================================

#[test]
fn entry437_sparse_reserved_buffer_tile_mapping_and_remap_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("test4_sparse_buffer") else {
        return;
    };
    if !env.exec.vk_device().supports_sparse_binding() {
        eprintln!(
            "[entry437 skip] test4_sparse_buffer: `{}` lacks sparseBinding",
            env.info.device_name
        );
        return;
    }
    let has_null_tile_residency = env.exec.vk_device().supports_sparse_residency_buffer();

    const TILE_BYTES: u64 = D3D12_STANDARD_TILE_SIZE_BYTES; // 65_536
    const TILE_WORDS: usize = (TILE_BYTES / 4) as usize; // 16_384 u32 words per tile
    const NUM_TILES: u32 = 4;
    const BUF_BYTES: u64 = TILE_BYTES * NUM_TILES as u64; // 256 KiB
    const SAMPLES_PER_TILE: usize = 8;

    let read_cs_hlsl = r#"
RWStructuredBuffer<uint> gSparse : register(u0);
RWStructuredBuffer<uint> gOut    : register(u1);
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint tile = tid.x / 8;
    uint k = tid.x % 8;
    uint offsets[8] = { 0, 1, 17, 4096, 8192, 12345, 16382, 16383 };
    uint wordIdx = tile * 16384 + offsets[k];
    gOut[tid.x] = gSparse[wordIdx];
}
"#;
    let read_cs = compile_hlsl_modern_stage(
        "e437_sparse_read_cs",
        read_cs_hlsl,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_u0 = find_binding(&read_cs.bindings, 4, 0);
    let b_u1 = find_binding(&read_cs.bindings, 4, 1);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 43790,
        cs_spirv: read_cs.spirv,
        bindings: read_cs.bindings,
    };

    const SPARSE_ID: u64 = 43791;
    const HEAP_A: u64 = 43792;
    const HEAP_B: u64 = 43793;
    const UP_A0: u64 = 43794;
    const UP_A2: u64 = 43795;
    const UP_B1: u64 = 43796;
    const RB_ID: u64 = 43797;

    let tiling = env
        .exec
        .create_reserved_resource(
            SPARSE_ID,
            &D3d12ExecResourceKind::Buffer {
                size_bytes: BUF_BYTES,
                is_upload: false,
                is_readback: false,
            },
        )
        .expect("create_reserved_resource(256 KiB buffer)");
    assert!(
        env.exec.reserved_resource_is_gpu_backed(SPARSE_ID),
        "sparse buffer must be GPU-backed when sparseBinding is supported"
    );
    assert_eq!(tiling.num_tiles_for_entire_resource, NUM_TILES);
    let mem_align = env.exec.reserved_resource_mem_alignment(SPARSE_ID);
    eprintln!(
        "[entry437 test4] adapter=`{}` tiles={} align={mem_align:?} null_residency={has_null_tile_residency}",
        env.info.device_name, tiling.num_tiles_for_entire_resource
    );

    // Heap A holds 2 tiles (128 KiB); Heap B holds 1 tile (64 KiB).
    env.exec
        .create_heap(D3d12ExecHeapSpec {
            id: HEAP_A,
            size_bytes: TILE_BYTES * 2,
            host_visible: false,
        })
        .expect("create heap A");
    env.exec
        .create_heap(D3d12ExecHeapSpec {
            id: HEAP_B,
            size_bytes: TILE_BYTES,
            host_visible: false,
        })
        .expect("create heap B");

    let tile_coord = |idx: u32| D3d12ExecTileCoordinate {
        x: idx,
        y: 0,
        z: 0,
        subresource: 0,
    };
    let one_tile = D3d12ExecTileRegion {
        num_tiles: 1,
        use_box: false,
        width: 1,
        height: 1,
        depth: 1,
    };
    let map_one = |exec: &mut D3d12VkExecutor, tile_idx: u32, heap: Option<(u64, u32)>| {
        let (hid, range) = match heap {
            Some((h, off)) => (
                Some(h),
                D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::None,
                    heap_tile_offset: off,
                    tile_count: 1,
                },
            ),
            None => (
                None,
                D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::Null,
                    heap_tile_offset: 0,
                    tile_count: 1,
                },
            ),
        };
        exec.update_tile_mappings(
            SPARSE_ID,
            &[(tile_coord(tile_idx), one_tile)],
            hid,
            &[range],
        )
        .expect("update_tile_mappings");
    };

    // Phase 1: Map tile 0 -> (HEAP_A, 0) and tile 2 -> (HEAP_A, 1); leave tiles 1 and 3 unmapped.
    map_one(&mut env.exec, 0, Some((HEAP_A, 0)));
    map_one(&mut env.exec, 2, Some((HEAP_A, 1)));
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(SPARSE_ID, 0),
        Some(Some((HEAP_A, 0)))
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(SPARSE_ID, 1),
        Some(None)
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(SPARSE_ID, 2),
        Some(Some((HEAP_A, 1)))
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(SPARSE_ID, 3),
        Some(None)
    );

    let make_pattern = |tag: u32| -> Vec<u8> {
        let words: Vec<u32> = (0..TILE_WORDS as u32).map(|i| tag | i).collect();
        u32s_to_bytes(&words)
    };
    let pat_a0 = make_pattern(0xA000_0000);
    let pat_a2 = make_pattern(0xA200_0000);
    let pat_b1 = make_pattern(0xB100_0000);
    let offsets: [u32; SAMPLES_PER_TILE] = [0, 1, 17, 4096, 8192, 12345, 16382, 16383];

    let rb_bytes = NUM_TILES as usize * SAMPLES_PER_TILE * 4;
    let resources = vec![
        buf_spec(UP_A0, TILE_BYTES, true, false),
        buf_spec(UP_A2, TILE_BYTES, true, false),
        buf_spec(UP_B1, TILE_BYTES, true, false),
        buf_spec(RB_ID, rb_bytes as u64, false, true),
    ];

    let dispatch_read_cmd = D3d12ExecCommand::Dispatch {
        pso_id: 43790,
        bindings: vec![
            slot_sb(b_u0, SHADER_STAGE_COMPUTE_BIT, SPARSE_ID, BUF_BYTES),
            slot_sb(b_u1, SHADER_STAGE_COMPUTE_BIT, RB_ID, rb_bytes as u64),
        ],
        x: 1,
        y: 1,
        z: 1,
    };

    let mut cmds_p1 = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: SPARSE_ID,
            dst_offset: 0,
            src_id: UP_A0,
            src_offset: 0,
            num_bytes: TILE_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: SPARSE_ID,
            dst_offset: TILE_BYTES * 2,
            src_id: UP_A2,
            src_offset: 0,
            num_bytes: TILE_BYTES,
        },
    ];
    if has_null_tile_residency {
        cmds_p1.push(dispatch_read_cmd.clone());
    }
    let zero_rb = vec![0xCCu8; rb_bytes];
    let rbs1 = run_batch(
        &mut env.exec,
        &resources,
        &[
            (UP_A0, pat_a0.as_slice()),
            (UP_A2, pat_a2.as_slice()),
            (UP_B1, pat_b1.as_slice()),
            (RB_ID, zero_rb.as_slice()),
        ],
        &[(RB_ID, rb_bytes)],
        &[],
        &[cs_pso],
        &cmds_p1,
        "entry437_test4_phase1",
    );
    if has_null_tile_residency {
        let w1 = read_u32_vec(find_rb(&rbs1, RB_ID), NUM_TILES as usize * SAMPLES_PER_TILE);
        for k in 0..SAMPLES_PER_TILE {
            assert_eq!(w1[k], 0xA000_0000 | offsets[k], "phase1 tile0[{k}]");
            assert_eq!(
                w1[SAMPLES_PER_TILE + k],
                0,
                "phase1 unmapped tile1[{k}] must return 0"
            );
            assert_eq!(
                w1[2 * SAMPLES_PER_TILE + k],
                0xA200_0000 | offsets[k],
                "phase1 tile2[{k}]"
            );
            assert_eq!(
                w1[3 * SAMPLES_PER_TILE + k],
                0,
                "phase1 unmapped tile3[{k}] must return 0"
            );
        }
        eprintln!("[entry437 test4] phase1 (tile0=A0, tile1=NULL, tile2=A2, tile3=NULL) PASS");
    }

    // Phase 2: Map tile 1 -> (HEAP_B, 0) and swap tile 0 <-> tile 2 live via update_tile_mappings.
    // Unbind tile 0 and tile 2 first so no two virtual tiles temporarily alias the same heap tile.
    map_one(&mut env.exec, 0, None);
    map_one(&mut env.exec, 2, None);
    map_one(&mut env.exec, 0, Some((HEAP_A, 1)));
    map_one(&mut env.exec, 2, Some((HEAP_A, 0)));
    map_one(&mut env.exec, 1, Some((HEAP_B, 0)));
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(SPARSE_ID, 0),
        Some(Some((HEAP_A, 1)))
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(SPARSE_ID, 1),
        Some(Some((HEAP_B, 0)))
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(SPARSE_ID, 2),
        Some(Some((HEAP_A, 0)))
    );
    assert_eq!(
        env.exec.reserved_resource_tile_mapping(SPARSE_ID, 3),
        Some(None)
    );

    let cmds_p2 = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: SPARSE_ID,
            dst_offset: TILE_BYTES,
            src_id: UP_B1,
            src_offset: 0,
            num_bytes: TILE_BYTES,
        },
        dispatch_read_cmd,
    ];
    let rbs2 = run_batch(
        &mut env.exec,
        &[],
        &[(RB_ID, zero_rb.as_slice())],
        &[(RB_ID, rb_bytes)],
        &[],
        &[],
        &cmds_p2,
        "entry437_test4_phase2",
    );
    let w2 = read_u32_vec(find_rb(&rbs2, RB_ID), NUM_TILES as usize * SAMPLES_PER_TILE);
    for k in 0..SAMPLES_PER_TILE {
        assert_eq!(
            w2[k],
            0xA200_0000 | offsets[k],
            "phase2 swapped tile0[{k}] must hold former tile2 data"
        );
        assert_eq!(
            w2[SAMPLES_PER_TILE + k],
            0xB100_0000 | offsets[k],
            "phase2 tile1[{k}] must hold heap B data"
        );
        assert_eq!(
            w2[2 * SAMPLES_PER_TILE + k],
            0xA000_0000 | offsets[k],
            "phase2 swapped tile2[{k}] must hold former tile0 data"
        );
        if has_null_tile_residency {
            assert_eq!(
                w2[3 * SAMPLES_PER_TILE + k],
                0,
                "phase2 unmapped tile3[{k}] must still return 0"
            );
        }
    }
    eprintln!(
        "[entry437 test4] phase2 (tile0=A2, tile1=B1, tile2=A0, tile3=NULL) adapter=`{}` PASS",
        env.info.device_name
    );
}
