//! Entry #450: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Entry #449 `CheckAccessFullyMapped` on `ms_6_5` and `lib_6_5` (alongside `cs_6_6` and
//!    `ps_6_6`) against real partially-mapped 2x2-tile sparse 2D textures (tiles `(0,0)` and
//!    `(1,1)` mapped, `(1,0)` and `(0,1)` unmapped), cleanly gated on `sparse_img2d`,
//!    `shader_residency`, `mesh`, and `rt_pipe`.
//! 2. Entry #449 SM 6.6 quad intrinsics (`QuadReadLaneAt`, `QuadReadAcrossX/Y/Diagonal`,
//!    `QuadSwapX/Y/Diagonal`) and derivative intrinsics (`ddx`, `ddy`, `ddx_coarse`,
//!    `ddy_coarse`, `ddx_fine`, `ddy_fine`, `fwidth`) across `ps_6_6`, `cs_6_6`, and `ms_6_5`
//!    (compute/mesh derivatives cleanly gated on `supports_compute_shader_derivatives_quads`).
//! 3. Entry #449 binary DXIL `dx.op.quadOp`, `dx.op.quadReadLaneAt`,
//!    `dx.op.checkAccessFullyMapped` (against real partially-mapped 2x2 sparse tiles),
//!    `dx.op.texture2DMSGetSamplePosition`, and multi-row `evalCentroid` / `evalSampleIndex` /
//!    `evalSnapped` live on both adapters.
//! 4. Combined multi-feature stress test executing `DispatchIndirectCounted`,
//!    `DrawIndexedIndirect`, 4x MSAA `ResolveSubresource`, `CopyTextureToBuffer`, and a
//!    64-bit timestamp `QueryHeap` in a single multi-pass batch on both adapters.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, ticks_to_ms, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecInputElement, D3d12ExecQueueKind,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecRtDispatchTableRegion, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec,
    D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12ExecTileCoordinate, D3d12ExecTileRange, D3d12ExecTileRangeFlag,
    D3d12ExecTileRegion, D3d12VkExecutor, SbtAlignment, SbtRecord, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    D3D12_QUERY_TYPE_TIMESTAMP, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxbc::{build_dxbc_container, encode_dxbc_signature_chunk, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_CMP_NEVER: u32 = 1;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT: u32 = 0x80;
const D3D12_ADDRESS_CLAMP: u32 = 3;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 5768;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

const FULLSCREEN_TRI_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    VsOut o;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv = uv * float2(4.0, 4.0);
    return o;
}
"#;

const SOLID_GREEN_PS: &str = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(0.0, 1.0, 0.0, 1.0);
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
    let dir = std::env::temp_dir().join(format!("al_entry450_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_sparse_img2d: bool,
    supports_shader_residency: bool,
    supports_mesh: bool,
    supports_rt_pipe: bool,
    supports_subgroup_quad: bool,
    supports_cs_derivs_quads: bool,
    supports_mesh_task_derivs: bool,
}

impl Drop for TestEnv {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.cache_dir);
    }
}

fn init_env(label: &str) -> Option<TestEnv> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry450::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_sparse_img2d = vk_dev.supports_sparse_residency_image_2d();
    let supports_shader_residency = vk_dev.supports_shader_resource_residency();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_rt_pipe = info.capabilities.ray_tracing_pipeline;
    let supports_subgroup_quad = vk_dev.supports_subgroup_quad();
    let supports_cs_derivs_quads = vk_dev.supports_compute_shader_derivatives_quads();
    let supports_mesh_task_derivs = vk_dev.supports_mesh_and_task_shader_derivatives();
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry450::{label}] adapter={} vendor=0x{:x} sparse2d={} residency={} mesh={} rt_pipe={} subg_quad={} cs_deriv_quads={} mesh_derivs={}",
        info.device_name,
        info.vendor_id,
        supports_sparse_img2d,
        supports_shader_residency,
        supports_mesh,
        supports_rt_pipe,
        supports_subgroup_quad,
        supports_cs_derivs_quads,
        supports_mesh_task_derivs,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_sparse_img2d,
        supports_shader_residency,
        supports_mesh,
        supports_rt_pipe,
        supports_subgroup_quad,
        supports_cs_derivs_quads,
        supports_mesh_task_derivs,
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

fn convert_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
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

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind:?} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn merge_bindings(groups: &[Vec<D3d12ExecShaderBindingSpec>]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut merged: Vec<D3d12ExecShaderBindingSpec> = Vec::new();
    for g in groups {
        for b in g {
            if !merged.iter().any(|m| m.spirv_binding == b.spirv_binding) {
                merged.push(*b);
            }
        }
    }
    merged
}

fn compile_hlsl_stage(
    label: &str,
    src: &str,
    entry: &str,
    target: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let compiled = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({target}) compile failed:\n{e}\n---src---\n{src}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} ({target}) pre-opt invalid: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}) optimize failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{label} ({target}) post-opt invalid: {e}"));
    if binding_shift == 0 {
        (opt_words, compiled.bindings)
    } else {
        let mut shifted = opt_words;
        shift_spirv_bindings(&mut shifted, binding_shift);
        let mut shifted_bindings = compiled.bindings;
        for b in &mut shifted_bindings {
            b.spirv_binding = b.spirv_binding.saturating_add(binding_shift);
        }
        validate_spirv(&shifted)
            .unwrap_or_else(|e| panic!("{label} ({target}) shifted invalid: {e}"));
        (shifted, shifted_bindings)
    }
}

fn compile_dxil_stage(label: &str, dxbc: &[u8]) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let (compiled, _) =
        compile_dxil_to_spirv(dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("{label} DXIL compile failed: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} DXIL pre-opt invalid: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} DXIL optimize failed: {e}"));
    validate_spirv(&opt_words).unwrap_or_else(|e| panic!("{label} DXIL post-opt invalid: {e}"));
    (opt_words, compiled.bindings)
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

fn tex2d_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn fill_zero_cmd(dst_id: u64, num_bytes: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::FillBuffer {
        dst_id,
        dst_offset: 0,
        num_bytes,
        pattern: 0u32.to_le_bytes().to_vec(),
    }
}

fn srv_tex2d(resource_id: u64, dxgi_format: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::TextureSrv {
        resource_id,
        most_detailed_mip: 0,
        mip_levels: 1,
        dxgi_format,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        first_array_slice: 0,
        array_size: 1,
    }
}

fn srv_tex2d_ms(resource_id: u64, dxgi_format: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::TextureSrv {
        resource_id,
        most_detailed_mip: 0,
        mip_levels: 1,
        dxgi_format,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        first_array_slice: 0,
        array_size: 1,
    }
}

fn uav_buf_slot(
    spirv_binding: u32,
    resource_id: u64,
    size: u64,
    stages: u32,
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

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_ADDRESS_CLAMP,
        address_v: D3D12_ADDRESS_CLAMP,
        address_w: D3D12_ADDRESS_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_CMP_NEVER,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 16.0,
    }
}

fn cmp_point_clamp_sampler(cmp_func: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
        address_u: D3D12_ADDRESS_CLAMP,
        address_v: D3D12_ADDRESS_CLAMP,
        address_w: D3D12_ADDRESS_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: cmp_func,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 16.0,
    }
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_formats_slice: &[u32],
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    for (i, &fmt) in rtv_formats_slice.iter().enumerate() {
        rtv_formats[i] = fmt;
    }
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
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: rtv_formats_slice.len() as u32,
        rtv_formats,
        dsv_format: 0,
    }
}

fn make_mesh_pso(
    id: u64,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
) -> D3d12ExecGraphicsPsoSpec {
    let mut spec = make_gfx_pso(
        id,
        Vec::new(),
        ps_spirv,
        bindings,
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
    );
    spec.ms_spirv = Some(ms_spirv);
    spec
}

fn read_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn find_rb(list: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    list.iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, b)| b.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn pack_rgba8_tile(w: u32, h: u32, pitch: u32, color: [u8; 4]) -> Vec<u8> {
    let mut out = vec![0u8; (pitch * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = (y * pitch + x * 4) as usize;
            out[off..off + 4].copy_from_slice(&color);
        }
    }
    out
}

fn pack_f32_tile(w: u32, h: u32, pitch: u32, value: f32) -> Vec<u8> {
    let mut out = vec![0u8; (pitch * h) as usize];
    let bits = value.to_le_bytes();
    for y in 0..h {
        for x in 0..w {
            let off = (y * pitch + x * 4) as usize;
            out[off..off + 4].copy_from_slice(&bits);
        }
    }
    out
}

fn create_sparse_2x2_diag_tex(
    exec: &mut D3d12VkExecutor,
    probe_id: u64,
    tex_id: u64,
    heap_id: u64,
    dxgi_format: u32,
) -> (u32, u32, u32) {
    let probe_kind = D3d12ExecResourceKind::Texture2D {
        width: 512,
        height: 256,
        mip_levels: 1,
        dxgi_format,
        is_depth: false,
        is_rtv: false,
    };
    let probe = exec
        .create_reserved_resource(probe_id, &probe_kind)
        .expect("probe sparse 2D tile shape");
    let tile_w = probe.tile_shape.width_in_texels.max(1);
    let tile_h = probe.tile_shape.height_in_texels.max(1);
    exec.destroy_resource(probe_id);

    let img_w = tile_w * 2;
    let img_h = tile_h * 2;
    let sparse_kind = D3d12ExecResourceKind::Texture2D {
        width: img_w,
        height: img_h,
        mip_levels: 1,
        dxgi_format,
        is_depth: false,
        is_rtv: false,
    };
    let tiling = exec
        .create_reserved_resource(tex_id, &sparse_kind)
        .expect("create 2x2 sparse 2D texture");
    assert!(
        exec.reserved_resource_is_gpu_backed(tex_id),
        "sparse 2D texture {tex_id} must be GPU-backed"
    );
    assert_eq!(
        tiling.num_tiles_for_entire_resource, 4,
        "expected exact 2x2=4 tiles for {img_w}x{img_h} fmt={dxgi_format}"
    );

    const TILE_BYTES: u64 = 64 * 1024;
    exec.create_heap(D3d12ExecHeapSpec {
        id: heap_id,
        size_bytes: TILE_BYTES * 2,
        host_visible: false,
    })
    .expect("create 2-tile sparse heap");

    let one_tile = D3d12ExecTileRegion {
        num_tiles: 1,
        use_box: true,
        width: 1,
        height: 1,
        depth: 1,
    };
    // Map only diagonal tiles (0,0) and (1,1); leave (1,0) and (0,1) unmapped.
    for (heap_idx, (tx, ty)) in [(0u32, (0u32, 0u32)), (1u32, (1u32, 1u32))] {
        exec.update_tile_mappings(
            tex_id,
            &[(
                D3d12ExecTileCoordinate {
                    x: tx,
                    y: ty,
                    z: 0,
                    subresource: 0,
                },
                one_tile,
            )],
            Some(heap_id),
            &[D3d12ExecTileRange {
                flag: D3D12_TILE_RANGE_NONE,
                heap_tile_offset: heap_idx,
                tile_count: 1,
            }],
        )
        .expect("map diagonal sparse tile");
    }

    let tile_pitch = (tile_w * 4).next_multiple_of(256);
    (tile_w, tile_h, tile_pitch)
}

const D3D12_TILE_RANGE_NONE: D3d12ExecTileRangeFlag = D3d12ExecTileRangeFlag::None;

// ============================================================================
// Test 1: CheckAccessFullyMapped on ms_6_5 and lib_6_5 (plus cs_6_6 & ps_6_6)
//         against real partially-mapped 2x2-tile sparse 2D textures
// ============================================================================

const SPARSE_CHECKACCESS_BODY: &str = r#"
Texture2D<float4> spColor : register(t0);
Texture2D<float> spDepth : register(t1);
SamplerState sampPt : register(s0);
SamplerComparisonState sampCmp : register(s1);
RWByteAddressBuffer outBuf : register(u0);

void run_sparse_checkaccess(uint base_byte) {
    float2 uvs[4];
    uvs[0] = float2(0.25, 0.25); // tile (0,0): mapped
    uvs[1] = float2(0.75, 0.25); // tile (1,0): unmapped
    uvs[2] = float2(0.25, 0.75); // tile (0,1): unmapped
    uvs[3] = float2(0.75, 0.75); // tile (1,1): mapped

    uint gr_mask = 0u;
    uint gg_mask = 0u;
    uint gc_mask = 0u;
    float r00 = 0.0, g00 = 0.0, r11 = 0.0, c00 = 0.0, c11 = 0.0;

    [unroll]
    for (uint i = 0; i < 4; i++) {
        uint st_r = 0, st_g = 0, st_c = 0;
        float4 gr = spColor.GatherRed(sampPt, uvs[i], int2(0, 0), st_r);
        float4 gg = spColor.GatherGreen(sampPt, uvs[i], int2(0, 0), st_g);
        float4 gc = spDepth.GatherCmpRed(sampCmp, uvs[i], 0.5, int2(0, 0), st_c);
        if (CheckAccessFullyMapped(st_r)) { gr_mask |= (1u << i); }
        if (CheckAccessFullyMapped(st_g)) { gg_mask |= (1u << i); }
        if (CheckAccessFullyMapped(st_c)) { gc_mask |= (1u << i); }
        if (i == 0) { r00 = gr.x; g00 = gg.x; c00 = gc.x; }
        if (i == 3) { r11 = gr.x; c11 = gc.x; }
    }

    // 8 u32 words (32 bytes) per stage
    outBuf.Store4(base_byte +  0, uint4(gr_mask, gg_mask, gc_mask, 0x45000001u));
    outBuf.Store4(base_byte + 16, uint4(asuint(r00), asuint(g00), asuint(r11), asuint(c00)));
    outBuf.Store4(base_byte + 32, uint4(asuint(c11), 0u, 0u, 0u));
}
"#;

fn push_sparse_bindings(
    bindings: &[DxbcSpirvBinding],
    stages: u32,
    id_color: u64,
    id_depth: u64,
    id_out: u64,
    out_bytes: u64,
) -> Vec<D3d12ExecBoundSlot> {
    let mut out = Vec::new();
    for b in bindings {
        let payload = match (b.kind, b.register) {
            (DxbcBindingKind::TextureSrv, 0) => srv_tex2d(id_color, DXGI_FORMAT_R8G8B8A8_UNORM),
            (DxbcBindingKind::TextureSrv, 1) => srv_tex2d(id_depth, DXGI_FORMAT_R32_FLOAT),
            (DxbcBindingKind::Sampler, 0) => point_clamp_sampler(),
            (DxbcBindingKind::Sampler, 1) => cmp_point_clamp_sampler(D3D12_CMP_LESS),
            (DxbcBindingKind::StructuredUav, 0) => D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: id_out,
                offset: 0,
                size: out_bytes,
            },
            other => panic!("unexpected sparse binding: {other:?}"),
        };
        out.push(D3d12ExecBoundSlot {
            spirv_binding: b.spirv_binding,
            kind: binding_kind_code(b.kind),
            stages,
            payload,
        });
    }
    out
}

fn assert_sparse_checkaccess_slot(label: &str, words: &[u32]) {
    assert_eq!(
        words[3], 0x4500_0001,
        "{label}: sentinel mismatch words={words:?}"
    );
    // Diagonal tiles (0,0) and (1,1) mapped => bit 0 and bit 3 set => 0b1001 = 9
    assert_eq!(
        words[0], 0b1001,
        "{label}: GatherRed CheckAccessFullyMapped mask mismatch got=0b{:04b} (expected 0b1001)",
        words[0]
    );
    assert_eq!(
        words[1], 0b1001,
        "{label}: GatherGreen CheckAccessFullyMapped mask mismatch got=0b{:04b} (expected 0b1001)",
        words[1]
    );
    assert_eq!(
        words[2], 0b1001,
        "{label}: GatherCmpRed CheckAccessFullyMapped mask mismatch got=0b{:04b} (expected 0b1001)",
        words[2]
    );
    let r00 = f32::from_bits(words[4]);
    let g00 = f32::from_bits(words[5]);
    let r11 = f32::from_bits(words[6]);
    let c00 = f32::from_bits(words[7]);
    let c11 = f32::from_bits(words[8]);
    assert!(
        (r00 - 20.0 / 255.0).abs() <= 0.01 && (g00 - 220.0 / 255.0).abs() <= 0.01,
        "{label}: mapped tile (0,0) RGBA mismatch r00={r00} g00={g00}"
    );
    assert!(
        (r11 - 230.0 / 255.0).abs() <= 0.01,
        "{label}: mapped tile (1,1) R mismatch r11={r11}"
    );
    // D3D12_CMP_LESS: ref=0.5 < texel. Tile (0,0)=0.8 -> 1.0, Tile (1,1)=0.2 -> 0.0
    assert!(
        (c00 - 1.0).abs() <= 0.01 && c11.abs() <= 0.01,
        "{label}: GatherCmpRed mapped tiles mismatch c00={c00} c11={c11}"
    );
}

#[test]
fn entry450_checkaccess_fully_mapped_sparse_2x2_stages_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("sparse_checkaccess") else {
        return;
    };
    if !env.supports_sparse_img2d || !env.supports_shader_residency {
        eprintln!(
            "[entry450::sparse_checkaccess] SKIP: sparse2d={} residency={}",
            env.supports_sparse_img2d, env.supports_shader_residency
        );
        return;
    }

    let id_col = 45010u64;
    let id_dep = 45011u64;
    let id_out = 45012u64;
    let id_rt = 45013u64;
    let out_bytes = 48u64 * 4; // 4 stages * 12 u32 words (48 bytes)

    let (cw, ch, cpitch) = create_sparse_2x2_diag_tex(
        &mut env.exec,
        45001,
        id_col,
        45002,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let (dw, dh, dpitch) =
        create_sparse_2x2_diag_tex(&mut env.exec, 45003, id_dep, 45004, DXGI_FORMAT_R32_FLOAT);

    let up_c00 = pack_rgba8_tile(cw, ch, cpitch, [20, 220, 40, 255]);
    let up_c11 = pack_rgba8_tile(cw, ch, cpitch, [230, 80, 30, 255]);
    let up_d00 = pack_f32_tile(dw, dh, dpitch, 0.8);
    let up_d11 = pack_f32_tile(dw, dh, dpitch, 0.2);

    let mut resources = vec![
        buf_spec(id_out, out_bytes, false, true),
        tex2d_spec(id_rt, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buf_spec(45020, u64::from(cpitch * ch), true, false),
        buf_spec(45021, u64::from(cpitch * ch), true, false),
        buf_spec(45022, u64::from(dpitch * dh), true, false),
        buf_spec(45023, u64::from(dpitch * dh), true, false),
    ];
    let mut uploads: Vec<(u64, &[u8])> = vec![
        (45020, &up_c00),
        (45021, &up_c11),
        (45022, &up_d00),
        (45023, &up_d11),
    ];
    let mut cmds = vec![
        fill_zero_cmd(id_out, out_bytes),
        D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: 45020,
            src_offset: 0,
            row_pitch: cpitch,
            dst_tex_id: id_col,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: cw,
            height: ch,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: 45021,
            src_offset: 0,
            row_pitch: cpitch,
            dst_tex_id: id_col,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: cw,
            dst_y: ch,
            dst_z: 0,
            width: cw,
            height: ch,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: 45022,
            src_offset: 0,
            row_pitch: dpitch,
            dst_tex_id: id_dep,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: dw,
            height: dh,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: 45023,
            src_offset: 0,
            row_pitch: dpitch,
            dst_tex_id: id_dep,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: dw,
            dst_y: dh,
            dst_z: 0,
            width: dw,
            height: dh,
            depth: 1,
        },
    ];

    // cs_6_6 (slot 0, byte 0)
    let cs_hlsl = format!(
        "{SPARSE_CHECKACCESS_BODY}\n\
         [numthreads(1, 1, 1)]\n\
         void CS_Main() {{ run_sparse_checkaccess(0); }}\n"
    );
    let (cs_spv, cs_b) = compile_hlsl_stage("e450_sp_cs", &cs_hlsl, "CS_Main", "cs_6_6", 0);
    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 100,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    }];
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 100,
        bindings: push_sparse_bindings(
            &cs_b,
            SHADER_STAGE_COMPUTE_BIT,
            id_col,
            id_dep,
            id_out,
            out_bytes,
        ),
        x: 1,
        y: 1,
        z: 1,
    });

    // ps_6_6 (slot 1, byte 48)
    let (vs_spv, _) = compile_hlsl_stage("e450_sp_vs", FULLSCREEN_TRI_VS, "main", "vs_6_0", 0);
    let ps_hlsl = format!(
        "{SPARSE_CHECKACCESS_BODY}\n\
         float4 PS_Main(float4 pos : SV_Position) : SV_Target0 {{\n\
             if (uint(pos.x) == 0 && uint(pos.y) == 0) {{ run_sparse_checkaccess(48); }}\n\
             return float4(0.0, 1.0, 0.0, 1.0);\n\
         }}\n"
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e450_sp_ps",
        &ps_hlsl,
        "PS_Main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut gfx_psos = vec![make_gfx_pso(
        101,
        vs_spv,
        ps_spv,
        convert_bindings(&ps_b),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
    )];
    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 101,
            bindings: push_sparse_bindings(
                &ps_b,
                SHADER_STAGE_FRAGMENT_BIT,
                id_col,
                id_dep,
                id_out,
                out_bytes,
            ),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ]);

    // ms_6_5 (slot 2, byte 96)
    let run_ms = env.supports_mesh;
    if run_ms {
        let (mps_spv, mps_b) = compile_hlsl_stage(
            "e450_sp_mps",
            SOLID_GREEN_PS,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let ms_hlsl = format!(
            "{SPARSE_CHECKACCESS_BODY}\n\
             struct MVert {{ float4 pos : SV_Position; }};\n\
             [outputtopology(\"triangle\")]\n\
             [numthreads(1, 1, 1)]\n\
             void MS_Main(out vertices MVert v[3], out indices uint3 t[1]) {{\n\
                 run_sparse_checkaccess(96);\n\
                 SetMeshOutputCounts(3, 1);\n\
                 v[0].pos = float4(-1.0, -1.0, 0.0, 1.0);\n\
                 v[1].pos = float4( 3.0, -1.0, 0.0, 1.0);\n\
                 v[2].pos = float4(-1.0,  3.0, 0.0, 1.0);\n\
                 t[0] = uint3(0, 1, 2);\n\
             }}\n"
        );
        let (ms_spv, ms_b) = compile_hlsl_stage("e450_sp_ms", &ms_hlsl, "MS_Main", "ms_6_5", 0);
        let merged = merge_bindings(&[convert_bindings(&ms_b), convert_bindings(&mps_b)]);
        gfx_psos.push(make_mesh_pso(102, ms_spv, mps_spv, merged));
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 102,
            bindings: push_sparse_bindings(
                &ms_b,
                SHADER_STAGE_MESH_EXT,
                id_col,
                id_dep,
                id_out,
                out_bytes,
            ),
            x: 1,
            y: 1,
            z: 1,
        });
    }

    // lib_6_5 (slot 3, byte 144)
    let run_rt = env.supports_rt_pipe;
    let rt_sbt_upload: Vec<u8>;
    if run_rt {
        let rt_hlsl = format!(
            "{SPARSE_CHECKACCESS_BODY}\n\
             [shader(\"raygeneration\")]\n\
             void RG_Main() {{ run_sparse_checkaccess(144); }}\n\
             [shader(\"miss\")]\n\
             void Miss_Main(inout float4 p) {{ p = 0; }}\n\
             [shader(\"closesthit\")]\n\
             void CH_Main(inout float4 p, BuiltInTriangleIntersectionAttributes a) {{ p = 1; }}\n"
        );
        let (rg_spv, rg_b) = compile_hlsl_stage("e450_sp_rg", &rt_hlsl, "RG_Main", "lib_6_5", 0);
        let rt_spec = D3d12ExecRtPsoSpec {
            id: 103,
            shaders: vec![D3d12ExecRtShaderSpec {
                export_name: "RG_Main".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spv,
                bindings: convert_bindings(&rg_b),
            }],
            hit_groups: Vec::<D3d12ExecRtHitGroupSpec>::new(),
            max_recursion_depth: 1,
        };
        let handles = env
            .exec
            .ensure_rt_pso(&rt_spec)
            .expect("ensure entry450 sparse RT PSO");
        let align = SbtAlignment::from_adapter_props(
            env.info.rt_shader_group_handle_size,
            env.info.rt_shader_group_handle_alignment,
            env.info.rt_shader_group_base_alignment,
        );
        let (packed, layout) = pack_sbt_buffer(
            align,
            SbtRecord::handle_only(&handles["RG_Main"]),
            &[],
            &[],
            &[],
        )
        .expect("pack SBT");
        rt_sbt_upload = packed;
        resources.push(buf_spec(45090, rt_sbt_upload.len() as u64, true, false));
        uploads.push((45090, &rt_sbt_upload));
        let empty_tbl = D3d12ExecRtDispatchTableRegion {
            res_id: 0,
            offset: 0,
            size: 0,
            stride: 0,
        };
        cmds.push(D3d12ExecCommand::TraceRays {
            pso_id: 103,
            bindings: push_sparse_bindings(
                &rg_b,
                SHADER_STAGE_ALL_RT_KHR,
                id_col,
                id_dep,
                id_out,
                out_bytes,
            ),
            raygen: D3d12ExecRtDispatchTableRegion {
                res_id: 45090,
                offset: layout.raygen.offset,
                size: layout.raygen.size,
                stride: layout.raygen.stride,
            },
            miss: empty_tbl,
            hit_group: empty_tbl,
            callable: empty_tbl,
            width: 1,
            height: 1,
            depth: 1,
        });
    }

    let res = env
        .exec
        .execute_batch(
            &resources,
            &uploads,
            &[(id_out, out_bytes as usize)],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute entry450 sparse checkaccess batch");
    let words = read_u32_vec(find_rb(&res.readback_buffers, id_out));

    assert_sparse_checkaccess_slot("cs_6_6", &words[0..12]);
    assert_sparse_checkaccess_slot("ps_6_6", &words[12..24]);
    if run_ms {
        assert_sparse_checkaccess_slot("ms_6_5", &words[24..36]);
    }
    if run_rt {
        assert_sparse_checkaccess_slot("lib_6_5", &words[36..48]);
    }
    eprintln!(
        "[entry450::sparse_checkaccess] PASS adapter={} tile={}x{} cs=ok ps=ok ms={} lib={}",
        env.info.device_name, cw, ch, run_ms, run_rt
    );
}

// ============================================================================
// Test 2: SM 6.6 Quad intrinsics (all 7) & Derivatives (all 7)
//         across ps_6_6, cs_6_6, and ms_6_5
// ============================================================================

fn assert_quad_deriv_record(
    label: &str,
    idx: usize,
    lx: u32,
    ly: u32,
    w: &[u32],
    quad_2d: bool,
    check_derivs: bool,
) {
    let f = |i: usize| f32::from_bits(w[i]);
    let (exp_x, exp_y, exp_d, exp_b) = if quad_2d {
        (
            ((lx ^ 1) + ly * 4 + 1) as f32,
            (lx + (ly ^ 1) * 4 + 1) as f32,
            ((lx ^ 1) + (ly ^ 1) * 4 + 1) as f32,
            ((lx & !1) + ((ly & !1) + 1) * 4 + 1) as f32,
        )
    } else {
        let u = idx as u32;
        (
            ((u ^ 1) + 1) as f32,
            ((u ^ 2) + 1) as f32,
            ((u ^ 3) + 1) as f32,
            (((u & !3) + 2) + 1) as f32,
        )
    };

    assert!(
        (f(0) - exp_x).abs() <= 1e-4,
        "{label}[{idx}] ({lx},{ly}) QuadReadAcrossX got={} exp={exp_x}",
        f(0)
    );
    assert!(
        (f(1) - exp_y).abs() <= 1e-4,
        "{label}[{idx}] ({lx},{ly}) QuadReadAcrossY got={} exp={exp_y}",
        f(1)
    );
    assert!(
        (f(2) - exp_d).abs() <= 1e-4,
        "{label}[{idx}] ({lx},{ly}) QuadReadAcrossDiagonal got={} exp={exp_d}",
        f(2)
    );
    assert!(
        (f(3) - exp_b).abs() <= 1e-4,
        "{label}[{idx}] ({lx},{ly}) QuadReadLaneAt(2) got={} exp={exp_b}",
        f(3)
    );
    assert!(
        (f(4) - exp_x).abs() <= 1e-4,
        "{label}[{idx}] ({lx},{ly}) QuadSwapX got={} exp={exp_x}",
        f(4)
    );
    assert!(
        (f(5) - exp_y).abs() <= 1e-4,
        "{label}[{idx}] ({lx},{ly}) QuadSwapY got={} exp={exp_y}",
        f(5)
    );
    assert!(
        (f(6) - exp_d).abs() <= 1e-4,
        "{label}[{idx}] ({lx},{ly}) QuadSwapDiagonal got={} exp={exp_d}",
        f(6)
    );

    if !check_derivs {
        return;
    }

    // Linear ramp: p = 2*x + 3*y -> ddx=2, ddy=3, fwidth=5
    assert!(
        (f(8) - 2.0).abs() <= 1e-3
            && (f(9) - 3.0).abs() <= 1e-3
            && (f(10) - 2.0).abs() <= 1e-3
            && (f(11) - 3.0).abs() <= 1e-3
            && (f(12) - 2.0).abs() <= 1e-3
            && (f(13) - 3.0).abs() <= 1e-3
            && (f(14) - 5.0).abs() <= 1e-3,
        "{label}[{idx}] ({lx},{ly}) derivs mismatch: [{}, {}, {}, {}, {}, {}, {}]",
        f(8),
        f(9),
        f(10),
        f(11),
        f(12),
        f(13),
        f(14)
    );

    // Nonlinear checker: g = (lx&1)*(ly&1) -> ddx_fine = 0 on even y, 1 on odd y
    let exp_fine_g = if (ly & 1) == 1 { 1.0 } else { 0.0 };
    assert!(
        (f(15) - exp_fine_g).abs() <= 1e-3,
        "{label}[{idx}] ({lx},{ly}) ddx_fine(checker) got={} exp={exp_fine_g}",
        f(15)
    );
}

#[test]
fn entry450_sm66_quad_and_derivs_ps66_cs66_ms65_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("quad_derivs") else {
        return;
    };
    if !env.supports_subgroup_quad {
        eprintln!("[entry450::quad_derivs] SKIP: adapter lacks VK_SUBGROUP_FEATURE_QUAD_BIT");
        return;
    }

    let id_out = 45030u64;
    let id_rt = 45031u64;
    // 3 stages: ps (16 pixels * 16 u32), cs (8 threads * 16 u32), ms (8 threads * 16 u32)
    let ps_off = 0u32;
    let cs_off = 16u32 * 64;
    let ms_off = cs_off + 8u32 * 64;
    let out_bytes = u64::from(ms_off + 8 * 64);

    let mut resources = vec![
        buf_spec(id_out, out_bytes, false, true),
        tex2d_spec(id_rt, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, true),
    ];
    let _ = &mut resources;

    let mut cmds = vec![fill_zero_cmd(id_out, out_bytes)];
    let mut cmp_psos = Vec::new();
    let mut gfx_psos = Vec::new();

    // ps_6_6 (4x4 fullscreen triangle)
    let (vs_spv, _) = compile_hlsl_stage("e450_qd_vs", FULLSCREEN_TRI_VS, "main", "vs_6_0", 0);
    let ps_hlsl = r#"
RWByteAddressBuffer outBuf : register(u0);
struct PSIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
float4 main(PSIn i) : SV_Target0 {
    uint px = uint(i.pos.x);
    uint py = uint(i.pos.y);
    uint idx = px + py * 4u;
    float v = float(idx + 1u);
    float rx = QuadReadAcrossX(v);
    float ry = QuadReadAcrossY(v);
    float rd = QuadReadAcrossDiagonal(v);
    float rl = QuadReadLaneAt(v, 2u);
    float sx = QuadSwapX(v);
    float sy = QuadSwapY(v);
    float sd = QuadSwapDiagonal(v);

    float p = 2.0 * i.uv.x + 3.0 * i.uv.y;
    float dx = ddx(p);
    float dy = ddy(p);
    float dxc = ddx_coarse(p);
    float dyc = ddy_coarse(p);
    float dxf = ddx_fine(p);
    float dyf = ddy_fine(p);
    float fw = fwidth(p);

    float g = float((px & 1u) * (py & 1u));
    float gf = ddx_fine(g);

    uint b = idx * 64u;
    outBuf.Store4(b +  0, asuint(float4(rx, ry, rd, rl)));
    outBuf.Store4(b + 16, asuint(float4(sx, sy, sd, 0.0)));
    outBuf.Store4(b + 32, asuint(float4(dx, dy, dxc, dyc)));
    outBuf.Store4(b + 48, asuint(float4(dxf, dyf, fw, gf)));
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e450_qd_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_u0 = find_binding(&ps_b, DxbcBindingKind::StructuredUav, 0);
    gfx_psos.push(make_gfx_pso(
        200,
        vs_spv,
        ps_spv,
        convert_bindings(&ps_b),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
    ));
    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_rt, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 200,
            bindings: vec![uav_buf_slot(
                ps_u0,
                id_out,
                out_bytes,
                SHADER_STAGE_FRAGMENT_BIT,
            )],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ]);

    // cs_6_6 (gated on compute shader derivatives quads)
    let run_cs_derivs = env.supports_cs_derivs_quads;
    if run_cs_derivs {
        let cs_hlsl = format!(
            r#"
RWByteAddressBuffer outBuf : register(u0);
[numthreads(4, 2, 1)]
void main(uint3 gtid : SV_GroupThreadID) {{
    uint lx = gtid.x;
    uint ly = gtid.y;
    uint idx = lx + ly * 4u;
    float v = float(idx + 1u);
    float rx = QuadReadAcrossX(v);
    float ry = QuadReadAcrossY(v);
    float rd = QuadReadAcrossDiagonal(v);
    float rl = QuadReadLaneAt(v, 2u);
    float sx = QuadSwapX(v);
    float sy = QuadSwapY(v);
    float sd = QuadSwapDiagonal(v);

    float p = 2.0 * float(lx) + 3.0 * float(ly);
    float dx = ddx(p);
    float dy = ddy(p);
    float dxc = ddx_coarse(p);
    float dyc = ddy_coarse(p);
    float dxf = ddx_fine(p);
    float dyf = ddy_fine(p);
    float fw = fwidth(p);

    float g = float((lx & 1u) * (ly & 1u));
    float gf = ddx_fine(g);

    uint b = {cs_off}u + idx * 64u;
    outBuf.Store4(b +  0, asuint(float4(rx, ry, rd, rl)));
    outBuf.Store4(b + 16, asuint(float4(sx, sy, sd, 0.0)));
    outBuf.Store4(b + 32, asuint(float4(dx, dy, dxc, dyc)));
    outBuf.Store4(b + 48, asuint(float4(dxf, dyf, fw, gf)));
}}
"#
        );
        let (cs_spv, cs_b) = compile_hlsl_stage("e450_qd_cs", &cs_hlsl, "main", "cs_6_6", 0);
        let cs_u0 = find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0);
        cmp_psos.push(D3d12ExecComputePsoSpec {
            id: 201,
            cs_spirv: cs_spv,
            bindings: convert_bindings(&cs_b),
        });
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: 201,
            bindings: vec![uav_buf_slot(
                cs_u0,
                id_out,
                out_bytes,
                SHADER_STAGE_COMPUTE_BIT,
            )],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    // ms_6_5: always verify all 7 SM 6.6 quad intrinsics when mesh + subgroup quad exist;
    // gate derivative intrinsics cleanly on `meshAndTaskShaderDerivatives`
    // (VUID-RuntimeSpirv-meshAndTaskShaderDerivatives-10153).
    let run_ms = env.supports_mesh;
    let run_ms_derivs =
        env.supports_mesh && env.supports_cs_derivs_quads && env.supports_mesh_task_derivs;
    if run_ms {
        let (mps_spv, mps_b) = compile_hlsl_stage(
            "e450_qd_mps",
            SOLID_GREEN_PS,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let deriv_block = if run_ms_derivs {
            r#"
    float p = 2.0 * float(lx) + 3.0 * float(ly);
    float dx = ddx(p);
    float dy = ddy(p);
    float dxc = ddx_coarse(p);
    float dyc = ddy_coarse(p);
    float dxf = ddx_fine(p);
    float dyf = ddy_fine(p);
    float fw = fwidth(p);

    float g = float((lx & 1u) * (ly & 1u));
    float gf = ddx_fine(g);"#
        } else {
            r#"
    float dx = 0.0, dy = 0.0, dxc = 0.0, dyc = 0.0;
    float dxf = 0.0, dyf = 0.0, fw = 0.0, gf = 0.0;"#
        };
        let ms_hlsl = format!(
            r#"
RWByteAddressBuffer outBuf : register(u0);
struct MVert {{ float4 pos : SV_Position; }};
[outputtopology("triangle")]
[numthreads(4, 2, 1)]
void main(uint3 gtid : SV_GroupThreadID, out vertices MVert verts[3], out indices uint3 tris[1]) {{
    uint lx = gtid.x;
    uint ly = gtid.y;
    uint idx = lx + ly * 4u;
    float v = float(idx + 1u);
    float rx = QuadReadAcrossX(v);
    float ry = QuadReadAcrossY(v);
    float rd = QuadReadAcrossDiagonal(v);
    float rl = QuadReadLaneAt(v, 2u);
    float sx = QuadSwapX(v);
    float sy = QuadSwapY(v);
    float sd = QuadSwapDiagonal(v);
{deriv_block}
    uint b = {ms_off}u + idx * 64u;
    outBuf.Store4(b +  0, asuint(float4(rx, ry, rd, rl)));
    outBuf.Store4(b + 16, asuint(float4(sx, sy, sd, 0.0)));
    outBuf.Store4(b + 32, asuint(float4(dx, dy, dxc, dyc)));
    outBuf.Store4(b + 48, asuint(float4(dxf, dyf, fw, gf)));

    SetMeshOutputCounts(3, 1);
    if (idx == 0u) {{
        verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
        verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
        verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
        tris[0] = uint3(0, 1, 2);
    }}
}}
"#
        );
        let (ms_spv, ms_b) = compile_hlsl_stage("e450_qd_ms", &ms_hlsl, "main", "ms_6_5", 0);
        let ms_u0 = find_binding(&ms_b, DxbcBindingKind::StructuredUav, 0);
        let merged = merge_bindings(&[convert_bindings(&ms_b), convert_bindings(&mps_b)]);
        gfx_psos.push(make_mesh_pso(202, ms_spv, mps_spv, merged));
        cmds.push(D3d12ExecCommand::DispatchMesh {
            pso_id: 202,
            bindings: vec![uav_buf_slot(
                ms_u0,
                id_out,
                out_bytes,
                SHADER_STAGE_MESH_EXT,
            )],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[],
            &[(id_out, out_bytes as usize)],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute entry450 quad/deriv batch");
    let words = read_u32_vec(find_rb(&res.readback_buffers, id_out));

    // Verify ps_6_6 (4x4 = 16 pixels)
    let ps_base = (ps_off / 4) as usize;
    for py in 0..4u32 {
        for px in 0..4u32 {
            let idx = (px + py * 4) as usize;
            let s = ps_base + idx * 16;
            assert_quad_deriv_record("ps_6_6", idx, px, py, &words[s..s + 16], true, true);
        }
    }
    if run_cs_derivs {
        let cs_base = (cs_off / 4) as usize;
        for ly in 0..2u32 {
            for lx in 0..4u32 {
                let idx = (lx + ly * 4) as usize;
                let s = cs_base + idx * 16;
                assert_quad_deriv_record("cs_6_6", idx, lx, ly, &words[s..s + 16], true, true);
            }
        }
    }
    if run_ms {
        let ms_base = (ms_off / 4) as usize;
        for ly in 0..2u32 {
            for lx in 0..4u32 {
                let idx = (lx + ly * 4) as usize;
                let s = ms_base + idx * 16;
                assert_quad_deriv_record(
                    "ms_6_5",
                    idx,
                    lx,
                    ly,
                    &words[s..s + 16],
                    run_ms_derivs,
                    run_ms_derivs,
                );
            }
        }
    }
    eprintln!(
        "[entry450::quad_derivs] PASS adapter={} ps=ok cs={run_cs_derivs} ms_quad={run_ms} ms_deriv={run_ms_derivs}",
        env.info.device_name
    );
}

// ============================================================================
// Test 3: Binary DXIL quadOp, quadReadLaneAt, checkAccessFullyMapped,
//         texture2DMSGetSamplePosition, and multi-row eval* live on both GPUs
// ============================================================================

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
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_UNDEF: u32 = 3;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;

const DXOP_LOAD_INPUT: u64 = 4;
const DXOP_STORE_OUTPUT: u64 = 5;
const DXOP_CREATE_HANDLE: u64 = 57;
const DXOP_CHECK_ACCESS_FULLY_MAPPED: u64 = 71;
const DXOP_TEXTURE_GATHER: u64 = 73;
const DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION: u64 = 75;
const DXOP_EVAL_SNAPPED: u64 = 87;
const DXOP_EVAL_SAMPLE_INDEX: u64 = 88;
const DXOP_EVAL_CENTROID: u64 = 89;
const DXOP_THREAD_ID: u64 = 93;
const DXOP_QUAD_READ_LANE_AT: u64 = 122;
const DXOP_QUAD_OP: u64 = 123;
const DXOP_RAW_BUFFER_STORE: u64 = 140;

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn emit_vst(w: &mut BitcodeWriter, entries: &[(u64, &str)]) {
    let vb = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(id, name) in entries {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vb);
}

fn build_dxil_cs_quad_checkaccess_bc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..15)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[16]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5: Handle
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6: ResRet.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 3, 2, 2, 4]); // 8: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 9: threadId
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 3]); // 10: quadOp.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 2]); // 11: quadReadLaneAt.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2]); // 12: textureGather
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 2, 2]); // 13: checkAccessFullyMapped
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 3, 2]); // 14: rawBufferStore.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 15: unused slot
    w.end_subblock(4, tb);

    // Module functions (0..=7)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: threadId
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: quadOp
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: quadReadLaneAt
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 5: textureGather
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 6: checkAccessFullyMapped
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 7: rawBufferStore

    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.threadId.i32"),
            (3, "dx.op.quadOp.f32"),
            (4, "dx.op.quadReadLaneAt.f32"),
            (5, "dx.op.textureGather.f32"),
            (6, "dx.op.checkAccessFullyMapped"),
            (7, "dx.op.rawBufferStore.i32"),
        ],
    );

    // Module constants (IDs 8..=15)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_6 = 8usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]);
    let c_0 = 9usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_1 = 10usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_2 = 11usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_4 = 12usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let c_8 = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]);
    let c_11 = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]);
    let c_16 = 15usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]);
    w.end_subblock(4, mcb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md_idx = 1usize;
    let push_md = |w: &mut BitcodeWriter, md_idx: &mut usize, code: u32, ops: &[u64]| -> usize {
        w.write_unabbrev(4, code, ops);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let push_md_str = |w: &mut BitcodeWriter, md_idx: &mut usize, s: &str| -> usize {
        write_str_rec(w, 4, METADATA_STRING, s);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let md_cs = push_md_str(&mut w, &mut md_idx, "cs");
    let md_6 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_6 as u64]);
    let md_sm = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_cs as u64, md_6 as u64, md_6 as u64],
    );
    let md_0 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_0 as u64]);
    let md_1 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_1 as u64]);
    let md_2 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_2 as u64]);
    let md_4 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_4 as u64]);
    let md_8 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_8 as u64]);
    let md_11 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_11 as u64]);
    let md_srv0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_2 as u64,
        ],
    );
    let md_srvs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_srv0 as u64]);
    let md_uav0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_11 as u64,
        ],
    );
    let md_uavs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_uav0 as u64]);
    let md_smp0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_0 as u64, 0, 0, md_0 as u64, md_0 as u64, md_1 as u64],
    );
    let md_smps = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_smp0 as u64]);
    let md_res = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_srvs as u64, md_uavs as u64, 0, md_smps as u64],
    );
    let md_nt = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_8 as u64, md_1 as u64, md_1 as u64],
    );
    let md_props = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_4 as u64, md_nt as u64],
    );
    let md_main_name = push_md_str(&mut w, &mut md_idx, "main");
    let md_main_fn = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[7, 0]);
    let md_ep = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_main_fn as u64,
            md_main_name as u64,
            0,
            0,
            md_props as u64,
        ],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm as u64 - 1]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_res as u64 - 1]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep as u64 - 1]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

    // Local constants (starting at ID 16)
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let mut nid = 16usize;
    let push_i32 = |w: &mut BitcodeWriter, nid: &mut usize, v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = *nid;
        *nid += 1;
        id
    };
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let lc_op_ch = push_i32(&mut w, &mut nid, DXOP_CREATE_HANDLE as i64);
    let lc_op_tid = push_i32(&mut w, &mut nid, DXOP_THREAD_ID as i64);
    let lc_op_qop = push_i32(&mut w, &mut nid, DXOP_QUAD_OP as i64);
    let lc_op_qrl = push_i32(&mut w, &mut nid, DXOP_QUAD_READ_LANE_AT as i64);
    let lc_op_gat = push_i32(&mut w, &mut nid, DXOP_TEXTURE_GATHER as i64);
    let lc_op_chk = push_i32(&mut w, &mut nid, DXOP_CHECK_ACCESS_FULLY_MAPPED as i64);
    let lc_op_rbs = push_i32(&mut w, &mut nid, DXOP_RAW_BUFFER_STORE as i64);
    let lc_32 = push_i32(&mut w, &mut nid, 32);
    let lc_sent = push_i32(&mut w, &mut nid, 0x4500_0003);
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]);
    let lc_i32_undef = nid;
    nid += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let lc_false = push_i32(&mut w, &mut nid, 0);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let lc_i8_0 = push_i32(&mut w, &mut nid, 0);
    let lc_i8_1 = push_i32(&mut w, &mut nid, 1);
    let lc_i8_2 = push_i32(&mut w, &mut nid, 2);
    let lc_i8_3 = push_i32(&mut w, &mut nid, 3);
    let lc_i8_15 = push_i32(&mut w, &mut nid, 15);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.25f32.to_bits())]);
    let lc_f_025 = nid;
    nid += 1;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.75f32.to_bits())]);
    let lc_f_075 = nid;
    nid += 1;
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]);
    let lc_f_undef = nid;
    nid += 1;
    w.end_subblock(4, fcb);

    let mut cur = nid;
    let rel = |c: usize, t: usize| (c - t) as u64;
    let call_ret = |w: &mut BitcodeWriter, cur: &mut usize, callee: usize, args: &[usize]| {
        let id = *cur;
        let mut ops = vec![0u64, 0u64, (id - callee) as u64];
        for &a in args {
            ops.push((id - a) as u64);
        }
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
        *cur += 1;
        id
    };
    let call_void = |w: &mut BitcodeWriter, cur: usize, callee: usize, args: &[usize]| {
        let mut ops = vec![0u64, 0u64, (cur - callee) as u64];
        for &a in args {
            ops.push((cur - a) as u64);
        }
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    };

    let h_srv = call_ret(
        &mut w,
        &mut cur,
        1,
        &[lc_op_ch, lc_i8_0, c_0, c_0, lc_false],
    );
    let h_uav = call_ret(
        &mut w,
        &mut cur,
        1,
        &[lc_op_ch, lc_i8_1, c_0, c_0, lc_false],
    );
    let h_smp = call_ret(
        &mut w,
        &mut cur,
        1,
        &[lc_op_ch, lc_i8_3, c_0, c_0, lc_false],
    );

    let tid = call_ret(&mut w, &mut cur, 2, &[lc_op_tid, c_0]);
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, tid), rel(cur, c_1), 0]); // tid + 1
    let tid_p1 = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, tid_p1), 1, 5]); // uitofp -> f32
    let val_f = cur;
    cur += 1;

    // Independent quadOp(0,1,2) and quadReadLaneAt(lane=2) directly on val_f
    let qx = call_ret(&mut w, &mut cur, 3, &[lc_op_qop, val_f, lc_i8_0]);
    let qy = call_ret(&mut w, &mut cur, 3, &[lc_op_qop, val_f, lc_i8_1]);
    let qd = call_ret(&mut w, &mut cur, 3, &[lc_op_qop, val_f, lc_i8_2]);
    let qb = call_ret(&mut w, &mut cur, 4, &[lc_op_qrl, val_f, c_2]);

    // Even lanes gather tile (0,0) (mapped); odd lanes gather tile (1,0) (unmapped).
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, tid), rel(cur, c_1), 10]); // tid & 1
    let odd_i = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CMP2,
        &[rel(cur, odd_i), rel(cur, c_0), 33],
    ); // icmp ne 0
    let is_odd = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(cur, lc_f_075), rel(cur, lc_f_025), rel(cur, is_odd)],
    );
    let u_sel = cur;
    cur += 1;

    let gat = call_ret(
        &mut w,
        &mut cur,
        5,
        &[
            lc_op_gat, h_srv, h_smp, u_sel, lc_f_025, lc_f_undef, lc_f_undef, c_0, c_0, c_0,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, gat), 0]);
    let g_r = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, gat), 4]);
    let g_st = cur;
    cur += 1;
    let ok_b = call_ret(&mut w, &mut cur, 6, &[lc_op_chk, g_st]);
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, ok_b), 2, 1]); // zext i1 -> i32
    let ok_i = cur;
    cur += 1;

    // Bitcast floats to i32 for rawBufferStore.i32
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, qx), 2, 11]);
    let qx_i = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, qy), 2, 11]);
    let qy_i = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, qd), 2, 11]);
    let qd_i = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, qb), 2, 11]);
    let qb_i = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, g_r), 2, 11]);
    let gr_i = cur;
    cur += 1;

    // Store 8 u32 words per thread at byte offset tid * 32
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, lc_32), 2],
    ); // tid * 32
    let base0 = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, base0), rel(cur, c_16), 0],
    ); // base0 + 16
    let base1 = cur;
    cur += 1;

    call_void(
        &mut w,
        cur,
        7,
        &[
            lc_op_rbs,
            h_uav,
            base0,
            lc_i32_undef,
            qx_i,
            qy_i,
            qd_i,
            qb_i,
            lc_i8_15,
            c_4,
        ],
    );
    call_void(
        &mut w,
        cur,
        7,
        &[
            lc_op_rbs,
            h_uav,
            base1,
            lc_i32_undef,
            gr_i,
            ok_i,
            tid,
            lc_sent,
            lc_i8_15,
            c_4,
        ],
    );

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

fn build_dxil_ps_msaa_pos_and_multirow_eval_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..15)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[16]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5: Handle
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.SamplePos");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1]); // 6: { f32, f32 }
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 3, 2, 2, 4]); // 8: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 9: loadInput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2]); // 10: texture2DMSGetSamplePosition
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3]); // 11: evalCentroid
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 12: evalSampleIndex
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2, 2]); // 13: evalSnapped
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 14: storeOutput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 15: unused
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: texture2DMSGetSamplePosition
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: evalCentroid
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 5: evalSampleIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 6: evalSnapped
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 7: storeOutput.f32

    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.loadInput.f32"),
            (3, "dx.op.texture2DMSGetSamplePosition"),
            (4, "dx.op.evalCentroid.f32"),
            (5, "dx.op.evalSampleIndex.f32"),
            (6, "dx.op.evalSnapped.f32"),
            (7, "dx.op.storeOutput.f32"),
        ],
    );

    // Module constants (IDs 8..=13)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_6 = 8usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]);
    let c_0 = 9usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_1 = 10usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_2 = 11usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_3 = 12usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    let c_4 = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    w.end_subblock(4, mcb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md_idx = 1usize;
    let push_md = |w: &mut BitcodeWriter, md_idx: &mut usize, code: u32, ops: &[u64]| -> usize {
        w.write_unabbrev(4, code, ops);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let push_md_str = |w: &mut BitcodeWriter, md_idx: &mut usize, s: &str| -> usize {
        write_str_rec(w, 4, METADATA_STRING, s);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let md_ps = push_md_str(&mut w, &mut md_idx, "ps");
    let md_6 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_6 as u64]);
    let md_sm = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_ps as u64, md_6 as u64, md_6 as u64],
    );
    let md_0 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_0 as u64]);
    let md_1 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_1 as u64]);
    let md_2 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_2 as u64]);
    let md_3 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_3 as u64]);
    let md_4 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_4 as u64]);

    // SRV t0: Texture2DMS (shape 3)
    let md_srv0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_3 as u64,
        ],
    );
    let md_srvs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_srv0 as u64]);
    let md_res = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_srvs as u64, 0, 0, 0],
    );

    // Input signatures:
    // sig_id=0: SV_Position (sys_val=1, start_row=0, rows=1, cols=4, interp=4 noperspective)
    // sig_id=1: TEXCOORD0 (multi-row: start_row=1, rows=2 -> row 0=Location 1 trap, row 1=Location 2 linear UV!)
    let md_pos = push_md_str(&mut w, &mut md_idx, "SV_Position");
    let md_tc = push_md_str(&mut w, &mut md_idx, "TEXCOORD");
    let md_idx0 = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_0 as u64]);
    let md_in_pos = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            md_pos as u64,
            md_3 as u64,
            md_1 as u64,
            md_idx0 as u64,
            md_4 as u64,
            md_1 as u64,
            md_4 as u64,
            md_0 as u64,
            md_0 as u64,
            0,
        ],
    );
    let md_in_tc = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_1 as u64, // sig_id = 1
            md_tc as u64,
            md_3 as u64, // float
            md_0 as u64, // arbitrary
            md_idx0 as u64,
            md_2 as u64, // linear
            md_2 as u64, // rows = 2 (Locations 1 and 2!)
            md_4 as u64, // cols = 4
            md_1 as u64, // start_row = 1
            md_0 as u64,
            0,
        ],
    );
    let md_ins = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_in_pos as u64, md_in_tc as u64],
    );

    let md_tgt = push_md_str(&mut w, &mut md_idx, "SV_Target");
    let md_idx1 = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_1 as u64]);
    let md_out0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            md_tgt as u64,
            md_3 as u64,
            md_0 as u64,
            md_idx0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_4 as u64,
            md_0 as u64,
            md_0 as u64,
            0,
        ],
    );
    let md_out1 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_1 as u64,
            md_tgt as u64,
            md_3 as u64,
            md_0 as u64,
            md_idx1 as u64,
            md_0 as u64,
            md_1 as u64,
            md_4 as u64,
            md_1 as u64,
            md_0 as u64,
            0,
        ],
    );
    let md_outs = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_out0 as u64, md_out1 as u64],
    );
    let md_sigs = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_ins as u64, md_outs as u64, 0],
    );
    let md_main_name = push_md_str(&mut w, &mut md_idx, "main");
    let md_main_fn = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[7, 0]);
    let md_ep = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_main_fn as u64, md_main_name as u64, md_sigs as u64, 0, 0],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm as u64 - 1]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_res as u64 - 1]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep as u64 - 1]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let mut nid = 14usize;
    let push_i32 = |w: &mut BitcodeWriter, nid: &mut usize, v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        let id = *nid;
        *nid += 1;
        id
    };
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let lc_op_ch = push_i32(&mut w, &mut nid, DXOP_CREATE_HANDLE as i64);
    let lc_op_li = push_i32(&mut w, &mut nid, DXOP_LOAD_INPUT as i64);
    let lc_op_mspos = push_i32(
        &mut w,
        &mut nid,
        DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION as i64,
    );
    let lc_op_ec = push_i32(&mut w, &mut nid, DXOP_EVAL_CENTROID as i64);
    let lc_op_es = push_i32(&mut w, &mut nid, DXOP_EVAL_SAMPLE_INDEX as i64);
    let lc_op_eo = push_i32(&mut w, &mut nid, DXOP_EVAL_SNAPPED as i64);
    let lc_op_out = push_i32(&mut w, &mut nid, DXOP_STORE_OUTPUT as i64);
    let lc_neg4 = push_i32(&mut w, &mut nid, -4);
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]);
    let lc_i32_undef = nid;
    nid += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let lc_false = push_i32(&mut w, &mut nid, 0);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let lc_c0 = push_i32(&mut w, &mut nid, 0);
    let lc_c1 = push_i32(&mut w, &mut nid, 1);
    let lc_c2 = push_i32(&mut w, &mut nid, 2);
    let lc_c3 = push_i32(&mut w, &mut nid, 3);
    w.end_subblock(4, fcb);

    let mut cur = nid;
    let rel = |c: usize, t: usize| (c - t) as u64;
    let call_ret = |w: &mut BitcodeWriter, cur: &mut usize, callee: usize, args: &[usize]| {
        let id = *cur;
        let mut ops = vec![0u64, 0u64, (id - callee) as u64];
        for &a in args {
            ops.push((id - a) as u64);
        }
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
        *cur += 1;
        id
    };
    let call_void = |w: &mut BitcodeWriter, cur: usize, callee: usize, args: &[usize]| {
        let mut ops = vec![0u64, 0u64, (cur - callee) as u64];
        for &a in args {
            ops.push((cur - a) as u64);
        }
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    };

    let h_ms = call_ret(&mut w, &mut cur, 1, &[lc_op_ch, lc_c0, c_0, c_0, lc_false]);
    // Dynamic sample index = uint(SV_Position.x) & 3
    let pos_x = call_ret(
        &mut w,
        &mut cur,
        2,
        &[lc_op_li, c_0, c_0, lc_c0, lc_i32_undef],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, pos_x), 2, 3]); // fptoui -> i32
    let pos_xu = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, pos_xu), rel(cur, c_3), 10],
    ); // & 3
    let sidx = cur;
    cur += 1;

    let spos = call_ret(&mut w, &mut cur, 3, &[lc_op_mspos, h_ms, sidx]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, spos), 0]);
    let spx = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, spos), 1]);
    let spy = cur;
    cur += 1;

    // Multi-row eval* targeting sig_id=1, row=1 -> MUST read Location 2 (linear u, v), NOT Location 1 (trap 10.0)
    let ec_u = call_ret(&mut w, &mut cur, 4, &[lc_op_ec, c_1, c_1, lc_c0]);
    let es_u = call_ret(&mut w, &mut cur, 5, &[lc_op_es, c_1, c_1, lc_c0, c_2]);
    let eo_u = call_ret(
        &mut w,
        &mut cur,
        6,
        &[lc_op_eo, c_1, c_1, lc_c0, c_4, lc_neg4],
    );
    let eo_v = call_ret(
        &mut w,
        &mut cur,
        6,
        &[lc_op_eo, c_1, c_1, lc_c1, c_4, lc_neg4],
    );
    // Guard: row=0 on sig_id=1 -> Location 1 trap value (10.0)
    let trap_r0 = call_ret(&mut w, &mut cur, 4, &[lc_op_ec, c_1, c_0, lc_c0]);
    // Also read SV_Target1.w from Location 2 col 2 (constant 3.0) via evalCentroid
    let loc2_c2 = call_ret(&mut w, &mut cur, 4, &[lc_op_ec, c_1, c_1, lc_c2]);

    // SV_Target0: (spx, spy, ec_u, es_u)
    for (col_c, val_id) in [(lc_c0, spx), (lc_c1, spy), (lc_c2, ec_u), (lc_c3, es_u)] {
        call_void(&mut w, cur, 7, &[lc_op_out, c_0, c_0, col_c, val_id]);
    }
    // SV_Target1: (eo_u, eo_v, trap_r0, loc2_c2)
    for (col_c, val_id) in [
        (lc_c0, eo_u),
        (lc_c1, eo_v),
        (lc_c2, trap_r0),
        (lc_c3, loc2_c2),
    ] {
        call_void(&mut w, cur, 7, &[lc_op_out, c_1, c_0, col_c, val_id]);
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 6, &w.finish());
    let isgn = encode_dxbc_signature_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0x0F),
        ("TEXCOORD", 0, 0, 3, 1, 0x0F),
        ("TEXCOORD", 1, 0, 3, 2, 0x0F),
    ]);
    let osgn = encode_dxbc_signature_chunk(&[
        ("SV_Target", 0, 0, 3, 0, 0x0F),
        ("SV_Target", 1, 0, 3, 1, 0x0F),
    ]);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"DXIL", &chunk)])
}

#[test]
fn entry450_binary_dxil_quad_checkaccess_mspos_eval_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("dxil_quad_eval") else {
        return;
    };
    if !env.supports_subgroup_quad || !env.supports_sparse_img2d || !env.supports_shader_residency {
        eprintln!(
            "[entry450::dxil_quad_eval] SKIP: subg_quad={} sparse2d={} residency={}",
            env.supports_subgroup_quad, env.supports_sparse_img2d, env.supports_shader_residency
        );
        return;
    }

    // Build binary DXIL containers
    let cs_chunk = wrap_bitcode_as_dxil_chunk(
        DxbcProgramStage::Compute,
        6,
        6,
        &build_dxil_cs_quad_checkaccess_bc(),
    );
    let cs_dxbc = build_dxbc_container(&[(b"DXIL", &cs_chunk)]);
    let (cs_spv, cs_b) = compile_dxil_stage("e450_dxil_cs", &cs_dxbc);

    let ps_dxbc = build_dxil_ps_msaa_pos_and_multirow_eval_dxbc();
    let (ps_spv, ps_b) = compile_dxil_stage("e450_dxil_ps", &ps_dxbc);

    let vs_hlsl = r#"
struct VsOut {
    float4 pos : SV_Position;
    float4 trap0 : TEXCOORD0;
    float4 lin1 : TEXCOORD1;
};
VsOut main(uint vid : SV_VertexID) {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    VsOut o;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.trap0 = float4(10.0, 20.0, 30.0, 40.0);
    o.lin1 = float4(uv.x * 4.0, uv.y * 4.0, 3.0, 7.0);
    return o;
}
"#;
    let (vs_spv, _) = compile_hlsl_stage("e450_dxil_eval_vs", vs_hlsl, "main", "vs_6_0", 0);

    // CS reads 4x4=16px from 4x MSAA MRT0 & MRT1 via Texture2DMS::Load(coord, 0)
    let dump_ms_hlsl = r#"
Texture2DMS<float4> ms0 : register(t0);
Texture2DMS<float4> ms1 : register(t1);
RWByteAddressBuffer outBuf : register(u0);
[numthreads(4, 4, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float4 a = ms0.Load(int2(tid.xy), 0);
    float4 b = ms1.Load(int2(tid.xy), 0);
    uint off = (tid.x + tid.y * 4u) * 32u;
    outBuf.Store4(off +  0, asuint(a));
    outBuf.Store4(off + 16, asuint(b));
}
"#;
    let (dump_spv, dump_b) =
        compile_hlsl_stage("e450_dxil_ms_dump", dump_ms_hlsl, "main", "cs_6_6", 0);

    // Create 2x2 diagonal sparse 2D RGBA8 texture for CS binary DXIL checkAccessFullyMapped
    let id_sp = 45050u64;
    let id_cs_out = 45051u64;
    let id_ms_srv = 45052u64;
    let id_rt0 = 45053u64;
    let id_rt1 = 45054u64;
    let id_ps_out = 45055u64;
    let id_up = 45056u64;

    let (sw, sh, spitch) = create_sparse_2x2_diag_tex(
        &mut env.exec,
        45040,
        id_sp,
        45041,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let up_s00 = pack_rgba8_tile(sw, sh, spitch, [200, 50, 90, 255]);
    let cs_out_bytes = 8u64 * 32; // 8 threads * 8 u32 words
    let ps_out_bytes = 16u64 * 32; // 16 pixels * 8 u32 words

    let resources = vec![
        buf_spec(id_cs_out, cs_out_bytes, false, true),
        buf_spec(id_ps_out, ps_out_bytes, false, true),
        buf_spec(id_up, u64::from(spitch * sh), true, false),
        tex2d_msaa_spec(id_ms_srv, 4, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        tex2d_msaa_spec(id_rt0, 4, 4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
        tex2d_msaa_spec(id_rt1, 4, 4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
    ];

    let cs_slots: Vec<D3d12ExecBoundSlot> = cs_b
        .iter()
        .map(|b| {
            let payload = match b.kind {
                DxbcBindingKind::TextureSrv => srv_tex2d(id_sp, DXGI_FORMAT_R8G8B8A8_UNORM),
                DxbcBindingKind::Sampler => point_clamp_sampler(),
                DxbcBindingKind::StructuredUav => D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_cs_out,
                    offset: 0,
                    size: cs_out_bytes,
                },
                other => panic!("unexpected DXIL CS binding: {other:?}"),
            };
            D3d12ExecBoundSlot {
                spirv_binding: b.spirv_binding,
                kind: binding_kind_code(b.kind),
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload,
            }
        })
        .collect();

    let ps_slots: Vec<D3d12ExecBoundSlot> = ps_b
        .iter()
        .map(|b| {
            let payload = match b.kind {
                DxbcBindingKind::TextureSrv => srv_tex2d_ms(id_ms_srv, DXGI_FORMAT_R8G8B8A8_UNORM),
                other => panic!("unexpected DXIL PS binding: {other:?}"),
            };
            D3d12ExecBoundSlot {
                spirv_binding: b.spirv_binding,
                kind: binding_kind_code(b.kind),
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload,
            }
        })
        .collect();

    let dump_slots: Vec<D3d12ExecBoundSlot> = dump_b
        .iter()
        .map(|b| {
            let payload = match (b.kind, b.register) {
                (DxbcBindingKind::TextureSrv, 0) => {
                    srv_tex2d_ms(id_rt0, DXGI_FORMAT_R32G32B32A32_FLOAT)
                }
                (DxbcBindingKind::TextureSrv, 1) => {
                    srv_tex2d_ms(id_rt1, DXGI_FORMAT_R32G32B32A32_FLOAT)
                }
                (DxbcBindingKind::StructuredUav, 0) => D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_ps_out,
                    offset: 0,
                    size: ps_out_bytes,
                },
                other => panic!("unexpected dump binding: {other:?}"),
            };
            D3d12ExecBoundSlot {
                spirv_binding: b.spirv_binding,
                kind: binding_kind_code(b.kind),
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload,
            }
        })
        .collect();

    let mut gfx_pso = make_gfx_pso(
        301,
        vs_spv,
        ps_spv,
        convert_bindings(&ps_b),
        &[
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        ],
    );
    gfx_pso.sample_count = 4;

    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: 300,
            cs_spirv: cs_spv,
            bindings: convert_bindings(&cs_b),
        },
        D3d12ExecComputePsoSpec {
            id: 302,
            cs_spirv: dump_spv,
            bindings: convert_bindings(&dump_b),
        },
    ];

    let cmds = vec![
        fill_zero_cmd(id_cs_out, cs_out_bytes),
        fill_zero_cmd(id_ps_out, ps_out_bytes),
        D3d12ExecCommand::CopyBufferToTexture {
            src_buf_id: id_up,
            src_offset: 0,
            row_pitch: spitch,
            dst_tex_id: id_sp,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            width: sw,
            height: sh,
            depth: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 300,
            bindings: cs_slots,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt0,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: id_rt1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(id_rt0, 0),
                D3d12ExecRenderTarget::mip(id_rt1, 0),
            ],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 301,
            bindings: ps_slots,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 302,
            bindings: dump_slots,
            x: 1,
            y: 1,
            z: 1,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[(id_up, up_s00.as_slice())],
            &[
                (id_cs_out, cs_out_bytes as usize),
                (id_ps_out, ps_out_bytes as usize),
            ],
            &[gfx_pso],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute entry450 binary DXIL batch");

    // Verify CS: quadOp(0,1,2), quadReadLaneAt(2), checkAccessFullyMapped on mapped/unmapped tiles
    let cs_w = read_u32_vec(find_rb(&res.readback_buffers, id_cs_out));
    for tid in 0..8u32 {
        let base = (tid * 8) as usize;
        let qx = f32::from_bits(cs_w[base]);
        let qy = f32::from_bits(cs_w[base + 1]);
        let qd = f32::from_bits(cs_w[base + 2]);
        let qb = f32::from_bits(cs_w[base + 3]);
        let gr = f32::from_bits(cs_w[base + 4]);
        let ok = cs_w[base + 5];
        let got_tid = cs_w[base + 6];
        let sent = cs_w[base + 7];

        assert_eq!(got_tid, tid, "CS tid echo mismatch");
        assert_eq!(sent, 0x4500_0003, "CS sentinel mismatch");
        let exp_x = ((tid ^ 1) + 1) as f32;
        let exp_y = ((tid ^ 2) + 1) as f32;
        let exp_d = ((tid ^ 3) + 1) as f32;
        let exp_b = (((tid & !3) + 2) + 1) as f32;
        assert!((qx - exp_x).abs() <= 1e-4, "tid={tid} qx={qx} exp={exp_x}");
        assert!((qy - exp_y).abs() <= 1e-4, "tid={tid} qy={qy} exp={exp_y}");
        assert!((qd - exp_d).abs() <= 1e-4, "tid={tid} qd={qd} exp={exp_d}");
        assert!((qb - exp_b).abs() <= 1e-4, "tid={tid} qb={qb} exp={exp_b}");

        if (tid & 1) == 0 {
            assert_eq!(ok, 1, "tid={tid} mapped tile (0,0) must report resident=1");
            assert!(
                (gr - 200.0 / 255.0).abs() <= 0.01,
                "tid={tid} mapped tile (0,0) GatherRed got={gr}"
            );
        } else {
            assert_eq!(
                ok, 0,
                "tid={tid} unmapped tile (1,0) must report resident=0"
            );
        }
    }

    // Verify PS: texture2DMSGetSamplePosition + multi-row evalCentroid/evalSampleIndex/evalSnapped
    const P4: [(f32, f32); 4] = [
        (-2.0 / 16.0, -6.0 / 16.0),
        (6.0 / 16.0, -2.0 / 16.0),
        (-6.0 / 16.0, 2.0 / 16.0),
        (2.0 / 16.0, 6.0 / 16.0),
    ];
    let ps_f = read_f32_vec(find_rb(&res.readback_buffers, id_ps_out));
    for py in 0..4u32 {
        for px in 0..4u32 {
            let base = ((px + py * 4) * 8) as usize;
            let spx = ps_f[base];
            let spy = ps_f[base + 1];
            let ec_u = ps_f[base + 2];
            let es_u = ps_f[base + 3];
            let eo_u = ps_f[base + 4];
            let eo_v = ps_f[base + 5];
            let trap_r0 = ps_f[base + 6];
            let loc2_c2 = ps_f[base + 7];

            let (exp_sx, exp_sy) = P4[(px & 3) as usize];
            assert!(
                (spx - exp_sx).abs() <= 1e-4 && (spy - exp_sy).abs() <= 1e-4,
                "px={px} py={py}: GetSamplePosition got=({spx},{spy}) exp=({exp_sx},{exp_sy})"
            );
            assert!(
                (trap_r0 - 10.0).abs() <= 1e-2,
                "px={px} py={py}: row=0 trap Location 1 mismatch got={trap_r0}"
            );
            assert!(
                (loc2_c2 - 3.0).abs() <= 1e-2,
                "px={px} py={py}: row=1 col=2 Location 2 mismatch got={loc2_c2}"
            );

            let exp_u_center = px as f32 + 0.5;
            let exp_u_sample2 = exp_u_center + P4[2].0; // -0.375
            let exp_u_snap = exp_u_center + 4.0 / 16.0; // +0.25
            let exp_v_snap = py as f32 + 0.5 - 4.0 / 16.0; // -0.25
                                                           // Per GLSL.std.450, InterpolateAtCentroid may pick any covered sample/centroid
                                                           // inside [px, px+1] (RTX 4060 Ti uses pixel center 0.5; llvmpipe uses sample 0
                                                           // at 0.5 - 2/16 = 0.375 when sample-rate shading is active).
            assert!(
                (ec_u - exp_u_center).abs() <= 0.15,
                "px={px} py={py}: evalCentroid(row=1) got={ec_u} exp={exp_u_center}"
            );
            assert!(
                (es_u - exp_u_sample2).abs() <= 0.1,
                "px={px} py={py}: evalSampleIndex(row=1, s=2) got={es_u} exp={exp_u_sample2}"
            );
            assert!(
                (eo_u - exp_u_snap).abs() <= 0.1,
                "px={px} py={py}: evalSnapped(row=1, +4,-4).u got={eo_u} exp={exp_u_snap}"
            );
            assert!(
                (eo_v - exp_v_snap).abs() <= 0.1,
                "px={px} py={py}: evalSnapped(row=1, +4,-4).v got={eo_v} exp={exp_v_snap}"
            );
        }
    }
    eprintln!(
        "[entry450::dxil_quad_eval] PASS adapter={} cs_quad_sparse=ok ps_mspos_multirow_eval=ok",
        env.info.device_name
    );
}

// ============================================================================
// Test 4: Combined multi-feature stress test in ONE multi-pass batch:
//         DispatchIndirectCounted + DrawIndexedIndirect + 4x MSAA Resolve +
//         CopyTextureToBuffer + 64-bit Timestamp QueryHeap
// ============================================================================

#[test]
fn entry450_combined_indirect_msaa_resolve_copy_timestamp_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("combined_stress") else {
        return;
    };

    let ts_bits = env
        .exec
        .queue_timestamp_valid_bits(D3d12ExecQueueKind::Direct);
    let ts_freq = env.exec.timestamp_frequency(D3d12ExecQueueKind::Direct);
    const QH_TS: u64 = 45070;
    if ts_bits > 0 {
        env.exec
            .create_query_heap(QH_TS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4)
            .expect("create timestamp query heap");
    }

    let setup_hlsl = r#"
RWByteAddressBuffer dispCnt : register(u0);
RWByteAddressBuffer drawCnt : register(u1);
[numthreads(1, 1, 1)]
void main() {
    dispCnt.Store(16, 2u);
    drawCnt.Store(16, 2u);
}
"#;
    let accum_hlsl = r#"
RWByteAddressBuffer stats : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 gid : SV_GroupID) {
    uint prev = 0;
    stats.InterlockedAdd(0, 1u, prev);
    stats.InterlockedAdd(4, gid.x + 1u, prev);
}
"#;
    let vs_hlsl = r#"
struct VsIn {
    float2 pos : POSITION;
    uint iid : SV_InstanceID;
};
struct VsOut {
    float4 pos : SV_Position;
    nointerpolation uint iid : INSTID;
};
VsOut main(VsIn i) {
    VsOut o;
    o.pos = float4(i.pos, 0.0, 1.0);
    o.iid = i.iid;
    return o;
}
"#;
    let ps_hlsl = r#"
StructuredBuffer<uint> stats : register(t0);
struct PsIn {
    float4 pos : SV_Position;
    nointerpolation uint iid : INSTID;
    uint sidx : SV_SampleIndex;
};
float4 main(PsIn i) : SV_Target0 {
    // Only valid when DispatchIndirectCounted produced count=3 groups, sum=4.
    float ok = (stats[0] == 3u && stats[1] == 4u) ? 1.0 : 0.0;
    if (i.iid == 0u) {
        // Quad 0 (left half): samples 0,1 = red, samples 2,3 = blue -> resolves to ~(128, 0, 128, 255)!
        return (i.sidx < 2u) ? float4(ok, 0.0, 0.0, 1.0) : float4(0.0, 0.0, ok, 1.0);
    } else if (i.iid == 1u) {
        // Quad 1 (top-right): solid green
        return float4(0.0, ok, 0.0, 1.0);
    } else {
        // Unexecuted quads (iid >= 2): bright magenta sentinel if count clamp ever fails
        return float4(1.0, 0.0, 1.0, 1.0);
    }
}
"#;

    let (setup_spv, setup_b) = compile_hlsl_stage("e450_st_setup", setup_hlsl, "main", "cs_6_6", 0);
    let (accum_spv, accum_b) = compile_hlsl_stage("e450_st_accum", accum_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, vs_b) = compile_hlsl_stage("e450_st_vs", vs_hlsl, "main", "vs_6_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e450_st_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    // DispatchIndirectCounted args: stride=32, offset=16 -> entries (1,1,1), (2,1,1), (7,1,1)
    let mut disp_args = [0u32; 4 * 8];
    for (i, gx) in [1u32, 2, 7, 11].into_iter().enumerate() {
        let base = 4 + i * 8;
        disp_args[base] = gx;
        disp_args[base + 1] = 1;
        disp_args[base + 2] = 1;
    }
    let disp_args_bytes: Vec<u8> = disp_args.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Geometry: 3 quads (quad 0 left half, quad 1 top-right, quad 2 bottom-right trap)
    #[rustfmt::skip]
    let verts: [f32; 24] = [
        // Quad 0: x in [-1, 0], y in [-1, 1]
        -1.0, -1.0,   0.0, -1.0,   0.0,  1.0,  -1.0,  1.0,
        // Quad 1: x in [0, 1], y in [0, 1] (top-right in D3D12 NDC -> y_px in [0, 8))
         0.0,  0.0,   1.0,  0.0,   1.0,  1.0,   0.0,  1.0,
        // Quad 2 (should NOT draw): x in [0, 1], y in [-1, 0] (bottom-right -> y_px in [8, 16))
         0.0, -1.0,   1.0, -1.0,   1.0,  0.0,   0.0,  0.0,
    ];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let indices: [u32; 18] = [
        0, 1, 2, 0, 2, 3, // quad 0
        4, 5, 6, 4, 6, 7, // quad 1
        8, 9, 10, 8, 10, 11, // quad 2
    ];
    let ib_bytes: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();

    // DrawIndexedIndirect args: stride=32, offset=16 -> 3 entries (count=2 clamps out entry 2!)
    let mut draw_args = [0u32; 4 * 8];
    for i in 0..3u32 {
        let base = 4 + (i * 8) as usize;
        draw_args[base] = 6; // index_count
        draw_args[base + 1] = 1; // instance_count
        draw_args[base + 2] = i * 6; // first_index
        draw_args[base + 3] = 0; // vertex_offset
        draw_args[base + 4] = i; // first_instance -> SV_InstanceID
    }
    let draw_args_bytes: Vec<u8> = draw_args.iter().flat_map(|v| v.to_le_bytes()).collect();

    const RT_W: u32 = 16;
    const RT_H: u32 = 16;
    const ROW_PITCH: u32 = 256;
    const RB_IMG_BYTES: usize = (ROW_PITCH * RT_H) as usize;
    const TS_BUF_BYTES: usize = 256;
    const TS_OFF: u64 = 32;
    const SENTINEL: u8 = 0xA5;

    let id_disp_args = 45080u64;
    let id_disp_cnt = 45081u64;
    let id_stats = 45082u64;
    let id_vb = 45083u64;
    let id_ib = 45084u64;
    let id_draw_args = 45085u64;
    let id_draw_cnt = 45086u64;
    let id_msaa = 45087u64;
    let id_resolved = 45088u64;
    let id_rb_img = 45089u64;
    let id_rb_ts = 45090u64;

    let resources = vec![
        buf_spec(id_disp_args, disp_args_bytes.len() as u64, true, false),
        buf_spec(id_disp_cnt, 64, false, false),
        buf_spec(id_stats, 64, false, true),
        buf_spec(id_vb, vb_bytes.len() as u64, true, false),
        buf_spec(id_ib, ib_bytes.len() as u64, true, false),
        buf_spec(id_draw_args, draw_args_bytes.len() as u64, true, false),
        buf_spec(id_draw_cnt, 64, false, false),
        tex2d_msaa_spec(id_msaa, RT_W, RT_H, 4, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        tex2d_spec(id_resolved, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        buf_spec(id_rb_img, RB_IMG_BYTES as u64, false, true),
        buf_spec(id_rb_ts, TS_BUF_BYTES as u64, false, true),
    ];

    let mut gfx_pso = make_gfx_pso(
        402,
        vs_spv,
        ps_spv,
        merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
    );
    gfx_pso.sample_count = 4;
    gfx_pso.vs_inputs = vec![("POSITION".to_owned(), 0, 0)];
    gfx_pso.input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: 400,
            cs_spirv: setup_spv,
            bindings: convert_bindings(&setup_b),
        },
        D3d12ExecComputePsoSpec {
            id: 401,
            cs_spirv: accum_spv,
            bindings: convert_bindings(&accum_b),
        },
    ];

    let s_u0 = find_binding(&setup_b, DxbcBindingKind::StructuredUav, 0);
    let s_u1 = find_binding(&setup_b, DxbcBindingKind::StructuredUav, 1);
    let a_u0 = find_binding(&accum_b, DxbcBindingKind::StructuredUav, 0);
    let p_t0 = find_binding(&ps_b, DxbcBindingKind::StructuredSrv, 0);

    let mut cmds = vec![
        fill_zero_cmd(id_stats, 64),
        fill_zero_cmd(id_disp_cnt, 64),
        fill_zero_cmd(id_draw_cnt, 64),
        D3d12ExecCommand::FillBuffer {
            dst_id: id_rb_ts,
            dst_offset: 0,
            num_bytes: TS_BUF_BYTES as u64,
            pattern: [SENTINEL; 4].to_vec(),
        },
    ];
    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        });
    }
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 400,
        bindings: vec![
            uav_buf_slot(s_u0, id_disp_cnt, 64, SHADER_STAGE_COMPUTE_BIT),
            uav_buf_slot(s_u1, id_draw_cnt, 64, SHADER_STAGE_COMPUTE_BIT),
        ],
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::DispatchIndirectCounted {
        pso_id: 401,
        bindings: vec![uav_buf_slot(a_u0, id_stats, 64, SHADER_STAGE_COMPUTE_BIT)],
        arg_buf_id: id_disp_args,
        arg_offset: 16,
        count_buf_id: Some(id_disp_cnt),
        count_offset: 16,
        max_count: 4,
        stride: 32,
    });
    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 1,
        });
    }
    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: id_msaa,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(id_msaa, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(id_vb, 0, 8)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((id_ib, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: 402,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: p_t0,
                kind: 2,
                stages: SHADER_STAGE_FRAGMENT_BIT | SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: id_stats,
                    offset: 0,
                    size: 64,
                },
            }],
            arg_buf_id: id_draw_args,
            arg_offset: 16,
            count_buf_id: Some(id_draw_cnt),
            count_offset: 16,
            max_count: 4,
            stride: 32,
        },
    ]);
    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 2,
        });
    }
    cmds.extend([
        D3d12ExecCommand::ResolveSubresource {
            dst_id: id_resolved,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: id_msaa,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [RT_W, RT_H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: id_rb_img,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: RT_W,
            height: RT_H,
            src_tex_id: id_resolved,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);
    if ts_bits > 0 {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 3,
        });
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            start_index: 0,
            num_queries: 4,
            dst_res_id: id_rb_ts,
            aligned_dst_offset: TS_OFF,
        });
    }

    let _ = SHADER_STAGE_VERTEX_BIT;
    let res = env
        .exec
        .execute_batch(
            &resources,
            &[
                (id_disp_args, disp_args_bytes.as_slice()),
                (id_vb, vb_bytes.as_slice()),
                (id_ib, ib_bytes.as_slice()),
                (id_draw_args, draw_args_bytes.as_slice()),
            ],
            &[
                (id_stats, 64),
                (id_rb_img, RB_IMG_BYTES),
                (id_rb_ts, TS_BUF_BYTES),
            ],
            &[gfx_pso],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute entry450 combined multi-feature batch");

    let stats_w = read_u32_vec(find_rb(&res.readback_buffers, id_stats));
    assert_eq!(
        (stats_w[0], stats_w[1]),
        (3, 4),
        "DispatchIndirectCounted mismatch: got={:?}",
        &stats_w[..2]
    );

    let img = find_rb(&res.readback_buffers, id_rb_img);
    let px = |x: u32, y: u32| -> [u8; 4] {
        let off = (y * ROW_PITCH + x * 4) as usize;
        [img[off], img[off + 1], img[off + 2], img[off + 3]]
    };
    // Left half (quad 0): 4x MSAA resolve of 2 red + 2 blue samples -> ~(128, 0, 128, 255)
    let left_p = px(4, 8);
    assert!(
        left_p[0].abs_diff(128) <= 2
            && left_p[1] <= 2
            && left_p[2].abs_diff(128) <= 2
            && left_p[3] == 255,
        "4x MSAA resolved quad 0 mismatch: got={left_p:?} (expected ~[128,0,128,255])"
    );
    // Top-right (quad 1): solid green
    let tr_p = px(12, 4);
    assert_eq!(tr_p, [0, 255, 0, 255], "quad 1 mismatch: got={tr_p:?}");
    // Bottom-right (quad 2 must NOT have executed): cleared black
    let br_p = px(12, 12);
    assert_eq!(
        br_p,
        [0, 0, 0, 255],
        "quad 2 should be culled by count=2: got={br_p:?}"
    );

    if ts_bits > 0 {
        let ts_rb = find_rb(&res.readback_buffers, id_rb_ts);
        assert!(
            ts_rb[..TS_OFF as usize].iter().all(|&b| b == SENTINEL),
            "timestamp buffer prefix overwritten"
        );
        assert!(
            ts_rb[(TS_OFF as usize + 32)..]
                .iter()
                .all(|&b| b == SENTINEL),
            "timestamp buffer suffix overwritten"
        );
        let read_u64 = |off: usize| u64::from_le_bytes(ts_rb[off..off + 8].try_into().unwrap());
        let t = [
            read_u64(TS_OFF as usize),
            read_u64(TS_OFF as usize + 8),
            read_u64(TS_OFF as usize + 16),
            read_u64(TS_OFF as usize + 24),
        ];
        assert!(
            t[1] >= t[0] && t[2] >= t[1] && t[3] >= t[2] && t[3] > t[0],
            "timestamps not monotonic/nonzero: {t:?}"
        );
        let elapsed_ms = ticks_to_ms(t[0], t[3], ts_freq, ts_bits);
        assert!(
            elapsed_ms.is_finite() && elapsed_ms > 0.0,
            "invalid elapsed ms={elapsed_ms}"
        );
        eprintln!(
            "[entry450::combined_stress] PASS adapter={} stats={:?} left={left_p:?} tr={tr_p:?} br={br_p:?} ts={t:?} elapsed={elapsed_ms:.6}ms",
            env.info.device_name,
            &stats_w[..2]
        );
    } else {
        eprintln!(
            "[entry450::combined_stress] PASS adapter={} stats={:?} left={left_p:?} tr={tr_p:?} br={br_p:?} ts=unsupported",
            env.info.device_name,
            &stats_w[..2]
        );
    }
}
