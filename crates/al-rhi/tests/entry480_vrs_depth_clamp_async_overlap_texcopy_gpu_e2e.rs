//! Entry #480: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Variable Rate Shading (Tier 1 `SetShadingRate` 1x1 vs 2x2 vs 4x4 plus Tier 2 shading rate
//!    image attachment with `OVERRIDE` and `MAX` combiners where supported), using a PS UAV
//!    atomic fragment invocation counter to prove coarse rates reduce fragment work while
//!    still coloring every covered pixel.
//! 2. `DepthClipEnable = TRUE` (clip `z > 1.0` and `z < 0.0`) vs `DepthClipEnable = FALSE`
//!    (clamp into `[MinDepth, MaxDepth]`), dynamic `DepthBias` / `SlopeScaledDepthBias`, and
//!    viewport depth sub-range (`min_depth = 0.25`, `max_depth = 0.75`) exact readback.
//! 3. 32-step async chain across Copy, Compute, and Direct queues linked by Vulkan timeline
//!    semaphores with zero intermediate CPU waits, verifying exact final buffer and texture
//!    SHA-256 readback hashes.
//! 4. `CopyTextureRegion` edge cases: 3D texture sub-box copy, `Texture2DArray` non-zero mip
//!    and non-zero slice sub-box copy (plus cross-mip slice copy), BC1/BC3/BC7 block-aligned
//!    sub-rect upload + shader sampling + raw block readback, and depth-stencil aspect-isolated
//!    depth copy/readback paired with stencil verification.

use al_core::sha256;
use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

// DXGI formats
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R8_UINT: u32 = 62;
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;

// Vulkan format constant for R8_UINT FSR attachment query
const VK_FORMAT_R8_UINT: u32 = 13;

// D3D12 resource dimensions
const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
const D3D12_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;

// D3D12 pipeline / depth / stencil / blend / sampler constants
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_EQUAL: u32 = 3;
const D3D12_CMP_LESS_EQUAL: u32 = 4;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_ADDR_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

// Vulkan shader stage bits
const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "al_entry480_{label}_{}_{}",
        std::process::id(),
        nanos
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_fsr: bool,
    supports_fsr_att: bool,
    supports_fsr_att_r8u: bool,
    supports_fsr_non_trivial: bool,
    fsr_max_size: [u32; 2],
    fsr_att_min_texel: [u32; 2],
    fsr_att_max_texel: [u32; 2],
    supports_depth_clamp: bool,
    supports_depth_clip_enable: bool,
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
            eprintln!("[entry480::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_fsr = vk_dev.supports_fragment_shading_rate();
    let supports_fsr_att = vk_dev.supports_fragment_shading_rate_attachment();
    let supports_fsr_att_r8u = vk_dev.supports_fsr_attachment_format(VK_FORMAT_R8_UINT);
    let supports_fsr_non_trivial = vk_dev.supports_fragment_shading_rate_non_trivial_combiners();
    let fsr_max_size = info.fragment_shading_rate_max_size;
    let (fsr_att_min_texel, fsr_att_max_texel, _aspect) =
        vk_dev.fragment_shading_rate_attachment_texel_size_limits();
    let supports_depth_clamp = vk_dev.supports_depth_clamp();
    let supports_depth_clip_enable = vk_dev.supports_depth_clip_enable();
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry480::{label}] adapter={} vendor=0x{:x} fsr={supports_fsr} max={fsr_max_size:?} \
         fsr_att={supports_fsr_att} r8u={supports_fsr_att_r8u} non_trivial={supports_fsr_non_trivial} \
         texel=[{fsr_att_min_texel:?}..{fsr_att_max_texel:?}] dclamp={supports_depth_clamp} dclip={supports_depth_clip_enable}",
        info.device_name, info.vendor_id,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_fsr,
        supports_fsr_att,
        supports_fsr_att_r8u,
        supports_fsr_non_trivial,
        fsr_max_size,
        fsr_att_min_texel,
        fsr_att_max_texel,
        supports_depth_clamp,
        supports_depth_clip_enable,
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

fn find_binding(bindings: &[DxbcSpirvBinding], kind: DxbcBindingKind, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind:?} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn compile_hlsl_stage(
    label: &str,
    source: &str,
    entry_point: &str,
    target: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| {
        panic!("[{label}] compile_hlsl_to_spirv({target}::{entry_point}) failed: {e}")
    });
    let raw_words = compiled.spirv.words;
    validate_spirv(&raw_words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv({target}) failed: {e}"));
    let (mut opt_words, _) = optimize_spirv_with_stats(raw_words)
        .unwrap_or_else(|e| panic!("[{label}] opt failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv({target}) failed: {e}"));
    let mut out_bindings = compiled.bindings;
    if binding_shift != 0 {
        shift_spirv_bindings(&mut opt_words, binding_shift);
        for b in &mut out_bindings {
            b.spirv_binding = b.spirv_binding.saturating_add(binding_shift);
        }
        validate_spirv(&opt_words)
            .unwrap_or_else(|e| panic!("[{label}] shifted validate_spirv({target}) failed: {e}"));
    }
    (opt_words, out_bindings)
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    val.div_ceil(align) * align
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

fn tex_2d_spec(
    id: u64,
    width: u32,
    height: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn tex_2d_array_spec(
    id: u64,
    width: u32,
    height: u32,
    layers: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width,
            height,
            depth_or_array_size: layers,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn tex_3d_spec(
    id: u64,
    width: u32,
    height: u32,
    depth: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            width,
            height,
            depth_or_array_size: depth,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn rt_full(id: u64) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget::mip(id, 0)
}

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_CMP_ALWAYS,
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rt_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_arr = [0u32; 8];
    rtv_arr[0] = rt_format;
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
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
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
        num_rts: u32::from(rt_format != 0),
        rtv_formats: rtv_arr,
        dsv_format,
    }
}

fn cb_slot(binding: u32, resource_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 0,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn srv_buf_slot(binding: u32, resource_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 2,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn uav_buf_slot(binding: u32, resource_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 4,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn tex_srv_2d_slot(binding: u32, resource_id: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::texture_srv_2d(resource_id, 0, 1),
    }
}

fn point_sampler_slot(binding: u32, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_ADDR_CLAMP,
            address_v: D3D12_ADDR_CLAMP,
            address_w: D3D12_ADDR_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
        },
    }
}

fn readback_bytes(res: &al_rhi::d3d12_vk_exec::D3d12ExecBatchResult, id: u64) -> &[u8] {
    res.readback_buffers
        .iter()
        .find(|(bid, _)| *bid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
        .as_slice()
}

fn read_u32_le(bytes: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn pack_rgb565(r5: u16, g6: u16, b5: u16) -> u16 {
    ((r5 & 0x1F) << 11) | ((g6 & 0x3F) << 5) | (b5 & 0x1F)
}

fn write_bits_le(buf: &mut [u8], bit_offset: usize, num_bits: usize, value: u32) {
    for i in 0..num_bits {
        if ((value >> i) & 1) != 0 {
            let pos = bit_offset + i;
            buf[pos / 8] |= 1 << (pos % 8);
        }
    }
}

fn encode_bc1_solid(r5: u16, g6: u16, b5: u16) -> [u8; 8] {
    let c0 = pack_rgb565(r5, g6, b5);
    assert!(c0 > 0);
    let mut block = [0u8; 8];
    block[0..2].copy_from_slice(&c0.to_le_bytes());
    block[2..4].copy_from_slice(&0u16.to_le_bytes());
    block
}

fn encode_bc3_solid(r5: u16, g6: u16, b5: u16, a0: u8) -> [u8; 16] {
    let mut block = [0u8; 16];
    block[0] = a0;
    block[1] = 0;
    let bc1 = encode_bc1_solid(r5, g6, b5);
    block[8..16].copy_from_slice(&bc1);
    block
}

fn encode_bc7_mode6_solid(r: u8, g: u8, b: u8, a: u8) -> [u8; 16] {
    let p_bit = r & 1;
    assert_eq!(g & 1, p_bit);
    assert_eq!(b & 1, p_bit);
    assert_eq!(a & 1, p_bit);
    let mut block = [0u8; 16];
    write_bits_le(&mut block, 0, 7, 0b100_0000);
    write_bits_le(&mut block, 7, 7, u32::from(r >> 1));
    write_bits_le(&mut block, 14, 7, u32::from(r >> 1));
    write_bits_le(&mut block, 21, 7, u32::from(g >> 1));
    write_bits_le(&mut block, 28, 7, u32::from(g >> 1));
    write_bits_le(&mut block, 35, 7, u32::from(b >> 1));
    write_bits_le(&mut block, 42, 7, u32::from(b >> 1));
    write_bits_le(&mut block, 49, 7, u32::from(a >> 1));
    write_bits_le(&mut block, 56, 7, u32::from(a >> 1));
    write_bits_le(&mut block, 63, 1, u32::from(p_bit));
    write_bits_le(&mut block, 64, 1, u32::from(p_bit));
    block
}

fn choose_sri_texel_size(
    render_w: u32,
    render_h: u32,
    min_tx: [u32; 2],
    max_tx: [u32; 2],
) -> [u32; 2] {
    let tx = 16u32
        .clamp(min_tx[0].max(1), max_tx[0].max(min_tx[0].max(1)))
        .next_power_of_two();
    let ty = 16u32
        .clamp(min_tx[1].max(1), max_tx[1].max(min_tx[1].max(1)))
        .next_power_of_two();
    let _ = (render_w, render_h);
    [tx, ty]
}

fn clear_rtv_cmd(resource_id: u64, color: [f32; 4]) -> D3d12ExecCommand {
    D3d12ExecCommand::ClearRtv {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color,
        rects: Vec::new(),
    }
}

fn clear_dsv_cmd(resource_id: u64, clear_flags: u8, depth: f32, stencil: u8) -> D3d12ExecCommand {
    D3d12ExecCommand::ClearDsv {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        clear_flags,
        depth,
        stencil,
        rects: Vec::new(),
    }
}

fn count_green_pixels(rgba: &[u8], pitch: usize, width: u32, height: u32) -> usize {
    let mut green = 0usize;
    for y in 0..height as usize {
        for x in 0..width as usize {
            let off = y * pitch + x * 4;
            let r = rgba[off];
            let g = rgba[off + 1];
            let b = rgba[off + 2];
            if g > 180 && r < 100 && b < 120 {
                green += 1;
            }
        }
    }
    green
}

// =============================================================================
// Test 1: Variable Rate Shading Tier 1 (1x1/2x2/4x4) + Tier 2 SRI & Combiners
// =============================================================================

#[test]
fn entry480_vrs_tier1_and_tier2_shading_rate_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("vrs_t1_t2") else {
        return;
    };
    const W: u32 = 128;
    const H: u32 = 128;
    const TOTAL_PX: u32 = W * H;
    let pitch = align_up_u32(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_bytes = u64::from(pitch) * u64::from(H);

    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };
    return float4(pos[vid], 0.5, 1.0);
}
"#;
    let ps_hlsl = r#"
RWStructuredBuffer<uint> uCount : register(u0);
float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint old;
    InterlockedAdd(uCount[0], 1, old);
    return float4(0.2, 0.9, 0.3, 1.0);
}
"#;
    let (vs_spv, vs_b) = compile_hlsl_stage("e480_vrs_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e480_vrs_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_u0 = find_binding(&ps_b, DxbcBindingKind::StructuredUav, 0);
    let pso_bindings = merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]);

    const PSO_VRS: u64 = 48001;
    let pso = base_gfx_pso(
        pso_bindings_id(PSO_VRS),
        vs_spv,
        ps_spv,
        pso_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let run_vrs_pass = |exec: &mut D3d12VkExecutor,
                        base_id: u64,
                        rate_w: u32,
                        rate_h: u32,
                        combiners: [u32; 2],
                        sri_id: Option<u64>,
                        sri_spec: Option<(D3d12ExecResourceSpec, u64, u32, u32, u32, Vec<u8>)>|
     -> (u32, usize) {
        let rt_id = base_id;
        let cnt_id = base_id + 1;
        let cnt_rb = base_id + 2;
        let rt_rb = base_id + 3;
        let zero_cnt = 0u32.to_le_bytes().to_vec();

        let mut resources = vec![
            tex_2d_spec(rt_id, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            buf_spec(cnt_id, 256, true, false),
            buf_spec(cnt_rb, 256, false, true),
            buf_spec(rt_rb, rt_rb_bytes, false, true),
        ];
        let mut uploads: Vec<(u64, Vec<u8>)> = vec![(cnt_id, zero_cnt)];
        let mut cmds: Vec<D3d12ExecCommand> = Vec::new();
        if let Some((spec, up_id, sw, sh, spitch, sbytes)) = sri_spec {
            let sid = spec.id;
            resources.push(spec);
            resources.push(buf_spec(up_id, sbytes.len() as u64, true, false));
            uploads.push((up_id, sbytes));
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: sid,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: up_id,
                src_offset: 0,
                row_pitch: spitch,
                width: sw,
                height: sh,
                depth: 1,
            });
        }
        cmds.push(clear_rtv_cmd(rt_id, [0.0, 0.0, 0.0, 1.0]));
        cmds.push(D3d12ExecCommand::SetShadingRateImage(sri_id));
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(rt_id)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0, 0, W as i32, H as i32,
        ]]));
        cmds.push(D3d12ExecCommand::SetShadingRate {
            width: rate_w,
            height: rate_h,
            combiners,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_VRS,
            bindings: vec![uav_buf_slot(ps_u0, cnt_id, 256, SHADER_STAGE_FRAGMENT_BIT)],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::SetShadingRateImage(None));
        cmds.push(D3d12ExecCommand::SetShadingRate {
            width: 1,
            height: 1,
            combiners: [0, 0],
        });
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: cnt_rb,
            dst_offset: 0,
            src_id: cnt_id,
            src_offset: 0,
            num_bytes: 16,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rt_rb,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        });
        let upload_refs: Vec<(u64, &[u8])> =
            uploads.iter().map(|(id, v)| (*id, v.as_slice())).collect();
        let res = exec
            .execute_batch(
                &resources,
                &upload_refs,
                &[(cnt_rb, 16), (rt_rb, rt_rb_bytes as usize)],
                std::slice::from_ref(&pso),
                &[],
                &cmds,
                None,
            )
            .expect("VRS pass execute_batch");
        let count = read_u32_le(readback_bytes(&res, cnt_rb), 0);
        let green = count_green_pixels(readback_bytes(&res, rt_rb), pitch as usize, W, H);
        (count, green)
    };

    // Baseline 1x1
    let (cnt_1x1, green_1x1) = run_vrs_pass(&mut env.exec, 48100, 1, 1, [0, 0], None, None);
    assert_eq!(
        green_1x1, TOTAL_PX as usize,
        "1x1 pass must color all {TOTAL_PX} pixels"
    );
    assert_eq!(
        cnt_1x1, TOTAL_PX,
        "1x1 pass must invoke PS once per pixel ({TOTAL_PX}), got {cnt_1x1}"
    );

    // Tier 1: 2x2 and 4x4
    let (cnt_2x2, green_2x2) = run_vrs_pass(&mut env.exec, 48120, 2, 2, [0, 0], None, None);
    assert_eq!(
        green_2x2, TOTAL_PX as usize,
        "2x2 pass must color all {TOTAL_PX} pixels"
    );
    let (cnt_4x4, green_4x4) = run_vrs_pass(&mut env.exec, 48140, 4, 4, [0, 0], None, None);
    assert_eq!(
        green_4x4, TOTAL_PX as usize,
        "4x4 pass must color all {TOTAL_PX} pixels"
    );

    if env.supports_fsr && env.fsr_max_size[0] >= 2 && env.fsr_max_size[1] >= 2 {
        assert!(
            cnt_2x2 < cnt_1x1 && cnt_2x2 <= (cnt_1x1 * 6) / 10 && cnt_2x2 >= TOTAL_PX / 8,
            "Tier 1 2x2 VRS must measurably cut PS invocations: 1x1={cnt_1x1}, 2x2={cnt_2x2}"
        );
        if env.fsr_max_size[0] >= 4 && env.fsr_max_size[1] >= 4 {
            assert!(
                cnt_4x4 < cnt_2x2 && cnt_4x4 <= cnt_1x1 / 6 && cnt_4x4 >= TOTAL_PX / 32,
                "Tier 1 4x4 VRS must cut PS invocations below 2x2: 1x1={cnt_1x1}, 2x2={cnt_2x2}, 4x4={cnt_4x4}"
            );
        }
    } else {
        assert_eq!(
            cnt_2x2, TOTAL_PX,
            "graceful fallback when FSR unsupported must still shade all pixels"
        );
        assert_eq!(
            cnt_4x4, TOTAL_PX,
            "graceful fallback when FSR unsupported must still shade all pixels"
        );
    }

    // Tier 2: Shading Rate Image attachment + combiners (OVERRIDE and MAX)
    let mut tier2_note = String::from("unsupported");
    if env.supports_fsr && env.supports_fsr_att && env.supports_fsr_att_r8u {
        let [tx, ty] = choose_sri_texel_size(W, H, env.fsr_att_min_texel, env.fsr_att_max_texel);
        let sw = W.div_ceil(tx);
        let sh = H.div_ceil(ty);
        let spitch = align_up_u32(sw, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let coarse_byte: u8 = if env.fsr_max_size[0] >= 4 && env.fsr_max_size[1] >= 4 {
            0x0A // 4x4
        } else {
            0x05 // 2x2
        };
        let mut sri_bytes = vec![0u8; (spitch * sh) as usize];
        for y in 0..sh {
            for x in 0..sw {
                let off = (y * spitch + x) as usize;
                // Left half 1x1 (0x00), right half coarse (0x0A or 0x05).
                sri_bytes[off] = if x < sw / 2 { 0x00 } else { coarse_byte };
            }
        }
        let sri_id = 48165u64;
        let sri_up = 48166u64;
        let sri_spec_override = (
            tex_2d_spec(sri_id, sw, sh, 1, DXGI_FORMAT_R8_UINT, false, false),
            sri_up,
            sw,
            sh,
            spitch,
            sri_bytes.clone(),
        );
        // Combiner [PASSTHROUGH, OVERRIDE]: base 1x1, attachment picks 1x1 left + coarse right.
        let (cnt_override, green_override) = run_vrs_pass(
            &mut env.exec,
            48160,
            1,
            1,
            [0, 1],
            Some(sri_id),
            Some(sri_spec_override),
        );
        assert_eq!(
            green_override, TOTAL_PX as usize,
            "Tier 2 OVERRIDE must color all pixels"
        );
        assert!(
            cnt_override < cnt_1x1 && cnt_override > cnt_4x4,
            "Tier 2 OVERRIDE must sit between 4x4 and 1x1: 1x1={cnt_1x1}, override={cnt_override}, 4x4={cnt_4x4}"
        );

        let mut max_note = String::from("n/a");
        if env.supports_fsr_non_trivial {
            let sri_id2 = 48185u64;
            let sri_up2 = 48186u64;
            let sri_spec_max = (
                tex_2d_spec(sri_id2, sw, sh, 1, DXGI_FORMAT_R8_UINT, false, false),
                sri_up2,
                sw,
                sh,
                spitch,
                sri_bytes,
            );
            // Combiner [PASSTHROUGH, MAX]: base 2x2, attachment 1x1 left -> 2x2, 4x4 right -> 4x4.
            let (cnt_max, green_max) = run_vrs_pass(
                &mut env.exec,
                48180,
                2,
                2,
                [0, 3],
                Some(sri_id2),
                Some(sri_spec_max),
            );
            assert_eq!(
                green_max, TOTAL_PX as usize,
                "Tier 2 MAX must color all pixels"
            );
            assert!(
                cnt_max < cnt_2x2 && cnt_max > cnt_4x4,
                "Tier 2 MAX(2x2, [1x1|4x4]) must sit between 4x4 and 2x2: 2x2={cnt_2x2}, max={cnt_max}, 4x4={cnt_4x4}"
            );
            max_note = format!("{cnt_max}");
        }
        tier2_note =
            format!("texel={tx}x{ty} sri={sw}x{sh} override={cnt_override} max={max_note}");
    }

    eprintln!(
        "[entry480::vrs_t1_t2] PASS adapter={} fsr={} 1x1={cnt_1x1} 2x2={cnt_2x2} 4x4={cnt_4x4} tier2=({tier2_note})",
        env.info.device_name, env.supports_fsr,
    );
}

#[inline]
const fn pso_bindings_id(id: u64) -> u64 {
    id
}

// =============================================================================
// Test 2: DepthClipEnable vs Clamp, DepthBias / SlopeScaledDepthBias, Sub-Range
// =============================================================================

#[test]
fn entry480_depth_clip_clamp_bias_viewport_subrange_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("depth_clip_bias_vp") else {
        return;
    };
    const W: u32 = 64;
    const H: u32 = 64;
    let color_pitch = align_up_u32(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let depth_pitch = align_up_u32(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let color_bytes = u64::from(color_pitch) * u64::from(H);
    let depth_bytes = u64::from(depth_pitch) * u64::from(H);

    // Quad vertices driven by cbuffer: color + (z_left, z_right, _, _)
    let vs_hlsl = r#"
cbuffer DrawCB : register(b0) {
    float4 uColor;
    float4 uDepths;
};
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 corners[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    float2 p = corners[vid];
    float z = lerp(uDepths.x, uDepths.y, p.x * 0.5 + 0.5);
    return float4(p, z, 1.0);
}
"#;
    let ps_hlsl = r#"
cbuffer DrawCB : register(b0) {
    float4 uColor;
    float4 uDepths;
};
float4 main() : SV_Target0 {
    return uColor;
}
"#;
    let (vs_spv, vs_b) = compile_hlsl_stage("e480_depth_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e480_depth_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let vs_b0 = find_binding(&vs_b, DxbcBindingKind::ConstantBuffer, 0);
    let ps_b0 = find_binding(&ps_b, DxbcBindingKind::ConstantBuffer, 0);
    let bindings = merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]);

    const PSO_CLIP_LE: u64 = 48201;
    const PSO_CLAMP_LE: u64 = 48202;
    const PSO_LESS_NOWRITE: u64 = 48203;

    let mut pso_clip = base_gfx_pso(
        PSO_CLIP_LE,
        vs_spv.clone(),
        ps_spv.clone(),
        bindings.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_clip.depth_enable = true;
    pso_clip.depth_write = true;
    pso_clip.depth_func = D3D12_CMP_LESS_EQUAL;
    pso_clip.depth_clamp_enable = false;

    let mut pso_clamp = pso_clip.clone();
    pso_clamp.id = PSO_CLAMP_LE;
    pso_clamp.depth_clamp_enable = true;

    let mut pso_less = pso_clip.clone();
    pso_less.id = PSO_LESS_NOWRITE;
    pso_less.depth_write = false;
    pso_less.depth_func = D3D12_CMP_LESS;

    let pack_cb = |color: [f32; 4], z_left: f32, z_right: f32| -> Vec<u8> {
        let mut out = vec![0u8; 256];
        let vals = [
            color[0], color[1], color[2], color[3], z_left, z_right, 0.0, 0.0,
        ];
        for (i, v) in vals.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    };

    let sample_rgba = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let off = y as usize * color_pitch as usize + x as usize * 4;
        [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
    };
    let sample_depth = |buf: &[u8], x: u32, y: u32| -> f32 {
        let off = y as usize * depth_pitch as usize + x as usize * 4;
        f32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    };

    let draw_cb_slots = |cb_id: u64| -> Vec<D3d12ExecBoundSlot> {
        vec![
            cb_slot(vs_b0, cb_id, 256, SHADER_STAGE_VERTEX_BIT),
            cb_slot(ps_b0, cb_id, 256, SHADER_STAGE_FRAGMENT_BIT),
        ]
    };

    // Part A: DepthClipEnable=TRUE clips z=1.5 / z=-0.5; DepthClipEnable=FALSE clamps into [0, 1].
    let run_clip_case = |exec: &mut D3d12VkExecutor,
                         base_id: u64,
                         pso_id: u64,
                         clear_d: f32,
                         z_val: f32,
                         col: [f32; 4]|
     -> ([u8; 4], f32) {
        let rt_id = base_id;
        let dsv_id = base_id + 1;
        let cb_id = base_id + 2;
        let rb_col = base_id + 3;
        let rb_dep = base_id + 4;
        let cb_bytes = pack_cb(col, z_val, z_val);
        let res = exec
            .execute_batch(
                &[
                    tex_2d_spec(rt_id, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
                    tex_2d_spec(dsv_id, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
                    buf_spec(cb_id, 256, true, false),
                    buf_spec(rb_col, color_bytes, false, true),
                    buf_spec(rb_dep, depth_bytes, false, true),
                ],
                &[(cb_id, &cb_bytes)],
                &[
                    (rb_col, color_bytes as usize),
                    (rb_dep, depth_bytes as usize),
                ],
                &[pso_clip.clone(), pso_clamp.clone(), pso_less.clone()],
                &[],
                &[
                    clear_rtv_cmd(rt_id, [0.0, 0.0, 1.0, 1.0]),
                    clear_dsv_cmd(dsv_id, 1, clear_d, 0),
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(rt_id)],
                        dsv: Some(rt_full(dsv_id)),
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
                    D3d12ExecCommand::SetDepthBias {
                        constant_factor: 0.0,
                        clamp: 0.0,
                        slope_factor: 0.0,
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id,
                        bindings: draw_cb_slots(cb_id),
                        vertex_count: 6,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_col,
                        dst_offset: 0,
                        row_pitch: color_pitch,
                        width: W,
                        height: H,
                        src_tex_id: rt_id,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_dep,
                        dst_offset: 0,
                        row_pitch: depth_pitch,
                        width: W,
                        height: H,
                        src_tex_id: dsv_id,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .expect("depth clip/clamp batch");
        (
            sample_rgba(readback_bytes(&res, rb_col), W / 2, H / 2),
            sample_depth(readback_bytes(&res, rb_dep), W / 2, H / 2),
        )
    };

    let (far_clip_c, far_clip_d) = run_clip_case(
        &mut env.exec,
        48210,
        PSO_CLIP_LE,
        1.0,
        1.5,
        [1.0, 0.0, 0.0, 1.0],
    );
    assert_eq!(
        far_clip_c,
        [0, 0, 255, 255],
        "z=1.5 with DepthClipEnable=TRUE must clip"
    );
    assert!(
        (far_clip_d - 1.0).abs() < 1e-5,
        "clipped far depth stays 1.0, got {far_clip_d}"
    );

    let (near_clip_c, near_clip_d) = run_clip_case(
        &mut env.exec,
        48220,
        PSO_CLIP_LE,
        0.5,
        -0.5,
        [0.0, 1.0, 0.0, 1.0],
    );
    assert_eq!(
        near_clip_c,
        [0, 0, 255, 255],
        "z=-0.5 with DepthClipEnable=TRUE must clip"
    );
    assert!(
        (near_clip_d - 0.5).abs() < 1e-5,
        "clipped near depth stays 0.5, got {near_clip_d}"
    );

    if env.supports_depth_clamp && env.supports_depth_clip_enable {
        let (far_clamp_c, far_clamp_d) = run_clip_case(
            &mut env.exec,
            48230,
            PSO_CLAMP_LE,
            1.0,
            1.5,
            [1.0, 0.0, 0.0, 1.0],
        );
        assert_eq!(
            far_clamp_c,
            [255, 0, 0, 255],
            "z=1.5 with DepthClipEnable=FALSE must clamp & draw red"
        );
        assert!(
            (far_clamp_d - 1.0).abs() < 1e-5,
            "clamped far depth must be 1.0, got {far_clamp_d}"
        );

        let (near_clamp_c, near_clamp_d) = run_clip_case(
            &mut env.exec,
            48240,
            PSO_CLAMP_LE,
            0.5,
            -0.5,
            [0.0, 1.0, 0.0, 1.0],
        );
        assert_eq!(
            near_clamp_c,
            [0, 255, 0, 255],
            "z=-0.5 with DepthClipEnable=FALSE must clamp & draw green"
        );
        assert!(
            near_clamp_d.abs() < 1e-5,
            "clamped near depth must be 0.0, got {near_clamp_d}"
        );
    }

    // Part B: Dynamic DepthBias (constant) and SlopeScaledDepthBias
    {
        let rt_id = 48250u64;
        let dsv_id = 48251u64;
        let cb_white = 48252u64;
        let cb_red = 48253u64;
        let cb_slope_base = 48254u64;
        let cb_slope_over = 48255u64;
        let rb_col = 48256u64;
        let white_bytes = pack_cb([1.0, 1.0, 1.0, 1.0], 0.5, 0.5);
        let red_bytes = pack_cb([1.0, 0.0, 0.0, 1.0], 0.5, 0.5);
        let slope_base_bytes = pack_cb([0.0, 0.0, 1.0, 1.0], 0.2, 0.8);
        let slope_over_bytes = pack_cb([0.0, 1.0, 0.0, 1.0], 0.2, 0.8);
        let res = env
            .exec
            .execute_batch(
                &[
                    tex_2d_spec(rt_id, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
                    tex_2d_spec(dsv_id, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
                    buf_spec(cb_white, 256, true, false),
                    buf_spec(cb_red, 256, true, false),
                    buf_spec(cb_slope_base, 256, true, false),
                    buf_spec(cb_slope_over, 256, true, false),
                    buf_spec(rb_col, color_bytes, false, true),
                ],
                &[
                    (cb_white, &white_bytes),
                    (cb_red, &red_bytes),
                    (cb_slope_base, &slope_base_bytes),
                    (cb_slope_over, &slope_over_bytes),
                ],
                &[(rb_col, color_bytes as usize)],
                &[pso_clip.clone(), pso_less.clone()],
                &[],
                &[
                    clear_rtv_cmd(rt_id, [0.0, 0.0, 0.0, 1.0]),
                    clear_dsv_cmd(dsv_id, 1, 1.0, 0),
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(rt_id)],
                        dsv: Some(rt_full(dsv_id)),
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
                    // Left half (x 0..32): flat z=0.5 reference, then coplanar unbiased (must fail LESS),
                    // then coplanar biased with -10000 (must pass LESS in top-left quadrant only).
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 32, H as i32]]),
                    D3d12ExecCommand::SetDepthBias {
                        constant_factor: 0.0,
                        clamp: 0.0,
                        slope_factor: 0.0,
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: PSO_CLIP_LE,
                        bindings: draw_cb_slots(cb_white),
                        vertex_count: 6,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: PSO_LESS_NOWRITE,
                        bindings: draw_cb_slots(cb_red),
                        vertex_count: 6,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 32, 32]]),
                    D3d12ExecCommand::SetDepthBias {
                        constant_factor: -10000.0,
                        clamp: 0.0,
                        slope_factor: 0.0,
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: PSO_LESS_NOWRITE,
                        bindings: draw_cb_slots(cb_red),
                        vertex_count: 6,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    // Right half (x 32..64): sloped quad base (blue), then unbiased LESS (fails),
                    // then slope_factor = -4.0 in top-right (passes green), slope_factor = +4.0
                    // in bottom-right (fails, stays blue).
                    D3d12ExecCommand::SetScissors(vec![[32, 0, W as i32, H as i32]]),
                    D3d12ExecCommand::SetDepthBias {
                        constant_factor: 0.0,
                        clamp: 0.0,
                        slope_factor: 0.0,
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: PSO_CLIP_LE,
                        bindings: draw_cb_slots(cb_slope_base),
                        vertex_count: 6,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::SetScissors(vec![[32, 0, W as i32, 32]]),
                    D3d12ExecCommand::SetDepthBias {
                        constant_factor: 0.0,
                        clamp: 0.0,
                        slope_factor: -4.0,
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: PSO_LESS_NOWRITE,
                        bindings: draw_cb_slots(cb_slope_over),
                        vertex_count: 6,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::SetScissors(vec![[32, 32, W as i32, H as i32]]),
                    D3d12ExecCommand::SetDepthBias {
                        constant_factor: 0.0,
                        clamp: 0.0,
                        slope_factor: 4.0,
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: PSO_LESS_NOWRITE,
                        bindings: draw_cb_slots(cb_slope_over),
                        vertex_count: 6,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_col,
                        dst_offset: 0,
                        row_pitch: color_pitch,
                        width: W,
                        height: H,
                        src_tex_id: rt_id,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .expect("depth bias batch");
        let px = readback_bytes(&res, rb_col);
        assert_eq!(
            sample_rgba(px, 16, 16),
            [255, 0, 0, 255],
            "negative constant DepthBias must pass LESS"
        );
        assert_eq!(
            sample_rgba(px, 16, 48),
            [255, 255, 255, 255],
            "zero constant DepthBias must fail LESS"
        );
        assert_eq!(
            sample_rgba(px, 48, 16),
            [0, 255, 0, 255],
            "negative slope DepthBias must pass LESS"
        );
        assert_eq!(
            sample_rgba(px, 48, 48),
            [0, 0, 255, 255],
            "positive slope DepthBias must fail LESS"
        );
    }

    // Part C: Viewport sub-range min_depth=0.25, max_depth=0.75 exact depth readback
    {
        let rt_id = 48270u64;
        let dsv_id = 48271u64;
        let cb0 = 48272u64;
        let cb1 = 48273u64;
        let cb2 = 48274u64;
        let cb_far_clamp = 48275u64;
        let cb_near_clamp = 48276u64;
        let rb_dep = 48277u64;
        let b0 = pack_cb([1.0, 0.0, 0.0, 1.0], 0.0, 0.0);
        let b1 = pack_cb([0.0, 1.0, 0.0, 1.0], 0.5, 0.5);
        let b2 = pack_cb([0.0, 0.0, 1.0, 1.0], 1.0, 1.0);
        let b_fc = pack_cb([1.0, 1.0, 0.0, 1.0], 1.5, 1.5);
        let b_nc = pack_cb([0.0, 1.0, 1.0, 1.0], -0.5, -0.5);
        let mut cmds = vec![
            clear_rtv_cmd(rt_id, [0.0, 0.0, 0.0, 1.0]),
            clear_dsv_cmd(dsv_id, 1, 1.0, 0),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(rt_id)],
                dsv: Some(rt_full(dsv_id)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.25, 0.75]]),
            D3d12ExecCommand::SetDepthBias {
                constant_factor: 0.0,
                clamp: 0.0,
                slope_factor: 0.0,
            },
            D3d12ExecCommand::SetScissors(vec![[0, 0, 12, H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLIP_LE,
                bindings: draw_cb_slots(cb0),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetScissors(vec![[12, 0, 24, H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLIP_LE,
                bindings: draw_cb_slots(cb1),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetScissors(vec![[24, 0, 36, H as i32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLIP_LE,
                bindings: draw_cb_slots(cb2),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ];
        if env.supports_depth_clamp && env.supports_depth_clip_enable {
            cmds.push(D3d12ExecCommand::SetScissors(vec![[36, 0, 50, H as i32]]));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLAMP_LE,
                bindings: draw_cb_slots(cb_far_clamp),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            cmds.push(D3d12ExecCommand::SetScissors(vec![[50, 0, 64, H as i32]]));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLAMP_LE,
                bindings: draw_cb_slots(cb_near_clamp),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
        }
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_dep,
            dst_offset: 0,
            row_pitch: depth_pitch,
            width: W,
            height: H,
            src_tex_id: dsv_id,
            src_mip: 0,
            src_array_slice: 0,
        });
        let res = env
            .exec
            .execute_batch(
                &[
                    tex_2d_spec(rt_id, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
                    tex_2d_spec(dsv_id, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
                    buf_spec(cb0, 256, true, false),
                    buf_spec(cb1, 256, true, false),
                    buf_spec(cb2, 256, true, false),
                    buf_spec(cb_far_clamp, 256, true, false),
                    buf_spec(cb_near_clamp, 256, true, false),
                    buf_spec(rb_dep, depth_bytes, false, true),
                ],
                &[
                    (cb0, &b0),
                    (cb1, &b1),
                    (cb2, &b2),
                    (cb_far_clamp, &b_fc),
                    (cb_near_clamp, &b_nc),
                ],
                &[(rb_dep, depth_bytes as usize)],
                &[pso_clip, pso_clamp],
                &[],
                &cmds,
                None,
            )
            .expect("viewport subrange batch");
        let db = readback_bytes(&res, rb_dep);
        let d0 = sample_depth(db, 6, 32);
        let d1 = sample_depth(db, 18, 32);
        let d2 = sample_depth(db, 30, 32);
        assert!(
            (d0 - 0.25).abs() < 1e-5,
            "ndc z=0.0 under [0.25,0.75] expected 0.25, got {d0}"
        );
        assert!(
            (d1 - 0.50).abs() < 1e-5,
            "ndc z=0.5 under [0.25,0.75] expected 0.50, got {d1}"
        );
        assert!(
            (d2 - 0.75).abs() < 1e-5,
            "ndc z=1.0 under [0.25,0.75] expected 0.75, got {d2}"
        );
        if env.supports_depth_clamp && env.supports_depth_clip_enable {
            let dfc = sample_depth(db, 43, 32);
            let dnc = sample_depth(db, 57, 32);
            assert!(
                (dfc - 0.75).abs() < 1e-5,
                "clamped z=1.5 under [0.25,0.75] expected 0.75, got {dfc}"
            );
            assert!(
                (dnc - 0.25).abs() < 1e-5,
                "clamped z=-0.5 under [0.25,0.75] expected 0.25, got {dnc}"
            );
        }
    }

    eprintln!(
        "[entry480::depth_clip_bias_vp] PASS adapter={} dclamp={} dclip={}",
        env.info.device_name, env.supports_depth_clamp, env.supports_depth_clip_enable
    );
}

// =============================================================================
// Test 3: 32-Step Async Copy -> Compute -> Direct Overlap (Zero CPU Waits)
// =============================================================================

#[test]
fn entry480_async_copy_compute_direct_32step_overlap_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("async_32step") else {
        return;
    };
    const STEPS: usize = 32;
    const ELEMS: usize = 64;
    const BUF_BYTES: u64 = (ELEMS * 4) as u64;
    const TEX_W: u32 = 8;
    const TEX_H: u32 = 8;
    let tex_pitch = align_up_u32(TEX_W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let tex_stride = u64::from(tex_pitch) * u64::from(TEX_H);

    let cs_hlsl = r#"
cbuffer StepCB : register(b0) {
    uint4 uStep;
};
StructuredBuffer<uint> gSeed : register(t0);
StructuredBuffer<uint> gPrev : register(t1);
RWStructuredBuffer<uint> gOut : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint x = gSeed[i] ^ gPrev[i];
    uint r = (x << 7) | (x >> 25);
    gOut[i] = r * 0x9E3779B1u + uStep.x;
}
"#;
    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };
    return float4(pos[vid], 0.5, 1.0);
}
"#;
    let ps_hlsl = r#"
cbuffer StepCB : register(b0) {
    uint4 uStep;
};
StructuredBuffer<uint> gData : register(t0);
RWStructuredBuffer<uint> gState : register(u0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint x = min(uint(pos.x), 7u);
    uint y = min(uint(pos.y), 7u);
    uint idx = y * 8u + x;
    uint val = gData[idx];
    uint next_val = val ^ ((uStep.x + 1u) * 0x01010101u);
    gState[idx] = next_val;
    float r = float(next_val & 0xFFu) / 255.0;
    float g = float((next_val >> 8) & 0xFFu) / 255.0;
    float b = float((next_val >> 16) & 0xFFu) / 255.0;
    return float4(r, g, b, 1.0);
}
"#;
    let (cs_spv, cs_b) = compile_hlsl_stage("e480_a32_cs", cs_hlsl, "main", "cs_5_0", 0);
    let (vs_spv, vs_b) = compile_hlsl_stage("e480_a32_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e480_a32_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_cb = find_binding(&cs_b, DxbcBindingKind::ConstantBuffer, 0);
    let cs_t0 = find_binding(&cs_b, DxbcBindingKind::StructuredSrv, 0);
    let cs_t1 = find_binding(&cs_b, DxbcBindingKind::StructuredSrv, 1);
    let cs_u0 = find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0);

    let ps_cb = find_binding(&ps_b, DxbcBindingKind::ConstantBuffer, 0);
    let ps_t0 = find_binding(&ps_b, DxbcBindingKind::StructuredSrv, 0);
    let ps_u0 = find_binding(&ps_b, DxbcBindingKind::StructuredUav, 0);

    const PSO_CS: u64 = 48301;
    const PSO_GFX: u64 = 48302;
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    };
    let gfx_pso = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    const F_COPY: u64 = 4830;
    const F_CMP: u64 = 4831;
    const F_DIR: u64 = 4832;
    env.exec.create_fence(F_COPY, 0).expect("create F_COPY");
    env.exec.create_fence(F_CMP, 0).expect("create F_CMP");
    env.exec.create_fence(F_DIR, 0).expect("create F_DIR");

    const ID_STATE_BUF: u64 = 48310;
    const ID_STATE_RB: u64 = 48311;
    const ID_TEX_RB: u64 = 48312;

    let seed_word = |s: usize, i: usize| -> u32 {
        (s as u32)
            .wrapping_mul(0x045D_9F3B)
            .wrapping_add((i as u32).wrapping_mul(0x119D_E1F3))
            ^ 0xA5A5_5A5A
    };

    // Pre-register persistent resources + PSOs + initial state buffer before async loop.
    let init_state = vec![0u8; BUF_BYTES as usize];
    let mut setup_res = vec![
        buf_spec(ID_STATE_BUF, BUF_BYTES, true, false),
        buf_spec(ID_STATE_RB, BUF_BYTES, false, true),
        buf_spec(ID_TEX_RB, tex_stride * STEPS as u64, false, true),
    ];
    let mut setup_uploads: Vec<(u64, Vec<u8>)> = vec![(ID_STATE_BUF, init_state)];
    for s in 0..STEPS {
        let base = 48400 + (s as u64) * 10;
        let mut seed_bytes = vec![0u8; BUF_BYTES as usize];
        for i in 0..ELEMS {
            let w = seed_word(s, i);
            seed_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut cb_bytes = vec![0u8; 256];
        cb_bytes[0..4].copy_from_slice(&(s as u32).to_le_bytes());

        setup_res.push(buf_spec(base, BUF_BYTES, true, false)); // upload seed
        setup_res.push(buf_spec(base + 1, BUF_BYTES, false, false)); // copy dst
        setup_res.push(buf_spec(base + 2, BUF_BYTES, false, false)); // compute out
        setup_res.push(buf_spec(base + 3, 256, true, false)); // step cb
        setup_res.push(tex_2d_spec(
            base + 4,
            TEX_W,
            TEX_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ));
        setup_uploads.push((base, seed_bytes));
        setup_uploads.push((base + 3, cb_bytes));
    }
    let setup_upload_refs: Vec<(u64, &[u8])> = setup_uploads
        .iter()
        .map(|(id, v)| (*id, v.as_slice()))
        .collect();
    env.exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &setup_res,
            &setup_upload_refs,
            &[],
            &[gfx_pso],
            &[cmp_pso],
            &[],
            &[],
            &[],
            true,
            None,
        )
        .expect("async setup batch");

    // Issue all 32 steps (96 submissions) with ZERO intermediate CPU waits.
    for s in 0..STEPS {
        let seq = (s + 1) as u64;
        let base = 48400 + (s as u64) * 10;
        let up_seed = base;
        let copy_dst = base + 1;
        let cmp_out = base + 2;
        let step_cb = base + 3;
        let rt_id = base + 4;

        let copy_waits: Vec<(u64, u64)> = if s == 0 {
            vec![]
        } else {
            vec![(F_DIR, s as u64)]
        };
        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Copy,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[D3d12ExecCommand::CopyBufferRegion {
                    dst_id: copy_dst,
                    dst_offset: 0,
                    src_id: up_seed,
                    src_offset: 0,
                    num_bytes: BUF_BYTES,
                }],
                &copy_waits,
                &[(F_COPY, seq)],
                false,
                None,
            )
            .expect("async copy step");

        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Compute,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[D3d12ExecCommand::Dispatch {
                    pso_id: PSO_CS,
                    bindings: vec![
                        cb_slot(cs_cb, step_cb, 256, SHADER_STAGE_COMPUTE_BIT),
                        srv_buf_slot(cs_t0, copy_dst, BUF_BYTES, SHADER_STAGE_COMPUTE_BIT),
                        srv_buf_slot(cs_t1, ID_STATE_BUF, BUF_BYTES, SHADER_STAGE_COMPUTE_BIT),
                        uav_buf_slot(cs_u0, cmp_out, BUF_BYTES, SHADER_STAGE_COMPUTE_BIT),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                }],
                &[(F_COPY, seq)],
                &[(F_CMP, seq)],
                false,
                None,
            )
            .expect("async compute step");

        env.exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[
                    clear_rtv_cmd(rt_id, [0.0, 0.0, 0.0, 1.0]),
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![rt_full(rt_id)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[
                        0.0,
                        0.0,
                        TEX_W as f32,
                        TEX_H as f32,
                        0.0,
                        1.0,
                    ]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, TEX_W as i32, TEX_H as i32]]),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: PSO_GFX,
                        bindings: vec![
                            cb_slot(ps_cb, step_cb, 256, SHADER_STAGE_FRAGMENT_BIT),
                            srv_buf_slot(ps_t0, cmp_out, BUF_BYTES, SHADER_STAGE_FRAGMENT_BIT),
                            uav_buf_slot(ps_u0, ID_STATE_BUF, BUF_BYTES, SHADER_STAGE_FRAGMENT_BIT),
                        ],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                ],
                &[(F_CMP, seq)],
                &[(F_DIR, seq)],
                false,
                None,
            )
            .expect("async direct step");
    }

    // Single final readback batch waiting on F_DIR == 32.
    let mut rb_cmds = vec![D3d12ExecCommand::CopyBufferRegion {
        dst_id: ID_STATE_RB,
        dst_offset: 0,
        src_id: ID_STATE_BUF,
        src_offset: 0,
        num_bytes: BUF_BYTES,
    }];
    for s in 0..STEPS {
        let rt_id = 48400 + (s as u64) * 10 + 4;
        rb_cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_TEX_RB,
            dst_offset: s as u64 * tex_stride,
            row_pitch: tex_pitch,
            width: TEX_W,
            height: TEX_H,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        });
    }
    let final_res = env
        .exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &[],
            &[],
            &[
                (ID_STATE_RB, BUF_BYTES as usize),
                (ID_TEX_RB, (tex_stride * STEPS as u64) as usize),
            ],
            &[],
            &[],
            &rb_cmds,
            &[(F_DIR, STEPS as u64)],
            &[],
            true,
            None,
        )
        .expect("final readback batch");

    assert_eq!(
        env.exec.fence_completed_value(F_COPY).unwrap(),
        STEPS as u64
    );
    assert_eq!(env.exec.fence_completed_value(F_CMP).unwrap(), STEPS as u64);
    assert_eq!(env.exec.fence_completed_value(F_DIR).unwrap(), STEPS as u64);

    // Build exact CPU reference state and packed RGBA pixels across all 32 steps.
    let mut ref_state = [0u32; ELEMS];
    let mut ref_tex_packed = Vec::with_capacity(STEPS * (TEX_W * TEX_H * 4) as usize);
    for s in 0..STEPS {
        for (i, st) in ref_state.iter_mut().enumerate() {
            let x = seed_word(s, i) ^ *st;
            let r = x.rotate_left(7);
            let out = r.wrapping_mul(0x9E37_79B1).wrapping_add(s as u32);
            let next_val = out ^ ((s as u32).wrapping_add(1).wrapping_mul(0x0101_0101));
            *st = next_val;
            ref_tex_packed.push((next_val & 0xFF) as u8);
            ref_tex_packed.push(((next_val >> 8) & 0xFF) as u8);
            ref_tex_packed.push(((next_val >> 16) & 0xFF) as u8);
            ref_tex_packed.push(255u8);
        }
    }
    let ref_state_bytes: Vec<u8> = ref_state.iter().flat_map(|v| v.to_le_bytes()).collect();
    let gpu_state_bytes = readback_bytes(&final_res, ID_STATE_RB);
    let ref_state_hash = sha256(&ref_state_bytes);
    let gpu_state_hash = sha256(gpu_state_bytes);
    assert_eq!(
        gpu_state_hash, ref_state_hash,
        "32-step final buffer SHA-256 mismatch: gpu={gpu_state_hash:?} ref={ref_state_hash:?}"
    );

    let gpu_tex_raw = readback_bytes(&final_res, ID_TEX_RB);
    let mut gpu_tex_packed = Vec::with_capacity(ref_tex_packed.len());
    for s in 0..STEPS {
        let base = s * tex_stride as usize;
        for y in 0..TEX_H as usize {
            let row = base + y * tex_pitch as usize;
            gpu_tex_packed.extend_from_slice(&gpu_tex_raw[row..row + (TEX_W * 4) as usize]);
        }
    }
    let ref_tex_hash = sha256(&ref_tex_packed);
    let gpu_tex_hash = sha256(&gpu_tex_packed);
    assert_eq!(
        gpu_tex_hash, ref_tex_hash,
        "32-step stacked texture SHA-256 mismatch"
    );

    env.exec.destroy_fence(F_COPY);
    env.exec.destroy_fence(F_CMP);
    env.exec.destroy_fence(F_DIR);

    eprintln!(
        "[entry480::async_32step] PASS adapter={} steps={STEPS} submissions=96 buf_sha={:02x}{:02x}{:02x}{:02x} tex_sha={:02x}{:02x}{:02x}{:02x}",
        env.info.device_name,
        gpu_state_hash[0],
        gpu_state_hash[1],
        gpu_state_hash[2],
        gpu_state_hash[3],
        gpu_tex_hash[0],
        gpu_tex_hash[1],
        gpu_tex_hash[2],
        gpu_tex_hash[3],
    );
}

// =============================================================================
// Test 4: 3D Sub-Box, Tex2DArray Mip+Slice, BC1/3/7 Sub-Rect, Depth-Stencil Copy
// =============================================================================

#[test]
fn entry480_tex3d_array_bc_block_depth_stencil_copy_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("texcopy_edge") else {
        return;
    };

    // --- Part A: 3D texture sub-box copy (16x16x8) ---
    {
        const W: u32 = 16;
        const H: u32 = 16;
        const D: u32 = 8;
        let pitch = align_up_u32(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let slice_sz = (pitch * H) as usize;
        let vol_sz = slice_sz * D as usize;

        let mut src_vol = vec![0u8; vol_sz];
        let mut dst_init = vec![0u8; vol_sz];
        let sentinel = [0xEEu8, 0xCC, 0xAA, 0xFF];
        for z in 0..D as usize {
            for y in 0..H as usize {
                for x in 0..W as usize {
                    let off = z * slice_sz + y * pitch as usize + x * 4;
                    src_vol[off..off + 4].copy_from_slice(&[
                        (x * 15) as u8,
                        (y * 13) as u8,
                        (z * 29 + 7) as u8,
                        0xFF,
                    ]);
                    dst_init[off..off + 4].copy_from_slice(&sentinel);
                }
            }
        }

        const SRC3D: u64 = 48500;
        const DST3D: u64 = 48501;
        const UP_SRC: u64 = 48502;
        const UP_DST: u64 = 48503;
        const RB_DST: u64 = 48504;

        let mut cmds = vec![
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: SRC3D,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: UP_SRC,
                src_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                depth: D,
            },
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: DST3D,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: UP_DST,
                src_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                depth: D,
            },
            D3d12ExecCommand::CopyTextureToTextureRegion {
                dst_id: DST3D,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [2, 6, 3],
                src_id: SRC3D,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [4, 4, 2],
                extent: [6, 5, 3],
            },
        ];
        for z in 0..D {
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_DST,
                dst_offset: (z as usize * slice_sz) as u64,
                row_pitch: pitch,
                width: W,
                height: H,
                src_tex_id: DST3D,
                src_mip: 0,
                src_array_slice: z,
            });
        }
        let res = env
            .exec
            .execute_batch(
                &[
                    tex_3d_spec(SRC3D, W, H, D, DXGI_FORMAT_R8G8B8A8_UNORM),
                    tex_3d_spec(DST3D, W, H, D, DXGI_FORMAT_R8G8B8A8_UNORM),
                    buf_spec(UP_SRC, vol_sz as u64, true, false),
                    buf_spec(UP_DST, vol_sz as u64, true, false),
                    buf_spec(RB_DST, vol_sz as u64, false, true),
                ],
                &[(UP_SRC, &src_vol), (UP_DST, &dst_init)],
                &[(RB_DST, vol_sz)],
                &[],
                &[],
                &cmds,
                None,
            )
            .expect("3D sub-box copy batch");
        let rb = readback_bytes(&res, RB_DST);
        for z in 0..D as usize {
            for y in 0..H as usize {
                for x in 0..W as usize {
                    let off = z * slice_sz + y * pitch as usize + x * 4;
                    let got = &rb[off..off + 4];
                    let inside = (2..8).contains(&x) && (6..11).contains(&y) && (3..6).contains(&z);
                    if inside {
                        let sx = x + 2;
                        let sy = y - 2;
                        let sz = z - 1;
                        let soff = sz * slice_sz + sy * pitch as usize + sx * 4;
                        assert_eq!(
                            got,
                            &src_vol[soff..soff + 4],
                            "3D voxel mismatch at ({x},{y},{z})"
                        );
                    } else {
                        assert_eq!(
                            got, &sentinel,
                            "3D outside voxel corrupted at ({x},{y},{z})"
                        );
                    }
                }
            }
        }
    }

    // --- Part B: Texture2DArray non-zero mip + non-zero slice sub-box & cross-mip copy ---
    {
        const W0: u32 = 32;
        const H0: u32 = 32;
        const LAYERS: u32 = 4;
        const MIPS: u32 = 3;
        const W1: u32 = 16;
        const H1: u32 = 16;
        const W2: u32 = 8;
        const H2: u32 = 8;
        let p1 = align_up_u32(W1 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let p2 = align_up_u32(W2 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let sz1 = (p1 * H1) as usize;
        let sz2 = (p2 * H2) as usize;

        let make_slice_pattern = |w: u32, h: u32, p: u32, tag: u8| -> Vec<u8> {
            let mut out = vec![0u8; (p * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let off = (y * p + x * 4) as usize;
                    out[off..off + 4].copy_from_slice(&[tag, (x * 11) as u8, (y * 17) as u8, 0xFF]);
                }
            }
            out
        };

        let mut resources = vec![
            tex_2d_array_spec(48520, W0, H0, LAYERS, MIPS, DXGI_FORMAT_R8G8B8A8_UNORM),
            tex_2d_array_spec(48521, W0, H0, LAYERS, MIPS, DXGI_FORMAT_R8G8B8A8_UNORM),
            buf_spec(48540, (sz1 * 4) as u64, false, true),
            buf_spec(48541, (sz2 * 2) as u64, false, true),
        ];
        let mut uploads: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut cmds: Vec<D3d12ExecCommand> = Vec::new();
        let mut src_m1 = Vec::new();
        let mut dst_m1 = Vec::new();
        for layer in 0..LAYERS {
            let s_buf = 48522 + layer as u64;
            let d_buf = 48526 + layer as u64;
            let s_pat = make_slice_pattern(W1, H1, p1, 0x10 + layer as u8 * 0x10);
            let d_pat = make_slice_pattern(W1, H1, p1, 0x80 + layer as u8 * 0x10);
            resources.push(buf_spec(s_buf, sz1 as u64, true, false));
            resources.push(buf_spec(d_buf, sz1 as u64, true, false));
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 48520,
                dst_mip: 1,
                dst_array_slice: layer,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: s_buf,
                src_offset: 0,
                row_pitch: p1,
                width: W1,
                height: H1,
                depth: 1,
            });
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 48521,
                dst_mip: 1,
                dst_array_slice: layer,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: d_buf,
                src_offset: 0,
                row_pitch: p1,
                width: W1,
                height: H1,
                depth: 1,
            });
            uploads.push((s_buf, s_pat.clone()));
            uploads.push((d_buf, d_pat.clone()));
            src_m1.push(s_pat);
            dst_m1.push(d_pat);
        }
        let mut dst_m2_init = Vec::new();
        for layer in 2..4u32 {
            let d2_buf = 48530 + layer as u64;
            let d2_pat = make_slice_pattern(W2, H2, p2, 0xC0 + layer as u8 * 0x10);
            resources.push(buf_spec(d2_buf, sz2 as u64, true, false));
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 48521,
                dst_mip: 2,
                dst_array_slice: layer,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: d2_buf,
                src_offset: 0,
                row_pitch: p2,
                width: W2,
                height: H2,
                depth: 1,
            });
            uploads.push((d2_buf, d2_pat.clone()));
            dst_m2_init.push(d2_pat);
        }
        // Copy mip 1 slice 2 [3,5] (7x6) -> mip 1 slice 1 [4,2]
        cmds.push(D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: 48521,
            dst_mip: 1,
            dst_array_slice: 1,
            dst_offset: [4, 2, 0],
            src_id: 48520,
            src_mip: 1,
            src_array_slice: 2,
            src_offset: [3, 5, 0],
            extent: [7, 6, 1],
        });
        // Cross-mip copy: mip 1 slice 3 [0,0] (8x8) -> mip 2 slice 3 [0,0]
        cmds.push(D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: 48521,
            dst_mip: 2,
            dst_array_slice: 3,
            dst_offset: [0, 0, 0],
            src_id: 48520,
            src_mip: 1,
            src_array_slice: 3,
            src_offset: [0, 0, 0],
            extent: [8, 8, 1],
        });
        for layer in 0..LAYERS {
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 48540,
                dst_offset: (layer as usize * sz1) as u64,
                row_pitch: p1,
                width: W1,
                height: H1,
                src_tex_id: 48521,
                src_mip: 1,
                src_array_slice: layer,
            });
        }
        for (i, layer) in [2u32, 3u32].iter().enumerate() {
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 48541,
                dst_offset: (i * sz2) as u64,
                row_pitch: p2,
                width: W2,
                height: H2,
                src_tex_id: 48521,
                src_mip: 2,
                src_array_slice: *layer,
            });
        }
        let upload_refs: Vec<(u64, &[u8])> =
            uploads.iter().map(|(id, v)| (*id, v.as_slice())).collect();
        let res = env
            .exec
            .execute_batch(
                &resources,
                &upload_refs,
                &[(48540, sz1 * 4), (48541, sz2 * 2)],
                &[],
                &[],
                &cmds,
                None,
            )
            .expect("Tex2DArray sub-box copy batch");
        let rb_m1 = readback_bytes(&res, 48540);
        for layer in 0..LAYERS as usize {
            for y in 0..H1 as usize {
                for x in 0..W1 as usize {
                    let off = y * p1 as usize + x * 4;
                    let got = &rb_m1[layer * sz1 + off..layer * sz1 + off + 4];
                    if layer == 1 && (4..11).contains(&x) && (2..8).contains(&y) {
                        let soff = (y + 3) * p1 as usize + (x - 1) * 4;
                        assert_eq!(
                            got,
                            &src_m1[2][soff..soff + 4],
                            "Tex2DArray mip1 slice1 mismatch at ({x},{y})"
                        );
                    } else {
                        assert_eq!(
                            got,
                            &dst_m1[layer][off..off + 4],
                            "Tex2DArray mip1 slice{layer} corrupted at ({x},{y})"
                        );
                    }
                }
            }
        }
        let rb_m2 = readback_bytes(&res, 48541);
        for y in 0..H2 as usize {
            for x in 0..W2 as usize {
                let off = y * p2 as usize + x * 4;
                assert_eq!(
                    &rb_m2[off..off + 4],
                    &dst_m2_init[0][off..off + 4],
                    "Tex2DArray mip2 slice2 must stay untouched at ({x},{y})"
                );
                let src_off = y * p1 as usize + x * 4;
                assert_eq!(
                    &rb_m2[sz2 + off..sz2 + off + 4],
                    &src_m1[3][src_off..src_off + 4],
                    "Tex2DArray cross-mip slice3 mismatch at ({x},{y})"
                );
            }
        }
    }

    // --- Part C: BC1 / BC3 / BC7 block-aligned sub-rect upload, CS sampling & raw block readback ---
    {
        let cs_hlsl = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);
RWStructuredBuffer<uint> gOut : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float2 uv = (float2(tid.xy) + 0.5) / 16.0;
    float4 c = gTex.SampleLevel(gSamp, uv, 0.0);
    uint r = uint(saturate(c.r) * 255.0 + 0.5);
    uint g = uint(saturate(c.g) * 255.0 + 0.5);
    uint b = uint(saturate(c.b) * 255.0 + 0.5);
    uint a = uint(saturate(c.a) * 255.0 + 0.5);
    gOut[tid.y * 16 + tid.x] = r | (g << 8) | (b << 16) | (a << 24);
}
"#;
        let (cs_spv, cs_b) = compile_hlsl_stage("e480_bc_cs", cs_hlsl, "main", "cs_5_0", 0);
        let t0 = find_binding(&cs_b, DxbcBindingKind::TextureSrv, 0);
        let s0 = find_binding(&cs_b, DxbcBindingKind::Sampler, 0);
        let u0 = find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0);
        const PSO_BC: u64 = 48560;
        let cmp_pso = D3d12ExecComputePsoSpec {
            id: PSO_BC,
            cs_spirv: cs_spv,
            bindings: convert_bindings(&cs_b),
        };

        struct BcSubRectCase {
            name: &'static str,
            fmt: u32,
            blk_sz: usize,
            bg_blk: Vec<u8>,
            fg_blk: Vec<u8>,
            bg_px: [u8; 4],
            fg_px: [u8; 4],
        }
        let bc_cases = [
            BcSubRectCase {
                name: "BC1",
                fmt: DXGI_FORMAT_BC1_UNORM,
                blk_sz: 8,
                bg_blk: encode_bc1_solid(0, 0, 31).to_vec(),
                fg_blk: encode_bc1_solid(31, 0, 0).to_vec(),
                bg_px: [0, 0, 255, 255],
                fg_px: [255, 0, 0, 255],
            },
            BcSubRectCase {
                name: "BC3",
                fmt: DXGI_FORMAT_BC3_UNORM,
                blk_sz: 16,
                bg_blk: encode_bc3_solid(0, 0, 31, 255).to_vec(),
                fg_blk: encode_bc3_solid(0, 63, 0, 128).to_vec(),
                bg_px: [0, 0, 255, 255],
                fg_px: [0, 255, 0, 128],
            },
            BcSubRectCase {
                name: "BC7",
                fmt: DXGI_FORMAT_BC7_UNORM,
                blk_sz: 16,
                bg_blk: encode_bc7_mode6_solid(0, 0, 254, 254).to_vec(),
                fg_blk: encode_bc7_mode6_solid(254, 254, 0, 254).to_vec(),
                bg_px: [0, 0, 254, 254],
                fg_px: [254, 254, 0, 254],
            },
        ];

        for (idx, case) in bc_cases.iter().enumerate() {
            let BcSubRectCase {
                name,
                fmt,
                blk_sz,
                bg_blk,
                fg_blk,
                bg_px,
                fg_px,
            } = case;
            let base = 48600 + (idx as u64) * 10;
            let tex_id = base;
            let up_bg = base + 1;
            let up_fg = base + 2;
            let samp_buf = base + 3;
            let raw_rb = base + 4;

            let full_pitch = align_up_u32((4 * blk_sz) as u32, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let sub_pitch = align_up_u32((2 * blk_sz) as u32, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let mut full_data = vec![0u8; (full_pitch * 4) as usize];
            for by in 0..4usize {
                for bx in 0..4usize {
                    let off = by * full_pitch as usize + bx * blk_sz;
                    full_data[off..off + blk_sz].copy_from_slice(bg_blk);
                }
            }
            let mut sub_data = vec![0u8; (sub_pitch * 2) as usize];
            for by in 0..2usize {
                for bx in 0..2usize {
                    let off = by * sub_pitch as usize + bx * blk_sz;
                    sub_data[off..off + blk_sz].copy_from_slice(fg_blk);
                }
            }
            let res = env
                .exec
                .execute_batch(
                    &[
                        tex_2d_spec(tex_id, 16, 16, 1, *fmt, false, false),
                        buf_spec(up_bg, full_data.len() as u64, true, false),
                        buf_spec(up_fg, sub_data.len() as u64, true, false),
                        buf_spec(samp_buf, 16 * 16 * 4, false, true),
                        buf_spec(raw_rb, full_data.len() as u64, false, true),
                    ],
                    &[(up_bg, &full_data), (up_fg, &sub_data)],
                    &[(samp_buf, 16 * 16 * 4), (raw_rb, full_data.len())],
                    &[],
                    std::slice::from_ref(&cmp_pso),
                    &[
                        D3d12ExecCommand::CopyBufferToTexture {
                            dst_tex_id: tex_id,
                            dst_mip: 0,
                            dst_array_slice: 0,
                            dst_x: 0,
                            dst_y: 0,
                            dst_z: 0,
                            src_buf_id: up_bg,
                            src_offset: 0,
                            row_pitch: full_pitch,
                            width: 16,
                            height: 16,
                            depth: 1,
                        },
                        D3d12ExecCommand::CopyBufferToTexture {
                            dst_tex_id: tex_id,
                            dst_mip: 0,
                            dst_array_slice: 0,
                            dst_x: 4,
                            dst_y: 4,
                            dst_z: 0,
                            src_buf_id: up_fg,
                            src_offset: 0,
                            row_pitch: sub_pitch,
                            width: 8,
                            height: 8,
                            depth: 1,
                        },
                        D3d12ExecCommand::Dispatch {
                            pso_id: PSO_BC,
                            bindings: vec![
                                tex_srv_2d_slot(t0, tex_id, SHADER_STAGE_COMPUTE_BIT),
                                point_sampler_slot(s0, SHADER_STAGE_COMPUTE_BIT),
                                uav_buf_slot(u0, samp_buf, 16 * 16 * 4, SHADER_STAGE_COMPUTE_BIT),
                            ],
                            x: 1,
                            y: 1,
                            z: 1,
                        },
                        D3d12ExecCommand::CopyTextureToBuffer {
                            dst_buf_id: raw_rb,
                            dst_offset: 0,
                            row_pitch: full_pitch,
                            width: 16,
                            height: 16,
                            src_tex_id: tex_id,
                            src_mip: 0,
                            src_array_slice: 0,
                        },
                    ],
                    None,
                )
                .unwrap_or_else(|e| panic!("{name} BC sub-rect batch failed: {e}"));
            let sampled = readback_bytes(&res, samp_buf);
            for y in 0..16usize {
                for x in 0..16usize {
                    let off = (y * 16 + x) * 4;
                    let got = &sampled[off..off + 4];
                    let inside = (4..12).contains(&x) && (4..12).contains(&y);
                    let exp = if inside { fg_px } else { bg_px };
                    for c in 0..4 {
                        assert!(
                            got[c].abs_diff(exp[c]) <= 2,
                            "{name} texel ({x},{y}) ch{c} mismatch: got={got:?} exp={exp:?}"
                        );
                    }
                }
            }
            let raw = readback_bytes(&res, raw_rb);
            for by in 0..4usize {
                for bx in 0..4usize {
                    let off = by * full_pitch as usize + bx * blk_sz;
                    let exp_blk = if (1..3).contains(&bx) && (1..3).contains(&by) {
                        fg_blk.as_slice()
                    } else {
                        bg_blk.as_slice()
                    };
                    assert_eq!(
                        &raw[off..off + blk_sz],
                        exp_blk,
                        "{name} raw block ({bx},{by}) mismatch"
                    );
                }
            }
        }
    }

    // --- Part D: Depth-stencil aspect-isolated copy & readback + stencil check ---
    {
        const W: u32 = 16;
        const H: u32 = 16;
        let dpitch = align_up_u32(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let dbytes = (dpitch * H) as usize;
        let cpitch = align_up_u32(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let cbytes = (cpitch * H) as usize;

        let vs_hlsl = r#"
cbuffer DrawCB : register(b0) { float4 uColor; float4 uDepth; };
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };
    return float4(pos[vid], uDepth.x, 1.0);
}
"#;
        let ps_hlsl = r#"
cbuffer DrawCB : register(b0) { float4 uColor; float4 uDepth; };
float4 main() : SV_Target0 { return uColor; }
"#;
        let (vs_spv, vs_b) = compile_hlsl_stage("e480_ds_vs", vs_hlsl, "main", "vs_5_0", 0);
        let (ps_spv, ps_b) = compile_hlsl_stage(
            "e480_ds_ps",
            ps_hlsl,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        let vs_b0 = find_binding(&vs_b, DxbcBindingKind::ConstantBuffer, 0);
        let ps_b0 = find_binding(&ps_b, DxbcBindingKind::ConstantBuffer, 0);
        let bindings = merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_b)]);

        for (case_idx, (fmt_name, ds_fmt)) in [
            ("D32_S8", DXGI_FORMAT_D32_FLOAT_S8X24_UINT),
            ("D24_S8", DXGI_FORMAT_D24_UNORM_S8_UINT),
        ]
        .iter()
        .enumerate()
        {
            let base = 48700 + (case_idx as u64) * 20;
            let rt_id = base;
            let src_ds = base + 1;
            let dst_ds = base + 2;
            let cb_write = base + 3;
            let cb_green = base + 4;
            let cb_blue = base + 5;
            let rb_src_d = base + 6;
            let rb_dst_d = base + 7;
            let rb_col = base + 8;

            let pso_w_id = base + 10;
            let pso_t_id = base + 11;
            let mut pso_write = base_gfx_pso(
                pso_w_id,
                vs_spv.clone(),
                ps_spv.clone(),
                bindings.clone(),
                DXGI_FORMAT_R8G8B8A8_UNORM,
                *ds_fmt,
            );
            pso_write.depth_enable = true;
            pso_write.depth_write = true;
            pso_write.depth_func = D3D12_CMP_ALWAYS;
            pso_write.stencil_enable = true;
            let rep = D3d12ExecStencilOpDesc {
                fail_op: D3D12_STENCIL_OP_REPLACE,
                depth_fail_op: D3D12_STENCIL_OP_REPLACE,
                pass_op: D3D12_STENCIL_OP_REPLACE,
                func: D3D12_CMP_ALWAYS,
            };
            pso_write.front_stencil = rep;
            pso_write.back_stencil = rep;

            let mut pso_test = base_gfx_pso(
                pso_t_id,
                vs_spv.clone(),
                ps_spv.clone(),
                bindings.clone(),
                DXGI_FORMAT_R8G8B8A8_UNORM,
                *ds_fmt,
            );
            pso_test.stencil_enable = true;
            let eq = D3d12ExecStencilOpDesc {
                fail_op: D3D12_STENCIL_OP_KEEP,
                depth_fail_op: D3D12_STENCIL_OP_KEEP,
                pass_op: D3D12_STENCIL_OP_KEEP,
                func: D3D12_CMP_EQUAL,
            };
            pso_test.front_stencil = eq;
            pso_test.back_stencil = eq;

            let pack_ds_cb = |col: [f32; 4], z: f32| -> Vec<u8> {
                let mut v = vec![0u8; 256];
                for (i, f) in [col[0], col[1], col[2], col[3], z, 0.0, 0.0, 0.0]
                    .iter()
                    .enumerate()
                {
                    v[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
                }
                v
            };
            let w_cb = pack_ds_cb([0.5, 0.5, 0.5, 1.0], 0.625);
            let g_cb = pack_ds_cb([0.0, 1.0, 0.0, 1.0], 0.5);
            let b_cb = pack_ds_cb([0.0, 0.0, 1.0, 1.0], 0.5);

            let res = env
                .exec
                .execute_batch(
                    &[
                        tex_2d_spec(rt_id, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
                        tex_2d_spec(src_ds, W, H, 1, *ds_fmt, true, false),
                        tex_2d_spec(dst_ds, W, H, 1, *ds_fmt, true, false),
                        buf_spec(cb_write, 256, true, false),
                        buf_spec(cb_green, 256, true, false),
                        buf_spec(cb_blue, 256, true, false),
                        buf_spec(rb_src_d, dbytes as u64, false, true),
                        buf_spec(rb_dst_d, dbytes as u64, false, true),
                        buf_spec(rb_col, cbytes as u64, false, true),
                    ],
                    &[(cb_write, &w_cb), (cb_green, &g_cb), (cb_blue, &b_cb)],
                    &[(rb_src_d, dbytes), (rb_dst_d, dbytes), (rb_col, cbytes)],
                    &[pso_write, pso_test],
                    &[],
                    &[
                        clear_rtv_cmd(rt_id, [0.0, 0.0, 0.0, 1.0]),
                        // Clear src_ds depth=0.375, stencil=0x5A; dst_ds depth=0.875, stencil=0x11.
                        clear_dsv_cmd(src_ds, 3, 0.375, 0x5A),
                        clear_dsv_cmd(dst_ds, 3, 0.875, 0x11),
                        // Write right half of src_ds with depth=0.625, stencil=0xA3.
                        D3d12ExecCommand::SetRenderTargets {
                            rtvs: vec![rt_full(rt_id)],
                            dsv: Some(rt_full(src_ds)),
                        },
                        D3d12ExecCommand::SetViewports(vec![[
                            0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
                        ]]),
                        D3d12ExecCommand::SetScissors(vec![[8, 0, W as i32, H as i32]]),
                        D3d12ExecCommand::SetStencilRef(0xA3),
                        D3d12ExecCommand::DrawInstanced {
                            pso_id: pso_w_id,
                            bindings: vec![
                                cb_slot(vs_b0, cb_write, 256, SHADER_STAGE_VERTEX_BIT),
                                cb_slot(ps_b0, cb_write, 256, SHADER_STAGE_FRAGMENT_BIT),
                            ],
                            vertex_count: 3,
                            instance_count: 1,
                            first_vertex: 0,
                            first_instance: 0,
                        },
                        // Copy left half [0..8] of src_ds -> dst_ds (both depth and stencil).
                        D3d12ExecCommand::CopyTextureToTextureRegion {
                            dst_id: dst_ds,
                            dst_mip: 0,
                            dst_array_slice: 0,
                            dst_offset: [0, 0, 0],
                            src_id: src_ds,
                            src_mip: 0,
                            src_array_slice: 0,
                            src_offset: [0, 0, 0],
                            extent: [8, H, 1],
                        },
                        // Aspect-isolated DEPTH readbacks of src_ds and dst_ds.
                        D3d12ExecCommand::CopyTextureToBuffer {
                            dst_buf_id: rb_src_d,
                            dst_offset: 0,
                            row_pitch: dpitch,
                            width: W,
                            height: H,
                            src_tex_id: src_ds,
                            src_mip: 0,
                            src_array_slice: 0,
                        },
                        D3d12ExecCommand::CopyTextureToBuffer {
                            dst_buf_id: rb_dst_d,
                            dst_offset: 0,
                            row_pitch: dpitch,
                            width: W,
                            height: H,
                            src_tex_id: dst_ds,
                            src_mip: 0,
                            src_array_slice: 0,
                        },
                        // Verify dst_ds stencil: 0x5A on left half (green), 0x11 on right half (blue).
                        clear_rtv_cmd(rt_id, [1.0, 0.0, 0.0, 1.0]),
                        D3d12ExecCommand::SetRenderTargets {
                            rtvs: vec![rt_full(rt_id)],
                            dsv: Some(rt_full(dst_ds)),
                        },
                        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
                        D3d12ExecCommand::SetStencilRef(0x5A),
                        D3d12ExecCommand::DrawInstanced {
                            pso_id: pso_t_id,
                            bindings: vec![
                                cb_slot(vs_b0, cb_green, 256, SHADER_STAGE_VERTEX_BIT),
                                cb_slot(ps_b0, cb_green, 256, SHADER_STAGE_FRAGMENT_BIT),
                            ],
                            vertex_count: 3,
                            instance_count: 1,
                            first_vertex: 0,
                            first_instance: 0,
                        },
                        D3d12ExecCommand::SetStencilRef(0x11),
                        D3d12ExecCommand::DrawInstanced {
                            pso_id: pso_t_id,
                            bindings: vec![
                                cb_slot(vs_b0, cb_blue, 256, SHADER_STAGE_VERTEX_BIT),
                                cb_slot(ps_b0, cb_blue, 256, SHADER_STAGE_FRAGMENT_BIT),
                            ],
                            vertex_count: 3,
                            instance_count: 1,
                            first_vertex: 0,
                            first_instance: 0,
                        },
                        D3d12ExecCommand::CopyTextureToBuffer {
                            dst_buf_id: rb_col,
                            dst_offset: 0,
                            row_pitch: cpitch,
                            width: W,
                            height: H,
                            src_tex_id: rt_id,
                            src_mip: 0,
                            src_array_slice: 0,
                        },
                    ],
                    None,
                )
                .unwrap_or_else(|e| panic!("{fmt_name} depth-stencil copy batch failed: {e}"));

            let decode_depth = |buf: &[u8], x: usize, y: usize| -> f32 {
                let off = y * dpitch as usize + x * 4;
                let word = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                if *ds_fmt == DXGI_FORMAT_D24_UNORM_S8_UINT {
                    // May back to VK_FORMAT_D24_UNORM_S8_UINT (24-bit unorm) or D32_SFLOAT_S8_UINT (f32).
                    let as_f32 = f32::from_bits(word);
                    if (0.0..=1.0).contains(&as_f32) && (as_f32 - 0.375).abs() < 0.01
                        || (as_f32 - 0.625).abs() < 0.01
                        || (as_f32 - 0.875).abs() < 0.01
                    {
                        as_f32
                    } else {
                        (word & 0x00FF_FFFF) as f32 / 16_777_215.0
                    }
                } else {
                    f32::from_bits(word)
                }
            };
            let src_d = readback_bytes(&res, rb_src_d);
            let dst_d = readback_bytes(&res, rb_dst_d);
            let s_left = decode_depth(src_d, 3, 8);
            let s_right = decode_depth(src_d, 12, 8);
            let d_left = decode_depth(dst_d, 3, 8);
            let d_right = decode_depth(dst_d, 12, 8);
            assert!(
                (s_left - 0.375).abs() < 1e-3,
                "{fmt_name} src left depth={s_left}"
            );
            assert!(
                (s_right - 0.625).abs() < 1e-3,
                "{fmt_name} src right depth={s_right}"
            );
            assert!(
                (d_left - 0.375).abs() < 1e-3,
                "{fmt_name} dst left depth={d_left}"
            );
            assert!(
                (d_right - 0.875).abs() < 1e-3,
                "{fmt_name} dst right depth={d_right}"
            );

            let col = readback_bytes(&res, rb_col);
            let left_off = 8 * cpitch as usize + 3 * 4;
            let right_off = 8 * cpitch as usize + 12 * 4;
            assert_eq!(
                &col[left_off..left_off + 4],
                &[0, 255, 0, 255],
                "{fmt_name} dst left stencil 0x5A check failed"
            );
            assert_eq!(
                &col[right_off..right_off + 4],
                &[0, 0, 255, 255],
                "{fmt_name} dst right stencil 0x11 check failed"
            );
        }
    }

    eprintln!(
        "[entry480::texcopy_edge] PASS adapter={}",
        env.info.device_name
    );
}
