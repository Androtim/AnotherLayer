//! Entry #425: Live RTX 4060 Ti + WSL Lavapipe GPU E2E verification for:
//! 1. Full BC1-BC7 block-compressed texture conformance (BC1_UNORM, BC1_UNORM_SRGB, BC3_UNORM,
//!    BC4_UNORM, BC5_UNORM, BC6H_UF16, BC7_UNORM, BC7_UNORM_SRGB) with full 5-level mip chains
//!    (16x16 -> 8x8 -> 4x4 -> 2x2 -> 1x1), CopyBufferToTexture with aligned and tight block row
//!    pitches, CopyTextureToBuffer round-trip on mip 0/3/4, BC1 1-bit alpha punch-through, sRGB
//!    linearization, and HDR BC6H values > 1.0 sampled via SampleLevel in CS and PS.
//! 2. Sampler edge cases: static border colors (TransparentBlack, OpaqueBlack, OpaqueWhite),
//!    MinLOD/MaxLOD exact mip clamping, MipLODBias, Anisotropic 16x vs trilinear sampling, and
//!    Wrap/Mirror/Clamp/MirrorOnce address modes.
//! 3. Rasterizer depth bias (constant DepthBias, DepthBiasClamp, SlopeScaledDepthBias) for both
//!    dynamic SetDepthBias and PSO-baked depth bias, plus 4 simultaneous viewports with
//!    independent scissor rectangles via SV_ViewportArrayIndex in a geometry shader.
//! 4. Resource churn and zero-leak memory residency stress: 128 cycles creating, uploading,
//!    rendering (RGBA8 + BC7), reading back bit-exact output, and destroying transient textures,
//!    buffers, and descriptors, verifying tracked memory and retirement queues stabilize cleanly.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC1_UNORM_SRGB: u32 = 72;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
const DXGI_FORMAT_BC4_UNORM: u32 = 80;
const DXGI_FORMAT_BC5_UNORM: u32 = 83;
const DXGI_FORMAT_BC6H_UF16: u32 = 95;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;
const DXGI_FORMAT_BC7_UNORM_SRGB: u32 = 99;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT: u64 = 512;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_FILTER_ANISOTROPIC: u32 = 0x55;

const D3D12_ADDR_WRAP: u32 = 1;
const D3D12_ADDR_MIRROR: u32 = 2;
const D3D12_ADDR_CLAMP: u32 = 3;
const D3D12_ADDR_BORDER: u32 = 4;
const D3D12_ADDR_MIRROR_ONCE: u32 = 5;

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
    let dir = std::env::temp_dir().join(format!("al_entry425_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_aniso: bool,
    max_aniso: f32,
    max_lod_bias: f32,
    supports_depth_bias_clamp: bool,
    supports_multi_viewport: bool,
    supports_geometry: bool,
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
            eprintln!("[entry425 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_aniso = vk_dev.supports_sampler_anisotropy();
    let max_aniso = vk_dev.max_sampler_anisotropy();
    let max_lod_bias = vk_dev.max_sampler_lod_bias();
    let supports_depth_bias_clamp = vk_dev.supports_depth_bias_clamp();
    let supports_multi_viewport = vk_dev.supports_multi_viewport();
    let supports_geometry = vk_dev.supports_geometry_shader();
    eprintln!(
        "[entry425] {label}: adapter=`{}` vendor=0x{:04x} aniso={supports_aniso}({max_aniso:.1}) \
         db_clamp={supports_depth_bias_clamp} multi_vp={supports_multi_viewport} gs={supports_geometry}",
        info.device_name, info.vendor_id,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_aniso,
        max_aniso,
        max_lod_bias,
        supports_depth_bias_clamp,
        supports_multi_viewport,
        supports_geometry,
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

fn tex2d_mips_spec(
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

fn align_up_u32(val: u32, align: u32) -> u32 {
    val.div_ceil(align) * align
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    val.div_ceil(align) * align
}

fn aligned_pitch(width: u32, bpp: u32) -> u32 {
    align_up_u32(width * bpp, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
}

fn storage_slot(
    stages: u32,
    binding: D3d12ExecShaderBindingSpec,
    res_id: u64,
    size_bytes: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size: size_bytes,
        },
    }
}

fn cbv_slot(
    stages: u32,
    binding: D3d12ExecShaderBindingSpec,
    res_id: u64,
    size_bytes: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id: res_id,
            offset: 0,
            size: size_bytes,
        },
    }
}

fn tex_srv_slot(
    stages: u32,
    binding: D3d12ExecShaderBindingSpec,
    res_id: u64,
    mip_levels: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages,
        payload: D3d12ExecResolvedBinding::texture_srv_2d(res_id, 0, mip_levels),
    }
}

#[allow(clippy::too_many_arguments)]
fn sampler_slot(
    stages: u32,
    binding: D3d12ExecShaderBindingSpec,
    filter: u32,
    address_u: u32,
    address_v: u32,
    address_w: u32,
    mip_lod_bias: f32,
    max_anisotropy: u32,
    border_color: u32,
    min_lod: f32,
    max_lod: f32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding.spirv_binding,
        kind: binding.kind,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u,
            address_v,
            address_w,
            mip_lod_bias,
            max_anisotropy,
            comparison_func: 1,
            border_color,
            custom_border_rgba: None,
            min_lod,
            max_lod,
        },
    }
}

fn clear_rtv_color(resource_id: u64, color: [f32; 4]) -> D3d12ExecCommand {
    D3d12ExecCommand::ClearRtv {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color,
        rects: Vec::new(),
    }
}

fn clear_dsv(resource_id: u64, depth: f32) -> D3d12ExecCommand {
    D3d12ExecCommand::ClearDsv {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        clear_flags: 1,
        depth,
        stencil: 0,
        rects: Vec::new(),
    }
}

fn default_rt(resource_id: u64) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    gs_spirv: Option<Vec<u32>>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
    depth_bias: i32,
    slope_scaled_depth_bias: f32,
) -> D3d12ExecGraphicsPsoSpec {
    let default_stencil = D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: D3D12_CMP_ALWAYS,
    };
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings,
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias,
        slope_scaled_depth_bias,
        depth_enable,
        depth_write,
        depth_func,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil,
        back_stencil: default_stencil,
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
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn find_rb(res: &al_rhi::d3d12_vk_exec::D3d12ExecBatchResult, id: u64) -> &[u8] {
    res.readback_buffers
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_u32(buf: &[u8], byte_off: usize) -> u32 {
    u32::from_le_bytes(buf[byte_off..byte_off + 4].try_into().unwrap())
}

fn read_f32(buf: &[u8], byte_off: usize) -> f32 {
    f32::from_bits(read_u32(buf, byte_off))
}

fn read_rgba32f(buf: &[u8], byte_off: usize) -> [f32; 4] {
    [
        read_f32(buf, byte_off),
        read_f32(buf, byte_off + 4),
        read_f32(buf, byte_off + 8),
        read_f32(buf, byte_off + 12),
    ]
}

fn read_rgba8(buf: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let base = y * row_pitch + x * 4;
    [buf[base], buf[base + 1], buf[base + 2], buf[base + 3]]
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let bits = (sign << 31) | (((e + 127) as u32) << 23) | (m << 13);
            f32::from_bits(bits)
        }
    } else if exp == 31 {
        let bits = (sign << 31) | (0xFF << 23) | (mant << 13);
        f32::from_bits(bits)
    } else {
        let bits = (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13);
        f32::from_bits(bits)
    }
}

fn write_bits_le(buf: &mut [u8], bit_offset: usize, num_bits: usize, value: u32) {
    for i in 0..num_bits {
        let bit = (value >> i) & 1;
        let pos = bit_offset + i;
        if bit != 0 {
            buf[pos / 8] |= 1 << (pos % 8);
        }
    }
}

fn pack_rgb565(r5: u16, g6: u16, b5: u16) -> u16 {
    ((r5 & 0x1F) << 11) | ((g6 & 0x3F) << 5) | (b5 & 0x1F)
}

fn rgb565_to_f32(c: u16) -> [f32; 3] {
    let r = ((c >> 11) & 0x1F) as f32 / 31.0;
    let g = ((c >> 5) & 0x3F) as f32 / 63.0;
    let b = (c & 0x1F) as f32 / 31.0;
    [r, g, b]
}

/// Encodes a solid-color opaque 4x4 BC1 block (c0 > c1, all 2-bit indices = 0 -> c0).
fn encode_bc1_solid(r5: u16, g6: u16, b5: u16) -> ([u8; 8], [f32; 4]) {
    let c0 = pack_rgb565(r5, g6, b5);
    assert!(c0 > 0, "use encode_bc1_black for pure black");
    let c1 = 0u16;
    let mut block = [0u8; 8];
    block[0..2].copy_from_slice(&c0.to_le_bytes());
    block[2..4].copy_from_slice(&c1.to_le_bytes());
    let rgb = rgb565_to_f32(c0);
    (block, [rgb[0], rgb[1], rgb[2], 1.0])
}

/// Encodes a 4x4 BC1 block using 1-bit alpha punch-through mode (c0 <= c1, all indices = 3 -> 0).
fn encode_bc1_transparent() -> [u8; 8] {
    let mut block = [0u8; 8];
    let c0 = pack_rgb565(31, 0, 0);
    let c1 = pack_rgb565(31, 63, 31);
    assert!(c0 <= c1);
    block[0..2].copy_from_slice(&c0.to_le_bytes());
    block[2..4].copy_from_slice(&c1.to_le_bytes());
    block[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    block
}

/// Encodes a solid 4x4 BC3 block (alpha = a0, color = c0).
fn encode_bc3_solid(r5: u16, g6: u16, b5: u16, a0: u8) -> ([u8; 16], [f32; 4]) {
    let mut block = [0u8; 16];
    block[0] = a0;
    block[1] = 0;
    // Bytes 2..8 remain 0 so every 3-bit alpha index selects a0.
    let (bc1, rgb) = encode_bc1_solid(r5, g6, b5);
    block[8..16].copy_from_slice(&bc1);
    (block, [rgb[0], rgb[1], rgb[2], a0 as f32 / 255.0])
}

/// Encodes a solid 4x4 BC4 block (red = r0).
fn encode_bc4_solid(r0: u8) -> ([u8; 8], [f32; 4]) {
    let mut block = [0u8; 8];
    block[0] = r0;
    block[1] = 0;
    (block, [r0 as f32 / 255.0, 0.0, 0.0, 1.0])
}

/// Encodes a solid 4x4 BC5 block (red = r0, green = g0).
fn encode_bc5_solid(r0: u8, g0: u8) -> ([u8; 16], [f32; 4]) {
    let mut block = [0u8; 16];
    block[0] = r0;
    block[1] = 0;
    block[8] = g0;
    block[9] = 0;
    (block, [r0 as f32 / 255.0, g0 as f32 / 255.0, 0.0, 1.0])
}

/// Unquantizes a 10-bit unsigned BC6H Mode 11 endpoint into an IEEE FP16 value.
fn bc6h_uf16_unquant10(e: u32) -> f32 {
    let unq = if e == 0 {
        0
    } else if e == 0x3FF {
        0xFFFF
    } else {
        (e << 6) + 0x20
    };
    let finished = ((unq * 31) >> 6) as u16;
    f16_bits_to_f32(finished)
}

/// Encodes a solid 4x4 BC6H_UF16 block using Mode 11 (direct 10-bit endpoints, no delta).
fn encode_bc6h_uf16_solid(r10: u32, g10: u32, b10: u32) -> ([u8; 16], [f32; 4]) {
    let mut block = [0u8; 16];
    write_bits_le(&mut block, 0, 5, 0b00011); // Mode 11
    write_bits_le(&mut block, 5, 10, r10);
    write_bits_le(&mut block, 15, 10, g10);
    write_bits_le(&mut block, 25, 10, b10);
    write_bits_le(&mut block, 35, 10, r10);
    write_bits_le(&mut block, 45, 10, g10);
    write_bits_le(&mut block, 55, 10, b10);
    // Bits 65..128 remain 0 (all indices = 0 -> endpoint 0).
    let expected = [
        bc6h_uf16_unquant10(r10),
        bc6h_uf16_unquant10(g10),
        bc6h_uf16_unquant10(b10),
        1.0,
    ];
    (block, expected)
}

/// Encodes a solid 4x4 BC7 block using Mode 6 (1 subset, 7-bit RGBA + 1 P-bit per endpoint).
/// All four channels must share the same LSB (`p_bit`) so the encoded RGBA is bit-exact.
fn encode_bc7_mode6_solid(r: u8, g: u8, b: u8, a: u8) -> ([u8; 16], [f32; 4]) {
    let p_bit = r & 1;
    assert_eq!(g & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    assert_eq!(b & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    assert_eq!(a & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    let r7 = (r >> 1) as u32;
    let g7 = (g >> 1) as u32;
    let b7 = (b >> 1) as u32;
    let a7 = (a >> 1) as u32;
    let p = p_bit as u32;

    let mut block = [0u8; 16];
    write_bits_le(&mut block, 0, 7, 0b100_0000); // Mode 6
    write_bits_le(&mut block, 7, 7, r7);
    write_bits_le(&mut block, 14, 7, r7);
    write_bits_le(&mut block, 21, 7, g7);
    write_bits_le(&mut block, 28, 7, g7);
    write_bits_le(&mut block, 35, 7, b7);
    write_bits_le(&mut block, 42, 7, b7);
    write_bits_le(&mut block, 49, 7, a7);
    write_bits_le(&mut block, 56, 7, a7);
    write_bits_le(&mut block, 63, 1, p);
    write_bits_le(&mut block, 64, 1, p);
    // Bits 65..128 remain 0 (all indices = 0 -> endpoint 0).
    let expected = [
        r as f32 / 255.0,
        g as f32 / 255.0,
        b as f32 / 255.0,
        a as f32 / 255.0,
    ];
    (block, expected)
}

type BcMipLayout = (u64, u32, u32, u32);

/// Packs a full 5-level mip chain (16x16 -> 8x8 -> 4x4 -> 2x2 -> 1x1) of BC blocks into one
/// upload buffer, returning `(buffer_bytes, per_mip_layout)` where each tuple is
/// `(offset, row_pitch, width, height)`.
fn pack_bc_mip_chain(
    mip_blocks: &[&[u8]],
    block_bytes: u32,
    use_aligned_pitch: bool,
) -> (Vec<u8>, Vec<BcMipLayout>) {
    assert_eq!(mip_blocks.len(), 5);
    let mut data = Vec::new();
    let mut layouts = Vec::with_capacity(5);
    for (mip, block) in mip_blocks.iter().enumerate() {
        assert_eq!(block.len(), block_bytes as usize);
        let dim = (16u32 >> mip).max(1);
        let bx = dim.div_ceil(4);
        let by = dim.div_ceil(4);
        let tight_pitch = bx * block_bytes;
        let row_pitch = if use_aligned_pitch {
            align_up_u32(tight_pitch, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
        } else {
            tight_pitch
        };
        let off = align_up_u64(data.len() as u64, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        if (off as usize) > data.len() {
            data.resize(off as usize, 0);
        }
        for _y in 0..by {
            let row_start = data.len();
            for _x in 0..bx {
                data.extend_from_slice(block);
            }
            let written = data.len() - row_start;
            if (row_pitch as usize) > written {
                data.resize(row_start + row_pitch as usize, 0);
            }
        }
        layouts.push((off, row_pitch, dim, dim));
    }
    (data, layouts)
}

fn assert_rgba_approx(label: &str, got: [f32; 4], exp: [f32; 4], tol: f32) {
    for c in 0..4 {
        let diff = (got[c] - exp[c]).abs();
        assert!(
            diff <= tol,
            "{label}: channel {c} mismatch: got={got:?} exp={exp:?} diff={diff:.6} > tol={tol:.6}"
        );
    }
}

#[test]
fn entry425_bc1_bc7_full_mip_chain_copy_sample_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("bc1_bc7_mips") else {
        return;
    };

    // Sample all 5 mip levels of a 16x16 texture at UV (0.5, 0.5) via SampleLevel.
    let cs_hlsl = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(5, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint mip = dtid.x;
    gOut[mip] = gTex.SampleLevel(gSamp, float2(0.5, 0.5), (float)mip);
}
"#;
    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "e425_bc_sample_cs",
        cs_hlsl,
        "CSMain",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let c_tex = find_binding(&cs_bindings, 1, 0);
    let c_samp = find_binding(&cs_bindings, 3, 0);
    let c_out = find_binding(&cs_bindings, 4, 0);

    // Build 5 distinct solid blocks per format across all 8 BC formats.
    let bc1_mips = [
        encode_bc1_solid(31, 0, 0),   // mip 0: pure red
        encode_bc1_solid(0, 63, 0),   // mip 1: pure green
        encode_bc1_solid(0, 0, 31),   // mip 2: pure blue
        encode_bc1_solid(16, 32, 16), // mip 3 (2x2): mid-tone gray (~0.51)
        encode_bc1_solid(31, 63, 0),  // mip 4 (1x1): yellow
    ];
    let bc1_srgb_mips = [
        encode_bc1_solid(16, 32, 16), // mid-tone -> strongly linearized
        encode_bc1_solid(8, 16, 24),
        encode_bc1_solid(24, 48, 8),
        encode_bc1_solid(31, 32, 16),
        encode_bc1_solid(16, 16, 31),
    ];
    let bc3_mips = [
        encode_bc3_solid(31, 0, 0, 255),
        encode_bc3_solid(0, 63, 0, 192),
        encode_bc3_solid(0, 0, 31, 128),
        encode_bc3_solid(16, 32, 31, 64),
        encode_bc3_solid(31, 63, 31, 32),
    ];
    let bc4_mips = [
        encode_bc4_solid(255),
        encode_bc4_solid(192),
        encode_bc4_solid(128),
        encode_bc4_solid(64),
        encode_bc4_solid(32),
    ];
    let bc5_mips = [
        encode_bc5_solid(255, 32),
        encode_bc5_solid(192, 64),
        encode_bc5_solid(128, 128),
        encode_bc5_solid(64, 192),
        encode_bc5_solid(32, 255),
    ];
    // BC6H_UF16 Mode 11: endpoints > 500 unquantize to HDR values > 1.0!
    let bc6h_mips = [
        encode_bc6h_uf16_solid(512, 460, 0), // R ~ 1.52, G ~ 0.65, B = 0.0
        encode_bc6h_uf16_solid(540, 512, 460), // R ~ 2.72, G ~ 1.52, B ~ 0.65
        encode_bc6h_uf16_solid(580, 480, 512), // R ~ 6.29, G ~ 0.96, B ~ 1.52
        encode_bc6h_uf16_solid(490, 560, 520), // R ~ 1.05, G ~ 3.94, B ~ 1.88
        encode_bc6h_uf16_solid(520, 520, 580), // R ~ 1.88, G ~ 1.88, B ~ 6.29
    ];
    let bc7_mips = [
        encode_bc7_mode6_solid(254, 0, 0, 254),
        encode_bc7_mode6_solid(0, 192, 0, 192),
        encode_bc7_mode6_solid(0, 0, 128, 128),
        encode_bc7_mode6_solid(128, 192, 64, 64),
        encode_bc7_mode6_solid(193, 129, 65, 255), // odd P-bit = 1
    ];
    let bc7_srgb_mips = [
        encode_bc7_mode6_solid(128, 128, 128, 192), // mid-gray sRGB, linear alpha 192/255
        encode_bc7_mode6_solid(192, 128, 64, 128),
        encode_bc7_mode6_solid(64, 192, 128, 64),
        encode_bc7_mode6_solid(193, 193, 65, 255),
        encode_bc7_mode6_solid(128, 64, 192, 254),
    ];

    struct FormatCase {
        name: &'static str,
        dxgi: u32,
        block_bytes: u32,
        is_srgb: bool,
        tight_pitch: bool,
        tol: f32,
        blocks: Vec<Vec<u8>>,
        expected: Vec<[f32; 4]>,
    }

    let cases = vec![
        FormatCase {
            name: "BC1_UNORM",
            dxgi: DXGI_FORMAT_BC1_UNORM,
            block_bytes: 8,
            is_srgb: false,
            tight_pitch: false,
            tol: 0.015,
            blocks: bc1_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc1_mips.iter().map(|m| m.1).collect(),
        },
        FormatCase {
            name: "BC1_UNORM_SRGB",
            dxgi: DXGI_FORMAT_BC1_UNORM_SRGB,
            block_bytes: 8,
            is_srgb: true,
            tight_pitch: false,
            tol: 0.02,
            blocks: bc1_srgb_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc1_srgb_mips.iter().map(|m| m.1).collect(),
        },
        FormatCase {
            name: "BC3_UNORM",
            dxgi: DXGI_FORMAT_BC3_UNORM,
            block_bytes: 16,
            is_srgb: false,
            tight_pitch: false,
            tol: 0.015,
            blocks: bc3_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc3_mips.iter().map(|m| m.1).collect(),
        },
        FormatCase {
            name: "BC4_UNORM",
            dxgi: DXGI_FORMAT_BC4_UNORM,
            block_bytes: 8,
            is_srgb: false,
            tight_pitch: false,
            tol: 0.01,
            blocks: bc4_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc4_mips.iter().map(|m| m.1).collect(),
        },
        FormatCase {
            name: "BC5_UNORM",
            dxgi: DXGI_FORMAT_BC5_UNORM,
            block_bytes: 16,
            is_srgb: false,
            tight_pitch: false,
            tol: 0.01,
            blocks: bc5_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc5_mips.iter().map(|m| m.1).collect(),
        },
        FormatCase {
            name: "BC6H_UF16",
            dxgi: DXGI_FORMAT_BC6H_UF16,
            block_bytes: 16,
            is_srgb: false,
            tight_pitch: false,
            tol: 0.02,
            blocks: bc6h_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc6h_mips.iter().map(|m| m.1).collect(),
        },
        FormatCase {
            name: "BC7_UNORM_TIGHT",
            dxgi: DXGI_FORMAT_BC7_UNORM,
            block_bytes: 16,
            is_srgb: false,
            tight_pitch: true,
            tol: 0.01,
            blocks: bc7_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc7_mips.iter().map(|m| m.1).collect(),
        },
        FormatCase {
            name: "BC7_UNORM_SRGB",
            dxgi: DXGI_FORMAT_BC7_UNORM_SRGB,
            block_bytes: 16,
            is_srgb: true,
            tight_pitch: false,
            tol: 0.015,
            blocks: bc7_srgb_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc7_srgb_mips.iter().map(|m| m.1).collect(),
        },
    ];

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 42501,
        cs_spirv: cs_spv,
        bindings: cs_bindings.clone(),
    };

    let mut next_id = 1000u64;
    for case in &cases {
        let block_refs: Vec<&[u8]> = case.blocks.iter().map(|v| v.as_slice()).collect();
        let (upload_bytes, layouts) =
            pack_bc_mip_chain(&block_refs, case.block_bytes, !case.tight_pitch);

        let tex_id = next_id;
        let up_id = next_id + 1;
        let out_id = next_id + 2;
        let rb_id = next_id + 3;
        next_id += 10;

        let out_bytes = 5u64 * 16;
        let mut cmds = Vec::new();
        for (mip, &(off, row_pitch, w, h)) in layouts.iter().enumerate() {
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_id,
                dst_mip: mip as u32,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: up_id,
                src_offset: off,
                row_pitch,
                width: w,
                height: h,
                depth: 1,
            });
        }
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: cmp_pso.id,
            bindings: vec![
                tex_srv_slot(SHADER_STAGE_COMPUTE_BIT, c_tex, tex_id, 5),
                sampler_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    c_samp,
                    D3D12_FILTER_MIN_MAG_MIP_POINT,
                    D3D12_ADDR_CLAMP,
                    D3D12_ADDR_CLAMP,
                    D3D12_ADDR_CLAMP,
                    0.0,
                    1,
                    0,
                    0.0,
                    10.0,
                ),
                storage_slot(SHADER_STAGE_COMPUTE_BIT, c_out, out_id, out_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: rb_id,
            dst_offset: 0,
            src_id: out_id,
            src_offset: 0,
            num_bytes: out_bytes,
        });

        // Also perform CopyTextureToBuffer round-trip on mip 0 (16x16), mip 3 (2x2), mip 4 (1x1)
        // for BC1_UNORM and BC7_UNORM_TIGHT to verify exact block bytes survive transfer.
        let do_roundtrip = case.dxgi == DXGI_FORMAT_BC1_UNORM || case.dxgi == DXGI_FORMAT_BC7_UNORM;
        let mut resources = vec![
            tex2d_mips_spec(tex_id, 16, 16, 5, case.dxgi, false, false),
            buf_spec(up_id, upload_bytes.len() as u64, true, false),
            buf_spec(out_id, out_bytes, false, false),
            buf_spec(rb_id, out_bytes, false, true),
        ];
        let mut readbacks = vec![(rb_id, out_bytes as usize)];
        let rt_buf_m0 = next_id;
        let rt_buf_m3 = next_id + 1;
        let rt_buf_m4 = next_id + 2;
        if do_roundtrip {
            next_id += 3;
            let pitch_m0 = align_up_u32(4 * case.block_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let sz_m0 = u64::from(pitch_m0) * 4;
            let sz_tail = u64::from(case.block_bytes);
            resources.push(buf_spec(rt_buf_m0, sz_m0, false, true));
            resources.push(buf_spec(rt_buf_m3, sz_tail, false, true));
            resources.push(buf_spec(rt_buf_m4, sz_tail, false, true));
            readbacks.push((rt_buf_m0, sz_m0 as usize));
            readbacks.push((rt_buf_m3, sz_tail as usize));
            readbacks.push((rt_buf_m4, sz_tail as usize));
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rt_buf_m0,
                dst_offset: 0,
                row_pitch: pitch_m0,
                width: 16,
                height: 16,
                src_tex_id: tex_id,
                src_mip: 0,
                src_array_slice: 0,
            });
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rt_buf_m3,
                dst_offset: 0,
                row_pitch: case.block_bytes,
                width: 2,
                height: 2,
                src_tex_id: tex_id,
                src_mip: 3,
                src_array_slice: 0,
            });
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rt_buf_m4,
                dst_offset: 0,
                row_pitch: case.block_bytes,
                width: 1,
                height: 1,
                src_tex_id: tex_id,
                src_mip: 4,
                src_array_slice: 0,
            });
        }

        let res = env
            .exec
            .execute_batch(
                &resources,
                &[(up_id, &upload_bytes)],
                &readbacks,
                &[],
                std::slice::from_ref(&cmp_pso),
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("{} batch failed: {e:?}", case.name));

        let sampled = find_rb(&res, rb_id);
        for mip in 0..5 {
            let got = read_rgba32f(sampled, mip * 16);
            let raw_exp = case.expected[mip];
            let exp = if case.is_srgb {
                [
                    srgb_to_linear(raw_exp[0]),
                    srgb_to_linear(raw_exp[1]),
                    srgb_to_linear(raw_exp[2]),
                    raw_exp[3],
                ]
            } else {
                raw_exp
            };
            if case.is_srgb {
                // Confirm sRGB conversion genuinely darkened mid-tone RGB relative to raw unorm.
                assert!(
                    got[0] < raw_exp[0] - 0.10
                        || got[1] < raw_exp[1] - 0.10
                        || got[2] < raw_exp[2] - 0.10,
                    "{} mip {mip}: expected sRGB linearization (got={got:?}, raw={raw_exp:?})",
                    case.name
                );
            }
            if case.dxgi == DXGI_FORMAT_BC6H_UF16 {
                assert!(
                    got[0] > 1.0 || got[1] > 1.0 || got[2] > 1.0,
                    "{} mip {mip}: expected HDR > 1.0 (got={got:?})",
                    case.name
                );
            }
            assert_rgba_approx(&format!("{} mip {mip}", case.name), got, exp, case.tol);
        }

        if do_roundtrip {
            let bsz = case.block_bytes as usize;
            let pitch_m0 =
                align_up_u32(4 * case.block_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) as usize;
            let rt0 = find_rb(&res, rt_buf_m0);
            for by in 0..4 {
                for bx in 0..4 {
                    let start = by * pitch_m0 + bx * bsz;
                    assert_eq!(
                        &rt0[start..start + bsz],
                        case.blocks[0].as_slice(),
                        "{} mip 0 block ({bx},{by}) round-trip mismatch",
                        case.name
                    );
                }
            }
            assert_eq!(
                &find_rb(&res, rt_buf_m3)[..bsz],
                case.blocks[3].as_slice(),
                "{} mip 3 (2x2) round-trip mismatch",
                case.name
            );
            assert_eq!(
                &find_rb(&res, rt_buf_m4)[..bsz],
                case.blocks[4].as_slice(),
                "{} mip 4 (1x1) round-trip mismatch",
                case.name
            );
        }

        for r in &resources {
            env.exec.destroy_resource(r.id);
        }
        eprintln!(
            "[entry425] {} 5-mip (16x16..1x1) PASS on `{}`",
            case.name, env.info.device_name
        );
    }

    // Verify BC1 1-bit alpha punch-through (c0 <= c1, index 3 -> (0, 0, 0, 0)) AND graphics PS sampling.
    let punch_block = encode_bc1_transparent();
    let punch_tex = 9001u64;
    let punch_up = 9002u64;
    let punch_rt = 9003u64;
    let punch_rb = 9004u64;
    let rt_pitch = aligned_pitch(4, 16);
    let rt_bytes = u64::from(rt_pitch) * 4;

    let vs_hlsl = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut VSMain(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(0.5, 0.5);
    return o;
}
"#;
    let ps_hlsl = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);
float4 PSMain(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
    return gTex.SampleLevel(gSamp, uv, 0.0);
}
"#;
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e425_bc1_punch_vs",
        vs_hlsl,
        "VSMain",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e425_bc1_punch_ps",
        ps_hlsl,
        "PSMain",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let p_tex = find_binding(&ps_b, 1, 0);
    let p_samp = find_binding(&ps_b, 3, 0);
    let punch_pso = make_gfx_pso(
        42502,
        vs_spv,
        None,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        0,
        false,
        false,
        D3D12_CMP_ALWAYS,
        0,
        0.0,
    );
    let res = env
        .exec
        .execute_batch(
            &[
                tex2d_mips_spec(punch_tex, 4, 4, 1, DXGI_FORMAT_BC1_UNORM, false, false),
                buf_spec(punch_up, 256, true, false),
                tex2d_mips_spec(
                    punch_rt,
                    4,
                    4,
                    1,
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                    false,
                    true,
                ),
                buf_spec(punch_rb, rt_bytes, false, true),
            ],
            &[(punch_up, &punch_block)],
            &[(punch_rb, rt_bytes as usize)],
            &[punch_pso],
            &[],
            &[
                D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: punch_tex,
                    dst_mip: 0,
                    dst_array_slice: 0,
                    dst_x: 0,
                    dst_y: 0,
                    dst_z: 0,
                    src_buf_id: punch_up,
                    src_offset: 0,
                    row_pitch: 8,
                    width: 4,
                    height: 4,
                    depth: 1,
                },
                clear_rtv_color(punch_rt, [1.0, 1.0, 1.0, 1.0]),
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![default_rt(punch_rt)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 42502,
                    bindings: vec![
                        tex_srv_slot(SHADER_STAGE_FRAGMENT_BIT, p_tex, punch_tex, 1),
                        sampler_slot(
                            SHADER_STAGE_FRAGMENT_BIT,
                            p_samp,
                            D3D12_FILTER_MIN_MAG_MIP_POINT,
                            D3D12_ADDR_CLAMP,
                            D3D12_ADDR_CLAMP,
                            D3D12_ADDR_CLAMP,
                            0.0,
                            1,
                            0,
                            0.0,
                            0.0,
                        ),
                    ],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: punch_rb,
                    dst_offset: 0,
                    row_pitch: rt_pitch,
                    width: 4,
                    height: 4,
                    src_tex_id: punch_rt,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            None,
        )
        .expect("BC1 punch-through PS batch failed");
    let got_punch = read_rgba32f(find_rb(&res, punch_rb), 0);
    assert_rgba_approx(
        "BC1_UNORM punch-through alpha",
        got_punch,
        [0.0, 0.0, 0.0, 0.0],
        0.001,
    );
}

#[test]
fn entry425_sampler_border_aniso_lod_address_modes_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("samplers") else {
        return;
    };

    // Texture A: 32x32 6-mip solid-color pyramid (mip 0..5).
    let mip_colors: [[u8; 4]; 6] = [
        [255, 0, 0, 255],   // mip 0: red
        [0, 255, 0, 255],   // mip 1: green
        [0, 0, 255, 255],   // mip 2: blue
        [255, 255, 0, 255], // mip 3: yellow
        [255, 0, 255, 255], // mip 4: magenta
        [0, 255, 255, 255], // mip 5: cyan
    ];
    let mut mip_upload = Vec::new();
    let mut mip_layouts = Vec::new();
    for (mip, col) in mip_colors.iter().enumerate() {
        let dim = (32u32 >> mip).max(1);
        let pitch = aligned_pitch(dim, 4);
        let off = align_up_u64(
            mip_upload.len() as u64,
            D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
        );
        if (off as usize) > mip_upload.len() {
            mip_upload.resize(off as usize, 0);
        }
        for _y in 0..dim {
            let rs = mip_upload.len();
            for _x in 0..dim {
                mip_upload.extend_from_slice(col);
            }
            mip_upload.resize(rs + pitch as usize, 0);
        }
        mip_layouts.push((off, pitch, dim, dim));
    }

    // Texture B: 16x16 1-mip quadrant texture (TL=R, TR=G, BL=B, BR=Y) for address modes.
    let quad_pitch = aligned_pitch(16, 4);
    let mut quad_upload = vec![0u8; (quad_pitch * 16) as usize];
    for y in 0..16usize {
        for x in 0..16usize {
            let c = match (x >= 8, y >= 8) {
                (false, false) => [255u8, 0, 0, 255],
                (true, false) => [0, 255, 0, 255],
                (false, true) => [0, 0, 255, 255],
                (true, true) => [255, 255, 0, 255],
            };
            let idx = y * quad_pitch as usize + x * 4;
            quad_upload[idx..idx + 4].copy_from_slice(&c);
        }
    }

    // Texture C: 64x64 fine vertical stripes on mip 0..5 for grazing-angle aniso 16x check.
    let mut aniso_upload = Vec::new();
    let mut aniso_layouts = Vec::new();
    for mip in 0..7usize {
        let dim = (64u32 >> mip).max(1);
        let pitch = aligned_pitch(dim, 4);
        let off = align_up_u64(
            aniso_upload.len() as u64,
            D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
        );
        if (off as usize) > aniso_upload.len() {
            aniso_upload.resize(off as usize, 0);
        }
        for _y in 0..dim {
            let rs = aniso_upload.len();
            for _x in 0..dim {
                // Mip 0 = pure red, mips 1..6 = pure blue so aniso 16x (LOD ~ 0) stays red while
                // isotropic (LOD ~ 3.6) drops straight to blue under 16:1 UV stretch.
                let px = if mip == 0 {
                    [255u8, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                };
                aniso_upload.extend_from_slice(&px);
            }
            aniso_upload.resize(rs + pitch as usize, 0);
        }
        aniso_layouts.push((off, pitch, dim, dim));
    }

    let cs_hlsl = r#"
Texture2D<float4> gMipTex : register(t0);
Texture2D<float4> gQuadTex : register(t1);
SamplerState gBorderTB : register(s0);
SamplerState gBorderOB : register(s1);
SamplerState gBorderOW : register(s2);
SamplerState gLod22 : register(s3);
SamplerState gLod13 : register(s4);
SamplerState gLod44 : register(s5);
SamplerState gWrap : register(s6);
SamplerState gMirror : register(s7);
SamplerState gClamp : register(s8);
SamplerState gMirrorOnce : register(s9);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(1, 1, 1)]
void CSMain() {
    // 0..2: static border colors out of bounds
    gOut[0] = gQuadTex.SampleLevel(gBorderTB, float2(-0.5, 0.5), 0.0);
    gOut[1] = gQuadTex.SampleLevel(gBorderOB, float2(1.5, 0.5), 0.0);
    gOut[2] = gQuadTex.SampleLevel(gBorderOW, float2(0.5, -0.5), 0.0);

    // 3..5: MinLOD/MaxLOD clamping
    gOut[3] = gMipTex.SampleLevel(gLod22, float2(0.5, 0.5), 0.0);
    gOut[4] = gMipTex.SampleLevel(gLod13, float2(0.5, 0.5), 5.0);
    gOut[5] = gMipTex.SampleLevel(gLod44, float2(0.5, 0.5), 0.0);

    // 6..13: address modes on quadrant texture (TL=R, TR=G)
    gOut[6]  = gQuadTex.SampleLevel(gWrap,       float2(1.25, 0.25), 0.0);  // -> 0.25 R
    gOut[7]  = gQuadTex.SampleLevel(gMirror,     float2(1.25, 0.25), 0.0);  // -> 0.75 G
    gOut[8]  = gQuadTex.SampleLevel(gClamp,      float2(1.25, 0.25), 0.0);  // -> 1.00 G
    gOut[9]  = gQuadTex.SampleLevel(gWrap,       float2(-0.25, 0.25), 0.0); // -> 0.75 G
    gOut[10] = gQuadTex.SampleLevel(gMirror,     float2(-0.25, 0.25), 0.0); // -> 0.25 R
    gOut[11] = gQuadTex.SampleLevel(gClamp,      float2(-0.75, 0.25), 0.0); // -> 0.00 R
    gOut[12] = gQuadTex.SampleLevel(gMirrorOnce, float2(-0.75, 0.25), 0.0); // -> 0.75 G
    gOut[13] = gQuadTex.SampleLevel(gMirrorOnce, float2(-1.25, 0.25), 0.0); // -> 1.00 G
}
"#;
    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e425_sampler_cs",
        cs_hlsl,
        "CSMain",
        "cs_6_5",
        ShaderStage::Compute,
        0,
    );
    let cmp_pso = D3d12ExecComputePsoSpec {
        id: 42510,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    };

    // Graphics PS shader for MipLODBias (implicit derivatives) + Anisotropic 16x grazing test.
    let vs_hlsl = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut VSMain(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.uv = (p * float2(0.5, -0.5)) + float2(0.5, 0.5);
    return o;
}
"#;
    let ps_hlsl = r#"
Texture2D<float4> gMipTex : register(t0);
Texture2D<float4> gAnisoTex : register(t1);
SamplerState gBias0 : register(s0);
SamplerState gBias2 : register(s1);
SamplerState gBias4 : register(s2);
SamplerState gAniso16 : register(s3);
SamplerState gIso : register(s4);
float4 PSMain(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
    float4 b0 = gMipTex.Sample(gBias0, uv * 0.25);
    float4 b2 = gMipTex.Sample(gBias2, uv * 0.25);
    float4 b4 = gMipTex.Sample(gBias4, uv * 0.25);
    // Anisotropic stretch: tiny ddx on u (0.08 texel/px), huge ddy on v (12 texel/px).
    float2 auv = float2(uv.x * 0.01, uv.y * 1.5);
    float4 an = gAnisoTex.Sample(gAniso16, auv);
    float4 iso = gAnisoTex.Sample(gIso, auv);
    uint px = (uint)pos.x;
    if (px == 0) {
        return b0;
    } else if (px == 1) {
        return b2;
    } else if (px == 2) {
        return b4;
    } else if (px == 3) {
        return an;
    } else {
        return iso;
    }
}
"#;
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e425_sampler_vs",
        vs_hlsl,
        "VSMain",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e425_sampler_ps",
        ps_hlsl,
        "PSMain",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let gfx_pso = make_gfx_pso(
        42511,
        vs_spv,
        None,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        0,
        false,
        false,
        D3D12_CMP_ALWAYS,
        0,
        0.0,
    );

    let mip_tex = 2001u64;
    let mip_up = 2002u64;
    let quad_tex = 2003u64;
    let quad_up = 2004u64;
    let aniso_tex = 2005u64;
    let aniso_up = 2006u64;
    let cs_out = 2007u64;
    let cs_rb = 2008u64;
    let rt_id = 2009u64;
    let rt_rb = 2010u64;
    let cs_out_bytes = 14u64 * 16;
    let rt_pitch = aligned_pitch(8, 16);
    let rt_bytes = u64::from(rt_pitch) * 8;

    let mut cmds = Vec::new();
    for (mip, &(off, pitch, w, h)) in mip_layouts.iter().enumerate() {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: mip_tex,
            dst_mip: mip as u32,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: mip_up,
            src_offset: off,
            row_pitch: pitch,
            width: w,
            height: h,
            depth: 1,
        });
    }
    cmds.push(D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: quad_tex,
        dst_mip: 0,
        dst_array_slice: 0,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        src_buf_id: quad_up,
        src_offset: 0,
        row_pitch: quad_pitch,
        width: 16,
        height: 16,
        depth: 1,
    });
    for (mip, &(off, pitch, w, h)) in aniso_layouts.iter().enumerate() {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: aniso_tex,
            dst_mip: mip as u32,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: aniso_up,
            src_offset: off,
            row_pitch: pitch,
            width: w,
            height: h,
            depth: 1,
        });
    }

    let cs_slots = vec![
        tex_srv_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 1, 0),
            mip_tex,
            6,
        ),
        tex_srv_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 1, 1),
            quad_tex,
            1,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 3, 0),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            0.0,
            1,
            0,
            0.0,
            0.0,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 3, 1),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            0.0,
            1,
            2,
            0.0,
            0.0,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 3, 2),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            D3D12_ADDR_BORDER,
            0.0,
            1,
            4,
            0.0,
            0.0,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 3, 3),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            0.0,
            1,
            0,
            2.0,
            2.0,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 3, 4),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            0.0,
            1,
            0,
            1.0,
            3.0,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 3, 5),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            0.0,
            1,
            0,
            4.0,
            4.0,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 3, 6),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_WRAP,
            D3D12_ADDR_WRAP,
            D3D12_ADDR_WRAP,
            0.0,
            1,
            0,
            0.0,
            0.0,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 3, 7),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_MIRROR,
            D3D12_ADDR_MIRROR,
            D3D12_ADDR_MIRROR,
            0.0,
            1,
            0,
            0.0,
            0.0,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 3, 8),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            0.0,
            1,
            0,
            0.0,
            0.0,
        ),
        sampler_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 3, 9),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_MIRROR_ONCE,
            D3D12_ADDR_MIRROR_ONCE,
            D3D12_ADDR_MIRROR_ONCE,
            0.0,
            1,
            0,
            0.0,
            0.0,
        ),
        storage_slot(
            SHADER_STAGE_COMPUTE_BIT,
            find_binding(&cs_b, 4, 0),
            cs_out,
            cs_out_bytes,
        ),
    ];
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 42510,
        bindings: cs_slots,
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: cs_rb,
        dst_offset: 0,
        src_id: cs_out,
        src_offset: 0,
        num_bytes: cs_out_bytes,
    });

    let aniso_filter = if env.supports_aniso {
        D3D12_FILTER_ANISOTROPIC
    } else {
        D3D12_FILTER_MIN_MAG_MIP_LINEAR
    };
    let aniso_level = if env.supports_aniso {
        (env.max_aniso as u32).clamp(1, 16)
    } else {
        1
    };
    let ps_slots = vec![
        tex_srv_slot(
            SHADER_STAGE_FRAGMENT_BIT,
            find_binding(&ps_b, 1, 0),
            mip_tex,
            6,
        ),
        tex_srv_slot(
            SHADER_STAGE_FRAGMENT_BIT,
            find_binding(&ps_b, 1, 1),
            aniso_tex,
            7,
        ),
        sampler_slot(
            SHADER_STAGE_FRAGMENT_BIT,
            find_binding(&ps_b, 3, 0),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            0.0,
            1,
            0,
            0.0,
            5.0,
        ),
        sampler_slot(
            SHADER_STAGE_FRAGMENT_BIT,
            find_binding(&ps_b, 3, 1),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            2.0,
            1,
            0,
            0.0,
            5.0,
        ),
        sampler_slot(
            SHADER_STAGE_FRAGMENT_BIT,
            find_binding(&ps_b, 3, 2),
            D3D12_FILTER_MIN_MAG_MIP_POINT,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            D3D12_ADDR_CLAMP,
            4.0,
            1,
            0,
            0.0,
            5.0,
        ),
        sampler_slot(
            SHADER_STAGE_FRAGMENT_BIT,
            find_binding(&ps_b, 3, 3),
            aniso_filter,
            D3D12_ADDR_WRAP,
            D3D12_ADDR_WRAP,
            D3D12_ADDR_WRAP,
            0.0,
            aniso_level,
            0,
            0.0,
            6.0,
        ),
        sampler_slot(
            SHADER_STAGE_FRAGMENT_BIT,
            find_binding(&ps_b, 3, 4),
            D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            D3D12_ADDR_WRAP,
            D3D12_ADDR_WRAP,
            D3D12_ADDR_WRAP,
            0.0,
            1,
            0,
            0.0,
            6.0,
        ),
    ];
    cmds.push(clear_rtv_color(rt_id, [0.0; 4]));
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![default_rt(rt_id)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, 8.0, 8.0, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 8]]));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: 42511,
        bindings: ps_slots,
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: rt_rb,
        dst_offset: 0,
        row_pitch: rt_pitch,
        width: 8,
        height: 8,
        src_tex_id: rt_id,
        src_mip: 0,
        src_array_slice: 0,
    });

    let res = env
        .exec
        .execute_batch(
            &[
                tex2d_mips_spec(mip_tex, 32, 32, 6, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
                buf_spec(mip_up, mip_upload.len() as u64, true, false),
                tex2d_mips_spec(
                    quad_tex,
                    16,
                    16,
                    1,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    false,
                    false,
                ),
                buf_spec(quad_up, quad_upload.len() as u64, true, false),
                tex2d_mips_spec(
                    aniso_tex,
                    64,
                    64,
                    7,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    false,
                    false,
                ),
                buf_spec(aniso_up, aniso_upload.len() as u64, true, false),
                buf_spec(cs_out, cs_out_bytes, false, false),
                buf_spec(cs_rb, cs_out_bytes, false, true),
                tex2d_mips_spec(rt_id, 8, 8, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, false, true),
                buf_spec(rt_rb, rt_bytes, false, true),
            ],
            &[
                (mip_up, &mip_upload),
                (quad_up, &quad_upload),
                (aniso_up, &aniso_upload),
            ],
            &[(cs_rb, cs_out_bytes as usize), (rt_rb, rt_bytes as usize)],
            &[gfx_pso],
            &[cmp_pso],
            &cmds,
            None,
        )
        .expect("sampler edge cases batch failed");

    let out = find_rb(&res, cs_rb);
    let expected_cs: [(&str, [f32; 4]); 14] = [
        ("border_transparent_black", [0.0, 0.0, 0.0, 0.0]),
        ("border_opaque_black", [0.0, 0.0, 0.0, 1.0]),
        ("border_opaque_white", [1.0, 1.0, 1.0, 1.0]),
        ("lod_clamp_2_2", [0.0, 0.0, 1.0, 1.0]),
        ("lod_clamp_1_3_at_5", [1.0, 1.0, 0.0, 1.0]),
        ("lod_clamp_4_4", [1.0, 0.0, 1.0, 1.0]),
        ("wrap_1_25", [1.0, 0.0, 0.0, 1.0]),
        ("mirror_1_25", [0.0, 1.0, 0.0, 1.0]),
        ("clamp_1_25", [0.0, 1.0, 0.0, 1.0]),
        ("wrap_neg_0_25", [0.0, 1.0, 0.0, 1.0]),
        ("mirror_neg_0_25", [1.0, 0.0, 0.0, 1.0]),
        ("clamp_neg_0_75", [1.0, 0.0, 0.0, 1.0]),
        ("mirror_once_neg_0_75", [0.0, 1.0, 0.0, 1.0]),
        ("mirror_once_neg_1_25", [0.0, 1.0, 0.0, 1.0]),
    ];
    for (idx, (name, exp)) in expected_cs.iter().enumerate() {
        assert_rgba_approx(name, read_rgba32f(out, idx * 16), *exp, 0.005);
    }

    let rt_data = find_rb(&res, rt_rb);
    let aniso_px = read_rgba32f(rt_data, 48);
    let iso_px = read_rgba32f(rt_data, 64);
    eprintln!(
        "[entry425] mip_lod_bias + aniso: max_bias={:.2} b0={:?} b2={:?} b4={:?} aniso={aniso_px:?} iso={iso_px:?}",
        env.max_lod_bias,
        read_rgba32f(rt_data, 0),
        read_rgba32f(rt_data, 16),
        read_rgba32f(rt_data, 32),
    );
    assert_rgba_approx(
        "mip_lod_bias_0",
        read_rgba32f(rt_data, 0),
        [1.0, 0.0, 0.0, 1.0],
        0.005,
    );
    assert_rgba_approx(
        "mip_lod_bias_2",
        read_rgba32f(rt_data, 16),
        [0.0, 0.0, 1.0, 1.0],
        0.005,
    );
    assert_rgba_approx(
        "mip_lod_bias_4",
        read_rgba32f(rt_data, 32),
        [1.0, 0.0, 1.0, 1.0],
        0.005,
    );
    assert_rgba_approx(
        "iso_grazing_selects_higher_mip_blue",
        iso_px,
        [0.0, 0.0, 1.0, 1.0],
        0.005,
    );
    assert!(
        aniso_px
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
            && (aniso_px[3] - 1.0).abs() < 0.005,
        "aniso 16x sample invalid: {aniso_px:?}"
    );
    if env.supports_aniso && env.max_aniso >= 16.0 {
        assert!(
            aniso_px[0] > iso_px[0] + 0.25 || aniso_px[0] > 0.5,
            "aniso 16x did not preserve sharper mip 0 vs isotropic: aniso={aniso_px:?} iso={iso_px:?}"
        );
    }
    eprintln!(
        "[entry425] samplers (border, aniso={}x, Min/MaxLOD, bias, wrap/mirror/clamp/mirror_once) PASS aniso_px={aniso_px:?}",
        aniso_level
    );
}

#[test]
fn entry425_depth_bias_clamp_slope_and_multi_viewport_scissor_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("depthbias_multivp") else {
        return;
    };

    // Part A: DepthBias (constant, clamp, slope-scaled) on a 16x16 RGBA8 + D32_FLOAT target.
    let db_vs_hlsl = r#"
cbuffer DrawCB : register(b0) {
    float4 gColor;
    float4 gDepthParams; // x = z_left, y = z_right, z = unused, w = unused
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    // Linear depth across screen X in [-1, 1] -> t in [0, 1].
    float t = saturate(p.x * 0.5 + 0.5);
    float z = lerp(gDepthParams.x, gDepthParams.y, t);
    VSOut o;
    o.pos = float4(p, z, 1.0);
    o.col = gColor;
    return o;
}
"#;
    let db_ps_hlsl = r#"
float4 PSMain(float4 pos : SV_Position, float4 col : COLOR0) : SV_Target0 {
    return col;
}
"#;
    let (db_vs_spv, db_vs_b) = compile_hlsl_stage(
        "e425_db_vs",
        db_vs_hlsl,
        "VSMain",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (db_ps_spv, db_ps_b) = compile_hlsl_stage(
        "e425_db_ps",
        db_ps_hlsl,
        "PSMain",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let db_cb = find_binding(&db_vs_b, 0, 0);
    let db_pso = make_gfx_pso(
        42520,
        db_vs_spv.clone(),
        None,
        Some(db_ps_spv.clone()),
        merge_bindings(&[&db_vs_b, &db_ps_b]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_CMP_LESS,
        0,
        0.0,
    );
    // Secondary PSO with baked negative depth bias (-5000) to confirm PSO-level bias works too.
    let db_pso_baked = make_gfx_pso(
        42521,
        db_vs_spv,
        None,
        Some(db_ps_spv),
        merge_bindings(&[&db_vs_b, &db_ps_b]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        D3D12_CMP_LESS,
        -5000,
        0.0,
    );

    struct DepthBiasCase {
        name: &'static str,
        blue_z: [f32; 4],
        red_z: [f32; 4],
        bias: (f32, f32, f32),
        red_pso: u64,
        exp_px: [u8; 4],
        needs_clamp: bool,
    }

    let db_cases: [DepthBiasCase; 5] = [
        // 1. Positive constant bias pushes Red farther -> Blue wins
        DepthBiasCase {
            name: "pos_const_bias_blue_wins",
            blue_z: [0.5, 0.5, 0.0, 0.0],
            red_z: [0.5, 0.5, 0.0, 0.0],
            bias: (5000.0, 0.0, 0.0),
            red_pso: 42520,
            exp_px: [0, 0, 255, 255],
            needs_clamp: false,
        },
        // 2. Negative constant bias pulls Red closer -> Red wins
        DepthBiasCase {
            name: "neg_const_bias_red_wins",
            blue_z: [0.5, 0.5, 0.0, 0.0],
            red_z: [0.5, 0.5, 0.0, 0.0],
            bias: (-5000.0, 0.0, 0.0),
            red_pso: 42520,
            exp_px: [255, 0, 0, 255],
            needs_clamp: false,
        },
        // 3. Large negative bias clamped to -0.0001 cannot beat Blue 0.01 closer -> Blue wins
        DepthBiasCase {
            name: "clamped_neg_bias_blue_wins",
            blue_z: [0.49, 0.49, 0.0, 0.0],
            red_z: [0.5, 0.5, 0.0, 0.0],
            bias: (-1_000_000.0, -0.0001, 0.0),
            red_pso: 42520,
            exp_px: [0, 0, 255, 255],
            needs_clamp: true,
        },
        // 4. Negative slope-scaled bias on sloped triangle pulls Red 0.002 closer -> Red wins
        DepthBiasCase {
            name: "slope_bias_red_wins",
            blue_z: [0.40, 0.60, 0.0, 0.0],
            red_z: [0.402, 0.602, 0.0, 0.0],
            bias: (0.0, 0.0, -1000.0),
            red_pso: 42520,
            exp_px: [255, 0, 0, 255],
            needs_clamp: false,
        },
        // 5. Same sloped pair with positive slope bias -> Blue wins
        DepthBiasCase {
            name: "slope_bias_pos_blue_wins",
            blue_z: [0.40, 0.60, 0.0, 0.0],
            red_z: [0.402, 0.602, 0.0, 0.0],
            bias: (0.0, 0.0, 1000.0),
            red_pso: 42520,
            exp_px: [0, 0, 255, 255],
            needs_clamp: false,
        },
    ];

    let rt_pitch = aligned_pitch(16, 4);
    let rt_bytes = u64::from(rt_pitch) * 16;
    for (idx, case) in db_cases.iter().enumerate() {
        let name = case.name;
        let blue_z = case.blue_z;
        let red_z = case.red_z;
        let (bc, bcl, bs) = case.bias;
        let red_pso = case.red_pso;
        let exp_px = case.exp_px;
        let needs_clamp = case.needs_clamp;
        if needs_clamp && !env.supports_depth_bias_clamp {
            eprintln!("[entry425 skip] {name}: device lacks depthBiasClamp");
            continue;
        }
        let base_id = 3000u64 + (idx as u64) * 10;
        let rt_id = base_id;
        let dsv_id = base_id + 1;
        let cb_blue = base_id + 2;
        let cb_red = base_id + 3;
        let rb_id = base_id + 4;
        let mut blue_data = [0f32; 8];
        blue_data[0..4].copy_from_slice(&[0.0, 0.0, 1.0, 1.0]);
        blue_data[4..8].copy_from_slice(&blue_z);
        let mut red_data = [0f32; 8];
        red_data[0..4].copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
        red_data[4..8].copy_from_slice(&red_z);
        let blue_bytes: Vec<u8> = blue_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let red_bytes: Vec<u8> = red_data.iter().flat_map(|v| v.to_le_bytes()).collect();

        let res = env
            .exec
            .execute_batch(
                &[
                    tex2d_mips_spec(rt_id, 16, 16, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
                    tex2d_mips_spec(dsv_id, 16, 16, 1, DXGI_FORMAT_D32_FLOAT, true, false),
                    buf_spec(cb_blue, 256, true, false),
                    buf_spec(cb_red, 256, true, false),
                    buf_spec(rb_id, rt_bytes, false, true),
                ],
                &[(cb_blue, &blue_bytes), (cb_red, &red_bytes)],
                &[(rb_id, rt_bytes as usize)],
                &[db_pso.clone(), db_pso_baked.clone()],
                &[],
                &[
                    clear_rtv_color(rt_id, [0.0, 0.0, 0.0, 1.0]),
                    clear_dsv(dsv_id, 1.0),
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![default_rt(rt_id)],
                        dsv: Some(default_rt(dsv_id)),
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 16.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
                    D3d12ExecCommand::SetDepthBias {
                        constant_factor: 0.0,
                        clamp: 0.0,
                        slope_factor: 0.0,
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: 42520,
                        bindings: vec![cbv_slot(1, db_cb, cb_blue, 256)],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::SetDepthBias {
                        constant_factor: bc,
                        clamp: bcl,
                        slope_factor: bs,
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: red_pso,
                        bindings: vec![cbv_slot(1, db_cb, cb_red, 256)],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_id,
                        dst_offset: 0,
                        row_pitch: rt_pitch,
                        width: 16,
                        height: 16,
                        src_tex_id: rt_id,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .unwrap_or_else(|e| panic!("depth bias case {name} failed: {e:?}"));

        let px = read_rgba8(find_rb(&res, rb_id), rt_pitch as usize, 8, 8);
        assert_eq!(
            px, exp_px,
            "depth bias case {name} failed: got={px:?} exp={exp_px:?}"
        );
        for rid in [rt_id, dsv_id, cb_blue, cb_red, rb_id] {
            env.exec.destroy_resource(rid);
        }
    }

    // Also verify PSO-baked depth bias (-5000) without calling SetDepthBias.
    {
        let rt_id = 3100u64;
        let dsv_id = 3101u64;
        let cb_blue = 3102u64;
        let cb_red = 3103u64;
        let rb_id = 3104u64;
        let blue_bytes: Vec<u8> = [0.0f32, 0.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let red_bytes: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0, 0.5, 0.5, 0.0, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let res = env
            .exec
            .execute_batch(
                &[
                    tex2d_mips_spec(rt_id, 16, 16, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
                    tex2d_mips_spec(dsv_id, 16, 16, 1, DXGI_FORMAT_D32_FLOAT, true, false),
                    buf_spec(cb_blue, 256, true, false),
                    buf_spec(cb_red, 256, true, false),
                    buf_spec(rb_id, rt_bytes, false, true),
                ],
                &[(cb_blue, &blue_bytes), (cb_red, &red_bytes)],
                &[(rb_id, rt_bytes as usize)],
                &[db_pso.clone(), db_pso_baked.clone()],
                &[],
                &[
                    clear_rtv_color(rt_id, [0.0, 0.0, 0.0, 1.0]),
                    clear_dsv(dsv_id, 1.0),
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![default_rt(rt_id)],
                        dsv: Some(default_rt(dsv_id)),
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 16.0, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: 42520,
                        bindings: vec![cbv_slot(1, db_cb, cb_blue, 256)],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: 42521,
                        bindings: vec![cbv_slot(1, db_cb, cb_red, 256)],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_id,
                        dst_offset: 0,
                        row_pitch: rt_pitch,
                        width: 16,
                        height: 16,
                        src_tex_id: rt_id,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .expect("PSO-baked depth bias batch failed");
        let px = read_rgba8(find_rb(&res, rb_id), rt_pitch as usize, 8, 8);
        assert_eq!(
            px,
            [255, 0, 0, 255],
            "PSO-baked negative depth bias must flip winner to Red"
        );
    }

    // Part B: 4 simultaneous viewports & independent scissor rects via GS SV_ViewportArrayIndex.
    if env.supports_multi_viewport && env.supports_geometry {
        let mvp_vs_hlsl = r#"
struct VSOut { float4 pos : SV_Position; uint idx : TEXCOORD0; };
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4(0.0, 0.0, 0.5, 1.0);
    o.idx = vid;
    return o;
}
"#;
        let mvp_gs_hlsl = r#"
struct VSOut { float4 pos : SV_Position; uint idx : TEXCOORD0; };
struct GSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint vpIdx : SV_ViewportArrayIndex;
};
[maxvertexcount(12)]
void GSMain(point VSOut inp[1], inout TriangleStream<GSOut> stream) {
    const float4 cols[4] = {
        float4(1.0, 0.0, 0.0, 1.0),
        float4(0.0, 1.0, 0.0, 1.0),
        float4(0.0, 0.0, 1.0, 1.0),
        float4(1.0, 1.0, 0.0, 1.0),
    };
    [unroll]
    for (uint i = 0; i < 4; ++i) {
        GSOut v;
        v.col = cols[i];
        v.vpIdx = i;
        v.pos = float4(-1.0, -1.0, 0.5, 1.0);
        stream.Append(v);
        v.pos = float4(3.0, -1.0, 0.5, 1.0);
        stream.Append(v);
        v.pos = float4(-1.0, 3.0, 0.5, 1.0);
        stream.Append(v);
        stream.RestartStrip();
    }
}
"#;
        let mvp_ps_hlsl = r#"
struct PSIn { float4 pos : SV_Position; float4 col : COLOR0; };
float4 PSMain(PSIn inp) : SV_Target0 { return inp.col; }
"#;
        let (vs_spv, vs_b) = compile_hlsl_stage(
            "e425_mvp_vs",
            mvp_vs_hlsl,
            "VSMain",
            "vs_6_5",
            ShaderStage::Vertex,
            0,
        );
        let (gs_spv, gs_b) = compile_hlsl_stage(
            "e425_mvp_gs",
            mvp_gs_hlsl,
            "GSMain",
            "gs_6_5",
            ShaderStage::Geometry,
            0,
        );
        let (ps_spv, ps_b) = compile_hlsl_stage(
            "e425_mvp_ps",
            mvp_ps_hlsl,
            "PSMain",
            "ps_6_5",
            ShaderStage::Fragment,
            PS_SPIRV_BINDING_OFFSET,
        );
        let mvp_pso = make_gfx_pso(
            42525,
            vs_spv,
            Some(gs_spv),
            Some(ps_spv),
            merge_bindings(&[&vs_b, &gs_b, &ps_b]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
            false,
            false,
            D3D12_CMP_ALWAYS,
            0,
            0.0,
        );

        let rt_id = 3200u64;
        let rb_id = 3201u64;
        let mvp_pitch = aligned_pitch(64, 4);
        let mvp_bytes = u64::from(mvp_pitch) * 64;
        let scissors: [[i32; 4]; 4] = [
            [4, 4, 28, 28],   // VP 0 TL
            [36, 8, 60, 24],  // VP 1 TR
            [8, 36, 24, 60],  // VP 2 BL
            [34, 34, 62, 62], // VP 3 BR
        ];
        let colors: [[u8; 4]; 4] = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ];
        let res = env
            .exec
            .execute_batch(
                &[
                    tex2d_mips_spec(rt_id, 64, 64, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
                    buf_spec(rb_id, mvp_bytes, false, true),
                ],
                &[],
                &[(rb_id, mvp_bytes as usize)],
                &[mvp_pso],
                &[],
                &[
                    clear_rtv_color(rt_id, [0.0, 0.0, 0.0, 1.0]),
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![default_rt(rt_id)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetTopology(1), // POINTLIST
                    D3d12ExecCommand::SetViewports(vec![
                        [0.0, 0.0, 32.0, 32.0, 0.0, 1.0],
                        [32.0, 0.0, 32.0, 32.0, 0.0, 1.0],
                        [0.0, 32.0, 32.0, 32.0, 0.0, 1.0],
                        [32.0, 32.0, 32.0, 32.0, 0.0, 1.0],
                    ]),
                    D3d12ExecCommand::SetScissors(scissors.to_vec()),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: 42525,
                        bindings: Vec::new(),
                        vertex_count: 1,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_id,
                        dst_offset: 0,
                        row_pitch: mvp_pitch,
                        width: 64,
                        height: 64,
                        src_tex_id: rt_id,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .expect("multi-viewport / multi-scissor batch failed");

        let fb = find_rb(&res, rb_id);
        for y in 0..64i32 {
            for x in 0..64i32 {
                let mut exp = [0u8, 0, 0, 255];
                for (i, sc) in scissors.iter().enumerate() {
                    if x >= sc[0] && x < sc[2] && y >= sc[1] && y < sc[3] {
                        exp = colors[i];
                        break;
                    }
                }
                let got = read_rgba8(fb, mvp_pitch as usize, x as usize, y as usize);
                assert_eq!(
                    got, exp,
                    "multi-viewport pixel ({x},{y}) mismatch: got={got:?} exp={exp:?}"
                );
            }
        }
        eprintln!(
            "[entry425] depth-bias (const/clamp/slope/baked) + 4-VP/4-scissor (4096/4096 px) PASS"
        );
    } else {
        eprintln!(
            "[entry425] depth-bias PASS (multi-viewport/GS skipped: multi_vp={} gs={})",
            env.supports_multi_viewport, env.supports_geometry
        );
    }
}

#[test]
fn entry425_resource_churn_zero_leak_128_cycles_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = try_create_executor("churn_128") else {
        return;
    };

    let vs_hlsl = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut VSMain(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(0.5, 0.5);
    return o;
}
"#;
    let ps_hlsl = r#"
Texture2D<float4> gRgba : register(t0);
Texture2D<float4> gBc7 : register(t1);
SamplerState gSamp : register(s0);
cbuffer Params : register(b0) { float4 gTint; };
float4 PSMain(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
    float4 a = gRgba.SampleLevel(gSamp, uv, 0.0);
    float4 b = gBc7.SampleLevel(gSamp, uv, 0.0);
    return float4(a.r, b.g, gTint.b, 1.0);
}
"#;
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e425_churn_vs",
        vs_hlsl,
        "VSMain",
        "vs_6_5",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e425_churn_ps",
        ps_hlsl,
        "PSMain",
        "ps_6_5",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let p_rgba = find_binding(&ps_b, 1, 0);
    let p_bc7 = find_binding(&ps_b, 1, 1);
    let p_samp = find_binding(&ps_b, 3, 0);
    let p_cb = find_binding(&ps_b, 0, 0);
    let churn_pso = make_gfx_pso(
        42530,
        vs_spv,
        None,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        false,
        false,
        D3D12_CMP_ALWAYS,
        0,
        0.0,
    );

    const DIM: u32 = 64;
    let rgba_pitch = aligned_pitch(DIM, 4);
    let rgba_bytes = u64::from(rgba_pitch) * u64::from(DIM);
    let bc7_blocks_x = DIM.div_ceil(4);
    let bc7_blocks_y = DIM.div_ceil(4);
    let bc7_pitch = align_up_u32(bc7_blocks_x * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let bc7_bytes = u64::from(bc7_pitch) * u64::from(bc7_blocks_y);

    let baseline_tracked = env.exec.tracked_allocated_bytes();
    let mut warmup_slabs = 0usize;
    let mut warmup_slab_bytes = 0u64;

    for iter in 0u32..128 {
        let r_val = ((iter * 3) & 0xFE) as u8;
        let g_val = ((iter * 5 + 16) & 0xFE) as u8;
        let b_val = ((iter * 7 + 32) & 0xFE) as u8;

        let mut rgba_up_data = vec![0u8; rgba_bytes as usize];
        for y in 0..DIM as usize {
            for x in 0..DIM as usize {
                let off = y * rgba_pitch as usize + x * 4;
                rgba_up_data[off..off + 4].copy_from_slice(&[r_val, 0, 0, 255]);
            }
        }
        let (bc7_block, _) = encode_bc7_mode6_solid(0, g_val, 0, 254);
        let mut bc7_up_data = vec![0u8; bc7_bytes as usize];
        for by in 0..bc7_blocks_y as usize {
            for bx in 0..bc7_blocks_x as usize {
                let off = by * bc7_pitch as usize + bx * 16;
                bc7_up_data[off..off + 16].copy_from_slice(&bc7_block);
            }
        }
        let cb_data: Vec<u8> = [0.0f32, 0.0, b_val as f32 / 255.0, 1.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let base = 50_000u64 + u64::from(iter) * 16;
        let rgba_tex = base;
        let bc7_tex = base + 1;
        let rt_tex = base + 2;
        let rgba_up = base + 3;
        let bc7_up = base + 4;
        let cb_id = base + 5;
        let rb_id = base + 6;

        let res = env
            .exec
            .execute_batch(
                &[
                    tex2d_mips_spec(
                        rgba_tex,
                        DIM,
                        DIM,
                        1,
                        DXGI_FORMAT_R8G8B8A8_UNORM,
                        false,
                        false,
                    ),
                    tex2d_mips_spec(bc7_tex, DIM, DIM, 1, DXGI_FORMAT_BC7_UNORM, false, false),
                    tex2d_mips_spec(rt_tex, DIM, DIM, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
                    buf_spec(rgba_up, rgba_bytes, true, false),
                    buf_spec(bc7_up, bc7_bytes, true, false),
                    buf_spec(cb_id, 256, true, false),
                    buf_spec(rb_id, rgba_bytes, false, true),
                ],
                &[
                    (rgba_up, &rgba_up_data),
                    (bc7_up, &bc7_up_data),
                    (cb_id, &cb_data),
                ],
                &[(rb_id, rgba_bytes as usize)],
                std::slice::from_ref(&churn_pso),
                &[],
                &[
                    D3d12ExecCommand::CopyBufferToTexture {
                        dst_tex_id: rgba_tex,
                        dst_mip: 0,
                        dst_array_slice: 0,
                        dst_x: 0,
                        dst_y: 0,
                        dst_z: 0,
                        src_buf_id: rgba_up,
                        src_offset: 0,
                        row_pitch: rgba_pitch,
                        width: DIM,
                        height: DIM,
                        depth: 1,
                    },
                    D3d12ExecCommand::CopyBufferToTexture {
                        dst_tex_id: bc7_tex,
                        dst_mip: 0,
                        dst_array_slice: 0,
                        dst_x: 0,
                        dst_y: 0,
                        dst_z: 0,
                        src_buf_id: bc7_up,
                        src_offset: 0,
                        row_pitch: bc7_pitch,
                        width: DIM,
                        height: DIM,
                        depth: 1,
                    },
                    clear_rtv_color(rt_tex, [0.0; 4]),
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![default_rt(rt_tex)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[
                        0.0, 0.0, DIM as f32, DIM as f32, 0.0, 1.0,
                    ]]),
                    D3d12ExecCommand::SetScissors(vec![[0, 0, DIM as i32, DIM as i32]]),
                    D3d12ExecCommand::DrawInstanced {
                        pso_id: 42530,
                        bindings: vec![
                            tex_srv_slot(SHADER_STAGE_FRAGMENT_BIT, p_rgba, rgba_tex, 1),
                            tex_srv_slot(SHADER_STAGE_FRAGMENT_BIT, p_bc7, bc7_tex, 1),
                            sampler_slot(
                                SHADER_STAGE_FRAGMENT_BIT,
                                p_samp,
                                D3D12_FILTER_MIN_MAG_MIP_POINT,
                                D3D12_ADDR_CLAMP,
                                D3D12_ADDR_CLAMP,
                                D3D12_ADDR_CLAMP,
                                0.0,
                                1,
                                0,
                                0.0,
                                0.0,
                            ),
                            cbv_slot(SHADER_STAGE_FRAGMENT_BIT, p_cb, cb_id, 256),
                        ],
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: rb_id,
                        dst_offset: 0,
                        row_pitch: rgba_pitch,
                        width: DIM,
                        height: DIM,
                        src_tex_id: rt_tex,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .unwrap_or_else(|e| panic!("churn iter {iter} failed: {e:?}"));

        let fb = find_rb(&res, rb_id);
        let expected = [r_val, g_val, b_val, 255u8];
        for (px_name, x, y) in [("corner", 0, 0), ("center", 32, 32), ("far", 63, 63)] {
            let got = read_rgba8(fb, rgba_pitch as usize, x, y);
            assert_eq!(
                got, expected,
                "churn iter {iter} {px_name} pixel mismatch: got={got:?} exp={expected:?}"
            );
        }

        for rid in [rgba_tex, bc7_tex, rt_tex, rgba_up, bc7_up, cb_id, rb_id] {
            env.exec.destroy_resource(rid);
        }

        if iter == 7 {
            let _ = env.exec.wait_all_pending_submissions();
            let stats = env.exec.ring_retirement_stats();
            warmup_slabs = stats.active_slab_count;
            warmup_slab_bytes = stats.resident_slab_bytes;
            assert_eq!(
                env.exec.tracked_allocated_bytes(),
                baseline_tracked,
                "churn iter {iter}: leaked tracked bytes after warmup"
            );
        }
    }

    let _ = env.exec.wait_all_pending_submissions();
    let final_stats = env.exec.ring_retirement_stats();
    let final_tracked = env.exec.tracked_allocated_bytes();
    eprintln!(
        "[entry425] churn 128 cycles PASS: tracked={final_tracked} (baseline={baseline_tracked}) \
         slabs={} (warmup={warmup_slabs}) slab_bytes={} (warmup={warmup_slab_bytes}) \
         pending_destroys={} pending_slab_retires={}",
        final_stats.active_slab_count,
        final_stats.resident_slab_bytes,
        final_stats.pending_res_destroys,
        final_stats.pending_slab_retires,
    );
    assert_eq!(
        final_tracked, baseline_tracked,
        "resource churn leaked tracked bytes: baseline={baseline_tracked} final={final_tracked}"
    );
    assert_eq!(final_stats.pending_res_destroys, 0);
    assert_eq!(final_stats.pending_slab_retires, 0);
    assert!(
        final_stats.active_slab_count <= warmup_slabs,
        "slab count grew after warmup: warmup={warmup_slabs} final={}",
        final_stats.active_slab_count
    );
    assert!(
        final_stats.resident_slab_bytes <= warmup_slab_bytes,
        "resident slab bytes grew after warmup: warmup={warmup_slab_bytes} final={}",
        final_stats.resident_slab_bytes
    );
}
