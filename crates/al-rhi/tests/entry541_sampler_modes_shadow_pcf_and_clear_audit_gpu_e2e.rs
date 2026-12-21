//! Entry #541: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. All 5 sampler address modes (`WRAP`, `MIRROR`, `CLAMP`, `BORDER` with transparent black,
//!    opaque black, opaque white, and custom RGBA border color when supported, plus `MIRROR_ONCE`),
//!    `min_lod`/`max_lod` clamping, `mip_lod_bias`, point vs linear filtering, and `16x`
//!    anisotropic filtering across `cs_6_6` and `ps_6_6`.
//! 2. Two-pass `D32_FLOAT` shadow map with `SamplerComparisonState` (`SampleCmpLevelZero`),
//!    exercising `LESS` and `GREATER` comparison functions at lit, shadowed, and exact PCF
//!    penumbra boundary texels.
//! 3. Partial-box `ClearTextureRegion` (`dst_box: Some(...)`) across a format matrix covering
//!    `B8G8R8A8_UNORM`, `B8G8R8X8_UNORM`, `R8G8B8A8_UNORM_SRGB`, `B8G8R8A8_UNORM_SRGB`,
//!    `R10G10B10A2_UNORM`, `R16G16B16A16_FLOAT`, `R32G32_FLOAT`, `R8G8_UNORM`, `R8_UNORM`,
//!    `A8_UNORM`, and `R9G9B9E5_SHAREDEXP`, checking both inside-box cleared values and
//!    untouched outside-box values with zero resource/slab leaks on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R8G8_UNORM: u32 = 49;
const DXGI_FORMAT_R8_UNORM: u32 = 61;
const DXGI_FORMAT_A8_UNORM: u32 = 65;
const DXGI_FORMAT_R9G9B9E5_SHAREDEXP: u32 = 67;
const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
const DXGI_FORMAT_B8G8R8X8_UNORM: u32 = 88;
const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_GREATER: u32 = 5;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT: u32 = 0x14;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_FILTER_ANISOTROPIC: u32 = 0x55;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR: u32 = 0x95;

const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
const D3D12_TEXTURE_ADDRESS_MODE_MIRROR: u32 = 2;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_ADDRESS_MODE_BORDER: u32 = 4;
const D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE: u32 = 5;

const VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK: u32 = 0;
const VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK: u32 = 2;
const VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE: u32 = 4;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry541")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry541_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
    custom_border_color: bool,
    sampler_anisotropy: bool,
    max_sampler_anisotropy: f32,
    max_sampler_lod_bias: f32,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry541 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        custom_border_color: info.custom_border_color,
        sampler_anisotropy: vk_dev.supports_sampler_anisotropy(),
        max_sampler_anisotropy: vk_dev.max_sampler_anisotropy(),
        max_sampler_lod_bias: vk_dev.max_sampler_lod_bias(),
    };
    eprintln!(
        "[entry541] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} custom_border={} aniso={} (max={:.1}) max_bias={:.1}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.custom_border_color,
        caps.sampler_anisotropy,
        caps.max_sampler_anisotropy,
        caps.max_sampler_lod_bias,
    );
    let cache_dir = temp_cache_dir(label);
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
    let (opt1, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).unwrap_or_else(|e| {
        panic!("second optimize_spirv_with_stats failed for {source_name}: {e:?}")
    });
    assert_eq!(opt1, opt2, "{source_name}: optimizer must be idempotent");
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt1, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32, space: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == space)
        .unwrap_or_else(|| {
            panic!("missing binding kind={kind} reg={reg} space={space} in {bindings:?}")
        })
        .spirv_binding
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

#[allow(clippy::too_many_arguments)]
fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings,
        vs_inputs,
        input_elements,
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
        dst_blend: [1; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: u32::from(rtv_format != 0),
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn storage_slot(
    stages: u32,
    spirv_binding: u32,
    kind: u32,
    res_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn tex_srv_slot(
    stages: u32,
    spirv_binding: u32,
    res_id: u64,
    dxgi_format: u32,
    mip_levels: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id: res_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn sampler_slot(
    stages: u32,
    spirv_binding: u32,
    filter: u32,
    addr: u32,
    mip_lod_bias: f32,
    max_anisotropy: u32,
    comparison_func: u32,
    border_color: u32,
    custom_border_rgba: Option<[f32; 4]>,
    min_lod: f32,
    max_lod: f32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u: addr,
            address_v: addr,
            address_w: addr,
            mip_lod_bias,
            max_anisotropy,
            comparison_func,
            border_color,
            custom_border_rgba,
            min_lod,
            max_lod,
        },
    }
}

fn assert_zero_leaks(exec: &mut D3d12VkExecutor, ids: &[u64]) {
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

    assert_eq!(exec.recycled_slab_stats(), (0, 0));
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    debug_assert!(align.is_power_of_two());
    (val + (align - 1)) & !(align - 1)
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    &readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn read_vec4_f32(bytes: &[u8], idx: usize) -> [f32; 4] {
    let base = idx * 16;
    [
        f32::from_le_bytes(bytes[base..base + 4].try_into().unwrap()),
        f32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap()),
        f32::from_le_bytes(bytes[base + 8..base + 12].try_into().unwrap()),
        f32::from_le_bytes(bytes[base + 12..base + 16].try_into().unwrap()),
    ]
}

fn assert_vec4_near(got: [f32; 4], exp: [f32; 4], tol: f32, msg: &str) {
    for c in 0..4 {
        assert!(
            (got[c] - exp[c]).abs() <= tol,
            "{msg}: channel {c} got={got:?} exp={exp:?} tol={tol}"
        );
    }
}

fn linear_to_srgb_byte(c: f32) -> u8 {
    let clamped = c.clamp(0.0, 1.0);
    let s = if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = i32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        (sign << 31) | (0xFF << 23) | (mant << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

fn pack_solid_rgba8_mip(width: u32, height: u32, color: [u8; 4]) -> (Vec<u8>, u32) {
    let pitch = align_up_u32(width * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let mut bytes = vec![0u8; (pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let off = (y * pitch + x * 4) as usize;
            bytes[off..off + 4].copy_from_slice(&color);
        }
    }
    (bytes, pitch)
}

// ============================================================================
// Test 1: All 5 sampler address modes, border colors, LOD clamp/bias,
//         point vs linear filtering, and 16x anisotropic filtering.
// ============================================================================

#[test]
fn entry541_sampler_address_border_lod_and_aniso_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("sampler_modes") else {
        return;
    };

    const TEX_ADDR: u64 = 541_101;
    const TEX_MIP: u64 = 541_102;
    const TEX_ANISO: u64 = 541_103;
    const RT_BIAS: u64 = 541_104;
    const RB_BIAS: u64 = 541_105;
    const RT_ANISO: u64 = 541_106;
    const RB_ANISO: u64 = 541_107;
    const OUT_ADDR: u64 = 541_108;
    const RB_ADDR: u64 = 541_109;
    const OUT_LOD: u64 = 541_110;
    const RB_LOD: u64 = 541_111;

    const UP_ADDR: u64 = 541_130;
    const UP_MIP_BASE: u64 = 541_140;
    const UP_ANISO_BASE: u64 = 541_150;

    const PSO_CS_ADDR: u64 = 541_120;
    const PSO_CS_LOD: u64 = 541_121;
    const PSO_GFX_BIAS: u64 = 541_122;
    const PSO_GFX_ANISO: u64 = 541_123;

    // 4x4 RGBA8 address/filter test texture.
    let addr_pitch = align_up_u32(4 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let mut addr_bytes = vec![0u8; (addr_pitch * 4) as usize];
    let row_colors: [[[u8; 4]; 4]; 4] = [
        [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ],
        [
            [0, 255, 255, 255],
            [255, 0, 255, 255],
            [255, 255, 255, 255],
            [128, 128, 128, 255],
        ],
        [
            [255, 128, 0, 255],
            [128, 0, 255, 255],
            [0, 128, 255, 255],
            [128, 255, 0, 255],
        ],
        [
            [64, 0, 0, 255],
            [0, 64, 0, 255],
            [0, 0, 64, 255],
            [64, 64, 64, 255],
        ],
    ];
    for (y, row) in row_colors.iter().enumerate() {
        for (x, px) in row.iter().enumerate() {
            let off = y * (addr_pitch as usize) + x * 4;
            addr_bytes[off..off + 4].copy_from_slice(px);
        }
    }

    // 8x8 RGBA8 4-mip chain: mip0=Red, mip1=Green, mip2=Blue, mip3=Yellow.
    let mip_data = [
        (8u32, pack_solid_rgba8_mip(8, 8, [255, 0, 0, 255])),
        (4u32, pack_solid_rgba8_mip(4, 4, [0, 255, 0, 255])),
        (2u32, pack_solid_rgba8_mip(2, 2, [0, 0, 255, 255])),
        (1u32, pack_solid_rgba8_mip(1, 1, [255, 255, 0, 255])),
    ];

    // 64x64 RGBA8 7-mip chain for 16x anisotropy separation:
    // mip 0..=2 = Blue, mip 3 = Cyan, mip 4..=6 = Green.
    let aniso_colors: [[u8; 4]; 7] = [
        [0, 0, 255, 255],
        [0, 0, 255, 255],
        [0, 0, 255, 255],
        [0, 255, 255, 255],
        [0, 255, 0, 255],
        [0, 255, 0, 255],
        [0, 255, 0, 255],
    ];
    let aniso_data: Vec<(u32, Vec<u8>, u32)> = aniso_colors
        .iter()
        .enumerate()
        .map(|(mip, &col)| {
            let dim = (64u32 >> mip).max(1);
            let (bytes, pitch) = pack_solid_rgba8_mip(dim, dim, col);
            (dim, bytes, pitch)
        })
        .collect();

    let addr_out_bytes: u64 = 24 * 16;
    let lod_out_bytes: u64 = 12 * 16;
    let rt_pitch = align_up_u32(16 * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_bytes = u64::from(rt_pitch) * 16;

    let mut resources = vec![
        make_tex2d_spec(TEX_ADDR, 4, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
        make_tex2d_spec(TEX_MIP, 8, 8, 4, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
        make_tex2d_spec(
            TEX_ANISO,
            64,
            64,
            7,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            RT_BIAS,
            16,
            16,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(RB_BIAS, rt_rb_bytes, false, true),
        make_tex2d_spec(
            RT_ANISO,
            16,
            16,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(RB_ANISO, rt_rb_bytes, false, true),
        make_buffer_spec(OUT_ADDR, addr_out_bytes, false, false),
        make_buffer_spec(RB_ADDR, addr_out_bytes, false, true),
        make_buffer_spec(OUT_LOD, lod_out_bytes, false, false),
        make_buffer_spec(RB_LOD, lod_out_bytes, false, true),
        make_buffer_spec(UP_ADDR, addr_bytes.len() as u64, true, false),
    ];
    let mut upload_slices: Vec<(u64, &[u8])> = vec![(UP_ADDR, addr_bytes.as_slice())];
    for (mip, (_dim, (bytes, _pitch))) in mip_data.iter().enumerate() {
        let up_id = UP_MIP_BASE + mip as u64;
        resources.push(make_buffer_spec(up_id, bytes.len() as u64, true, false));
        upload_slices.push((up_id, bytes.as_slice()));
    }
    for (mip, (_dim, bytes, _pitch)) in aniso_data.iter().enumerate() {
        let up_id = UP_ANISO_BASE + mip as u64;
        resources.push(make_buffer_spec(up_id, bytes.len() as u64, true, false));
        upload_slices.push((up_id, bytes.as_slice()));
    }
    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    // Compile shaders.
    let cs_addr_hlsl = r#"
Texture2D<float4> gTex : register(t0);
SamplerState sWrap : register(s0);
SamplerState sMirror : register(s1);
SamplerState sClamp : register(s2);
SamplerState sBorderTrans : register(s3);
SamplerState sBorderBlack : register(s4);
SamplerState sBorderWhite : register(s5);
SamplerState sBorderCustom : register(s6);
SamplerState sMirrorOnce : register(s7);
SamplerState sLinearClamp : register(s8);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(1, 1, 1)]
void CS_Main(uint3 tid : SV_DispatchThreadID) {
    // WRAP (u wraps +1.125 -> 0.125, -0.125 -> 0.875, v wraps 1.125 -> 0.125)
    gOut[0] = gTex.SampleLevel(sWrap, float2(1.125, 0.125), 0);
    gOut[1] = gTex.SampleLevel(sWrap, float2(-0.125, 0.125), 0);
    gOut[2] = gTex.SampleLevel(sWrap, float2(0.125, 1.125), 0);

    // MIRROR (1.125 -> 0.875, -0.125 -> 0.125, 2.125 -> 0.125)
    gOut[3] = gTex.SampleLevel(sMirror, float2(1.125, 0.125), 0);
    gOut[4] = gTex.SampleLevel(sMirror, float2(-0.125, 0.125), 0);
    gOut[5] = gTex.SampleLevel(sMirror, float2(2.125, 0.125), 0);

    // CLAMP (1.5 -> 0.875, -0.5 -> 0.125, v=1.5 -> row 3)
    gOut[6] = gTex.SampleLevel(sClamp, float2(1.5, 0.125), 0);
    gOut[7] = gTex.SampleLevel(sClamp, float2(-0.5, 0.125), 0);
    gOut[8] = gTex.SampleLevel(sClamp, float2(0.125, 1.5), 0);

    // BORDER variants outside [0, 1]
    gOut[9]  = gTex.SampleLevel(sBorderTrans, float2(1.5, 0.125), 0);
    gOut[10] = gTex.SampleLevel(sBorderBlack, float2(-0.5, 0.125), 0);
    gOut[11] = gTex.SampleLevel(sBorderWhite, float2(0.125, 1.5), 0);
    gOut[12] = gTex.SampleLevel(sBorderCustom, float2(0.125, -0.5), 0);
    // Inside [0, 1] still samples texel normally.
    gOut[13] = gTex.SampleLevel(sBorderWhite, float2(0.375, 0.125), 0);

    // MIRROR_ONCE (-0.125 -> 0.125, -0.625 -> 0.625, -1.5 -> 1.0 clamp, +1.5 -> 1.0 clamp)
    gOut[14] = gTex.SampleLevel(sMirrorOnce, float2(-0.125, 0.125), 0);
    gOut[15] = gTex.SampleLevel(sMirrorOnce, float2(-0.625, 0.125), 0);
    gOut[16] = gTex.SampleLevel(sMirrorOnce, float2(-1.5, 0.125), 0);
    gOut[17] = gTex.SampleLevel(sMirrorOnce, float2(1.5, 0.125), 0);

    // Point vs Linear filtering at boundary between texel 0 (Red) and texel 1 (Green): u=0.25.
    gOut[18] = gTex.SampleLevel(sClamp, float2(0.25, 0.125), 0);
    gOut[19] = gTex.SampleLevel(sLinearClamp, float2(0.25, 0.125), 0);
}
"#;
    let (cs_addr_spv, cs_addr_binds) = compile_hlsl_opt(
        "entry541_cs_addr.hlsl",
        cs_addr_hlsl,
        "CS_Main",
        "cs_6_6",
        0,
    );

    let cs_lod_hlsl = r#"
Texture2D<float4> gMip : register(t0);
SamplerState sFull : register(s0);
SamplerState sMin2 : register(s1);
SamplerState sMax1 : register(s2);
SamplerState sPin2 : register(s3);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(1, 1, 1)]
void CS_Main(uint3 tid : SV_DispatchThreadID) {
    gOut[0] = gMip.SampleLevel(sFull, float2(0.5, 0.5), 0.0);
    gOut[1] = gMip.SampleLevel(sFull, float2(0.5, 0.5), 1.0);
    gOut[2] = gMip.SampleLevel(sFull, float2(0.5, 0.5), 2.0);
    gOut[3] = gMip.SampleLevel(sFull, float2(0.5, 0.5), 3.0);

    gOut[4] = gMip.SampleLevel(sMin2, float2(0.5, 0.5), 0.0);
    gOut[5] = gMip.SampleLevel(sMin2, float2(0.5, 0.5), 3.0);

    gOut[6] = gMip.SampleLevel(sMax1, float2(0.5, 0.5), 0.0);
    gOut[7] = gMip.SampleLevel(sMax1, float2(0.5, 0.5), 3.0);

    gOut[8] = gMip.SampleLevel(sPin2, float2(0.5, 0.5), 0.0);
    gOut[9] = gMip.SampleLevel(sPin2, float2(0.5, 0.5), 3.0);
}
"#;
    let (cs_lod_spv, cs_lod_binds) =
        compile_hlsl_opt("entry541_cs_lod.hlsl", cs_lod_hlsl, "CS_Main", "cs_6_6", 0);

    let vs_fs_tri_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
};
VSOut VS_Main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;
    let (vs_fs_spv, vs_fs_binds) = compile_hlsl_opt(
        "entry541_vs_fs.hlsl",
        vs_fs_tri_hlsl,
        "VS_Main",
        "vs_6_6",
        0,
    );

    let ps_bias_hlsl = r#"
Texture2D<float4> gMip : register(t0);
SamplerState sBias0 : register(s0);
SamplerState sBiasP1 : register(s1);
SamplerState sBiasP2 : register(s2);
SamplerState sBiasM1 : register(s3);

float4 PS_Main(float4 sv_pos : SV_Position) : SV_Target0 {
    float2 uv2 = (sv_pos.xy / 16.0) * 2.0;
    float2 uv4 = (sv_pos.xy / 16.0) * 4.0;
    int px = int(sv_pos.x);
    if (px < 4) {
        return gMip.Sample(sBias0, uv2);
    } else if (px < 8) {
        return gMip.Sample(sBiasP1, uv2);
    } else if (px < 12) {
        return gMip.Sample(sBiasP2, uv2);
    } else {
        return gMip.Sample(sBiasM1, uv4);
    }
}
"#;
    let (ps_bias_spv, ps_bias_binds) = compile_hlsl_opt(
        "entry541_ps_bias.hlsl",
        ps_bias_hlsl,
        "PS_Main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let ps_aniso_hlsl = r#"
Texture2D<float4> gAniso : register(t0);
SamplerState sIso : register(s0);
SamplerState sAniso16 : register(s1);

float4 PS_Main(float4 sv_pos : SV_Position) : SV_Target0 {
    float2 uv = float2((sv_pos.x / 16.0) * 8.0, (sv_pos.y / 16.0) * 0.25);
    if (int(sv_pos.x) < 8) {
        return gAniso.Sample(sIso, uv);
    } else {
        return gAniso.Sample(sAniso16, uv);
    }
}
"#;
    let (ps_aniso_spv, ps_aniso_binds) = compile_hlsl_opt(
        "entry541_ps_aniso.hlsl",
        ps_aniso_hlsl,
        "PS_Main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_CS_ADDR,
            cs_spirv: cs_addr_spv,
            bindings: cs_addr_binds.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_CS_LOD,
            cs_spirv: cs_lod_spv,
            bindings: cs_lod_binds.clone(),
        },
    ];

    let mut bias_all_binds = vs_fs_binds.clone();
    bias_all_binds.extend(ps_bias_binds.clone());
    let mut aniso_all_binds = vs_fs_binds;
    aniso_all_binds.extend(ps_aniso_binds.clone());

    let gfx_psos = vec![
        default_gfx_pso(
            PSO_GFX_BIAS,
            vs_fs_spv.clone(),
            Some(ps_bias_spv),
            bias_all_binds,
            Vec::new(),
            Vec::new(),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            0,
        ),
        default_gfx_pso(
            PSO_GFX_ANISO,
            vs_fs_spv,
            Some(ps_aniso_spv),
            aniso_all_binds,
            Vec::new(),
            Vec::new(),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            0,
        ),
    ];

    let custom_rgba = [0.25f32, 0.75, 0.5, 0.8];
    let mut cmds: Vec<D3d12ExecCommand> = vec![D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: TEX_ADDR,
        dst_mip: 0,
        dst_array_slice: 0,
        dst_x: 0,
        dst_y: 0,
        dst_z: 0,
        src_buf_id: UP_ADDR,
        src_offset: 0,
        row_pitch: addr_pitch,
        width: 4,
        height: 4,
        depth: 1,
    }];
    for (mip, (dim, (_bytes, pitch))) in mip_data.iter().enumerate() {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_MIP,
            dst_mip: mip as u32,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_MIP_BASE + mip as u64,
            src_offset: 0,
            row_pitch: *pitch,
            width: *dim,
            height: *dim,
            depth: 1,
        });
    }
    for (mip, (dim, _bytes, pitch)) in aniso_data.iter().enumerate() {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_ANISO,
            dst_mip: mip as u32,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_ANISO_BASE + mip as u64,
            src_offset: 0,
            row_pitch: *pitch,
            width: *dim,
            height: *dim,
            depth: 1,
        });
    }
    for tex in [TEX_ADDR, TEX_MIP, TEX_ANISO] {
        cmds.push(D3d12ExecCommand::ResourceBarrier {
            resource_id: tex,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        });
    }

    // Dispatch 1: address modes, border colors, point vs linear.
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_CS_ADDR,
        bindings: vec![
            tex_srv_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_addr_binds, 1, 0, 0),
                TEX_ADDR,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                1,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_addr_binds, 3, 0, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                None,
                0.0,
                1000.0,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_addr_binds, 3, 1, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                None,
                0.0,
                1000.0,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_addr_binds, 3, 2, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                None,
                0.0,
                1000.0,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_addr_binds, 3, 3, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                None,
                0.0,
                1000.0,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_addr_binds, 3, 4, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
                None,
                0.0,
                1000.0,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_addr_binds, 3, 5, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
                None,
                0.0,
                1000.0,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_addr_binds, 3, 6, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
                Some(custom_rgba),
                0.0,
                1000.0,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_addr_binds, 3, 7, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                None,
                0.0,
                1000.0,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_addr_binds, 3, 8, 0),
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                None,
                0.0,
                1000.0,
            ),
            storage_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_addr_binds, 4, 0, 0),
                4,
                OUT_ADDR,
                addr_out_bytes,
            ),
        ],
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: RB_ADDR,
        dst_offset: 0,
        src_id: OUT_ADDR,
        src_offset: 0,
        num_bytes: addr_out_bytes,
    });

    // Dispatch 2: min_lod / max_lod clamping.
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: PSO_CS_LOD,
        bindings: vec![
            tex_srv_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_lod_binds, 1, 0, 0),
                TEX_MIP,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                4,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_lod_binds, 3, 0, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                0,
                None,
                0.0,
                3.0,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_lod_binds, 3, 1, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                0,
                None,
                2.0,
                3.0,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_lod_binds, 3, 2, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                0,
                None,
                0.0,
                1.0,
            ),
            sampler_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_lod_binds, 3, 3, 0),
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                0,
                None,
                2.0,
                2.0,
            ),
            storage_slot(
                SHADER_STAGE_COMPUTE_BIT,
                find_binding(&cs_lod_binds, 4, 0, 0),
                4,
                OUT_LOD,
                lod_out_bytes,
            ),
        ],
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: RB_LOD,
        dst_offset: 0,
        src_id: OUT_LOD,
        src_offset: 0,
        num_bytes: lod_out_bytes,
    });

    // Graphics Pass 1: mip_lod_bias in ps_6_6.
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(RT_BIAS, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: RT_BIAS,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 0.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, 16.0, 16.0, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_GFX_BIAS,
        bindings: vec![
            tex_srv_slot(
                SHADER_STAGE_PIXEL_BIT,
                find_binding(&ps_bias_binds, 1, 0, 0),
                TEX_MIP,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                4,
            ),
            sampler_slot(
                SHADER_STAGE_PIXEL_BIT,
                find_binding(&ps_bias_binds, 3, 0, 0),
                D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                0,
                None,
                0.0,
                3.0,
            ),
            sampler_slot(
                SHADER_STAGE_PIXEL_BIT,
                find_binding(&ps_bias_binds, 3, 1, 0),
                D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                1.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                0,
                None,
                0.0,
                3.0,
            ),
            sampler_slot(
                SHADER_STAGE_PIXEL_BIT,
                find_binding(&ps_bias_binds, 3, 2, 0),
                D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                2.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                0,
                None,
                0.0,
                3.0,
            ),
            sampler_slot(
                SHADER_STAGE_PIXEL_BIT,
                find_binding(&ps_bias_binds, 3, 3, 0),
                D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                -1.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                0,
                None,
                0.0,
                3.0,
            ),
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_BIAS,
        dst_offset: 0,
        row_pitch: rt_pitch,
        width: 16,
        height: 16,
        src_tex_id: RT_BIAS,
        src_mip: 0,
        src_array_slice: 0,
    });

    // Graphics Pass 2: isotropic vs 16x anisotropic filtering in ps_6_6.
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(RT_ANISO, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: RT_ANISO,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 0.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_GFX_ANISO,
        bindings: vec![
            tex_srv_slot(
                SHADER_STAGE_PIXEL_BIT,
                find_binding(&ps_aniso_binds, 1, 0, 0),
                TEX_ANISO,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                7,
            ),
            sampler_slot(
                SHADER_STAGE_PIXEL_BIT,
                find_binding(&ps_aniso_binds, 3, 0, 0),
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                0.0,
                1,
                D3D12_COMPARISON_FUNC_NEVER,
                0,
                None,
                0.0,
                6.0,
            ),
            sampler_slot(
                SHADER_STAGE_PIXEL_BIT,
                find_binding(&ps_aniso_binds, 3, 1, 0),
                D3D12_FILTER_ANISOTROPIC,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                0.0,
                16,
                D3D12_COMPARISON_FUNC_NEVER,
                0,
                None,
                0.0,
                6.0,
            ),
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_ANISO,
        dst_offset: 0,
        row_pitch: rt_pitch,
        width: 16,
        height: 16,
        src_tex_id: RT_ANISO,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &upload_slices,
            &[
                (RB_ADDR, addr_out_bytes as usize),
                (RB_LOD, lod_out_bytes as usize),
                (RB_BIAS, rt_rb_bytes as usize),
                (RB_ANISO, rt_rb_bytes as usize),
            ],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry541 sampler_modes batch");

    let addr_rb = find_rb(&batch.readback_buffers, RB_ADDR);
    let red = [1.0, 0.0, 0.0, 1.0];
    let green = [0.0, 1.0, 0.0, 1.0];
    let blue = [0.0, 0.0, 1.0, 1.0];
    let yellow = [1.0, 1.0, 0.0, 1.0];
    let dark_red = [64.0 / 255.0, 0.0, 0.0, 1.0];
    let tol = 0.015;

    // WRAP
    assert_vec4_near(read_vec4_f32(addr_rb, 0), red, tol, "WRAP u=1.125");
    assert_vec4_near(read_vec4_f32(addr_rb, 1), yellow, tol, "WRAP u=-0.125");
    assert_vec4_near(read_vec4_f32(addr_rb, 2), red, tol, "WRAP v=1.125");

    // MIRROR
    assert_vec4_near(read_vec4_f32(addr_rb, 3), yellow, tol, "MIRROR u=1.125");
    assert_vec4_near(read_vec4_f32(addr_rb, 4), red, tol, "MIRROR u=-0.125");
    assert_vec4_near(read_vec4_f32(addr_rb, 5), red, tol, "MIRROR u=2.125");

    // CLAMP
    assert_vec4_near(read_vec4_f32(addr_rb, 6), yellow, tol, "CLAMP u=1.5");
    assert_vec4_near(read_vec4_f32(addr_rb, 7), red, tol, "CLAMP u=-0.5");
    assert_vec4_near(read_vec4_f32(addr_rb, 8), dark_red, tol, "CLAMP v=1.5");

    // BORDER
    assert_vec4_near(
        read_vec4_f32(addr_rb, 9),
        [0.0, 0.0, 0.0, 0.0],
        tol,
        "BORDER transparent black",
    );
    assert_vec4_near(
        read_vec4_f32(addr_rb, 10),
        [0.0, 0.0, 0.0, 1.0],
        tol,
        "BORDER opaque black",
    );
    assert_vec4_near(
        read_vec4_f32(addr_rb, 11),
        [1.0, 1.0, 1.0, 1.0],
        tol,
        "BORDER opaque white",
    );
    if caps.custom_border_color {
        assert_vec4_near(
            read_vec4_f32(addr_rb, 12),
            custom_rgba,
            tol,
            "BORDER custom RGBA",
        );
    } else {
        assert_vec4_near(
            read_vec4_f32(addr_rb, 12),
            [0.0, 0.0, 0.0, 1.0],
            tol,
            "BORDER custom fallback opaque black",
        );
    }
    assert_vec4_near(
        read_vec4_f32(addr_rb, 13),
        green,
        tol,
        "BORDER inside [0,1]",
    );

    // MIRROR_ONCE
    assert_vec4_near(read_vec4_f32(addr_rb, 14), red, tol, "MIRROR_ONCE u=-0.125");
    assert_vec4_near(
        read_vec4_f32(addr_rb, 15),
        blue,
        tol,
        "MIRROR_ONCE u=-0.625",
    );
    assert_vec4_near(
        read_vec4_f32(addr_rb, 16),
        yellow,
        tol,
        "MIRROR_ONCE u=-1.5",
    );
    assert_vec4_near(
        read_vec4_f32(addr_rb, 17),
        yellow,
        tol,
        "MIRROR_ONCE u=+1.5",
    );

    // Point vs Linear at u=0.25 between Red and Green.
    let pt_val = read_vec4_f32(addr_rb, 18);
    let is_pure_red = pt_val[0] > 0.99 && pt_val[1] < 0.01;
    let is_pure_green = pt_val[1] > 0.99 && pt_val[0] < 0.01;
    assert!(
        is_pure_red || is_pure_green,
        "point filter at boundary must pick single texel, got {pt_val:?}"
    );
    assert_vec4_near(
        read_vec4_f32(addr_rb, 19),
        [0.5, 0.5, 0.0, 1.0],
        0.03,
        "linear filter at boundary",
    );

    // min_lod / max_lod clamping.
    let lod_rb = find_rb(&batch.readback_buffers, RB_LOD);
    assert_vec4_near(read_vec4_f32(lod_rb, 0), red, tol, "LOD full 0");
    assert_vec4_near(read_vec4_f32(lod_rb, 1), green, tol, "LOD full 1");
    assert_vec4_near(read_vec4_f32(lod_rb, 2), blue, tol, "LOD full 2");
    assert_vec4_near(read_vec4_f32(lod_rb, 3), yellow, tol, "LOD full 3");
    assert_vec4_near(
        read_vec4_f32(lod_rb, 4),
        blue,
        tol,
        "LOD min=2 clamps 0 -> 2",
    );
    assert_vec4_near(read_vec4_f32(lod_rb, 5), yellow, tol, "LOD min=2 allows 3");
    assert_vec4_near(read_vec4_f32(lod_rb, 6), red, tol, "LOD max=1 allows 0");
    assert_vec4_near(
        read_vec4_f32(lod_rb, 7),
        green,
        tol,
        "LOD max=1 clamps 3 -> 1",
    );
    assert_vec4_near(
        read_vec4_f32(lod_rb, 8),
        blue,
        tol,
        "LOD pin=2 clamps 0 -> 2",
    );
    assert_vec4_near(
        read_vec4_f32(lod_rb, 9),
        blue,
        tol,
        "LOD pin=2 clamps 3 -> 2",
    );

    // mip_lod_bias in ps_6_6 (sample interior pixels of each 4-px vertical strip at y=8).
    let bias_rb = find_rb(&batch.readback_buffers, RB_BIAS);
    let read_px = |buf: &[u8], x: usize, y: usize| -> [f32; 4] {
        let off = y * (rt_pitch as usize) + x * 16;
        read_vec4_f32(&buf[off..], 0)
    };
    assert_vec4_near(read_px(bias_rb, 2, 8), red, tol, "mip_lod_bias 0.0 -> mip0");
    assert_vec4_near(
        read_px(bias_rb, 6, 8),
        green,
        tol,
        "mip_lod_bias +1.0 -> mip1",
    );
    assert_vec4_near(
        read_px(bias_rb, 10, 8),
        blue,
        tol,
        "mip_lod_bias +2.0 -> mip2",
    );
    assert_vec4_near(
        read_px(bias_rb, 14, 8),
        red,
        tol,
        "mip_lod_bias -1.0 -> mip0",
    );

    // Isotropic vs 16x anisotropic filtering.
    let aniso_rb = find_rb(&batch.readback_buffers, RB_ANISO);
    let iso_px = read_px(aniso_rb, 4, 8);
    let aniso_px = read_px(aniso_rb, 12, 8);
    assert_vec4_near(iso_px, green, 0.05, "isotropic high-aspect selects mip 5");
    if caps.sampler_anisotropy && caps.max_sampler_anisotropy >= 16.0 {
        assert_vec4_near(
            aniso_px,
            blue,
            0.05,
            "16x anisotropic selects sharper mip <= 2",
        );
    } else {
        assert_vec4_near(
            aniso_px,
            green,
            0.05,
            "aniso disabled fallback matches isotropic",
        );
    }

    eprintln!(
        "[entry541 PASS] sampler_modes on `{}`: 5 address modes, 4 border modes (custom={}), point/linear, min/max LOD, bias, aniso16 (iso={iso_px:?} aniso={aniso_px:?})",
        caps.device_name, caps.custom_border_color
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Two-pass D32_FLOAT shadow map with SamplerComparisonState PCF
//         (LESS and GREATER, lit, shadowed, and exact boundary penumbra).
// ============================================================================

#[test]
fn entry541_shadow_map_pcf_comparison_sampler_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("shadow_pcf") else {
        return;
    };

    const SHADOW_TEX: u64 = 541_201;
    const VB_OCC: u64 = 541_202;
    const RT_OUT: u64 = 541_203;
    const RB_OUT: u64 = 541_204;
    const RT_PCF: u64 = 541_205;
    const RB_PCF: u64 = 541_206;

    const PSO_SHADOW_DEPTH: u64 = 541_220;
    const PSO_SHADOW_CMP: u64 = 541_221;
    const PSO_SHADOW_PCF: u64 = 541_222;

    let all_ids = [SHADOW_TEX, VB_OCC, RT_OUT, RB_OUT, RT_PCF, RB_PCF];

    // Left-half occluder quad at z = 0.40 covering x in [0, 16) of 32x32 shadow map.
    let occ_verts: [[f32; 3]; 6] = [
        [-1.0, -1.0, 0.40],
        [0.0, -1.0, 0.40],
        [0.0, 1.0, 0.40],
        [-1.0, -1.0, 0.40],
        [0.0, 1.0, 0.40],
        [-1.0, 1.0, 0.40],
    ];
    let mut vb_bytes = Vec::with_capacity(occ_verts.len() * 12);
    for v in &occ_verts {
        for &c in v {
            vb_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }

    let out_pitch = align_up_u32(32 * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let out_rb_bytes = u64::from(out_pitch) * 32;
    let pcf_pitch = align_up_u32(4 * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let pcf_rb_bytes = u64::from(pcf_pitch);

    let resources = [
        make_tex2d_spec(SHADOW_TEX, 32, 32, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(VB_OCC, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            RT_OUT,
            32,
            32,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(RB_OUT, out_rb_bytes, false, true),
        make_tex2d_spec(RT_PCF, 4, 1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, false, true),
        make_buffer_spec(RB_PCF, pcf_rb_bytes, false, true),
    ];

    let vs_depth_hlsl = r#"
struct VSIn {
    float3 pos : POSITION;
};
float4 VS_Main(VSIn v) : SV_Position {
    return float4(v.pos, 1.0);
}
"#;
    let (vs_depth_spv, _) = compile_hlsl_opt(
        "entry541_vs_depth.hlsl",
        vs_depth_hlsl,
        "VS_Main",
        "vs_6_6",
        0,
    );

    let vs_fs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
};
VSOut VS_Main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;
    let (vs_fs_spv, _) = compile_hlsl_opt(
        "entry541_vs_shadow_fs.hlsl",
        vs_fs_hlsl,
        "VS_Main",
        "vs_6_6",
        0,
    );

    let ps_cmp_hlsl = r#"
Texture2D<float> gShadow : register(t0);
SamplerComparisonState gCmpLess : register(s0);
SamplerComparisonState gCmpGreater : register(s1);

float4 PS_Main(float4 sv_pos : SV_Position) : SV_Target0 {
    float2 uv = sv_pos.xy / 32.0;
    float less_lit = gShadow.SampleCmpLevelZero(gCmpLess, uv, 0.25);
    float less_mid = gShadow.SampleCmpLevelZero(gCmpLess, uv, 0.70);
    float gtr_lit  = gShadow.SampleCmpLevelZero(gCmpGreater, uv, 0.25);
    float gtr_mid  = gShadow.SampleCmpLevelZero(gCmpGreater, uv, 0.70);
    return float4(less_lit, less_mid, gtr_lit, gtr_mid);
}
"#;
    let (ps_cmp_spv, ps_cmp_binds) = compile_hlsl_opt(
        "entry541_ps_shadow_cmp.hlsl",
        ps_cmp_hlsl,
        "PS_Main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let ps_pcf_hlsl = r#"
Texture2D<float> gShadow : register(t0);
SamplerComparisonState gCmpLess : register(s0);
SamplerComparisonState gCmpGreater : register(s1);

float4 PS_Main(float4 sv_pos : SV_Position) : SV_Target0 {
    int idx = int(sv_pos.x);
    // Boundary between texel 15 (center 15.5, depth 0.40) and texel 16 (center 16.5, depth 1.0).
    float u = (15.75 + 0.25 * float(idx)) / 32.0;
    float2 uv = float2(u, 0.5);
    float less_mid = gShadow.SampleCmpLevelZero(gCmpLess, uv, 0.70);
    float gtr_mid  = gShadow.SampleCmpLevelZero(gCmpGreater, uv, 0.70);
    float less_lit = gShadow.SampleCmpLevelZero(gCmpLess, uv, 0.25);
    float gtr_lit  = gShadow.SampleCmpLevelZero(gCmpGreater, uv, 0.25);
    return float4(less_mid, gtr_mid, less_lit, gtr_lit);
}
"#;
    let (ps_pcf_spv, ps_pcf_binds) = compile_hlsl_opt(
        "entry541_ps_shadow_pcf.hlsl",
        ps_pcf_hlsl,
        "PS_Main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let mut depth_pso = default_gfx_pso(
        PSO_SHADOW_DEPTH,
        vs_depth_spv,
        None,
        Vec::new(),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        0,
        DXGI_FORMAT_D32_FLOAT,
    );
    depth_pso.depth_enable = true;
    depth_pso.depth_write = true;
    depth_pso.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let gfx_psos = [
        depth_pso,
        default_gfx_pso(
            PSO_SHADOW_CMP,
            vs_fs_spv.clone(),
            Some(ps_cmp_spv),
            ps_cmp_binds.clone(),
            Vec::new(),
            Vec::new(),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            0,
        ),
        default_gfx_pso(
            PSO_SHADOW_PCF,
            vs_fs_spv,
            Some(ps_pcf_spv),
            ps_pcf_binds.clone(),
            Vec::new(),
            Vec::new(),
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            0,
        ),
    ];

    let cmds = vec![
        // Pass 1: render left-half occluder at z=0.40 into 32x32 D32_FLOAT shadow map.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(SHADOW_TEX, 0)),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: SHADOW_TEX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 32.0, 32.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 32, 32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_OCC, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADOW_DEPTH,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition shadow map from DEPTH_WRITE to PIXEL_SHADER_RESOURCE.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: SHADOW_TEX,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        // Pass 2a: sample shadow map across all 32x32 texels with LESS and GREATER.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADOW_CMP,
            bindings: vec![
                tex_srv_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    find_binding(&ps_cmp_binds, 1, 0, 0),
                    SHADOW_TEX,
                    DXGI_FORMAT_R32_FLOAT,
                    1,
                ),
                sampler_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    find_binding(&ps_cmp_binds, 3, 0, 0),
                    D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    0.0,
                    1,
                    D3D12_COMPARISON_FUNC_LESS,
                    0,
                    None,
                    0.0,
                    1.0,
                ),
                sampler_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    find_binding(&ps_cmp_binds, 3, 1, 0),
                    D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    0.0,
                    1,
                    D3D12_COMPARISON_FUNC_GREATER,
                    0,
                    None,
                    0.0,
                    1.0,
                ),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_OUT,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: 32,
            height: 32,
            src_tex_id: RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 2b: exact sub-texel boundary PCF ramp (u = 15.75, 16.0, 16.25, 16.5 / 32.0).
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_PCF, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 1]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADOW_PCF,
            bindings: vec![
                tex_srv_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    find_binding(&ps_pcf_binds, 1, 0, 0),
                    SHADOW_TEX,
                    DXGI_FORMAT_R32_FLOAT,
                    1,
                ),
                sampler_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    find_binding(&ps_pcf_binds, 3, 0, 0),
                    D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    0.0,
                    1,
                    D3D12_COMPARISON_FUNC_LESS,
                    0,
                    None,
                    0.0,
                    1.0,
                ),
                sampler_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    find_binding(&ps_pcf_binds, 3, 1, 0),
                    D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    0.0,
                    1,
                    D3D12_COMPARISON_FUNC_GREATER,
                    0,
                    None,
                    0.0,
                    1.0,
                ),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_PCF,
            dst_offset: 0,
            row_pitch: pcf_pitch,
            width: 4,
            height: 1,
            src_tex_id: RT_PCF,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(VB_OCC, vb_bytes.as_slice())],
            &[
                (RB_OUT, out_rb_bytes as usize),
                (RB_PCF, pcf_rb_bytes as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry541 shadow_pcf batch");

    let out_rb = find_rb(&batch.readback_buffers, RB_OUT);
    let read_out = |x: usize, y: usize| -> [f32; 4] {
        let off = y * (out_pitch as usize) + x * 16;
        read_vec4_f32(&out_rb[off..], 0)
    };

    // Deep inside left half (x=4, occluder depth 0.40) and right half (x=24, clear depth 1.0).
    let left_px = read_out(4, 16);
    let right_px = read_out(24, 16);
    assert_vec4_near(
        left_px,
        [1.0, 0.0, 0.0, 1.0],
        0.01,
        "shadow left interior (z=0.40)",
    );
    assert_vec4_near(
        right_px,
        [1.0, 1.0, 0.0, 0.0],
        0.01,
        "shadow right interior (z=1.00)",
    );

    // Verify exact sub-texel bilinear PCF ramp across the boundary.
    let pcf_rb = find_rb(&batch.readback_buffers, RB_PCF);
    let p0 = read_vec4_f32(pcf_rb, 0); // u = 15.75 / 32 -> LESS=0.25, GREATER=0.75
    let p1 = read_vec4_f32(pcf_rb, 1); // u = 16.00 / 32 -> LESS=0.50, GREATER=0.50
    let p2 = read_vec4_f32(pcf_rb, 2); // u = 16.25 / 32 -> LESS=0.75, GREATER=0.25
    let p3 = read_vec4_f32(pcf_rb, 3); // u = 16.50 / 32 -> LESS=1.00, GREATER=0.00
    assert_vec4_near(p0, [0.25, 0.75, 1.0, 0.0], 0.05, "PCF u=15.75/32");
    assert_vec4_near(p1, [0.50, 0.50, 1.0, 0.0], 0.05, "PCF u=16.00/32");
    assert_vec4_near(p2, [0.75, 0.25, 1.0, 0.0], 0.05, "PCF u=16.25/32");
    assert_vec4_near(p3, [1.00, 0.00, 1.0, 0.0], 0.05, "PCF u=16.50/32");

    eprintln!(
        "[entry541 PASS] shadow_pcf on `{}`: left={left_px:?} right={right_px:?} pcf=[{:.2}, {:.2}, {:.2}, {:.2}]",
        caps.device_name, p0[0], p1[0], p2[0], p3[0]
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Partial-box ClearTextureRegion format matrix across 11 DXGI formats.
// ============================================================================

#[test]
fn entry541_partial_clear_texel_format_matrix_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("clear_matrix") else {
        return;
    };

    const W: u32 = 8;
    const H: u32 = 8;
    const BOX: [u32; 6] = [2, 2, 0, 4, 4, 1]; // x in 2..6, y in 2..6

    struct Case<'a> {
        name: &'a str,
        dxgi_format: u32,
        bpp: u32,
        bg: [f32; 4],
        fg: [f32; 4],
        use_upload_bg: bool,
    }

    let cases: [Case<'_>; 11] = [
        Case {
            name: "B8G8R8A8_UNORM",
            dxgi_format: DXGI_FORMAT_B8G8R8A8_UNORM,
            bpp: 4,
            bg: [0.2, 0.4, 0.8, 1.0],
            fg: [1.0, 0.5, 0.0, 0.25],
            use_upload_bg: false,
        },
        Case {
            name: "B8G8R8X8_UNORM",
            dxgi_format: DXGI_FORMAT_B8G8R8X8_UNORM,
            bpp: 4,
            bg: [0.1, 0.6, 0.9, 1.0],
            fg: [0.8, 0.2, 0.4, 1.0],
            use_upload_bg: false,
        },
        Case {
            name: "R8G8B8A8_UNORM_SRGB",
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            bpp: 4,
            bg: [0.125, 0.25, 0.5, 0.8],
            fg: [0.25, 0.5, 0.75, 0.6],
            use_upload_bg: false,
        },
        Case {
            name: "B8G8R8A8_UNORM_SRGB",
            dxgi_format: DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            bpp: 4,
            bg: [0.2, 0.4, 0.6, 1.0],
            fg: [0.75, 0.5, 0.25, 0.6],
            use_upload_bg: false,
        },
        Case {
            name: "R10G10B10A2_UNORM",
            dxgi_format: DXGI_FORMAT_R10G10B10A2_UNORM,
            bpp: 4,
            bg: [0.25, 0.5, 0.75, 1.0 / 3.0],
            fg: [1.0, 0.5, 0.0, 2.0 / 3.0],
            use_upload_bg: false,
        },
        Case {
            name: "R16G16B16A16_FLOAT",
            dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            bpp: 8,
            bg: [1.5, -2.0, 0.5, 0.25],
            fg: [3.25, 0.3, -1.5, 8.0],
            use_upload_bg: false,
        },
        Case {
            name: "R32G32_FLOAT",
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            bpp: 8,
            bg: [-12.375, 42.5, 0.0, 0.0],
            fg: [99.125, -0.25, 0.0, 0.0],
            use_upload_bg: false,
        },
        Case {
            name: "R8G8_UNORM",
            dxgi_format: DXGI_FORMAT_R8G8_UNORM,
            bpp: 2,
            bg: [0.2, 0.6, 0.0, 0.0],
            fg: [0.8, 0.4, 0.0, 0.0],
            use_upload_bg: false,
        },
        Case {
            name: "R8_UNORM",
            dxgi_format: DXGI_FORMAT_R8_UNORM,
            bpp: 1,
            bg: [0.2, 0.0, 0.0, 0.0],
            fg: [0.8, 0.0, 0.0, 0.0],
            use_upload_bg: false,
        },
        Case {
            name: "A8_UNORM",
            dxgi_format: DXGI_FORMAT_A8_UNORM,
            bpp: 1,
            bg: [0.0, 0.0, 0.0, 0.25],
            fg: [0.1, 0.2, 0.3, 0.75],
            use_upload_bg: true,
        },
        Case {
            name: "R9G9B9E5_SHAREDEXP",
            dxgi_format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            bpp: 4,
            bg: [0.5, 1.0, 2.0, 1.0],
            fg: [1.0, 2.0, 4.0, 1.0],
            use_upload_bg: true,
        },
    ];

    let mut resources = Vec::new();
    let mut owned_uploads: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut readback_reqs: Vec<(u64, usize)> = Vec::new();
    let mut cmds = Vec::new();
    let mut rb_ids = Vec::with_capacity(cases.len());
    let mut pitches = Vec::with_capacity(cases.len());

    for (i, c) in cases.iter().enumerate() {
        let tex_id = 541_300 + (i as u64) * 3;
        let rb_id = tex_id + 1;
        let up_id = tex_id + 2;
        let pitch = align_up_u32(W * c.bpp, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let rb_bytes = u64::from(pitch) * u64::from(H);

        resources.push(make_tex2d_spec(
            tex_id,
            W,
            H,
            1,
            c.dxgi_format,
            false,
            false,
        ));
        resources.push(make_buffer_spec(rb_id, rb_bytes, false, true));
        readback_reqs.push((rb_id, rb_bytes as usize));
        rb_ids.push(rb_id);
        pitches.push(pitch);

        if c.use_upload_bg {
            let mut bg_buf = vec![0u8; rb_bytes as usize];
            let texel: [u8; 4] = match c.dxgi_format {
                DXGI_FORMAT_A8_UNORM => [(c.bg[3] * 255.0).round() as u8, 0, 0, 0],
                DXGI_FORMAT_R9G9B9E5_SHAREDEXP => {
                    let w: u32 = 64 | (128 << 9) | (256 << 18) | (17 << 27);
                    w.to_le_bytes()
                }
                _ => unreachable!(),
            };
            for y in 0..H {
                for x in 0..W {
                    let off = (y * pitch + x * c.bpp) as usize;
                    bg_buf[off..off + c.bpp as usize].copy_from_slice(&texel[..c.bpp as usize]);
                }
            }
            resources.push(make_buffer_spec(up_id, rb_bytes, true, false));
            owned_uploads.push((up_id, bg_buf));
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_id,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: up_id,
                src_offset: 0,
                row_pitch: pitch,
                width: W,
                height: H,
                depth: 1,
            });
        } else {
            cmds.push(D3d12ExecCommand::ClearTextureRegion {
                dst_id: tex_id,
                mip_slice: 0,
                array_slice: 0,
                color_bits: c.bg.map(f32::to_bits),
                dst_box: None,
            });
        }
        cmds.push(D3d12ExecCommand::ClearTextureRegion {
            dst_id: tex_id,
            mip_slice: 0,
            array_slice: 0,
            color_bits: c.fg.map(f32::to_bits),
            dst_box: Some(BOX),
        });
        cmds.push(D3d12ExecCommand::ResourceBarrier {
            resource_id: tex_id,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: tex_id,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let upload_slices: Vec<(u64, &[u8])> = owned_uploads
        .iter()
        .map(|(id, buf)| (*id, buf.as_slice()))
        .collect();
    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();

    let batch = exec
        .execute_batch(
            &resources,
            &upload_slices,
            &readback_reqs,
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("entry541 clear_matrix batch");

    for (i, c) in cases.iter().enumerate() {
        let data = find_rb(&batch.readback_buffers, rb_ids[i]);
        let pitch = pitches[i] as usize;
        for y in 0..H {
            for x in 0..W {
                let inside = (BOX[0]..BOX[0] + BOX[3]).contains(&x)
                    && (BOX[1]..BOX[1] + BOX[4]).contains(&y);
                let col = if inside { c.fg } else { c.bg };
                let off = (y as usize) * pitch + (x as usize) * (c.bpp as usize);
                let px = &data[off..off + c.bpp as usize];
                let tag = if inside { "inside" } else { "outside" };
                match c.dxgi_format {
                    DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8X8_UNORM => {
                        let exp = [
                            (col[2] * 255.0).round() as u8,
                            (col[1] * 255.0).round() as u8,
                            (col[0] * 255.0).round() as u8,
                            (col[3] * 255.0).round() as u8,
                        ];
                        for ch in 0..4 {
                            assert!(
                                px[ch].abs_diff(exp[ch]) <= 1,
                                "{} {tag} ({x},{y}) ch{ch}: got={px:?} exp={exp:?}",
                                c.name
                            );
                        }
                    }
                    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
                        let exp = [
                            linear_to_srgb_byte(col[0]),
                            linear_to_srgb_byte(col[1]),
                            linear_to_srgb_byte(col[2]),
                            (col[3] * 255.0).round() as u8,
                        ];
                        for ch in 0..4 {
                            assert!(
                                px[ch].abs_diff(exp[ch]) <= 1,
                                "{} {tag} ({x},{y}) ch{ch}: got={px:?} exp={exp:?}",
                                c.name
                            );
                        }
                    }
                    DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
                        let exp = [
                            linear_to_srgb_byte(col[2]),
                            linear_to_srgb_byte(col[1]),
                            linear_to_srgb_byte(col[0]),
                            (col[3] * 255.0).round() as u8,
                        ];
                        for ch in 0..4 {
                            assert!(
                                px[ch].abs_diff(exp[ch]) <= 1,
                                "{} {tag} ({x},{y}) ch{ch}: got={px:?} exp={exp:?}",
                                c.name
                            );
                        }
                    }
                    DXGI_FORMAT_R10G10B10A2_UNORM => {
                        let w = u32::from_le_bytes(px.try_into().unwrap());
                        let er = (col[0] * 1023.0).round() as u32;
                        let eg = (col[1] * 1023.0).round() as u32;
                        let eb = (col[2] * 1023.0).round() as u32;
                        let ea = (col[3] * 3.0).round() as u32;
                        assert!(
                            (w & 0x3FF).abs_diff(er) <= 1
                                && ((w >> 10) & 0x3FF).abs_diff(eg) <= 1
                                && ((w >> 20) & 0x3FF).abs_diff(eb) <= 1
                                && ((w >> 30) & 0x3) == ea,
                            "{} {tag} ({x},{y}): got=0x{w:08x} exp=({er},{eg},{eb},{ea})",
                            c.name
                        );
                    }
                    DXGI_FORMAT_R16G16B16A16_FLOAT => {
                        for ch in 0..4 {
                            let bits = u16::from_le_bytes([px[ch * 2], px[ch * 2 + 1]]);
                            let got = f16_bits_to_f32(bits);
                            assert!(
                                (got - col[ch]).abs() <= 0.01,
                                "{} {tag} ({x},{y}) ch{ch}: got={got} exp={}",
                                c.name,
                                col[ch]
                            );
                        }
                    }
                    DXGI_FORMAT_R32G32_FLOAT => {
                        for ch in 0..2 {
                            let got =
                                f32::from_le_bytes(px[ch * 4..ch * 4 + 4].try_into().unwrap());
                            assert_eq!(
                                got.to_bits(),
                                col[ch].to_bits(),
                                "{} {tag} ({x},{y}) ch{ch}: got={got} exp={}",
                                c.name,
                                col[ch]
                            );
                        }
                    }
                    DXGI_FORMAT_R8G8_UNORM => {
                        let exp = [
                            (col[0] * 255.0).round() as u8,
                            (col[1] * 255.0).round() as u8,
                        ];
                        for ch in 0..2 {
                            assert!(
                                px[ch].abs_diff(exp[ch]) <= 1,
                                "{} {tag} ({x},{y}) ch{ch}: got={px:?} exp={exp:?}",
                                c.name
                            );
                        }
                    }
                    DXGI_FORMAT_R8_UNORM => {
                        let exp = (col[0] * 255.0).round() as u8;
                        assert!(
                            px[0].abs_diff(exp) <= 1,
                            "{} {tag} ({x},{y}): got={} exp={exp}",
                            c.name,
                            px[0]
                        );
                    }
                    DXGI_FORMAT_A8_UNORM => {
                        let exp = (col[3] * 255.0).round() as u8;
                        assert!(
                            px[0].abs_diff(exp) <= 1,
                            "{} {tag} ({x},{y}): got={} exp={exp}",
                            c.name,
                            px[0]
                        );
                    }
                    DXGI_FORMAT_R9G9B9E5_SHAREDEXP => {
                        let w = u32::from_le_bytes(px.try_into().unwrap());
                        let exp_w: u32 = if inside {
                            64 | (128 << 9) | (256 << 18) | (18 << 27)
                        } else {
                            64 | (128 << 9) | (256 << 18) | (17 << 27)
                        };
                        assert_eq!(
                            w, exp_w,
                            "{} {tag} ({x},{y}): got=0x{w:08x} exp=0x{exp_w:08x}",
                            c.name
                        );
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    eprintln!(
        "[entry541 PASS] clear_matrix on `{}`: {} formats verified (inside & outside box exact)",
        caps.device_name,
        cases.len()
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
