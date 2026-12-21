//! Entry #538: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Occlusion queries (`Occlusion`), `PipelineStatistics` query, and `SetPredication`
//!    (`EQUAL_ZERO` and `NOT_EQUAL_ZERO`) driven directly by GPU-resolved occlusion query
//!    results on a `64x64` render target with a near depth occluder (`z = 0.2`), an
//!    occluded quad (`z = 0.8` -> 0 samples), and a visible quad (`z = 0.5` -> exact pixel count).
//! 2. Conservative rasterization (`OVERESTIMATE`), color `LogicOp` (`XOR`, `OR`, `INVERT` on
//!    `RGBA8_UNORM` and `XOR` on `R32_UINT`), and Variable Rate Shading (`RSSetShadingRate`
//!    `1x1` vs `2x2`), with clean capability reporting and skipping only for optional
//!    sub-features unavailable on the active adapter.
//! 3. Six high-precision and packed formats (`R16G16B16A16_SNORM`, `R16G16B16A16_UNORM`,
//!    `R10G10B10A2_UNORM`, `R11G11B10_FLOAT`, `R16_FLOAT`, `R32_SINT`) across upload,
//!    `cs_6_6` sampling, `ps_6_6` rendering, `ClearRtv`, `ClearTextureRegion`, and readback
//!    verification, including negative SNORM/SINT values, `>1.0` HDR floats, and 10-bit/2-bit
//!    alpha precision.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecConservativeRasterMode,
    D3d12ExecGraphicsPsoExt, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecLogicOp,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_PIPELINE_STATISTICS_STRIDE_BYTES, D3D12_QUERY_HEAP_TYPE_OCCLUSION,
    D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R16G16B16A16_UNORM: u32 = 11;
const DXGI_FORMAT_R16G16B16A16_SNORM: u32 = 13;
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R32_SINT: u32 = 43;
const DXGI_FORMAT_R16_FLOAT: u32 = 54;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;
const D3D12_PREDICATION_OP_NOT_EQUAL_ZERO: u32 = 1;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;

const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry538")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry538_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    has_cond_render: bool,
    has_pipeline_stats: bool,
    has_conserv_rast: bool,
    has_logic_op: bool,
    has_fsr: bool,
    fsr_max_size: [u32; 2],
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry538 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        has_cond_render: vk_dev.supports_conditional_rendering(),
        has_pipeline_stats: vk_dev.supports_pipeline_statistics_query(),
        has_conserv_rast: vk_dev.supports_conservative_rasterization(),
        has_logic_op: vk_dev.supports_logic_op(),
        has_fsr: vk_dev.supports_fragment_shading_rate(),
        fsr_max_size: info.fragment_shading_rate_max_size,
    };
    eprintln!(
        "[entry538] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} cond_render={} pipe_stats={} conserv_rast={} logic_op={} fsr={} (max={}x{})",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.has_cond_render,
        caps.has_pipeline_stats,
        caps.has_conserv_rast,
        caps.has_logic_op,
        caps.has_fsr,
        caps.fsr_max_size[0],
        caps.fsr_max_size[1],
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

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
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
        dst_blend: [1; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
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
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id: res_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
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
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
        .1
}

fn read_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_i16(bytes: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_i32(bytes: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn read_f32(bytes: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32(bytes, off))
}

fn px(bytes: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * row_pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn assert_px_near(got: [u8; 4], exp: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        assert!(
            got[c].abs_diff(exp[c]) <= tol,
            "{label}: channel {c} got {got:?}, expected {exp:?} (tol={tol})"
        );
    }
}

fn push_pos_col_vert(out: &mut Vec<u8>, pos: [f32; 4], col: [f32; 4]) {
    for v in pos {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in col {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_rect_quad(out: &mut Vec<u8>, viewport: (f32, f32), rect: [f32; 4], z: f32, col: [f32; 4]) {
    let (w, h) = viewport;
    let [x0, y0, x1, y1] = rect;
    let l = (x0 / w) * 2.0 - 1.0;
    let r = (x1 / w) * 2.0 - 1.0;
    // Match D3D12 top-left screen coordinates: py = 0 maps to top edge (+1 in D3D12 NDC,
    // flipped to Vulkan viewport Y internally by al-rhi).
    let t = 1.0 - (y0 / h) * 2.0;
    let b = 1.0 - (y1 / h) * 2.0;
    push_pos_col_vert(out, [l, t, z, 1.0], col);
    push_pos_col_vert(out, [r, t, z, 1.0], col);
    push_pos_col_vert(out, [r, b, z, 1.0], col);
    push_pos_col_vert(out, [l, t, z, 1.0], col);
    push_pos_col_vert(out, [r, b, z, 1.0], col);
    push_pos_col_vert(out, [l, b, z, 1.0], col);
}

fn pos_col_input_layout() -> (Vec<(String, u32, u32)>, Vec<D3d12ExecInputElement>) {
    let vs_inputs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];
    let elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 16,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    (vs_inputs, elements)
}

const POS_COL_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;

const POS_COL_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16).max(1)
        };
    }
    let unbiased = exp - 127;
    if unbiased < -14 {
        return sign;
    }
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    sign | h_exp | h_mant
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = i32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

fn f32_to_uf11(val: f32) -> u32 {
    if !val.is_finite() {
        return if val.is_nan() {
            0x7FF
        } else if val.is_sign_positive() {
            0x7C0
        } else {
            0
        };
    }
    if val <= 0.0 {
        return 0;
    }
    let bits = val.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    if exp < -14 {
        return 0;
    }
    if exp > 15 {
        return 0x7C0;
    }
    let u_exp = ((exp + 15) as u32) << 6;
    let u_mant = mant >> 17;
    u_exp | u_mant
}

fn f32_to_uf10(val: f32) -> u32 {
    if !val.is_finite() {
        return if val.is_nan() {
            0x3FF
        } else if val.is_sign_positive() {
            0x3E0
        } else {
            0
        };
    }
    if val <= 0.0 {
        return 0;
    }
    let bits = val.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    if exp < -14 {
        return 0;
    }
    if exp > 15 {
        return 0x3E0;
    }
    let u_exp = ((exp + 15) as u32) << 5;
    let u_mant = mant >> 18;
    u_exp | u_mant
}

fn uf_to_f32(raw: u32, mant_bits: u32) -> f32 {
    let mant_mask = (1u32 << mant_bits) - 1;
    let exp = ((raw >> mant_bits) & 0x1F) as i32;
    let mant = raw & mant_mask;
    if exp == 0 {
        if mant == 0 {
            return 0.0;
        }
        return (mant as f32) * 2.0f32.powi(-(14 + mant_bits as i32));
    }
    if exp == 31 {
        return if mant == 0 { f32::INFINITY } else { f32::NAN };
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    let f_mant = mant << (23 - mant_bits);
    f32::from_bits(f_exp | f_mant)
}

fn pack_r11g11b10_float(r: f32, g: f32, b: f32) -> u32 {
    f32_to_uf11(r) | (f32_to_uf11(g) << 11) | (f32_to_uf10(b) << 22)
}

fn unpack_r11g11b10_float(packed: u32) -> [f32; 3] {
    [
        uf_to_f32(packed & 0x7FF, 6),
        uf_to_f32((packed >> 11) & 0x7FF, 6),
        uf_to_f32((packed >> 22) & 0x3FF, 5),
    ]
}

fn pack_r10g10b10a2_unorm(r: u32, g: u32, b: u32, a: u32) -> u32 {
    (r & 0x3FF) | ((g & 0x3FF) << 10) | ((b & 0x3FF) << 20) | ((a & 0x3) << 30)
}

fn unpack_r10g10b10a2_unorm(packed: u32) -> [u32; 4] {
    [
        packed & 0x3FF,
        (packed >> 10) & 0x3FF,
        (packed >> 20) & 0x3FF,
        (packed >> 30) & 0x3,
    ]
}

// ============================================================================
// Test 1: Occlusion queries + PipelineStatistics + GPU-driven SetPredication
// ============================================================================

#[test]
fn entry538_occlusion_query_predication_and_pipeline_stats_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("occ_pred_stats") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    let row_pitch = align_up_u32(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = u64::from(row_pitch) * u64::from(H);

    const RT: u64 = 538_001;
    const DSV: u64 = 538_002;
    const VB: u64 = 538_003;
    const PRED_BUF: u64 = 538_004;
    const OCC_RB: u64 = 538_005;
    const STATS_RB: u64 = 538_006;
    const RT_RB: u64 = 538_007;
    const OCC_HEAP: u64 = 538_010;
    const STATS_HEAP: u64 = 538_011;
    const PSO_ID: u64 = 538_020;

    let (vs_spv, _) = compile_hlsl_opt("e538_occ_vs", POS_COL_VS_HLSL, "VSMain", "vs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e538_occ_ps",
        POS_COL_PS_HLSL,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (vs_inputs, input_elements) = pos_col_input_layout();
    let mut pso = default_gfx_pso(
        PSO_ID,
        vs_spv,
        ps_spv,
        Vec::new(),
        vs_inputs,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso.depth_enable = true;
    pso.depth_write = true;
    pso.depth_func = D3D12_CMP_LESS;
    pso.dsv_format = DXGI_FORMAT_D32_FLOAT;

    let bg: [u8; 4] = [16, 24, 32, 255];
    let bg_f = [
        f32::from(bg[0]) / 255.0,
        f32::from(bg[1]) / 255.0,
        f32::from(bg[2]) / 255.0,
        1.0,
    ];

    let mut vb_bytes = Vec::new();
    // Quad 0 (vertex 0): near depth occluder covering left half [0..32, 0..32] at z = 0.2.
    push_rect_quad(
        &mut vb_bytes,
        (W as f32, H as f32),
        [0.0, 0.0, 32.0, 32.0],
        0.2,
        [100.0 / 255.0, 100.0 / 255.0, 100.0 / 255.0, 1.0],
    );
    // Quad 1 (vertex 6): occluded quad [4..28, 4..28] at z = 0.8 (behind z = 0.2 -> 0 samples).
    push_rect_quad(
        &mut vb_bytes,
        (W as f32, H as f32),
        [4.0, 4.0, 28.0, 28.0],
        0.8,
        [1.0, 0.0, 0.0, 1.0],
    );
    // Quad 2 (vertex 12): visible quad [36..60, 4..28] at z = 0.5 (24x24 = 576 passing pixels).
    push_rect_quad(
        &mut vb_bytes,
        (W as f32, H as f32),
        [36.0, 4.0, 60.0, 28.0],
        0.5,
        [0.0, 1.0, 0.0, 1.0],
    );
    // Quad 3 (vertex 18): predicated EQUAL_ZERO on query 0 (0) -> SKIPPED.
    push_rect_quad(
        &mut vb_bytes,
        (W as f32, H as f32),
        [4.0, 40.0, 16.0, 52.0],
        0.5,
        [1.0, 0.0, 1.0, 1.0],
    );
    // Quad 4 (vertex 24): predicated EQUAL_ZERO on query 1 (576) -> DRAWS (cyan).
    push_rect_quad(
        &mut vb_bytes,
        (W as f32, H as f32),
        [18.0, 40.0, 30.0, 52.0],
        0.5,
        [0.0, 1.0, 1.0, 1.0],
    );
    // Quad 5 (vertex 30): predicated NOT_EQUAL_ZERO on query 1 (576) -> SKIPPED.
    push_rect_quad(
        &mut vb_bytes,
        (W as f32, H as f32),
        [34.0, 40.0, 46.0, 52.0],
        0.5,
        [1.0, 160.0 / 255.0, 0.0, 1.0],
    );
    // Quad 6 (vertex 36): predicated NOT_EQUAL_ZERO on query 0 (0) -> DRAWS (yellow).
    push_rect_quad(
        &mut vb_bytes,
        (W as f32, H as f32),
        [48.0, 40.0, 60.0, 52.0],
        0.5,
        [1.0, 1.0, 0.0, 1.0],
    );
    // Quad 7 (vertex 42): unpredicated sentinel after SetPredication(0, 0, 0) -> DRAWS (blue).
    push_rect_quad(
        &mut vb_bytes,
        (W as f32, H as f32),
        [24.0, 54.0, 40.0, 62.0],
        0.5,
        [0.0, 0.25, 1.0, 1.0],
    );

    exec.create_query_heap(OCC_HEAP, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 2)
        .expect("create occlusion query heap");
    if caps.has_pipeline_stats {
        exec.create_query_heap(STATS_HEAP, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 1)
            .expect("create pipeline stats query heap");
    }

    let resources = [
        make_tex2d_spec(RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(DSV, W, H, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(PRED_BUF, 256, false, false),
        make_buffer_spec(OCC_RB, 256, false, true),
        make_buffer_spec(STATS_RB, 256, false, true),
        make_buffer_spec(RT_RB, rb_bytes, false, true),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB, 0, 32)],
        },
        // Draw occluder on left half at z = 0.2.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Occlusion query 0: quad behind occluder at z = 0.8 (must pass 0 samples).
        D3d12ExecCommand::BeginQuery {
            query_heap_id: OCC_HEAP,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: OCC_HEAP,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        // Occlusion query 1 + optional PipelineStatistics query 0: visible 24x24 quad at z = 0.5.
        D3d12ExecCommand::BeginQuery {
            query_heap_id: OCC_HEAP,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
    ];
    if caps.has_pipeline_stats {
        cmds.push(D3d12ExecCommand::BeginQuery {
            query_heap_id: STATS_HEAP,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_ID,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 12,
        first_instance: 0,
    });
    if caps.has_pipeline_stats {
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: STATS_HEAP,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        });
    }
    cmds.push(D3d12ExecCommand::EndQuery {
        query_heap_id: OCC_HEAP,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        index: 1,
    });

    // Resolve occlusion queries into device-local PRED_BUF, copy to OCC_RB for CPU inspection.
    cmds.push(D3d12ExecCommand::ResolveQueryData {
        query_heap_id: OCC_HEAP,
        query_type: D3D12_QUERY_TYPE_OCCLUSION,
        start_index: 0,
        num_queries: 2,
        dst_res_id: PRED_BUF,
        aligned_dst_offset: 0,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: OCC_RB,
        dst_offset: 0,
        src_id: PRED_BUF,
        src_offset: 0,
        num_bytes: 16,
    });
    if caps.has_pipeline_stats {
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: STATS_HEAP,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 1,
            dst_res_id: STATS_RB,
            aligned_dst_offset: 0,
        });
    }

    if caps.has_cond_render {
        cmds.extend([
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(DSV, 0)),
            },
            // EQUAL_ZERO on query 0 (0) -> SKIP.
            D3d12ExecCommand::SetPredication {
                buffer_res_id: PRED_BUF,
                offset: 0,
                op: D3D12_PREDICATION_OP_EQUAL_ZERO,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_ID,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 18,
                first_instance: 0,
            },
            // EQUAL_ZERO on query 1 (576) -> DRAW (cyan).
            D3d12ExecCommand::SetPredication {
                buffer_res_id: PRED_BUF,
                offset: 8,
                op: D3D12_PREDICATION_OP_EQUAL_ZERO,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_ID,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 24,
                first_instance: 0,
            },
            // NOT_EQUAL_ZERO on query 1 (576) -> SKIP.
            D3d12ExecCommand::SetPredication {
                buffer_res_id: PRED_BUF,
                offset: 8,
                op: D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_ID,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 30,
                first_instance: 0,
            },
            // NOT_EQUAL_ZERO on query 0 (0) -> DRAW (yellow).
            D3d12ExecCommand::SetPredication {
                buffer_res_id: PRED_BUF,
                offset: 0,
                op: D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_ID,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 36,
                first_instance: 0,
            },
            // Disable predication and draw unpredicated sentinel (blue).
            D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: 0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_ID,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 42,
                first_instance: 0,
            },
        ]);
    }

    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RT_RB,
        dst_offset: 0,
        row_pitch,
        width: W,
        height: H,
        src_tex_id: RT,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[(VB, vb_bytes.as_slice())],
            &[
                (OCC_RB, 16),
                (STATS_RB, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES as usize),
                (RT_RB, rb_bytes as usize),
            ],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry538 occlusion+stats+predication batch");

    let occ_bytes = find_rb(&batch.readback_buffers, OCC_RB);
    let q0_occluded = read_u64(occ_bytes, 0);
    let q1_visible = read_u64(occ_bytes, 8);
    assert_eq!(
        q0_occluded, 0,
        "occluded quad behind z=0.2 must pass 0 samples"
    );
    assert_eq!(
        q1_visible,
        24 * 24,
        "visible 24x24 quad at z=0.5 must pass exact 576 samples (got {q1_visible})"
    );

    if caps.has_pipeline_stats {
        let stats_bytes = find_rb(&batch.readback_buffers, STATS_RB);
        let ia_verts = read_u64(stats_bytes, 0);
        let ia_prims = read_u64(stats_bytes, 8);
        let vs_inv = read_u64(stats_bytes, 16);
        let c_inv = read_u64(stats_bytes, 40);
        let c_prims = read_u64(stats_bytes, 48);
        let ps_inv = read_u64(stats_bytes, 56);
        eprintln!(
            "[entry538] pipe_stats: ia_verts={ia_verts} ia_prims={ia_prims} vs={vs_inv} c_inv={c_inv} c_prims={c_prims} ps={ps_inv}"
        );
        assert_eq!(ia_verts, 6, "2 triangles = 6 IA vertices");
        assert_eq!(ia_prims, 2, "1 quad = 2 IA primitives");
        assert_eq!(vs_inv, 6, "unindexed 6-vertex draw = 6 VS invocations");
        assert_eq!(c_inv, 2, "2 unclipped primitives entering clipper");
        assert_eq!(c_prims, 2, "2 primitives exiting clipper");
        assert_eq!(
            ps_inv,
            24 * 24,
            "visible 24x24 quad must invoke exact 576 PS invocations (got {ps_inv})"
        );
    } else {
        eprintln!("[entry538 skip] pipe_stats: adapter lacks pipelineStatisticsQuery");
    }

    let img = find_rb(&batch.readback_buffers, RT_RB);
    let rp = row_pitch as usize;
    // Left occluder stays gray (red occluded quad rejected by depth).
    assert_px_near(
        px(img, rp, 16, 16),
        [100, 100, 100, 255],
        1,
        "occluder gray",
    );
    // Right visible quad is green.
    assert_px_near(px(img, rp, 48, 16), [0, 255, 0, 255], 1, "visible green");

    if caps.has_cond_render {
        assert_eq!(
            px(img, rp, 10, 46),
            bg,
            "EQUAL_ZERO on q0 (0) must skip magenta quad"
        );
        assert_px_near(
            px(img, rp, 24, 46),
            [0, 255, 255, 255],
            1,
            "EQUAL_ZERO on q1 (576) must draw cyan quad",
        );
        assert_eq!(
            px(img, rp, 40, 46),
            bg,
            "NOT_EQUAL_ZERO on q1 (576) must skip orange quad"
        );
        assert_px_near(
            px(img, rp, 54, 46),
            [255, 255, 0, 255],
            1,
            "NOT_EQUAL_ZERO on q0 (0) must draw yellow quad",
        );
        assert_px_near(
            px(img, rp, 32, 58),
            [0, 64, 255, 255],
            1,
            "cleared predication must draw blue sentinel",
        );
    } else {
        eprintln!("[entry538 skip] predication: adapter lacks VK_EXT_conditional_rendering");
    }

    eprintln!(
        "[entry538 PASS] occlusion_predication_stats: q0={q0_occluded} q1={q1_visible} cond_render={} pipe_stats={}",
        caps.has_cond_render, caps.has_pipeline_stats
    );

    exec.destroy_query_heap(OCC_HEAP);
    if caps.has_pipeline_stats {
        exec.destroy_query_heap(STATS_HEAP);
    }
    assert_zero_leaks(&mut exec, &[RT, DSV, VB, PRED_BUF, OCC_RB, STATS_RB, RT_RB]);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Conservative Rasterization, Color LogicOp, and VRS (1x1 vs 2x2)
// ============================================================================

#[test]
fn entry538_conserv_rast_logic_op_and_vrs_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("conserv_logic_vrs") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    let row_pitch = align_up_u32(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_bytes = u64::from(row_pitch) * u64::from(H);
    let rp = row_pitch as usize;

    let (vs_spv, _) = compile_hlsl_opt("e538_clv_vs", POS_COL_VS_HLSL, "VSMain", "vs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e538_clv_ps",
        POS_COL_PS_HLSL,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (vs_inputs, input_elements) = pos_col_input_layout();

    let mut all_ids = Vec::new();

    // ------------------------------------------------------------------------
    // Subtest A: Conservative Rasterization (OVERESTIMATE) vs Standard
    // ------------------------------------------------------------------------
    if caps.has_conserv_rast {
        const RT_STD: u64 = 538_101;
        const RT_CON: u64 = 538_102;
        const RB_STD: u64 = 538_103;
        const RB_CON: u64 = 538_104;
        const VB_SLIVER: u64 = 538_105;
        const PSO_STD: u64 = 538_110;
        const PSO_CON: u64 = 538_111;
        all_ids.extend([RT_STD, RT_CON, RB_STD, RB_CON, VB_SLIVER]);

        // Thin horizontal sliver spanning y in [10.05, 10.25], x in [8.0, 56.0].
        // Pixel centers are at y = k + 0.5, so NO pixel center falls inside this sliver.
        let mut vb = Vec::new();
        let x0 = (8.0f32 / W as f32) * 2.0 - 1.0;
        let x1 = (56.0f32 / W as f32) * 2.0 - 1.0;
        let y0 = 1.0 - (10.05f32 / H as f32) * 2.0;
        let y1 = 1.0 - (10.25f32 / H as f32) * 2.0;
        let green = [0.0f32, 1.0, 0.0, 1.0];
        push_pos_col_vert(&mut vb, [x0, y0, 0.5, 1.0], green);
        push_pos_col_vert(&mut vb, [x1, y0, 0.5, 1.0], green);
        push_pos_col_vert(&mut vb, [x1, y1, 0.5, 1.0], green);

        let pso_std = default_gfx_pso(
            PSO_STD,
            vs_spv.clone(),
            ps_spv.clone(),
            Vec::new(),
            vs_inputs.clone(),
            input_elements.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        let pso_con = default_gfx_pso(
            PSO_CON,
            vs_spv.clone(),
            ps_spv.clone(),
            Vec::new(),
            vs_inputs.clone(),
            input_elements.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        exec.set_graphics_pso_ext(
            PSO_CON,
            D3d12ExecGraphicsPsoExt::default()
                .with_conservative_raster(D3d12ExecConservativeRasterMode::On),
        );

        let resources = [
            make_tex2d_spec(RT_STD, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_tex2d_spec(RT_CON, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_buffer_spec(RB_STD, rb_bytes, false, true),
            make_buffer_spec(RB_CON, rb_bytes, false, true),
            make_buffer_spec(VB_SLIVER, vb.len() as u64, true, false),
        ];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_STD,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_CON,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(VB_SLIVER, 0, 32)],
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_STD, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_STD,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_CON, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CON,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_STD,
                dst_offset: 0,
                row_pitch,
                width: W,
                height: H,
                src_tex_id: RT_STD,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_CON,
                dst_offset: 0,
                row_pitch,
                width: W,
                height: H,
                src_tex_id: RT_CON,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[(VB_SLIVER, vb.as_slice())],
                &[(RB_STD, rb_bytes as usize), (RB_CON, rb_bytes as usize)],
                &[pso_std, pso_con],
                &[],
                &cmds,
                None,
            )
            .expect("entry538 conservative raster batch");

        let img_std = find_rb(&batch.readback_buffers, RB_STD);
        let img_con = find_rb(&batch.readback_buffers, RB_CON);
        let count_green = |img: &[u8]| -> usize {
            let mut n = 0usize;
            for y in 0..H as usize {
                for x in 0..W as usize {
                    if px(img, rp, x, y)[1] > 128 {
                        n += 1;
                    }
                }
            }
            n
        };
        let std_hits = count_green(img_std);
        let con_hits = count_green(img_con);
        assert_eq!(
            std_hits, 0,
            "sub-pixel sliver must miss all pixel centers in standard mode"
        );
        assert!(
            con_hits >= 40,
            "OVERESTIMATE conservative raster must shade sliver pixels (got {con_hits})"
        );
        // Distant rows must remain untouched.
        assert_eq!(px(img_con, rp, 32, 0), [0, 0, 0, 255]);
        assert_eq!(px(img_con, rp, 32, 30), [0, 0, 0, 255]);
        assert_eq!(px(img_con, rp, 32, 63), [0, 0, 0, 255]);
        eprintln!("[entry538 PASS] conserv_rast: std_hits={std_hits} overestimate_hits={con_hits}");
    } else {
        eprintln!("[entry538 skip] conserv_rast: adapter lacks VK_EXT_conservative_rasterization");
    }

    // ------------------------------------------------------------------------
    // Subtest B: Color LogicOp (XOR / OR / INVERT on RGBA8_UNORM + XOR on R32_UINT)
    // ------------------------------------------------------------------------
    if caps.has_logic_op {
        const RT_UNORM: u64 = 538_120;
        const RT_UINT: u64 = 538_121;
        const RB_UNORM: u64 = 538_122;
        const RB_UINT: u64 = 538_123;
        const VB_LOP: u64 = 538_124;
        const PSO_XOR: u64 = 538_130;
        const PSO_OR: u64 = 538_131;
        const PSO_INV: u64 = 538_132;
        const PSO_UINT_XOR: u64 = 538_133;
        all_ids.extend([RT_UNORM, RT_UINT, RB_UNORM, RB_UINT, VB_LOP]);

        let bg_u8: [u8; 4] = [0x5A, 0x3C, 0xAA, 0xFF];
        let bg_f = bg_u8.map(|b| f32::from(b) / 255.0);
        let xor_src: [u8; 4] = [0x0F, 0xF0, 0x55, 0x00];
        let or_src: [u8; 4] = [0x03, 0x40, 0x10, 0x00];

        let mut vb = Vec::new();
        // Quad 0: XOR [4..20, 4..20]
        push_rect_quad(
            &mut vb,
            (W as f32, H as f32),
            [4.0, 4.0, 20.0, 20.0],
            0.5,
            xor_src.map(|b| f32::from(b) / 255.0),
        );
        // Quad 1: OR [24..40, 4..20]
        push_rect_quad(
            &mut vb,
            (W as f32, H as f32),
            [24.0, 4.0, 40.0, 20.0],
            0.5,
            or_src.map(|b| f32::from(b) / 255.0),
        );
        // Quad 2: INVERT [44..60, 4..20] (ignores src)
        push_rect_quad(
            &mut vb,
            (W as f32, H as f32),
            [44.0, 4.0, 60.0, 20.0],
            0.5,
            [0.1, 0.2, 0.3, 0.4],
        );

        let uint_ps_hlsl = r#"
uint PSMain() : SV_Target0 {
    return 0x00FF00FFu;
}
"#;
        let (uint_ps_spv, _) = compile_hlsl_opt(
            "e538_lop_uint_ps",
            uint_ps_hlsl,
            "PSMain",
            "ps_6_6",
            PS_SPIRV_BINDING_OFFSET,
        );

        let pso_xor = default_gfx_pso(
            PSO_XOR,
            vs_spv.clone(),
            ps_spv.clone(),
            Vec::new(),
            vs_inputs.clone(),
            input_elements.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        let pso_or = default_gfx_pso(
            PSO_OR,
            vs_spv.clone(),
            ps_spv.clone(),
            Vec::new(),
            vs_inputs.clone(),
            input_elements.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        let pso_inv = default_gfx_pso(
            PSO_INV,
            vs_spv.clone(),
            ps_spv.clone(),
            Vec::new(),
            vs_inputs.clone(),
            input_elements.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        let pso_uint_xor = default_gfx_pso(
            PSO_UINT_XOR,
            vs_spv.clone(),
            uint_ps_spv,
            Vec::new(),
            vs_inputs.clone(),
            input_elements.clone(),
            DXGI_FORMAT_R32_UINT,
        );

        exec.set_graphics_pso_ext(
            PSO_XOR,
            D3d12ExecGraphicsPsoExt::default().with_logic_op(true, D3d12ExecLogicOp::Xor),
        );
        exec.set_graphics_pso_ext(
            PSO_OR,
            D3d12ExecGraphicsPsoExt::default().with_logic_op(true, D3d12ExecLogicOp::Or),
        );
        exec.set_graphics_pso_ext(
            PSO_INV,
            D3d12ExecGraphicsPsoExt::default().with_logic_op(true, D3d12ExecLogicOp::Invert),
        );
        exec.set_graphics_pso_ext(
            PSO_UINT_XOR,
            D3d12ExecGraphicsPsoExt::default().with_logic_op(true, D3d12ExecLogicOp::Xor),
        );

        let resources = [
            make_tex2d_spec(RT_UNORM, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_tex2d_spec(RT_UINT, W, H, DXGI_FORMAT_R32_UINT, false, true),
            make_buffer_spec(RB_UNORM, rb_bytes, false, true),
            make_buffer_spec(RB_UINT, rb_bytes, false, true),
            make_buffer_spec(VB_LOP, vb.len() as u64, true, false),
        ];

        let uint_bg: u32 = 0xDEAD_BEEF;
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_UNORM,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: bg_f,
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearTextureRegion {
                dst_id: RT_UINT,
                mip_slice: 0,
                array_slice: 0,
                color_bits: [uint_bg, 0, 0, 0],
                dst_box: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(VB_LOP, 0, 32)],
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_UNORM, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_XOR,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_OR,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 6,
                first_instance: 0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_INV,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 12,
                first_instance: 0,
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_UINT, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_UINT_XOR,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_UNORM,
                dst_offset: 0,
                row_pitch,
                width: W,
                height: H,
                src_tex_id: RT_UNORM,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_UINT,
                dst_offset: 0,
                row_pitch,
                width: W,
                height: H,
                src_tex_id: RT_UINT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[(VB_LOP, vb.as_slice())],
                &[(RB_UNORM, rb_bytes as usize), (RB_UINT, rb_bytes as usize)],
                &[pso_xor, pso_or, pso_inv, pso_uint_xor],
                &[],
                &cmds,
                None,
            )
            .expect("entry538 logic_op batch");

        let img_unorm = find_rb(&batch.readback_buffers, RB_UNORM);
        let img_uint = find_rb(&batch.readback_buffers, RB_UINT);
        assert_eq!(px(img_unorm, rp, 0, 0), bg_u8, "unorm bg untouched");
        assert_eq!(
            px(img_unorm, rp, 12, 12),
            [
                bg_u8[0] ^ xor_src[0],
                bg_u8[1] ^ xor_src[1],
                bg_u8[2] ^ xor_src[2],
                bg_u8[3] ^ xor_src[3],
            ],
            "RGBA8_UNORM LogicOp::Xor exact"
        );
        assert_eq!(
            px(img_unorm, rp, 32, 12),
            [
                bg_u8[0] | or_src[0],
                bg_u8[1] | or_src[1],
                bg_u8[2] | or_src[2],
                bg_u8[3] | or_src[3],
            ],
            "RGBA8_UNORM LogicOp::Or exact"
        );
        assert_eq!(
            px(img_unorm, rp, 52, 12),
            [!bg_u8[0], !bg_u8[1], !bg_u8[2], !bg_u8[3]],
            "RGBA8_UNORM LogicOp::Invert exact"
        );
        let uint_bg_got = read_u32(img_uint, 0);
        let uint_xor_got = read_u32(img_uint, 12 * rp + 12 * 4);
        assert_eq!(uint_bg_got, uint_bg, "R32_UINT background exact");
        assert_eq!(
            uint_xor_got,
            uint_bg ^ 0x00FF_00FF,
            "R32_UINT LogicOp::Xor exact"
        );
        eprintln!(
            "[entry538 PASS] logic_op: RGBA8_UNORM (XOR/OR/INVERT) + R32_UINT XOR (0x{uint_xor_got:08x}) exact"
        );
    } else {
        eprintln!("[entry538 skip] logic_op: adapter lacks logicOp");
    }

    // ------------------------------------------------------------------------
    // Subtest C: Variable Rate Shading (RSSetShadingRate 1x1 vs 2x2)
    // ------------------------------------------------------------------------
    if caps.has_fsr && caps.fsr_max_size[0] >= 2 && caps.fsr_max_size[1] >= 2 {
        const RT_1X1: u64 = 538_140;
        const RT_2X2: u64 = 538_141;
        const RB_1X1: u64 = 538_142;
        const RB_2X2: u64 = 538_143;
        const VB_FULL: u64 = 538_144;
        const STATS_RB: u64 = 538_145;
        const STATS_HEAP: u64 = 538_150;
        const PSO_VRS: u64 = 538_160;
        all_ids.extend([RT_1X1, RT_2X2, RB_1X1, RB_2X2, VB_FULL, STATS_RB]);

        let vrs_ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 PSMain(PsIn input) : SV_Target0 {
    float r = floor(input.pos.x) * 4.0 / 255.0;
    float g = floor(input.pos.y) * 4.0 / 255.0;
    return float4(r, g, 0.25, 1.0);
}
"#;
        let (vrs_ps_spv, _) = compile_hlsl_opt(
            "e538_vrs_ps",
            vrs_ps_hlsl,
            "PSMain",
            "ps_6_6",
            PS_SPIRV_BINDING_OFFSET,
        );
        let pso_vrs = default_gfx_pso(
            PSO_VRS,
            vs_spv,
            vrs_ps_spv,
            Vec::new(),
            vs_inputs,
            input_elements,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );

        let mut vb = Vec::new();
        // Single fullscreen triangle (avoids a 2-triangle diagonal seam that invokes
        // coarse 2x2 fragment shading twice on diagonal blocks).
        push_pos_col_vert(&mut vb, [-1.0, -1.0, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0]);
        push_pos_col_vert(&mut vb, [3.0, -1.0, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0]);
        push_pos_col_vert(&mut vb, [-1.0, 3.0, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0]);

        if caps.has_pipeline_stats {
            exec.create_query_heap(STATS_HEAP, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 2)
                .expect("create VRS stats heap");
        }

        let resources = [
            make_tex2d_spec(RT_1X1, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_tex2d_spec(RT_2X2, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_buffer_spec(RB_1X1, rb_bytes, false, true),
            make_buffer_spec(RB_2X2, rb_bytes, false, true),
            make_buffer_spec(VB_FULL, vb.len() as u64, true, false),
            make_buffer_spec(STATS_RB, 256, false, true),
        ];

        let mut cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_1X1,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_2X2,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(VB_FULL, 0, 32)],
            },
            // Pass 1: 1x1 shading rate.
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_1X1, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetShadingRate {
                width: 1,
                height: 1,
                combiners: [0, 0],
            },
        ];
        if caps.has_pipeline_stats {
            cmds.push(D3d12ExecCommand::BeginQuery {
                query_heap_id: STATS_HEAP,
                query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
                index: 0,
            });
        }
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_VRS,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        if caps.has_pipeline_stats {
            cmds.push(D3d12ExecCommand::EndQuery {
                query_heap_id: STATS_HEAP,
                query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
                index: 0,
            });
        }
        // Pass 2: 2x2 coarse shading rate.
        cmds.extend([
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_2X2, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetShadingRate {
                width: 2,
                height: 2,
                combiners: [0, 0],
            },
        ]);
        if caps.has_pipeline_stats {
            cmds.push(D3d12ExecCommand::BeginQuery {
                query_heap_id: STATS_HEAP,
                query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
                index: 1,
            });
        }
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_VRS,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        if caps.has_pipeline_stats {
            cmds.push(D3d12ExecCommand::EndQuery {
                query_heap_id: STATS_HEAP,
                query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
                index: 1,
            });
            cmds.push(D3d12ExecCommand::ResolveQueryData {
                query_heap_id: STATS_HEAP,
                query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
                start_index: 0,
                num_queries: 2,
                dst_res_id: STATS_RB,
                aligned_dst_offset: 0,
            });
        }
        cmds.extend([
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_1X1,
                dst_offset: 0,
                row_pitch,
                width: W,
                height: H,
                src_tex_id: RT_1X1,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_2X2,
                dst_offset: 0,
                row_pitch,
                width: W,
                height: H,
                src_tex_id: RT_2X2,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);

        let batch = exec
            .execute_batch(
                &resources,
                &[(VB_FULL, vb.as_slice())],
                &[
                    (RB_1X1, rb_bytes as usize),
                    (RB_2X2, rb_bytes as usize),
                    (
                        STATS_RB,
                        (2 * D3D12_PIPELINE_STATISTICS_STRIDE_BYTES) as usize,
                    ),
                ],
                &[pso_vrs],
                &[],
                &cmds,
                None,
            )
            .expect("entry538 VRS 1x1 vs 2x2 batch");

        let img1 = find_rb(&batch.readback_buffers, RB_1X1);
        let img2 = find_rb(&batch.readback_buffers, RB_2X2);
        // 1x1 must have distinct values on adjacent pixels.
        assert_ne!(
            px(img1, rp, 10, 10)[0],
            px(img1, rp, 11, 10)[0],
            "1x1 X gradient distinct"
        );
        assert_ne!(
            px(img1, rp, 10, 10)[1],
            px(img1, rp, 10, 11)[1],
            "1x1 Y gradient distinct"
        );
        assert_px_near(px(img1, rp, 10, 10), [40, 40, 64, 255], 1, "1x1 (10,10)");

        let mut uniform_blocks = 0usize;
        let total_blocks = ((W / 2) * (H / 2)) as usize;
        for by in 0..(H / 2) as usize {
            for bx in 0..(W / 2) as usize {
                let p00 = px(img2, rp, bx * 2, by * 2);
                let p10 = px(img2, rp, bx * 2 + 1, by * 2);
                let p01 = px(img2, rp, bx * 2, by * 2 + 1);
                let p11 = px(img2, rp, bx * 2 + 1, by * 2 + 1);
                if p00 == p10 && p00 == p01 && p00 == p11 && p00[3] == 255 {
                    uniform_blocks += 1;
                }
            }
        }
        assert_eq!(
            uniform_blocks, total_blocks,
            "2x2 VRS must shade uniform 2x2 pixel blocks ({uniform_blocks}/{total_blocks})"
        );
        if caps.has_pipeline_stats {
            let sb = find_rb(&batch.readback_buffers, STATS_RB);
            let ps1 = read_u64(sb, 56);
            let ps2 = read_u64(sb, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES as usize + 56);
            eprintln!(
                "[entry538 PASS] vrs: ps_1x1={ps1} ps_2x2={ps2} uniform_2x2_blocks={uniform_blocks}/{total_blocks}"
            );
            assert_eq!(
                ps1, 4096,
                "1x1 fullscreen 64x64 must invoke 4096 PS invocations"
            );
            assert_eq!(
                ps2, 1024,
                "2x2 fullscreen 64x64 must invoke 1024 PS invocations"
            );
        } else {
            eprintln!("[entry538 PASS] vrs: uniform_2x2_blocks={uniform_blocks}/{total_blocks}");
        }
        exec.destroy_query_heap(STATS_HEAP);
    } else {
        eprintln!(
            "[entry538 skip] vrs: adapter lacks 2x2 fragment shading rate (fsr={} max={}x{})",
            caps.has_fsr, caps.fsr_max_size[0], caps.fsr_max_size[1]
        );
    }

    assert_zero_leaks(&mut exec, &all_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Six High-Precision and Packed Formats (upload + cs_6_6 + ps_6_6 + readback)
// ============================================================================

#[test]
fn entry538_packed_hdr_and_snorm_unorm16_formats_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, _caps, cache_dir)) = open_executor("packed_hdr_formats") else {
        return;
    };

    const W: u32 = 8;
    const H: u32 = 8;
    let rp_2b = align_up_u32(W * 2, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rp_4b = align_up_u32(W * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rp_8b = align_up_u32(W * 8, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let sz_2b = u64::from(rp_2b) * u64::from(H);
    let sz_4b = u64::from(rp_4b) * u64::from(H);
    let sz_8b = u64::from(rp_8b) * u64::from(H);

    // Fullscreen triangle VS (no VB needed).
    let fs_vs_hlsl = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.5, 1.0);
}
"#;
    let (fs_vs_spv, _) = compile_hlsl_opt("e538_fmt_vs", fs_vs_hlsl, "VSMain", "vs_5_0", 0);

    // Compute sampling shaders: float4 SRV -> float4[4] UAV, int SRV -> int[4] UAV.
    let cs_float_hlsl = r#"
Texture2D<float4> gTex : register(t0);
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    gOut[0] = gTex.Load(int3(0, 0, 0));
    gOut[1] = gTex.Load(int3(1, 0, 0));
    gOut[2] = gTex.Load(int3(2, 0, 0));
    gOut[3] = gTex.Load(int3(3, 0, 0));
}
"#;
    let cs_sint_hlsl = r#"
Texture2D<int> gTex : register(t0);
RWStructuredBuffer<int> gOut : register(u0);
[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    gOut[0] = gTex.Load(int3(0, 0, 0));
    gOut[1] = gTex.Load(int3(1, 0, 0));
    gOut[2] = gTex.Load(int3(2, 0, 0));
    gOut[3] = gTex.Load(int3(3, 0, 0));
}
"#;
    let (cs_f_spv, cs_f_b) = compile_hlsl_opt("e538_cs_f", cs_float_hlsl, "CSMain", "cs_6_6", 0);
    let (cs_i_spv, cs_i_b) = compile_hlsl_opt("e538_cs_i", cs_sint_hlsl, "CSMain", "cs_6_6", 0);
    let cs_f_t0 = find_binding(&cs_f_b, 1, 0, 0);
    let cs_f_u0 = find_binding(&cs_f_b, 4, 0, 0);
    let cs_i_t0 = find_binding(&cs_i_b, 1, 0, 0);
    let cs_i_u0 = find_binding(&cs_i_b, 4, 0, 0);

    let ps_snorm_hlsl = r#"
float4 PSMain() : SV_Target0 { return float4(-0.75, 0.0, 0.5, -1.0); }
"#;
    let ps_unorm16_hlsl = r#"
float4 PSMain() : SV_Target0 { return float4(0.125, 0.5, 0.875, 1.0); }
"#;
    let ps_rgb10a2_hlsl = r#"
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint x = (uint)pos.x;
    float a = (float)(x & 3u) / 3.0;
    return float4(0.25, 0.75, 1.0, a);
}
"#;
    let ps_r11g11b10_hlsl = r#"
float4 PSMain() : SV_Target0 { return float4(1.5, 6.25, 12.0, 1.0); }
"#;
    let ps_r16f_hlsl = r#"
float PSMain(float4 pos : SV_Position) : SV_Target0 {
    return ((uint)pos.x < 4u) ? 5.5 : -2.25;
}
"#;
    let ps_r32i_hlsl = r#"
int PSMain(float4 pos : SV_Position) : SV_Target0 {
    return ((uint)pos.x < 4u) ? -42001 : 123456;
}
"#;

    let (ps_snorm_spv, _) = compile_hlsl_opt(
        "e538_ps_snorm",
        ps_snorm_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_unorm16_spv, _) = compile_hlsl_opt(
        "e538_ps_unorm16",
        ps_unorm16_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_rgb10a2_spv, _) = compile_hlsl_opt(
        "e538_ps_rgb10a2",
        ps_rgb10a2_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_r11g11b10_spv, _) = compile_hlsl_opt(
        "e538_ps_r11g11b10",
        ps_r11g11b10_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_r16f_spv, _) = compile_hlsl_opt(
        "e538_ps_r16f",
        ps_r16f_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_r32i_spv, _) = compile_hlsl_opt(
        "e538_ps_r32i",
        ps_r32i_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    struct FormatCase {
        dxgi_fmt: u32,
        name: &'static str,
        row_pitch: u32,
        tex_rb_sz: u64,
        is_sint: bool,
        ps_spv: Vec<u32>,
    }
    let formats = [
        FormatCase {
            dxgi_fmt: DXGI_FORMAT_R16G16B16A16_SNORM,
            name: "R16G16B16A16_SNORM",
            row_pitch: rp_8b,
            tex_rb_sz: sz_8b,
            is_sint: false,
            ps_spv: ps_snorm_spv,
        },
        FormatCase {
            dxgi_fmt: DXGI_FORMAT_R16G16B16A16_UNORM,
            name: "R16G16B16A16_UNORM",
            row_pitch: rp_8b,
            tex_rb_sz: sz_8b,
            is_sint: false,
            ps_spv: ps_unorm16_spv,
        },
        FormatCase {
            dxgi_fmt: DXGI_FORMAT_R10G10B10A2_UNORM,
            name: "R10G10B10A2_UNORM",
            row_pitch: rp_4b,
            tex_rb_sz: sz_4b,
            is_sint: false,
            ps_spv: ps_rgb10a2_spv,
        },
        FormatCase {
            dxgi_fmt: DXGI_FORMAT_R11G11B10_FLOAT,
            name: "R11G11B10_FLOAT",
            row_pitch: rp_4b,
            tex_rb_sz: sz_4b,
            is_sint: false,
            ps_spv: ps_r11g11b10_spv,
        },
        FormatCase {
            dxgi_fmt: DXGI_FORMAT_R16_FLOAT,
            name: "R16_FLOAT",
            row_pitch: rp_2b,
            tex_rb_sz: sz_2b,
            is_sint: false,
            ps_spv: ps_r16f_spv,
        },
        FormatCase {
            dxgi_fmt: DXGI_FORMAT_R32_SINT,
            name: "R32_SINT",
            row_pitch: rp_4b,
            tex_rb_sz: sz_4b,
            is_sint: true,
            ps_spv: ps_r32i_spv,
        },
    ];

    // Prepare upload buffers for the 6 formats.
    let mut upload_data: [Vec<u8>; 6] = [
        vec![0u8; sz_8b as usize],
        vec![0u8; sz_8b as usize],
        vec![0u8; sz_4b as usize],
        vec![0u8; sz_4b as usize],
        vec![0u8; sz_2b as usize],
        vec![0u8; sz_4b as usize],
    ];
    // 0: R16G16B16A16_SNORM
    for (x, vals) in [
        [-32767i16, -16384, 8192, 32767],
        [-32768, 0, 16384, -8192],
        [1000, -1000, 20000, -20000],
        [0, 32767, -32767, 16383],
    ]
    .iter()
    .enumerate()
    {
        for (c, &v) in vals.iter().enumerate() {
            let off = x * 8 + c * 2;
            upload_data[0][off..off + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    // 1: R16G16B16A16_UNORM
    for (x, vals) in [
        [0u16, 16384, 49152, 65535],
        [65535, 32768, 12345, 0],
        [1000, 2000, 3000, 4000],
        [32767, 32768, 65534, 1],
    ]
    .iter()
    .enumerate()
    {
        for (c, &v) in vals.iter().enumerate() {
            let off = x * 8 + c * 2;
            upload_data[1][off..off + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    // 2: R10G10B10A2_UNORM
    for (x, &p) in [
        pack_r10g10b10a2_unorm(1023, 512, 100, 2),
        pack_r10g10b10a2_unorm(0, 1023, 256, 0),
        pack_r10g10b10a2_unorm(333, 666, 999, 1),
        pack_r10g10b10a2_unorm(777, 111, 555, 3),
    ]
    .iter()
    .enumerate()
    {
        upload_data[2][x * 4..x * 4 + 4].copy_from_slice(&p.to_le_bytes());
    }
    // 3: R11G11B10_FLOAT (HDR >1.0)
    for (x, &p) in [
        pack_r11g11b10_float(2.0, 4.5, 8.0),
        pack_r11g11b10_float(0.5, 16.0, 32.0),
        pack_r11g11b10_float(1.25, 3.75, 0.0),
        pack_r11g11b10_float(100.0, 0.25, 64.0),
    ]
    .iter()
    .enumerate()
    {
        upload_data[3][x * 4..x * 4 + 4].copy_from_slice(&p.to_le_bytes());
    }
    // 4: R16_FLOAT (negative + HDR >1.0)
    for (x, &v) in [3.25f32, -1.5, 12.0, -0.25].iter().enumerate() {
        let bits = f32_to_f16_bits(v);
        upload_data[4][x * 2..x * 2 + 2].copy_from_slice(&bits.to_le_bytes());
    }
    // 5: R32_SINT (negative + large positive)
    for (x, &v) in [-1_234_567i32, 987_654, i32::MIN + 7, 2_000_000]
        .iter()
        .enumerate()
    {
        upload_data[5][x * 4..x * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }

    let cs_f_pso = D3d12ExecComputePsoSpec {
        id: 538_200,
        cs_spirv: cs_f_spv,
        bindings: cs_f_b,
    };
    let cs_i_pso = D3d12ExecComputePsoSpec {
        id: 538_201,
        cs_spirv: cs_i_spv,
        bindings: cs_i_b,
    };

    let mut all_ids = Vec::new();
    for (
        idx,
        FormatCase {
            dxgi_fmt,
            name,
            row_pitch,
            tex_rb_sz,
            is_sint,
            ps_spv,
        },
    ) in formats.into_iter().enumerate()
    {
        let base = 538_300u64 + (idx as u64) * 10;
        let tex_up = base;
        let tex_rt = base + 1;
        let up_buf = base + 2;
        let uav_buf = base + 3;
        let cs_rb = base + 4;
        let rt_rb = base + 5;
        let pso_id = base + 6;
        all_ids.extend([tex_up, tex_rt, up_buf, uav_buf, cs_rb, rt_rb]);

        let pso = default_gfx_pso(
            pso_id,
            fs_vs_spv.clone(),
            ps_spv,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            dxgi_fmt,
        );
        let cs_pso_id = if is_sint { 538_201 } else { 538_200 };
        let t0 = if is_sint { cs_i_t0 } else { cs_f_t0 };
        let u0 = if is_sint { cs_i_u0 } else { cs_f_u0 };
        let uav_size = if is_sint { 16u64 } else { 64u64 };

        let resources = [
            make_tex2d_spec(tex_up, W, H, dxgi_fmt, false, false),
            make_tex2d_spec(tex_rt, W, H, dxgi_fmt, false, true),
            make_buffer_spec(up_buf, tex_rb_sz, true, false),
            make_buffer_spec(uav_buf, 256, false, false),
            make_buffer_spec(cs_rb, 256, false, true),
            make_buffer_spec(rt_rb, tex_rb_sz, false, true),
        ];
        let cmds = vec![
            D3d12ExecCommand::ResourceBarrier {
                resource_id: tex_up,
                before: 0,
                after: D3D12_RESOURCE_STATE_COPY_DEST,
            },
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_up,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: up_buf,
                src_offset: 0,
                row_pitch,
                width: W,
                height: H,
                depth: 1,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: tex_up,
                before: D3D12_RESOURCE_STATE_COPY_DEST,
                after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            },
            D3d12ExecCommand::Dispatch {
                pso_id: cs_pso_id,
                bindings: vec![
                    tex_srv_slot(SHADER_STAGE_COMPUTE_BIT, t0, tex_up, dxgi_fmt),
                    storage_slot(SHADER_STAGE_COMPUTE_BIT, u0, 4, uav_buf, uav_size),
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: uav_buf,
                before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: cs_rb,
                dst_offset: 0,
                src_id: uav_buf,
                src_offset: 0,
                num_bytes: uav_size,
            },
            // Render via ps_6_6 into tex_rt and copy back.
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(tex_rt, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rt_rb,
                dst_offset: 0,
                row_pitch,
                width: W,
                height: H,
                src_tex_id: tex_rt,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let batch = exec
            .execute_batch(
                &resources,
                &[(up_buf, upload_data[idx].as_slice())],
                &[(cs_rb, uav_size as usize), (rt_rb, tex_rb_sz as usize)],
                &[pso],
                &[cs_f_pso.clone(), cs_i_pso.clone()],
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("entry538 format {name} batch failed: {e:?}"));

        let cs_bytes = find_rb(&batch.readback_buffers, cs_rb);
        let rt_bytes = find_rb(&batch.readback_buffers, rt_rb);
        let rp = row_pitch as usize;

        match dxgi_fmt {
            DXGI_FORMAT_R16G16B16A16_SNORM => {
                let got0 = [
                    read_f32(cs_bytes, 0),
                    read_f32(cs_bytes, 4),
                    read_f32(cs_bytes, 8),
                    read_f32(cs_bytes, 12),
                ];
                let exp0 = [-1.0f32, -16384.0 / 32767.0, 8192.0 / 32767.0, 1.0];
                for c in 0..4 {
                    assert!(
                        (got0[c] - exp0[c]).abs() < 1e-4,
                        "{name} cs[0][{c}] got {} expected {}",
                        got0[c],
                        exp0[c]
                    );
                }
                let got1_r = read_f32(cs_bytes, 16);
                assert!(
                    (got1_r + 1.0).abs() < 1e-4,
                    "{name} cs[1].r (-32768 clamp) got {got1_r}"
                );
                let rt_px = [
                    read_i16(rt_bytes, rp + 8),
                    read_i16(rt_bytes, rp + 10),
                    read_i16(rt_bytes, rp + 12),
                    read_i16(rt_bytes, rp + 14),
                ];
                let exp_px = [-24575i16, 0, 16384, -32767];
                for c in 0..4 {
                    assert!(
                        (rt_px[c] as i32 - exp_px[c] as i32).abs() <= 2,
                        "{name} rt[{c}] got {:?} expected {:?}",
                        rt_px,
                        exp_px
                    );
                }
            }
            DXGI_FORMAT_R16G16B16A16_UNORM => {
                let got0 = [
                    read_f32(cs_bytes, 0),
                    read_f32(cs_bytes, 4),
                    read_f32(cs_bytes, 8),
                    read_f32(cs_bytes, 12),
                ];
                let exp0 = [0.0f32, 16384.0 / 65535.0, 49152.0 / 65535.0, 1.0];
                for c in 0..4 {
                    assert!(
                        (got0[c] - exp0[c]).abs() < 1e-4,
                        "{name} cs[0][{c}] got {} expected {}",
                        got0[c],
                        exp0[c]
                    );
                }
                let rt_px = [
                    read_u16(rt_bytes, rp + 8),
                    read_u16(rt_bytes, rp + 10),
                    read_u16(rt_bytes, rp + 12),
                    read_u16(rt_bytes, rp + 14),
                ];
                let exp_px = [8192u16, 32768, 57343, 65535];
                for c in 0..4 {
                    assert!(
                        (rt_px[c] as i32 - exp_px[c] as i32).abs() <= 2,
                        "{name} rt[{c}] got {:?} expected {:?}",
                        rt_px,
                        exp_px
                    );
                }
            }
            DXGI_FORMAT_R10G10B10A2_UNORM => {
                let got0 = [
                    read_f32(cs_bytes, 0),
                    read_f32(cs_bytes, 4),
                    read_f32(cs_bytes, 8),
                    read_f32(cs_bytes, 12),
                ];
                let exp0 = [1.0f32, 512.0 / 1023.0, 100.0 / 1023.0, 2.0 / 3.0];
                for c in 0..4 {
                    assert!(
                        (got0[c] - exp0[c]).abs() < 1e-3,
                        "{name} cs[0][{c}] got {} expected {}",
                        got0[c],
                        exp0[c]
                    );
                }
                for x in 0..4usize {
                    let p = unpack_r10g10b10a2_unorm(read_u32(rt_bytes, rp + x * 4));
                    assert!(
                        (p[0] as i32 - 256).abs() <= 1,
                        "{name} rt x={x} R got {}",
                        p[0]
                    );
                    assert!(
                        (p[1] as i32 - 767).abs() <= 1,
                        "{name} rt x={x} G got {}",
                        p[1]
                    );
                    assert_eq!(p[2], 1023, "{name} rt x={x} B exact");
                    assert_eq!(p[3], x as u32, "{name} rt x={x} 2-bit alpha exact");
                }
            }
            DXGI_FORMAT_R11G11B10_FLOAT => {
                let got0 = [
                    read_f32(cs_bytes, 0),
                    read_f32(cs_bytes, 4),
                    read_f32(cs_bytes, 8),
                ];
                assert_eq!(got0, [2.0, 4.5, 8.0], "{name} cs[0] HDR >1.0 exact");
                let got1 = [
                    read_f32(cs_bytes, 16),
                    read_f32(cs_bytes, 20),
                    read_f32(cs_bytes, 24),
                ];
                assert_eq!(got1, [0.5, 16.0, 32.0], "{name} cs[1] HDR >1.0 exact");
                let rt_px = unpack_r11g11b10_float(read_u32(rt_bytes, rp + 4));
                assert_eq!(rt_px, [1.5, 6.25, 12.0], "{name} rt HDR >1.0 exact");
            }
            DXGI_FORMAT_R16_FLOAT => {
                assert_eq!(read_f32(cs_bytes, 0), 3.25, "{name} cs[0] HDR >1.0");
                assert_eq!(read_f32(cs_bytes, 16), -1.5, "{name} cs[1] negative");
                assert_eq!(read_f32(cs_bytes, 32), 12.0, "{name} cs[2] HDR >1.0");
                assert_eq!(read_f32(cs_bytes, 48), -0.25, "{name} cs[3] negative");
                let rt_pos = f16_bits_to_f32(read_u16(rt_bytes, rp + 2));
                let rt_neg = f16_bits_to_f32(read_u16(rt_bytes, rp + 10));
                assert_eq!(rt_pos, 5.5, "{name} rt positive HDR exact");
                assert_eq!(rt_neg, -2.25, "{name} rt negative exact");
            }
            DXGI_FORMAT_R32_SINT => {
                assert_eq!(read_i32(cs_bytes, 0), -1_234_567, "{name} cs[0] negative");
                assert_eq!(read_i32(cs_bytes, 4), 987_654, "{name} cs[1] positive");
                assert_eq!(
                    read_i32(cs_bytes, 8),
                    i32::MIN + 7,
                    "{name} cs[2] near INT_MIN"
                );
                assert_eq!(
                    read_i32(cs_bytes, 12),
                    2_000_000,
                    "{name} cs[3] large positive"
                );
                assert_eq!(
                    read_i32(rt_bytes, rp + 4),
                    -42_001,
                    "{name} rt negative exact"
                );
                assert_eq!(
                    read_i32(rt_bytes, rp + 20),
                    123_456,
                    "{name} rt positive exact"
                );
            }
            _ => unreachable!(),
        }
        eprintln!(
            "[entry538 PASS] format {name}: upload + cs_6_6 load + ps_6_6 RT + readback exact"
        );
    }

    // Also verify ClearRtv + full and partial-box ClearTextureRegion on R11G11B10_FLOAT (DXGI 26).
    {
        const R11_RT: u64 = 538_401;
        const R11_RB_RTV: u64 = 538_402;
        const R11_RB_UAV: u64 = 538_403;
        const R11_RB_BOX: u64 = 538_404;
        all_ids.extend([R11_RT, R11_RB_RTV, R11_RB_UAV, R11_RB_BOX]);
        let resources = [
            make_tex2d_spec(R11_RT, W, H, DXGI_FORMAT_R11G11B10_FLOAT, false, true),
            make_buffer_spec(R11_RB_RTV, sz_4b, false, true),
            make_buffer_spec(R11_RB_UAV, sz_4b, false, true),
            make_buffer_spec(R11_RB_BOX, sz_4b, false, true),
        ];
        let hdr_clear = [2.5f32, 5.0, 9.0, 1.0];
        let box_clear = [4.0f32, 8.5, 16.0, 1.0];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: R11_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: hdr_clear,
                rects: Vec::new(),
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: R11_RB_RTV,
                dst_offset: 0,
                row_pitch: rp_4b,
                width: W,
                height: H,
                src_tex_id: R11_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::ClearTextureRegion {
                dst_id: R11_RT,
                mip_slice: 0,
                array_slice: 0,
                color_bits: hdr_clear.map(f32::to_bits),
                dst_box: None,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: R11_RB_UAV,
                dst_offset: 0,
                row_pitch: rp_4b,
                width: W,
                height: H,
                src_tex_id: R11_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
            // Partial sub-box clear exercises the encode_dxgi_clear_texel staging copy path.
            D3d12ExecCommand::ClearTextureRegion {
                dst_id: R11_RT,
                mip_slice: 0,
                array_slice: 0,
                color_bits: box_clear.map(f32::to_bits),
                dst_box: Some([1, 1, 0, 4, 4, 1]),
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: R11_RB_BOX,
                dst_offset: 0,
                row_pitch: rp_4b,
                width: W,
                height: H,
                src_tex_id: R11_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let batch = exec
            .execute_batch(
                &resources,
                &[],
                &[
                    (R11_RB_RTV, sz_4b as usize),
                    (R11_RB_UAV, sz_4b as usize),
                    (R11_RB_BOX, sz_4b as usize),
                ],
                &[],
                &[],
                &cmds,
                None,
            )
            .expect("entry538 R11G11B10_FLOAT clear batch");
        let rtv_got =
            unpack_r11g11b10_float(read_u32(find_rb(&batch.readback_buffers, R11_RB_RTV), 0));
        let uav_got =
            unpack_r11g11b10_float(read_u32(find_rb(&batch.readback_buffers, R11_RB_UAV), 0));
        let box_bytes = find_rb(&batch.readback_buffers, R11_RB_BOX);
        let box_out = unpack_r11g11b10_float(read_u32(box_bytes, 0));
        let box_in = unpack_r11g11b10_float(read_u32(box_bytes, 2 * rp_4b as usize + 2 * 4));
        assert_eq!(
            rtv_got,
            [2.5, 5.0, 9.0],
            "R11G11B10_FLOAT ClearRtv HDR exact"
        );
        assert_eq!(
            uav_got,
            [2.5, 5.0, 9.0],
            "R11G11B10_FLOAT ClearTextureRegion HDR exact"
        );
        assert_eq!(
            box_out,
            [2.5, 5.0, 9.0],
            "R11G11B10_FLOAT partial ClearTextureRegion outside box untouched"
        );
        assert_eq!(
            box_in,
            [4.0, 8.5, 16.0],
            "R11G11B10_FLOAT partial ClearTextureRegion inside box HDR exact"
        );
        eprintln!("[entry538 PASS] R11G11B10_FLOAT ClearRtv + full & partial ClearTextureRegion HDR exact");
    }

    assert_zero_leaks(&mut exec, &all_ids);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
