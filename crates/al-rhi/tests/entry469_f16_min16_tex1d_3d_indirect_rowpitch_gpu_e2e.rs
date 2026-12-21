//! Entry #469: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Entry #468 `float16_t`, `min16float`, `min16int`, `min16uint`, `int16_t`, and
//!    `uint16_t` arithmetic, casts, math intrinsics (`abs`, `clamp`, `lerp`, `dot`,
//!    `mad`, `rcp`, `sqrt`, `sin`, `cos`), and `StructuredBuffer`/`RWStructuredBuffer`
//!    load/store across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`.
//! 2. Entry #468 `Texture1D`, `Texture1DArray`, and `Texture3D` `Sample`, `SampleLevel`,
//!    `SampleGrad`, `SampleBias`, `Load`, and `GetDimensions` (base + mip-levels) across
//!    all 5 stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`).
//! 3. Multi-signature `ExecuteIndirect` in one batch combining `DrawIndirect`,
//!    `DrawIndexedIndirect` (with count buffer), `DispatchIndirect`,
//!    `DispatchIndirectCounted`, and `DispatchMeshIndirect` at non-zero offsets.
//! 4. Odd-width D3D12 256-byte row-pitch alignment (`13x7`, `37x19`, `65x33` across
//!    `R8_UNORM`, `R16G16_FLOAT`, `R8G8B8A8_UNORM`, and `R32G32B32A32_FLOAT`) through
//!    `CopyBufferToTexture` -> compute transform -> `CopyTextureToBuffer` readback with
//!    zero row-stride skew.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtDispatchTableRegion, D3d12ExecRtGeomSpec, D3d12ExecRtHitGroupSpec,
    D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, SbtAlignment, SbtRecord,
    AS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R8_UNORM: u32 = 61;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_RESOURCE_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
const D3D12_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_SRV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;

const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const DEC_ARRAY_STRIDE: u32 = 6;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry469_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_task: bool,
    supports_rt_pipeline: bool,
    supports_f16: bool,
    supports_i16: bool,
    supports_storage16: bool,
    supports_draw_indirect_count: bool,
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
            eprintln!("[entry469::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_task = vk_dev.supports_task_shader();
    let supports_rt_pipeline = info.capabilities.ray_tracing_pipeline;
    let supports_f16 = info.shader_float16;
    let supports_i16 = info.shader_int16;
    let supports_storage16 = info.storage_buffer_16bit_access;
    let supports_draw_indirect_count = info.draw_indirect_count;
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry469::{label}] adapter={} vendor=0x{:x} f16={} i16={} storage16={} mesh={} task={} rt={} drawIndirectCount={}",
        info.device_name,
        info.vendor_id,
        supports_f16,
        supports_i16,
        supports_storage16,
        supports_mesh,
        supports_task,
        supports_rt_pipeline,
        supports_draw_indirect_count,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_mesh,
        supports_task,
        supports_rt_pipeline,
        supports_f16,
        supports_i16,
        supports_storage16,
        supports_draw_indirect_count,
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
            if let Some(existing) = merged
                .iter_mut()
                .find(|m| m.spirv_binding == b.spirv_binding)
            {
                assert_eq!(
                    existing.kind, b.kind,
                    "binding conflict at spirv_binding {}: {} vs {}",
                    b.spirv_binding, existing.kind, b.kind
                );
            } else {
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

fn compile_hlsl_stage_raw(
    label: &str,
    source: &str,
    entry_point: &str,
    target: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<u32>, Vec<DxbcSpirvBinding>) {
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
    let raw_words = compiled.spirv.words.clone();
    validate_spirv(&raw_words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv({target}) failed: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(raw_words.clone())
        .unwrap_or_else(|e| panic!("[{label}] optimize_spirv_with_stats({target}) failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv({target}) failed: {e}"));
    if binding_shift == 0 {
        (raw_words, opt_words, compiled.bindings)
    } else {
        let mut shifted = opt_words;
        shift_spirv_bindings(&mut shifted, binding_shift);
        let mut shifted_bindings = compiled.bindings;
        for b in &mut shifted_bindings {
            b.spirv_binding = b.spirv_binding.saturating_add(binding_shift);
        }
        validate_spirv(&shifted)
            .unwrap_or_else(|e| panic!("[{label}] shifted validate_spirv({target}) failed: {e}"));
        (raw_words, shifted, shifted_bindings)
    }
}

fn compile_hlsl_stage(
    label: &str,
    source: &str,
    entry_point: &str,
    target: &str,
    binding_shift: u32,
) -> (Vec<u32>, Vec<DxbcSpirvBinding>) {
    let (_, opt, bindings) =
        compile_hlsl_stage_raw(label, source, entry_point, target, binding_shift);
    (opt, bindings)
}

fn collect_caps(words: &[u32]) -> BTreeSet<u32> {
    let mut caps = BTreeSet::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_CAPABILITY && wc >= 2 {
            caps.insert(words[i + 1]);
        }
        i += wc;
    }
    caps
}

fn collect_array_strides(words: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_DECORATE && wc >= 4 && words[i + 2] == DEC_ARRAY_STRIDE {
            out.push(words[i + 3]);
        }
        i += wc;
    }
    out
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    (val + align - 1) & !(align - 1)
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

fn tex_2d(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn tex_dim_mips(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn rt_full(id: u64) -> D3d12ExecRenderTarget {
    D3d12ExecRenderTarget {
        resource_id: id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    }
}

fn default_stencil_desc() -> D3d12ExecStencilOpDesc {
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
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_arr = [0u32; 8];
    rtv_arr[0] = rtv_format;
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
        depth_func: D3D12_CMP_LESS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil_desc(),
        back_stencil: default_stencil_desc(),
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
        rtv_formats: rtv_arr,
        dsv_format: 0,
    }
}

fn mesh_pso(
    id: u64,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut p = base_gfx_pso(id, Vec::new(), ps_spirv, bindings, rtv_format);
    p.as_spirv = as_spirv;
    p.ms_spirv = Some(ms_spirv);
    p
}

fn srv_buf_slot(binding: u32, res_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 2,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn uav_buf_slot(binding: u32, res_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 4,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn tex_srv_slot(
    binding: u32,
    res_id: u64,
    dxgi_format: u32,
    view_dimension: u32,
    mip_levels: u32,
    array_size: u32,
    stages: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id: res_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format,
            view_dimension,
            shader_4_component_mapping: 0x1688,
            first_array_slice: 0,
            array_size,
        },
    }
}

fn storage_img_slot(binding: u32, res_id: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 10,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id: res_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        },
    }
}

fn sampler_slot(binding: u32, max_lod: f32, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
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

fn readback_bytes(res: &al_rhi::d3d12_vk_exec::D3d12ExecBatchResult, id: u64) -> &[u8] {
    &res.readback_buffers
        .iter()
        .find(|(bid, _)| *bid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn u32_at(buf: &[u8], word_idx: usize) -> u32 {
    let o = word_idx * 4;
    u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
}

fn f32_at(buf: &[u8], word_idx: usize) -> f32 {
    f32::from_bits(u32_at(buf, word_idx))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = 127i32 - 14;
        let mut m = mant;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
    } else if exp == 31 {
        let f_exp = 0xFFu32 << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    } else {
        let f_exp = (exp + (127 - 15)) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    if exp == 255 {
        return (sign << 15) | (0x1F << 10) | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return (sign << 15) | (0x1F << 10);
    }
    if e <= 0 {
        if e < -10 {
            return sign << 15;
        }
        let m = (mant | 0x800000) >> (1 - e);
        return (sign << 15) | ((m + 0x1000) >> 13) as u16;
    }
    let mut half = (sign << 15) | ((e as u16) << 10) | ((mant >> 13) as u16);
    if (mant & 0x1000) != 0 {
        half = half.wrapping_add(1);
    }
    half
}

fn pack_f32_slice(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_u32_slice(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_i16_slice(vals: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_u16_slice(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_f16_slice(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

fn assert_near(actual: f32, expected: f32, tol: f32, label: &str) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "[{label}] mismatch: actual={actual} expected={expected} diff={} tol={tol}",
        (actual - expected).abs()
    );
}

struct SbtLayoutWrap {
    raygen: D3d12ExecRtDispatchTableRegion,
    miss: D3d12ExecRtDispatchTableRegion,
    hit_group: D3d12ExecRtDispatchTableRegion,
    callable: D3d12ExecRtDispatchTableRegion,
}

#[allow(clippy::too_many_arguments)]
fn build_single_tri_rt(
    exec: &mut D3d12VkExecutor,
    info: &VulkanAdapterInfo,
    rt_pso_id: u64,
    shaders: Vec<D3d12ExecRtShaderSpec>,
    base_res_id: u64,
    resources: &mut Vec<D3d12ExecResourceSpec>,
    uploads: &mut Vec<(u64, Vec<u8>)>,
    cmds: &mut Vec<D3d12ExecCommand>,
) -> (u64, SbtLayoutWrap) {
    let hit_groups = vec![D3d12ExecRtHitGroupSpec {
        name: "TriHG".to_owned(),
        group_type: 0,
        closest_hit_export: shaders
            .iter()
            .find(|s| s.stage == D3d12ExecRtShaderStage::ClosestHit)
            .map(|s| s.export_name.clone()),
        any_hit_export: None,
        intersection_export: None,
    }];
    let spec = D3d12ExecRtPsoSpec {
        id: rt_pso_id,
        shaders: shaders.clone(),
        hit_groups,
        max_recursion_depth: 1,
    };
    let handles = exec.ensure_rt_pso(&spec).expect("ensure_rt_pso");
    let align = SbtAlignment::from_adapter_props(
        info.rt_shader_group_handle_size,
        info.rt_shader_group_handle_alignment,
        info.rt_shader_group_base_alignment,
    );
    let rg_name = shaders
        .iter()
        .find(|s| s.stage == D3d12ExecRtShaderStage::RayGeneration)
        .expect("RayGen shader")
        .export_name
        .as_str();
    let ms_name = shaders
        .iter()
        .find(|s| s.stage == D3d12ExecRtShaderStage::Miss)
        .expect("Miss shader")
        .export_name
        .as_str();
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles[rg_name]),
        &[SbtRecord::handle_only(&handles[ms_name])],
        &[SbtRecord::handle_only(&handles["TriHG"])],
        &[],
    )
    .expect("pack_sbt_buffer");

    let vb_id = base_res_id;
    let blas_id = base_res_id + 1;
    let tlas_id = base_res_id + 2;
    let scratch_id = base_res_id + 3;
    let inst_id = base_res_id + 4;
    let sbt_id = base_res_id + 5;

    let tri_verts: [f32; 9] = [-2.0, -2.0, 2.0, 2.0, -2.0, 2.0, 0.0, 2.0, 2.0];
    let geom = vec![D3d12ExecRtGeomSpec::Triangles(
        D3d12ExecRtTriangleGeomSpec {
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
        },
    )];
    let blas_info = exec
        .query_rt_as_prebuild_info_geoms(false, &geom, 0)
        .expect("BLAS prebuild");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild");

    let mut inst_bytes = [0u8; 64];
    for (i, val) in [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ]
    .iter()
    .enumerate()
    {
        inst_bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    inst_bytes[48..52].copy_from_slice(&(0xFFu32 << 24).to_le_bytes());

    resources.extend([
        buf_spec(vb_id, 256, true, false),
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
        buf_spec(inst_id, 256, true, false),
        buf_spec(sbt_id, sbt_bytes.len().max(256) as u64, true, false),
    ]);
    uploads.push((vb_id, pack_f32_slice(&tri_verts)));
    uploads.push((inst_id, inst_bytes.to_vec()));
    uploads.push((sbt_id, sbt_bytes));

    cmds.extend([
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: blas_id,
            dst_offset: 0,
            scratch_res_id: scratch_id,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelGeometries(geom),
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
    ]);

    (
        tlas_id,
        SbtLayoutWrap {
            raygen: D3d12ExecRtDispatchTableRegion {
                res_id: sbt_id,
                offset: sbt_layout.raygen.offset,
                size: sbt_layout.raygen.size,
                stride: sbt_layout.raygen.stride,
            },
            miss: D3d12ExecRtDispatchTableRegion {
                res_id: sbt_id,
                offset: sbt_layout.miss.offset,
                size: sbt_layout.miss.size,
                stride: sbt_layout.miss.stride,
            },
            hit_group: D3d12ExecRtDispatchTableRegion {
                res_id: sbt_id,
                offset: sbt_layout.hit_group.offset,
                size: sbt_layout.hit_group.size,
                stride: sbt_layout.hit_group.stride,
            },
            callable: D3d12ExecRtDispatchTableRegion::default(),
        },
    )
}

const FULLSCREEN_VS_HLSL: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
"#;

const PASS_THROUGH_PS_HLSL: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn i) : SV_Target0 {
    return i.col;
}
"#;

const PASS_THROUGH_MS_PAYLOAD_HLSL: &str = r#"
struct P { uint dummy; };
struct V {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
[outputtopology("triangle")]
[numthreads(1,1,1)]
void main(uint tid : SV_GroupIndex, in payload P pl, out vertices V v[3], out indices uint3 tri[1]) {
    SetMeshOutputCounts(3, 1);
    float c = float(pl.dummy) * 0.0 + 1.0;
    v[0].pos = float4(-1.0, -1.0, 0.0, 1.0); v[0].col = float4(c, 0.0, 0.0, 1.0);
    v[1].pos = float4( 3.0, -1.0, 0.0, 1.0); v[1].col = float4(c, 0.0, 0.0, 1.0);
    v[2].pos = float4(-1.0,  3.0, 0.0, 1.0); v[2].col = float4(c, 0.0, 0.0, 1.0);
    tri[0] = uint3(0, 1, 2);
}
"#;

const MINIMAL_RT_MISS_HLSL: &str = r#"
struct Pay { float4 v; };
[shader("miss")]
void Miss(inout Pay p) { p.v = float4(0.0, 0.0, 0.0, 1.0); }
"#;

const MINIMAL_RT_CHIT_HLSL: &str = r#"
struct Pay { float4 v; };
[shader("closesthit")]
void ClosestHit(inout Pay p, BuiltInTriangleIntersectionAttributes a) {
    p.v = float4(a.barycentrics.x, a.barycentrics.y, 1.0, 1.0);
}
"#;

// ============================================================================
// Test 1: Entry #468 float16_t / min16float / min16int / min16uint / int16_t /
// uint16_t arithmetic, casts, math intrinsics, and StructuredBuffer/RWStructuredBuffer
// across cs_6_6, ps_6_6, ms_6_5, as_6_5, and lib_6_5.
// ============================================================================

fn wrap_stage_uav(target: &str, decls: &str, body: &str) -> (&'static str, String) {
    match target {
        "cs_6_6" => (
            "main",
            format!(
                "{decls}\n[numthreads(1,1,1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    uint idx = tid.x;\n    if (idx < 4u) {{\n{body}\n    }}\n}}"
            ),
        ),
        "ps_6_6" => (
            "main",
            format!(
                "{decls}\nfloat4 main(float4 pos : SV_Position) : SV_Target0 {{\n    uint idx = (uint)pos.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n    if (idx < 4u) {{\n{body}\n    }}\n    return outv;\n}}"
            ),
        ),
        "ms_6_5" => (
            "main",
            format!(
                "{decls}\nstruct V {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(1,1,1)]\nvoid main(uint3 gid : SV_GroupID, out vertices V v[3], out indices uint3 tri[1]) {{\n    SetMeshOutputCounts(3, 1);\n    uint idx = gid.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n    if (idx < 4u) {{\n{body}\n    }}\n    v[0].pos = float4(-1.0, -1.0, 0.0, 1.0); v[0].col = outv;\n    v[1].pos = float4( 3.0, -1.0, 0.0, 1.0); v[1].col = outv;\n    v[2].pos = float4(-1.0,  3.0, 0.0, 1.0); v[2].col = outv;\n    tri[0] = uint3(0, 1, 2);\n}}"
            ),
        ),
        "as_6_5" => (
            "main",
            format!(
                "{decls}\nstruct P {{ uint dummy; }};\ngroupshared P sP;\n[numthreads(1,1,1)]\nvoid main(uint3 gid : SV_GroupID) {{\n    uint idx = gid.x;\n    if (idx < 4u) {{\n{body}\n    }}\n    sP.dummy = idx;\n    DispatchMesh(1, 1, 1, sP);\n}}"
            ),
        ),
        _ => (
            "RayGen",
            format!(
                "{decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    uint idx = DispatchRaysIndex().x;\n    if (idx < 4u) {{\n{body}\n    }}\n}}"
            ),
        ),
    }
}

fn cpu_min16_eval(a: [f32; 4], iv: [i32; 2]) -> ([f32; 4], [u32; 2], [f32; 4]) {
    let b = [-a[0] + 0.5, -a[1] + 1.0, -a[2] + 1.5, -a[3] + 2.0];
    let c = [
        b[0].abs().clamp(0.0, 4.0),
        b[1].abs().clamp(0.0, 4.0),
        b[2].abs().clamp(0.0, 4.0),
        b[3].abs().clamp(0.0, 4.0),
    ];
    let d = [
        a[0] + (c[0] - a[0]) * 0.25,
        a[1] + (c[1] - a[1]) * 0.25,
        a[2] + (c[2] - a[2]) * 0.25,
        a[3] + (c[3] - a[3]) * 0.25,
    ];
    let m = [
        a[0] * b[0] + c[0],
        a[1] * b[1] + c[1],
        a[2] * b[2] + c[2],
        a[3] * b[3] + c[3],
    ];
    let dp = d[0] * m[0] + d[1] * m[1] + d[2] * m[2];
    let r = 1.0 / dp.abs().max(0.125);
    let s = r.abs().sqrt() + dp.sin() + dp.cos();
    let min_out = [d[0] + s, d[1] + s, d[2] + s, d[3] + s];
    let ic = [iv[0].abs().clamp(-4, 8), iv[1].abs().clamp(-4, 8)];
    let uv = [(ic[0] + 4) as u32, (ic[1] + 4) as u32];
    let outv = [d[0], d[1], s, uv[0] as f32];
    (min_out, uv, outv)
}

fn cpu_f16_eval(a: [f32; 4]) -> ([f32; 4], [f32; 4]) {
    let offs = [0.25f32, 0.5, 0.75, 1.0];
    let mut b = [0.0f32; 4];
    let mut cl = [0.0f32; 4];
    for i in 0..4 {
        b[i] = -a[i] * 1.5 + offs[i];
        let sub = b[i] - a[i];
        let quot = sub / a[i].abs().max(0.5);
        cl[i] = quot.min(b[i]).clamp(-2.0, 2.0);
    }
    let l = a[0] + (cl[0] - a[0]) * 0.5;
    let dp = a[0] * cl[0] + a[1] * cl[1] + a[2] * cl[2];
    let md = a[0] * b[0] + cl[0];
    let rc = 1.0 / md.abs().max(0.25);
    let sq = rc.abs().sqrt();
    let sc = l.sin() + dp.cos();
    let f32v = sq + sc + l;
    let iv = cl[1] as i32;
    let uv = cl[2].abs() as u32;
    let f16_out = [l + cl[0], dp + cl[1], md + cl[2], sq + cl[3]];
    let outv = [f32v, iv as f32, uv as f32, 1.0];
    (f16_out, outv)
}

fn cpu_i16_eval(iv: [i16; 2], uv: [u16; 2]) -> ([i16; 2], [u16; 2], [f32; 4]) {
    let mult_i = [2i32, 3];
    let add_i = [1i32, -1];
    let mult_u = [2u32, 3];
    let add_u = [1u32, 2];
    let mut ia = [0i16; 2];
    let mut um = [0u16; 2];
    for i in 0..2 {
        let v = i32::from(iv[i]);
        let ic = v.min((-v).max(-8)).clamp(-16, 16);
        let im = ic * mult_i[i] + add_i[i];
        ia[i] = im.abs() as i16;
        let u = u32::from(uv[i]);
        let uc = u.min(u.max(1)).clamp(0, 255);
        um[i] = (uc * mult_u[i] + add_u[i]) as u16;
    }
    let outv = [
        f32::from(ia[0]),
        f32::from(ia[1]),
        f32::from(um[0]),
        f32::from(um[1]),
    ];
    (ia, um, outv)
}

fn run_batch(
    exec: &mut D3d12VkExecutor,
    resources: &[D3d12ExecResourceSpec],
    uploads: &[(u64, Vec<u8>)],
    readbacks: &[(u64, usize)],
    gfx_psos: &[D3d12ExecGraphicsPsoSpec],
    cmp_psos: &[D3d12ExecComputePsoSpec],
    cmds: &[D3d12ExecCommand],
) -> Result<al_rhi::d3d12_vk_exec::D3d12ExecBatchResult, al_core::AlError> {
    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();
    exec.execute_batch(
        resources,
        &upload_refs,
        readbacks,
        gfx_psos,
        cmp_psos,
        cmds,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_stage_5way(
    env: &mut TestEnv,
    label: &str,
    target: &str,
    pso_id: u64,
    hlsl_entry: &str,
    hlsl_src: &str,
    bind_fn: impl FnOnce(&[DxbcSpirvBinding], u32) -> Vec<D3d12ExecBoundSlot>,
    resources: &mut Vec<D3d12ExecResourceSpec>,
    uploads: &mut Vec<(u64, Vec<u8>)>,
    gfx_psos: &mut Vec<D3d12ExecGraphicsPsoSpec>,
    cmp_psos: &mut Vec<D3d12ExecComputePsoSpec>,
    cmds: &mut Vec<D3d12ExecCommand>,
    rt_id: u64,
    rt_w: u32,
    rt_h: u32,
    invocations: u32,
    base_rt_res_id: u64,
) {
    let (_raw_words, opt_words, stage_bindings) =
        compile_hlsl_stage_raw(label, hlsl_src, hlsl_entry, target, 0);
    match target {
        "cs_6_6" => {
            cmp_psos.push(D3d12ExecComputePsoSpec {
                id: pso_id,
                cs_spirv: opt_words,
                bindings: convert_bindings(&stage_bindings),
            });
            let slots = bind_fn(&stage_bindings, SHADER_STAGE_COMPUTE_BIT);
            cmds.push(D3d12ExecCommand::Dispatch {
                pso_id,
                bindings: slots,
                x: invocations,
                y: 1,
                z: 1,
            });
        }
        "ps_6_6" => {
            let (vs_words, vs_binds) = compile_hlsl_stage(
                &format!("{label}_vs"),
                FULLSCREEN_VS_HLSL,
                "main",
                "vs_5_1",
                0,
            );
            let mut ps_words = opt_words;
            shift_spirv_bindings(&mut ps_words, PS_SPIRV_BINDING_OFFSET);
            let mut ps_binds_shifted = stage_bindings.clone();
            for b in &mut ps_binds_shifted {
                b.spirv_binding = b.spirv_binding.saturating_add(PS_SPIRV_BINDING_OFFSET);
            }
            let merged = merge_bindings(&[
                convert_bindings(&vs_binds),
                convert_bindings(&ps_binds_shifted),
            ]);
            gfx_psos.push(base_gfx_pso(
                pso_id,
                vs_words,
                ps_words,
                merged,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            ));
            let slots = bind_fn(&ps_binds_shifted, SHADER_STAGE_FRAGMENT_BIT);
            cmds.extend([
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![rt_full(rt_id)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[
                    0.0,
                    0.0,
                    rt_w as f32,
                    rt_h as f32,
                    0.0,
                    1.0,
                ]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
                D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
                D3d12ExecCommand::DrawInstanced {
                    pso_id,
                    bindings: slots,
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            ]);
        }
        "ms_6_5" => {
            let (ps_words, ps_binds) = compile_hlsl_stage(
                &format!("{label}_ps"),
                PASS_THROUGH_PS_HLSL,
                "main",
                "ps_6_6",
                PS_SPIRV_BINDING_OFFSET,
            );
            let merged = merge_bindings(&[
                convert_bindings(&stage_bindings),
                convert_bindings(&ps_binds),
            ]);
            gfx_psos.push(mesh_pso(
                pso_id,
                None,
                opt_words,
                ps_words,
                merged,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            ));
            let slots = bind_fn(&stage_bindings, SHADER_STAGE_MESH_EXT);
            cmds.extend([
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![rt_full(rt_id)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[
                    0.0,
                    0.0,
                    rt_w as f32,
                    rt_h as f32,
                    0.0,
                    1.0,
                ]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
                D3d12ExecCommand::DispatchMesh {
                    pso_id,
                    bindings: slots,
                    x: invocations,
                    y: 1,
                    z: 1,
                },
            ]);
        }
        "as_6_5" => {
            let mut as_words = opt_words;
            shift_spirv_bindings(&mut as_words, AS_SPIRV_BINDING_OFFSET);
            let mut as_binds_shifted = stage_bindings.clone();
            for b in &mut as_binds_shifted {
                b.spirv_binding = b.spirv_binding.saturating_add(AS_SPIRV_BINDING_OFFSET);
            }
            let (ms_words, ms_binds) = compile_hlsl_stage(
                &format!("{label}_ms"),
                PASS_THROUGH_MS_PAYLOAD_HLSL,
                "main",
                "ms_6_5",
                0,
            );
            let (ps_words, ps_binds) = compile_hlsl_stage(
                &format!("{label}_ps"),
                PASS_THROUGH_PS_HLSL,
                "main",
                "ps_6_6",
                PS_SPIRV_BINDING_OFFSET,
            );
            let merged = merge_bindings(&[
                convert_bindings(&as_binds_shifted),
                convert_bindings(&ms_binds),
                convert_bindings(&ps_binds),
            ]);
            gfx_psos.push(mesh_pso(
                pso_id,
                Some(as_words),
                ms_words,
                ps_words,
                merged,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            ));
            let slots = bind_fn(&as_binds_shifted, SHADER_STAGE_TASK_EXT);
            cmds.extend([
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![rt_full(rt_id)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[
                    0.0,
                    0.0,
                    rt_w as f32,
                    rt_h as f32,
                    0.0,
                    1.0,
                ]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, rt_w as i32, rt_h as i32]]),
                D3d12ExecCommand::DispatchMesh {
                    pso_id,
                    bindings: slots,
                    x: invocations,
                    y: 1,
                    z: 1,
                },
            ]);
        }
        "lib_6_5" => {
            let (miss_words, _) = compile_hlsl_stage(
                &format!("{label}_miss"),
                MINIMAL_RT_MISS_HLSL,
                "Miss",
                "lib_6_5",
                0,
            );
            let (chit_words, _) = compile_hlsl_stage(
                &format!("{label}_chit"),
                MINIMAL_RT_CHIT_HLSL,
                "ClosestHit",
                "lib_6_5",
                0,
            );
            let rt_shaders = vec![
                D3d12ExecRtShaderSpec {
                    export_name: hlsl_entry.to_owned(),
                    stage: D3d12ExecRtShaderStage::RayGeneration,
                    spirv: opt_words,
                    bindings: convert_bindings(&stage_bindings),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "Miss".to_owned(),
                    stage: D3d12ExecRtShaderStage::Miss,
                    spirv: miss_words,
                    bindings: Vec::new(),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "ClosestHit".to_owned(),
                    stage: D3d12ExecRtShaderStage::ClosestHit,
                    spirv: chit_words,
                    bindings: Vec::new(),
                },
            ];
            let (_tlas_id, sbt) = build_single_tri_rt(
                &mut env.exec,
                &env.info,
                pso_id,
                rt_shaders,
                base_rt_res_id,
                resources,
                uploads,
                cmds,
            );
            let slots = bind_fn(&stage_bindings, SHADER_STAGE_ALL_RT_KHR);
            cmds.push(D3d12ExecCommand::TraceRays {
                pso_id,
                bindings: slots,
                raygen: sbt.raygen,
                miss: sbt.miss,
                hit_group: sbt.hit_group,
                callable: sbt.callable,
                width: invocations,
                height: 1,
                depth: 1,
            });
        }
        other => panic!("unexpected target {other}"),
    }
}

#[test]
fn entry469_f16_min16_arith_intrinsics_buffers_all_5_stages_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("f16_min16") else {
        return;
    };

    let f_in: [[f32; 4]; 4] = [
        [0.5, -1.0, 1.5, 0.25],
        [-0.75, 0.5, -1.25, 2.0],
        [1.0, 0.25, -0.5, -1.5],
        [0.125, -0.375, 0.875, 1.125],
    ];
    let i_in: [[i32; 2]; 4] = [[-6, 3], [2, -10], [0, 7], [-3, -1]];
    let i16_in: [[i16; 2]; 4] = [[-6, 3], [12, -20], [-2, 5], [7, -9]];
    let u16_in: [[u16; 2]; 4] = [[0, 10], [200, 300], [5, 128], [42, 255]];

    let min16_decls = r#"
StructuredBuffer<min16float4> gMinIn : register(t0);
RWStructuredBuffer<min16float4> gMinOut : register(u0);
StructuredBuffer<min16int2> gMinI : register(t1);
RWStructuredBuffer<min16uint2> gMinU : register(u1);
RWStructuredBuffer<float4> gOut : register(u2);
"#;
    let min16_body = r#"
    min16float4 a = gMinIn[idx];
    min16float4 b = -a + min16float4(0.5, 1.0, 1.5, 2.0);
    min16float4 c = clamp(abs(b), min16float(0.0), min16float(4.0));
    min16float4 d = lerp(a, c, min16float(0.25));
    min16float4 m = mad(a, b, c);
    min16float dp = dot(d.xyz, m.xyz);
    min16float r = rcp(max(abs(dp), min16float(0.125)));
    min16float s = sqrt(abs(r)) + sin(dp) + cos(dp);
    min16int2 iv = gMinI[idx];
    min16int2 ic = clamp(abs(iv), min16int(-4), min16int(8));
    min16uint2 uv = min16uint2(uint(ic.x + 4), uint(ic.y + 4));
    gMinOut[idx] = d + min16float(s);
    gMinU[idx] = uv;
    gOut[idx] = float4(d.xy, float(s), float(uv.x));
"#;

    let f16_decls = r#"
StructuredBuffer<float16_t4> gF16In : register(t0);
RWStructuredBuffer<float16_t4> gF16Out : register(u0);
RWStructuredBuffer<float4> gOut : register(u1);
"#;
    let f16_body = r#"
    float16_t4 a = gF16In[idx];
    float16_t4 b = -a * float16_t(1.5h) + float16_t4(0.25h, 0.5h, 0.75h, 1.0h);
    float16_t4 sub = b - a;
    float16_t4 quot = sub / max(abs(a), float16_t(0.5h));
    float16_t4 cl = clamp(min(quot, b), float16_t(-2.0h), float16_t(2.0h));
    float16_t l = lerp(a.x, cl.x, float16_t(0.5h));
    float16_t dp = dot(a.xyz, cl.xyz);
    float16_t md = mad(a.x, b.x, cl.x);
    float16_t rc = rcp(max(abs(md), float16_t(0.25h)));
    float16_t sq = sqrt(abs(rc));
    float16_t sc = sin(l) + cos(dp);
    float f32v = float(sq) + float(sc) + float(min16float(l));
    int iv = int(cl.y);
    uint uv = uint(abs(cl.z));
    gF16Out[idx] = float16_t4(l, dp, md, sq) + cl;
    gOut[idx] = float4(f32v, float(iv), float(uv), 1.0);
"#;

    let i16_decls = r#"
StructuredBuffer<int16_t2> gI16In : register(t0);
RWStructuredBuffer<int16_t2> gI16Out : register(u0);
StructuredBuffer<uint16_t2> gU16In : register(t1);
RWStructuredBuffer<uint16_t2> gU16Out : register(u1);
RWStructuredBuffer<float4> gOut : register(u2);
"#;
    let i16_body = r#"
    int16_t2 iv = gI16In[idx];
    int16_t2 ic = clamp(min(iv, max(-iv, int16_t(-8))), int16_t(-16), int16_t(16));
    int16_t2 im = mad(ic, int16_t2(2, 3), int16_t2(1, -1));
    int16_t2 ia = abs(im);
    uint16_t2 uv = gU16In[idx];
    uint16_t2 uc = clamp(min(uv, max(uv, uint16_t(1u))), uint16_t(0u), uint16_t(255u));
    uint16_t2 um = mad(uc, uint16_t2(2u, 3u), uint16_t2(1u, 2u));
    gI16Out[idx] = ia;
    gU16Out[idx] = um;
    gOut[idx] = float4(float(ia.x), float(ia.y), float(um.x), float(um.y));
"#;

    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let mut ran_stages = 0usize;

    for (s_idx, target) in stages.iter().enumerate() {
        let is_dx12u = matches!(*target, "ms_6_5" | "as_6_5" | "lib_6_5");
        if *target == "ms_6_5" && !env.supports_mesh {
            eprintln!("[entry469::f16_min16] SKIP {target}: no mesh shader support");
            continue;
        }
        if *target == "as_6_5" && !(env.supports_mesh && env.supports_task) {
            eprintln!("[entry469::f16_min16] SKIP {target}: no task/mesh shader support");
            continue;
        }
        if *target == "lib_6_5" && !env.supports_rt_pipeline {
            eprintln!("[entry469::f16_min16] SKIP {target}: no RT pipeline support");
            continue;
        }

        // Strict capability check on compiled SPIR-V for all enabled stages.
        let (min_entry, min_src) = wrap_stage_uav(target, min16_decls, min16_body);
        let (min_raw, min_opt, _) = compile_hlsl_stage_raw(
            &format!("e469_min16_{target}"),
            &min_src,
            min_entry,
            target,
            0,
        );
        for words in [&min_raw, &min_opt] {
            let caps = collect_caps(words);
            assert!(
                !caps.contains(&CAP_FLOAT16),
                "[{target}] min16 emitted Float16 cap"
            );
            assert!(
                !caps.contains(&CAP_INT16),
                "[{target}] min16 emitted Int16 cap"
            );
            assert!(
                !caps.contains(&CAP_STORAGE_BUFFER_16BIT_ACCESS),
                "[{target}] min16 emitted StorageBuffer16BitAccess cap"
            );
        }

        // Part A: min16float / min16int / min16uint (32-bit storage on all stages).
        {
            let base = 100 + (s_idx as u64) * 100;
            let rt_id = base;
            let min_in_id = base + 1;
            let min_i_id = base + 2;
            let min_out_id = base + 3;
            let min_u_id = base + 4;
            let out_id = base + 5;
            let mut resources = vec![
                tex_2d(rt_id, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
                buf_spec(min_in_id, 256, true, false),
                buf_spec(min_i_id, 256, true, false),
                buf_spec(min_out_id, 256, false, true),
                buf_spec(min_u_id, 256, false, true),
                buf_spec(out_id, 256, false, true),
            ];
            let mut uploads = vec![
                (
                    min_in_id,
                    pack_f32_slice(&f_in.iter().flatten().copied().collect::<Vec<_>>()),
                ),
                (
                    min_i_id,
                    pack_u32_slice(&i_in.iter().flatten().map(|&v| v as u32).collect::<Vec<_>>()),
                ),
            ];
            let mut gfx_psos = Vec::new();
            let mut cmp_psos = Vec::new();
            let mut cmds = Vec::new();
            dispatch_stage_5way(
                &mut env,
                &format!("e469_min16_{target}"),
                target,
                1000 + (s_idx as u64) * 10,
                min_entry,
                &min_src,
                |b, st| {
                    vec![
                        srv_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredSrv, 0),
                            min_in_id,
                            256,
                            st,
                        ),
                        srv_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredSrv, 1),
                            min_i_id,
                            256,
                            st,
                        ),
                        uav_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredUav, 0),
                            min_out_id,
                            256,
                            st,
                        ),
                        uav_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredUav, 1),
                            min_u_id,
                            256,
                            st,
                        ),
                        uav_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredUav, 2),
                            out_id,
                            256,
                            st,
                        ),
                    ]
                },
                &mut resources,
                &mut uploads,
                &mut gfx_psos,
                &mut cmp_psos,
                &mut cmds,
                rt_id,
                4,
                1,
                4,
                base + 20,
            );
            let res = run_batch(
                &mut env.exec,
                &resources,
                &uploads,
                &[(min_out_id, 256), (min_u_id, 256), (out_id, 256)],
                &gfx_psos,
                &cmp_psos,
                &cmds,
            )
            .unwrap_or_else(|e| panic!("[min16::{target}] execute_batch failed: {e}"));
            let rb_min = readback_bytes(&res, min_out_id);
            let rb_u = readback_bytes(&res, min_u_id);
            let rb_out = readback_bytes(&res, out_id);
            for lane in 0..4 {
                let (exp_min, exp_u, exp_out) = cpu_min16_eval(f_in[lane], i_in[lane]);
                for c in 0..4 {
                    assert_near(
                        f32_at(rb_min, lane * 4 + c),
                        exp_min[c],
                        0.02,
                        &format!("min16::{target} lane={lane} gMinOut.{c}"),
                    );
                    assert_near(
                        f32_at(rb_out, lane * 4 + c),
                        exp_out[c],
                        0.02,
                        &format!("min16::{target} lane={lane} gOut.{c}"),
                    );
                }
                assert_eq!(
                    u32_at(rb_u, lane * 2),
                    exp_u[0],
                    "[min16::{target}] lane={lane} gMinU.x"
                );
                assert_eq!(
                    u32_at(rb_u, lane * 2 + 1),
                    exp_u[1],
                    "[min16::{target}] lane={lane} gMinU.y"
                );
            }
        }

        // Part B: explicit float16_t
        if !is_dx12u || (env.supports_f16 && env.supports_storage16) {
            let (f16_entry, f16_src) = wrap_stage_uav(target, f16_decls, f16_body);
            let (f16_raw, f16_opt, _) = compile_hlsl_stage_raw(
                &format!("e469_f16_{target}"),
                &f16_src,
                f16_entry,
                target,
                0,
            );
            for words in [&f16_raw, &f16_opt] {
                let caps = collect_caps(words);
                assert!(
                    !caps.contains(&CAP_INT16),
                    "[{target}] f16 emitted Int16 cap"
                );
                if is_dx12u {
                    assert!(
                        caps.contains(&CAP_FLOAT16),
                        "[{target}] f16 missing Float16 cap"
                    );
                    assert!(
                        caps.contains(&CAP_STORAGE_BUFFER_16BIT_ACCESS),
                        "[{target}] f16 missing StorageBuffer16BitAccess cap"
                    );
                }
            }
            let base = 2000 + (s_idx as u64) * 100;
            let rt_id = base;
            let f16_in_id = base + 1;
            let f16_out_id = base + 2;
            let out_id = base + 3;
            let in_strides = collect_array_strides(&f16_raw);
            let f16_stride = in_strides
                .first()
                .copied()
                .unwrap_or(if is_dx12u { 8 } else { 16 });
            let f16_in_stride = f16_stride as usize;
            if is_dx12u && f16_in_stride != 8 {
                eprintln!(
                    "[entry469::f16::{target}] NOTE: shader emitted ArrayStride={f16_in_stride} for float16_t4 (expected 8); verifying arithmetic with emitted stride"
                );
            }
            let in_bytes = if is_dx12u {
                let mut bytes = vec![0u8; 4 * f16_in_stride];
                for (lane, src_lane) in f_in.iter().enumerate() {
                    let row = pack_f16_slice(src_lane);
                    let o = lane * f16_in_stride;
                    bytes[o..o + 8].copy_from_slice(&row);
                }
                bytes
            } else {
                pack_f32_slice(&f_in.iter().flatten().copied().collect::<Vec<_>>())
            };
            let mut resources = vec![
                tex_2d(rt_id, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
                buf_spec(f16_in_id, 256, true, false),
                buf_spec(f16_out_id, 256, false, true),
                buf_spec(out_id, 256, false, true),
            ];
            let mut uploads = vec![(f16_in_id, in_bytes)];
            let mut gfx_psos = Vec::new();
            let mut cmp_psos = Vec::new();
            let mut cmds = Vec::new();
            dispatch_stage_5way(
                &mut env,
                &format!("e469_f16_{target}"),
                target,
                1001 + (s_idx as u64) * 10,
                f16_entry,
                &f16_src,
                |b, st| {
                    vec![
                        srv_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredSrv, 0),
                            f16_in_id,
                            256,
                            st,
                        ),
                        uav_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredUav, 0),
                            f16_out_id,
                            256,
                            st,
                        ),
                        uav_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredUav, 1),
                            out_id,
                            256,
                            st,
                        ),
                    ]
                },
                &mut resources,
                &mut uploads,
                &mut gfx_psos,
                &mut cmp_psos,
                &mut cmds,
                rt_id,
                4,
                1,
                4,
                base + 20,
            );
            let res = run_batch(
                &mut env.exec,
                &resources,
                &uploads,
                &[(f16_out_id, 256), (out_id, 256)],
                &gfx_psos,
                &cmp_psos,
                &cmds,
            )
            .unwrap_or_else(|e| panic!("[f16::{target}] execute_batch failed: {e}"));
            let rb_f16 = readback_bytes(&res, f16_out_id);
            let rb_out = readback_bytes(&res, out_id);
            for (lane, src_lane) in f_in.iter().enumerate() {
                let (exp_f16, exp_out) = cpu_f16_eval(*src_lane);
                for c in 0..4 {
                    let actual_f16 = if is_dx12u {
                        let o = lane * f16_in_stride + c * 2;
                        f16_to_f32(u16::from_le_bytes([rb_f16[o], rb_f16[o + 1]]))
                    } else {
                        f32_at(rb_f16, lane * 4 + c)
                    };
                    assert_near(
                        actual_f16,
                        exp_f16[c],
                        0.05,
                        &format!("f16::{target} lane={lane} gF16Out.{c}"),
                    );
                    assert_near(
                        f32_at(rb_out, lane * 4 + c),
                        exp_out[c],
                        0.05,
                        &format!("f16::{target} lane={lane} gOut.{c}"),
                    );
                }
            }
        } else {
            eprintln!("[entry469::f16_min16] SKIP f16::{target}: adapter lacks f16/storage16");
        }

        // Part C: explicit int16_t / uint16_t
        if !is_dx12u || (env.supports_i16 && env.supports_storage16) {
            let (i16_entry, i16_src) = wrap_stage_uav(target, i16_decls, i16_body);
            let (i16_raw, i16_opt, _) = compile_hlsl_stage_raw(
                &format!("e469_i16_{target}"),
                &i16_src,
                i16_entry,
                target,
                0,
            );
            for words in [&i16_raw, &i16_opt] {
                let caps = collect_caps(words);
                assert!(
                    !caps.contains(&CAP_FLOAT16),
                    "[{target}] i16 emitted Float16 cap"
                );
                if is_dx12u {
                    assert!(
                        caps.contains(&CAP_INT16),
                        "[{target}] i16 missing Int16 cap"
                    );
                    assert!(
                        caps.contains(&CAP_STORAGE_BUFFER_16BIT_ACCESS),
                        "[{target}] i16 missing StorageBuffer16BitAccess cap"
                    );
                }
            }
            let base = 4000 + (s_idx as u64) * 100;
            let rt_id = base;
            let i16_in_id = base + 1;
            let u16_in_id = base + 2;
            let i16_out_id = base + 3;
            let u16_out_id = base + 4;
            let out_id = base + 5;
            let i16_strides = collect_array_strides(&i16_raw);
            let i16_stride = i16_strides
                .first()
                .copied()
                .unwrap_or(if is_dx12u { 4 } else { 8 }) as usize;
            if is_dx12u && i16_stride != 4 {
                eprintln!(
                    "[entry469::i16::{target}] NOTE: shader emitted ArrayStride={i16_stride} for int16_t2/uint16_t2 (expected 4); verifying arithmetic with emitted stride"
                );
            }
            let i_bytes = if is_dx12u {
                let mut bytes = vec![0u8; 4 * i16_stride];
                for (lane, src_lane) in i16_in.iter().enumerate() {
                    let row = pack_i16_slice(src_lane);
                    let o = lane * i16_stride;
                    bytes[o..o + 4].copy_from_slice(&row);
                }
                bytes
            } else {
                pack_u32_slice(
                    &i16_in
                        .iter()
                        .flatten()
                        .map(|&v| i32::from(v) as u32)
                        .collect::<Vec<_>>(),
                )
            };
            let u_bytes = if is_dx12u {
                let mut bytes = vec![0u8; 4 * i16_stride];
                for (lane, src_lane) in u16_in.iter().enumerate() {
                    let row = pack_u16_slice(src_lane);
                    let o = lane * i16_stride;
                    bytes[o..o + 4].copy_from_slice(&row);
                }
                bytes
            } else {
                pack_u32_slice(
                    &u16_in
                        .iter()
                        .flatten()
                        .map(|&v| u32::from(v))
                        .collect::<Vec<_>>(),
                )
            };
            let mut resources = vec![
                tex_2d(rt_id, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
                buf_spec(i16_in_id, 256, true, false),
                buf_spec(u16_in_id, 256, true, false),
                buf_spec(i16_out_id, 256, false, true),
                buf_spec(u16_out_id, 256, false, true),
                buf_spec(out_id, 256, false, true),
            ];
            let mut uploads = vec![(i16_in_id, i_bytes), (u16_in_id, u_bytes)];
            let mut gfx_psos = Vec::new();
            let mut cmp_psos = Vec::new();
            let mut cmds = Vec::new();
            dispatch_stage_5way(
                &mut env,
                &format!("e469_i16_{target}"),
                target,
                1002 + (s_idx as u64) * 10,
                i16_entry,
                &i16_src,
                |b, st| {
                    vec![
                        srv_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredSrv, 0),
                            i16_in_id,
                            256,
                            st,
                        ),
                        srv_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredSrv, 1),
                            u16_in_id,
                            256,
                            st,
                        ),
                        uav_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredUav, 0),
                            i16_out_id,
                            256,
                            st,
                        ),
                        uav_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredUav, 1),
                            u16_out_id,
                            256,
                            st,
                        ),
                        uav_buf_slot(
                            find_binding(b, DxbcBindingKind::StructuredUav, 2),
                            out_id,
                            256,
                            st,
                        ),
                    ]
                },
                &mut resources,
                &mut uploads,
                &mut gfx_psos,
                &mut cmp_psos,
                &mut cmds,
                rt_id,
                4,
                1,
                4,
                base + 20,
            );
            let res = run_batch(
                &mut env.exec,
                &resources,
                &uploads,
                &[(i16_out_id, 256), (u16_out_id, 256), (out_id, 256)],
                &gfx_psos,
                &cmp_psos,
                &cmds,
            )
            .unwrap_or_else(|e| panic!("[i16::{target}] execute_batch failed: {e}"));
            let rb_i = readback_bytes(&res, i16_out_id);
            let rb_u = readback_bytes(&res, u16_out_id);
            let rb_out = readback_bytes(&res, out_id);
            for lane in 0..4 {
                let (exp_ia, exp_um, exp_out) = cpu_i16_eval(i16_in[lane], u16_in[lane]);
                for c in 0..2 {
                    let actual_i = if is_dx12u {
                        let o = lane * i16_stride + c * 2;
                        i16::from_le_bytes([rb_i[o], rb_i[o + 1]])
                    } else {
                        u32_at(rb_i, lane * 2 + c) as i32 as i16
                    };
                    let actual_u = if is_dx12u {
                        let o = lane * i16_stride + c * 2;
                        u16::from_le_bytes([rb_u[o], rb_u[o + 1]])
                    } else {
                        u32_at(rb_u, lane * 2 + c) as u16
                    };
                    assert_eq!(
                        actual_i, exp_ia[c],
                        "[i16::{target}] lane={lane} gI16Out.{c}"
                    );
                    assert_eq!(
                        actual_u, exp_um[c],
                        "[i16::{target}] lane={lane} gU16Out.{c}"
                    );
                }
                for (c, &exp_c) in exp_out.iter().enumerate() {
                    assert_near(
                        f32_at(rb_out, lane * 4 + c),
                        exp_c,
                        0.001,
                        &format!("i16::{target} lane={lane} gOut.{c}"),
                    );
                }
            }
        } else {
            eprintln!("[entry469::f16_min16] SKIP i16::{target}: adapter lacks i16/storage16");
        }

        ran_stages += 1;
    }

    assert!(
        ran_stages >= 2,
        "expected at least cs_6_6 and ps_6_6 to run"
    );
    eprintln!("[entry469::f16_min16] PASS ({ran_stages}/5 stages verified)");
}

// ============================================================================
// Test 2: Entry #468 Texture1D, Texture1DArray, and Texture3D Sample,
// SampleLevel, SampleGrad, SampleBias, Load, and GetDimensions (base + mip/levels)
// across all 5 stages (cs_6_6, ps_6_6, ms_6_5, as_6_5, lib_6_5).
// ============================================================================

#[test]
fn entry469_tex1d_1darray_3d_sample_load_getdims_all_5_stages_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("tex1d_3d") else {
        return;
    };

    // Distinct constant-per-mip values make SampleLevel/SampleGrad/SampleBias/Load/GetDimensions
    // unmistakably verify real mip selection and array/depth indexing.
    let mut resources = Vec::new();
    let mut uploads = Vec::new();
    let mut init_cmds = Vec::new();

    let t1d_id = 10u64;
    let t1da_id = 11u64;
    let t3d_id = 12u64;
    resources.push(tex_dim_mips(
        t1d_id,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        8,
        1,
        1,
        3,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    ));
    resources.push(tex_dim_mips(
        t1da_id,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        8,
        1,
        4,
        3,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    ));
    resources.push(tex_dim_mips(
        t3d_id,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        8,
        4,
        4,
        3,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    ));

    let mut next_up = 50u64;
    // Texture1D: mips 0 (w=8), 1 (w=4), 2 (w=2). Value = [x, mip, 1.0, 10.0 + mip*10 + x]
    for mip in 0..3u32 {
        let w = (8 >> mip).max(1);
        let pitch = align_up_u32(w * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let mut data = vec![0u8; pitch as usize];
        for x in 0..w {
            let px = [
                x as f32,
                mip as f32,
                1.0,
                10.0 + (mip as f32) * 10.0 + x as f32,
            ];
            let o = (x * 16) as usize;
            data[o..o + 16].copy_from_slice(&pack_f32_slice(&px));
        }
        let up_id = next_up;
        next_up += 1;
        resources.push(buf_spec(up_id, pitch as u64, true, false));
        uploads.push((up_id, data));
        init_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: t1d_id,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: pitch,
            width: w,
            height: 1,
            depth: 1,
        });
    }

    // Texture1DArray: 4 slices, mips 0 (w=8), 1 (w=4), 2 (w=2). Value = [x, slice, mip, 100 + slice*10 + mip]
    for slice in 0..4u32 {
        for mip in 0..3u32 {
            let w = (8 >> mip).max(1);
            let pitch = align_up_u32(w * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let mut data = vec![0u8; pitch as usize];
            for x in 0..w {
                let px = [
                    x as f32,
                    slice as f32,
                    mip as f32,
                    100.0 + (slice as f32) * 10.0 + mip as f32,
                ];
                let o = (x * 16) as usize;
                data[o..o + 16].copy_from_slice(&pack_f32_slice(&px));
            }
            let up_id = next_up;
            next_up += 1;
            resources.push(buf_spec(up_id, pitch as u64, true, false));
            uploads.push((up_id, data));
            init_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: t1da_id,
                dst_mip: mip,
                dst_array_slice: slice,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: up_id,
                src_offset: 0,
                row_pitch: pitch,
                width: w,
                height: 1,
                depth: 1,
            });
        }
    }

    // Texture3D: mips 0 (8x4x4), 1 (4x2x2), 2 (2x1x1). Value = [x, y, z, 200 + mip*10]
    for mip in 0..3u32 {
        let w = (8 >> mip).max(1);
        let h = (4 >> mip).max(1);
        let d = (4 >> mip).max(1);
        let pitch = align_up_u32(w * 16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let slice_bytes = pitch * h;
        let total = slice_bytes * d;
        let mut data = vec![0u8; total as usize];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let px = [x as f32, y as f32, z as f32, 200.0 + (mip as f32) * 10.0];
                    let o = (z * slice_bytes + y * pitch + x * 16) as usize;
                    data[o..o + 16].copy_from_slice(&pack_f32_slice(&px));
                }
            }
        }
        let up_id = next_up;
        next_up += 1;
        resources.push(buf_spec(up_id, total as u64, true, false));
        uploads.push((up_id, data));
        init_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: t3d_id,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: pitch,
            width: w,
            height: h,
            depth: d,
        });
    }

    let decls = r#"
Texture1D<float4> gT1d : register(t0);
Texture1DArray<float4> gT1da : register(t1);
Texture3D<float4> gT3d : register(t2);
SamplerState gSmp : register(s0);
RWStructuredBuffer<float4> gOut : register(u0);
"#;
    // Output layout (16 float4 records per stage):
    // 0: T1D GetDimensions(base) + (mip=1, w1m, l1) => (w1, w1m, l1, 0)
    // 1: T1D Sample(0.3125) => texel 2 mip 0 => (2, 0, 1, 12)
    // 2: T1D SampleLevel(0.375, 1.0) => texel 1 mip 1 => (1, 1, 1, 21)
    // 3: T1D SampleGrad(0.75, 0.5, 0.5) => mip 2 (dx=0.5 * w=8 = 4 -> lod 2), texel 1 => (1, 2, 1, 31)
    // 4: T1D SampleBias(0.375, 1.0) => ps uses derivs+bias, non-ps uses lod 1 => mip 1 or 0 checked cleanly
    // 5: T1D Load(int2(5, 0)) => (5, 0, 1, 15)
    // 6: T1DA GetDimensions base (w, elems) + mip 2 (wm, em, lm) => (w, elems, wm, lm)
    // 7: T1DA SampleLevel(float2(0.3125, 2.0), 0.0) => slice 2, x=2, mip 0 => (2, 2, 0, 120)
    // 8: T1DA Sample(float2(0.625, 1.0)) => slice 1, x=5, mip 0 => (5, 1, 0, 110)
    // 9: T1DA SampleGrad(float2(0.375, 3.0), 0.25, 0.25) => slice 3, mip 1, x=1 => (1, 3, 1, 131)
    // 10: T1DA Load(int3(3, 2, 1)) => slice 2, x=3, mip 1 => (3, 2, 1, 121)
    // 11: T3D GetDimensions base (w, h, d) + mip 1 (wm, hm, dm, lm) => (w, h, d, lm)
    // 12: T3D SampleLevel(float3(0.3125, 0.375, 0.625), 0.0) => x=2, y=1, z=2, mip 0 => (2, 1, 2, 200)
    // 13: T3D SampleGrad(float3(0.375, 0.25, 0.75), float3(0.25, 0.0, 0.0), float3(0.0, 0.5, 0.0)) => mip 1, x=1, y=0, z=1 => (1, 0, 1, 210)
    // 14: T3D Sample(float3(0.625, 0.625, 0.375)) => mip 0, x=5, y=2, z=1 => (5, 2, 1, 200)
    // 15: T3D Load(int4(1, 0, 1, 1)) => mip 1, x=1, y=0, z=1 => (1, 0, 1, 210)
    let body = r#"
    if (idx == 0u) {
        uint w1, w1m, l1;
        gT1d.GetDimensions(w1);
        gT1d.GetDimensions(1u, w1m, l1);
        gOut[0] = float4(float(w1), float(w1m), float(l1), 0.0);
        gOut[1] = gT1d.Sample(gSmp, 0.3125);
        gOut[2] = gT1d.SampleLevel(gSmp, 0.375, 1.0);
        gOut[3] = gT1d.SampleGrad(gSmp, 0.75, 0.5, 0.5);
        gOut[4] = gT1d.SampleBias(gSmp, 0.375, 1.0);
        gOut[5] = gT1d.Load(int2(5, 0));

        uint wa, ea, wam, eam, la;
        gT1da.GetDimensions(wa, ea);
        gT1da.GetDimensions(2u, wam, eam, la);
        gOut[6] = float4(float(wa), float(ea), float(wam), float(la));
        gOut[7] = gT1da.SampleLevel(gSmp, float2(0.3125, 2.0), 0.0);
        gOut[8] = gT1da.Sample(gSmp, float2(0.625, 1.0));
        gOut[9] = gT1da.SampleGrad(gSmp, float2(0.375, 3.0), 0.25, 0.25);
        gOut[10] = gT1da.Load(int3(3, 2, 1));

        uint w3, h3, d3, w3m, h3m, d3m, l3;
        gT3d.GetDimensions(w3, h3, d3);
        gT3d.GetDimensions(1u, w3m, h3m, d3m, l3);
        gOut[11] = float4(float(w3), float(h3), float(d3), float(l3));
        gOut[12] = gT3d.SampleLevel(gSmp, float3(0.3125, 0.375, 0.625), 0.0);
        gOut[13] = gT3d.SampleGrad(gSmp, float3(0.375, 0.25, 0.75), float3(0.25, 0.0, 0.0), float3(0.0, 0.5, 0.0));
        gOut[14] = gT3d.Sample(gSmp, float3(0.625, 0.625, 0.375));
        gOut[15] = gT3d.Load(int4(1, 0, 1, 1));
    }
"#;

    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let mut ran_stages = 0usize;

    for (s_idx, target) in stages.iter().enumerate() {
        if *target == "ms_6_5" && !env.supports_mesh {
            continue;
        }
        if *target == "as_6_5" && !(env.supports_mesh && env.supports_task) {
            continue;
        }
        if *target == "lib_6_5" && !env.supports_rt_pipeline {
            continue;
        }
        let base = 6000 + (s_idx as u64) * 100;
        let rt_id = base;
        let out_id = base + 1;
        resources.push(tex_2d(rt_id, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM));
        resources.push(buf_spec(out_id, 512, false, true));

        let (entry, src) = wrap_stage_uav(target, decls, body);
        let mut gfx_psos = Vec::new();
        let mut cmp_psos = Vec::new();
        let mut cmds = if ran_stages == 0 {
            std::mem::take(&mut init_cmds)
        } else {
            Vec::new()
        };
        dispatch_stage_5way(
            &mut env,
            &format!("e469_tex1d_3d_{target}"),
            target,
            2000 + s_idx as u64,
            entry,
            &src,
            |b, st| {
                vec![
                    tex_srv_slot(
                        find_binding(b, DxbcBindingKind::TextureSrv, 0),
                        t1d_id,
                        DXGI_FORMAT_R32G32B32A32_FLOAT,
                        D3D12_SRV_DIMENSION_TEXTURE1D,
                        3,
                        1,
                        st,
                    ),
                    tex_srv_slot(
                        find_binding(b, DxbcBindingKind::TextureSrv, 1),
                        t1da_id,
                        DXGI_FORMAT_R32G32B32A32_FLOAT,
                        D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                        3,
                        4,
                        st,
                    ),
                    tex_srv_slot(
                        find_binding(b, DxbcBindingKind::TextureSrv, 2),
                        t3d_id,
                        DXGI_FORMAT_R32G32B32A32_FLOAT,
                        D3D12_SRV_DIMENSION_TEXTURE3D,
                        3,
                        1,
                        st,
                    ),
                    sampler_slot(find_binding(b, DxbcBindingKind::Sampler, 0), 3.0, st),
                    uav_buf_slot(
                        find_binding(b, DxbcBindingKind::StructuredUav, 0),
                        out_id,
                        512,
                        st,
                    ),
                ]
            },
            &mut resources,
            &mut uploads,
            &mut gfx_psos,
            &mut cmp_psos,
            &mut cmds,
            rt_id,
            1,
            1,
            1,
            base + 20,
        );

        let res = run_batch(
            &mut env.exec,
            &resources,
            &uploads,
            &[(out_id, 512)],
            &gfx_psos,
            &cmp_psos,
            &cmds,
        )
        .unwrap_or_else(|e| panic!("[tex1d_3d::{target}] execute_batch failed: {e}"));
        let rb = readback_bytes(&res, out_id);
        let check_rec = |rec: usize, exp: [f32; 4], name: &str| {
            for (c, &exp_c) in exp.iter().enumerate() {
                assert_near(
                    f32_at(rb, rec * 4 + c),
                    exp_c,
                    0.01,
                    &format!("tex1d_3d::{target} {name}.{c}"),
                );
            }
        };

        check_rec(0, [8.0, 4.0, 3.0, 0.0], "T1D.GetDimensions");
        check_rec(1, [2.0, 0.0, 1.0, 12.0], "T1D.Sample");
        check_rec(2, [1.0, 1.0, 1.0, 21.0], "T1D.SampleLevel");
        check_rec(3, [1.0, 2.0, 1.0, 31.0], "T1D.SampleGrad");
        // SampleBias(0.375, 1.0): ps_6_6 uses implicit quad derivs (du/dx=0 => mip 0 texel 3);
        // non-pixel stages evaluate explicit bias as lod 1 (mip 1 texel 1).
        if *target == "ps_6_6" {
            check_rec(4, [3.0, 0.0, 1.0, 13.0], "T1D.SampleBias");
        } else {
            check_rec(4, [1.0, 1.0, 1.0, 21.0], "T1D.SampleBias");
        }
        check_rec(5, [5.0, 0.0, 1.0, 15.0], "T1D.Load");

        check_rec(6, [8.0, 4.0, 2.0, 3.0], "T1DA.GetDimensions");
        check_rec(7, [2.0, 2.0, 0.0, 120.0], "T1DA.SampleLevel");
        check_rec(8, [5.0, 1.0, 0.0, 110.0], "T1DA.Sample");
        check_rec(9, [1.0, 3.0, 1.0, 131.0], "T1DA.SampleGrad");
        check_rec(10, [3.0, 2.0, 1.0, 121.0], "T1DA.Load");

        check_rec(11, [8.0, 4.0, 4.0, 3.0], "T3D.GetDimensions");
        check_rec(12, [2.0, 1.0, 2.0, 200.0], "T3D.SampleLevel");
        check_rec(13, [1.0, 0.0, 1.0, 210.0], "T3D.SampleGrad");
        check_rec(14, [5.0, 2.0, 1.0, 200.0], "T3D.Sample");
        check_rec(15, [1.0, 0.0, 1.0, 210.0], "T3D.Load");

        ran_stages += 1;
        uploads.clear();
    }

    assert!(
        ran_stages >= 2,
        "expected at least cs_6_6 and ps_6_6 to run"
    );
    eprintln!("[entry469::tex1d_3d] PASS ({ran_stages}/5 stages verified)");
}

// ============================================================================
// Test 3: Multi-signature ExecuteIndirect in one batch combining DrawIndirect,
// DrawIndexedIndirect (with CountBuffer), DispatchIndirect,
// DispatchIndirectCounted, and DispatchMeshIndirect at non-zero offsets.
// ============================================================================

#[test]
fn entry469_multi_signature_execute_indirect_offsets_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("multi_indirect") else {
        return;
    };

    // Shared 5-lane UAV results buffer:
    //  [0..3]: DrawIndirect hit flags
    //  [4..7]: DrawIndexedIndirect hit flags (slots 0,1 hit; slot 2 poisoned/skipped)
    //  [8..13]: DispatchIndirect (3x2x1 groups writing group id tag)
    //  [16..23]: DispatchIndirectCounted (count=2 out of max_count=4; slots 2,3 must stay 0)
    //  [24..27]: DispatchMeshIndirect (2 non-zero-offset draws writing distinct tags)
    let cs_direct_hlsl = r#"
RWStructuredBuffer<uint> gRes : register(u0);
[numthreads(1,1,1)]
void main(uint3 gid : SV_GroupID) {
    uint slot = gid.y * 3u + gid.x;
    if (slot < 6u) {
        gRes[8u + slot] = 100u + gid.x * 10u + gid.y;
    }
}
"#;
    let cs_counted_hlsl = r#"
RWStructuredBuffer<uint> gRes : register(u0);
[numthreads(1,1,1)]
void main(uint3 gid : SV_GroupID) {
    uint idx = gid.x;
    if (idx < 8u) {
        InterlockedAdd(gRes[16u + idx], 1u);
    }
}
"#;
    let vs_ind_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    nointerpolation uint tag : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    // Emit a tiny quad-covering triangle at pixel (tag, 0) where tag = iid (or baseVertex/firstInstance).
    VSOut o;
    float x0 = -1.0 + 2.0 * (float(iid) / 8.0);
    float x1 = x0 + 0.25;
    float2 p = (vid == 0u) ? float2(x0, -1.0) : ((vid == 1u) ? float2(x1, -1.0) : float2(x0, 3.0));
    o.pos = float4(p, 0.0, 1.0);
    o.tag = iid;
    return o;
}
"#;
    let ps_draw_hlsl = r#"
RWStructuredBuffer<uint> gRes : register(u0);
struct PSIn {
    float4 pos : SV_Position;
    nointerpolation uint tag : TEXCOORD0;
};
float4 main(PSIn i) : SV_Target0 {
    uint px = (uint)i.pos.x;
    if (px < 4u) {
        gRes[px] = 200u + i.tag * 10u + px;
    }
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;
    let ps_idx_hlsl = r#"
RWStructuredBuffer<uint> gRes : register(u0);
struct PSIn {
    float4 pos : SV_Position;
    nointerpolation uint tag : TEXCOORD0;
};
float4 main(PSIn i) : SV_Target0 {
    uint px = (uint)i.pos.x;
    if (px < 4u) {
        InterlockedAdd(gRes[4u + px], 10u + i.tag);
    }
    return float4(0.0, 0.0, 1.0, 1.0);
}
"#;
    let ms_ind_hlsl = r#"
RWStructuredBuffer<uint> gRes : register(u0);
struct V { float4 pos : SV_Position; float4 col : COLOR0; };
[outputtopology("triangle")]
[numthreads(1,1,1)]
void main(uint3 gid : SV_GroupID, out vertices V v[3], out indices uint3 tri[1]) {
    SetMeshOutputCounts(3, 1);
    if (gid.x < 4u) {
        InterlockedAdd(gRes[24u + gid.x], 1u);
    }
    v[0].pos = float4(-1.0, -1.0, 0.0, 1.0); v[0].col = float4(1.0, 0.0, 1.0, 1.0);
    v[1].pos = float4( 3.0, -1.0, 0.0, 1.0); v[1].col = float4(1.0, 0.0, 1.0, 1.0);
    v[2].pos = float4(-1.0,  3.0, 0.0, 1.0); v[2].col = float4(1.0, 0.0, 1.0, 1.0);
    tri[0] = uint3(0, 1, 2);
}
"#;

    let (cs_dir_spv, cs_dir_b) =
        compile_hlsl_stage("e469_ind_cs_dir", cs_direct_hlsl, "main", "cs_6_6", 0);
    let (cs_cnt_spv, cs_cnt_b) =
        compile_hlsl_stage("e469_ind_cs_cnt", cs_counted_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, vs_b) = compile_hlsl_stage("e469_ind_vs", vs_ind_hlsl, "main", "vs_5_1", 0);
    let (ps_draw_spv, ps_draw_b) = compile_hlsl_stage(
        "e469_ind_ps_draw",
        ps_draw_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_idx_spv, ps_idx_b) = compile_hlsl_stage(
        "e469_ind_ps_idx",
        ps_idx_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: 3001,
            cs_spirv: cs_dir_spv,
            bindings: convert_bindings(&cs_dir_b),
        },
        D3d12ExecComputePsoSpec {
            id: 3002,
            cs_spirv: cs_cnt_spv,
            bindings: convert_bindings(&cs_cnt_b),
        },
    ];
    let mut gfx_psos = vec![
        base_gfx_pso(
            3003,
            vs_spv.clone(),
            ps_draw_spv,
            merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_draw_b)]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        base_gfx_pso(
            3004,
            vs_spv,
            ps_idx_spv,
            merge_bindings(&[convert_bindings(&vs_b), convert_bindings(&ps_idx_b)]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
    ];

    let mut ms_uav_binding = None;
    if env.supports_mesh {
        let (ms_spv, ms_b) = compile_hlsl_stage("e469_ind_ms", ms_ind_hlsl, "main", "ms_6_5", 0);
        ms_uav_binding = Some(find_binding(&ms_b, DxbcBindingKind::StructuredUav, 0));
        let (ps_pt_spv, ps_pt_b) = compile_hlsl_stage(
            "e469_ind_ps_pt",
            PASS_THROUGH_PS_HLSL,
            "main",
            "ps_6_6",
            PS_SPIRV_BINDING_OFFSET,
        );
        gfx_psos.push(mesh_pso(
            3005,
            None,
            ms_spv,
            ps_pt_spv,
            merge_bindings(&[convert_bindings(&ms_b), convert_bindings(&ps_pt_b)]),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
    }

    let rt_id = 3100u64;
    let res_id = 3101u64;
    let ib_id = 3102u64;
    let arg_buf_id = 3103u64;
    let cnt_buf_id = 3104u64;

    // Pack all 5 indirect arg blocks into ONE buffer at non-zero offsets with poison words before/between!
    //  0..48: poison (999)
    //  48..60: DispatchIndirect (3, 2, 1) -> offset 48
    //  64..80: DrawIndirect (3, 1, 0, 0) -> offset 64 (draws iid=0 covering x=0..1)
    //  96..192: DispatchIndirectCounted (stride=24, max_count=4):
    //      slot 0 (96):  (2, 1, 1)
    //      slot 1 (120): (4, 1, 1)
    //      slot 2 (144): (8, 1, 1) [MUST BE CLAMPED]
    //      slot 3 (168): (8, 1, 1) [MUST BE CLAMPED]
    //  192..276: DrawIndexedIndirect (stride=28, max_count=3):
    //      slot 0 (192): index_count=3, inst=1, first_idx=0, vtx_off=0, first_inst=1
    //      slot 1 (220): index_count=3, inst=1, first_idx=3, vtx_off=0, first_inst=2
    //      slot 2 (248): index_count=3, inst=1, first_idx=0, vtx_off=0, first_inst=3 [MUST BE SKIPPED]
    //  288..348: DispatchMeshIndirect (stride=20, draw_count=2):
    //      slot 0 (288): (2, 1, 1)
    //      slot 1 (308): (3, 1, 1)
    //      slot 2 (328): (4, 1, 1) [MUST BE SKIPPED if counted]
    let mut arg_words = vec![999u32; 96]; // 384 bytes
    let put_words = |buf: &mut [u32], byte_off: usize, vals: &[u32]| {
        let base = byte_off / 4;
        for (i, &v) in vals.iter().enumerate() {
            buf[base + i] = v;
        }
    };
    put_words(&mut arg_words, 48, &[3, 2, 1]);
    put_words(&mut arg_words, 64, &[3, 1, 0, 0]);
    put_words(&mut arg_words, 96, &[2, 1, 1]);
    put_words(&mut arg_words, 120, &[4, 1, 1]);
    put_words(&mut arg_words, 144, &[8, 1, 1]);
    put_words(&mut arg_words, 168, &[8, 1, 1]);
    put_words(&mut arg_words, 192, &[3, 1, 0, 0, 1]);
    put_words(&mut arg_words, 220, &[3, 1, 3, 0, 2]);
    put_words(&mut arg_words, 248, &[3, 1, 0, 0, 3]);
    put_words(&mut arg_words, 288, &[2, 1, 1]);
    put_words(&mut arg_words, 308, &[3, 1, 1]);
    put_words(&mut arg_words, 328, &[4, 1, 1]);

    // Count buffer with non-zero offsets:
    //  offset 24: 2 (DrawIndexedIndirect count)
    //  offset 44: 2 (DispatchIndirectCounted count)
    //  offset 60: 2 (DispatchMeshIndirect count)
    let mut cnt_words = vec![99u32; 32]; // 128 bytes
    put_words(&mut cnt_words, 24, &[2]);
    put_words(&mut cnt_words, 44, &[2]);
    put_words(&mut cnt_words, 60, &[2]);

    let ib_words = vec![0u32, 1, 2, 0, 1, 2];

    let resources = vec![
        tex_2d(rt_id, 8, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(res_id, 256, false, true),
        buf_spec(ib_id, 256, true, false),
        buf_spec(arg_buf_id, 512, true, false),
        buf_spec(cnt_buf_id, 256, true, false),
    ];
    let uploads = vec![
        (ib_id, pack_u32_slice(&ib_words)),
        (arg_buf_id, pack_u32_slice(&arg_words)),
        (cnt_buf_id, pack_u32_slice(&cnt_words)),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::FillBuffer {
            dst_id: res_id,
            dst_offset: 0,
            num_bytes: 256,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::DispatchIndirect {
            pso_id: 3001,
            bindings: vec![uav_buf_slot(
                find_binding(&cs_dir_b, DxbcBindingKind::StructuredUav, 0),
                res_id,
                256,
                SHADER_STAGE_COMPUTE_BIT,
            )],
            arg_buf_id,
            arg_offset: 48,
        },
        D3d12ExecCommand::DispatchIndirectCounted {
            pso_id: 3002,
            bindings: vec![uav_buf_slot(
                find_binding(&cs_cnt_b, DxbcBindingKind::StructuredUav, 0),
                res_id,
                256,
                SHADER_STAGE_COMPUTE_BIT,
            )],
            arg_buf_id,
            arg_offset: 96,
            count_buf_id: Some(cnt_buf_id),
            count_offset: 44,
            max_count: 4,
            stride: 24,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(rt_id)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 1]]),
        D3d12ExecCommand::SetTopology(D3D12_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawIndirect {
            pso_id: 3003,
            bindings: vec![uav_buf_slot(
                find_binding(&ps_draw_b, DxbcBindingKind::StructuredUav, 0),
                res_id,
                256,
                SHADER_STAGE_FRAGMENT_BIT,
            )],
            arg_buf_id,
            arg_offset: 64,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 16,
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ib_id, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: 3004,
            bindings: vec![uav_buf_slot(
                find_binding(&ps_idx_b, DxbcBindingKind::StructuredUav, 0),
                res_id,
                256,
                SHADER_STAGE_FRAGMENT_BIT,
            )],
            arg_buf_id,
            arg_offset: 192,
            count_buf_id: env.supports_draw_indirect_count.then_some(cnt_buf_id),
            count_offset: 24,
            max_count: if env.supports_draw_indirect_count {
                3
            } else {
                2
            },
            stride: 28,
        },
    ];

    if let Some(u0_b) = ms_uav_binding {
        cmds.push(D3d12ExecCommand::DispatchMeshIndirect {
            pso_id: 3005,
            bindings: vec![uav_buf_slot(u0_b, res_id, 256, SHADER_STAGE_MESH_EXT)],
            arg_buf_id,
            arg_offset: 288,
            count_buf_id: Some(cnt_buf_id),
            count_offset: 60,
            draw_count: 3,
            stride: 20,
        });
    }

    let res = run_batch(
        &mut env.exec,
        &resources,
        &uploads,
        &[(res_id, 256)],
        &gfx_psos,
        &cmp_psos,
        &cmds,
    )
    .expect("multi_indirect execute_batch");
    let rb = readback_bytes(&res, res_id);

    // DrawIndirect (iid=0 covers x=0, which is 200 + 0 + 0 = 200).
    assert_eq!(u32_at(rb, 0), 200, "DrawIndirect x=0");
    assert_eq!(u32_at(rb, 3), 0, "DrawIndirect must not touch x=3");

    // DrawIndexedIndirect with CountBuffer=2: iid=1 covers x=1 (11), iid=2 covers x=2 (12); iid=3 skipped.
    assert_eq!(u32_at(rb, 5), 11, "DrawIndexedIndirect slot 0 (iid=1)");
    assert_eq!(u32_at(rb, 6), 12, "DrawIndexedIndirect slot 1 (iid=2)");
    assert_eq!(
        u32_at(rb, 7),
        0,
        "DrawIndexedIndirect slot 2 must be skipped"
    );

    // DispatchIndirect (3, 2, 1) at offset 48.
    for gy in 0..2u32 {
        for gx in 0..3u32 {
            let slot = (gy * 3 + gx) as usize;
            assert_eq!(
                u32_at(rb, 8 + slot),
                100 + gx * 10 + gy,
                "DispatchIndirect slot ({gx},{gy})"
            );
        }
    }

    // DispatchIndirectCounted (count=2, slots (2,1,1) and (4,1,1); slots 2,3 clamped).
    assert_eq!(u32_at(rb, 16), 2, "DispatchIndirectCounted idx=0");
    assert_eq!(u32_at(rb, 17), 2, "DispatchIndirectCounted idx=1");
    assert_eq!(u32_at(rb, 18), 1, "DispatchIndirectCounted idx=2");
    assert_eq!(u32_at(rb, 19), 1, "DispatchIndirectCounted idx=3");
    for idx in 4..8 {
        assert_eq!(
            u32_at(rb, 16 + idx),
            0,
            "DispatchIndirectCounted idx={idx} must stay 0 (clamped)"
        );
    }

    // DispatchMeshIndirect (count=2, slots (2,1,1) and (3,1,1); slot 2 skipped).
    if env.supports_mesh {
        assert_eq!(u32_at(rb, 24), 2, "DispatchMeshIndirect idx=0");
        assert_eq!(u32_at(rb, 25), 2, "DispatchMeshIndirect idx=1");
        assert_eq!(u32_at(rb, 26), 1, "DispatchMeshIndirect idx=2");
        assert_eq!(u32_at(rb, 27), 0, "DispatchMeshIndirect idx=3 must stay 0");
    }

    eprintln!(
        "[entry469::multi_indirect] PASS (mesh={} drawIndirectCount={})",
        env.supports_mesh, env.supports_draw_indirect_count
    );
}

// ============================================================================
// Test 4: Odd-width D3D12 256-byte row-pitch alignment (13x7, 37x19, 65x33
// across R8_UNORM, R16G16_FLOAT, R8G8B8A8_UNORM, and R32G32B32A32_FLOAT)
// through CopyBufferToTexture -> compute transform -> CopyTextureToBuffer.
// ============================================================================

#[test]
fn entry469_odd_width_256_row_pitch_copy_compute_readback_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("row_pitch") else {
        return;
    };

    let cs_r8 = r#"
Texture2D<float> gSrc : register(t0);
RWTexture2D<float> gDst : register(u0);
[numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w, h;
    gSrc.GetDimensions(w, h);
    if (tid.x < w && tid.y < h) {
        float v = gSrc.Load(int3(tid.xy, 0));
        gDst[tid.xy] = saturate(v * 0.5 + 0.25);
    }
}
"#;
    let cs_rg16f = r#"
Texture2D<float2> gSrc : register(t0);
RWTexture2D<float2> gDst : register(u0);
[numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w, h;
    gSrc.GetDimensions(w, h);
    if (tid.x < w && tid.y < h) {
        float2 v = gSrc.Load(int3(tid.xy, 0));
        gDst[tid.xy] = float2(v.x * 2.0 + 0.5, v.y * 0.5 - 1.0);
    }
}
"#;
    let cs_rgba8 = r#"
Texture2D<float4> gSrc : register(t0);
RWTexture2D<float4> gDst : register(u0);
[numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w, h;
    gSrc.GetDimensions(w, h);
    if (tid.x < w && tid.y < h) {
        float4 v = gSrc.Load(int3(tid.xy, 0));
        gDst[tid.xy] = float4(v.b, v.g, v.r, 1.0 - v.a * 0.5);
    }
}
"#;
    let cs_rgba32f = r#"
Texture2D<float4> gSrc : register(t0);
RWTexture2D<float4> gDst : register(u0);
[numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint w, h;
    gSrc.GetDimensions(w, h);
    if (tid.x < w && tid.y < h) {
        float4 v = gSrc.Load(int3(tid.xy, 0));
        gDst[tid.xy] = float4(v.x + 10.0, v.y * 2.0, -v.z, v.w + float(tid.x + tid.y));
    }
}
"#;

    let formats = [
        ("R8_UNORM", DXGI_FORMAT_R8_UNORM, 1u32, 4001u64, cs_r8),
        (
            "R16G16_FLOAT",
            DXGI_FORMAT_R16G16_FLOAT,
            4u32,
            4002u64,
            cs_rg16f,
        ),
        (
            "R8G8B8A8_UNORM",
            DXGI_FORMAT_R8G8B8A8_UNORM,
            4u32,
            4003u64,
            cs_rgba8,
        ),
        (
            "R32G32B32A32_FLOAT",
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            16u32,
            4004u64,
            cs_rgba32f,
        ),
    ];
    let dims = [(13u32, 7u32), (37u32, 19u32), (65u32, 33u32)];

    let mut next_res = 4100u64;
    for (fmt_name, dxgi, bpp, pso_id, src) in formats {
        let (spv, binds) =
            compile_hlsl_stage(&format!("e469_rp_{fmt_name}"), src, "main", "cs_6_6", 0);
        let cmp_psos = vec![D3d12ExecComputePsoSpec {
            id: pso_id,
            cs_spirv: spv,
            bindings: convert_bindings(&binds),
        }];
        let t0_b = find_binding(&binds, DxbcBindingKind::TextureSrv, 0);
        let u0_b = find_binding(&binds, DxbcBindingKind::StorageImage, 0);

        for (w, h) in dims {
            let row_bytes = w * bpp;
            let row_pitch = align_up_u32(row_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let buf_sz = (row_pitch * h) as u64;

            // Fill upload buffer with 0xA5 sentinel in padding bytes so any skew fails loudly.
            let mut upload = vec![0xA5u8; buf_sz as usize];
            for y in 0..h {
                for x in 0..w {
                    let off = (y * row_pitch + x * bpp) as usize;
                    match dxgi {
                        DXGI_FORMAT_R8_UNORM => {
                            let v = ((x * 17 + y * 31 + 5) & 0xFF) as u8;
                            upload[off] = v;
                        }
                        DXGI_FORMAT_R16G16_FLOAT => {
                            let fx = (x as f32) * 0.25 - 2.0;
                            let fy = (y as f32) * 0.5 + 1.0;
                            upload[off..off + 2].copy_from_slice(&f32_to_f16(fx).to_le_bytes());
                            upload[off + 2..off + 4].copy_from_slice(&f32_to_f16(fy).to_le_bytes());
                        }
                        DXGI_FORMAT_R8G8B8A8_UNORM => {
                            upload[off] = ((x * 19 + y * 3) & 0xFF) as u8;
                            upload[off + 1] = ((x * 7 + y * 13) & 0xFF) as u8;
                            upload[off + 2] = ((x * 23 + y * 11) & 0xFF) as u8;
                            upload[off + 3] = ((x * 5 + y * 29 + 17) & 0xFF) as u8;
                        }
                        DXGI_FORMAT_R32G32B32A32_FLOAT => {
                            let px = [
                                (x as f32) * 1.25 + (y as f32) * 0.1,
                                (y as f32) * 2.5 - (x as f32) * 0.25,
                                (x as f32) - (y as f32) * 3.0,
                                ((x * y + 7) % 97) as f32,
                            ];
                            upload[off..off + 16].copy_from_slice(&pack_f32_slice(&px));
                        }
                        _ => unreachable!(),
                    }
                }
            }

            let up_id = next_res;
            let src_tex_id = next_res + 1;
            let dst_tex_id = next_res + 2;
            let rb_id = next_res + 3;
            next_res += 4;

            let resources = vec![
                buf_spec(up_id, buf_sz, true, false),
                tex_dim_mips(
                    src_tex_id,
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    w,
                    h,
                    1,
                    1,
                    dxgi,
                ),
                tex_dim_mips(
                    dst_tex_id,
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    w,
                    h,
                    1,
                    1,
                    dxgi,
                ),
                buf_spec(rb_id, buf_sz, false, true),
            ];
            let uploads = vec![(up_id, upload)];
            let cmds = vec![
                D3d12ExecCommand::FillBuffer {
                    dst_id: rb_id,
                    dst_offset: 0,
                    num_bytes: buf_sz,
                    pattern: vec![0x5A, 0x5A, 0x5A, 0x5A],
                },
                D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: src_tex_id,
                    dst_mip: 0,
                    dst_array_slice: 0,
                    dst_x: 0,
                    dst_y: 0,
                    dst_z: 0,
                    src_buf_id: up_id,
                    src_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    depth: 1,
                },
                D3d12ExecCommand::Dispatch {
                    pso_id,
                    bindings: vec![
                        tex_srv_slot(
                            t0_b,
                            src_tex_id,
                            dxgi,
                            D3D12_SRV_DIMENSION_TEXTURE2D,
                            1,
                            1,
                            SHADER_STAGE_COMPUTE_BIT,
                        ),
                        storage_img_slot(u0_b, dst_tex_id, SHADER_STAGE_COMPUTE_BIT),
                    ],
                    x: w.div_ceil(8),
                    y: h.div_ceil(8),
                    z: 1,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_id,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: dst_tex_id,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ];

            let res = run_batch(
                &mut env.exec,
                &resources,
                &uploads,
                &[(rb_id, buf_sz as usize)],
                &[],
                &cmp_psos,
                &cmds,
            )
            .unwrap_or_else(|e| panic!("[row_pitch::{fmt_name} {w}x{h}] batch failed: {e}"));
            let rb = readback_bytes(&res, rb_id);

            for y in 0..h {
                for x in 0..w {
                    let off = (y * row_pitch + x * bpp) as usize;
                    match dxgi {
                        DXGI_FORMAT_R8_UNORM => {
                            let in_v = ((x * 17 + y * 31 + 5) & 0xFF) as f32 / 255.0;
                            let exp = (in_v * 0.5 + 0.25).clamp(0.0, 1.0);
                            let act = rb[off] as f32 / 255.0;
                            assert_near(
                                act,
                                exp,
                                1.5 / 255.0,
                                &format!("{fmt_name} {w}x{h} ({x},{y})"),
                            );
                        }
                        DXGI_FORMAT_R16G16_FLOAT => {
                            let fx = f16_to_f32(f32_to_f16((x as f32) * 0.25 - 2.0));
                            let fy = f16_to_f32(f32_to_f16((y as f32) * 0.5 + 1.0));
                            let act_x = f16_to_f32(u16::from_le_bytes([rb[off], rb[off + 1]]));
                            let act_y = f16_to_f32(u16::from_le_bytes([rb[off + 2], rb[off + 3]]));
                            assert_near(
                                act_x,
                                fx * 2.0 + 0.5,
                                0.05,
                                &format!("{fmt_name} {w}x{h} ({x},{y}).x"),
                            );
                            assert_near(
                                act_y,
                                fy * 0.5 - 1.0,
                                0.05,
                                &format!("{fmt_name} {w}x{h} ({x},{y}).y"),
                            );
                        }
                        DXGI_FORMAT_R8G8B8A8_UNORM => {
                            let r = ((x * 19 + y * 3) & 0xFF) as u8;
                            let g = ((x * 7 + y * 13) & 0xFF) as u8;
                            let b = ((x * 23 + y * 11) & 0xFF) as u8;
                            let a = ((x * 5 + y * 29 + 17) & 0xFF) as f32 / 255.0;
                            let exp_a = ((1.0 - a * 0.5).clamp(0.0, 1.0) * 255.0).round();
                            assert_eq!(rb[off], b, "{fmt_name} {w}x{h} ({x},{y}).r");
                            assert_eq!(rb[off + 1], g, "{fmt_name} {w}x{h} ({x},{y}).g");
                            assert_eq!(rb[off + 2], r, "{fmt_name} {w}x{h} ({x},{y}).b");
                            assert_near(
                                rb[off + 3] as f32,
                                exp_a,
                                1.5,
                                &format!("{fmt_name} {w}x{h} ({x},{y}).a"),
                            );
                        }
                        DXGI_FORMAT_R32G32B32A32_FLOAT => {
                            let px = [
                                (x as f32) * 1.25 + (y as f32) * 0.1,
                                (y as f32) * 2.5 - (x as f32) * 0.25,
                                (x as f32) - (y as f32) * 3.0,
                                ((x * y + 7) % 97) as f32,
                            ];
                            let exp = [px[0] + 10.0, px[1] * 2.0, -px[2], px[3] + (x + y) as f32];
                            for c in 0..4 {
                                let act = f32::from_le_bytes([
                                    rb[off + c * 4],
                                    rb[off + c * 4 + 1],
                                    rb[off + c * 4 + 2],
                                    rb[off + c * 4 + 3],
                                ]);
                                assert_near(
                                    act,
                                    exp[c],
                                    0.001,
                                    &format!("{fmt_name} {w}x{h} ({x},{y}).{c}"),
                                );
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                // Verify padding bytes past width * bpp stay untouched (0x5A fill).
                let row_start = (y * row_pitch) as usize;
                for (pad, &byte) in rb
                    .iter()
                    .enumerate()
                    .take(row_start + row_pitch as usize)
                    .skip(row_start + row_bytes as usize)
                {
                    assert_eq!(
                        byte, 0x5A,
                        "{fmt_name} {w}x{h} row={y} pad byte +{pad} corrupted (got 0x{byte:02x})"
                    );
                }
            }
        }
    }

    eprintln!("[entry469::row_pitch] PASS (12/12 format x odd-dimension matrices verified)");
}
