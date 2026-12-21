//! Entry #459: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E suite covering:
//! 1. Entry #457 HLSL bitfield and math intrinsics (`firstbithigh`, `firstbitlow`, `countbits`,
//!    `reversebits`, `bfi`, `ibfe`, `ubfe`, `mad`, `fma`, `rcp`, `sincos`, `modf`, `frexp`,
//!    `ldexp`, `f16tof32`, `f32tof16`, `asfloat`, `asint`, `asuint`) across scalar and vec2/3/4
//!    types in `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`.
//! 2. Entry #457 binary DXIL `lib_6_5` 6-stage DXR pipeline (`RayGeneration`, `Intersection`
//!    with custom AABB sphere + `reportHit`, `AnyHit` with dynamic `ignoreHit` and
//!    `acceptHitAndEndSearch`, `ClosestHit` with `ObjectToWorld` / `WorldToObject` / `HitKind`
//!    / `RayTCurrent`, `Miss` with `RayTMin`, and `Callable`) using multi-field structs and
//!    pointer `bitcast` forwarding.
//! 3. Entry #457 `clip(x)` / `discard`, `[earlydepthstencil]` (proving depth-rejected fragments
//!    skip UAV writes), `SV_IsFrontFace`, `SV_SampleIndex`, and `SV_PrimitiveID` (PS, GS, MS).
//! 4. 256-command single-batch stress test chaining upload -> compute -> graphics -> copy ->
//!    readback across placed (heap-backed) and committed buffers and textures with zero
//!    descriptor pool exhaustion or barrier hazards.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoExt, D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecRtAabbGeomSpec, D3d12ExecRtAsInputs, D3d12ExecRtDispatchTableRegion,
    D3d12ExecRtGeomSpec, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec,
    D3d12ExecRtShaderStage, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    SbtAlignment, SbtRecord, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::{VulkanAdapterInfo, VulkanDevice};
use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{
    compile_dxil_library_entry_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter,
};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CMP_LESS: u32 = 2;
const D3D12_CMP_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0008;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0800;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_TASK_EXT: u32 = 0x40;
const SHADER_STAGE_MESH_EXT: u32 = 0x80;
const SHADER_STAGE_ALL_RT_KHR: u32 = 0x3F00;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry459_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TestEnv {
    exec: D3d12VkExecutor,
    cache_dir: PathBuf,
    info: VulkanAdapterInfo,
    supports_mesh: bool,
    supports_rt_pipeline: bool,
    supports_sample_rate_shading: bool,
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
            eprintln!("[entry459::{label}] SKIP: Vulkan init failed: {e}");
            return None;
        }
    };
    let info = vk_dev.adapter_info().clone();
    let supports_mesh = vk_dev.supports_mesh_shader();
    let supports_rt_pipeline = info.capabilities.ray_tracing_pipeline;
    let supports_sample_rate_shading = vk_dev.supports_sample_rate_shading();
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    eprintln!(
        "[entry459::{label}] adapter={} vendor=0x{:x} mesh={} rt={} sampleRate={}",
        info.device_name,
        info.vendor_id,
        supports_mesh,
        supports_rt_pipeline,
        supports_sample_rate_shading,
    );
    Some(TestEnv {
        exec,
        cache_dir,
        info,
        supports_mesh,
        supports_rt_pipeline,
        supports_sample_rate_shading,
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
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv({target}) failed: {e}"));
    let (opt_words, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("[{label}] optimize_spirv_with_stats({target}) failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv({target}) failed: {e}"));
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
            .unwrap_or_else(|e| panic!("[{label}] shifted validate_spirv({target}) failed: {e}"));
        (shifted, shifted_bindings)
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

fn buf_spec_placed(
    id: u64,
    size_bytes: u64,
    heap_id: u64,
    heap_offset: u64,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes,
            is_upload: false,
            is_readback: false,
        },
        placed_heap: Some((heap_id, heap_offset)),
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

fn tex_2d_placed(
    id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    heap_id: u64,
    heap_offset: u64,
) -> D3d12ExecResourceSpec {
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
        placed_heap: Some((heap_id, heap_offset)),
    }
}

fn tex_2d_msaa(
    id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    sample_count: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            sample_count,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn tex_2d_dsv(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: true,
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
    rtv_formats: Vec<u32>,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_arr = [0u32; 8];
    for (i, &fmt) in rtv_formats.iter().take(8).enumerate() {
        rtv_arr[i] = fmt;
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
        num_rts: rtv_formats.len() as u32,
        rtv_formats: rtv_arr,
        dsv_format,
    }
}

fn cbuffer_slot(binding: u32, res_id: u64, size: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 0,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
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

fn as_slot(binding: u32, res_id: u64, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding: binding,
        kind: 11,
        stages,
        payload: D3d12ExecResolvedBinding::AccelerationStructure {
            resource_id: res_id,
            offset: 0,
        },
    }
}

fn aligned_pitch(width: u32, bpp: u32) -> u32 {
    let raw = width * bpp;
    (raw + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1) & !(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1)
}

fn rb_bytes(res: &al_rhi::d3d12_vk_exec::D3d12ExecBatchResult, id: u64) -> &[u8] {
    res.readback_buffers
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_tex_rgba8_row_pixels(bytes: &[u8], width: u32, height: u32) -> Vec<[u8; 4]> {
    let pitch = aligned_pitch(width, 4) as usize;
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height as usize {
        for x in 0..width as usize {
            let o = y * pitch + x * 4;
            out.push([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        }
    }
    out
}

fn read_tex_rgba32f_row_pixels(bytes: &[u8], width: u32, height: u32) -> Vec<[u32; 4]> {
    let pitch = aligned_pitch(width, 16) as usize;
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height as usize {
        for x in 0..width as usize {
            let o = y * pitch + x * 16;
            out.push([
                u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]),
                u32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]),
                u32::from_le_bytes([bytes[o + 8], bytes[o + 9], bytes[o + 10], bytes[o + 11]]),
                u32::from_le_bytes([bytes[o + 12], bytes[o + 13], bytes[o + 14], bytes[o + 15]]),
            ]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// CPU references for Test 1 (exact bitfield + IEEE 754 math references)
// ---------------------------------------------------------------------------

fn ref_firstbithigh_u32(v: u32) -> u32 {
    if v == 0 {
        u32::MAX
    } else {
        31 - v.leading_zeros()
    }
}

fn ref_firstbithigh_i32(v: i32) -> u32 {
    if v == 0 || v == -1 {
        u32::MAX
    } else {
        let m = if v < 0 { !(v as u32) } else { v as u32 };
        31 - m.leading_zeros()
    }
}

fn ref_firstbitlow_u32(v: u32) -> u32 {
    if v == 0 {
        u32::MAX
    } else {
        v.trailing_zeros()
    }
}

fn ref_bfi(width: u32, offset: u32, insert: u32, base: u32) -> u32 {
    let w = width & 31;
    let o = offset & 31;
    let eff_w = w.min(32 - o);
    if eff_w == 0 {
        return base;
    }
    let mask = if eff_w == 32 {
        u32::MAX
    } else {
        ((1u32 << eff_w) - 1) << o
    };
    (base & !mask) | ((insert << o) & mask)
}

fn ref_ubfe(width: u32, offset: u32, base: u32) -> u32 {
    let w = width & 31;
    let o = offset & 31;
    let eff_w = w.min(32 - o);
    if eff_w == 0 {
        return 0;
    }
    if eff_w == 32 {
        base >> o
    } else {
        (base >> o) & ((1u32 << eff_w) - 1)
    }
}

fn ref_ibfe(width: u32, offset: u32, base: i32) -> i32 {
    let w = width & 31;
    let o = offset & 31;
    let eff_w = w.min(32 - o);
    if eff_w == 0 {
        return 0;
    }
    let shift_l = 32 - (o + eff_w);
    let shift_r = 32 - eff_w;
    (base << shift_l) >> shift_r
}

fn ref_f32_to_f16(x: f32) -> u32 {
    let bits = x.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | m;
    }
    let r = (mant + 0x0000_1000) >> 13;
    if r == 0x400 {
        sign | (((new_exp as u32) + 1) << 10)
    } else {
        sign | ((new_exp as u32) << 10) | r
    }
}

fn ref_f16_to_f32(h: u32) -> f32 {
    let h = h & 0xFFFF;
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x03FF;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn ref_frexp(x: f32) -> (f32, f32) {
    if x == 0.0 {
        return (x, 0.0);
    }
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 126;
    let mant_bits = sign | (126u32 << 23) | (bits & 0x007F_FFFF);
    (f32::from_bits(mant_bits), exp as f32)
}

fn ref_ldexp(m: f32, e: f32) -> f32 {
    m * 2.0f32.powf(e.trunc())
}

fn assert_close(label: &str, got: f32, exp: f32, tol: f32) {
    let diff = (got - exp).abs();
    assert!(
        got.is_finite() && diff <= tol,
        "[{label}] float mismatch: got={got} (0x{:08x}) exp={exp} (0x{:08x}) diff={diff} tol={tol}",
        got.to_bits(),
        exp.to_bits(),
    );
}

#[derive(Clone, Copy)]
struct E459Params {
    u_a: [u32; 4],
    u_b: [u32; 4],
    i_a: [i32; 4],
    i_b: [i32; 4],
    f_a: [f32; 4],
    f_b: [f32; 4],
    f_c: [f32; 4],
}

impl E459Params {
    fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        for v in self.u_a {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.u_b {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.i_a {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.i_b {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.f_a {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.f_b {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.f_c {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.resize(256, 0);
        out
    }
}

fn verify_folded_intrinsics(label: &str, p: &E459Params, words: &[u32]) {
    // Expected exact u32 and f32 aggregates matching `E459_FOLD_BODY` below.
    let mut exp_u_bf = 0u32;
    let mut exp_i_bf = 0i32;
    let mut exp_f_math = 0.0f32;
    let mut exp_f_half = 0.0f32;

    let widths = [4u32, 6u32, 8u32, 10u32];
    let offsets = [1u32, 2u32, 3u32, 4u32];

    for lane in 0..4 {
        let ua = p.u_a[lane];
        let ub = p.u_b[lane];
        let ia = p.i_a[lane];
        let ib = p.i_b[lane];
        let fa = p.f_a[lane];
        let fb = p.f_b[lane];
        let fc = p.f_c[lane];
        let w = widths[lane];
        let o = offsets[lane];

        let fbh_u = ref_firstbithigh_u32(ua);
        let fbh_i = ref_firstbithigh_i32(ia);
        let fbl = ref_firstbitlow_u32(ua);
        let cb = ua.count_ones();
        let rb = ua.reverse_bits();
        let bfi_v = ref_bfi(w, o, ua, ub);
        let ubfe_v = ref_ubfe(w, o, ua);
        let ibfe_v = ref_ibfe(w, o, ia);
        let mad_u = ua.wrapping_mul(ub).wrapping_add(lane as u32 + 1);
        let mad_i = ia.wrapping_mul(ib).wrapping_add(lane as i32 + 1);
        let h16 = ref_f32_to_f16(fa);
        let f16 = ref_f16_to_f32(h16);
        let af = f32::from_bits(ua);
        let ai = fa.to_bits() as i32;
        let au = fb.to_bits();

        exp_u_bf ^= fbh_u ^ fbh_i ^ fbl ^ cb ^ rb ^ bfi_v ^ ubfe_v ^ mad_u ^ h16 ^ au;
        exp_i_bf = exp_i_bf.wrapping_add(ibfe_v.wrapping_add(mad_i).wrapping_add(ai));

        let mad_f = fa.mul_add(fb, fc);
        let fma_v = fa.mul_add(fb, fc);
        let rcp_v = 1.0f32 / (fa + (lane as f32 + 1.0));
        let (sv, cv) = fa.sin_cos();
        let ip = fa.trunc();
        let fr = fa - ip;
        let (mt, ex) = ref_frexp(fa + 1.5);
        let ld = ref_ldexp(mt, ex);

        exp_f_math += mad_f + fma_v + rcp_v + sv + cv + ip + fr + ld;
        exp_f_half += f16 + af;
    }

    let got_u = words[0];
    let got_i = words[1] as i32;
    let got_fm = f32::from_bits(words[2]);
    let got_fh = f32::from_bits(words[3]);
    assert_eq!(
        got_u, exp_u_bf,
        "[{label}] bitfield/uint fold mismatch: got=0x{got_u:08x} exp=0x{exp_u_bf:08x}"
    );
    assert_eq!(
        got_i, exp_i_bf,
        "[{label}] ibfe/mad_i/asint fold mismatch: got={got_i} exp={exp_i_bf}"
    );
    assert_close(&format!("{label}.math"), got_fm, exp_f_math, 1e-4);
    assert_close(&format!("{label}.half_asfloat"), got_fh, exp_f_half, 1e-5);
}

// ---------------------------------------------------------------------------
// Test 1: HLSL bitfield & math intrinsics across all 5 shader stages
// ---------------------------------------------------------------------------

#[test]
fn entry459_bitfield_math_intrinsics_all_stages_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("bitfield_math") else {
        return;
    };

    let p = E459Params {
        u_a: [0x0000_0000, 0x8000_0001, 0x0F0F_A55A, 0x1234_5678],
        u_b: [0xDEAD_BEEF, 0x00FF_00FF, 0x55AA_55AA, 0x8765_4321],
        i_a: [0, -1, -42, 0x0012_34F0],
        i_b: [3, -7, 11, -5],
        f_a: [0.5, -1.75, 2.25, 0.125],
        f_b: [1.25, 0.5, -3.0, 4.5],
        f_c: [-0.25, 2.0, 0.75, -1.5],
    };

    let cbuf_decl = r#"
cbuffer Params : register(b0) {
    uint4 uA;
    uint4 uB;
    int4 iA;
    int4 iB;
    float4 fA;
    float4 fB;
    float4 fC;
};
"#;

    // Shared expression body exercising every Entry #457 intrinsic across scalar, vec2, vec3, vec4.
    let eval_fn = r#"
uint4 eval_all_intrinsics() {
    uint4 w = uint4(4u, 6u, 8u, 10u);
    uint4 o = uint4(1u, 2u, 3u, 4u);

    // Scalar lanes
    uint fbh_u1 = firstbithigh(uA.x);
    uint fbh_i1 = firstbithigh(iA.x);
    uint fbl_1  = firstbitlow(uA.x);
    uint cb_1   = countbits(uA.x);
    uint rb_1   = reversebits(uA.x);
    uint bfi_1  = bfi(w.x, o.x, uA.x, uB.x);
    uint ubfe_1 = ubfe(w.x, o.x, uA.x);
    int  ibfe_1 = ibfe(w.x, o.x, iA.x);
    uint mad_u1 = mad(uA.x, uB.x, 1u);
    int  mad_i1 = mad(iA.x, iB.x, 1);
    float mad_f1 = mad(fA.x, fB.x, fC.x);
    float fma_1  = fma(fA.x, fB.x, fC.x);
    float rcp_1  = rcp(fA.x + 1.0);
    float s1 = 0.0; float c1 = 0.0; sincos(fA.x, s1, c1);
    float ip1 = 0.0; float fr1 = modf(fA.x, ip1);
    float ex1 = 0.0; float mt1 = frexp(fA.x + 1.5, ex1);
    float ld1 = ldexp(mt1, ex1);
    uint h1 = f32tof16(fA.x);
    float f16_1 = f16tof32(h1);
    float af1 = asfloat(uA.x);
    int ai1 = asint(fA.x);
    uint au1 = asuint(fB.x);

    // vec2
    uint2 fbh_u2 = firstbithigh(uA.xy);
    uint2 fbh_i2 = firstbithigh(iA.xy);
    uint2 fbl_2  = firstbitlow(uA.xy);
    uint2 cb_2   = countbits(uA.xy);
    uint2 rb_2   = reversebits(uA.xy);
    uint2 bfi_2  = bfi(w.xy, o.xy, uA.xy, uB.xy);
    uint2 ubfe_2 = ubfe(w.xy, o.xy, uA.xy);
    int2  ibfe_2 = ibfe(w.xy, o.xy, iA.xy);
    uint2 mad_u2 = mad(uA.xy, uB.xy, uint2(1u, 2u));
    int2  mad_i2 = mad(iA.xy, iB.xy, int2(1, 2));
    float2 mad_f2 = mad(fA.xy, fB.xy, fC.xy);
    float2 fma_2  = fma(fA.xy, fB.xy, fC.xy);
    float2 rcp_2  = rcp(fA.xy + float2(1.0, 2.0));
    float2 s2 = float2(0.0, 0.0); float2 c2 = float2(0.0, 0.0); sincos(fA.xy, s2, c2);
    float2 ip2 = float2(0.0, 0.0); float2 fr2 = modf(fA.xy, ip2);
    float2 ex2 = float2(0.0, 0.0); float2 mt2 = frexp(fA.xy + float2(1.5, 1.5), ex2);
    float2 ld2 = ldexp(mt2, ex2);
    uint2 h2 = f32tof16(fA.xy);
    float2 f16_2 = f16tof32(h2);
    float2 af2 = asfloat(uA.xy);
    int2 ai2 = asint(fA.xy);
    uint2 au2 = asuint(fB.xy);

    // vec3
    uint3 fbh_u3 = firstbithigh(uA.xyz);
    uint3 fbh_i3 = firstbithigh(iA.xyz);
    uint3 fbl_3  = firstbitlow(uA.xyz);
    uint3 cb_3   = countbits(uA.xyz);
    uint3 rb_3   = reversebits(uA.xyz);
    uint3 bfi_3  = bfi(w.xyz, o.xyz, uA.xyz, uB.xyz);
    uint3 ubfe_3 = ubfe(w.xyz, o.xyz, uA.xyz);
    int3  ibfe_3 = ibfe(w.xyz, o.xyz, iA.xyz);
    uint3 mad_u3 = mad(uA.xyz, uB.xyz, uint3(1u, 2u, 3u));
    int3  mad_i3 = mad(iA.xyz, iB.xyz, int3(1, 2, 3));
    float3 mad_f3 = mad(fA.xyz, fB.xyz, fC.xyz);
    float3 fma_3  = fma(fA.xyz, fB.xyz, fC.xyz);
    float3 rcp_3  = rcp(fA.xyz + float3(1.0, 2.0, 3.0));
    float3 s3 = float3(0.0, 0.0, 0.0); float3 c3 = float3(0.0, 0.0, 0.0); sincos(fA.xyz, s3, c3);
    float3 ip3 = float3(0.0, 0.0, 0.0); float3 fr3 = modf(fA.xyz, ip3);
    float3 ex3 = float3(0.0, 0.0, 0.0); float3 mt3 = frexp(fA.xyz + float3(1.5, 1.5, 1.5), ex3);
    float3 ld3 = ldexp(mt3, ex3);
    uint3 h3 = f32tof16(fA.xyz);
    float3 f16_3 = f16tof32(h3);
    float3 af3 = asfloat(uA.xyz);
    int3 ai3 = asint(fA.xyz);
    uint3 au3 = asuint(fB.xyz);

    // vec4
    uint4 fbh_u4 = firstbithigh(uA);
    uint4 fbh_i4 = firstbithigh(iA);
    uint4 fbl_4  = firstbitlow(uA);
    uint4 cb_4   = countbits(uA);
    uint4 rb_4   = reversebits(uA);
    uint4 bfi_4  = bfi(w, o, uA, uB);
    uint4 ubfe_4 = ubfe(w, o, uA);
    int4  ibfe_4 = ibfe(w, o, iA);
    uint4 mad_u4 = mad(uA, uB, uint4(1u, 2u, 3u, 4u));
    int4  mad_i4 = mad(iA, iB, int4(1, 2, 3, 4));
    float4 mad_f4 = mad(fA, fB, fC);
    float4 fma_4  = fma(fA, fB, fC);
    float4 rcp_4  = rcp(fA + float4(1.0, 2.0, 3.0, 4.0));
    float4 s4 = float4(0.0, 0.0, 0.0, 0.0); float4 c4 = float4(0.0, 0.0, 0.0, 0.0); sincos(fA, s4, c4);
    float4 ip4 = float4(0.0, 0.0, 0.0, 0.0); float4 fr4 = modf(fA, ip4);
    float4 ex4 = float4(0.0, 0.0, 0.0, 0.0); float4 mt4 = frexp(fA + float4(1.5, 1.5, 1.5, 1.5), ex4);
    float4 ld4 = ldexp(mt4, ex4);
    uint4 h4 = f32tof16(fA);
    float4 f16_4 = f16tof32(h4);
    float4 af4 = asfloat(uA);
    int4 ai4 = asint(fA);
    uint4 au4 = asuint(fB);

    // Combine lane 0 from scalar, lane 1 from vec2, lane 2 from vec3, lane 3 from vec4.
    uint u_fold =
        (fbh_u1 ^ fbh_i1 ^ fbl_1 ^ cb_1 ^ rb_1 ^ bfi_1 ^ ubfe_1 ^ mad_u1 ^ h1 ^ au1) ^
        (fbh_u2.y ^ fbh_i2.y ^ fbl_2.y ^ cb_2.y ^ rb_2.y ^ bfi_2.y ^ ubfe_2.y ^ mad_u2.y ^ h2.y ^ au2.y) ^
        (fbh_u3.z ^ fbh_i3.z ^ fbl_3.z ^ cb_3.z ^ rb_3.z ^ bfi_3.z ^ ubfe_3.z ^ mad_u3.z ^ h3.z ^ au3.z) ^
        (fbh_u4.w ^ fbh_i4.w ^ fbl_4.w ^ cb_4.w ^ rb_4.w ^ bfi_4.w ^ ubfe_4.w ^ mad_u4.w ^ h4.w ^ au4.w);

    int i_fold =
        (ibfe_1 + mad_i1 + ai1) +
        (ibfe_2.y + mad_i2.y + ai2.y) +
        (ibfe_3.z + mad_i3.z + ai3.z) +
        (ibfe_4.w + mad_i4.w + ai4.w);

    float fm =
        (mad_f1 + fma_1 + rcp_1 + s1 + c1 + ip1 + fr1 + ld1) +
        (mad_f2.y + fma_2.y + rcp_2.y + s2.y + c2.y + ip2.y + fr2.y + ld2.y) +
        (mad_f3.z + fma_3.z + rcp_3.z + s3.z + c3.z + ip3.z + fr3.z + ld3.z) +
        (mad_f4.w + fma_4.w + rcp_4.w + s4.w + c4.w + ip4.w + fr4.w + ld4.w);

    float fh =
        (f16_1 + af1) +
        (f16_2.y + af2.y) +
        (f16_3.z + af3.z) +
        (f16_4.w + af4.w);

    return uint4(u_fold, (uint)i_fold, asuint(fm), asuint(fh));
}
"#;

    // 1. cs_6_6: full folded check + per-intrinsic individual lane checks across 4 lanes.
    let cs_hlsl = format!(
        r#"
{cbuf_decl}
RWStructuredBuffer<uint4> OutBuf : register(u0);
{eval_fn}
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint4 w = uint4(4u, 6u, 8u, 10u);
    uint4 o = uint4(1u, 2u, 3u, 4u);
    OutBuf[0] = eval_all_intrinsics();
    OutBuf[1] = firstbithigh(uA);
    OutBuf[2] = firstbithigh(iA);
    OutBuf[3] = firstbitlow(uA);
    OutBuf[4] = countbits(uA);
    OutBuf[5] = reversebits(uA);
    OutBuf[6] = bfi(w, o, uA, uB);
    OutBuf[7] = ubfe(w, o, uA);
    OutBuf[8] = asuint(ibfe(w, o, iA));
    OutBuf[9] = mad(uA, uB, uint4(1u, 2u, 3u, 4u));
    OutBuf[10] = asuint(mad(iA, iB, int4(1, 2, 3, 4)));
    OutBuf[11] = asuint(mad(fA, fB, fC));
    OutBuf[12] = asuint(fma(fA, fB, fC));
    OutBuf[13] = asuint(rcp(fA + float4(1.0, 2.0, 3.0, 4.0)));
    float4 s4 = float4(0.0, 0.0, 0.0, 0.0);
    float4 c4 = float4(0.0, 0.0, 0.0, 0.0);
    sincos(fA, s4, c4);
    OutBuf[14] = asuint(s4);
    OutBuf[15] = asuint(c4);
    float4 ip4 = float4(0.0, 0.0, 0.0, 0.0);
    float4 fr4 = modf(fA, ip4);
    OutBuf[16] = asuint(ip4);
    OutBuf[17] = asuint(fr4);
    float4 ex4 = float4(0.0, 0.0, 0.0, 0.0);
    float4 mt4 = frexp(fA + float4(1.5, 1.5, 1.5, 1.5), ex4);
    OutBuf[18] = asuint(mt4);
    OutBuf[19] = asuint(ex4);
    OutBuf[20] = asuint(ldexp(mt4, ex4));
    uint4 h4 = f32tof16(fA);
    OutBuf[21] = h4;
    OutBuf[22] = asuint(f16tof32(h4));
    OutBuf[23] = asuint(asfloat(uA));
    OutBuf[24] = asuint(asint(fA));
    OutBuf[25] = asuint(fB);
}}
"#
    );

    // 2. ps_6_6: outputs folded uint4 via R32G32B32A32_FLOAT MRT (asfloat preserves exact bits).
    let fs_vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let ps_hlsl = format!(
        r#"
{cbuf_decl}
{eval_fn}
float4 main(float4 pos : SV_Position) : SV_Target0 {{
    uint4 v = eval_all_intrinsics();
    return float4(asfloat(v.x), asfloat(v.y), asfloat(v.z), asfloat(v.w));
}}
"#
    );

    // 3. as_6_5 + ms_6_5: amplification shader computes folded result and forwards in payload;
    //    mesh shader computes its own folded result and outputs both to a 2-MRT fragment pass.
    let as_hlsl = format!(
        r#"
struct MeshPayload {{
    uint4 asRes;
}};
groupshared MeshPayload sPayload;
{cbuf_decl}
{eval_fn}
[numthreads(1, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {{
    sPayload.asRes = eval_all_intrinsics();
    DispatchMesh(1, 1, 1, sPayload);
}}
"#
    );
    let ms_hlsl = format!(
        r#"
struct MeshPayload {{
    uint4 asRes;
}};
struct VertOut {{
    float4 pos : SV_Position;
    nointerpolation uint4 asRes : TEXCOORD0;
    nointerpolation uint4 msRes : TEXCOORD1;
}};
{cbuf_decl}
{eval_fn}
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(
    uint3 gtid : SV_GroupThreadID,
    in payload MeshPayload pl,
    out vertices VertOut verts[3],
    out indices uint3 tris[1])
{{
    SetMeshOutputCounts(3, 1);
    uint4 msRes = eval_all_intrinsics();
    verts[0].pos = float4(-1.0, -1.0, 0.0, 1.0);
    verts[1].pos = float4( 3.0, -1.0, 0.0, 1.0);
    verts[2].pos = float4(-1.0,  3.0, 0.0, 1.0);
    verts[0].asRes = pl.asRes; verts[0].msRes = msRes;
    verts[1].asRes = pl.asRes; verts[1].msRes = msRes;
    verts[2].asRes = pl.asRes; verts[2].msRes = msRes;
    tris[0] = uint3(0, 1, 2);
}}
"#
    );
    let ms_ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    nointerpolation uint4 asRes : TEXCOORD0;
    nointerpolation uint4 msRes : TEXCOORD1;
};
struct PSOut {
    float4 c0 : SV_Target0;
    float4 c1 : SV_Target1;
};
PSOut main(PSIn i) {
    PSOut o;
    o.c0 = float4(asfloat(i.asRes.x), asfloat(i.asRes.y), asfloat(i.asRes.z), asfloat(i.asRes.w));
    o.c1 = float4(asfloat(i.msRes.x), asfloat(i.msRes.y), asfloat(i.msRes.z), asfloat(i.msRes.w));
    return o;
}
"#;

    // 4. lib_6_5: RayGeneration traces into Miss (0-instance TLAS), Miss computes all 19 intrinsics.
    let lib_rg_hlsl = r#"
struct RayPayload {
    uint4 res;
};
RaytracingAccelerationStructure SceneAS : register(t0);
RWStructuredBuffer<uint4> OutLib : register(u0);
[shader("raygeneration")]
void main() {
    RayDesc ray;
    ray.Origin = float3(0.0, 0.0, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.001;
    ray.TMax = 10.0;
    RayPayload pl;
    pl.res = uint4(0u, 0u, 0u, 0u);
    TraceRay(SceneAS, 0u, 0xFFu, 0u, 0u, 0u, ray, pl);
    OutLib[0] = pl.res;
}
"#;
    let lib_ms_hlsl = format!(
        r#"
struct RayPayload {{
    uint4 res;
}};
{cbuf_decl}
{eval_fn}
[shader("miss")]
void main(inout RayPayload pl) {{
    pl.res = eval_all_intrinsics();
}}
"#
    );

    const CB_ID: u64 = 1;
    const CS_OUT_ID: u64 = 2;
    const PS_RT_ID: u64 = 3;
    const PS_RB_ID: u64 = 4;
    const AS_RT_ID: u64 = 5;
    const MS_RT_ID: u64 = 6;
    const AS_RB_ID: u64 = 7;
    const MS_RB_ID: u64 = 8;
    const LIB_OUT_ID: u64 = 9;
    const LIB_TLAS_ID: u64 = 10;
    const LIB_SCRATCH_ID: u64 = 11;
    const LIB_INST_ID: u64 = 12;
    const LIB_SBT_ID: u64 = 13;

    let cs_out_bytes = 26u64 * 16;
    let pitch_4x4 = aligned_pitch(4, 16);
    let rt_rb_bytes = u64::from(pitch_4x4) * 4;

    let (cs_spv, cs_b) = compile_hlsl_stage("e459_cs", &cs_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_stage("e459_fsvs", fs_vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e459_ps",
        &ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let mut resources = vec![
        buf_spec(CB_ID, 256, true, false),
        buf_spec(CS_OUT_ID, cs_out_bytes, true, true),
        tex_2d(PS_RT_ID, 4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT),
        buf_spec(PS_RB_ID, rt_rb_bytes, false, true),
    ];
    let cb_bytes = p.to_bytes();
    let mut uploads: Vec<(u64, Vec<u8>)> = vec![
        (CB_ID, cb_bytes),
        (CS_OUT_ID, vec![0u8; cs_out_bytes as usize]),
    ];

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 100,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    }];
    let mut gfx_psos = vec![base_gfx_pso(
        200,
        vs_spv,
        ps_spv,
        convert_bindings(&ps_b),
        vec![DXGI_FORMAT_R32G32B32A32_FLOAT],
        0,
    )];

    let mut cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 100,
            bindings: vec![
                cbuffer_slot(
                    find_binding(&cs_b, DxbcBindingKind::ConstantBuffer, 0),
                    CB_ID,
                    256,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
                uav_buf_slot(
                    find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0),
                    CS_OUT_ID,
                    cs_out_bytes,
                    SHADER_STAGE_COMPUTE_BIT,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(PS_RT_ID)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 200,
            bindings: vec![cbuffer_slot(
                find_binding(&ps_b, DxbcBindingKind::ConstantBuffer, 0),
                CB_ID,
                256,
                SHADER_STAGE_FRAGMENT_BIT,
            )],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: PS_RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: PS_RB_ID,
            dst_offset: 0,
            row_pitch: pitch_4x4,
            width: 4,
            height: 4,
            src_tex_id: PS_RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    if env.supports_mesh {
        let (as_spv, as_b) = compile_hlsl_stage("e459_as", &as_hlsl, "main", "as_6_5", 0);
        let (ms_spv, ms_b) = compile_hlsl_stage("e459_ms", &ms_hlsl, "main", "ms_6_5", 16);
        let (mps_spv, _) = compile_hlsl_stage(
            "e459_msps",
            ms_ps_hlsl,
            "main",
            "ps_6_6",
            PS_SPIRV_BINDING_OFFSET,
        );
        let mut ms_spec = base_gfx_pso(
            201,
            Vec::new(),
            mps_spv,
            merge_bindings(&[convert_bindings(&as_b), convert_bindings(&ms_b)]),
            vec![
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            ],
            0,
        );
        ms_spec.as_spirv = Some(as_spv);
        ms_spec.ms_spirv = Some(ms_spv);
        gfx_psos.push(ms_spec);

        resources.extend([
            tex_2d(AS_RT_ID, 4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT),
            tex_2d(MS_RT_ID, 4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT),
            buf_spec(AS_RB_ID, rt_rb_bytes, false, true),
            buf_spec(MS_RB_ID, rt_rb_bytes, false, true),
        ]);
        cmds.extend([
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(AS_RT_ID), rt_full(MS_RT_ID)],
                dsv: None,
            },
            D3d12ExecCommand::DispatchMesh {
                pso_id: 201,
                bindings: vec![
                    cbuffer_slot(
                        find_binding(&as_b, DxbcBindingKind::ConstantBuffer, 0),
                        CB_ID,
                        256,
                        SHADER_STAGE_TASK_EXT,
                    ),
                    cbuffer_slot(
                        find_binding(&ms_b, DxbcBindingKind::ConstantBuffer, 0),
                        CB_ID,
                        256,
                        SHADER_STAGE_MESH_EXT,
                    ),
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: AS_RT_ID,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: MS_RT_ID,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: AS_RB_ID,
                dst_offset: 0,
                row_pitch: pitch_4x4,
                width: 4,
                height: 4,
                src_tex_id: AS_RT_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: MS_RB_ID,
                dst_offset: 0,
                row_pitch: pitch_4x4,
                width: 4,
                height: 4,
                src_tex_id: MS_RT_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    if env.supports_rt_pipeline {
        let (rg_spv, rg_b) = compile_hlsl_stage("e459_lib_rg", lib_rg_hlsl, "main", "lib_6_5", 0);
        let (miss_spv, miss_b) =
            compile_hlsl_stage("e459_lib_ms", &lib_ms_hlsl, "main", "lib_6_5", 0);
        let rt_spec = D3d12ExecRtPsoSpec {
            id: 300,
            shaders: vec![
                D3d12ExecRtShaderSpec {
                    export_name: "E459LibRG".to_owned(),
                    stage: D3d12ExecRtShaderStage::RayGeneration,
                    spirv: rg_spv,
                    bindings: convert_bindings(&rg_b),
                },
                D3d12ExecRtShaderSpec {
                    export_name: "E459LibMiss".to_owned(),
                    stage: D3d12ExecRtShaderStage::Miss,
                    spirv: miss_spv,
                    bindings: convert_bindings(&miss_b),
                },
            ],
            hit_groups: Vec::new(),
            max_recursion_depth: 1,
        };
        let handles = env
            .exec
            .ensure_rt_pso(&rt_spec)
            .expect("ensure lib_6_5 RT PSO");
        let align = SbtAlignment::from_adapter_props(
            env.info.rt_shader_group_handle_size,
            env.info.rt_shader_group_handle_alignment,
            env.info.rt_shader_group_base_alignment,
        );
        let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
            align,
            SbtRecord::handle_only(&handles["E459LibRG"]),
            &[SbtRecord::handle_only(&handles["E459LibMiss"])],
            &[],
            &[],
        )
        .expect("pack lib_6_5 SBT");
        let tlas_info = env
            .exec
            .query_rt_as_prebuild_info(true, &[], 0)
            .expect("empty TLAS prebuild");

        resources.extend([
            buf_spec(LIB_OUT_ID, 256, true, true),
            buf_spec(
                LIB_TLAS_ID,
                tlas_info.result_data_max_size_bytes.max(4096),
                false,
                false,
            ),
            buf_spec(
                LIB_SCRATCH_ID,
                tlas_info.scratch_data_size_bytes.max(65536),
                false,
                false,
            ),
            buf_spec(LIB_INST_ID, 256, true, false),
            buf_spec(LIB_SBT_ID, sbt_bytes.len().max(256) as u64, true, false),
        ]);
        uploads.push((LIB_OUT_ID, vec![0u8; 256]));
        uploads.push((LIB_INST_ID, vec![0u8; 256]));
        uploads.push((LIB_SBT_ID, sbt_bytes));

        let empty_tbl = D3d12ExecRtDispatchTableRegion::default();
        cmds.extend([
            D3d12ExecCommand::BuildRaytracingAs {
                dst_res_id: LIB_TLAS_ID,
                dst_offset: 0,
                scratch_res_id: LIB_SCRATCH_ID,
                scratch_offset: 0,
                inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                    instance_buf_id: LIB_INST_ID,
                    instance_buf_offset: 0,
                    instance_count: 0,
                    instance_blas_targets: Vec::new(),
                },
            },
            D3d12ExecCommand::TraceRays {
                pso_id: 300,
                bindings: vec![
                    as_slot(
                        find_binding(&rg_b, DxbcBindingKind::AccelerationStructure, 0),
                        LIB_TLAS_ID,
                        SHADER_STAGE_ALL_RT_KHR,
                    ),
                    uav_buf_slot(
                        find_binding(&rg_b, DxbcBindingKind::StructuredUav, 0),
                        LIB_OUT_ID,
                        16,
                        SHADER_STAGE_ALL_RT_KHR,
                    ),
                    cbuffer_slot(
                        find_binding(&miss_b, DxbcBindingKind::ConstantBuffer, 0),
                        CB_ID,
                        256,
                        SHADER_STAGE_ALL_RT_KHR,
                    ),
                ],
                raygen: sbt_layout.raygen.to_dispatch_region(LIB_SBT_ID),
                miss: sbt_layout.miss.to_dispatch_region(LIB_SBT_ID),
                hit_group: empty_tbl,
                callable: empty_tbl,
                width: 1,
                height: 1,
                depth: 1,
            },
        ]);
    }

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();
    let mut readbacks: Vec<(u64, usize)> = vec![
        (CS_OUT_ID, cs_out_bytes as usize),
        (PS_RB_ID, rt_rb_bytes as usize),
    ];
    if env.supports_mesh {
        readbacks.extend([
            (AS_RB_ID, rt_rb_bytes as usize),
            (MS_RB_ID, rt_rb_bytes as usize),
        ]);
    }
    if env.supports_rt_pipeline {
        readbacks.push((LIB_OUT_ID, 256));
    }

    let res = env
        .exec
        .execute_batch(
            &resources,
            &upload_refs,
            &readbacks,
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute entry459 bitfield/math batch");

    // Verify cs_6_6 folded + every individual intrinsic & vector lane!
    let cs_words = read_u32_vec(rb_bytes(&res, CS_OUT_ID));
    verify_folded_intrinsics("cs_6_6", &p, &cs_words[0..4]);

    let widths = [4u32, 6u32, 8u32, 10u32];
    let offsets = [1u32, 2u32, 3u32, 4u32];
    for lane in 0..4 {
        let ua = p.u_a[lane];
        let ub = p.u_b[lane];
        let ia = p.i_a[lane];
        let ib = p.i_b[lane];
        let fa = p.f_a[lane];
        let fb = p.f_b[lane];
        let fc = p.f_c[lane];
        let w = widths[lane];
        let o = offsets[lane];

        assert_eq!(
            cs_words[4 + lane],
            ref_firstbithigh_u32(ua),
            "firstbithigh(u32) lane {lane}"
        );
        assert_eq!(
            cs_words[2 * 4 + lane],
            ref_firstbithigh_i32(ia),
            "firstbithigh(i32) lane {lane}"
        );
        assert_eq!(
            cs_words[3 * 4 + lane],
            ref_firstbitlow_u32(ua),
            "firstbitlow lane {lane}"
        );
        assert_eq!(
            cs_words[4 * 4 + lane],
            ua.count_ones(),
            "countbits lane {lane}"
        );
        assert_eq!(
            cs_words[5 * 4 + lane],
            ua.reverse_bits(),
            "reversebits lane {lane}"
        );
        assert_eq!(
            cs_words[6 * 4 + lane],
            ref_bfi(w, o, ua, ub),
            "bfi lane {lane}"
        );
        assert_eq!(
            cs_words[7 * 4 + lane],
            ref_ubfe(w, o, ua),
            "ubfe lane {lane}"
        );
        assert_eq!(
            cs_words[8 * 4 + lane] as i32,
            ref_ibfe(w, o, ia),
            "ibfe lane {lane}"
        );
        assert_eq!(
            cs_words[9 * 4 + lane],
            ua.wrapping_mul(ub).wrapping_add(lane as u32 + 1),
            "mad(u32) lane {lane}"
        );
        assert_eq!(
            cs_words[10 * 4 + lane] as i32,
            ia.wrapping_mul(ib).wrapping_add(lane as i32 + 1),
            "mad(i32) lane {lane}"
        );
        assert_close(
            "cs.mad_f",
            f32::from_bits(cs_words[11 * 4 + lane]),
            fa.mul_add(fb, fc),
            1e-5,
        );
        assert_close(
            "cs.fma",
            f32::from_bits(cs_words[12 * 4 + lane]),
            fa.mul_add(fb, fc),
            1e-5,
        );
        assert_close(
            "cs.rcp",
            f32::from_bits(cs_words[13 * 4 + lane]),
            1.0 / (fa + (lane as f32 + 1.0)),
            1e-5,
        );
        let (sv, cv) = fa.sin_cos();
        assert_close("cs.sin", f32::from_bits(cs_words[14 * 4 + lane]), sv, 1e-5);
        assert_close("cs.cos", f32::from_bits(cs_words[15 * 4 + lane]), cv, 1e-5);
        let ip = fa.trunc();
        assert_close(
            "cs.modf_ip",
            f32::from_bits(cs_words[16 * 4 + lane]),
            ip,
            0.0,
        );
        assert_close(
            "cs.modf_fr",
            f32::from_bits(cs_words[17 * 4 + lane]),
            fa - ip,
            1e-6,
        );
        let (mt, ex) = ref_frexp(fa + 1.5);
        assert_close(
            "cs.frexp_mt",
            f32::from_bits(cs_words[18 * 4 + lane]),
            mt,
            1e-6,
        );
        assert_close(
            "cs.frexp_ex",
            f32::from_bits(cs_words[19 * 4 + lane]),
            ex,
            0.0,
        );
        assert_close(
            "cs.ldexp",
            f32::from_bits(cs_words[20 * 4 + lane]),
            ref_ldexp(mt, ex),
            1e-6,
        );
        let h16 = ref_f32_to_f16(fa);
        assert_eq!(cs_words[21 * 4 + lane], h16, "f32tof16 lane {lane}");
        assert_close(
            "cs.f16tof32",
            f32::from_bits(cs_words[22 * 4 + lane]),
            ref_f16_to_f32(h16),
            0.0,
        );
        assert_eq!(cs_words[23 * 4 + lane], ua, "asfloat roundtrip lane {lane}");
        assert_eq!(
            cs_words[24 * 4 + lane],
            fa.to_bits(),
            "asint roundtrip lane {lane}"
        );
        assert_eq!(
            cs_words[25 * 4 + lane],
            fb.to_bits(),
            "asuint roundtrip lane {lane}"
        );
    }

    // Verify ps_6_6
    let ps_px = read_tex_rgba32f_row_pixels(rb_bytes(&res, PS_RB_ID), 4, 4);
    verify_folded_intrinsics("ps_6_6", &p, &ps_px[0]);

    // Verify as_6_5 + ms_6_5
    if env.supports_mesh {
        let as_px = read_tex_rgba32f_row_pixels(rb_bytes(&res, AS_RB_ID), 4, 4);
        let ms_px = read_tex_rgba32f_row_pixels(rb_bytes(&res, MS_RB_ID), 4, 4);
        verify_folded_intrinsics("as_6_5", &p, &as_px[0]);
        verify_folded_intrinsics("ms_6_5", &p, &ms_px[0]);
    }

    // Verify lib_6_5
    if env.supports_rt_pipeline {
        let lib_words = read_u32_vec(rb_bytes(&res, LIB_OUT_ID));
        verify_folded_intrinsics("lib_6_5", &p, &lib_words[0..4]);
    }

    eprintln!(
        "[entry459::bitfield_math] PASS adapter={} mesh={} rt={}",
        env.info.device_name, env.supports_mesh, env.supports_rt_pipeline
    );
}

// ---------------------------------------------------------------------------
// Test 2: Binary DXIL lib_6_5 6-stage DXR procedural sphere pipeline
// ---------------------------------------------------------------------------

// LLVM 3.7 bitcode constants matching crates/al-shader/src/dxil.rs
const BLOCKINFO_BLOCK_ID: u32 = 0;
const BLOCKINFO_CODE_SETBID: u32 = 1;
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
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;
const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;
const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_ALLOCA: u32 = 19;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;

// DXIL opcodes
const DXOP_SQRT: i64 = 24;
const DXOP_CREATE_HANDLE: i64 = 57;
const DXOP_RAW_BUFFER_STORE: i64 = 140;
const DXOP_HIT_KIND: i64 = 143;
const DXOP_DISPATCH_RAYS_INDEX: i64 = 145;
const DXOP_OBJECT_RAY_ORIGIN: i64 = 149;
const DXOP_OBJECT_RAY_DIRECTION: i64 = 150;
const DXOP_OBJECT_TO_WORLD: i64 = 151;
const DXOP_WORLD_TO_OBJECT: i64 = 152;
const DXOP_RAY_TMIN: i64 = 153;
const DXOP_RAY_TCURRENT: i64 = 154;
const DXOP_IGNORE_HIT: i64 = 155;
const DXOP_ACCEPT_HIT_AND_END_SEARCH: i64 = 156;
const DXOP_TRACE_RAY: i64 = 157;
const DXOP_REPORT_HIT: i64 = 158;
const DXOP_CALL_SHADER: i64 = 159;

fn enc_svbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_bc_str(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn push_md(w: &mut BitcodeWriter, next_md: &mut usize, code: u32, ops: &[u64]) -> usize {
    w.write_unabbrev(4, code, ops);
    *next_md += 1;
    *next_md // 1-based metadata reference ID
}

/// Builds a binary DXIL `lib_6_5` container implementing all 6 DXR stages with:
/// - Multi-field `Payload { f32, f32, f32, i32, f32 }`
/// - Multi-field `Attr { f32, f32, i32 }`
/// - Multi-field `CallData { f32, f32, f32, f32, i32 }`
/// - LLVM `bitcast` (`op=11`) round-trips on `Payload*` and `Attr*`
/// - `Intersection`: analytical unit-sphere test in object space using `objectRayOrigin`,
///   `objectRayDirection`, `dx.op.sqrt`, and `reportHit`
/// - `AnyHit`: dynamic `ignoreHit` when `hitKind == 0`, `acceptHitAndEndSearch` otherwise
/// - `ClosestHit`: writes `objectToWorld[0][3]`, `worldToObject[0][3]`, `attr.f0`, `hitKind`, `rayTCurrent`
/// - `Miss`: writes sentinel `-99.0, -88.0, 0.0, 777, rayTMin`
/// - `Callable`: writes `f2 = f0 + f1`, `f3 = f0 * 3.0`, `i4 = 42`
/// - `RayGeneration`: launches 4 rays along +Z at `x = 0.2, 1.0, 1.8, 2.6`, `y = 2.0`, `z = 0.0`,
///   invokes `traceRay` + `callShader`, and writes 32 bytes per ray to `RWByteAddressBuffer u0`.
fn build_dxr6_sphere_lib_6_5() -> Vec<u8> {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut w = BitcodeWriter::new();

    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (35 entries, indices 0..=34)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[35]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5: i8*
    write_bc_str(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5]); // 6: Handle
    write_bc_str(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 2, 1]); // 7: Payload
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 8: Payload*
    write_bc_str(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Attr");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 2]); // 9: Attr
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[9, 0]); // 10: Attr*
    write_bc_str(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.CallData");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 11: CallData
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[11, 0]); // 12: CallData*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 0]); // 13: f32*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]); // 14: i32*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 15: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 8, 10]); // 16: void (Payload*, Attr*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 8]); // 17: void (Payload*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 12]); // 18: void (CallData*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2, 3]); // 19: createHandle
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 6, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 8],
    ); // 20: traceRay
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2, 1, 2, 10]); // 21: reportHit
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 12]); // 22: callShader
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2]); // 23: ignoreHit / acceptHit
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2]); // 24: o2w / w2o
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2]); // 25: rayTMin / rayTCurrent
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 26: hitKind
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 4]); // 27: dispatchRaysIndex(op, i8)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 4]); // 28: objectRayOrigin/Dir(op, i8)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1]); // 29: dx.op.sqrt(op, f32)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 2, 2, 2, 2, 4, 2]); // 30: rawBufferStore.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 1, 1, 1, 1, 4, 2]); // 31: rawBufferStore.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 32: unused pad
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 33: unused pad
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 34: unused pad
    w.end_subblock(4, tb);

    // Module functions (ids 0..=21)
    let fns: &[(u64, u64, &str)] = &[
        (15, 0, "E459RayGen"),
        (15, 0, "E459Intersection"),
        (16, 0, "E459AnyHit"),
        (16, 0, "E459ClosestHit"),
        (17, 0, "E459Miss"),
        (18, 0, "E459Callable"),
        (19, 1, "dx.op.createHandle"),
        (20, 1, "dx.op.traceRay.struct.Payload"),
        (21, 1, "dx.op.reportHit.struct.Attr"),
        (22, 1, "dx.op.callShader.struct.CallData"),
        (23, 1, "dx.op.ignoreHit"),
        (23, 1, "dx.op.acceptHitAndEndSearch"),
        (24, 1, "dx.op.objectToWorld"),
        (24, 1, "dx.op.worldToObject"),
        (25, 1, "dx.op.rayTMin"),
        (25, 1, "dx.op.rayTCurrent"),
        (26, 1, "dx.op.hitKind"),
        (27, 1, "dx.op.dispatchRaysIndex.i32"),
        (28, 1, "dx.op.objectRayOrigin.f32"),
        (28, 1, "dx.op.objectRayDirection.f32"),
        (29, 1, "dx.op.sqrt.f32"),
        (30, 1, "dx.op.rawBufferStore.i32"),
    ];
    for &(ty_id, is_proto, _) in fns {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty_id, 0, is_proto, 0]);
    }
    let fn_ch = 6usize;
    let fn_tr = 7usize;
    let fn_rh = 8usize;
    let fn_cs = 9usize;
    let fn_ih = 10usize;
    let fn_ah = 11usize;
    let fn_o2w = 12usize;
    let fn_w2o = 13usize;
    let fn_tmin = 14usize;
    let fn_tcur = 15usize;
    let fn_hk = 16usize;
    let fn_dri = 17usize;
    let fn_oro = 18usize;
    let fn_ord = 19usize;
    let fn_sqrt = 20usize;
    let fn_rbs = 21usize;

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, &(_, _, name)) in fns.iter().enumerate() {
        let mut ops = vec![id as u64];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    // Constants block starting at vid = 22
    let mut c_vid = fns.len();
    let mut add_i32 = |w: &mut BitcodeWriter, v: i64| -> usize {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[enc_svbr(v)]);
        let id = c_vid;
        c_vid += 1;
        id
    };
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c0 = add_i32(&mut w, 0);
    let c1 = add_i32(&mut w, 1);
    let c2 = add_i32(&mut w, 2);
    let c3 = add_i32(&mut w, 3);
    let c4 = add_i32(&mut w, 4);
    let c5 = add_i32(&mut w, 5);
    let c6 = add_i32(&mut w, 6);
    let c7 = add_i32(&mut w, 7);
    let c8 = add_i32(&mut w, 8);
    let c9 = add_i32(&mut w, 9);
    let c10 = add_i32(&mut w, 10);
    let c11 = add_i32(&mut w, 11);
    let c12 = add_i32(&mut w, 12);
    let c16 = add_i32(&mut w, 16);
    let c32 = add_i32(&mut w, 32);
    let c42 = add_i32(&mut w, 42);
    let c255 = add_i32(&mut w, 255);
    let c777 = add_i32(&mut w, 777);
    let c_op_sqrt = add_i32(&mut w, DXOP_SQRT);
    let c_op_ch = add_i32(&mut w, DXOP_CREATE_HANDLE);
    let c_op_rbs = add_i32(&mut w, DXOP_RAW_BUFFER_STORE);
    let c_op_hk = add_i32(&mut w, DXOP_HIT_KIND);
    let c_op_dri = add_i32(&mut w, DXOP_DISPATCH_RAYS_INDEX);
    let c_op_oro = add_i32(&mut w, DXOP_OBJECT_RAY_ORIGIN);
    let c_op_ord = add_i32(&mut w, DXOP_OBJECT_RAY_DIRECTION);
    let c_op_o2w = add_i32(&mut w, DXOP_OBJECT_TO_WORLD);
    let c_op_w2o = add_i32(&mut w, DXOP_WORLD_TO_OBJECT);
    let c_op_tmin = add_i32(&mut w, DXOP_RAY_TMIN);
    let c_op_tcur = add_i32(&mut w, DXOP_RAY_TCURRENT);
    let c_op_ih = add_i32(&mut w, DXOP_IGNORE_HIT);
    let c_op_ah = add_i32(&mut w, DXOP_ACCEPT_HIT_AND_END_SEARCH);
    let c_op_tr = add_i32(&mut w, DXOP_TRACE_RAY);
    let c_op_rh = add_i32(&mut w, DXOP_REPORT_HIT);
    let c_op_cs = add_i32(&mut w, DXOP_CALL_SHADER);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    let ci8_0 = add_i32(&mut w, 0);
    let ci8_1 = add_i32(&mut w, 1);
    let ci8_2 = add_i32(&mut w, 2);
    let ci8_15 = add_i32(&mut w, 15);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let cfalse = add_i32(&mut w, 0);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let mut add_f32 = |w: &mut BitcodeWriter, v: f32| -> usize {
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(v.to_bits())]);
        let id = c_vid;
        c_vid += 1;
        id
    };
    let cf0 = add_f32(&mut w, 0.0);
    let cf0001 = add_f32(&mut w, 0.001);
    let cf02 = add_f32(&mut w, 0.2);
    let cf05 = add_f32(&mut w, 0.5);
    let cf08 = add_f32(&mut w, 0.8);
    let cf1 = add_f32(&mut w, 1.0);
    let cf2 = add_f32(&mut w, 2.0);
    let cf3 = add_f32(&mut w, 3.0);
    let cf10 = add_f32(&mut w, 10.0);
    let cf100 = add_f32(&mut w, 100.0);
    let cf_m99 = add_f32(&mut w, -99.0);
    let cf_m88 = add_f32(&mut w, -88.0);
    w.end_subblock(4, mcb);
    let _ = (c4, c16, c32);
    let base_vid = c_vid;

    // Metadata
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md_i = 0usize;
    let md_lib_str = push_md(
        &mut w,
        &mut md_i,
        METADATA_STRING,
        &"lib".bytes().map(u64::from).collect::<Vec<_>>(),
    );
    let md_0 = push_md(&mut w, &mut md_i, METADATA_VALUE, &[2, c0 as u64]);
    let md_1 = push_md(&mut w, &mut md_i, METADATA_VALUE, &[2, c1 as u64]);
    let md_5 = push_md(&mut w, &mut md_i, METADATA_VALUE, &[2, c5 as u64]);
    let md_6 = push_md(&mut w, &mut md_i, METADATA_VALUE, &[2, c6 as u64]);
    let md_8 = push_md(&mut w, &mut md_i, METADATA_VALUE, &[2, c8 as u64]);
    let md_11 = push_md(&mut w, &mut md_i, METADATA_VALUE, &[2, c11 as u64]);
    let md_16 = push_md(&mut w, &mut md_i, METADATA_VALUE, &[2, c16 as u64]);
    let md_sm = push_md(
        &mut w,
        &mut md_i,
        METADATA_NODE,
        &[md_lib_str as u64, md_6 as u64, md_5 as u64],
    );

    let md_as_name = push_md(
        &mut w,
        &mut md_i,
        METADATA_STRING,
        &"SceneAS".bytes().map(u64::from).collect::<Vec<_>>(),
    );
    let md_t0_rec = push_md(
        &mut w,
        &mut md_i,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            md_as_name as u64,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_16 as u64,
            md_0 as u64,
            md_0 as u64,
        ],
    );
    let md_srv_list = push_md(&mut w, &mut md_i, METADATA_NODE, &[md_t0_rec as u64]);

    let md_u0_name = push_md(
        &mut w,
        &mut md_i,
        METADATA_STRING,
        &"OutBuf".bytes().map(u64::from).collect::<Vec<_>>(),
    );
    let md_u0_rec = push_md(
        &mut w,
        &mut md_i,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            md_u0_name as u64,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_11 as u64,
            md_0 as u64,
            md_0 as u64,
            md_0 as u64,
            0,
        ],
    );
    let md_uav_list = push_md(&mut w, &mut md_i, METADATA_NODE, &[md_u0_rec as u64]);
    let md_res = push_md(
        &mut w,
        &mut md_i,
        METADATA_NODE,
        &[md_srv_list as u64, md_uav_list as u64, 0, 0],
    );

    let mut entry_mds = Vec::new();
    for (fn_id, ename, fn_ty_id, kind_val) in [
        (0u64, "E459RayGen", 15u64, c7),
        (1, "E459Intersection", 15, c8),
        (2, "E459AnyHit", 16, c9),
        (3, "E459ClosestHit", 16, c10),
        (4, "E459Miss", 17, c11),
        (5, "E459Callable", 18, c12),
    ] {
        let md_fn = push_md(&mut w, &mut md_i, METADATA_VALUE, &[fn_ty_id, fn_id]);
        let md_name = push_md(
            &mut w,
            &mut md_i,
            METADATA_STRING,
            &ename.bytes().map(u64::from).collect::<Vec<_>>(),
        );
        let md_kind = push_md(&mut w, &mut md_i, METADATA_VALUE, &[2, kind_val as u64]);
        let md_props = push_md(
            &mut w,
            &mut md_i,
            METADATA_NODE,
            &[md_8 as u64, md_kind as u64],
        );
        let md_tup = push_md(
            &mut w,
            &mut md_i,
            METADATA_NODE,
            &[md_fn as u64, md_name as u64, 0, 0, md_props as u64],
        );
        entry_mds.push(md_tup as u64);
    }

    write_bc_str(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[(md_sm - 1) as u64]);
    write_bc_str(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[(md_res - 1) as u64]);
    write_bc_str(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    let ep_0based: Vec<u64> = entry_mds.iter().map(|m| m - 1).collect();
    w.write_unabbrev(4, METADATA_NAMED_NODE, &ep_0based);
    w.end_subblock(4, mdb);

    // ------------------------------------------------------------------
    // Function 0: E459RayGen
    // ------------------------------------------------------------------
    {
        let mut vid = base_vid;
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

        let p_alloca = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[8, 2, c1 as u64, 0]);
        vid += 1;
        let cd_alloca = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[12, 2, c1 as u64, 0]);
        vid += 1;
        // Pointer bitcast round-trip on Payload*
        let p_i8 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(vid, p_alloca), 5, 11]);
        vid += 1;
        let p_bc = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(vid, p_i8), 8, 11]);
        vid += 1;

        // launchX = dispatchRaysIndex(0)
        let lx = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_dri), rel(vid, c_op_dri), rel(vid, ci8_0)],
        );
        vid += 1;
        // lxf = sitofp i32 lx -> f32 (LLVM 3.7 cast op = 6)
        let lxf = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(vid, lx), 1, 6]);
        vid += 1;
        // ox = lxf * 0.8 + 0.2
        let ox0 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, lxf), rel(vid, cf08), 2]);
        vid += 1;
        let ox = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, ox0), rel(vid, cf02), 0]);
        vid += 1;

        // createHandle(SRV=0, id=0, idx=0, nu=false) and createHandle(UAV=1, id=0, idx=0, nu=false)
        let h_as = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_ch),
                rel(vid, c_op_ch),
                rel(vid, ci8_0),
                rel(vid, c0),
                rel(vid, c0),
                rel(vid, cfalse),
            ],
        );
        vid += 1;
        let h_uav = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_ch),
                rel(vid, c_op_ch),
                rel(vid, ci8_1),
                rel(vid, c0),
                rel(vid, c0),
                rel(vid, cfalse),
            ],
        );
        vid += 1;

        // Init callData.f0 = lxf, callData.f1 = 10.0
        let cd_g0 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 11, rel(vid, cd_alloca), rel(vid, c0), rel(vid, c0)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, cd_g0), rel(vid, lxf), 0, 0],
        );
        let cd_g1 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 11, rel(vid, cd_alloca), rel(vid, c0), rel(vid, c1)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, cd_g1), rel(vid, cf10), 0, 0],
        );

        // traceRay(AS, flags=0, mask=0xFF, rayContrib=0, mult=1, miss=0, origin=(ox, 2.0, 0.0), tmin=0.001, dir=(0,0,1), tmax=100, payload=p_bc)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_tr),
                rel(vid, c_op_tr),
                rel(vid, h_as),
                rel(vid, c0),
                rel(vid, c255),
                rel(vid, c0),
                rel(vid, c1),
                rel(vid, c0),
                rel(vid, ox),
                rel(vid, cf2),
                rel(vid, cf0),
                rel(vid, cf0001),
                rel(vid, cf0),
                rel(vid, cf0),
                rel(vid, cf1),
                rel(vid, cf100),
                rel(vid, p_bc),
            ],
        );
        // callShader(0, cd_alloca)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_cs),
                rel(vid, c_op_cs),
                rel(vid, c0),
                rel(vid, cd_alloca),
            ],
        );

        // Load Payload fields (0,1,2,3,4) and CallData fields (2,3,4)
        let pg0 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_alloca), rel(vid, c0), rel(vid, c0)],
        );
        vid += 1;
        let pf0 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, pg0), 1, 0, 0]);
        vid += 1;
        let pg1 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_alloca), rel(vid, c0), rel(vid, c1)],
        );
        vid += 1;
        let pf1 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, pg1), 1, 0, 0]);
        vid += 1;
        let pg2 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_alloca), rel(vid, c0), rel(vid, c2)],
        );
        vid += 1;
        let pf2 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, pg2), 1, 0, 0]);
        vid += 1;
        let pg3 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_alloca), rel(vid, c0), rel(vid, c3)],
        );
        vid += 1;
        let pi3 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, pg3), 2, 0, 0]);
        vid += 1;
        let pg4 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_alloca), rel(vid, c0), rel(vid, c4)],
        );
        vid += 1;
        let pf4 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, pg4), 1, 0, 0]);
        vid += 1;

        let cg2 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 11, rel(vid, cd_alloca), rel(vid, c0), rel(vid, c2)],
        );
        vid += 1;
        let cf_2 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, cg2), 1, 0, 0]);
        vid += 1;
        let cg3 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 11, rel(vid, cd_alloca), rel(vid, c0), rel(vid, c3)],
        );
        vid += 1;
        let cf_3 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, cg3), 1, 0, 0]);
        vid += 1;
        let cg4 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 11, rel(vid, cd_alloca), rel(vid, c0), rel(vid, c4)],
        );
        vid += 1;
        let ci_4 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, cg4), 2, 0, 0]);
        vid += 1;

        // Bitcast floats to i32 (op = 11)
        let pf0_i = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(vid, pf0), 2, 11]);
        vid += 1;
        let pf1_i = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(vid, pf1), 2, 11]);
        vid += 1;
        let pf2_i = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(vid, pf2), 2, 11]);
        vid += 1;
        let pf4_i = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(vid, pf4), 2, 11]);
        vid += 1;
        let cf2_i = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(vid, cf_2), 2, 11]);
        vid += 1;
        let cf3_i = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(vid, cf_3), 2, 11]);
        vid += 1;

        // byte_off0 = lx * 32, byte_off1 = byte_off0 + 16
        let off0 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, lx), rel(vid, c32), 2]);
        vid += 1;
        let off1 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, off0), rel(vid, c16), 0]);
        vid += 1;

        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_rbs),
                rel(vid, c_op_rbs),
                rel(vid, h_uav),
                rel(vid, off0),
                rel(vid, c0),
                rel(vid, pf0_i),
                rel(vid, pf1_i),
                rel(vid, pf2_i),
                rel(vid, pi3),
                rel(vid, ci8_15),
                rel(vid, c4),
            ],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_rbs),
                rel(vid, c_op_rbs),
                rel(vid, h_uav),
                rel(vid, off1),
                rel(vid, c0),
                rel(vid, pf4_i),
                rel(vid, cf2_i),
                rel(vid, cf3_i),
                rel(vid, ci_4),
                rel(vid, ci8_15),
                rel(vid, c4),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // ------------------------------------------------------------------
    // Function 1: E459Intersection (analytical unit sphere at origin)
    // ------------------------------------------------------------------
    {
        let mut vid = base_vid;
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[5]);

        // bb0: read objectRayOrigin & objectRayDirection, compute b, c, disc
        let ox = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_oro), rel(vid, c_op_oro), rel(vid, ci8_0)],
        );
        vid += 1;
        let oy = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_oro), rel(vid, c_op_oro), rel(vid, ci8_1)],
        );
        vid += 1;
        let oz = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_oro), rel(vid, c_op_oro), rel(vid, ci8_2)],
        );
        vid += 1;
        let dx = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_ord), rel(vid, c_op_ord), rel(vid, ci8_0)],
        );
        vid += 1;
        let dy = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_ord), rel(vid, c_op_ord), rel(vid, ci8_1)],
        );
        vid += 1;
        let dz = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_ord), rel(vid, c_op_ord), rel(vid, ci8_2)],
        );
        vid += 1;

        let bx = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, ox), rel(vid, dx), 2]);
        vid += 1;
        let by = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, oy), rel(vid, dy), 2]);
        vid += 1;
        let bz = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, oz), rel(vid, dz), 2]);
        vid += 1;
        let b0 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, bx), rel(vid, by), 0]);
        vid += 1;
        let b = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, b0), rel(vid, bz), 0]);
        vid += 1;

        let ox2 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, ox), rel(vid, ox), 2]);
        vid += 1;
        let oy2 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, oy), rel(vid, oy), 2]);
        vid += 1;
        let oz2 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, oz), rel(vid, oz), 2]);
        vid += 1;
        let c_a = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, ox2), rel(vid, oy2), 0]);
        vid += 1;
        let c_b = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, c_a), rel(vid, oz2), 0]);
        vid += 1;
        let c_r = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, c_b), rel(vid, cf1), 1]);
        vid += 1;

        let bb = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, b), rel(vid, b), 2]);
        vid += 1;
        let disc = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, bb), rel(vid, c_r), 1]);
        vid += 1;

        // Exercise rayTMin, rayTCurrent, objectToWorld, worldToObject inside Intersection too.
        let _tmin = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_tmin), rel(vid, c_op_tmin)],
        );
        vid += 1;
        let _tcur = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_tcur), rel(vid, c_op_tcur)],
        );
        vid += 1;
        let _o2w = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_o2w),
                rel(vid, c_op_o2w),
                rel(vid, c0),
                rel(vid, c3),
            ],
        );
        vid += 1;
        let _w2o = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_w2o),
                rel(vid, c_op_w2o),
                rel(vid, c0),
                rel(vid, c3),
            ],
        );
        vid += 1;

        let a_alloca = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[10, 2, c1 as u64, 0]);
        vid += 1;
        // fcmp oge (pred=3) disc, 0.0 -> bb1 (hit) else bb4 (miss return)
        let hit_cond = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(vid, disc), rel(vid, cf0), 3]);
        vid += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 4, rel(vid, hit_cond)]);

        // bb1: compute t = -b - sqrt(disc), fill Attr, branch on ox > 0.5
        let sq = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_sqrt), rel(vid, c_op_sqrt), rel(vid, disc)],
        );
        vid += 1;
        let neg_b = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, cf0), rel(vid, b), 1]);
        vid += 1;
        let t_hit = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, neg_b), rel(vid, sq), 1]);
        vid += 1;

        let ag0 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 9, rel(vid, a_alloca), rel(vid, c0), rel(vid, c0)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, ag0), rel(vid, ox), 0, 0],
        );
        let ag1 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 9, rel(vid, a_alloca), rel(vid, c0), rel(vid, c1)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, ag1), rel(vid, oz), 0, 0],
        );

        let a_i8 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(vid, a_alloca), 5, 11]);
        vid += 1;
        let a_bc = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(vid, a_i8), 10, 11]);
        vid += 1;

        // fcmp ogt (pred=2) ox, 0.5 -> hitKind=0 (AnyHit ignores) else hitKind=1 (AnyHit accepts)
        let ign_cond = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(vid, ox), rel(vid, cf05), 2]);
        vid += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[2, 3, rel(vid, ign_cond)]);

        // bb2: report hitKind=0 with attr.i2=0 -> AnyHit ignores
        let ag2_0 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 9, rel(vid, a_alloca), rel(vid, c0), rel(vid, c2)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, ag2_0), rel(vid, c0), 0, 0],
        );
        let _rh0 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_rh),
                rel(vid, c_op_rh),
                rel(vid, t_hit),
                rel(vid, c0),
                rel(vid, a_bc),
            ],
        );
        vid += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);

        // bb3: report hitKind=1 with attr.i2=10 -> AnyHit accepts
        let ag2_1 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 9, rel(vid, a_alloca), rel(vid, c0), rel(vid, c2)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, ag2_1), rel(vid, c10), 0, 0],
        );
        let _rh1 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_rh),
                rel(vid, c_op_rh),
                rel(vid, t_hit),
                rel(vid, c1),
                rel(vid, a_bc),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);

        // bb4: miss (disc < 0.0)
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);

        w.end_subblock(4, fb);
    }

    // ------------------------------------------------------------------
    // Function 2: E459AnyHit(payload, attr)
    // ------------------------------------------------------------------
    {
        let mut vid = base_vid;
        let p_arg = vid;
        vid += 1;
        let _a_arg = vid;
        vid += 1;
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[3]);

        // bb0
        let hk = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_hk), rel(vid, c_op_hk)],
        );
        vid += 1;
        let pg3 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_arg), rel(vid, c0), rel(vid, c3)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, pg3), rel(vid, hk), 0, 0],
        );
        // icmp eq (pred=32) hk, 0
        let is_ign = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(vid, hk), rel(vid, c0), 32]);
        vid += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(vid, is_ign)]);

        // bb1: ignoreHit
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_ih), rel(vid, c_op_ih)],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);

        // bb2: acceptHitAndEndSearch
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_ah), rel(vid, c_op_ah)],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);

        w.end_subblock(4, fb);
    }

    // ------------------------------------------------------------------
    // Function 3: E459ClosestHit(payload, attr)
    // ------------------------------------------------------------------
    {
        let mut vid = base_vid;
        let p_arg = vid;
        vid += 1;
        let a_arg = vid;
        vid += 1;
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

        let hk = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_hk), rel(vid, c_op_hk)],
        );
        vid += 1;
        let tcur = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_tcur), rel(vid, c_op_tcur)],
        );
        vid += 1;
        let o2w_03 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_o2w),
                rel(vid, c_op_o2w),
                rel(vid, c0),
                rel(vid, c3),
            ],
        );
        vid += 1;
        let w2o_03 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(vid, fn_w2o),
                rel(vid, c_op_w2o),
                rel(vid, c0),
                rel(vid, c3),
            ],
        );
        vid += 1;

        let ag0 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 9, rel(vid, a_arg), rel(vid, c0), rel(vid, c0)],
        );
        vid += 1;
        let af0 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, ag0), 1, 0, 0]);
        vid += 1;
        let ag2 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 9, rel(vid, a_arg), rel(vid, c0), rel(vid, c2)],
        );
        vid += 1;
        let ai2 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, ag2), 2, 0, 0]);
        vid += 1;
        let tag = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, hk), rel(vid, ai2), 0]);
        vid += 1;

        let pg0 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_arg), rel(vid, c0), rel(vid, c0)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, pg0), rel(vid, o2w_03), 0, 0],
        );
        let pg1 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_arg), rel(vid, c0), rel(vid, c1)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, pg1), rel(vid, w2o_03), 0, 0],
        );
        let pg2 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_arg), rel(vid, c0), rel(vid, c2)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, pg2), rel(vid, af0), 0, 0],
        );
        let pg3 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_arg), rel(vid, c0), rel(vid, c3)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, pg3), rel(vid, tag), 0, 0],
        );
        let pg4 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_arg), rel(vid, c0), rel(vid, c4)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, pg4), rel(vid, tcur), 0, 0],
        );

        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // ------------------------------------------------------------------
    // Function 4: E459Miss(payload)
    // ------------------------------------------------------------------
    {
        let mut vid = base_vid;
        let p_arg = vid;
        vid += 1;
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

        let tmin = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(vid, fn_tmin), rel(vid, c_op_tmin)],
        );
        vid += 1;
        let pg0 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_arg), rel(vid, c0), rel(vid, c0)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, pg0), rel(vid, cf_m99), 0, 0],
        );
        let pg1 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_arg), rel(vid, c0), rel(vid, c1)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, pg1), rel(vid, cf_m88), 0, 0],
        );
        let pg2 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_arg), rel(vid, c0), rel(vid, c2)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, pg2), rel(vid, cf0), 0, 0],
        );
        let pg3 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_arg), rel(vid, c0), rel(vid, c3)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, pg3), rel(vid, c777), 0, 0],
        );
        let pg4 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 7, rel(vid, p_arg), rel(vid, c0), rel(vid, c4)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, pg4), rel(vid, tmin), 0, 0],
        );

        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // ------------------------------------------------------------------
    // Function 5: E459Callable(callData)
    // ------------------------------------------------------------------
    {
        let mut vid = base_vid;
        let cd_arg = vid;
        vid += 1;
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

        let cg0 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 11, rel(vid, cd_arg), rel(vid, c0), rel(vid, c0)],
        );
        vid += 1;
        let cf_0 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, cg0), 1, 0, 0]);
        vid += 1;
        let cg1 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 11, rel(vid, cd_arg), rel(vid, c0), rel(vid, c1)],
        );
        vid += 1;
        let cf_1 = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(vid, cg1), 1, 0, 0]);
        vid += 1;
        let sum = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(vid, cf_0), rel(vid, cf_1), 0],
        );
        vid += 1;
        let mul = vid;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(vid, cf_0), rel(vid, cf3), 2]);
        vid += 1;
        let cg2 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 11, rel(vid, cd_arg), rel(vid, c0), rel(vid, c2)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, cg2), rel(vid, sum), 0, 0],
        );
        let cg3 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 11, rel(vid, cd_arg), rel(vid, c0), rel(vid, c3)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, cg3), rel(vid, mul), 0, 0],
        );
        let cg4 = vid;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 11, rel(vid, cd_arg), rel(vid, c0), rel(vid, c4)],
        );
        vid += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(vid, cg4), rel(vid, c42), 0, 0],
        );

        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    w.end_subblock(2, mb);
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 5, &w.finish());
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn entry459_dxil_lib_6_5_dxr6_procedural_sphere_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("dxil_dxr6") else {
        return;
    };
    if !env.supports_rt_pipeline {
        eprintln!("[entry459::dxil_dxr6] SKIP: adapter lacks VK_KHR_ray_tracing_pipeline");
        return;
    }

    let dxbc = build_dxr6_sphere_lib_6_5();
    let no_local: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    let compile_ep = |name: &str| {
        let (out, _) = compile_dxil_library_entry_to_spirv(
            &dxbc,
            name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (env.info.vendor_id, env.info.device_id, 1),
            None,
        )
        .unwrap_or_else(|e| panic!("compile_dxil_library_entry_to_spirv({name}) failed: {e}"));
        validate_spirv(&out.spirv.words)
            .unwrap_or_else(|e| panic!("DXIL {name} SPIR-V invalid: {e}"));
        out
    };

    let rg = compile_ep("E459RayGen");
    let is_sh = compile_ep("E459Intersection");
    let ah = compile_ep("E459AnyHit");
    let ch = compile_ep("E459ClosestHit");
    let ms = compile_ep("E459Miss");
    let cb = compile_ep("E459Callable");

    let rt_spec = D3d12ExecRtPsoSpec {
        id: 4590,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "E459RayGen".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg.spirv.words.clone(),
                bindings: convert_bindings(&rg.bindings),
            },
            D3d12ExecRtShaderSpec {
                export_name: "E459Intersection".to_owned(),
                stage: D3d12ExecRtShaderStage::Intersection,
                spirv: is_sh.spirv.words.clone(),
                bindings: convert_bindings(&is_sh.bindings),
            },
            D3d12ExecRtShaderSpec {
                export_name: "E459AnyHit".to_owned(),
                stage: D3d12ExecRtShaderStage::AnyHit,
                spirv: ah.spirv.words.clone(),
                bindings: convert_bindings(&ah.bindings),
            },
            D3d12ExecRtShaderSpec {
                export_name: "E459ClosestHit".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch.spirv.words.clone(),
                bindings: convert_bindings(&ch.bindings),
            },
            D3d12ExecRtShaderSpec {
                export_name: "E459Miss".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: ms.spirv.words.clone(),
                bindings: convert_bindings(&ms.bindings),
            },
            D3d12ExecRtShaderSpec {
                export_name: "E459Callable".to_owned(),
                stage: D3d12ExecRtShaderStage::Callable,
                spirv: cb.spirv.words.clone(),
                bindings: convert_bindings(&cb.bindings),
            },
        ],
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "SphereProcHG".to_owned(),
            group_type: 1, // Procedural AABB
            closest_hit_export: Some("E459ClosestHit".to_owned()),
            any_hit_export: Some("E459AnyHit".to_owned()),
            intersection_export: Some("E459Intersection".to_owned()),
        }],
        max_recursion_depth: 2,
    };

    let handles = env
        .exec
        .ensure_rt_pso(&rt_spec)
        .expect("ensure DXR6 RT PSO");
    let align = SbtAlignment::from_adapter_props(
        env.info.rt_shader_group_handle_size,
        env.info.rt_shader_group_handle_alignment,
        env.info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["E459RayGen"]),
        &[SbtRecord::handle_only(&handles["E459Miss"])],
        &[SbtRecord::handle_only(&handles["SphereProcHG"])],
        &[SbtRecord::handle_only(&handles["E459Callable"])],
    )
    .expect("pack DXR6 SBT");

    // Unit sphere AABB in object space: [-1, -1, -1] to [1, 1, 1].
    let aabb_geom = vec![D3d12ExecRtGeomSpec::Aabbs(D3d12ExecRtAabbGeomSpec {
        aabb_res_id: 1,
        aabb_offset: 0,
        aabb_count: 1,
        aabb_stride: 24,
        opaque: false, // Force AnyHit invocation!
    })];
    let blas_info = env
        .exec
        .query_rt_as_prebuild_info_geoms(false, &aabb_geom, 0)
        .expect("AABB BLAS prebuild");
    let tlas_info = env
        .exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild");

    let mut aabb_bytes = Vec::with_capacity(24);
    for v in [-1.0f32, -1.0, -1.0, 1.0, 1.0, 1.0] {
        aabb_bytes.extend_from_slice(&v.to_le_bytes());
    }

    // Non-identity translation (1.0, 2.0, 5.0) so ObjectToWorld and WorldToObject differ clearly.
    let mut inst_bytes = [0u8; 64];
    for (i, val) in [
        1.0f32, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 5.0,
    ]
    .iter()
    .enumerate()
    {
        inst_bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    inst_bytes[48..52].copy_from_slice(&(0xFFu32 << 24).to_le_bytes());

    let out_bytes = 4u64 * 32;
    let resources = vec![
        buf_spec(1, 256, true, false), // AABB
        buf_spec(
            2,
            blas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(
            3,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        buf_spec(
            4,
            blas_info
                .scratch_data_size_bytes
                .max(tlas_info.scratch_data_size_bytes)
                .max(65536),
            false,
            false,
        ),
        buf_spec(5, 256, true, false), // Instance
        buf_spec(6, sbt_bytes.len().max(256) as u64, true, false),
        buf_spec(7, out_bytes, true, true),
    ];
    let uploads = [
        (1u64, aabb_bytes.as_slice()),
        (5u64, inst_bytes.as_slice()),
        (6u64, sbt_bytes.as_slice()),
        (7u64, &vec![0u8; out_bytes as usize]),
    ];

    let as_b = find_binding(&rg.bindings, DxbcBindingKind::AccelerationStructure, 0);
    let uav_b = find_binding(&rg.bindings, DxbcBindingKind::StructuredUav, 0);
    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 2,
            dst_offset: 0,
            scratch_res_id: 4,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelGeometries(aabb_geom),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 3,
            dst_offset: 0,
            scratch_res_id: 4,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: 5,
                instance_buf_offset: 0,
                instance_count: 1,
                instance_blas_targets: vec![(2, 0)],
            },
        },
        D3d12ExecCommand::TraceRays {
            pso_id: 4590,
            bindings: vec![
                as_slot(as_b, 3, SHADER_STAGE_ALL_RT_KHR),
                uav_buf_slot(uav_b, 7, out_bytes, SHADER_STAGE_ALL_RT_KHR),
            ],
            raygen: sbt_layout.raygen.to_dispatch_region(6),
            miss: sbt_layout.miss.to_dispatch_region(6),
            hit_group: sbt_layout.hit_group.to_dispatch_region(6),
            callable: sbt_layout.callable.to_dispatch_region(6),
            width: 4,
            height: 1,
            depth: 1,
        },
    ];

    let res = env
        .exec
        .execute_batch(
            &resources,
            &uploads,
            &[(7, out_bytes as usize)],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("execute DXR6 procedural sphere batch");
    let raw = read_u32_vec(rb_bytes(&res, 7));

    for x in 0..4usize {
        let base = x * 8;
        let f0 = f32::from_bits(raw[base]);
        let f1 = f32::from_bits(raw[base + 1]);
        let f2 = f32::from_bits(raw[base + 2]);
        let i3 = raw[base + 3] as i32;
        let f4 = f32::from_bits(raw[base + 4]);
        let cb_sum = f32::from_bits(raw[base + 5]);
        let cb_mul = f32::from_bits(raw[base + 6]);
        let cb_i4 = raw[base + 7] as i32;

        // Callable runs for every ray!
        let xf = x as f32;
        assert_close(&format!("ray{x}.cb_sum"), cb_sum, xf + 10.0, 1e-5);
        assert_close(&format!("ray{x}.cb_mul"), cb_mul, xf * 3.0, 1e-5);
        assert_eq!(cb_i4, 42, "ray{x} callable i4");

        if x <= 1 {
            // Accepted hit on unit sphere translated to (1, 2, 5).
            let ox = xf * 0.8 + 0.2 - 1.0; // -0.8, 0.0
            let exp_t = 5.0 - (1.0f32 - ox * ox).sqrt(); // 4.4, 4.0
            assert_close(&format!("ray{x}.o2w_03"), f0, 1.0, 1e-5);
            assert_close(&format!("ray{x}.w2o_03"), f1, -1.0, 1e-5);
            assert_close(&format!("ray{x}.attr_f0"), f2, ox, 1e-5);
            assert_eq!(i3, 11, "ray{x} expected hitKind(1)+attr.i2(10)=11");
            assert_close(&format!("ray{x}.t"), f4, exp_t, 1e-4);
        } else {
            // x=2: inside sphere but AnyHit called ignoreHit() -> Miss!
            // x=3: outside AABB -> Miss!
            assert_close(&format!("ray{x}.miss_f0"), f0, -99.0, 0.0);
            assert_close(&format!("ray{x}.miss_f1"), f1, -88.0, 0.0);
            assert_close(&format!("ray{x}.miss_f2"), f2, 0.0, 0.0);
            assert_eq!(i3, 777, "ray{x} expected Miss sentinel 777");
            assert_close(&format!("ray{x}.tmin"), f4, 0.001, 1e-6);
        }
    }

    eprintln!(
        "[entry459::dxil_dxr6] PASS adapter={} (all 6 DXR stages verified live)",
        env.info.device_name
    );
}

// ---------------------------------------------------------------------------
// Test 3: clip/discard, [earlydepthstencil], SV_IsFrontFace, SV_SampleIndex,
//         and SV_PrimitiveID (PS, GS, MS)
// ---------------------------------------------------------------------------

#[test]
fn entry459_clip_discard_earlydepthstencil_sysvals_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("clip_sysvals") else {
        return;
    };

    let fs_vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    return float4(p, 0.5, 1.0);
}
"#;
    let (fs_vs_spv, _) = compile_hlsl_stage("e459_c_fsvs", fs_vs_hlsl, "main", "vs_5_0", 0);

    // Part A: clip(scalar), clip(vec4), discard on 16x16 RGBA8 target.
    let clip_ps_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    float2 uv = pos.xy / 16.0;
    clip(uv.x - 0.5);
    clip(float4(uv.y - 0.25, 1.0, 1.0, 1.0));
    if (pos.x >= 12.0 && pos.y >= 12.0) {
        discard;
    }
    return float4(1.0, 0.5, 0.0, 1.0);
}
"#;
    let (clip_ps_spv, _) = compile_hlsl_stage("e459_clip_ps", clip_ps_hlsl, "main", "ps_6_6", 0);

    // Part B: [earlydepthstencil] UAV skip proof on 16x8 target with D32_FLOAT.
    let depth_fill_ps_hlsl = r#"
struct PSOut {
    float4 c : SV_Target0;
    float d : SV_Depth;
};
PSOut main(float4 pos : SV_Position) {
    PSOut o;
    o.c = float4(0.0, 0.0, 0.0, 1.0);
    o.d = (pos.x < 8.0) ? 0.25 : 0.75;
    return o;
}
"#;
    let early_ps_hlsl = r#"
RWStructuredBuffer<uint> OutFlags : register(u0);
[earlydepthstencil]
float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint x = (uint)pos.x;
    uint y = (uint)pos.y;
    if (x < 16u && y < 8u) {
        OutFlags[y * 16u + x] = 1u;
    }
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;
    let (df_ps_spv, _) = compile_hlsl_stage("e459_df_ps", depth_fill_ps_hlsl, "main", "ps_6_6", 0);
    let (early_ps_spv, early_ps_b) = compile_hlsl_stage(
        "e459_early_ps",
        early_ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    // Part C: SV_IsFrontFace on side-by-side CW (left) and CCW (right) triangles.
    let ff_vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2(0.0, 0.0);
    // Triangle 0 (left half, CW): (-0.9, -0.9), (-0.9, 0.9), (-0.1, -0.9)
    // Triangle 1 (right half, CCW): (0.1, -0.9), (0.9, -0.9), (0.1, 0.9)
    if (vid == 0u) p = float2(-0.9, -0.9);
    else if (vid == 1u) p = float2(-0.9, 0.9);
    else if (vid == 2u) p = float2(-0.1, -0.9);
    else if (vid == 3u) p = float2(0.1, -0.9);
    else if (vid == 4u) p = float2(0.9, -0.9);
    else p = float2(0.1, 0.9);
    return float4(p, 0.5, 1.0);
}
"#;
    let ff_ps_hlsl = r#"
float4 main(float4 pos : SV_Position, bool isFront : SV_IsFrontFace) : SV_Target0 {
    return isFront ? float4(1.0, 0.0, 0.0, 1.0) : float4(0.0, 0.0, 1.0, 1.0);
}
"#;
    let (ff_vs_spv, _) = compile_hlsl_stage("e459_ff_vs", ff_vs_hlsl, "main", "vs_5_0", 0);
    let (ff_ps_spv, _) = compile_hlsl_stage("e459_ff_ps", ff_ps_hlsl, "main", "ps_6_6", 0);

    // Part D: SV_SampleIndex on 4x MSAA target.
    let samp_ps_hlsl = r#"
RWStructuredBuffer<uint> OutMask : register(u0);
float4 main(float4 pos : SV_Position, uint sampleIdx : SV_SampleIndex) : SV_Target0 {
    InterlockedOr(OutMask[0], 1u << sampleIdx);
    if (sampleIdx == 0u) return float4(1.0, 0.0, 0.0, 1.0);
    if (sampleIdx == 1u) return float4(0.0, 1.0, 0.0, 1.0);
    if (sampleIdx == 2u) return float4(0.0, 0.0, 1.0, 1.0);
    return float4(1.0, 1.0, 0.0, 1.0);
}
"#;
    let (samp_ps_spv, samp_ps_b) = compile_hlsl_stage(
        "e459_samp_ps",
        samp_ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    // Part E: SV_PrimitiveID across PS, GS, and MS.
    let pid4_vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    uint tri = vid / 3u;
    uint c = vid % 3u;
    float x0 = -1.0 + float(tri) * 0.5;
    float x1 = x0 + 0.5;
    float2 p = (c == 0u) ? float2(x0, -1.0) : ((c == 1u) ? float2(x1, -1.0) : float2(x0, 3.0));
    return float4(p, 0.5, 1.0);
}
"#;
    let pid_ps_hlsl = r#"
float4 main(float4 pos : SV_Position, uint pid : SV_PrimitiveID) : SV_Target0 {
    return float4(float(pid) / 255.0, 0.0, 0.0, 1.0);
}
"#;
    let pid2_vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    uint tri = vid / 3u;
    uint c = vid % 3u;
    float x0 = -1.0 + float(tri) * 1.0;
    float x1 = x0 + 1.0;
    float2 p = (c == 0u) ? float2(x0, -1.0) : ((c == 1u) ? float2(x1, -1.0) : float2(x0, 3.0));
    return float4(p, 0.5, 1.0);
}
"#;
    let pid_gs_hlsl = r#"
struct GSIn {
    float4 pos : SV_Position;
};
struct GSOut {
    float4 pos : SV_Position;
    uint pid : SV_PrimitiveID;
};
[maxvertexcount(3)]
void main(triangle GSIn input[3], uint inPid : SV_PrimitiveID, inout TriangleStream<GSOut> stream) {
    for (int i = 0; i < 3; i++) {
        GSOut o;
        o.pos = input[i].pos;
        o.pid = inPid * 3u + 10u;
        stream.Append(o);
    }
    stream.RestartStrip();
}
"#;
    let pid_ms_hlsl = r#"
struct VertOut {
    float4 pos : SV_Position;
};
struct PrimOut {
    uint pid : SV_PrimitiveID;
};
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(
    out vertices VertOut verts[6],
    out indices uint3 tris[2],
    out primitives PrimOut prims[2])
{
    SetMeshOutputCounts(6, 2);
    verts[0].pos = float4(-1.0, -1.0, 0.5, 1.0);
    verts[1].pos = float4( 0.0, -1.0, 0.5, 1.0);
    verts[2].pos = float4(-1.0,  3.0, 0.5, 1.0);
    verts[3].pos = float4( 0.0, -1.0, 0.5, 1.0);
    verts[4].pos = float4( 1.0, -1.0, 0.5, 1.0);
    verts[5].pos = float4( 0.0,  3.0, 0.5, 1.0);
    tris[0] = uint3(0, 1, 2);
    tris[1] = uint3(3, 4, 5);
    prims[0].pid = 40u;
    prims[1].pid = 41u;
}
"#;

    let (pid4_vs_spv, _) = compile_hlsl_stage("e459_p4_vs", pid4_vs_hlsl, "main", "vs_5_0", 0);
    let (pid_ps_spv, _) = compile_hlsl_stage("e459_pid_ps", pid_ps_hlsl, "main", "ps_6_6", 0);
    let (pid2_vs_spv, _) = compile_hlsl_stage("e459_p2_vs", pid2_vs_hlsl, "main", "vs_5_0", 0);
    let (pid_gs_spv, _) = compile_hlsl_stage("e459_pid_gs", pid_gs_hlsl, "main", "gs_5_0", 0);

    let pitch16 = aligned_pitch(16, 4);
    let rb16x16 = u64::from(pitch16) * 16;
    let pitch8 = aligned_pitch(8, 4);
    let rb8x8 = u64::from(pitch8) * 8;
    let flags_bytes = 128u64 * 4;

    const CLIP_RT: u64 = 1;
    const CLIP_RB: u64 = 2;
    const EARLY_RT: u64 = 3;
    const EARLY_DSV: u64 = 4;
    const EARLY_UAV: u64 = 5;
    const FF_RT_A: u64 = 6;
    const FF_RB_A: u64 = 7;
    const FF_RT_B: u64 = 8;
    const FF_RB_B: u64 = 9;
    const MSAA_RT: u64 = 10;
    const MSAA_RES: u64 = 11;
    const MSAA_RB: u64 = 12;
    const MSAA_UAV: u64 = 13;
    const PID_PS_RT: u64 = 14;
    const PID_PS_RB: u64 = 15;
    const PID_GS_RT: u64 = 16;
    const PID_GS_RB: u64 = 17;
    const PID_MS_RT: u64 = 18;
    const PID_MS_RB: u64 = 19;

    let mut resources = vec![
        tex_2d(CLIP_RT, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(CLIP_RB, rb16x16, false, true),
        tex_2d(EARLY_RT, 16, 8, DXGI_FORMAT_R8G8B8A8_UNORM),
        tex_2d_dsv(EARLY_DSV, 16, 8, DXGI_FORMAT_D32_FLOAT),
        buf_spec(EARLY_UAV, flags_bytes, true, true),
        tex_2d(FF_RT_A, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(FF_RB_A, rb16x16, false, true),
        tex_2d(FF_RT_B, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(FF_RB_B, rb16x16, false, true),
        tex_2d(PID_PS_RT, 16, 8, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(PID_PS_RB, u64::from(pitch16) * 8, false, true),
        tex_2d(PID_GS_RT, 16, 8, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(PID_GS_RB, u64::from(pitch16) * 8, false, true),
    ];

    let mut df_pso = base_gfx_pso(
        2,
        fs_vs_spv.clone(),
        df_ps_spv,
        Vec::new(),
        vec![DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D32_FLOAT,
    );
    df_pso.depth_enable = true;
    df_pso.depth_write = true;
    df_pso.depth_func = D3D12_CMP_ALWAYS;

    let mut early_pso = base_gfx_pso(
        3,
        fs_vs_spv.clone(),
        early_ps_spv,
        convert_bindings(&early_ps_b),
        vec![DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D32_FLOAT,
    );
    early_pso.depth_enable = true;
    early_pso.depth_write = false;
    early_pso.depth_func = D3D12_CMP_LESS;

    let ff_pso_a = base_gfx_pso(
        4,
        ff_vs_spv.clone(),
        ff_ps_spv.clone(),
        Vec::new(),
        vec![DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );
    let mut ff_pso_b = base_gfx_pso(
        5,
        ff_vs_spv,
        ff_ps_spv,
        Vec::new(),
        vec![DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );
    ff_pso_b.front_ccw = true;

    let mut gs_pso = base_gfx_pso(
        8,
        pid2_vs_spv,
        pid_ps_spv.clone(),
        Vec::new(),
        vec![DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );
    gs_pso.gs_spirv = Some(pid_gs_spv);

    let mut gfx_psos = vec![
        base_gfx_pso(
            1,
            fs_vs_spv.clone(),
            clip_ps_spv,
            Vec::new(),
            vec![DXGI_FORMAT_R8G8B8A8_UNORM],
            0,
        ),
        df_pso,
        early_pso,
        ff_pso_a,
        ff_pso_b,
        base_gfx_pso(
            7,
            pid4_vs_spv,
            pid_ps_spv.clone(),
            Vec::new(),
            vec![DXGI_FORMAT_R8G8B8A8_UNORM],
            0,
        ),
        gs_pso,
    ];

    let mut cmds = vec![
        // Part A: clip + discard
        D3d12ExecCommand::ClearRtv {
            resource_id: CLIP_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 16.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(CLIP_RT)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 1,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: CLIP_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: CLIP_RB,
            dst_offset: 0,
            row_pitch: pitch16,
            width: 16,
            height: 16,
            src_tex_id: CLIP_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Part B: [earlydepthstencil]
        D3d12ExecCommand::ClearDsv {
            resource_id: EARLY_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 8.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 8]]),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(EARLY_RT)],
            dsv: Some(rt_full(EARLY_DSV)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 2,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 3,
            bindings: vec![uav_buf_slot(
                find_binding(&early_ps_b, DxbcBindingKind::StructuredUav, 0),
                EARLY_UAV,
                flags_bytes,
                SHADER_STAGE_FRAGMENT_BIT,
            )],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Part C: SV_IsFrontFace (front_ccw = false vs true)
        D3d12ExecCommand::ClearRtv {
            resource_id: FF_RT_A,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 16.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(FF_RT_A)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 4,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: FF_RT_A,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: FF_RB_A,
            dst_offset: 0,
            row_pitch: pitch16,
            width: 16,
            height: 16,
            src_tex_id: FF_RT_A,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: FF_RT_B,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(FF_RT_B)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 5,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: FF_RT_B,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: FF_RB_B,
            dst_offset: 0,
            row_pitch: pitch16,
            width: 16,
            height: 16,
            src_tex_id: FF_RT_B,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Part E: SV_PrimitiveID (PS, GS)
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 8.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 8]]),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(PID_PS_RT)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 7,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: PID_PS_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: PID_PS_RB,
            dst_offset: 0,
            row_pitch: pitch16,
            width: 16,
            height: 8,
            src_tex_id: PID_PS_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(PID_GS_RT)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 8,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: PID_GS_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: PID_GS_RB,
            dst_offset: 0,
            row_pitch: pitch16,
            width: 16,
            height: 8,
            src_tex_id: PID_GS_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let mut uploads: Vec<(u64, Vec<u8>)> = vec![(EARLY_UAV, vec![0u8; flags_bytes as usize])];
    let mut readbacks: Vec<(u64, usize)> = vec![
        (CLIP_RB, rb16x16 as usize),
        (EARLY_UAV, flags_bytes as usize),
        (FF_RB_A, rb16x16 as usize),
        (FF_RB_B, rb16x16 as usize),
        (PID_PS_RB, (u64::from(pitch16) * 8) as usize),
        (PID_GS_RB, (u64::from(pitch16) * 8) as usize),
    ];

    if env.supports_sample_rate_shading {
        let mut msaa_pso = base_gfx_pso(
            6,
            fs_vs_spv,
            samp_ps_spv,
            convert_bindings(&samp_ps_b),
            vec![DXGI_FORMAT_R8G8B8A8_UNORM],
            0,
        );
        msaa_pso.sample_count = 4;
        gfx_psos.push(msaa_pso);
        let ext = D3d12ExecGraphicsPsoExt::default().with_sample_shading(true, 1.0);
        env.exec.set_graphics_pso_ext(6, ext);

        resources.extend([
            tex_2d_msaa(MSAA_RT, 8, 8, DXGI_FORMAT_R8G8B8A8_UNORM, 4),
            tex_2d(MSAA_RES, 8, 8, DXGI_FORMAT_R8G8B8A8_UNORM),
            buf_spec(MSAA_RB, rb8x8, false, true),
            buf_spec(MSAA_UAV, 256, true, true),
        ]);
        uploads.push((MSAA_UAV, vec![0u8; 256]));
        cmds.extend([
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 8.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 8]]),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(MSAA_RT)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 6,
                bindings: vec![uav_buf_slot(
                    find_binding(&samp_ps_b, DxbcBindingKind::StructuredUav, 0),
                    MSAA_UAV,
                    16,
                    SHADER_STAGE_FRAGMENT_BIT,
                )],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: MSAA_RT,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::ResolveSubresource {
                dst_id: MSAA_RES,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [0, 0],
                src_id: MSAA_RT,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, 0],
                extent: [8, 8],
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: MSAA_RES,
                before: D3D12_RESOURCE_STATE_COPY_DEST,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: MSAA_RB,
                dst_offset: 0,
                row_pitch: pitch8,
                width: 8,
                height: 8,
                src_tex_id: MSAA_RES,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
        readbacks.extend([(MSAA_RB, rb8x8 as usize), (MSAA_UAV, 256)]);
    }

    if env.supports_mesh {
        let (pid_ms_spv, _) = compile_hlsl_stage("e459_pid_ms", pid_ms_hlsl, "main", "ms_6_5", 0);
        let mut ms_pso = base_gfx_pso(
            9,
            Vec::new(),
            pid_ps_spv,
            Vec::new(),
            vec![DXGI_FORMAT_R8G8B8A8_UNORM],
            0,
        );
        ms_pso.ms_spirv = Some(pid_ms_spv);
        gfx_psos.push(ms_pso);
        resources.extend([
            tex_2d(PID_MS_RT, 16, 8, DXGI_FORMAT_R8G8B8A8_UNORM),
            buf_spec(PID_MS_RB, u64::from(pitch16) * 8, false, true),
        ]);
        cmds.extend([
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 8.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 8]]),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_full(PID_MS_RT)],
                dsv: None,
            },
            D3d12ExecCommand::DispatchMesh {
                pso_id: 9,
                bindings: Vec::new(),
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: PID_MS_RT,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: PID_MS_RB,
                dst_offset: 0,
                row_pitch: pitch16,
                width: 16,
                height: 8,
                src_tex_id: PID_MS_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
        readbacks.push((PID_MS_RB, (u64::from(pitch16) * 8) as usize));
    }

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, b)| (*id, b.as_slice())).collect();
    let res = env
        .exec
        .execute_batch(
            &resources,
            &upload_refs,
            &readbacks,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute clip/earlydepthstencil/sysvals batch");

    // Verify Part A: clip(scalar), clip(vec4), discard.
    let clip_px = read_tex_rgba8_row_pixels(rb_bytes(&res, CLIP_RB), 16, 16);
    for y in 0..16usize {
        for x in 0..16usize {
            let p = clip_px[y * 16 + x];
            let keep = x >= 8 && y >= 4 && !(x >= 12 && y >= 12);
            if keep {
                assert!(
                    p[0] > 240 && p[1] > 110 && p[2] < 15,
                    "clip keep ({x},{y}) got {p:?}"
                );
            } else {
                assert!(
                    p[0] < 15 && p[1] < 15 && p[2] > 240,
                    "clip drop ({x},{y}) got {p:?}"
                );
            }
        }
    }

    // Verify Part B: [earlydepthstencil] depth-rejected fragments skip UAV writes!
    let flags = read_u32_vec(rb_bytes(&res, EARLY_UAV));
    for y in 0..8usize {
        for x in 0..16usize {
            let got = flags[y * 16 + x];
            let exp = u32::from(x >= 8);
            assert_eq!(
                got, exp,
                "[earlydepthstencil] ({x},{y}) got={got} exp={exp}"
            );
        }
    }

    // Verify Part C: SV_IsFrontFace flips cleanly with front_ccw.
    let ff_a = read_tex_rgba8_row_pixels(rb_bytes(&res, FF_RB_A), 16, 16);
    let ff_b = read_tex_rgba8_row_pixels(rb_bytes(&res, FF_RB_B), 16, 16);
    // Left sample (2, 12) is CW triangle; right sample (10, 12) is CCW triangle.
    let la = ff_a[12 * 16 + 2];
    let ra = ff_a[12 * 16 + 10];
    let lb = ff_b[12 * 16 + 2];
    let rb = ff_b[12 * 16 + 10];
    assert!(
        la[0] != ra[0] || la[2] != ra[2],
        "SV_IsFrontFace must distinguish CW vs CCW: left={la:?} right={ra:?}"
    );
    assert_eq!(
        la[0] > 200,
        lb[2] > 200,
        "SV_IsFrontFace must invert with front_ccw (left): a={la:?} b={lb:?}"
    );
    assert_eq!(
        ra[0] > 200,
        rb[2] > 200,
        "SV_IsFrontFace must invert with front_ccw (right): a={ra:?} b={rb:?}"
    );

    // Verify Part D: SV_SampleIndex across all 4 MSAA samples.
    if env.supports_sample_rate_shading {
        let mask = read_u32_vec(rb_bytes(&res, MSAA_UAV))[0];
        assert_eq!(
            mask, 0xF,
            "SV_SampleIndex expected all 4 sample bits (0xF), got 0x{mask:x}"
        );
        let mp = read_tex_rgba8_row_pixels(rb_bytes(&res, MSAA_RB), 8, 8)[4 * 8 + 4];
        assert!(
            (115..=140).contains(&mp[0])
                && (115..=140).contains(&mp[1])
                && (50..=80).contains(&mp[2]),
            "SV_SampleIndex resolved average mismatch: {mp:?}"
        );
    }

    // Verify Part E: SV_PrimitiveID (PS, GS, MS).
    let pid_ps = read_tex_rgba8_row_pixels(rb_bytes(&res, PID_PS_RB), 16, 8);
    for (tri, sx) in [2usize, 6, 10, 14].iter().enumerate() {
        assert_eq!(
            pid_ps[4 * 16 + sx][0],
            tri as u8,
            "PS SV_PrimitiveID tri {tri}"
        );
    }
    let pid_gs = read_tex_rgba8_row_pixels(rb_bytes(&res, PID_GS_RB), 16, 8);
    assert_eq!(pid_gs[4 * 16 + 4][0], 10, "GS SV_PrimitiveID tri 0");
    assert_eq!(pid_gs[4 * 16 + 12][0], 13, "GS SV_PrimitiveID tri 1");
    if env.supports_mesh {
        let pid_ms = read_tex_rgba8_row_pixels(rb_bytes(&res, PID_MS_RB), 16, 8);
        assert_eq!(pid_ms[4 * 16 + 4][0], 40, "MS SV_PrimitiveID tri 0");
        assert_eq!(pid_ms[4 * 16 + 12][0], 41, "MS SV_PrimitiveID tri 1");
    }

    eprintln!(
        "[entry459::clip_sysvals] PASS adapter={} sampleRate={} mesh={}",
        env.info.device_name, env.supports_sample_rate_shading, env.supports_mesh
    );
}

// ---------------------------------------------------------------------------
// Test 4: 256-command single-batch stress test (placed + committed resources)
// ---------------------------------------------------------------------------

#[test]
fn entry459_256_command_single_batch_stress_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some(mut env) = init_env("stress_256") else {
        return;
    };

    let cs_hlsl = r#"
cbuffer StepCB : register(b0) {
    uint addVal;
    uint pad0;
    uint pad1;
    uint pad2;
};
RWStructuredBuffer<uint> Buf : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    Buf[tid.x] = Buf[tid.x] + addVal + tid.x;
}
"#;
    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
"#;
    let ps_hlsl = r#"
StructuredBuffer<uint> ValBuf : register(t0);
float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint v = ValBuf[0] & 0xFFu;
    return float4(float(v) / 255.0, float((ValBuf[1]) & 0xFFu) / 255.0, 0.5, 1.0);
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_stage("e459_s256_cs", cs_hlsl, "main", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_stage("e459_s256_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e459_s256_ps",
        ps_hlsl,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    const HEAP_ID: u64 = 900;
    env.exec
        .create_heap(D3d12ExecHeapSpec {
            id: HEAP_ID,
            size_bytes: 2 * 1024 * 1024,
            host_visible: false,
        })
        .expect("create device heap");

    const UP_ID: u64 = 1;
    const CB_ID: u64 = 2;
    const PLACED_BUF_A: u64 = 10;
    const COMMIT_BUF_B: u64 = 11;
    const PLACED_TEX: u64 = 20;
    const COMMIT_TEX: u64 = 21;
    const RB_BUF_PLACED: u64 = 30;
    const RB_BUF_COMMIT: u64 = 31;
    const RB_TEX_PLACED: u64 = 32;
    const RB_TEX_COMMIT: u64 = 33;

    let pitch = aligned_pitch(4, 4);
    let tex_rb_bytes = u64::from(pitch) * 4;

    let resources = vec![
        buf_spec(UP_ID, 256, true, false),
        buf_spec(CB_ID, 256, true, false),
        buf_spec_placed(PLACED_BUF_A, 256, HEAP_ID, 0),
        buf_spec(COMMIT_BUF_B, 256, false, false),
        tex_2d_placed(
            PLACED_TEX,
            4,
            4,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            HEAP_ID,
            256 * 1024,
        ),
        tex_2d(COMMIT_TEX, 4, 4, DXGI_FORMAT_R8G8B8A8_UNORM),
        buf_spec(RB_BUF_PLACED, 256, false, true),
        buf_spec(RB_BUF_COMMIT, 256, false, true),
        buf_spec(RB_TEX_PLACED, tex_rb_bytes, false, true),
        buf_spec(RB_TEX_COMMIT, tex_rb_bytes, false, true),
    ];

    let mut init_vals = vec![0u8; 256];
    init_vals[0..16].copy_from_slice(
        &[10u32, 20, 30, 40]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let mut cb_vals = vec![0u8; 256];
    cb_vals[0..4].copy_from_slice(&3u32.to_le_bytes());

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: 500,
        cs_spirv: cs_spv,
        bindings: convert_bindings(&cs_b),
    }];
    let gfx_psos = vec![base_gfx_pso(
        600,
        vs_spv,
        ps_spv,
        convert_bindings(&ps_b),
        vec![DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    )];

    let cb_b = find_binding(&cs_b, DxbcBindingKind::ConstantBuffer, 0);
    let uav_b = find_binding(&cs_b, DxbcBindingKind::StructuredUav, 0);
    let srv_b = find_binding(&ps_b, DxbcBindingKind::StructuredSrv, 0);

    // Build EXACTLY 256 commands:
    //  - 3 setup commands (copy upload -> PLACED_BUF_A, barrier, copy -> COMMIT_BUF_B)
    //  - 25 rounds * 10 commands = 250 commands (alternating placed/committed compute -> barrier -> graphics -> copy!)
    //  - 3 teardown commands (wait: copy PLACED_BUF_A -> RB, COMMIT_BUF_B -> RB, final barrier!) -> wait: also copy both textures!
    // Use 24 rounds * 10 = 240 + 4 setup + 12 teardown = 256 EXACT commands!
    let mut cmds: Vec<D3d12ExecCommand> = Vec::with_capacity(256);

    // 4 setup commands:
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: PLACED_BUF_A,
        dst_offset: 0,
        src_id: UP_ID,
        src_offset: 0,
        num_bytes: 16,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: PLACED_BUF_A,
        before: D3D12_RESOURCE_STATE_COPY_DEST,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: COMMIT_BUF_B,
        dst_offset: 0,
        src_id: PLACED_BUF_A,
        src_offset: 0,
        num_bytes: 16,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: PLACED_BUF_A,
        before: D3D12_RESOURCE_STATE_COPY_SOURCE,
        after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    });

    // 24 rounds * 10 commands = 240 commands:
    for r in 0..24u32 {
        let even = (r & 1) == 0;
        let cur_buf = if even { PLACED_BUF_A } else { COMMIT_BUF_B };
        let dst_buf = if even { COMMIT_BUF_B } else { PLACED_BUF_A };
        let cur_tex = if even { PLACED_TEX } else { COMMIT_TEX };
        let dst_tex = if even { COMMIT_TEX } else { PLACED_TEX };

        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: 500,
            bindings: vec![
                cbuffer_slot(cb_b, CB_ID, 256, SHADER_STAGE_COMPUTE_BIT),
                uav_buf_slot(uav_b, cur_buf, 16, SHADER_STAGE_COMPUTE_BIT),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
        cmds.push(D3d12ExecCommand::ResourceBarrier {
            resource_id: cur_buf,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COMMON,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, 4.0, 4.0, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]));
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![rt_full(cur_tex)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 600,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: srv_b,
                kind: 2,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: cur_buf,
                    offset: 0,
                    size: 16,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::ResourceBarrier {
            resource_id: cur_tex,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToTexture {
            dst_id: dst_tex,
            src_id: cur_tex,
            dst_mip: 0,
            dst_array_slice: 0,
            src_mip: 0,
            src_array_slice: 0,
        });
        cmds.push(D3d12ExecCommand::CopyBufferRegion {
            dst_id: dst_buf,
            dst_offset: 0,
            src_id: cur_buf,
            src_offset: 0,
            num_bytes: 16,
        });
        cmds.push(D3d12ExecCommand::ResourceBarrier {
            resource_id: dst_buf,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        });
    }

    // 12 teardown commands (4 barriers/copies for buffers + 4 for textures + 4 copy-to-readback) -> wait keep exact 12:
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: PLACED_BUF_A,
        before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: COMMIT_BUF_B,
        before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: RB_BUF_PLACED,
        dst_offset: 0,
        src_id: PLACED_BUF_A,
        src_offset: 0,
        num_bytes: 16,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: RB_BUF_COMMIT,
        dst_offset: 0,
        src_id: COMMIT_BUF_B,
        src_offset: 0,
        num_bytes: 16,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: PLACED_TEX,
        before: D3D12_RESOURCE_STATE_COPY_DEST,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: COMMIT_TEX,
        before: D3D12_RESOURCE_STATE_COPY_DEST,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_TEX_PLACED,
        dst_offset: 0,
        row_pitch: pitch,
        width: 4,
        height: 4,
        src_tex_id: PLACED_TEX,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_TEX_COMMIT,
        dst_offset: 0,
        row_pitch: pitch,
        width: 4,
        height: 4,
        src_tex_id: COMMIT_TEX,
        src_mip: 0,
        src_array_slice: 0,
    });
    // Final 4 metadata barrier checks bringing total to exactly 256 commands.
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: RB_BUF_PLACED,
        before: D3D12_RESOURCE_STATE_COPY_DEST,
        after: D3D12_RESOURCE_STATE_COMMON,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: RB_BUF_COMMIT,
        before: D3D12_RESOURCE_STATE_COPY_DEST,
        after: D3D12_RESOURCE_STATE_COMMON,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: RB_TEX_PLACED,
        before: D3D12_RESOURCE_STATE_COPY_DEST,
        after: D3D12_RESOURCE_STATE_COMMON,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: RB_TEX_COMMIT,
        before: D3D12_RESOURCE_STATE_COPY_DEST,
        after: D3D12_RESOURCE_STATE_COMMON,
    });

    assert_eq!(
        cmds.len(),
        256,
        "stress batch must contain exactly 256 commands"
    );

    let res = env
        .exec
        .execute_batch(
            &resources,
            &[(UP_ID, &init_vals), (CB_ID, &cb_vals)],
            &[
                (RB_BUF_PLACED, 256),
                (RB_BUF_COMMIT, 256),
                (RB_TEX_PLACED, tex_rb_bytes as usize),
                (RB_TEX_COMMIT, tex_rb_bytes as usize),
            ],
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute 256-command single-batch stress");

    // Each of the 24 rounds adds (3 + tid.x) to all 4 lanes, then copies to the partner buffer.
    let placed_words = read_u32_vec(rb_bytes(&res, RB_BUF_PLACED));
    let commit_words = read_u32_vec(rb_bytes(&res, RB_BUF_COMMIT));
    for i in 0..4usize {
        let exp = (10u32 * (i as u32 + 1)) + 24 * (3 + i as u32);
        assert_eq!(placed_words[i], exp, "placed buf lane {i}");
        assert_eq!(commit_words[i], exp, "committed buf lane {i}");
    }

    // Final draw used round 23's output (val[0] = 82, val[1] = 116) into COMMIT_TEX, then copied to PLACED_TEX.
    let exp_r = 82u8;
    let exp_g = 116u8;
    let tp = read_tex_rgba8_row_pixels(rb_bytes(&res, RB_TEX_PLACED), 4, 4)[5];
    let tc = read_tex_rgba8_row_pixels(rb_bytes(&res, RB_TEX_COMMIT), 4, 4)[5];
    assert!(
        tp[0].abs_diff(exp_r) <= 1 && tp[1].abs_diff(exp_g) <= 1,
        "placed tex got {tp:?}"
    );
    assert!(
        tc[0].abs_diff(exp_r) <= 1 && tc[1].abs_diff(exp_g) <= 1,
        "committed tex got {tc:?}"
    );

    eprintln!(
        "[entry459::stress_256] PASS adapter={} cmds={} placed_words={:?} tex_rgba={:?}",
        env.info.device_name,
        cmds.len(),
        &placed_words[..4],
        tp,
    );
}
