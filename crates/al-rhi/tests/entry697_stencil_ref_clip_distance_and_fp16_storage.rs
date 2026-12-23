//! Entry #697: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Dynamic `OMSetStencilRef` + `INCR_SAT` Multi-Pass Stencil Masking: clears a `64x64`
//!    `R8G8B8A8_UNORM` color target to `[10, 15, 25, 255]` and a `D24_UNORM_S8_UINT` depth-stencil
//!    buffer (auto-promoted to `D32_FLOAT_S8X24_UINT` when required) to stencil `0`. Draws 3
//!    overlapping quads with `ALWAYS` / `INCR_SAT` (`color_write_mask = 0`) yielding stencil
//!    regions `0`, `1`, `2`, and `3`, then binds a single `EQUAL` / `KEEP` color PSO and executes
//!    3 fullscreen draws with dynamic `SetStencilRef(1)`, `(2)`, `(3)` outputting red, green,
//!    and blue respectively. Asserts exact pixels (`max_diff = 0`) across all 4,096 pixels.
//! 2. User Clip Plane (`SV_ClipDistance0`): draws a fullscreen quad with a diagonal clip plane
//!    `SV_ClipDistance0 = pos.x + pos.y` onto a `64x64` `R8G8B8A8_UNORM` target cleared to
//!    `[15, 25, 35, 255]`, asserting pixels well inside the kept half-plane match the quad color
//!    (`max_diff = 0`) and pixels well inside the clipped half-plane stay untouched background
//!    (`max_diff = 0`).
//! 3. FP16/FP32 Bilinear `SampleLevel` -> `RWTexture2D<float4>` UAV Compute Verification: uploads
//!    a `4x4` `R16G16B16A16_FLOAT` texture with exact known dyadic IEEE-754 half-float values,
//!    dispatches a compute shader sampling exact sub-texel coordinates (`0.0`, `0.25`, `0.50`,
//!    `0.75` fractional weights) via linear `SampleLevel` into a `12x12` `R32G32B32A32_FLOAT`
//!    `RWTexture2D<float4>`, reads back, and asserts exact bilinear interpolation math
//!    (`max_err <= 2e-3`) against CPU reference.
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_INCR_SAT: u32 = 4;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_DEPTH_READ: u32 = 0x0000_0020;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const SPV_OP_CAPABILITY: u16 = 17;
const SPV_OP_DECORATE: u16 = 71;
const SPV_OP_MEMBER_DECORATE: u16 = 72;
const CAP_CLIP_DISTANCE: u32 = 32;
const DECOR_BUILTIN: u32 = 11;
const BUILTIN_CLIP_DISTANCE: u32 = 3;

struct AdapterCaps {
    name: String,
    shader_clip_distance: bool,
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
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry697")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry697_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry697 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        shader_clip_distance: vk_dev.supports_shader_clip_distance(),
    };
    eprintln!(
        "[entry697] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} shader_clip_distance={}",
        caps.name, info.vendor_id, info.device_id, caps.shader_clip_distance,
    );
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
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    (opt, convert_bindings(&compiled.bindings, binding_offset))
}

fn spirv_has_capability(words: &[u32], cap: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == SPV_OP_CAPABILITY && wc >= 2 && words[i + 1] == cap {
            return true;
        }
        i += wc;
    }
    false
}

fn spirv_has_builtin(words: &[u32], builtin: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == SPV_OP_DECORATE
            && wc >= 4
            && words[i + 2] == DECOR_BUILTIN
            && words[i + 3] == builtin
        {
            return true;
        }
        if op == SPV_OP_MEMBER_DECORATE
            && wc >= 5
            && words[i + 3] == DECOR_BUILTIN
            && words[i + 4] == builtin
        {
            return true;
        }
        i += wc;
    }
    false
}

const fn aligned_pitch(row_bytes: u32) -> u32 {
    let a = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    row_bytes.div_ceil(a) * a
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

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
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
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: u32::from(rtv_format != 0),
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn cbuffer_slot(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 0,
        stages,
        payload: D3d12ExecResolvedBinding::UniformBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn srv_slot(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn linear_clamp_sampler_slot(spirv_binding: u32, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
        },
    }
}

fn uav_tex2d_slot(spirv_binding: u32, stages: u32, resource_id: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 10,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            view_dimension: D3D_UAV_DIMENSION_TEXTURE2D,
        },
    }
}

fn barrier_cmd(id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id: id,
        before,
        after,
    }
}

fn quad_px_ndc(px0: u32, py0: u32, px1: u32, py1: u32, w: u32, h: u32, z: f32) -> [[f32; 3]; 6] {
    let x0 = (px0 as f32 / w as f32) * 2.0 - 1.0;
    let x1 = (px1 as f32 / w as f32) * 2.0 - 1.0;
    let y0 = 1.0 - (py0 as f32 / h as f32) * 2.0;
    let y1 = 1.0 - (py1 as f32 / h as f32) * 2.0;
    [
        [x0, y0, z],
        [x1, y0, z],
        [x1, y1, z],
        [x0, y0, z],
        [x1, y1, z],
        [x0, y1, z],
    ]
}

fn vec3s_to_bytes(verts: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(verts.len() * 12);
    for v in verts {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

fn find_readback(buffers: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    buffers
        .iter()
        .find(|(bid, _)| *bid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn max_channel_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    let mut max_d = 0u8;
    for c in 0..4 {
        max_d = max_d.max(a[c].abs_diff(b[c]));
    }
    max_d
}

/// Converts a finite normal/zero `f32` value (exact for dyadic multiples of 2^-10) to IEEE-754
/// binary16 (`u16`).
fn f32_to_f16(v: f32) -> u16 {
    if v == 0.0 {
        return if v.is_sign_negative() { 0x8000 } else { 0 };
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    let h_exp = exp + 15;
    assert!(
        (1..=30).contains(&h_exp),
        "value {v} outside exact normal binary16 range"
    );
    let h_mant = (mant >> 13) as u16;
    sign | ((h_exp as u16) << 10) | h_mant
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = i32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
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

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    let _ = exec.evict_resources(ids);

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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry697 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        recycled,
    );
    assert_eq!(
        ring.active_slab_count, 0,
        "{label}: active slab leak remains"
    );
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident slab byte leak remains"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys remain"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires remain"
    );
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
}

// ============================================================================
// Test 1: Dynamic OMSetStencilRef + INCR_SAT multi-pass stencil masking
// ============================================================================

#[test]
fn test_entry697_dynamic_stencil_ref_incr_sat_multipass() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("stencil_ref_incr_sat") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    let bg: [u8; 4] = [10, 15, 25, 255];
    let bg_f = [
        f32::from(bg[0]) / 255.0,
        f32::from(bg[1]) / 255.0,
        f32::from(bg[2]) / 255.0,
        1.0,
    ];
    let red: [u8; 4] = [255, 0, 0, 255];
    let green: [u8; 4] = [0, 255, 0, 255];
    let blue: [u8; 4] = [0, 0, 255, 255];

    const VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};
float4 main(VsIn i) : SV_Position {
    return float4(i.pos, 1.0);
}
"#;
    const PS_HLSL: &str = r#"
cbuffer ColorCb : register(b0) {
    float4 gColor;
};
float4 main() : SV_Target0 {
    return gColor;
}
"#;

    let (vs_spv, _vs_b) = compile_hlsl_opt("e697_st_vs", VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e697_st_ps",
        PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let cb_spec = find_binding(&ps_b, 0, 0);

    let input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    // Pass 1 PSO: stencil increment only (color write mask = 0).
    let mut pso_incr = base_gfx_pso(
        697_101,
        vs_spv.clone(),
        ps_spv.clone(),
        ps_b.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_incr.vs_inputs = vec![("POSITION".to_owned(), 0, 0)];
    pso_incr.input_elements = input_elements.clone();
    pso_incr.stencil_enable = true;
    pso_incr.stencil_read_mask = 0xFF;
    pso_incr.stencil_write_mask = 0xFF;
    let incr_op = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_INCR_SAT,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_incr.front_stencil = incr_op;
    pso_incr.back_stencil = incr_op;
    pso_incr.write_mask[0] = 0;

    // Pass 2 PSO: single pipeline testing EQUAL against dynamic SetStencilRef(1 / 2 / 3).
    let mut pso_eq = base_gfx_pso(
        697_102,
        vs_spv,
        ps_spv,
        ps_b,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_eq.vs_inputs = vec![("POSITION".to_owned(), 0, 0)];
    pso_eq.input_elements = input_elements;
    pso_eq.stencil_enable = true;
    pso_eq.stencil_read_mask = 0xFF;
    pso_eq.stencil_write_mask = 0x00;
    let eq_op = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    pso_eq.front_stencil = eq_op;
    pso_eq.back_stencil = eq_op;

    const ID_RT: u64 = 697_110;
    const ID_DSV: u64 = 697_111;
    const ID_VB: u64 = 697_112;
    const ID_CB_RED: u64 = 697_113;
    const ID_CB_GREEN: u64 = 697_114;
    const ID_CB_BLUE: u64 = 697_115;
    const ID_RB: u64 = 697_116;

    // 3 overlapping pixel-aligned quads (A, B, C) + fullscreen quad (vertices 18..24).
    let rect_a = (8u32, 8u32, 40u32, 40u32);
    let rect_b = (24u32, 8u32, 56u32, 40u32);
    let rect_c = (16u32, 24u32, 48u32, 56u32);
    let mut verts = Vec::with_capacity(24);
    verts.extend_from_slice(&quad_px_ndc(
        rect_a.0, rect_a.1, rect_a.2, rect_a.3, W, H, 0.5,
    ));
    verts.extend_from_slice(&quad_px_ndc(
        rect_b.0, rect_b.1, rect_b.2, rect_b.3, W, H, 0.5,
    ));
    verts.extend_from_slice(&quad_px_ndc(
        rect_c.0, rect_c.1, rect_c.2, rect_c.3, W, H, 0.5,
    ));
    verts.extend_from_slice(&quad_px_ndc(0, 0, W, H, W, H, 0.5));
    let vb_bytes = vec3s_to_bytes(&verts);

    let make_cb_bytes = |rgba: [f32; 4]| -> Vec<u8> {
        let mut out = vec![0u8; 256];
        for (i, c) in rgba.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&c.to_le_bytes());
        }
        out
    };
    let cb_red_bytes = make_cb_bytes([1.0, 0.0, 0.0, 1.0]);
    let cb_green_bytes = make_cb_bytes([0.0, 1.0, 0.0, 1.0]);
    let cb_blue_bytes = make_cb_bytes([0.0, 0.0, 1.0, 1.0]);

    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    let resources = vec![
        make_tex2d_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(ID_DSV, W, H, DXGI_FORMAT_D24_UNORM_S8_UINT, true, false),
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_CB_RED, 256, true, false),
        make_buffer_spec(ID_CB_GREEN, 256, true, false),
        make_buffer_spec(ID_CB_BLUE, 256, true, false),
        make_buffer_spec(ID_RB, rb_bytes, false, true),
    ];

    let uploads = [
        (ID_VB, vb_bytes.as_slice()),
        (ID_CB_RED, cb_red_bytes.as_slice()),
        (ID_CB_GREEN, cb_green_bytes.as_slice()),
        (ID_CB_BLUE, cb_blue_bytes.as_slice()),
    ];

    let cmds = vec![
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            ID_DSV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_incr.id,
            bindings: vec![cbuffer_slot(
                cb_spec.spirv_binding,
                SHADER_STAGE_PIXEL_BIT,
                ID_CB_RED,
                256,
            )],
            vertex_count: 18, // 3 overlapping quads -> stencil counts 0, 1, 2, 3
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_DSV,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_DEPTH_READ,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetStencilRef(1),
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_eq.id,
            bindings: vec![cbuffer_slot(
                cb_spec.spirv_binding,
                SHADER_STAGE_PIXEL_BIT,
                ID_CB_RED,
                256,
            )],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_eq.id,
            bindings: vec![cbuffer_slot(
                cb_spec.spirv_binding,
                SHADER_STAGE_PIXEL_BIT,
                ID_CB_GREEN,
                256,
            )],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(3),
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso_eq.id,
            bindings: vec![cbuffer_slot(
                cb_spec.spirv_binding,
                SHADER_STAGE_PIXEL_BIT,
                ID_CB_BLUE,
                256,
            )],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &uploads,
            &[(ID_RB, rb_bytes as usize)],
            &[pso_incr, pso_eq],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry697 stencil_ref_incr_sat batch");

    let fb = find_readback(&res.readback_buffers, ID_RB);
    let mut region_counts = [0usize; 4];
    let mut max_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let mut st = 0usize;
            for r in [rect_a, rect_b, rect_c] {
                if x >= r.0 && x < r.2 && y >= r.1 && y < r.3 {
                    st += 1;
                }
            }
            region_counts[st] += 1;
            let exp = match st {
                0 => bg,
                1 => red,
                2 => green,
                3 => blue,
                _ => unreachable!(),
            };
            let off = y as usize * pitch as usize + x as usize * 4;
            let got = [fb[off], fb[off + 1], fb[off + 2], fb[off + 3]];
            let d = max_channel_diff(got, exp);
            max_diff = max_diff.max(d);
            assert_eq!(
                d, 0,
                "adapter=`{}` pixel ({x},{y}) stencil={st}: got={got:?} expected={exp:?}",
                caps.name
            );
        }
    }
    for (st, &cnt) in region_counts.iter().enumerate() {
        assert!(cnt > 0, "expected non-zero coverage for stencil={st}");
    }
    eprintln!(
        "[entry697 PASS] stencil_ref_incr_sat: adapter=`{}` counts={region_counts:?} max_diff={max_diff}",
        caps.name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_RT,
            ID_DSV,
            ID_VB,
            ID_CB_RED,
            ID_CB_GREEN,
            ID_CB_BLUE,
            ID_RB,
        ],
        "stencil_ref_incr_sat",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: User Clip Plane (SV_ClipDistance0 = pos.x + pos.y)
// ============================================================================

#[test]
fn test_entry697_user_clip_distance_diagonal() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("clip_distance_diagonal") else {
        return;
    };
    assert!(
        caps.shader_clip_distance,
        "shaderClipDistance feature must be enabled on `{}`",
        caps.name
    );

    const W: u32 = 64;
    const H: u32 = 64;
    let bg: [u8; 4] = [15, 25, 35, 255];
    let bg_f = [
        f32::from(bg[0]) / 255.0,
        f32::from(bg[1]) / 255.0,
        f32::from(bg[2]) / 255.0,
        1.0,
    ];
    let quad_rgb: [u8; 4] = [240, 120, 40, 255];

    const VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};
struct VsOut {
    float4 pos : SV_Position;
    float clip0 : SV_ClipDistance0;
};
VsOut main(VsIn i) {
    VsOut o;
    o.pos = float4(i.pos, 1.0);
    o.clip0 = i.pos.x + i.pos.y;
    return o;
}
"#;
    const PS_HLSL: &str = r#"
float4 main() : SV_Target0 {
    return float4(240.0 / 255.0, 120.0 / 255.0, 40.0 / 255.0, 1.0);
}
"#;

    let (vs_spv, _vs_b) = compile_hlsl_opt("e697_clip_vs", VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, _ps_b) = compile_hlsl_opt("e697_clip_ps", PS_HLSL, "main", "ps_5_0", 0);
    assert!(
        spirv_has_capability(&vs_spv, CAP_CLIP_DISTANCE),
        "VS SPIR-V must declare ClipDistance capability"
    );
    assert!(
        spirv_has_builtin(&vs_spv, BUILTIN_CLIP_DISTANCE),
        "VS SPIR-V must decorate BuiltIn ClipDistance"
    );

    let mut pso = base_gfx_pso(
        697_201,
        vs_spv,
        ps_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso.vs_inputs = vec![("POSITION".to_owned(), 0, 0)];
    pso.input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    const ID_RT: u64 = 697_210;
    const ID_VB: u64 = 697_211;
    const ID_RB: u64 = 697_212;

    let verts = quad_px_ndc(0, 0, W, H, W, H, 0.5);
    let vb_bytes = vec3s_to_bytes(&verts);
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    let resources = vec![
        make_tex2d_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_RB, rb_bytes, false, true),
    ];
    let uploads = [(ID_VB, vb_bytes.as_slice())];
    let cmds = vec![
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso.id,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &uploads,
            &[(ID_RB, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry697 clip_distance_diagonal batch");

    let fb = find_readback(&res.readback_buffers, ID_RB);
    let mut kept_px = 0usize;
    let mut clipped_px = 0usize;
    let mut max_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let ndc_x = ((x as f32 + 0.5) / W as f32) * 2.0 - 1.0;
            let ndc_y = 1.0 - ((y as f32 + 0.5) / H as f32) * 2.0;
            let clip_val = ndc_x + ndc_y;
            let off = y as usize * pitch as usize + x as usize * 4;
            let got = [fb[off], fb[off + 1], fb[off + 2], fb[off + 3]];
            if clip_val > 0.15 {
                kept_px += 1;
                let d = max_channel_diff(got, quad_rgb);
                max_diff = max_diff.max(d);
                assert_eq!(
                    d, 0,
                    "adapter=`{}` kept pixel ({x},{y}) clip={clip_val:.3}: got={got:?} expected={quad_rgb:?}",
                    caps.name
                );
            } else if clip_val < -0.15 {
                clipped_px += 1;
                let d = max_channel_diff(got, bg);
                max_diff = max_diff.max(d);
                assert_eq!(
                    d, 0,
                    "adapter=`{}` clipped pixel ({x},{y}) clip={clip_val:.3}: got={got:?} expected={bg:?}",
                    caps.name
                );
            }
        }
    }
    assert!(
        kept_px > 1500 && clipped_px > 1500,
        "expected balanced kept/clipped half-planes, got kept={kept_px} clipped={clipped_px}"
    );
    eprintln!(
        "[entry697 PASS] clip_distance_diagonal: adapter=`{}` kept={kept_px} clipped={clipped_px} max_diff={max_diff}",
        caps.name
    );

    cleanup_and_check_leaks(&mut exec, &[ID_RT, ID_VB, ID_RB], "clip_distance_diagonal");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: FP16 bilinear SampleLevel -> RWTexture2D<float4> UAV compute verify
// ============================================================================

#[test]
fn test_entry697_fp16_bilinear_samplelevel_to_uav() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("fp16_bilinear_samplelevel") else {
        return;
    };

    const SRC_W: u32 = 4;
    const SRC_H: u32 = 4;
    // 3 texel spans (0..2 blended with 1..3) x 4 fractional weights (0.0, 0.25, 0.50, 0.75) = 12.
    const OUT_W: u32 = 12;
    const OUT_H: u32 = 12;

    const CS_HLSL: &str = r#"
Texture2D<float4> gSrc : register(t0);
SamplerState gLinearClamp : register(s0);
RWTexture2D<float4> gDst : register(u0);

[numthreads(4, 4, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= 12u || dtid.y >= 12u) {
        return;
    }
    uint tx = dtid.x / 4u;
    uint ty = dtid.y / 4u;
    float fx = float(dtid.x % 4u) * 0.25;
    float fy = float(dtid.y % 4u) * 0.25;
    float2 uv = float2((float(tx) + fx + 0.5) / 4.0, (float(ty) + fy + 0.5) / 4.0);
    gDst[dtid.xy] = gSrc.SampleLevel(gLinearClamp, uv, 0.0);
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e697_fp16_bilerp_cs", CS_HLSL, "main", "cs_6_0", 0);
    let srv_spec = find_binding(&cs_b, 1, 0);
    let samp_spec = find_binding(&cs_b, 3, 0);
    let uav_spec = find_binding(&cs_b, 10, 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 697_301,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    const ID_SRC: u64 = 697_310;
    const ID_UP: u64 = 697_311;
    const ID_DST: u64 = 697_312;
    const ID_RB: u64 = 697_313;

    let src_pitch = aligned_pitch(SRC_W * 8); // RGBA16F = 8 bytes/texel
    let src_buf_bytes = u64::from(src_pitch) * u64::from(SRC_H);
    let dst_pitch = aligned_pitch(OUT_W * 16); // RGBA32F = 16 bytes/texel
    let dst_buf_bytes = u64::from(dst_pitch) * u64::from(OUT_H);

    // Distinct exact dyadic IEEE-754 half-float values across all 16 texels and all 4 channels.
    let mut grid = [[([0.0f32; 4]); SRC_W as usize]; SRC_H as usize];
    let mut src_upload = vec![0u8; src_buf_bytes as usize];
    for y in 0..SRC_H {
        for x in 0..SRC_W {
            let r = (x as f32 * 1.25) + (y as f32 * 0.5) - 1.0;
            let g = (y as f32 * 1.5) - (x as f32 * 0.25) + 0.5;
            let b = ((x * 3 + y * 5) as f32) * 0.125;
            let a = if (x + y) % 2 == 0 { 1.0 } else { 0.25 };
            let vals = [r, g, b, a];
            let halfs = [
                f32_to_f16(vals[0]),
                f32_to_f16(vals[1]),
                f32_to_f16(vals[2]),
                f32_to_f16(vals[3]),
            ];
            for c in 0..4 {
                grid[y as usize][x as usize][c] = f16_to_f32(halfs[c]);
            }
            let off = y as usize * src_pitch as usize + x as usize * 8;
            for (c, &hv) in halfs.iter().enumerate() {
                src_upload[off + c * 2..off + c * 2 + 2].copy_from_slice(&hv.to_le_bytes());
            }
        }
    }

    let resources = vec![
        make_tex2d_spec(
            ID_SRC,
            SRC_W,
            SRC_H,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(ID_UP, src_buf_bytes, true, false),
        make_tex2d_spec(
            ID_DST,
            OUT_W,
            OUT_H,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(ID_RB, dst_buf_bytes, false, true),
    ];
    let uploads = [(ID_UP, src_upload.as_slice())];

    let cmds = vec![
        barrier_cmd(
            ID_SRC,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_SRC,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP,
            src_offset: 0,
            row_pitch: src_pitch,
            width: SRC_W,
            height: SRC_H,
            depth: 1,
        },
        barrier_cmd(
            ID_SRC,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_DST,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: cs_pso.id,
            bindings: vec![
                srv_slot(
                    srv_spec.spirv_binding,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_SRC,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                ),
                linear_clamp_sampler_slot(samp_spec.spirv_binding, SHADER_STAGE_COMPUTE_BIT),
                uav_tex2d_slot(uav_spec.spirv_binding, SHADER_STAGE_COMPUTE_BIT, ID_DST),
            ],
            x: 3,
            y: 3,
            z: 1,
        },
        barrier_cmd(
            ID_DST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: dst_pitch,
            width: OUT_W,
            height: OUT_H,
            src_tex_id: ID_DST,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &uploads,
            &[(ID_RB, dst_buf_bytes as usize)],
            &[],
            &[cs_pso],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry697 fp16_bilinear_samplelevel batch");

    let rb = find_readback(&res.readback_buffers, ID_RB);
    let mut max_err = 0.0f32;
    let mut checked = 0usize;
    for y in 0..OUT_H {
        for x in 0..OUT_W {
            let tx = (x / 4) as usize;
            let ty = (y / 4) as usize;
            let fx = (x % 4) as f32 * 0.25;
            let fy = (y % 4) as f32 * 0.25;
            let c00 = grid[ty][tx];
            let c10 = grid[ty][tx + 1];
            let c01 = grid[ty + 1][tx];
            let c11 = grid[ty + 1][tx + 1];
            let off = y as usize * dst_pitch as usize + x as usize * 16;
            for ch in 0..4 {
                let top = c00[ch] * (1.0 - fx) + c10[ch] * fx;
                let bot = c01[ch] * (1.0 - fx) + c11[ch] * fx;
                let exp = top * (1.0 - fy) + bot * fy;
                let got =
                    f32::from_le_bytes(rb[off + ch * 4..off + ch * 4 + 4].try_into().unwrap());
                let err = (got - exp).abs();
                max_err = max_err.max(err);
                checked += 1;
                assert!(
                    err <= 2.0e-3,
                    "adapter=`{}` sample ({x},{y}) ch={ch} t=({tx},{ty}) f=({fx},{fy}): got={got} exp={exp} err={err}",
                    caps.name
                );
            }
        }
    }
    eprintln!(
        "[entry697 PASS] fp16_bilinear_samplelevel: adapter=`{}` checked={checked} max_err={max_err:.6}",
        caps.name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_SRC, ID_UP, ID_DST, ID_RB],
        "fp16_bilinear_samplelevel",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
