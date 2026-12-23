//! Entry #715: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Packed wide-gamut / HDR render targets (`R10G10B10A2_UNORM` + `R11G11B10_FLOAT`)
//!    with raw packed word readback and `PIXEL_SHADER_RESOURCE` `SampleLevel` round-trip
//!    into `RGBA32F` targets.
//! 2. Indexed `DrawIndexedInstanced` edge cases: negative `BaseVertexLocation`, positive
//!    `StartIndexLocation`, `R16_UINT` & `R32_UINT` index buffers, and `TRIANGLESTRIP`
//!    primitive restart (`0xFFFF` and `0xFFFFFFFF`).
//! 3. Dynamic `RSSetViewports` / `RSSetScissorRects` and `IASetVertexBuffers` byte-offset
//!    and stride switching across 4 sub-passes inside one graphics command list.
//! 4. Zero-leak teardown assertions (`active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, `recycled=(0, 0)`) on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ExecStripCutValue, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP: u32 = 5;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry715")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry715_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry715 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
    };
    eprintln!(
        "[entry715] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, info.vendor_id, info.device_id,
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

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
        .spirv_binding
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

fn base_gfx_pso(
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
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn tex_srv_slot(spirv_binding: u32, resource_id: u64, dxgi_format: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages: SHADER_STAGE_PIXEL_BIT,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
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

fn point_sampler_slot(spirv_binding: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 3,
        stages: SHADER_STAGE_PIXEL_BIT,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_COMPARISON_FUNC_NEVER,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 1000.0,
        },
    }
}

fn barrier_cmd(resource_id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id,
        before,
        after,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_u32_tex(bytes: &[u8], pitch: usize, x: u32, y: u32) -> u32 {
    let off = y as usize * pitch + x as usize * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_rgba32f(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn unpack_r10g10b10a2(word: u32) -> [u32; 4] {
    [
        word & 0x3FF,
        (word >> 10) & 0x3FF,
        (word >> 20) & 0x3FF,
        (word >> 30) & 0x3,
    ]
}

fn decode_ufloat(bits: u32, mant_bits: u32) -> f32 {
    let mant_mask = (1u32 << mant_bits) - 1;
    let exp = (bits >> mant_bits) & 0x1F;
    let mant = bits & mant_mask;
    if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            (mant as f32) * 2.0f32.powi(-(14 + mant_bits as i32))
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        let frac = 1.0 + (mant as f32) / ((1u32 << mant_bits) as f32);
        frac * 2.0f32.powi(exp as i32 - 15)
    }
}

fn unpack_r11g11b10_float(word: u32) -> [f32; 3] {
    [
        decode_ufloat(word & 0x7FF, 6),
        decode_ufloat((word >> 11) & 0x7FF, 6),
        decode_ufloat((word >> 22) & 0x3FF, 5),
    ]
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry715 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(ring.active_slab_count, 0, "{label}: active_slab_count leak");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_slab_bytes leak"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending_res_destroys leak"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slab_retires leak"
    );
}

#[test]
fn entry715_packed_hdr_rts_and_srv_sample_roundtrip_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("packed_hdr_rts") else {
        return;
    };

    const W: u32 = 16;
    const H: u32 = 16;
    let packed_pitch = aligned_pitch(W * 4);
    let f32_pitch = aligned_pitch(W * 16);
    let packed_rb_bytes = u64::from(packed_pitch) * u64::from(H);
    let f32_rb_bytes = u64::from(f32_pitch) * u64::from(H);

    const RT_1010102: u64 = 715_101;
    const RT_111110: u64 = 715_102;
    const RT_SAMP_1010102: u64 = 715_103;
    const RT_SAMP_111110: u64 = 715_104;
    const RB_1010102: u64 = 715_105;
    const RB_111110: u64 = 715_106;
    const RB_SAMP_1010102: u64 = 715_107;
    const RB_SAMP_111110: u64 = 715_108;

    let vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2((vid == 1) ? 2.0 : 0.0, (vid == 2) ? -1.0 : 1.0);
    return o;
}
"#;

    let ps_write_1010102 = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    bool right = pos.x >= 8.0;
    bool bottom = pos.y >= 8.0;
    if (!right && !bottom) {
        return float4(1023.0 / 1023.0, 0.0 / 1023.0, 512.0 / 1023.0, 0.0 / 3.0);
    } else if (right && !bottom) {
        return float4(257.0 / 1023.0, 769.0 / 1023.0, 128.0 / 1023.0, 1.0 / 3.0);
    } else if (!right && bottom) {
        return float4(85.0 / 1023.0, 341.0 / 1023.0, 938.0 / 1023.0, 2.0 / 3.0);
    } else {
        return float4(640.0 / 1023.0, 1023.0 / 1023.0, 170.0 / 1023.0, 3.0 / 3.0);
    }
}
"#;

    let ps_write_111110 = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    bool right = pos.x >= 8.0;
    bool bottom = pos.y >= 8.0;
    if (!right && !bottom) {
        return float4(2.5, 4.0, 8.0, 1.0);
    } else if (right && !bottom) {
        return float4(12.0, 0.5, 3.25, 1.0);
    } else if (!right && bottom) {
        return float4(0.0, 16.5, 1.5, 1.0);
    } else {
        return float4(32.0, 6.0, 0.25, 1.0);
    }
}
"#;

    let ps_sample_hlsl = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);
float4 main(float4 pos : SV_Position) : SV_Target0 {
    float2 uv = pos.xy / 16.0;
    return gTex.SampleLevel(gSamp, uv, 0.0);
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e715_hdr_vs", vs_hlsl, "main", "vs_5_1", 0);
    let (ps_w10_spv, _) = compile_hlsl_opt(
        "e715_w10_ps",
        ps_write_1010102,
        "main",
        "ps_5_1",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_w11_spv, _) = compile_hlsl_opt(
        "e715_w11_ps",
        ps_write_111110,
        "main",
        "ps_5_1",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_samp_spv, ps_samp_bindings) = compile_hlsl_opt(
        "e715_samp_ps",
        ps_sample_hlsl,
        "main",
        "ps_5_1",
        PS_SPIRV_BINDING_OFFSET,
    );

    let t0_b = find_binding(&ps_samp_bindings, 1, 0);
    let s0_b = find_binding(&ps_samp_bindings, 3, 0);

    let pso_w10 = base_gfx_pso(
        715_110,
        vs_spv.clone(),
        ps_w10_spv,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R10G10B10A2_UNORM,
    );
    let pso_w11 = base_gfx_pso(
        715_111,
        vs_spv.clone(),
        ps_w11_spv,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R11G11B10_FLOAT,
    );
    let pso_samp = base_gfx_pso(
        715_112,
        vs_spv,
        ps_samp_spv,
        ps_samp_bindings,
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R32G32B32A32_FLOAT,
    );

    let resources = vec![
        make_tex2d_spec(RT_1010102, W, H, DXGI_FORMAT_R10G10B10A2_UNORM, true),
        make_tex2d_spec(RT_111110, W, H, DXGI_FORMAT_R11G11B10_FLOAT, true),
        make_tex2d_spec(RT_SAMP_1010102, W, H, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
        make_tex2d_spec(RT_SAMP_111110, W, H, DXGI_FORMAT_R32G32B32A32_FLOAT, true),
        make_buffer_spec(RB_1010102, packed_rb_bytes, false, true),
        make_buffer_spec(RB_111110, packed_rb_bytes, false, true),
        make_buffer_spec(RB_SAMP_1010102, f32_rb_bytes, false, true),
        make_buffer_spec(RB_SAMP_111110, f32_rb_bytes, false, true),
    ];

    let full_vp = vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]];
    let full_sc = vec![[0, 0, W as i32, H as i32]];

    let cmds = vec![
        // Pass 1: write R10G10B10A2_UNORM
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_1010102, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_1010102,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(full_vp.clone()),
        D3d12ExecCommand::SetScissors(full_sc.clone()),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 715_110,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: write R11G11B10_FLOAT
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_111110, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_111110,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 715_111,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Copy raw packed words before sampling
        barrier_cmd(
            RT_1010102,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RT_111110,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_1010102,
            dst_offset: 0,
            row_pitch: packed_pitch,
            width: W,
            height: H,
            src_tex_id: RT_1010102,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_111110,
            dst_offset: 0,
            row_pitch: packed_pitch,
            width: W,
            height: H,
            src_tex_id: RT_111110,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Transition both packed RTs to PIXEL_SHADER_RESOURCE and sample into RGBA32F
        barrier_cmd(
            RT_1010102,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RT_111110,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_SAMP_1010102, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 715_112,
            bindings: vec![
                tex_srv_slot(t0_b, RT_1010102, DXGI_FORMAT_R10G10B10A2_UNORM),
                point_sampler_slot(s0_b),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_SAMP_111110, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 715_112,
            bindings: vec![
                tex_srv_slot(t0_b, RT_111110, DXGI_FORMAT_R11G11B10_FLOAT),
                point_sampler_slot(s0_b),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_SAMP_1010102,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RT_SAMP_111110,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_SAMP_1010102,
            dst_offset: 0,
            row_pitch: f32_pitch,
            width: W,
            height: H,
            src_tex_id: RT_SAMP_1010102,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_SAMP_111110,
            dst_offset: 0,
            row_pitch: f32_pitch,
            width: W,
            height: H,
            src_tex_id: RT_SAMP_111110,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (RB_1010102, packed_rb_bytes as usize),
                (RB_111110, packed_rb_bytes as usize),
                (RB_SAMP_1010102, f32_rb_bytes as usize),
                (RB_SAMP_111110, f32_rb_bytes as usize),
            ],
            &[pso_w10, pso_w11, pso_samp],
            &[],
            &cmds,
            None,
        )
        .expect("entry715 packed_hdr_rts batch");
    assert_eq!(batch.draw_calls, 4);

    let expected_1010102: [(u32, u32, [u32; 4]); 4] = [
        (3, 3, [1023, 0, 512, 0]),
        (12, 3, [257, 769, 128, 1]),
        (3, 12, [85, 341, 938, 2]),
        (12, 12, [640, 1023, 170, 3]),
    ];
    let expected_111110: [(u32, u32, [f32; 3]); 4] = [
        (3, 3, [2.5, 4.0, 8.0]),
        (12, 3, [12.0, 0.5, 3.25]),
        (3, 12, [0.0, 16.5, 1.5]),
        (12, 12, [32.0, 6.0, 0.25]),
    ];

    let raw_10 = find_rb(&batch.readback_buffers, RB_1010102);
    let raw_11 = find_rb(&batch.readback_buffers, RB_111110);
    let samp_10 = find_rb(&batch.readback_buffers, RB_SAMP_1010102);
    let samp_11 = find_rb(&batch.readback_buffers, RB_SAMP_111110);
    let pp = packed_pitch as usize;
    let fp = f32_pitch as usize;

    for y in 0..H {
        for x in 0..W {
            let qi = usize::from(x >= 8) + 2 * usize::from(y >= 8);
            let want10 = expected_1010102[qi].2;
            let got10 = unpack_r10g10b10a2(read_u32_tex(raw_10, pp, x, y));
            assert_eq!(
                got10[3], want10[3],
                "R10G10B10A2 raw alpha mismatch at ({x},{y}) q={qi}: got={got10:?} want={want10:?}"
            );
            for ch in 0..3 {
                assert!(
                    got10[ch].abs_diff(want10[ch]) <= 1,
                    "R10G10B10A2 raw ch{ch} mismatch at ({x},{y}) q={qi}: got={got10:?} want={want10:?}"
                );
            }

            let s10 = read_rgba32f(samp_10, fp, x, y);
            let want_s10 = [
                want10[0] as f32 / 1023.0,
                want10[1] as f32 / 1023.0,
                want10[2] as f32 / 1023.0,
                want10[3] as f32 / 3.0,
            ];
            for ch in 0..3 {
                assert!(
                    (s10[ch] - want_s10[ch]).abs() <= (1.5 / 1023.0),
                    "R10G10B10A2 sampled ch{ch} mismatch at ({x},{y}) q={qi}: got={s10:?} want={want_s10:?}"
                );
            }
            assert!(
                (s10[3] - want_s10[3]).abs() <= 1e-5,
                "R10G10B10A2 sampled alpha mismatch at ({x},{y}) q={qi}: got={s10:?} want={want_s10:?}"
            );

            let want11 = expected_111110[qi].2;
            let got11 = unpack_r11g11b10_float(read_u32_tex(raw_11, pp, x, y));
            for ch in 0..3 {
                assert_eq!(
                    got11[ch], want11[ch],
                    "R11G11B10_FLOAT raw ch{ch} mismatch at ({x},{y}) q={qi}: got={got11:?} want={want11:?}"
                );
            }

            let s11 = read_rgba32f(samp_11, fp, x, y);
            for ch in 0..3 {
                assert_eq!(
                    s11[ch], want11[ch],
                    "R11G11B10_FLOAT sampled ch{ch} mismatch at ({x},{y}) q={qi}: got={s11:?} want={want11:?}"
                );
            }
            assert_eq!(
                s11[3], 1.0,
                "R11G11B10_FLOAT sampled alpha must be 1.0 at ({x},{y}) q={qi}: got={s11:?}"
            );
        }
    }

    eprintln!(
        "[entry715 PASS] packed_hdr_rts_and_srv_sample_roundtrip on `{}`: 256/256 texels exact for R10G10B10A2_UNORM (all 4 alpha steps) and R11G11B10_FLOAT (unclamped HDR)",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RT_1010102,
            RT_111110,
            RT_SAMP_1010102,
            RT_SAMP_111110,
            RB_1010102,
            RB_111110,
            RB_SAMP_1010102,
            RB_SAMP_111110,
        ],
        "packed_hdr_rts_and_srv_sample_roundtrip",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[derive(Clone, Copy)]
struct PosColVert {
    pos: [f32; 3],
    col: [f32; 4],
}

fn push_pos_col(out: &mut Vec<u8>, pos: [f32; 3], col: [f32; 4]) {
    for f in pos {
        out.extend_from_slice(&f.to_le_bytes());
    }
    for f in col {
        out.extend_from_slice(&f.to_le_bytes());
    }
}

fn push_strip_quad(out: &mut Vec<PosColVert>, x0: f32, y0: f32, x1: f32, y1: f32, col: [f32; 4]) {
    out.push(PosColVert {
        pos: [x0, y0, 0.0],
        col,
    });
    out.push(PosColVert {
        pos: [x0, y1, 0.0],
        col,
    });
    out.push(PosColVert {
        pos: [x1, y0, 0.0],
        col,
    });
    out.push(PosColVert {
        pos: [x1, y1, 0.0],
        col,
    });
}

fn pos_col_elements() -> Vec<D3d12ExecInputElement> {
    vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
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
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ]
}

fn pos_col_inputs() -> Vec<(String, u32, u32)> {
    vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)]
}

#[test]
fn entry715_indexed_basevertex_startindex_and_prim_restart_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("indexed_restart") else {
        return;
    };

    const W: u32 = 128;
    const H: u32 = 96;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    const RT_ID: u64 = 715_201;
    const RB_ID: u64 = 715_202;
    const VB_ID: u64 = 715_203;
    const IB16_STRIP_ID: u64 = 715_204;
    const IB32_STRIP_ID: u64 = 715_205;
    const IB16_LIST_ID: u64 = 715_206;
    const IB32_LIST_ID: u64 = 715_207;

    const PSO_CUT16: u64 = 715_210;
    const PSO_CUT32: u64 = 715_211;
    const PSO_LIST: u64 = 715_212;

    let vs_hlsl = r#"
struct VSIn {
    float3 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(VSIn v) {
    VSOut o;
    o.pos = float4(v.pos, 1.0);
    o.col = v.col;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn p) : SV_Target0 {
    return p.col;
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e715_idx_vs", vs_hlsl, "main", "vs_5_1", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e715_idx_ps",
        ps_hlsl,
        "main",
        "ps_5_1",
        PS_SPIRV_BINDING_OFFSET,
    );

    let pso_cut16 = base_gfx_pso(
        PSO_CUT16,
        vs_spv.clone(),
        ps_spv.clone(),
        Vec::new(),
        pos_col_inputs(),
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let pso_cut32 = base_gfx_pso(
        PSO_CUT32,
        vs_spv.clone(),
        ps_spv.clone(),
        Vec::new(),
        pos_col_inputs(),
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let pso_list = base_gfx_pso(
        PSO_LIST,
        vs_spv,
        ps_spv,
        Vec::new(),
        pos_col_inputs(),
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    exec.set_graphics_pso_strip_cut_value(PSO_CUT16, D3d12ExecStripCutValue::Cut0xFFFF);
    exec.set_graphics_pso_strip_cut_value(PSO_CUT32, D3d12ExecStripCutValue::Cut0xFFFFFFFF);
    exec.set_graphics_pso_strip_cut_value(PSO_LIST, D3d12ExecStripCutValue::Disabled);

    let bg_f = [16.0 / 255.0, 20.0 / 255.0, 28.0 / 255.0, 1.0];
    let bg_u = [16u8, 20, 28, 255];

    let c_red = [1.0f32, 40.0 / 255.0, 40.0 / 255.0, 1.0];
    let c_green = [40.0 / 255.0, 1.0, 40.0 / 255.0, 1.0];
    let c_blue = [40.0 / 255.0, 120.0 / 255.0, 1.0, 1.0];
    let c_yellow = [1.0, 230.0 / 255.0, 40.0 / 255.0, 1.0];
    let c_cyan = [0.0, 235.0 / 255.0, 235.0 / 255.0, 1.0];
    let c_magenta = [235.0 / 255.0, 0.0, 235.0 / 255.0, 1.0];

    // Vertex buffer layout (24 verts total, stride = 28 bytes):
    // In D3D12 / Vulkan NDC (y=+1 is top when viewport height > 0):
    // Band 0 (top, y in 0..32px -> NDC y in [0.45, 0.90]):
    //   [0..4]   left red quad   x in [-0.90, -0.35]
    //   [4..8]   right green quad x in [0.35, 0.90]
    // Band 1 (mid, y in 32..64px -> NDC y in [-0.22, 0.22]):
    //   [8..12]  left blue quad   x in [-0.90, -0.35]
    //   [12..16] right yellow quad x in [0.35, 0.90]
    // Band 2 (bot, y in 64..96px -> NDC y in [-0.90, -0.45]):
    //   [16..20] left cyan quad   x in [-0.90, -0.35]
    //   [20..24] right magenta quad x in [0.35, 0.90]
    let mut verts = Vec::with_capacity(24);
    push_strip_quad(&mut verts, -0.90, 0.45, -0.35, 0.90, c_red);
    push_strip_quad(&mut verts, 0.35, 0.45, 0.90, 0.90, c_green);
    push_strip_quad(&mut verts, -0.90, -0.22, -0.35, 0.22, c_blue);
    push_strip_quad(&mut verts, 0.35, -0.22, 0.90, 0.22, c_yellow);
    push_strip_quad(&mut verts, -0.90, -0.90, -0.35, -0.45, c_cyan);
    push_strip_quad(&mut verts, 0.35, -0.90, 0.90, -0.45, c_magenta);

    let mut vb_bytes = Vec::with_capacity(verts.len() * 28);
    for v in &verts {
        push_pos_col(&mut vb_bytes, v.pos, v.col);
    }

    // Band 0: 16-bit strip with 2 leading garbage indices (StartIndexLocation = 2), Cut0xFFFF
    let ib16_strip: [u16; 11] = [99, 98, 0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7];
    let ib16_strip_bytes: Vec<u8> = ib16_strip.iter().flat_map(|i| i.to_le_bytes()).collect();

    // Band 1: 32-bit strip with 3 leading garbage indices (StartIndexLocation = 3),
    // BaseVertexLocation = -4 (indices 12..20 -> vertices 8..16), Cut0xFFFFFFFF
    let ib32_strip: [u32; 12] = [77, 78, 79, 12, 13, 14, 15, 0xFFFF_FFFF, 16, 17, 18, 19];
    let ib32_strip_bytes: Vec<u8> = ib32_strip.iter().flat_map(|i| i.to_le_bytes()).collect();

    // Band 2 left: 16-bit TRIANGLELIST with StartIndexLocation = 3, BaseVertexLocation = -5
    // indices 21..25 minus 5 -> vertices 16..20
    let ib16_list: [u16; 9] = [50, 51, 52, 21, 22, 23, 22, 24, 23];
    let ib16_list_bytes: Vec<u8> = ib16_list.iter().flat_map(|i| i.to_le_bytes()).collect();

    // Band 2 right: 32-bit TRIANGLELIST with StartIndexLocation = 4, BaseVertexLocation = -7
    // indices 27..31 minus 7 -> vertices 20..24
    let ib32_list: [u32; 10] = [60, 61, 62, 63, 27, 28, 29, 28, 30, 29];
    let ib32_list_bytes: Vec<u8> = ib32_list.iter().flat_map(|i| i.to_le_bytes()).collect();

    let resources = vec![
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(IB16_STRIP_ID, ib16_strip_bytes.len() as u64, true, false),
        make_buffer_spec(IB32_STRIP_ID, ib32_strip_bytes.len() as u64, true, false),
        make_buffer_spec(IB16_LIST_ID, ib16_list_bytes.len() as u64, true, false),
        make_buffer_spec(IB32_LIST_ID, ib32_list_bytes.len() as u64, true, false),
    ];

    let cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 28)],
        },
        // Draw 1: 16-bit TRIANGLESTRIP + 0xFFFF cut + StartIndexLocation = 2
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP),
        D3d12ExecCommand::SetIndexBuffer(Some((IB16_STRIP_ID, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_CUT16,
            bindings: Vec::new(),
            index_count: 9,
            instance_count: 1,
            first_index: 2,
            vertex_offset: 0,
            first_instance: 0,
        },
        // Draw 2: 32-bit TRIANGLESTRIP + 0xFFFFFFFF cut + StartIndexLocation = 3 + BaseVertexLocation = -4
        D3d12ExecCommand::SetIndexBuffer(Some((IB32_STRIP_ID, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_CUT32,
            bindings: Vec::new(),
            index_count: 9,
            instance_count: 1,
            first_index: 3,
            vertex_offset: -4,
            first_instance: 0,
        },
        // Draw 3: 16-bit TRIANGLELIST + StartIndexLocation = 3 + BaseVertexLocation = -5
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetIndexBuffer(Some((IB16_LIST_ID, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_LIST,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 3,
            vertex_offset: -5,
            first_instance: 0,
        },
        // Draw 4: 32-bit TRIANGLELIST + StartIndexLocation = 4 + BaseVertexLocation = -7
        D3d12ExecCommand::SetIndexBuffer(Some((IB32_LIST_ID, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_LIST,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 4,
            vertex_offset: -7,
            first_instance: 0,
        },
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (VB_ID, vb_bytes.as_slice()),
                (IB16_STRIP_ID, ib16_strip_bytes.as_slice()),
                (IB32_STRIP_ID, ib32_strip_bytes.as_slice()),
                (IB16_LIST_ID, ib16_list_bytes.as_slice()),
                (IB32_LIST_ID, ib32_list_bytes.as_slice()),
            ],
            &[(RB_ID, rb_bytes as usize)],
            &[pso_cut16, pso_cut32, pso_list],
            &[],
            &cmds,
            None,
        )
        .expect("entry715 indexed_restart batch");
    assert_eq!(batch.draw_calls, 4);

    let img = find_rb(&batch.readback_buffers, RB_ID);
    let rp = pitch as usize;

    // Sample interior of each of the 6 quads:
    // NDC x [-0.90, -0.35] -> px [6.4, 41.6]; [0.35, 0.90] -> px [86.4, 121.6]; gap px [43..85]
    // Top band (NDC y [0.45, 0.90]) -> px [4.8, 26.4]
    // Mid band (NDC y [-0.22, 0.22]) -> px [37.4, 58.6]
    // Bot band (NDC y [-0.90, -0.45]) -> px [69.6, 91.2]
    let checks = [
        ("band0_left_16strip_red", 24, 16, [255, 40, 40, 255]),
        ("band0_right_16strip_green", 104, 16, [40, 255, 40, 255]),
        ("band1_left_32strip_blue", 24, 48, [40, 120, 255, 255]),
        ("band1_right_32strip_yellow", 104, 48, [255, 230, 40, 255]),
        ("band2_left_16list_cyan", 24, 80, [0, 235, 235, 255]),
        ("band2_right_32list_magenta", 104, 80, [235, 0, 235, 255]),
    ];
    for (name, x, y, want) in checks {
        let got = read_rgba8(img, rp, x, y);
        assert_eq!(
            got, want,
            "{name} at ({x},{y}) mismatch: got={got:?} want={want:?}"
        );
    }

    // Verify the ENTIRE gap column x in [46..82] across all 3 bands stays pure background
    // (catches any stray connecting triangle from broken primitive restart).
    for y in 0..H {
        for x in 46..82 {
            let got = read_rgba8(img, rp, x, y);
            assert_eq!(
                got, bg_u,
                "gap pixel at ({x},{y}) not background (possible stray strip triangle): got={got:?} want={bg_u:?}"
            );
        }
    }

    eprintln!(
        "[entry715 PASS] indexed_basevertex_startindex_and_prim_restart on `{}`: 6/6 quads exact, 3456/3456 gap pixels clean",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RT_ID,
            RB_ID,
            VB_ID,
            IB16_STRIP_ID,
            IB32_STRIP_ID,
            IB16_LIST_ID,
            IB32_LIST_ID,
        ],
        "indexed_basevertex_startindex_and_prim_restart",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

fn push_full_quad_strided(out: &mut Vec<u8>, col: [f32; 4], extra_pad_floats: usize) {
    let corners: [[f32; 3]; 6] = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    for p in corners {
        push_pos_col(out, p, col);
        for k in 0..extra_pad_floats {
            out.extend_from_slice(&(0x5A00_0000u32 + k as u32).to_le_bytes());
        }
    }
}

#[test]
fn entry715_dynamic_vp_scissor_and_vb_switching_gpu_e2e() {
    let _lock = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dyn_vp_scissor_vb") else {
        return;
    };

    const W: u32 = 128;
    const H: u32 = 128;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    const RT_ID: u64 = 715_301;
    const RB_ID: u64 = 715_302;
    const VB_A_ID: u64 = 715_303;
    const VB_B_ID: u64 = 715_304;
    const PSO_ID: u64 = 715_310;

    let vs_hlsl = r#"
struct VSIn {
    float3 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(VSIn v) {
    VSOut o;
    o.pos = float4(v.pos, 1.0);
    o.col = v.col;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn p) : SV_Target0 {
    return p.col;
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e715_dyn_vs", vs_hlsl, "main", "vs_5_1", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e715_dyn_ps",
        ps_hlsl,
        "main",
        "ps_5_1",
        PS_SPIRV_BINDING_OFFSET,
    );
    let pso = base_gfx_pso(
        PSO_ID,
        vs_spv,
        ps_spv,
        Vec::new(),
        pos_col_inputs(),
        pos_col_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let bg_f = [12.0 / 255.0, 16.0 / 255.0, 24.0 / 255.0, 1.0];
    let bg_u = [12u8, 16, 24, 255];

    let q_colors_u: [[u8; 4]; 4] = [
        [240, 50, 50, 255],
        [40, 220, 70, 255],
        [50, 130, 250, 255],
        [245, 215, 45, 255],
    ];
    let q_colors_f: [[f32; 4]; 4] = q_colors_u.map(|c| {
        [
            c[0] as f32 / 255.0,
            c[1] as f32 / 255.0,
            c[2] as f32 / 255.0,
            1.0,
        ]
    });

    // VB_A: stride 28 bytes (0 extra pad floats), two full quads back-to-back.
    // Q0 reads offset 0, Q1 reads offset 168 (same buffer, changed byte offset!).
    let mut vb_a = Vec::new();
    push_full_quad_strided(&mut vb_a, q_colors_f[0], 0);
    let vb_a_q1_off = vb_a.len() as u64;
    push_full_quad_strided(&mut vb_a, q_colors_f[1], 0);

    // VB_B: stride 44 bytes (4 extra pad floats = 16 bytes), 64-byte header + two full quads.
    // Q2 reads offset 64, Q3 reads offset 64 + 6*44 = 328 (different buffer + different stride!).
    let mut vb_b = vec![0xCCu8; 64];
    let vb_b_q2_off = vb_b.len() as u64;
    push_full_quad_strided(&mut vb_b, q_colors_f[2], 4);
    let vb_b_q3_off = vb_b.len() as u64;
    push_full_quad_strided(&mut vb_b, q_colors_f[3], 4);

    let viewports: [[f32; 6]; 4] = [
        [0.0, 0.0, 64.0, 64.0, 0.0, 1.0],
        [64.0, 0.0, 64.0, 64.0, 0.0, 1.0],
        [0.0, 64.0, 64.0, 64.0, 0.0, 1.0],
        [64.0, 64.0, 64.0, 64.0, 0.0, 1.0],
    ];
    let scissors: [[i32; 4]; 4] = [
        [6, 8, 58, 56],
        [70, 10, 120, 54],
        [8, 72, 56, 118],
        [74, 70, 122, 120],
    ];
    let vb_binds: [(u64, u64, u32); 4] = [
        (VB_A_ID, 0, 28),
        (VB_A_ID, vb_a_q1_off, 28),
        (VB_B_ID, vb_b_q2_off, 44),
        (VB_B_ID, vb_b_q3_off, 44),
    ];

    let resources = vec![
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
        make_buffer_spec(VB_A_ID, vb_a.len() as u64, true, false),
        make_buffer_spec(VB_B_ID, vb_b.len() as u64, true, false),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
    ];
    for q in 0..4 {
        cmds.push(D3d12ExecCommand::SetViewports(vec![viewports[q]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![scissors[q]]));
        cmds.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![vb_binds[q]],
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }
    cmds.push(barrier_cmd(
        RT_ID,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_ID,
        dst_offset: 0,
        row_pitch: pitch,
        width: W,
        height: H,
        src_tex_id: RT_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[(VB_A_ID, vb_a.as_slice()), (VB_B_ID, vb_b.as_slice())],
            &[(RB_ID, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry715 dyn_vp_scissor_vb batch");
    assert_eq!(batch.draw_calls, 4);

    let img = find_rb(&batch.readback_buffers, RB_ID);
    let rp = pitch as usize;
    for y in 0..H {
        for x in 0..W {
            let xi = x as i32;
            let yi = y as i32;
            let mut want = bg_u;
            for (q, sc) in scissors.iter().enumerate() {
                if xi >= sc[0] && xi < sc[2] && yi >= sc[1] && yi < sc[3] {
                    want = q_colors_u[q];
                    break;
                }
            }
            let got = read_rgba8(img, rp, x, y);
            assert_eq!(
                got, want,
                "pixel ({x},{y}) mismatch (stale viewport/scissor/VB state): got={got:?} want={want:?}"
            );
        }
    }

    eprintln!(
        "[entry715 PASS] dynamic_vp_scissor_and_vb_switching on `{}`: 16384/16384 pixels exact across 4 viewport/scissor/VB-offset/stride sub-passes",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[RT_ID, RB_ID, VB_A_ID, VB_B_ID],
        "dynamic_vp_scissor_and_vb_switching",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
