//! Entry #628: Live dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. Hardware sRGB render target encode and sRGB SRV decode round-trip (`R8G8B8A8_UNORM_SRGB`):
//!    renders linear `[0.21404, 0.5, 0.05, 1.0]` into an `R8G8B8A8_UNORM_SRGB` target, reads back
//!    the raw gamma-encoded bytes (~`[127, 188, 64, 255]`), then samples that sRGB texture in a
//!    second pass into linear `R8G8B8A8_UNORM` and verifies hardware decode returns linear
//!    ~`[55, 128, 13, 255]`.
//! 2. 4-target mixed-format MRT (`MRT-4`): binds four simultaneous render targets with distinct
//!    formats (`R8G8B8A8_UNORM`, `R16G16B16A16_FLOAT`, `R32_UINT`, and `R16G16_FLOAT`), emits four
//!    distinct outputs from one pixel shader (including HDR > 1.0 float, negative float, and
//!    exact integer `0x1234_5678`), reads back all four targets, and verifies exact values.
//! 3. Non-indexed `DrawIndirect` with GPU `CountBuffer`: populates three indirect draw records
//!    (left, middle, and right strips with distinct `StartVertexLocation` / `StartInstanceLocation`),
//!    executes with `CountBuffer = 2` so only left and middle draw while right stays clear, and
//!    verifies exact RGBA readback and zero teardown leaks.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry628")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry628_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry628 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let device_name = info.device_name.clone();
    eprintln!(
        "[entry628] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={}",
        info.device_name, info.vendor_id, info.device_id, info.is_discrete,
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, device_name, cache_dir))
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
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn aligned_pitch(row_bytes: u32) -> u32 {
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

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_formats: &[u32],
) -> D3d12ExecGraphicsPsoSpec {
    assert!(rtv_formats.len() <= 8);
    let mut rtfs = [0u32; 8];
    for (i, &fmt) in rtv_formats.iter().enumerate() {
        rtfs[i] = fmt;
    }
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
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
        num_rts: rtv_formats.len() as u32,
        rtv_formats: rtfs,
        dsv_format: 0,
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

fn point_clamp_sampler_slot(spirv_binding: u32, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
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

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], row_pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * row_pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_u32(bytes: &[u8], row_pitch: usize, x: u32, y: u32) -> u32 {
    let off = y as usize * row_pitch + x as usize * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = 127i32 - 14;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (mant << 13))
    }
}

fn read_rgba16f(bytes: &[u8], row_pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * row_pitch + x as usize * 8;
    [
        f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 4], bytes[off + 5]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 6], bytes[off + 7]])),
    ]
}

fn read_rg16f(bytes: &[u8], row_pitch: usize, x: u32, y: u32) -> [f32; 2] {
    let off = y as usize * row_pitch + x as usize * 4;
    [
        f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])),
    ]
}

fn assert_rgba_tol(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} mismatch actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
}

fn assert_f32_tol(actual: f32, expected: f32, tol: f32, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: float mismatch actual={actual} expected={expected} (tol={tol})"
    );
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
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

    assert_eq!(
        exec.recycled_slab_stats(),
        (0, 0),
        "{label}: recycled slab leak"
    );
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked byte leak"
    );
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry628 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires
    );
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
fn entry628_srgb_rtv_and_srv_roundtrip() {
    let _guard = gpu_test_lock();
    let Some((mut exec, device_name, cache_dir)) = open_executor("srgb_roundtrip") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    let row_pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(row_pitch * H);

    let vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    VSOut o;
    o.uv = p;
    o.pos = float4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
    return o;
}
"#;
    let ps_write_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PSIn i) : SV_Target0 {
    return float4(0.21404, 0.5, 0.05, 1.0);
}
"#;
    let ps_sample_hlsl = r#"
Texture2D<float4> g_srgb : register(t0);
SamplerState g_samp : register(s0);
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PSIn i) : SV_Target0 {
    return g_srgb.SampleLevel(g_samp, i.uv, 0.0);
}
"#;

    let (vs_spv, vs_binds) = compile_hlsl_opt("entry628_srgb_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_write_spv, ps_write_binds) = compile_hlsl_opt(
        "entry628_srgb_write_ps",
        ps_write_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_sample_spv, ps_sample_binds) = compile_hlsl_opt(
        "entry628_srgb_sample_ps",
        ps_sample_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_t0 = find_binding(&ps_sample_binds, 1, 0);
    let b_s0 = find_binding(&ps_sample_binds, 3, 0);

    const ID_SRGB_RT: u64 = 628_101;
    const ID_LIN_RT: u64 = 628_102;
    const ID_RB_SRGB: u64 = 628_103;
    const ID_RB_LIN: u64 = 628_104;
    const ID_PSO_WRITE: u64 = 628_110;
    const ID_PSO_SAMPLE: u64 = 628_111;

    let resources = vec![
        make_tex2d_spec(
            ID_SRGB_RT,
            W,
            H,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            false,
            true,
        ),
        make_tex2d_spec(ID_LIN_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB_SRGB, rb_bytes, false, true),
        make_buffer_spec(ID_RB_LIN, rb_bytes, false, true),
    ];

    let mut write_binds = vs_binds.clone();
    write_binds.extend(ps_write_binds);
    let mut sample_binds = vs_binds;
    sample_binds.extend(ps_sample_binds);

    let pso_write = make_gfx_pso(
        ID_PSO_WRITE,
        vs_spv.clone(),
        Some(ps_write_spv),
        write_binds,
        &[DXGI_FORMAT_R8G8B8A8_UNORM_SRGB],
    );
    let pso_sample = make_gfx_pso(
        ID_PSO_SAMPLE,
        vs_spv,
        Some(ps_sample_spv),
        sample_binds,
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
    );

    let sample_slots = vec![
        srv_slot(
            b_t0,
            SHADER_STAGE_PIXEL_BIT,
            ID_SRGB_RT,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        ),
        point_clamp_sampler_slot(b_s0, SHADER_STAGE_PIXEL_BIT),
    ];

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_SRGB_RT,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_SRGB_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_SRGB_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO_WRITE,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_SRGB_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SRGB,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: ID_SRGB_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_SRGB_RT,
            before: D3D12_RESOURCE_STATE_COPY_SOURCE,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_LIN_RT,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_LIN_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_LIN_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO_SAMPLE,
            bindings: sample_slots,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_LIN_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_LIN,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: ID_LIN_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (ID_RB_SRGB, rb_bytes as usize),
                (ID_RB_LIN, rb_bytes as usize),
            ],
            &[pso_write, pso_sample],
            &[],
            &cmds,
            None,
        )
        .expect("execute srgb_roundtrip");
    assert_eq!(batch.draw_calls, 2);

    let srgb_raw = find_rb(&batch.readback_buffers, ID_RB_SRGB);
    let lin_raw = find_rb(&batch.readback_buffers, ID_RB_LIN);

    // Hardware sRGB encode: [0.21404, 0.5, 0.05, 1.0] -> ~[127, 188, 64, 255]
    // Hardware sRGB decode: ~[55, 128, 13, 255]
    let exp_srgb = [127u8, 188, 64, 255];
    let exp_lin = [55u8, 128, 13, 255];
    for y in [4u32, 16, 28] {
        for x in [4u32, 16, 28] {
            let p_srgb = read_rgba8(srgb_raw, row_pitch as usize, x, y);
            let p_lin = read_rgba8(lin_raw, row_pitch as usize, x, y);
            assert_rgba_tol(p_srgb, exp_srgb, 2, &format!("srgb_encoded ({x},{y})"));
            assert_rgba_tol(p_lin, exp_lin, 2, &format!("srgb_decoded ({x},{y})"));
        }
    }

    let sample_srgb = read_rgba8(srgb_raw, row_pitch as usize, 16, 16);
    let sample_lin = read_rgba8(lin_raw, row_pitch as usize, 16, 16);
    eprintln!(
        "[entry628 PASS] srgb_roundtrip on `{device_name}`: encoded={sample_srgb:?} decoded={sample_lin:?}"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_SRGB_RT, ID_LIN_RT, ID_RB_SRGB, ID_RB_LIN],
        "srgb_roundtrip",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry628_mixed_format_mrt4() {
    let _guard = gpu_test_lock();
    let Some((mut exec, device_name, cache_dir)) = open_executor("mixed_mrt4") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    let pitch_4b = aligned_pitch(W * 4);
    let pitch_8b = aligned_pitch(W * 8);
    let rb_4b_bytes = u64::from(pitch_4b * H);
    let rb_8b_bytes = u64::from(pitch_8b * H);

    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return float4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
}
"#;
    let ps_hlsl = r#"
struct PSOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    uint   rt2 : SV_Target2;
    float2 rt3 : SV_Target3;
};
PSOut main(float4 pos : SV_Position) {
    PSOut o;
    o.rt0 = float4(0.25, 0.5, 0.75, 1.0);
    o.rt1 = float4(2.5, 0.25, -0.5, 4.0);
    o.rt2 = 0x12345678u;
    o.rt3 = float2(1.5, 0.125);
    return o;
}
"#;

    let (vs_spv, vs_binds) = compile_hlsl_opt("entry628_mrt4_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_binds) = compile_hlsl_opt(
        "entry628_mrt4_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut binds = vs_binds;
    binds.extend(ps_binds);

    const ID_RT0: u64 = 628_201;
    const ID_RT1: u64 = 628_202;
    const ID_RT2: u64 = 628_203;
    const ID_RT3: u64 = 628_204;
    const ID_RB0: u64 = 628_205;
    const ID_RB1: u64 = 628_206;
    const ID_RB2: u64 = 628_207;
    const ID_RB3: u64 = 628_208;
    const ID_PSO: u64 = 628_210;

    let resources = vec![
        make_tex2d_spec(ID_RT0, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(ID_RT1, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, false, true),
        make_tex2d_spec(ID_RT2, W, H, DXGI_FORMAT_R32_UINT, false, true),
        make_tex2d_spec(ID_RT3, W, H, DXGI_FORMAT_R16G16_FLOAT, false, true),
        make_buffer_spec(ID_RB0, rb_4b_bytes, false, true),
        make_buffer_spec(ID_RB1, rb_8b_bytes, false, true),
        make_buffer_spec(ID_RB2, rb_4b_bytes, false, true),
        make_buffer_spec(ID_RB3, rb_4b_bytes, false, true),
    ];

    let pso = make_gfx_pso(
        ID_PSO,
        vs_spv,
        Some(ps_spv),
        binds,
        &[
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R32_UINT,
            DXGI_FORMAT_R16G16_FLOAT,
        ],
    );

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT0,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT1,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT2,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT3,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT0,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT3,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(ID_RT0, 0),
                D3d12ExecRenderTarget::mip(ID_RT1, 0),
                D3d12ExecRenderTarget::mip(ID_RT2, 0),
                D3d12ExecRenderTarget::mip(ID_RT3, 0),
            ],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT0,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT1,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT2,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT3,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB0,
            dst_offset: 0,
            row_pitch: pitch_4b,
            width: W,
            height: H,
            src_tex_id: ID_RT0,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB1,
            dst_offset: 0,
            row_pitch: pitch_8b,
            width: W,
            height: H,
            src_tex_id: ID_RT1,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB2,
            dst_offset: 0,
            row_pitch: pitch_4b,
            width: W,
            height: H,
            src_tex_id: ID_RT2,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB3,
            dst_offset: 0,
            row_pitch: pitch_4b,
            width: W,
            height: H,
            src_tex_id: ID_RT3,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (ID_RB0, rb_4b_bytes as usize),
                (ID_RB1, rb_8b_bytes as usize),
                (ID_RB2, rb_4b_bytes as usize),
                (ID_RB3, rb_4b_bytes as usize),
            ],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute mixed_mrt4");
    assert_eq!(batch.draw_calls, 1);

    let rb0 = find_rb(&batch.readback_buffers, ID_RB0);
    let rb1 = find_rb(&batch.readback_buffers, ID_RB1);
    let rb2 = find_rb(&batch.readback_buffers, ID_RB2);
    let rb3 = find_rb(&batch.readback_buffers, ID_RB3);

    for y in [4u32, 16, 28] {
        for x in [4u32, 16, 28] {
            let p0 = read_rgba8(rb0, pitch_4b as usize, x, y);
            assert_rgba_tol(p0, [64, 128, 191, 255], 1, &format!("rt0 rgba8 ({x},{y})"));

            let p1 = read_rgba16f(rb1, pitch_8b as usize, x, y);
            assert_f32_tol(p1[0], 2.5, 1e-3, &format!("rt1.r ({x},{y})"));
            assert_f32_tol(p1[1], 0.25, 1e-3, &format!("rt1.g ({x},{y})"));
            assert_f32_tol(p1[2], -0.5, 1e-3, &format!("rt1.b ({x},{y})"));
            assert_f32_tol(p1[3], 4.0, 1e-3, &format!("rt1.a ({x},{y})"));

            let p2 = read_u32(rb2, pitch_4b as usize, x, y);
            assert_eq!(
                p2, 0x1234_5678,
                "rt2 r32_uint ({x},{y}): got 0x{p2:08x} expected 0x12345678"
            );

            let p3 = read_rg16f(rb3, pitch_4b as usize, x, y);
            assert_f32_tol(p3[0], 1.5, 1e-3, &format!("rt3.r ({x},{y})"));
            assert_f32_tol(p3[1], 0.125, 1e-3, &format!("rt3.g ({x},{y})"));
        }
    }

    eprintln!(
        "[entry628 PASS] mixed_mrt4 on `{device_name}`: RGBA8 + RGBA16F HDR + R32_UINT(0x12345678) + RG16F exact"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_RT0, ID_RT1, ID_RT2, ID_RT3, ID_RB0, ID_RB1, ID_RB2, ID_RB3,
        ],
        "mixed_mrt4",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry628_draw_indirect_count_buffer() {
    let _guard = gpu_test_lock();
    let Some((mut exec, device_name, cache_dir)) = open_executor("draw_indirect_count") else {
        return;
    };

    const W: u32 = 96;
    const H: u32 = 32;
    let row_pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(row_pitch * H);

    // Drive 3 vertical strips (left/middle/right) using first_vertex = 0, 6, 12.
    // Each draw emits a 2-triangle quad covering its exact 1/3 NDC column.
    let vs_quad_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(uint vid : SV_VertexID) {
    uint strip = vid / 6;
    uint corner = vid % 6;
    float x0 = -1.0 + float(strip) * (2.0 / 3.0);
    float x1 = x0 + (2.0 / 3.0);
    float2 p;
    if (corner == 0 || corner == 3) {
        p = float2(x0, -1.0);
    } else if (corner == 1) {
        p = float2(x1, -1.0);
    } else if (corner == 2 || corner == 4) {
        p = float2(x1, 1.0);
    } else {
        p = float2(x0, 1.0);
    }
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    if (strip == 0) {
        o.col = float4(1.0, 0.0, 0.0, 1.0);
    } else if (strip == 1) {
        o.col = float4(0.0, 1.0, 0.0, 1.0);
    } else {
        o.col = float4(0.0, 0.0, 1.0, 1.0);
    }
    return o;
}
"#;
    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn i) : SV_Target0 {
    return i.col;
}
"#;

    let (vs_spv, vs_binds) =
        compile_hlsl_opt("entry628_indirect_vs", vs_quad_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_binds) = compile_hlsl_opt(
        "entry628_indirect_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut binds = vs_binds;
    binds.extend(ps_binds);

    // 3 DrawIndirect records (vertex_count, instance_count, first_vertex, first_instance).
    let draw_cmds: [[u32; 4]; 3] = [
        [6, 1, 0, 0],  // strip 0 (left): red
        [6, 1, 6, 1],  // strip 1 (middle): green
        [6, 1, 12, 2], // strip 2 (right): blue (skipped by CountBuffer = 2)
    ];
    let mut arg_bytes = Vec::with_capacity(48);
    for rec in draw_cmds {
        for word in rec {
            arg_bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    let cnt_bytes = 2u32.to_le_bytes().to_vec();

    const ID_RT: u64 = 628_301;
    const ID_RB: u64 = 628_302;
    const ID_ARG_BUF: u64 = 628_303;
    const ID_CNT_BUF: u64 = 628_304;
    const ID_PSO: u64 = 628_310;

    let resources = vec![
        make_tex2d_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB, rb_bytes, false, true),
        make_buffer_spec(ID_ARG_BUF, arg_bytes.len() as u64, true, false),
        make_buffer_spec(ID_CNT_BUF, cnt_bytes.len() as u64, true, false),
    ];
    let uploads = vec![
        (ID_ARG_BUF, arg_bytes.as_slice()),
        (ID_CNT_BUF, cnt_bytes.as_slice()),
    ];

    let pso = make_gfx_pso(
        ID_PSO,
        vs_spv,
        Some(ps_spv),
        binds,
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
    );

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_ARG_BUF,
            before: 0,
            after: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_CNT_BUF,
            before: 0,
            after: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawIndirect {
            pso_id: ID_PSO,
            bindings: Vec::new(),
            arg_buf_id: ID_ARG_BUF,
            arg_offset: 0,
            count_buf_id: Some(ID_CNT_BUF),
            count_offset: 0,
            max_count: 3,
            stride: 16,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(ID_RB, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute draw_indirect_count");
    let pixels = find_rb(&batch.readback_buffers, ID_RB);

    // Strip 0 (left [0..32)) drawn red.
    for y in [4u32, 16, 28] {
        for x in [4u32, 16, 28] {
            let p = read_rgba8(pixels, row_pitch as usize, x, y);
            assert_rgba_tol(p, [255, 0, 0, 255], 0, &format!("strip0_left ({x},{y})"));
        }
    }
    // Strip 1 (middle [32..64)) drawn green.
    for y in [4u32, 16, 28] {
        for x in [36u32, 48, 60] {
            let p = read_rgba8(pixels, row_pitch as usize, x, y);
            assert_rgba_tol(p, [0, 255, 0, 255], 0, &format!("strip1_mid ({x},{y})"));
        }
    }
    // Strip 2 (right [64..96)) MUST remain clear black because CountBuffer = 2.
    for y in [4u32, 16, 28] {
        for x in [68u32, 80, 92] {
            let p = read_rgba8(pixels, row_pitch as usize, x, y);
            assert_rgba_tol(p, [0, 0, 0, 255], 0, &format!("strip2_right ({x},{y})"));
        }
    }

    eprintln!(
        "[entry628 PASS] draw_indirect_count on `{device_name}`: left=red middle=green right=clear (CountBuffer=2/3)"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_RT, ID_RB, ID_ARG_BUF, ID_CNT_BUF],
        "draw_indirect_count",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
