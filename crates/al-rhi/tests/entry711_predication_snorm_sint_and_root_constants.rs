//! Entry #711: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. GPU Binary-Occlusion Query -> `SetPredication` (`EQUAL_ZERO` + `NOT_EQUAL_ZERO`):
//!    Renders an opaque depth blocker at `z = 0.2`, runs two `BINARY_OCCLUSION` queries
//!    (slot 0 behind the blocker at `z = 0.8` -> occluded `0`; slot 1 in front at `z = 0.1`
//!    -> visible `1`), resolves both results to a GPU predicate buffer, then issues 4
//!    predicated colored-tile draws testing both `EQUAL_ZERO` and `NOT_EQUAL_ZERO` on both
//!    slots plus an unpredicated center draw after `SetPredication(None)`. Verifies exact
//!    predicate buffer words (`[0, 1]`) and exact rendered vs skipped tile colors on readback.
//! 2. Signed Normalized (`R16G16B16A16_SNORM` + `R8G8B8A8_SNORM`) Render Targets and
//!    `R16G16B16A16_SINT` Compute UAV Read/Write:
//!    Clears both `SNORM` render targets to `[0.5, -0.5, -1.0, 1.0]` and draws a centered
//!    quad outputting `(-1.0, -0.5, 0.5, 1.0)`, verifying negative and positive values are
//!    preserved in both clear and draw paths without clamping to zero. Then runs a compute
//!    pass writing signed 16-bit integers (including `(-32768, -12345, 0, 32767)`) to an
//!    `RWTexture2D<int4>` (`R16G16B16A16_SINT`), reads them back via both a second compute
//!    pass into an `RWStructuredBuffer<int4>` and direct texture copy, and asserts bit-exact
//!    signed values across every texel.
//! 3. Dynamic 32-Bit Root Constants Across 8 Consecutive Draws and 8 Consecutive Compute
//!    Dispatches in One Command List:
//!    Issues 8 back-to-back graphics draws updating `InlineConstants` (`SetGraphicsRoot32BitConstants`)
//!    with distinct NDC tile rect, XOR-encoded RGBA color, and XOR tag using one PSO and one
//!    static unit-quad vertex buffer, plus 8 back-to-back compute dispatches updating
//!    `InlineConstants` (`SetComputeRoot32BitConstants`) writing distinct slices of one
//!    `RWStructuredBuffer`. Verifies all 8 graphics tiles and all 8 compute slices match the
//!    CPU reference with zero leakage or aliasing.
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_TYPE_BINARY_OCCLUSION, PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_SNORM: u32 = 13;
const DXGI_FORMAT_R16G16B16A16_SINT: u32 = 14;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_SNORM: u32 = 31;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_PREDICATION: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const D3D12_PREDICATION_OP_EQUAL_ZERO: u32 = 0;
const D3D12_PREDICATION_OP_NOT_EQUAL_ZERO: u32 = 1;

struct AdapterCaps {
    device_name: String,
    conditional_rendering: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry711")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry711_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry711 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        conditional_rendering: vk_dev.supports_conditional_rendering(),
    };
    eprintln!(
        "[entry711] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} cond_render={}",
        caps.device_name, info.vendor_id, info.device_id, caps.conditional_rendering,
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

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        out.extend_from_slice(list);
    }
    out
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
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
    depth_state: Option<(bool, u32)>,
) -> D3d12ExecGraphicsPsoSpec {
    let (depth_enable, depth_write, depth_func) = match depth_state {
        Some((write, func)) => (true, write, func),
        None => (false, false, D3D12_COMPARISON_FUNC_ALWAYS),
    };
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings,
        vs_inputs: vec![("POSITION".to_string(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write,
        depth_func,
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

fn barrier_cmd(resource_id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id,
        before,
        after,
    }
}

fn quad_verts(x0: f32, y0: f32, x1: f32, y1: f32, z: f32) -> [[f32; 3]; 6] {
    [
        [x0, y0, z],
        [x1, y0, z],
        [x1, y1, z],
        [x0, y0, z],
        [x1, y1, z],
        [x0, y1, z],
    ]
}

fn verts_to_bytes(verts: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(verts.len() * 12);
    for v in verts {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_snorm8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [i8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [
        bytes[off] as i8,
        bytes[off + 1] as i8,
        bytes[off + 2] as i8,
        bytes[off + 3] as i8,
    ]
}

fn read_i16x4(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [i16; 4] {
    let off = y as usize * pitch + x as usize * 8;
    [
        i16::from_le_bytes([bytes[off], bytes[off + 1]]),
        i16::from_le_bytes([bytes[off + 2], bytes[off + 3]]),
        i16::from_le_bytes([bytes[off + 4], bytes[off + 5]]),
        i16::from_le_bytes([bytes[off + 6], bytes[off + 7]]),
    ]
}

fn read_i32x4(bytes: &[u8], offset: usize) -> [i32; 4] {
    [
        i32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]),
        i32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]),
        i32::from_le_bytes([
            bytes[offset + 8],
            bytes[offset + 9],
            bytes[offset + 10],
            bytes[offset + 11],
        ]),
        i32::from_le_bytes([
            bytes[offset + 12],
            bytes[offset + 13],
            bytes[offset + 14],
            bytes[offset + 15],
        ]),
    ]
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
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
        "[entry711 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
fn entry711_binary_occlusion_predication_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("binary_occ_pred") else {
        panic!("expected a working Vulkan adapter (RTX 4060 Ti or Lavapipe)");
    };
    assert!(
        caps.conditional_rendering,
        "adapter `{}` must support conditional rendering for predication test",
        caps.device_name
    );

    const W: u32 = 64;
    const H: u32 = 64;
    const QH_OCC: u64 = 7110;
    const PSO_DEPTH: u64 = 7111;
    const PSO_COLOR: u64 = 7112;

    const VB_ID: u64 = 71101;
    const CBV_ID: u64 = 71102;
    const RT_ID: u64 = 71103;
    const DSV_ID: u64 = 71104;
    const PRED_BUF_ID: u64 = 71105;
    const PRED_RB_ID: u64 = 71106;
    const RT_RB_ID: u64 = 71107;

    let vs_hlsl = r#"
float4 main(float3 pos : POSITION) : SV_POSITION {
    return float4(pos, 1.0);
}
"#;
    let ps_hlsl = r#"
cbuffer ColorCb : register(b0) {
    float4 u_color;
};
float4 main() : SV_TARGET {
    return u_color;
}
"#;
    let (vs_spv, _) = compile_hlsl_opt("e711_pred_vs.hlsl", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e711_pred_ps.hlsl",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let cbv_slot = find_binding(&ps_bindings, 0, 0);

    let pso_depth = default_gfx_pso(
        PSO_DEPTH,
        vs_spv.clone(),
        None,
        vec![],
        0,
        DXGI_FORMAT_D32_FLOAT,
        Some((true, D3D12_COMPARISON_FUNC_LESS)),
    );
    let pso_color = default_gfx_pso(
        PSO_COLOR,
        vs_spv,
        Some(ps_spv),
        ps_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        None,
    );

    let mut verts = Vec::new();
    // 0..6: opaque depth blocker centered at z = 0.2
    verts.extend(quad_verts(-0.5, -0.5, 0.5, 0.5, 0.2));
    // 6..12: occluded test quad behind blocker at z = 0.8 (query slot 0 -> 0)
    verts.extend(quad_verts(-0.25, -0.25, 0.25, 0.25, 0.8));
    // 12..18: visible test quad in front of blocker at z = 0.1 (query slot 1 -> 1)
    verts.extend(quad_verts(-0.25, -0.25, 0.25, 0.25, 0.1));
    // 18..24: Q0 top-left (red)
    verts.extend(quad_verts(-1.0, 0.0, 0.0, 1.0, 0.0));
    // 24..30: Q1 top-right (green)
    verts.extend(quad_verts(0.0, 0.0, 1.0, 1.0, 0.0));
    // 30..36: Q2 bottom-left (blue)
    verts.extend(quad_verts(-1.0, -1.0, 0.0, 0.0, 0.0));
    // 36..42: Q3 bottom-right (yellow)
    verts.extend(quad_verts(0.0, -1.0, 1.0, 0.0, 0.0));
    // 42..48: center unpredicated patch (white)
    verts.extend(quad_verts(-0.25, -0.25, 0.25, 0.25, 0.0));
    let vb_bytes = verts_to_bytes(&verts);

    let colors: [[f32; 4]; 5] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
    ];
    let mut cbv_bytes = vec![0u8; 5 * 256];
    for (i, c) in colors.iter().enumerate() {
        let base = i * 256;
        for (ch, val) in c.iter().enumerate() {
            cbv_bytes[base + ch * 4..base + ch * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    let pitch = aligned_pitch(W * 4);
    let rt_rb_bytes = u64::from(pitch) * u64::from(H);
    let resources = [
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(CBV_ID, cbv_bytes.len() as u64, true, false),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(DSV_ID, W, H, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(PRED_BUF_ID, 32, false, false),
        make_buffer_spec(PRED_RB_ID, 32, false, true),
        make_buffer_spec(RT_RB_ID, rt_rb_bytes, false, true),
    ];

    exec.create_query_heap(QH_OCC, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 2)
        .expect("create occlusion query heap");

    let clear_rgba = [16u8, 24u8, 32u8, 255u8];
    let mut cmds = vec![
        barrier_cmd(
            DSV_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearDsv {
            resource_id: DSV_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![],
            dsv: Some(D3d12ExecRenderTarget::mip(DSV_ID, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
        // Draw depth blocker at z = 0.2
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: vec![],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Query slot 0: behind blocker (z = 0.8) -> occluded (0)
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: vec![],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 0,
        },
        // Query slot 1: in front of blocker (z = 0.1) -> visible (1)
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 1,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: vec![],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 1,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            start_index: 0,
            num_queries: 2,
            dst_res_id: PRED_BUF_ID,
            aligned_dst_offset: 0,
        },
        barrier_cmd(
            PRED_BUF_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PREDICATION,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(clear_rgba[0]) / 255.0,
                f32::from(clear_rgba[1]) / 255.0,
                f32::from(clear_rgba[2]) / 255.0,
                1.0,
            ],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
    ];

    let pred_cases = [
        (0u64, D3D12_PREDICATION_OP_EQUAL_ZERO),
        (8u64, D3D12_PREDICATION_OP_EQUAL_ZERO),
        (0u64, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO),
        (8u64, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO),
    ];
    for (q, (pred_off, pred_op)) in pred_cases.into_iter().enumerate() {
        cmds.push(D3d12ExecCommand::SetPredication {
            buffer_res_id: PRED_BUF_ID,
            offset: pred_off,
            op: pred_op,
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_COLOR,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cbv_slot,
                kind: 0,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: CBV_ID,
                    offset: (q as u64) * 256,
                    size: 256,
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18 + (q as u32) * 6,
            first_instance: 0,
        });
    }

    // Clear predication and draw white center patch unconditionally.
    cmds.push(D3d12ExecCommand::SetPredication {
        buffer_res_id: 0,
        offset: 0,
        op: 0,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_COLOR,
        bindings: vec![D3d12ExecBoundSlot {
            spirv_binding: cbv_slot,
            kind: 0,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: CBV_ID,
                offset: 4 * 256,
                size: 256,
            },
        }],
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 42,
        first_instance: 0,
    });

    cmds.push(barrier_cmd(
        PRED_BUF_ID,
        D3D12_RESOURCE_STATE_PREDICATION,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: PRED_RB_ID,
        dst_offset: 0,
        src_id: PRED_BUF_ID,
        src_offset: 0,
        num_bytes: 16,
    });
    cmds.push(barrier_cmd(
        RT_ID,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RT_RB_ID,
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
            &[(VB_ID, vb_bytes.as_slice()), (CBV_ID, cbv_bytes.as_slice())],
            &[(PRED_RB_ID, 32), (RT_RB_ID, rt_rb_bytes as usize)],
            &[pso_depth, pso_color],
            &[],
            &cmds,
            None,
        )
        .expect("entry711 binary occlusion predication batch");
    assert_eq!(batch.draw_calls, 8);

    let pred_rb = find_rb(&batch.readback_buffers, PRED_RB_ID);
    let slot0 = read_u64(pred_rb, 0);
    let slot1 = read_u64(pred_rb, 8);
    assert_eq!(
        slot0, 0,
        "query slot 0 (behind blocker) must normalize to 0"
    );
    assert_eq!(
        slot1, 1,
        "query slot 1 (in front of blocker) must normalize to 1"
    );

    let img = find_rb(&batch.readback_buffers, RT_RB_ID);
    let rp = pitch as usize;
    let checks: [(u32, u32, [u8; 4], &str); 5] = [
        (10, 10, clear_rgba, "Q0 EQUAL_ZERO slot0=0 (skipped)"),
        (54, 10, [0, 255, 0, 255], "Q1 EQUAL_ZERO slot1=1 (drawn)"),
        (
            10,
            54,
            [0, 0, 255, 255],
            "Q2 NOT_EQUAL_ZERO slot0=0 (drawn)",
        ),
        (54, 54, clear_rgba, "Q3 NOT_EQUAL_ZERO slot1=1 (skipped)"),
        (32, 32, [255, 255, 255, 255], "center predication cleared"),
    ];
    for (x, y, expected, label) in checks {
        let actual = read_rgba8(img, rp, x, y);
        assert_eq!(actual, expected, "{label}: pixel ({x}, {y}) mismatch");
    }

    eprintln!(
        "[entry711 PASS] binary_occlusion_predication on `{}`: pred=[{slot0}, {slot1}], all 5 tiles exact",
        caps.device_name
    );

    exec.destroy_query_heap(QH_OCC);
    cleanup_and_check_leaks(
        &mut exec,
        &[
            VB_ID,
            CBV_ID,
            RT_ID,
            DSV_ID,
            PRED_BUF_ID,
            PRED_RB_ID,
            RT_RB_ID,
        ],
        "binary_occlusion_predication",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry711_snorm_rt_and_sint_uav_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("snorm_sint") else {
        panic!("expected a working Vulkan adapter (RTX 4060 Ti or Lavapipe)");
    };

    const RT_W: u32 = 32;
    const RT_H: u32 = 32;
    const UAV_W: u32 = 16;
    const UAV_H: u32 = 16;

    const PSO_SNORM16: u64 = 7121;
    const PSO_SNORM8: u64 = 7122;
    const PSO_CS_WRITE: u64 = 7123;
    const PSO_CS_READ: u64 = 7124;

    const VB_ID: u64 = 71201;
    const RT_SNORM16_ID: u64 = 71202;
    const RT_SNORM8_ID: u64 = 71203;
    const RB_SNORM16_ID: u64 = 71204;
    const RB_SNORM8_ID: u64 = 71205;
    const UAV_SINT_ID: u64 = 71206;
    const SBUF_SINT_ID: u64 = 71207;
    const RB_UAV_TEX_ID: u64 = 71208;
    const RB_SBUF_ID: u64 = 71209;

    let vs_hlsl = r#"
float4 main(float3 pos : POSITION) : SV_POSITION {
    return float4(pos, 1.0);
}
"#;
    let ps_hlsl = r#"
float4 main() : SV_TARGET {
    return float4(-1.0, -0.5, 0.5, 1.0);
}
"#;
    let cs_write_hlsl = r#"
RWTexture2D<int4> g_tex : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    int x = int(dtid.x);
    int y = int(dtid.y);
    int idx = x + y * 16;
    int r = -32768 + idx;
    int g = -12345 + (x * 17 - y * 31);
    int b = (x == 0 && y == 0) ? 0 : (x - 8) * 1000;
    int a = 32767 - idx;
    g_tex[dtid.xy] = int4(r, g, b, a);
}
"#;
    let cs_read_hlsl = r#"
RWTexture2D<int4> g_tex : register(u0);
RWStructuredBuffer<int4> g_out : register(u1);
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x + dtid.y * 16u;
    g_out[idx] = g_tex[dtid.xy];
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e711_snorm_vs.hlsl", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e711_snorm_ps.hlsl",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_w_spv, cs_w_bindings) =
        compile_hlsl_opt("e711_sint_write.hlsl", cs_write_hlsl, "main", "cs_5_0", 0);
    let (cs_r_spv, cs_r_bindings) =
        compile_hlsl_opt("e711_sint_read.hlsl", cs_read_hlsl, "main", "cs_5_0", 0);

    let w_uav_slot = find_binding(&cs_w_bindings, 10, 0);
    let r_uav_slot = find_binding(&cs_r_bindings, 10, 0);
    let r_sbuf_slot = find_binding(&cs_r_bindings, 4, 1);

    let pso_snorm16 = default_gfx_pso(
        PSO_SNORM16,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        vec![],
        DXGI_FORMAT_R16G16B16A16_SNORM,
        0,
        None,
    );
    let pso_snorm8 = default_gfx_pso(
        PSO_SNORM8,
        vs_spv,
        Some(ps_spv),
        vec![],
        DXGI_FORMAT_R8G8B8A8_SNORM,
        0,
        None,
    );
    let pso_cs_write = D3d12ExecComputePsoSpec {
        id: PSO_CS_WRITE,
        cs_spirv: cs_w_spv,
        bindings: cs_w_bindings,
    };
    let pso_cs_read = D3d12ExecComputePsoSpec {
        id: PSO_CS_READ,
        cs_spirv: cs_r_spv,
        bindings: cs_r_bindings,
    };

    // Centered quad spanning pixels [8..24, 8..24] on a 32x32 target.
    let vb_bytes = verts_to_bytes(&quad_verts(-0.5, -0.5, 0.5, 0.5, 0.0));

    let pitch_snorm16 = aligned_pitch(RT_W * 8);
    let rb_snorm16_bytes = u64::from(pitch_snorm16) * u64::from(RT_H);
    let pitch_snorm8 = aligned_pitch(RT_W * 4);
    let rb_snorm8_bytes = u64::from(pitch_snorm8) * u64::from(RT_H);
    let pitch_uav_sint = aligned_pitch(UAV_W * 8);
    let rb_uav_bytes = u64::from(pitch_uav_sint) * u64::from(UAV_H);
    let sbuf_bytes = u64::from(UAV_W * UAV_H) * 16;

    let resources = [
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            RT_SNORM16_ID,
            RT_W,
            RT_H,
            DXGI_FORMAT_R16G16B16A16_SNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RT_SNORM8_ID,
            RT_W,
            RT_H,
            DXGI_FORMAT_R8G8B8A8_SNORM,
            false,
            true,
        ),
        make_buffer_spec(RB_SNORM16_ID, rb_snorm16_bytes, false, true),
        make_buffer_spec(RB_SNORM8_ID, rb_snorm8_bytes, false, true),
        make_tex2d_spec(
            UAV_SINT_ID,
            UAV_W,
            UAV_H,
            DXGI_FORMAT_R16G16B16A16_SINT,
            false,
            false,
        ),
        make_buffer_spec(SBUF_SINT_ID, sbuf_bytes, false, false),
        make_buffer_spec(RB_UAV_TEX_ID, rb_uav_bytes, false, true),
        make_buffer_spec(RB_SBUF_ID, sbuf_bytes, false, true),
    ];

    let clear_snorm = [0.5_f32, -0.5_f32, -1.0_f32, 1.0_f32];
    let cmds = vec![
        // Part A: R16G16B16A16_SNORM clear + draw
        barrier_cmd(
            RT_SNORM16_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_SNORM16_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_snorm,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_SNORM16_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SNORM16,
            bindings: vec![],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_SNORM16_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_SNORM16_ID,
            dst_offset: 0,
            row_pitch: pitch_snorm16,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_SNORM16_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Part A: R8G8B8A8_SNORM clear + draw
        barrier_cmd(
            RT_SNORM8_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_SNORM8_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_snorm,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_SNORM8_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SNORM8,
            bindings: vec![],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_SNORM8_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_SNORM8_ID,
            dst_offset: 0,
            row_pitch: pitch_snorm8,
            width: RT_W,
            height: RT_H,
            src_tex_id: RT_SNORM8_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Part B: R16G16B16A16_SINT compute UAV write -> second compute pass read -> readback
        barrier_cmd(
            UAV_SINT_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_WRITE,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: w_uav_slot,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: UAV_SINT_ID,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                },
            }],
            x: 2,
            y: 2,
            z: 1,
        },
        barrier_cmd(
            UAV_SINT_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_READ,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: r_uav_slot,
                    kind: 10,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: UAV_SINT_ID,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: r_sbuf_slot,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: SBUF_SINT_ID,
                        offset: 0,
                        size: sbuf_bytes,
                    },
                },
            ],
            x: 2,
            y: 2,
            z: 1,
        },
        barrier_cmd(
            UAV_SINT_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_UAV_TEX_ID,
            dst_offset: 0,
            row_pitch: pitch_uav_sint,
            width: UAV_W,
            height: UAV_H,
            src_tex_id: UAV_SINT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            SBUF_SINT_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_SBUF_ID,
            dst_offset: 0,
            src_id: SBUF_SINT_ID,
            src_offset: 0,
            num_bytes: sbuf_bytes,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(VB_ID, vb_bytes.as_slice())],
            &[
                (RB_SNORM16_ID, rb_snorm16_bytes as usize),
                (RB_SNORM8_ID, rb_snorm8_bytes as usize),
                (RB_UAV_TEX_ID, rb_uav_bytes as usize),
                (RB_SBUF_ID, sbuf_bytes as usize),
            ],
            &[pso_snorm16, pso_snorm8],
            &[pso_cs_write, pso_cs_read],
            &cmds,
            None,
        )
        .expect("entry711 snorm_rt_and_sint_uav batch");
    assert_eq!(batch.draw_calls, 2);
    assert_eq!(batch.compute_dispatches, 2);

    // Verify R16G16B16A16_SNORM clear and drawn pixels.
    let s16 = find_rb(&batch.readback_buffers, RB_SNORM16_ID);
    let s16_clr = read_i16x4(s16, pitch_snorm16 as usize, 2, 2);
    let s16_drw = read_i16x4(s16, pitch_snorm16 as usize, 16, 16);
    let exp_s16_clr: [i16; 4] = [16384, -16384, -32767, 32767];
    let exp_s16_drw: [i16; 4] = [-32767, -16384, 16384, 32767];
    for c in 0..4 {
        assert!(
            (i32::from(s16_clr[c]) - i32::from(exp_s16_clr[c])).abs() <= 2,
            "SNORM16 clear mismatch at ch={c}: actual={s16_clr:?} expected={exp_s16_clr:?}"
        );
        assert!(
            (i32::from(s16_drw[c]) - i32::from(exp_s16_drw[c])).abs() <= 2,
            "SNORM16 draw mismatch at ch={c}: actual={s16_drw:?} expected={exp_s16_drw:?}"
        );
    }

    // Verify R8G8B8A8_SNORM clear and drawn pixels.
    let s8 = find_rb(&batch.readback_buffers, RB_SNORM8_ID);
    let s8_clr = read_snorm8(s8, pitch_snorm8 as usize, 2, 2);
    let s8_drw = read_snorm8(s8, pitch_snorm8 as usize, 16, 16);
    let exp_s8_clr: [i8; 4] = [64, -64, -127, 127];
    let exp_s8_drw: [i8; 4] = [-127, -64, 64, 127];
    for c in 0..4 {
        assert!(
            (i32::from(s8_clr[c]) - i32::from(exp_s8_clr[c])).abs() <= 1,
            "SNORM8 clear mismatch at ch={c}: actual={s8_clr:?} expected={exp_s8_clr:?}"
        );
        assert!(
            (i32::from(s8_drw[c]) - i32::from(exp_s8_drw[c])).abs() <= 1,
            "SNORM8 draw mismatch at ch={c}: actual={s8_drw:?} expected={exp_s8_drw:?}"
        );
    }

    // Verify R16G16B16A16_SINT UAV texels via BOTH direct texture copy AND second compute pass.
    let uav_tex = find_rb(&batch.readback_buffers, RB_UAV_TEX_ID);
    let sbuf = find_rb(&batch.readback_buffers, RB_SBUF_ID);
    for y in 0..UAV_H {
        for x in 0..UAV_W {
            let idx = (x + y * UAV_W) as i32;
            let xi = x as i32;
            let yi = y as i32;
            let expected_i16: [i16; 4] = [
                (-32768 + idx) as i16,
                (-12345 + (xi * 17 - yi * 31)) as i16,
                if x == 0 && y == 0 {
                    0
                } else {
                    ((xi - 8) * 1000) as i16
                },
                (32767 - idx) as i16,
            ];
            let actual_tex = read_i16x4(uav_tex, pitch_uav_sint as usize, x, y);
            assert_eq!(
                actual_tex, expected_i16,
                "R16G16B16A16_SINT texture copy mismatch at ({x}, {y})"
            );
            let expected_i32 = expected_i16.map(i32::from);
            let actual_cs = read_i32x4(sbuf, (idx as usize) * 16);
            assert_eq!(
                actual_cs, expected_i32,
                "R16G16B16A16_SINT compute pass 2 readback mismatch at ({x}, {y})"
            );
        }
    }

    eprintln!(
        "[entry711 PASS] snorm_rt_and_sint_uav on `{}`: SNORM16 clr={s16_clr:?} drw={s16_drw:?}, SNORM8 clr={s8_clr:?} drw={s8_drw:?}, SINT16 256/256 texels bit-exact",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            VB_ID,
            RT_SNORM16_ID,
            RT_SNORM8_ID,
            RB_SNORM16_ID,
            RB_SNORM8_ID,
            UAV_SINT_ID,
            SBUF_SINT_ID,
            RB_UAV_TEX_ID,
            RB_SBUF_ID,
        ],
        "snorm_rt_and_sint_uav",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry711_dynamic_root_constants_8draws_8dispatches_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("root_const_8x8") else {
        panic!("expected a working Vulkan adapter (RTX 4060 Ti or Lavapipe)");
    };

    const W: u32 = 128;
    const H: u32 = 64;
    const SLICES: u32 = 8;
    const SLICE_LEN: u32 = 16;

    const PSO_GFX: u64 = 7131;
    const PSO_CS: u64 = 7132;

    const VB_ID: u64 = 71301;
    const RT_ID: u64 = 71302;
    const RT_RB_ID: u64 = 71303;
    const SBUF_ID: u64 = 71304;
    const SBUF_RB_ID: u64 = 71305;

    let vs_hlsl = r#"
cbuffer DrawRoot : register(b0) {
    float4 u_rect;
    uint4 u_encoded_rgba;
    uint4 u_xor_tag;
};
float4 main(float3 unit_pos : POSITION) : SV_POSITION {
    float x = lerp(u_rect.x, u_rect.z, unit_pos.x);
    float y = lerp(u_rect.y, u_rect.w, unit_pos.y);
    return float4(x, y, 0.0, 1.0);
}
"#;
    let ps_hlsl = r#"
cbuffer DrawRoot : register(b0) {
    float4 u_rect;
    uint4 u_encoded_rgba;
    uint4 u_xor_tag;
};
float4 main() : SV_TARGET {
    uint4 decoded = u_encoded_rgba ^ u_xor_tag;
    return float4(decoded) / 255.0;
}
"#;
    let cs_hlsl = r#"
cbuffer CsRoot : register(b0) {
    uint4 u_p0; // slice_idx, base_val, step_val, xor_tag
    uint4 u_p1; // mul_val, add_val, check_a, check_b
};
RWStructuredBuffer<uint> g_out : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint tid = dtid.x;
    uint mixed = (u_p0.y + tid * u_p0.z) * u_p1.x + u_p1.y;
    uint tag = u_p0.w ^ (u_p1.z + u_p1.w * (tid + 1u));
    g_out[u_p0.x * 16u + tid] = mixed ^ tag;
}
"#;

    let (vs_spv, vs_bindings) = compile_hlsl_opt("e711_rc_vs.hlsl", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e711_rc_ps.hlsl",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_spv, cs_bindings) = compile_hlsl_opt("e711_rc_cs.hlsl", cs_hlsl, "main", "cs_5_0", 0);

    let vs_cbv_slot = find_binding(&vs_bindings, 0, 0);
    let ps_cbv_slot = find_binding(&ps_bindings, 0, 0);
    let cs_cbv_slot = find_binding(&cs_bindings, 0, 0);
    let cs_uav_slot = find_binding(&cs_bindings, 4, 0);

    let pso_gfx = default_gfx_pso(
        PSO_GFX,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        None,
    );
    let pso_cs = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    // Unit quad in [0..1] x [0..1] positioned dynamically by VS root constants.
    let vb_bytes = verts_to_bytes(&quad_verts(0.0, 0.0, 1.0, 1.0, 0.0));
    let pitch = aligned_pitch(W * 4);
    let rt_rb_bytes = u64::from(pitch) * u64::from(H);
    let sbuf_bytes = u64::from(SLICES * SLICE_LEN) * 4;

    let resources = [
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RT_RB_ID, rt_rb_bytes, false, true),
        make_buffer_spec(SBUF_ID, sbuf_bytes, false, false),
        make_buffer_spec(SBUF_RB_ID, sbuf_bytes, false, true),
    ];

    let tile_colors: [[u8; 4]; 8] = [
        [240, 32, 48, 255],
        [48, 224, 64, 255],
        [36, 96, 248, 255],
        [244, 212, 28, 255],
        [220, 44, 200, 255],
        [24, 220, 228, 255],
        [248, 128, 20, 255],
        [168, 196, 232, 255],
    ];
    let tile_xors: [[u32; 4]; 8] = [
        [0x5A, 0xA5, 0x3C, 0xC3],
        [0x91, 0x2E, 0x77, 0x4B],
        [0xDE, 0x61, 0x8F, 0x19],
        [0x33, 0xCC, 0x55, 0xAA],
        [0x71, 0xE2, 0x13, 0x84],
        [0xB7, 0x42, 0xD9, 0x68],
        [0x0F, 0xF0, 0x66, 0x99],
        [0xC5, 0x3A, 0x27, 0xD8],
    ];

    let mut cmds = vec![
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [5.0 / 255.0, 10.0 / 255.0, 15.0 / 255.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
    ];

    // 8 consecutive graphics draws with distinct tile rect + XOR-encoded RGBA + XOR tag.
    for i in 0..8usize {
        let col = (i % 4) as f32;
        let row = (i / 4) as f32;
        let x0 = -1.0 + col * 0.5;
        let x1 = x0 + 0.5;
        let y1 = 1.0 - row * 1.0;
        let y0 = y1 - 1.0;
        let rgba = tile_colors[i];
        let xtag = tile_xors[i];
        let words = vec![
            x0.to_bits(),
            y0.to_bits(),
            x1.to_bits(),
            y1.to_bits(),
            u32::from(rgba[0]) ^ xtag[0],
            u32::from(rgba[1]) ^ xtag[1],
            u32::from(rgba[2]) ^ xtag[2],
            u32::from(rgba[3]) ^ xtag[3],
            xtag[0],
            xtag[1],
            xtag[2],
            xtag[3],
        ];
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: vs_cbv_slot,
                    kind: 0,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: words.clone(),
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ps_cbv_slot,
                    kind: 0,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants { words },
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    // 8 consecutive compute dispatches targeting distinct slices of one RWStructuredBuffer.
    let mut cs_params: [[u32; 8]; 8] = [[0; 8]; 8];
    for (s, slot) in cs_params.iter_mut().enumerate() {
        let su = s as u32;
        let params = [
            su,
            1000 * (su + 1),
            13 + su * 7,
            0xA500_0000 ^ (su.wrapping_mul(0x0101_0305)),
            3 + su * 2,
            17 + su * 31,
            0x1234_5678u32.wrapping_add(su * 0x1111_2223),
            0x9E37_79B9u32.wrapping_add(su * 5),
        ];
        *slot = params;
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_cbv_slot,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: params.to_vec(),
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_uav_slot,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: SBUF_ID,
                        offset: 0,
                        size: sbuf_bytes,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        });
    }

    cmds.push(barrier_cmd(
        RT_ID,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RT_RB_ID,
        dst_offset: 0,
        row_pitch: pitch,
        width: W,
        height: H,
        src_tex_id: RT_ID,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(barrier_cmd(
        SBUF_ID,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: SBUF_RB_ID,
        dst_offset: 0,
        src_id: SBUF_ID,
        src_offset: 0,
        num_bytes: sbuf_bytes,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[(VB_ID, vb_bytes.as_slice())],
            &[
                (RT_RB_ID, rt_rb_bytes as usize),
                (SBUF_RB_ID, sbuf_bytes as usize),
            ],
            &[pso_gfx],
            &[pso_cs],
            &cmds,
            None,
        )
        .expect("entry711 dynamic_root_constants batch");
    assert_eq!(batch.draw_calls, 8);
    assert_eq!(batch.compute_dispatches, 8);

    // Verify all 8 graphics tiles (center + 4 inner corners per tile).
    let img = find_rb(&batch.readback_buffers, RT_RB_ID);
    let rp = pitch as usize;
    for (i, expected) in tile_colors.iter().enumerate() {
        let tx = (i % 4) as u32 * 32;
        let ty = (i / 4) as u32 * 32;
        for (ox, oy) in [(4, 4), (27, 4), (4, 27), (27, 27), (16, 16)] {
            let actual = read_rgba8(img, rp, tx + ox, ty + oy);
            assert_eq!(
                actual,
                *expected,
                "tile {i} sample ({}, {}) mismatch (possible root constant leak)",
                tx + ox,
                ty + oy
            );
        }
    }

    // Verify all 8 compute slices (128 u32 words total).
    let sbuf = find_rb(&batch.readback_buffers, SBUF_RB_ID);
    for (s, p) in cs_params.iter().enumerate() {
        for tid in 0..SLICE_LEN {
            let mixed = p[1]
                .wrapping_add(tid.wrapping_mul(p[2]))
                .wrapping_mul(p[4])
                .wrapping_add(p[5]);
            let tag = p[3] ^ p[6].wrapping_add(p[7].wrapping_mul(tid + 1));
            let expected = mixed ^ tag;
            let word_idx = s * SLICE_LEN as usize + tid as usize;
            let actual = read_u32(sbuf, word_idx * 4);
            assert_eq!(
                actual, expected,
                "compute slice {s} tid={tid} mismatch: actual=0x{actual:08x} expected=0x{expected:08x}"
            );
        }
    }

    eprintln!(
        "[entry711 PASS] dynamic_root_constants_8draws_8dispatches on `{}`: 8/8 tiles and 128/128 compute words exact",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[VB_ID, RT_ID, RT_RB_ID, SBUF_ID, SBUF_RB_ID],
        "dynamic_root_constants_8draws_8dispatches",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
