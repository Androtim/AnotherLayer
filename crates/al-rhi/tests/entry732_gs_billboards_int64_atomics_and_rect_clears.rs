//! Entry #732: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Geometry Shader `POINT` -> `TRIANGLE_STRIP` Billboard Quad Expansion (`[maxvertexcount(4)]`):
//!    submits 4 input points (`POINTLIST`), expands each point in a `gs_5_0` geometry shader
//!    into a distinct quadrant quad using `SV_PrimitiveID` plus per-point color, rasterizes
//!    into `64x64` `R8G8B8A8_UNORM`, and verifies all `4096/4096` pixels (4 expanded quads and
//!    background gap pixels) match exact expected RGBA values.
//! 2. 64-Bit Compute Buffer Atomics (`InterlockedAdd64`, `InterlockedMin64`, `InterlockedMax64`,
//!    `InterlockedCompareExchange64`):
//!    capability-gated on `shader_buffer_int64_atomics`; dispatches 64 threads accumulating
//!    unsigned 64-bit sums (> `u32::MAX`), unsigned and signed 64-bit min/max (including
//!    values below `i32::MIN` and above `i32::MAX`), signed 64-bit sum, and 64-bit CAS winner
//!    election plus mismatch preservation, verifying exact 64-bit readback.
//! 3. Multi-Rect Partial `ClearRenderTargetView(..., rects)` + 24-Subresource (`8` slices x `3`
//!    mips) `Texture2DArray` Upload & `SampleLevel` Readback:
//!    clears a `64x64` RT to a sentinel color, issues a single `ClearRtv` with 4 distinct
//!    sub-rects verifying all `4096/4096` pixels (only those 4 rects changed, all outside
//!    pixels exact sentinel), then uploads all `24` subresources (`8` slices x `3` mips:
//!    `8x8`, `4x4`, `2x2`) of a `Texture2DArray` with unique per-(slice, mip) colors and
//!    verifies all 24 via `SampleLevel` across `1536/1536` pixels.
//! 4. Zero-Leak Teardown: asserts `active_slabs == 0`, `resident_bytes == 0`,
//!    `pending_res == 0`, `pending_slabs == 0`, `tracked == 0`, and `recycled == (0, 0)` on
//!    all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    GS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    geometry_shader: bool,
    shader_buffer_int64_atomics: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry732")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry732_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry732 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        geometry_shader: vk_dev.supports_geometry_shader(),
        shader_buffer_int64_atomics: vk_dev.supports_shader_buffer_int64_atomics(),
    };
    eprintln!(
        "[entry732] {label}: adapter={} vendor=0x{:04x} device=0x{:04x} gs={} int64_buf_atomics={}",
        caps.device_name,
        info.vendor_id,
        info.device_id,
        caps.geometry_shader,
        caps.shader_buffer_int64_atomics,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry732 skip] {label}: executor init failed ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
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

fn compile_hlsl_stage(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
    expected_stage: ShaderStage,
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
    .unwrap_or_else(|e| panic!("{source_name}: compile_hlsl_to_spirv failed ({target}): {e}"));
    assert_eq!(
        compiled.stage, expected_stage,
        "{source_name}: stage mismatch"
    );
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{source_name}: pre-opt validate_spirv failed: {e}"));
    let (mut opt_words, _stats) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{source_name}: spv_opt failed: {e}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("{source_name}: post-opt validate_spirv failed: {e}"));
    if binding_offset != 0 {
        shift_spirv_bindings(&mut opt_words, binding_offset);
    }
    let exec_bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt_words, exec_bindings)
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
    mip_levels: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth: false,
            is_rtv,
        },
        placed_heap: None,
    }
}

fn make_tex2d_array_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    gs_spirv: Option<Vec<u32>>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = rtv_format;
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv,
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
        rtv_formats,
        dsv_format: 0,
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

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, resource_ids: &[u64], label: &str) {
    for &id in resource_ids {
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
    let _ = exec.evict_resources(resource_ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry732 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: leaked active slabs");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: leaked resident bytes"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys remain"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires remain"
    );
    assert_eq!(tracked, 0, "{label}: tracked allocated bytes leaked");
    assert_eq!(recycled, (0, 0), "{label}: recycled slabs not drained");
}

// ============================================================================
// Test 1: GS POINT -> TRIANGLE_STRIP Billboard Quad Expansion
// ============================================================================

const GS_BILLBOARD_VS_HLSL: &str = r#"
struct VSIn {
    float2 pos : POSITION0;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(VSIn input) {
    VSOut o;
    o.pos = float4(input.pos, 0.0, 1.0);
    o.col = input.col;
    return o;
}
"#;

const GS_BILLBOARD_GS_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
struct GSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
[maxvertexcount(4)]
void main(point VSOut pt[1], uint primId : SV_PrimitiveID, inout TriangleStream<GSOut> triStream) {
    float2 c = pt[0].pos.xy;
    float h = 0.25;
    float b = (float)(primId + 1u) * (60.0 / 255.0);
    float4 outCol = float4(pt[0].col.r, pt[0].col.g, b, 1.0);

    GSOut v;
    v.col = outCol;

    v.pos = float4(c.x - h, c.y - h, 0.0, 1.0);
    triStream.Append(v);

    v.pos = float4(c.x - h, c.y + h, 0.0, 1.0);
    triStream.Append(v);

    v.pos = float4(c.x + h, c.y - h, 0.0, 1.0);
    triStream.Append(v);

    v.pos = float4(c.x + h, c.y + h, 0.0, 1.0);
    triStream.Append(v);

    triStream.RestartStrip();
}
"#;

const GS_BILLBOARD_PS_HLSL: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PSIn input) : SV_Target0 {
    return input.col;
}
"#;

#[test]
fn entry732_gs_billboard_point_to_quad_expansion() {
    let _guard = gpu_test_lock();
    let label = "gs_billboard";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };
    if !caps.geometry_shader {
        eprintln!(
            "[entry732 skip] {label}: adapter={} lacks geometryShader",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry732_gs_vs",
        GS_BILLBOARD_VS_HLSL,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (gs_spv, gs_bindings) = compile_hlsl_stage(
        "entry732_gs_gs",
        GS_BILLBOARD_GS_HLSL,
        "main",
        "gs_5_0",
        ShaderStage::Geometry,
        GS_SPIRV_BINDING_OFFSET,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry732_gs_ps",
        GS_BILLBOARD_PS_HLSL,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut bindings = vs_bindings;
    bindings.extend(gs_bindings);
    bindings.extend(ps_bindings);

    let vs_inputs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];
    let input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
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
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    let pso = base_gfx_pso(
        7321,
        vs_spv,
        Some(gs_spv),
        ps_spv,
        bindings,
        vs_inputs,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    // 4 point centers in D3D12 NDC (y+ is up -> top half of RT is y in [8, 24)).
    // Half-extent 0.25 in NDC = 8 pixels in 64x64 RT -> 16x16 quad per quadrant.
    let vertices: [[f32; 6]; 4] = [
        [-0.5, 0.5, 240.0 / 255.0, 32.0 / 255.0, 0.0, 1.0], // Q0: x=[8..24), y=[8..24)
        [0.5, 0.5, 32.0 / 255.0, 240.0 / 255.0, 0.0, 1.0],  // Q1: x=[40..56), y=[8..24)
        [-0.5, -0.5, 220.0 / 255.0, 180.0 / 255.0, 0.0, 1.0], // Q2: x=[8..24), y=[40..56)
        [0.5, -0.5, 80.0 / 255.0, 160.0 / 255.0, 0.0, 1.0], // Q3: x=[40..56), y=[40..56)
    ];
    let mut vb_bytes = Vec::with_capacity(4 * 24);
    for v in &vertices {
        for &f in v {
            vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }

    const VB_UPLOAD_ID: u64 = 1001;
    const VB_ID: u64 = 1002;
    const RT_ID: u64 = 1003;
    const RB_ID: u64 = 1004;

    let resources = vec![
        make_buffer_spec(VB_UPLOAD_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, false, false),
        make_tex2d_spec(RT_ID, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(RB_ID, u64::from(pitch * H), false, true),
    ];

    let bg: [u8; 4] = [16, 32, 48, 255];
    let bg_f32 = [
        f32::from(bg[0]) / 255.0,
        f32::from(bg[1]) / 255.0,
        f32::from(bg[2]) / 255.0,
        1.0,
    ];

    let cmds = vec![
        barrier_cmd(VB_ID, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: VB_ID,
            dst_offset: 0,
            src_id: VB_UPLOAD_ID,
            src_offset: 0,
            num_bytes: vb_bytes.len() as u64,
        },
        barrier_cmd(
            VB_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(RT_ID, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 24)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 7321,
            bindings: Vec::new(),
            vertex_count: 4,
            instance_count: 1,
            first_vertex: 0,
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

    let result = exec
        .execute_batch(
            &resources,
            &[(VB_UPLOAD_ID, vb_bytes.as_slice())],
            &[(RB_ID, (pitch * H) as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute GS billboard batch");

    let rb = find_rb(&result.readback_buffers, RB_ID);
    let q0_col: [u8; 4] = [240, 32, 60, 255];
    let q1_col: [u8; 4] = [32, 240, 120, 255];
    let q2_col: [u8; 4] = [220, 180, 180, 255];
    let q3_col: [u8; 4] = [80, 160, 240, 255];

    let mut exact = 0u32;
    let mut quad_pixels = [0u32; 4];
    let mut bg_pixels = 0u32;
    for y in 0..H {
        for x in 0..W {
            let expected = if (8..24).contains(&x) && (8..24).contains(&y) {
                quad_pixels[0] += 1;
                q0_col
            } else if (40..56).contains(&x) && (8..24).contains(&y) {
                quad_pixels[1] += 1;
                q1_col
            } else if (8..24).contains(&x) && (40..56).contains(&y) {
                quad_pixels[2] += 1;
                q2_col
            } else if (40..56).contains(&x) && (40..56).contains(&y) {
                quad_pixels[3] += 1;
                q3_col
            } else {
                bg_pixels += 1;
                bg
            };
            let got = read_rgba8(rb, pitch as usize, x, y);
            assert_eq!(
                got, expected,
                "GS billboard pixel mismatch at ({x}, {y}) on {}",
                caps.device_name
            );
            exact += 1;
        }
    }
    assert_eq!(exact, W * H);
    assert_eq!(quad_pixels, [256, 256, 256, 256]);
    assert_eq!(bg_pixels, W * H - 1024);
    eprintln!(
        "[entry732 pass] {label}: adapter={} exact={exact}/{} quads={quad_pixels:?} bg={bg_pixels}",
        caps.device_name,
        W * H,
    );

    cleanup_and_check_leaks(&mut exec, &[VB_UPLOAD_ID, VB_ID, RT_ID, RB_ID], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: 64-Bit Compute Buffer Atomics
// ============================================================================

const INT64_ATOMICS_CS_HLSL: &str = r#"
RWStructuredBuffer<uint64_t> uOut : register(u0);
RWStructuredBuffer<int64_t> sOut : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint tid = dtid.x;
    uint64_t origU = 0ul;
    int64_t origS = 0l;
    uint64_t tmpU = 0ul;

    // 1. Unsigned 64-bit sum crossing 32-bit boundary many times.
    uint64_t addDelta = 0x0000000100000000ul + (uint64_t)(tid + 1u);
    InterlockedAdd64(uOut[0], addDelta, origU);

    // 2. Unsigned 64-bit min & max above u32::MAX.
    uint64_t uVal = ((uint64_t)(tid + 10u) << 33) | (uint64_t)(tid * 17u + 3u);
    InterlockedMin64(uOut[1], uVal, origU);
    InterlockedMax64(uOut[2], uVal, origU);

    // 3. Signed 64-bit min, max, and sum spanning negative < i32::MIN and positive > i32::MAX.
    int64_t sVal = ((int64_t)tid - 32l) * 0x0000000200000001l;
    InterlockedMin64(sOut[0], sVal, origS);
    InterlockedMax64(sOut[1], sVal, origS);
    InterlockedAdd64(sOut[2], sVal, origS);

    // 4. 64-bit CAS winner race: exactly 1 of 64 threads wins.
    uint64_t sentinel = 0x00000007CAFEBABEul;
    uint64_t claim = 0x0000000900000000ul | (uint64_t)(tid + 1u);
    InterlockedCompareExchange64(uOut[3], sentinel, claim, origU);
    if (origU == sentinel) {
        InterlockedAdd64(uOut[4], 1ul, tmpU);
        uOut[5] = (uint64_t)(tid + 1u);
    } else {
        InterlockedAdd64(uOut[6], 1ul, tmpU);
    }

    // 5. 64-bit CAS mismatch must leave uOut[7] untouched.
    InterlockedCompareExchange64(uOut[7], 0x0000000311112223ul, 0x0000000FDEADBEEFul, origU);
}
"#;

#[test]
fn entry732_compute_int64_buffer_atomics() {
    let _guard = gpu_test_lock();
    let label = "int64_atomics";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };
    if !caps.shader_buffer_int64_atomics {
        eprintln!(
            "[entry732 skip] {label}: adapter={} lacks shaderBufferInt64Atomics",
            caps.device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry732_int64_cs",
        INT64_ATOMICS_CS_HLSL,
        "main",
        "cs_6_6",
        ShaderStage::Compute,
        0,
    );
    let u0_binding = find_binding(&cs_bindings, 4, 0);
    let u1_binding = find_binding(&cs_bindings, 4, 1);

    let pso = D3d12ExecComputePsoSpec {
        id: 7322,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    let init_u: [u64; 8] = [
        0x0000_0001_FFFF_FFE0,
        u64::MAX,
        0,
        0x0000_0007_CAFE_BABE,
        0,
        0,
        0,
        0x0000_0003_1111_2222,
    ];
    let init_s: [i64; 8] = [i64::MAX, i64::MIN, 0x0000_0002_0000_0000, 0, 0, 0, 0, 0];

    let mut init_u_bytes = Vec::with_capacity(64);
    for &v in &init_u {
        init_u_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut init_s_bytes = Vec::with_capacity(64);
    for &v in &init_s {
        init_s_bytes.extend_from_slice(&v.to_le_bytes());
    }

    const U_UP_ID: u64 = 2001;
    const S_UP_ID: u64 = 2002;
    const U_BUF_ID: u64 = 2003;
    const S_BUF_ID: u64 = 2004;
    const U_RB_ID: u64 = 2005;
    const S_RB_ID: u64 = 2006;

    let resources = vec![
        make_buffer_spec(U_UP_ID, 64, true, false),
        make_buffer_spec(S_UP_ID, 64, true, false),
        make_buffer_spec(U_BUF_ID, 64, false, false),
        make_buffer_spec(S_BUF_ID, 64, false, false),
        make_buffer_spec(U_RB_ID, 64, false, true),
        make_buffer_spec(S_RB_ID, 64, false, true),
    ];

    let cmds = vec![
        barrier_cmd(U_BUF_ID, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(S_BUF_ID, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: U_BUF_ID,
            dst_offset: 0,
            src_id: U_UP_ID,
            src_offset: 0,
            num_bytes: 64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: S_BUF_ID,
            dst_offset: 0,
            src_id: S_UP_ID,
            src_offset: 0,
            num_bytes: 64,
        },
        barrier_cmd(
            U_BUF_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            S_BUF_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: 7322,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: u0_binding,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: U_BUF_ID,
                        offset: 0,
                        size: 64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: u1_binding,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: S_BUF_ID,
                        offset: 0,
                        size: 64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            U_BUF_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            S_BUF_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: U_RB_ID,
            dst_offset: 0,
            src_id: U_BUF_ID,
            src_offset: 0,
            num_bytes: 64,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: S_RB_ID,
            dst_offset: 0,
            src_id: S_BUF_ID,
            src_offset: 0,
            num_bytes: 64,
        },
    ];

    let result = exec
        .execute_batch(
            &resources,
            &[
                (U_UP_ID, init_u_bytes.as_slice()),
                (S_UP_ID, init_s_bytes.as_slice()),
            ],
            &[(U_RB_ID, 64), (S_RB_ID, 64)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute int64 atomics batch");

    let u_rb = find_rb(&result.readback_buffers, U_RB_ID);
    let s_rb = find_rb(&result.readback_buffers, S_RB_ID);
    let mut got_u = [0u64; 8];
    let mut got_s = [0i64; 8];
    for i in 0..8 {
        got_u[i] = u64::from_le_bytes(u_rb[i * 8..i * 8 + 8].try_into().unwrap());
        got_s[i] = i64::from_le_bytes(s_rb[i * 8..i * 8 + 8].try_into().unwrap());
    }

    let expected_u_sum = 0x0000_0001_FFFF_FFE0u64 + 64u64 * 0x0000_0001_0000_0000u64 + 2080u64;
    let expected_u_min = (10u64 << 33) | 3u64;
    let expected_u_max = (73u64 << 33) | (63u64 * 17u64 + 3u64);
    let expected_s_min = -32i64 * 0x0000_0002_0000_0001i64;
    let expected_s_max = 31i64 * 0x0000_0002_0000_0001i64;
    let expected_s_sum = 0x0000_0002_0000_0000i64 - 32i64 * 0x0000_0002_0000_0001i64;

    assert_eq!(got_u[0], expected_u_sum, "u64 InterlockedAdd64 mismatch");
    assert_eq!(got_u[1], expected_u_min, "u64 InterlockedMin64 mismatch");
    assert_eq!(got_u[2], expected_u_max, "u64 InterlockedMax64 mismatch");
    assert_eq!(got_u[4], 1, "64-bit CAS must have exactly 1 winner");
    assert_eq!(got_u[6], 63, "64-bit CAS must have 63 losers");
    assert!(
        (1..=64).contains(&got_u[5]),
        "CAS winner id out of range: {}",
        got_u[5]
    );
    assert_eq!(
        got_u[3],
        0x0000_0009_0000_0000u64 | got_u[5],
        "CAS stored value must match winner thread id"
    );
    assert_eq!(
        got_u[7], 0x0000_0003_1111_2222u64,
        "mismatched 64-bit CAS must not modify slot"
    );
    assert_eq!(got_s[0], expected_s_min, "i64 InterlockedMin64 mismatch");
    assert_eq!(got_s[1], expected_s_max, "i64 InterlockedMax64 mismatch");
    assert_eq!(got_s[2], expected_s_sum, "i64 InterlockedAdd64 mismatch");

    eprintln!(
        "[entry732 pass] {label}: adapter={} u_sum=0x{:016x} u_min=0x{:016x} u_max=0x{:016x} s_min={} s_max={} s_sum={} cas_winner_tid={}",
        caps.device_name,
        got_u[0],
        got_u[1],
        got_u[2],
        got_s[0],
        got_s[1],
        got_s[2],
        got_u[5] - 1,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[U_UP_ID, S_UP_ID, U_BUF_ID, S_BUF_ID, U_RB_ID, S_RB_ID],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Multi-Rect Partial ClearRtv + 24-Subresource Texture2DArray SampleLevel
// ============================================================================

const FULLSCREEN_TRI_VS_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
};
VSOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

const TEX2DARRAY_SAMPLELEVEL_PS_HLSL: &str = r#"
Texture2DArray<float4> gArr : register(t0);
SamplerState gSamp : register(s0);

struct PSIn {
    float4 pos : SV_Position;
};

float4 main(PSIn input) : SV_Target0 {
    uint px = (uint)input.pos.x;
    uint py = (uint)input.pos.y;
    uint slice = min(px / 8u, 7u);
    uint mip = min(py / 8u, 2u);
    return gArr.SampleLevel(gSamp, float3(0.5, 0.5, (float)slice), (float)mip);
}
"#;

const fn subresource_color(slice: u32, mip: u32) -> [u8; 4] {
    let r = (20 + slice * 28) as u8;
    let g = (40 + mip * 90) as u8;
    let b = (25 + (slice * 3 + mip) * 9) as u8;
    [r, g, b, 255]
}

#[test]
fn entry732_multi_rect_clear_rtv_and_tex2darray_24_subresources() {
    let _guard = gpu_test_lock();
    let label = "rect_clear_and_tex2darray";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    // Part A: Multi-rect ClearRtv on 64x64 RT
    const CLEAR_W: u32 = 64;
    const CLEAR_H: u32 = 64;
    let clear_pitch = aligned_pitch(CLEAR_W * 4);
    let sentinel: [u8; 4] = [20, 40, 60, 255];
    let rect_col: [u8; 4] = [240, 120, 30, 255];
    let rects: Vec<[i32; 4]> = vec![
        [4, 4, 16, 14],
        [44, 6, 60, 20],
        [10, 36, 26, 54],
        [36, 40, 58, 60],
    ];

    // Part B: 24-subresource (8 slices x 3 mips: 8x8, 4x4, 2x2) Texture2DArray
    const ARR_W: u32 = 8;
    const ARR_H: u32 = 8;
    const SLICES: u32 = 8;
    const MIPS: u32 = 3;

    const OUT_W: u32 = 64; // 8 slices * 8 px
    const OUT_H: u32 = 24; // 3 mips * 8 px
    let out_pitch = aligned_pitch(OUT_W * 4);

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry732_arr_vs",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry732_arr_ps",
        TEX2DARRAY_SAMPLELEVEL_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let tex_binding = find_binding(&ps_bindings, 1, 0);
    let samp_binding = find_binding(&ps_bindings, 3, 0);
    let mut bindings = vs_bindings;
    bindings.extend(ps_bindings);

    let pso = base_gfx_pso(
        7323,
        vs_spv,
        None,
        ps_spv,
        bindings,
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    // Pack all 24 subresources into one upload buffer with 512-byte offset alignment.
    let mut upload_bytes = Vec::new();
    let mut subres_copies: Vec<(u32, u32, u64, u32, u32, u32)> = Vec::with_capacity(24);
    for slice in 0..SLICES {
        for mip in 0..MIPS {
            let mw = (ARR_W >> mip).max(1);
            let mh = (ARR_H >> mip).max(1);
            let row_pitch = aligned_pitch(mw * 4);
            let aligned_off = (upload_bytes.len()).div_ceil(512) * 512;
            upload_bytes.resize(aligned_off, 0);
            let offset = upload_bytes.len() as u64;
            let col = subresource_color(slice, mip);
            for _row in 0..mh {
                let row_start = upload_bytes.len();
                for _col_idx in 0..mw {
                    upload_bytes.extend_from_slice(&col);
                }
                upload_bytes.resize(row_start + row_pitch as usize, 0);
            }
            subres_copies.push((slice, mip, offset, row_pitch, mw, mh));
        }
    }

    const CLEAR_RT_ID: u64 = 3001;
    const CLEAR_RB_ID: u64 = 3002;
    const ARR_UP_ID: u64 = 3003;
    const ARR_TEX_ID: u64 = 3004;
    const OUT_RT_ID: u64 = 3005;
    const OUT_RB_ID: u64 = 3006;

    let resources = vec![
        make_tex2d_spec(
            CLEAR_RT_ID,
            CLEAR_W,
            CLEAR_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        make_buffer_spec(CLEAR_RB_ID, u64::from(clear_pitch * CLEAR_H), false, true),
        make_buffer_spec(ARR_UP_ID, upload_bytes.len() as u64, true, false),
        make_tex2d_array_spec(
            ARR_TEX_ID,
            ARR_W,
            ARR_H,
            SLICES,
            MIPS,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_tex2d_spec(OUT_RT_ID, OUT_W, OUT_H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(OUT_RB_ID, u64::from(out_pitch * OUT_H), false, true),
    ];

    let mut cmds = vec![
        // Part A commands: full sentinel clear, then single 4-rect ClearRtv, then readback.
        barrier_cmd(CLEAR_RT_ID, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: CLEAR_RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(sentinel[0]) / 255.0,
                f32::from(sentinel[1]) / 255.0,
                f32::from(sentinel[2]) / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: CLEAR_RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(rect_col[0]) / 255.0,
                f32::from(rect_col[1]) / 255.0,
                f32::from(rect_col[2]) / 255.0,
                1.0,
            ],
            rects: rects.clone(),
        },
        barrier_cmd(
            CLEAR_RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: CLEAR_RB_ID,
            dst_offset: 0,
            row_pitch: clear_pitch,
            width: CLEAR_W,
            height: CLEAR_H,
            src_tex_id: CLEAR_RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Part B commands: upload all 24 subresources of Texture2DArray, sample via SampleLevel.
        barrier_cmd(ARR_TEX_ID, 0, D3D12_RESOURCE_STATE_COPY_DEST),
    ];

    for &(slice, mip, offset, row_pitch, mw, mh) in &subres_copies {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ARR_TEX_ID,
            dst_mip: mip,
            dst_array_slice: slice,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ARR_UP_ID,
            src_offset: offset,
            row_pitch,
            width: mw,
            height: mh,
            depth: 1,
        });
    }

    cmds.extend([
        barrier_cmd(
            ARR_TEX_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(OUT_RT_ID, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(OUT_RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, OUT_W as f32, OUT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, OUT_W as i32, OUT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 7323,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: tex_binding,
                    kind: 1,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: ARR_TEX_ID,
                        most_detailed_mip: 0,
                        mip_levels: MIPS,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: SLICES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: samp_binding,
                    kind: 3,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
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
                        max_lod: 100.0,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            OUT_RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: OUT_RB_ID,
            dst_offset: 0,
            row_pitch: out_pitch,
            width: OUT_W,
            height: OUT_H,
            src_tex_id: OUT_RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let result = exec
        .execute_batch(
            &resources,
            &[(ARR_UP_ID, upload_bytes.as_slice())],
            &[
                (CLEAR_RB_ID, (clear_pitch * CLEAR_H) as usize),
                (OUT_RB_ID, (out_pitch * OUT_H) as usize),
            ],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute multi-rect ClearRtv + Texture2DArray batch");

    // Verify Part A: 4096/4096 exact pixels
    let clear_rb = find_rb(&result.readback_buffers, CLEAR_RB_ID);
    let mut cleared_count = 0u32;
    let mut sentinel_count = 0u32;
    for y in 0..CLEAR_H {
        for x in 0..CLEAR_W {
            let xi = x as i32;
            let yi = y as i32;
            let in_rect = rects
                .iter()
                .any(|r| xi >= r[0] && xi < r[2] && yi >= r[1] && yi < r[3]);
            let expected = if in_rect {
                cleared_count += 1;
                rect_col
            } else {
                sentinel_count += 1;
                sentinel
            };
            let got = read_rgba8(clear_rb, clear_pitch as usize, x, y);
            assert_eq!(
                got, expected,
                "multi-rect ClearRtv mismatch at ({x}, {y}) in_rect={in_rect} on {}",
                caps.device_name
            );
        }
    }
    let expected_cleared = 12 * 10 + 16 * 14 + 16 * 18 + 22 * 20;
    assert_eq!(cleared_count, expected_cleared);
    assert_eq!(sentinel_count, CLEAR_W * CLEAR_H - expected_cleared);

    // Verify Part B: 1536/1536 exact pixels across all 24 (slice, mip) subresources
    let out_rb = find_rb(&result.readback_buffers, OUT_RB_ID);
    let mut arr_exact = 0u32;
    for y in 0..OUT_H {
        for x in 0..OUT_W {
            let slice = (x / 8).min(SLICES - 1);
            let mip = (y / 8).min(MIPS - 1);
            let expected = subresource_color(slice, mip);
            let got = read_rgba8(out_rb, out_pitch as usize, x, y);
            assert_eq!(
                got, expected,
                "Texture2DArray SampleLevel mismatch at ({x}, {y}) slice={slice} mip={mip} on {}",
                caps.device_name
            );
            arr_exact += 1;
        }
    }
    assert_eq!(arr_exact, OUT_W * OUT_H);

    eprintln!(
        "[entry732 pass] {label}: adapter={} clear_rects=4 ({cleared_count} cleared, {sentinel_count} sentinel) tex2darray=24/24 ({arr_exact}/{} pixels)",
        caps.device_name,
        OUT_W * OUT_H,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            CLEAR_RT_ID,
            CLEAR_RB_ID,
            ARR_UP_ID,
            ARR_TEX_ID,
            OUT_RT_ID,
            OUT_RB_ID,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
