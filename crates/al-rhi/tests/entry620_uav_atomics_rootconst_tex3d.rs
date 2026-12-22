//! Entry #620: Live dual-adapter GPU hardware-feature E2E verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. 32-Bit Root Constants + Compute-to-Graphics StructuredBuffer Handoff:
//!    Dispatches a compute shader parameterized by 32-bit root constants (`InlineConstants` /
//!    `SetComputeRoot32BitConstants`) to write 4 distinct RGBA colors into a `RWStructuredBuffer`,
//!    inserts a UAV-to-SRV resource barrier, then renders 4 screen quadrants in a graphics pass
//!    sampling that `StructuredBuffer` (`SRV`) parameterized by per-draw graphics root constants
//!    (`SetGraphicsRoot32BitConstants`). Verifies exact RGBA readback for all 4 quadrants and 0
//!    teardown leaks.
//! 2. Multi-Workgroup UAV Atomics (`InterlockedAdd`, `InterlockedMin`, `InterlockedMax`,
//!    `InterlockedCompareExchange`) + `groupshared` Shared Memory Reduction
//!    (`GroupMemoryBarrierWithGroupSync`):
//!    Dispatches `16` workgroups x `64` threads (`1,024` threads), reduces per-thread values in
//!    `groupshared` memory, and atomically accumulates into global `RWByteAddressBuffer` slots.
//!    Verifies exact deterministic sum (`524,800`), min (`1`), max (`1,024`), workgroup count
//!    (`16`), and single-winner CAS sentinel on both RTX 4060 Ti and WSL Lavapipe with 0 leaks.
//! 3. 3D Volume Texture (`Texture3D`, `8x8x8` `RGBA8_UNORM`) Compute Write (`RWTexture3D`) +
//!    Trilinear Slice Sample Readback:
//!    Fills all `8` depth slices of a `Texture3D` in compute with distinct per-slice RGB
//!    gradients, transitions to `PIXEL_SHADER_RESOURCE`, samples 4 distinct `(u, v, w)` depth
//!    coordinates with a trilinear clamp sampler in a fullscreen graphics pass, and verifies exact
//!    RGBA readback with 0 teardown leaks.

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

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry620")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry620_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry620 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
    };
    eprintln!(
        "[entry620] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={}",
        info.device_name, info.vendor_id, info.device_id, info.is_discrete,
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

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        out.extend_from_slice(list);
    }
    out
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

#[allow(clippy::too_many_arguments)]
fn make_tex_spec(
    id: u64,
    dimension: u32,
    width: u32,
    height: u32,
    depth_or_array_size: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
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
) -> D3d12ExecGraphicsPsoSpec {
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
        dsv_format: 0,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_px(bytes: &[u8], row_pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * row_pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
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
        "[entry620 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={}",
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

fn fullscreen_tri_vb_bytes() -> Vec<u8> {
    let verts: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]];
    let mut out = Vec::with_capacity(verts.len() * 12);
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

fn f32_words(vals: &[f32]) -> Vec<u32> {
    vals.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn test_entry620_root_constants_compute_to_graphics_structured_buffer() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("rootconst_sbuf") else {
        return;
    };

    const CS_HLSL: &str = r#"
cbuffer RootColors : register(b0)
{
    float4 c0;
    float4 c1;
    float4 c2;
    float4 c3;
};
RWStructuredBuffer<float4> OutColors : register(u0);

[numthreads(4, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint idx = dtid.x;
    if (idx == 0u) OutColors[0] = c0;
    else if (idx == 1u) OutColors[1] = c1;
    else if (idx == 2u) OutColors[2] = c2;
    else if (idx == 3u) OutColors[3] = c3;
}
"#;

    const VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};
struct VsOut {
    float4 pos : SV_POSITION;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    return o;
}
"#;

    const PS_HLSL: &str = r#"
cbuffer DrawParams : register(b0)
{
    uint color_index;
    uint pad0;
    uint pad1;
    uint pad2;
};
StructuredBuffer<float4> InColors : register(t0);

float4 main() : SV_TARGET
{
    return InColors[color_index];
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_opt("e620_rc_cs", CS_HLSL, "main", "cs_5_0", 0);
    let (vs_spv, vs_bindings) = compile_hlsl_opt("e620_rc_vs", VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e620_rc_ps",
        PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_cbv_slot = find_binding(&cs_bindings, 0, 0);
    let cs_uav_slot = find_binding(&cs_bindings, 4, 0);
    let ps_cbv_slot = find_binding(&ps_bindings, 0, 0);
    let ps_srv_slot = find_binding(&ps_bindings, 2, 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 6201,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let gfx_pso = default_gfx_pso(
        6202,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    const VB_ID: u64 = 62001;
    const SBUF_ID: u64 = 62002;
    const RT_ID: u64 = 62003;
    const RB_ID: u64 = 62004;

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);
    let vb_bytes = fullscreen_tri_vb_bytes();

    let resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(SBUF_ID, 256, false, false),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let expected_rgba: [[u8; 4]; 4] = [
        [255, 64, 32, 255],
        [32, 255, 64, 255],
        [32, 64, 255, 255],
        [255, 224, 32, 255],
    ];
    let mut cs_root_floats = Vec::with_capacity(16);
    for rgba in expected_rgba {
        for ch in rgba {
            cs_root_floats.push(f32::from(ch) / 255.0);
        }
    }
    let cs_root_words = f32_words(&cs_root_floats);

    let quads: [(u32, [f32; 6], [i32; 4]); 4] = [
        (0, [0.0, 0.0, 32.0, 32.0, 0.0, 1.0], [0, 0, 32, 32]),
        (1, [32.0, 0.0, 32.0, 32.0, 0.0, 1.0], [32, 0, 64, 32]),
        (2, [0.0, 32.0, 32.0, 32.0, 0.0, 1.0], [0, 32, 32, 64]),
        (3, [32.0, 32.0, 32.0, 32.0, 0.0, 1.0], [32, 32, 64, 64]),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 6201,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_cbv_slot,
                    kind: 0,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: cs_root_words,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_uav_slot,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: SBUF_ID,
                        offset: 0,
                        size: 64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: SBUF_ID,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: VB_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
    ];

    for (qidx, vp, sc) in quads {
        cmds.push(D3d12ExecCommand::SetViewports(vec![vp]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![sc]));
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 6202,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ps_cbv_slot,
                    kind: 0,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![qidx, 0, 0, 0],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ps_srv_slot,
                    kind: 2,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: SBUF_ID,
                        offset: 0,
                        size: 64,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: RT_ID,
        before: D3D12_RESOURCE_STATE_RENDER_TARGET,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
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
            &[(VB_ID, vb_bytes.as_slice())],
            &[(RB_ID, rb_bytes as usize)],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("entry620 rootconst_sbuf batch");
    assert_eq!(batch.compute_dispatches, 1);
    assert_eq!(batch.draw_calls, 4);

    let img = find_rb(&batch.readback_buffers, RB_ID);
    let rp = pitch as usize;
    let sample_pts = [(16u32, 16u32), (48, 16), (16, 48), (48, 48)];
    for (qidx, (x, y)) in sample_pts.into_iter().enumerate() {
        let px = read_px(img, rp, x, y);
        assert_rgba_tol(
            px,
            expected_rgba[qidx],
            1,
            &format!("quadrant {qidx} ({x},{y})"),
        );
    }

    eprintln!(
        "[entry620 PASS] rootconst_sbuf on `{}`: all 4 quadrants matched exact RGBA",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &[VB_ID, SBUF_ID, RT_ID, RB_ID], "rootconst_sbuf");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn test_entry620_multi_workgroup_uav_atomics_and_groupshared_reduction() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("uav_atomics_groupshared") else {
        return;
    };

    const CS_HLSL: &str = r#"
RWByteAddressBuffer Stats : register(u0);

groupshared uint s_sum[64];
groupshared uint s_min[64];
groupshared uint s_max[64];

[numthreads(64, 1, 1)]
void main(
    uint3 dtid : SV_DispatchThreadID,
    uint3 gtid : SV_GroupThreadID,
    uint3 gpid : SV_GroupID
)
{
    uint lane = gtid.x;
    uint val = dtid.x + 1u;

    s_sum[lane] = val;
    s_min[lane] = val;
    s_max[lane] = val;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 32u; stride > 0u; stride >>= 1u)
    {
        if (lane < stride)
        {
            s_sum[lane] += s_sum[lane + stride];
            s_min[lane] = min(s_min[lane], s_min[lane + stride]);
            s_max[lane] = max(s_max[lane], s_max[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0u)
    {
        uint ignored = 0u;
        Stats.InterlockedAdd(0u, s_sum[0], ignored);
        Stats.InterlockedMin(4u, s_min[0], ignored);
        Stats.InterlockedMax(8u, s_max[0], ignored);

        uint prev = 0u;
        Stats.InterlockedCompareExchange(12u, 0xCAFEBABEu, 0x12340000u + gpid.x, prev);
        Stats.InterlockedAdd(16u, 1u, ignored);
        if (prev == 0xCAFEBABEu)
        {
            Stats.InterlockedAdd(20u, 1u, ignored);
        }
    }
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_opt("e620_atomics_cs", CS_HLSL, "main", "cs_5_0", 0);
    let cs_uav_slot = find_binding(&cs_bindings, 4, 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 6211,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    const UP_ID: u64 = 62101;
    const UAV_ID: u64 = 62102;
    const RB_ID: u64 = 62103;
    const BUF_BYTES: u64 = 256;

    let init_words: [u32; 6] = [0, u32::MAX, 0, 0xCAFE_BABE, 0, 0];
    let mut init_bytes = vec![0u8; BUF_BYTES as usize];
    for (i, w) in init_words.iter().enumerate() {
        init_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }

    let resources = vec![
        make_buffer_spec(UP_ID, BUF_BYTES, true, false),
        make_buffer_spec(UAV_ID, BUF_BYTES, false, false),
        make_buffer_spec(RB_ID, BUF_BYTES, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: UAV_ID,
            dst_offset: 0,
            src_id: UP_ID,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: UAV_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 6211,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cs_uav_slot,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: UAV_ID,
                    offset: 0,
                    size: BUF_BYTES,
                },
            }],
            x: 16,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: UAV_ID,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_ID,
            dst_offset: 0,
            src_id: UAV_ID,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(UP_ID, init_bytes.as_slice())],
            &[(RB_ID, BUF_BYTES as usize)],
            &[],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("entry620 uav_atomics_groupshared batch");
    assert_eq!(batch.compute_dispatches, 1);

    let out = find_rb(&batch.readback_buffers, RB_ID);
    let sum = read_u32(out, 0);
    let min_v = read_u32(out, 4);
    let max_v = read_u32(out, 8);
    let cas_val = read_u32(out, 12);
    let wg_count = read_u32(out, 16);
    let cas_winners = read_u32(out, 20);

    assert_eq!(sum, 524_800, "InterlockedAdd sum mismatch: {sum}");
    assert_eq!(min_v, 1, "InterlockedMin mismatch: {min_v}");
    assert_eq!(max_v, 1_024, "InterlockedMax mismatch: {max_v}");
    assert!(
        (0x1234_0000..0x1234_0010).contains(&cas_val),
        "InterlockedCompareExchange winner out of range: 0x{cas_val:08x}"
    );
    assert_eq!(wg_count, 16, "workgroup count mismatch: {wg_count}");
    assert_eq!(
        cas_winners, 1,
        "CAS must have strictly 1 winner, got {cas_winners}"
    );

    eprintln!(
        "[entry620 PASS] uav_atomics_groupshared on `{}`: sum={} min={} max={} cas=0x{:08x} (winner_group={}) wgs={} cas_winners={}",
        caps.device_name,
        sum,
        min_v,
        max_v,
        cas_val,
        cas_val - 0x1234_0000,
        wg_count,
        cas_winners
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[UP_ID, UAV_ID, RB_ID],
        "uav_atomics_groupshared",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn test_entry620_texture3d_compute_write_and_slice_sample_readback() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("texture3d_rw_sample") else {
        return;
    };

    const CS_HLSL: &str = r#"
RWTexture3D<float4> VolOut : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    float r = float(dtid.z) / 7.0;
    float g = float(dtid.x) / 7.0;
    float b = float(dtid.y) / 7.0;
    VolOut[dtid] = float4(r, g, b, 1.0);
}
"#;

    const VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};
struct VsOut {
    float4 pos : SV_POSITION;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    return o;
}
"#;

    const PS_HLSL: &str = r#"
Texture3D<float4> VolTex : register(t0);
SamplerState Samp : register(s0);

float4 main(float4 pos : SV_POSITION) : SV_TARGET
{
    uint qx = (pos.x >= 32.0) ? 1u : 0u;
    uint qy = (pos.y >= 32.0) ? 1u : 0u;
    uint q = qy * 2u + qx;

    float3 uvw = float3(1.5 / 8.0, 2.5 / 8.0, 0.5 / 8.0);
    if (q == 1u) uvw = float3(3.5 / 8.0, 4.5 / 8.0, 2.5 / 8.0);
    else if (q == 2u) uvw = float3(5.5 / 8.0, 1.5 / 8.0, 5.5 / 8.0);
    else if (q == 3u) uvw = float3(6.5 / 8.0, 6.5 / 8.0, 7.5 / 8.0);

    return VolTex.SampleLevel(Samp, uvw, 0.0);
}
"#;

    let (cs_spv, cs_bindings) = compile_hlsl_opt("e620_t3d_cs", CS_HLSL, "main", "cs_5_0", 0);
    let (vs_spv, vs_bindings) = compile_hlsl_opt("e620_t3d_vs", VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e620_t3d_ps",
        PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_uav_slot = find_binding(&cs_bindings, 10, 0);
    let ps_srv_slot = find_binding(&ps_bindings, 1, 0);
    let ps_smp_slot = find_binding(&ps_bindings, 3, 0);

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 6221,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };
    let gfx_pso = default_gfx_pso(
        6222,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_bindings, &ps_bindings]),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    const VB_ID: u64 = 62201;
    const VOL_ID: u64 = 62202;
    const RT_ID: u64 = 62203;
    const RB_ID: u64 = 62204;

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);
    let vb_bytes = fullscreen_tri_vb_bytes();

    let resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_tex_spec(
            VOL_ID,
            4,
            8,
            8,
            8,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: 6221,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cs_uav_slot,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: VOL_ID,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 8,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                },
            }],
            x: 1,
            y: 1,
            z: 8,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: VOL_ID,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: VB_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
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
        D3d12ExecCommand::DrawInstanced {
            pso_id: 6222,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ps_srv_slot,
                    kind: 1,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: VOL_ID,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE3D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ps_smp_slot,
                    kind: 3,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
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
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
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
            &[(VB_ID, vb_bytes.as_slice())],
            &[(RB_ID, rb_bytes as usize)],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("entry620 texture3d_rw_sample batch");
    assert_eq!(batch.compute_dispatches, 1);
    assert_eq!(batch.draw_calls, 1);

    let img = find_rb(&batch.readback_buffers, RB_ID);
    let rp = pitch as usize;

    let enc = |v: u32| ((f32::from(v as u8) / 7.0) * 255.0).round() as u8;
    let cases: [(u32, u32, [u8; 4], &str); 4] = [
        (16, 16, [enc(0), enc(1), enc(2), 255], "z=0 (1,2,0)"),
        (48, 16, [enc(2), enc(3), enc(4), 255], "z=2 (3,4,2)"),
        (16, 48, [enc(5), enc(5), enc(1), 255], "z=5 (5,1,5)"),
        (48, 48, [enc(7), enc(6), enc(6), 255], "z=7 (6,6,7)"),
    ];
    for (x, y, expected, label) in cases {
        let px = read_px(img, rp, x, y);
        assert_rgba_tol(px, expected, 1, label);
    }

    eprintln!(
        "[entry620 PASS] texture3d_rw_sample on `{}`: all 4 depth slices matched exact RGBA",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[VB_ID, VOL_ID, RT_ID, RB_ID],
        "texture3d_rw_sample",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
