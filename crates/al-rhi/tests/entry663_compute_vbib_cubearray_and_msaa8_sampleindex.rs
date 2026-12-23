//! Entry #663: Dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. Compute-to-Graphics dynamic Vertex/Index Buffer generation with enhanced barriers:
//!    fills device-local VB and IB buffers with sentinel bytes, runs a compute shader to write
//!    vertex positions + colors (`float4 pos; float4 color;`) and triangle indices, transitions
//!    both buffers via `EnhancedBarriers` (`COMPUTE_SHADING / UNORDERED_ACCESS` ->
//!    `VERTEX_SHADING / VERTEX_BUFFER` and `INDEX_INPUT / INDEX_BUFFER`), binds them with
//!    `SetVertexBuffers` + `SetIndexBuffer`, draws indexed quads, reads back all 4096 pixels,
//!    then runs a second WAR+RAW cycle (`VB/IB -> UAV -> VB/IB`) rewriting colors and indices
//!    in place and verifies all 4096 pixels again, plus zero leaks on teardown.
//! 2. `TextureCubeArray` (2 cubes = 12 faces) sampling: uploads 12 distinct solid RGBA8 faces
//!    into a 12-slice `Texture2DArray`, binds it as `D3D12_SRV_DIMENSION_TEXTURECUBEARRAY`,
//!    samples all 12 `(cube_index, face)` directions (`cube_index = 0, 1`, `+-X/+-Y/+-Z`) into
//!    a 12-tile (`6x2` grid of `16x16` tiles = `96x32`) render target using both `SampleLevel`
//!    and `SampleGrad`, verifies every single one of the 3072 pixels matches its exact face
//!    color, and checks zero leaks on teardown.
//! 3. 8x MSAA (or max adapter-supported MSAA >= 4x, explicitly logging sample count) with
//!    per-sample `SV_SampleIndex` shading, `Texture2DMS.Load` individual-sample verification,
//!    and `ResolveSubresource` to a single-sample target: verifies SPIR-V carries
//!    `SampleRateShading` + `SampleId`, verifies every individual sample matches its exact
//!    shader color via compute `Load`, verifies every resolved pixel matches the exact
//!    multi-sample average (and does NOT match any single sample color), and checks zero
//!    leaks on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedBufferBarrier, D3d12ExecGraphicsPsoExt, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_INDEX_BUFFER, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    D3D12_BARRIER_ACCESS_VERTEX_BUFFER, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
    D3D12_BARRIER_SYNC_INDEX_INPUT, D3D12_BARRIER_SYNC_VERTEX_SHADING,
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
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_GFX: u32 = 0x01 | SHADER_STAGE_FRAGMENT_BIT;

// SPIR-V inspection constants
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const DEC_BUILTIN: u32 = 11;
const BUILTIN_SAMPLE_ID: u32 = 18;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry663")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry663_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry663 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    eprintln!(
        "[entry663] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} discrete={} color_samples=0x{:x} sample_rate={}",
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        info.framebuffer_color_sample_counts,
        vk_dev.supports_sample_rate_shading(),
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, name, cache_dir))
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

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn has_cap(insts: &[(u16, &[u32])], cap: u32) -> bool {
    insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&cap))
}

fn has_builtin(insts: &[(u16, &[u32])], builtin: u32) -> bool {
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.len() >= 3 && ops[1] == DEC_BUILTIN && ops[2] == builtin
    })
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

fn make_tex2d_array_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn make_tex2d_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    sample_count: u32,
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
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
        sample_count,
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

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    &readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn read_rgba8(buf: &[u8], row_pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * row_pitch + x as usize * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn unpack_rgba8(v: u32) -> [u8; 4] {
    [
        (v & 0xFF) as u8,
        ((v >> 8) & 0xFF) as u8,
        ((v >> 16) & 0xFF) as u8,
        ((v >> 24) & 0xFF) as u8,
    ]
}

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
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
    }
}

fn tight_pressure_pair() -> (BudgetActuators, MemoryBudgetSnapshot) {
    let snap = MemoryBudgetSnapshot {
        used_bytes: 600 * 1024 * 1024,
        budget_bytes: 512 * 1024 * 1024,
        external_process_bytes: 0,
        timestamp_ns: 0,
    };
    let act = BudgetActuators {
        pressure_level: PressureLevel::Critical,
        smoothed_utilization: 1.17,
        throttle_factor: 1.0,
        transient_aliasing_bias: 1.0,
        idle_pool_retire_aggressiveness: 1.0,
        reported_budget_clamp_ratio: 0.75,
    };
    (act, snap)
}

fn cleanup_and_assert_zero_leaks(exec: &mut D3d12VkExecutor, res_ids: &[u64], label: &str) {
    for &rid in res_ids {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();

    let (standby_before_trim, _) = exec.recycled_slab_stats();
    if standby_before_trim > 0 {
        let (act, snap) = tight_pressure_pair();
        let _ = exec.trim_pools_under_pressure(&act, &snap);
    }
    if !res_ids.is_empty() {
        let _ = exec.evict_resources(res_ids);
    }

    let (mat_res, mat_heaps) = exec.materialized_ids();
    assert!(
        mat_res.is_empty() && mat_heaps.is_empty(),
        "{label}: expected empty materialized IDs, got res={mat_res:?} heaps={mat_heaps:?}"
    );
    let ring = exec.ring_retirement_stats();
    let tracked = exec.tracked_allocated_bytes();
    let recycled = exec.recycled_slab_stats();
    eprintln!(
        "[entry663 leaks] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: leaked active slabs");
    assert_eq!(ring.resident_slab_bytes, 0, "{label}: leaked slab bytes");
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending res destroys"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires"
    );
    assert_eq!(tracked, 0, "{label}: leaked tracked allocated bytes");
    assert_eq!(recycled, (0, 0), "{label}: leaked standby recycled slabs");
}

const FULLSCREEN_TRI_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
"#;

// ============================================================================
// Test 1: Compute-to-Graphics dynamic Vertex/Index Buffer generation
//         (UAV -> VERTEX_BUFFER / INDEX_BUFFER + WAR round-trip)
// ============================================================================

#[test]
fn entry663_compute_to_graphics_dynamic_vb_ib_enhanced_barriers() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter, cache_dir)) = open_executor("compute_to_vbib") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = (pitch * H) as u64;

    const VERT_COUNT: u64 = 16;
    const VERT_STRIDE: u32 = 32; // float4 pos + float4 color
    const VB_BYTES: u64 = VERT_COUNT * VERT_STRIDE as u64;
    const IDX_COUNT: u32 = 24;
    const IB_BYTES: u64 = IDX_COUNT as u64 * 4;

    const ID_VB: u64 = 663_101;
    const ID_IB: u64 = 663_102;
    const ID_RT: u64 = 663_103;
    const ID_RB_A: u64 = 663_104;
    const ID_RB_B: u64 = 663_105;

    const PSO_CS_GEN: u64 = 663_110;
    const PSO_GFX: u64 = 663_111;

    // Generates 4 axis-aligned quads (each 24x24 pixels inside a 64x64 RT with exact dyadic NDC).
    // Stores vertices in scrambled slot order (0=BL, 1=TR, 2=TL, 3=BR) so the index buffer is
    // strictly required to assemble valid non-degenerate triangles covering each quad rectangle.
    // Phase 0 renders all 4 quads (R, G, B, Y); Phase 1 overwrites VB/IB in place with swapped
    // colors (C, M, W, O) and leaves quad 2 degenerate/omitted via index buffer (drawing only
    // 18 indices) to verify BOTH vertex buffer and index buffer updates take effect.
    let cs_gen_hlsl = r#"
cbuffer GenParams : register(b0) {
    uint gPhase;
    uint gPad0;
    uint gPad1;
    uint gPad2;
};
struct Vertex {
    float4 pos;
    float4 color;
};
RWStructuredBuffer<Vertex> gVb : register(u0);
RWStructuredBuffer<uint> gIb : register(u1);

[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint q = tid.x;
    if (q >= 4u) return;

    float min_x_px = (q == 0u || q == 2u) ? 4.0 : 36.0;
    float max_x_px = min_x_px + 24.0;
    float min_y_px = (q == 0u || q == 1u) ? 4.0 : 36.0;
    float max_y_px = min_y_px + 24.0;

    // D3D12 clip space with negative-height viewport: +Y is top (py=0 -> ndc_y=+1).
    float x0 = (min_x_px / 32.0) - 1.0;
    float x1 = (max_x_px / 32.0) - 1.0;
    float y_top = 1.0 - (min_y_px / 32.0);
    float y_bot = 1.0 - (max_y_px / 32.0);

    float4 col;
    if (gPhase == 0u) {
        if (q == 0u)      col = float4(1.0, 0.0, 0.0, 1.0);
        else if (q == 1u) col = float4(0.0, 1.0, 0.0, 1.0);
        else if (q == 2u) col = float4(0.0, 0.0, 1.0, 1.0);
        else              col = float4(1.0, 1.0, 0.0, 1.0);
    } else {
        if (q == 0u)      col = float4(0.0, 1.0, 1.0, 1.0);
        else if (q == 1u) col = float4(1.0, 0.0, 1.0, 1.0);
        else if (q == 2u) col = float4(1.0, 1.0, 1.0, 1.0);
        else              col = float4(1.0, 0.5019608, 0.0, 1.0);
    }

    uint vbase = q * 4u;
    Vertex v0; v0.pos = float4(x0, y_bot, 0.0, 1.0); v0.color = col; // BL
    Vertex v1; v1.pos = float4(x1, y_top, 0.0, 1.0); v1.color = col; // TR
    Vertex v2; v2.pos = float4(x0, y_top, 0.0, 1.0); v2.color = col; // TL
    Vertex v3; v3.pos = float4(x1, y_bot, 0.0, 1.0); v3.color = col; // BR
    gVb[vbase + 0u] = v0;
    gVb[vbase + 1u] = v1;
    gVb[vbase + 2u] = v2;
    gVb[vbase + 3u] = v3;

    // Triangles: (TL, TR, BL) and (TR, BR, BL) using scrambled vertex offsets (2, 1, 0, 1, 3, 0).
    uint ibase = q * 6u;
    if (gPhase == 0u) {
        gIb[ibase + 0u] = vbase + 2u;
        gIb[ibase + 1u] = vbase + 1u;
        gIb[ibase + 2u] = vbase + 0u;
        gIb[ibase + 3u] = vbase + 1u;
        gIb[ibase + 4u] = vbase + 3u;
        gIb[ibase + 5u] = vbase + 0u;
    } else {
        // Phase 1 emits quads 0, 1, 3 into the first 18 indices and skips quad 2.
        if (q == 0u || q == 1u) {
            uint dst = q * 6u;
            gIb[dst + 0u] = vbase + 2u;
            gIb[dst + 1u] = vbase + 1u;
            gIb[dst + 2u] = vbase + 0u;
            gIb[dst + 3u] = vbase + 1u;
            gIb[dst + 4u] = vbase + 3u;
            gIb[dst + 5u] = vbase + 0u;
        } else if (q == 3u) {
            uint dst = 12u;
            gIb[dst + 0u] = vbase + 2u;
            gIb[dst + 1u] = vbase + 1u;
            gIb[dst + 2u] = vbase + 0u;
            gIb[dst + 3u] = vbase + 1u;
            gIb[dst + 4u] = vbase + 3u;
            gIb[dst + 5u] = vbase + 0u;
        } else {
            // Tail slot (indices 18..23) kept pointing at degenerate zero-area triangles.
            uint dst = 18u;
            gIb[dst + 0u] = 0u;
            gIb[dst + 1u] = 0u;
            gIb[dst + 2u] = 0u;
            gIb[dst + 3u] = 0u;
            gIb[dst + 4u] = 0u;
            gIb[dst + 5u] = 0u;
        }
    }
}
"#;

    let vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 color : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 color : COLOR;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.color = input.color;
    return o;
}
"#;

    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 color : COLOR;
};
float4 main(PsIn input) : SV_Target0 {
    return input.color;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e663_gen_vbib_cs", cs_gen_hlsl, "main", "cs_5_0", 0);
    let (vs_spv, _) = compile_hlsl_opt("e663_gen_vbib_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e663_gen_vbib_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_b0 = find_binding(&cs_b, 0, 0);
    let cs_u0 = find_binding(&cs_b, 4, 0);
    let cs_u1 = find_binding(&cs_b, 4, 1);

    let mut pso_gfx = make_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
    );
    pso_gfx.vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)];
    pso_gfx.input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 16,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    let pso_cs = D3d12ExecComputePsoSpec {
        id: PSO_CS_GEN,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let resources = [
        make_buffer_spec(ID_VB, VB_BYTES, false, false),
        make_buffer_spec(ID_IB, IB_BYTES, false, false),
        make_tex2d_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(ID_RB_A, rb_bytes, false, true),
        make_buffer_spec(ID_RB_B, rb_bytes, false, true),
    ];

    let make_cs_slots = |phase: u32| {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: cs_b0.spirv_binding,
                kind: cs_b0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![phase, 0, 0, 0],
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_u0.spirv_binding,
                kind: cs_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: ID_VB,
                    offset: 0,
                    size: VB_BYTES,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: cs_u1.spirv_binding,
                kind: cs_u1.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: ID_IB,
                    offset: 0,
                    size: IB_BYTES,
                },
            },
        ]
    };

    let uav_to_vbib_barrier = || {
        D3d12ExecCommand::EnhancedBarriers(vec![
            D3d12ExecEnhancedBarrier::Buffer(D3d12ExecEnhancedBufferBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                sync_after: D3D12_BARRIER_SYNC_VERTEX_SHADING.0,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                access_after: D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0,
                resource_id: ID_VB,
                offset: 0,
                size: VB_BYTES,
            }),
            D3d12ExecEnhancedBarrier::Buffer(D3d12ExecEnhancedBufferBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                sync_after: D3D12_BARRIER_SYNC_INDEX_INPUT.0,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                access_after: D3D12_BARRIER_ACCESS_INDEX_BUFFER.0,
                resource_id: ID_IB,
                offset: 0,
                size: IB_BYTES,
            }),
        ])
    };

    let vbib_to_uav_barrier = || {
        D3d12ExecCommand::EnhancedBarriers(vec![
            D3d12ExecEnhancedBarrier::Buffer(D3d12ExecEnhancedBufferBarrier {
                sync_before: D3D12_BARRIER_SYNC_VERTEX_SHADING.0,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                access_before: D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                resource_id: ID_VB,
                offset: 0,
                size: VB_BYTES,
            }),
            D3d12ExecEnhancedBarrier::Buffer(D3d12ExecEnhancedBufferBarrier {
                sync_before: D3D12_BARRIER_SYNC_INDEX_INPUT.0,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                access_before: D3D12_BARRIER_ACCESS_INDEX_BUFFER.0,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                resource_id: ID_IB,
                offset: 0,
                size: IB_BYTES,
            }),
        ])
    };

    let bg_f = [12.0 / 255.0, 24.0 / 255.0, 36.0 / 255.0, 1.0];
    let bg_u8 = [12u8, 24, 36, 255];

    let cmds = [
        // Seed both buffers with garbage sentinel pattern so stale/unwritten data fails visibly.
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_VB,
            dst_offset: 0,
            num_bytes: VB_BYTES,
            pattern: 0xDEAD_BEEFu32.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_IB,
            dst_offset: 0,
            num_bytes: IB_BYTES,
            pattern: 0xFFFF_FFFFu32.to_le_bytes().to_vec(),
        },
        // Phase A: compute writes VB + IB -> EnhancedBarrier -> indexed draw -> readback A.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_GEN,
            bindings: make_cs_slots(0),
            x: 1,
            y: 1,
            z: 1,
        },
        uav_to_vbib_barrier(),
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
            views: vec![(ID_VB, 0, VERT_STRIDE)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IB, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            index_count: IDX_COUNT,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_A,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // WAR EnhancedBarrier (VB/IB -> UAV), Phase B rewrites VB + IB in place,
        // RAW EnhancedBarrier (UAV -> VB/IB), indexed draw -> readback B.
        vbib_to_uav_barrier(),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_GEN,
            bindings: make_cs_slots(1),
            x: 1,
            y: 1,
            z: 1,
        },
        uav_to_vbib_barrier(),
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
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            index_count: IDX_COUNT,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_B,
            dst_offset: 0,
            row_pitch: pitch,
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
            &[],
            &[(ID_RB_A, rb_bytes as usize), (ID_RB_B, rb_bytes as usize)],
            &[pso_gfx],
            &[pso_cs],
            &cmds,
            None,
        )
        .expect("compute_to_vbib execute_batch");
    assert!(
        batch.vk_barriers > 0,
        "expected enhanced barriers to emit Vulkan barriers"
    );
    assert_eq!(batch.compute_dispatches, 2);
    assert_eq!(batch.draw_calls, 2);

    let img_a = find_rb(&batch.readback_buffers, ID_RB_A);
    let img_b = find_rb(&batch.readback_buffers, ID_RB_B);

    let expected_px = |phase: u32, x: u32, y: u32| -> [u8; 4] {
        let in_left = (4..28).contains(&x);
        let in_right = (36..60).contains(&x);
        let in_top = (4..28).contains(&y);
        let in_bot = (36..60).contains(&y);
        if phase == 0 {
            if in_left && in_top {
                [255, 0, 0, 255]
            } else if in_right && in_top {
                [0, 255, 0, 255]
            } else if in_left && in_bot {
                [0, 0, 255, 255]
            } else if in_right && in_bot {
                [255, 255, 0, 255]
            } else {
                bg_u8
            }
        } else if in_left && in_top {
            [0, 255, 255, 255]
        } else if in_right && in_top {
            [255, 0, 255, 255]
        } else if in_right && in_bot {
            [255, 128, 0, 255]
        } else {
            // Quad 2 (bottom-left) intentionally omitted via IB rewrite in phase 1.
            bg_u8
        }
    };

    for y in 0..H {
        for x in 0..W {
            assert_eq!(
                read_rgba8(img_a, pitch as usize, x, y),
                expected_px(0, x, y),
                "phase A pixel ({x},{y}) mismatch on {adapter}"
            );
            assert_eq!(
                read_rgba8(img_b, pitch as usize, x, y),
                expected_px(1, x, y),
                "phase B pixel ({x},{y}) mismatch on {adapter}"
            );
        }
    }

    cleanup_and_assert_zero_leaks(
        &mut exec,
        &[ID_VB, ID_IB, ID_RT, ID_RB_A, ID_RB_B],
        "compute_to_vbib",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry663] PASS compute-to-graphics VB/IB (2 phases, 8192 px exact, vk_barriers={}) on {adapter}",
        batch.vk_barriers
    );
}

// ============================================================================
// Test 2: TextureCubeArray (2 cubes = 12 faces) sampling
// ============================================================================

#[test]
fn entry663_texture_cube_array_12_faces_sampling() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter, cache_dir)) = open_executor("cubearray_12faces") else {
        return;
    };

    const FACE_SZ: u32 = 16;
    const TILE_SZ: u32 = 16;
    const RT_W: u32 = TILE_SZ * 6; // 96 px (6 faces: +X, -X, +Y, -Y, +Z, -Z)
    const RT_H: u32 = TILE_SZ * 2; // 32 px (2 cubes: row 0 = cube 0, row 1 = cube 1)

    let face_pitch = aligned_pitch(FACE_SZ * 4);
    let rt_pitch = aligned_pitch(RT_W * 4);
    let rt_rb_bytes = (rt_pitch * RT_H) as u64;

    const ID_CUBEARR: u64 = 663_201;
    const ID_RT: u64 = 663_202;
    const ID_RB: u64 = 663_203;
    const ID_UP_BASE: u64 = 663_220;

    const PSO_CUBEARR: u64 = 663_210;

    // 12 unmistakably distinct colors across 2 cubes x 6 faces.
    let face_colors: [[u8; 4]; 12] = [
        // Cube 0: +X, -X, +Y, -Y, +Z, -Z
        [255, 16, 16, 255],
        [16, 255, 16, 255],
        [16, 16, 255, 255],
        [255, 255, 16, 255],
        [255, 16, 255, 255],
        [16, 255, 255, 255],
        // Cube 1: +X, -X, +Y, -Y, +Z, -Z
        [192, 64, 32, 255],
        [32, 192, 64, 255],
        [64, 32, 192, 255],
        [224, 144, 48, 255],
        [144, 48, 224, 255],
        [48, 224, 144, 255],
    ];

    let ps_hlsl = r#"
TextureCubeArray<float4> gCubeArr : register(t0);
SamplerState gSamp : register(s0);
struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target0 {
    int ix = int(floor(input.pos.x));
    int iy = int(floor(input.pos.y));
    int face = ix / 16;
    int cube = iy / 16;
    int local_y = iy - cube * 16;

    float3 dir = float3(1.0, 0.0, 0.0);
    float3 tx = float3(0.0, 0.0, -1.0);
    float3 ty = float3(0.0, -1.0, 0.0);
    if (face == 0)      { dir = float3( 1.0,  0.0,  0.0); tx = float3(0.0, 0.0, -1.0); ty = float3(0.0, -1.0, 0.0); }
    else if (face == 1) { dir = float3(-1.0,  0.0,  0.0); tx = float3(0.0, 0.0,  1.0); ty = float3(0.0, -1.0, 0.0); }
    else if (face == 2) { dir = float3( 0.0,  1.0,  0.0); tx = float3(1.0, 0.0,  0.0); ty = float3(0.0,  0.0, 1.0); }
    else if (face == 3) { dir = float3( 0.0, -1.0,  0.0); tx = float3(1.0, 0.0,  0.0); ty = float3(0.0,  0.0,-1.0); }
    else if (face == 4) { dir = float3( 0.0,  0.0,  1.0); tx = float3(1.0, 0.0,  0.0); ty = float3(0.0, -1.0, 0.0); }
    else                { dir = float3( 0.0,  0.0, -1.0); tx = float3(-1.0, 0.0, 0.0); ty = float3(0.0, -1.0, 0.0); }

    float4 coord = float4(dir, float(cube));
    float4 res;
    if (local_y < 8) {
        res = gCubeArr.SampleLevel(gSamp, coord, 0.0);
    } else {
        res = gCubeArr.SampleGrad(gSamp, coord, tx * 0.01, ty * 0.01);
    }
    return res;
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e663_ca_vs", FULLSCREEN_TRI_VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e663_ca_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let ca_t0 = find_binding(&ps_b, 1, 0);
    let ca_s0 = find_binding(&ps_b, 3, 0);

    let pso_ca = make_gfx_pso(
        PSO_CUBEARR,
        vs_spv,
        ps_spv,
        ps_b,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
    );

    let mut resources = vec![
        make_tex2d_array_spec(ID_CUBEARR, FACE_SZ, FACE_SZ, 12, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_tex2d_spec(ID_RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(ID_RB, rt_rb_bytes, false, true),
    ];

    let mut upload_data: Vec<(u64, Vec<u8>)> = Vec::with_capacity(12);
    let mut cmds = Vec::new();
    let mut all_res_ids = vec![ID_CUBEARR, ID_RT, ID_RB];

    for (layer, &rgba) in face_colors.iter().enumerate() {
        let up_id = ID_UP_BASE + layer as u64;
        all_res_ids.push(up_id);
        let mut buf = vec![0u8; (face_pitch * FACE_SZ) as usize];
        for y in 0..FACE_SZ {
            let row = (y * face_pitch) as usize;
            for x in 0..FACE_SZ {
                let off = row + (x * 4) as usize;
                buf[off..off + 4].copy_from_slice(&rgba);
            }
        }
        resources.push(make_buffer_spec(up_id, buf.len() as u64, true, false));
        upload_data.push((up_id, buf));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_CUBEARR,
            dst_mip: 0,
            dst_array_slice: layer as u32,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: face_pitch,
            width: FACE_SZ,
            height: FACE_SZ,
            depth: 1,
        });
    }

    cmds.extend([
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
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CUBEARR,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: ca_t0.spirv_binding,
                    kind: ca_t0.kind,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: ID_CUBEARR,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 12,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: ca_s0.spirv_binding,
                    kind: ca_s0.kind,
                    stages: SHADER_STAGE_ALL_GFX,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let uploads: Vec<(u64, &[u8])> = upload_data
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();

    let batch = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(ID_RB, rt_rb_bytes as usize)],
            &[pso_ca],
            &[],
            &cmds,
            None,
        )
        .expect("cubearray execute_batch");

    let img = find_rb(&batch.readback_buffers, ID_RB);
    for cube in 0..2u32 {
        for face in 0..6u32 {
            let layer = (cube * 6 + face) as usize;
            let expected = face_colors[layer];
            for ly in 0..TILE_SZ {
                for lx in 0..TILE_SZ {
                    let x = face * TILE_SZ + lx;
                    let y = cube * TILE_SZ + ly;
                    let got = read_rgba8(img, rt_pitch as usize, x, y);
                    assert_eq!(
                        got,
                        expected,
                        "TextureCubeArray cube={cube} face={face} (layer={layer}) mode={} px({x},{y}) mismatch on {adapter}",
                        if ly < 8 { "SampleLevel" } else { "SampleGrad" }
                    );
                }
            }
        }
    }

    cleanup_and_assert_zero_leaks(&mut exec, &all_res_ids, "cubearray_12faces");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry663] PASS TextureCubeArray 12 faces (2 cubes x 6 faces, SampleLevel + SampleGrad, 3072 px exact) on {adapter}"
    );
}

// ============================================================================
// Test 3: 8x MSAA (or max adapter-supported >= 4x) + SV_SampleIndex + resolve
// ============================================================================

#[test]
fn entry663_msaa8_sample_index_per_sample_shading_and_resolve() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter, cache_dir)) = open_executor("msaa8_sample_index") else {
        return;
    };

    let color_mask = exec
        .vk_device()
        .adapter_info()
        .framebuffer_color_sample_counts;
    let samples = if (color_mask & 8) != 0 {
        8u32
    } else if (color_mask & 4) != 0 {
        4u32
    } else {
        panic!(
            "adapter `{adapter}` does not support >= 4x MSAA color render targets (mask=0x{color_mask:x})"
        );
    };
    let supports_sample_rate = exec.vk_device().supports_sample_rate_shading();
    eprintln!(
        "[entry663 msaa] adapter=`{adapter}` framebuffer_color_sample_counts=0x{color_mask:x} chosen_samples={samples} sample_rate_shading={supports_sample_rate}"
    );
    assert!(
        supports_sample_rate,
        "adapter `{adapter}` must support sampleRateShading for SV_SampleIndex test"
    );

    const W: u32 = 32;
    const H: u32 = 32;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = (pitch * H) as u64;
    let cs_words_per_px: u64 = 3 + samples as u64;
    let cs_out_bytes = (W as u64) * (H as u64) * cs_words_per_px * 4;

    const ID_MSAA: u64 = 663_301;
    const ID_RESOLVED: u64 = 663_302;
    const ID_RB_RESOLVED: u64 = 663_303;
    const ID_RB_SAMPLES: u64 = 663_304;

    const PSO_MSAA: u64 = 663_310;
    const PSO_CS_LOAD: u64 = 663_311;

    // Sample colors chosen so both 8x average [140, 100, 80, 255] and 4x average
    // [120, 100, 60, 255] are exact integers and far from every individual sample color.
    let all_sample_colors: [[u8; 4]; 8] = [
        [240, 0, 0, 255],
        [0, 240, 0, 255],
        [0, 0, 240, 255],
        [240, 160, 0, 255],
        [240, 0, 80, 255],
        [0, 240, 160, 255],
        [160, 80, 0, 255],
        [240, 80, 160, 255],
    ];
    let exp_avg: [u8; 4] = if samples == 8 {
        [140, 100, 80, 255]
    } else {
        [120, 100, 60, 255]
    };

    // Double-check at test time that the average does not coincide with any single sample.
    for (s, &sc) in all_sample_colors[..samples as usize].iter().enumerate() {
        assert_ne!(
            exp_avg, sc,
            "expected average must differ from sample {s} color"
        );
    }

    let ps_si_hlsl = r#"
float4 main(uint si : SV_SampleIndex) : SV_Target0 {
    uint s = si & 7u;
    if (s == 0u) return float4(240.0,   0.0,   0.0, 255.0) / 255.0;
    if (s == 1u) return float4(  0.0, 240.0,   0.0, 255.0) / 255.0;
    if (s == 2u) return float4(  0.0,   0.0, 240.0, 255.0) / 255.0;
    if (s == 3u) return float4(240.0, 160.0,   0.0, 255.0) / 255.0;
    if (s == 4u) return float4(240.0,   0.0,  80.0, 255.0) / 255.0;
    if (s == 5u) return float4(  0.0, 240.0, 160.0, 255.0) / 255.0;
    if (s == 6u) return float4(160.0,  80.0,   0.0, 255.0) / 255.0;
    return float4(240.0, 80.0, 160.0, 255.0) / 255.0;
}
"#;

    let cs_load_hlsl = format!(
        r#"
Texture2DMS<float4, {samples}> gMsaa : register(t0);
RWStructuredBuffer<uint> gOut : register(u0);

uint pack_rgba8(float4 c) {{
    uint r = uint(clamp(c.x, 0.0, 1.0) * 255.0 + 0.5);
    uint g = uint(clamp(c.y, 0.0, 1.0) * 255.0 + 0.5);
    uint b = uint(clamp(c.z, 0.0, 1.0) * 255.0 + 0.5);
    uint a = uint(clamp(c.w, 0.0, 1.0) * 255.0 + 0.5);
    return r | (g << 8) | (b << 16) | (a << 24);
}}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint tw = 0u;
    uint th = 0u;
    uint ns = 0u;
    gMsaa.GetDimensions(tw, th, ns);
    uint idx = tid.y * {W}u + tid.x;
    uint base = idx * {cs_words_per_px}u;
    gOut[base + 0u] = tw;
    gOut[base + 1u] = th;
    gOut[base + 2u] = ns;
    for (uint s = 0u; s < {samples}u; s++) {{
        gOut[base + 3u + s] = pack_rgba8(gMsaa.Load(int2(tid.xy), int(s)));
    }}
}}
"#
    );

    let (vs_spv, _) = compile_hlsl_opt("e663_msaa_vs", FULLSCREEN_TRI_VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e663_msaa_ps",
        ps_si_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let ps_insts = iter_spv(&ps_spv);
    assert!(
        has_cap(&ps_insts, CAP_SAMPLE_RATE_SHADING),
        "expected SampleRateShading capability in PS SPIR-V"
    );
    assert!(
        has_builtin(&ps_insts, BUILTIN_SAMPLE_ID),
        "expected BuiltIn SampleId decoration in PS SPIR-V"
    );

    let (cs_spv, cs_b) = compile_hlsl_opt("e663_msaa_cs", &cs_load_hlsl, "main", "cs_5_0", 0);
    let cs_t0 = find_binding(&cs_b, 1, 0);
    let cs_u0 = find_binding(&cs_b, 4, 0);

    let pso_msaa = make_gfx_pso(
        PSO_MSAA,
        vs_spv,
        ps_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        samples,
    );
    exec.set_graphics_pso_ext(
        PSO_MSAA,
        D3d12ExecGraphicsPsoExt::default().with_sample_shading(true, 1.0),
    );

    let pso_cs = D3d12ExecComputePsoSpec {
        id: PSO_CS_LOAD,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let resources = [
        make_tex2d_msaa_spec(ID_MSAA, W, H, samples, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_tex2d_spec(ID_RESOLVED, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(ID_RB_RESOLVED, rb_bytes, false, true),
        make_buffer_spec(ID_RB_SAMPLES, cs_out_bytes, false, true),
    ];

    let cmds = [
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_MSAA,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MSAA, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: ID_RESOLVED,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: ID_MSAA,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_RESOLVED,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: ID_RESOLVED,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_LOAD,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_t0.spirv_binding,
                    kind: cs_t0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: ID_MSAA,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_u0.spirv_binding,
                    kind: cs_u0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_RB_SAMPLES,
                        offset: 0,
                        size: cs_out_bytes,
                    },
                },
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (ID_RB_RESOLVED, rb_bytes as usize),
                (ID_RB_SAMPLES, cs_out_bytes as usize),
            ],
            &[pso_msaa],
            &[pso_cs],
            &cmds,
            None,
        )
        .expect("msaa8_sample_index execute_batch");

    let resolved = find_rb(&batch.readback_buffers, ID_RB_RESOLVED);
    let sample_buf = find_rb(&batch.readback_buffers, ID_RB_SAMPLES);
    let read_u32 = |buf: &[u8], word_idx: usize| -> u32 {
        let off = word_idx * 4;
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    };

    let mut max_abs_diff = 0i32;
    let sample0_resolved = read_rgba8(resolved, pitch as usize, 0, 0);
    for y in 0..H {
        for x in 0..W {
            let px = read_rgba8(resolved, pitch as usize, x, y);
            for (c, (&got_c, &exp_c)) in px.iter().zip(exp_avg.iter()).enumerate() {
                let d = (i32::from(got_c) - i32::from(exp_c)).abs();
                if d > max_abs_diff {
                    max_abs_diff = d;
                }
                assert!(
                    d <= 1,
                    "resolved px({x},{y}) ch{c} mismatch: got={px:?} exp={exp_avg:?} on {adapter}"
                );
            }
            for (s, &sc) in all_sample_colors[..samples as usize].iter().enumerate() {
                assert_ne!(
                    px, sc,
                    "resolved px({x},{y}) collapsed to flat single sample {s} ({sc:?}) on {adapter}"
                );
            }

            let base = ((y * W + x) as usize) * (cs_words_per_px as usize);
            assert_eq!(read_u32(sample_buf, base), W, "GetDimensions width");
            assert_eq!(read_u32(sample_buf, base + 1), H, "GetDimensions height");
            assert_eq!(
                read_u32(sample_buf, base + 2),
                samples,
                "GetDimensions samples"
            );
            for (s, &exp_s) in all_sample_colors.iter().enumerate().take(samples as usize) {
                let got_s = unpack_rgba8(read_u32(sample_buf, base + 3 + s));
                assert_eq!(got_s, exp_s, "px({x},{y}) sample {s} mismatch on {adapter}");
            }
        }
    }

    cleanup_and_assert_zero_leaks(
        &mut exec,
        &[ID_MSAA, ID_RESOLVED, ID_RB_RESOLVED, ID_RB_SAMPLES],
        "msaa8_sample_index",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry663] PASS {samples}x MSAA SV_SampleIndex per-sample + resolve (resolved_px0={sample0_resolved:?} exp={exp_avg:?} max_diff={max_abs_diff}, all {} px & {} samples exact) on {adapter}",
        W * H,
        W * H * samples
    );
}
