//! Entry #671: Dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Sampler matrix: `ANISOTROPIC` (16x) + `BORDER` custom RGBA border color + `WRAP` / `MIRROR` /
//!    `CLAMP` across out-of-range UVs `[-0.5, 1.5]`, plus positive `MipLODBias` selection across a
//!    6-mip solid-per-mip texture using implicit-LOD `Sample`.
//! 2. 8-pass chained Compute-to-Compute `UAV` barrier ping-pong (`RWStructuredBuffer<uint>`):
//!    8 sequential compute passes in one command list separated by explicit `UAV` barriers where
//!    pass `k` transforms every element (`val = val * 3 + k + 1`) read from pass `k - 1`, asserting
//!    exact final arithmetic across all 1,024 elements.
//! 3. Hardware GPU queries (`OCCLUSION`, `BINARY_OCCLUSION`, `TIMESTAMP` + `GetTimestampFrequency`):
//!    renders a visible `32x32` quad (asserting exact occlusion count = 1,024 and exact binary
//!    occlusion = 1), renders a fully depth-occluded quad behind it (asserting occlusion = 0 and
//!    binary occlusion = 0), and brackets GPU work with two `TIMESTAMP` queries asserting monotonic
//!    `t1 >= t0` and non-zero timestamp frequency.
//! 4. Asserts `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0` (and zero tracked
//!    bytes / recycled standby slabs) on teardown for every test.

use al_rhi::d3d12_vk_exec::{
    timestamp_delta_ticks, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION, D3D12_QUERY_TYPE_TIMESTAMP,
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
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_ANISOTROPIC: u32 = 0x55;
const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
const D3D12_TEXTURE_ADDRESS_MODE_MIRROR: u32 = 2;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_ADDRESS_MODE_BORDER: u32 = 4;

const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry671")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry671_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry671 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    eprintln!(
        "[entry671] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} aniso={} (max={:.1}) custom_border={} (max={}) max_lod_bias={:.1} ts_period_ns={:.4} gfx_ts_bits={}",
        info.vendor_id,
        info.device_id,
        vk_dev.supports_sampler_anisotropy(),
        vk_dev.max_sampler_anisotropy(),
        info.custom_border_color,
        info.max_custom_border_color_samplers,
        vk_dev.max_sampler_lod_bias(),
        info.timestamp_period_ns(),
        info.graphics_timestamp_valid_bits,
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
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format,
            is_depth,
            is_rtv,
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
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let depth_enable = dsv_format != 0;
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs: Vec::new(),
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write: depth_enable,
        depth_func: if depth_enable {
            D3D12_COMPARISON_FUNC_LESS
        } else {
            D3D12_COMPARISON_FUNC_ALWAYS
        },
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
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
        dsv_format,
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
        "[entry671 leaks] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
        .1
        .as_slice()
}

fn pixel_at(buf: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn pack_quad_pos_uv(pos: [f32; 4], uv: [f32; 4]) -> Vec<u8> {
    let [x0, y0, x1, y1] = pos;
    let [u0, v0, u1, v1] = uv;
    // Positions are in NDC [-1, 1] with y0 at top and y1 at bottom for Vulkan/D3D12 rasterization.
    let verts: [[f32; 6]; 6] = [
        [x0, y0, 0.5, 1.0, u0, v0],
        [x1, y0, 0.5, 1.0, u1, v0],
        [x1, y1, 0.5, 1.0, u1, v1],
        [x0, y0, 0.5, 1.0, u0, v0],
        [x1, y1, 0.5, 1.0, u1, v1],
        [x0, y1, 0.5, 1.0, u0, v1],
    ];
    let mut out = Vec::with_capacity(verts.len() * 24);
    for v in &verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

fn checkerboard_color(u: f32, v: f32) -> [u8; 4] {
    match (u >= 0.5, v >= 0.5) {
        (false, false) => [255, 0, 0, 255],
        (true, false) => [0, 255, 0, 255],
        (false, true) => [0, 0, 255, 255],
        (true, true) => [255, 255, 0, 255],
    }
}

fn mirror_coord(t: f32) -> f32 {
    let p = t.rem_euclid(2.0);
    if p < 1.0 {
        p
    } else {
        2.0 - p
    }
}

fn aniso_sampler(
    address_mode: u32,
    mip_lod_bias: f32,
    custom_border_rgba: Option<[f32; 4]>,
    max_lod: f32,
) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_ANISOTROPIC,
        address_u: address_mode,
        address_v: address_mode,
        address_w: address_mode,
        mip_lod_bias,
        max_anisotropy: 16,
        comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
        border_color: 0,
        custom_border_rgba,
        min_lod: 0.0,
        max_lod,
    }
}

// ============================================================================
// Test 1: ANISOTROPIC (16x) + custom RGBA BORDER + WRAP / MIRROR / CLAMP + MipLODBias
// ============================================================================

#[test]
fn sampler_matrix_aniso16_custom_border_wrap_mirror_clamp_and_mip_lod_bias() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("sampler_matrix") else {
        return;
    };
    let vk_info = exec.vulkan_device().adapter_info();
    assert!(
        vk_info.custom_border_color,
        "{adapter_name}: expected VK_EXT_custom_border_color support"
    );
    assert!(
        exec.vulkan_device().supports_sampler_anisotropy(),
        "{adapter_name}: expected samplerAnisotropy support"
    );

    const VS_HLSL: &str = r#"
struct VSIn {
    float4 pos : POSITION;
    float2 uv  : TEXCOORD0;
};
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut main(VSIn input) {
    VSOut o;
    o.pos = input.pos;
    o.uv = input.uv;
    return o;
}
"#;
    const PS_HLSL: &str = r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);
struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PSIn input) : SV_Target {
    return g_tex.Sample(g_samp, input.uv);
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e671_samp_vs", VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_binds) = compile_hlsl_opt(
        "e671_samp_ps",
        PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let t0_bind = find_binding(&ps_binds, 1, 0);
    let s0_bind = find_binding(&ps_binds, 3, 0);

    let input_elements = vec![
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
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 16,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    const PSO_ID: u64 = 67101;
    let mut pso = make_gfx_pso(
        PSO_ID,
        vs_spv,
        ps_spv,
        ps_binds,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso.vs_inputs = vec![
        ("POSITION".to_string(), 0, 0),
        ("TEXCOORD".to_string(), 0, 1),
    ];

    // Build two 32x32 6-mip RGBA8 textures:
    // 1. Mipped 2x2 color checkerboard for address-mode verification (BORDER/WRAP/MIRROR/CLAMP).
    // 2. Solid color per mip level for exact positive MipLODBias verification.
    const MIP_COUNT: u32 = 6;
    const TEX_SIZE: u32 = 32;
    const MIP_COLORS: [[u8; 4]; MIP_COUNT as usize] = [
        [255, 0, 0, 255],   // mip 0: red
        [0, 255, 0, 255],   // mip 1: green
        [0, 0, 255, 255],   // mip 2: blue
        [255, 255, 0, 255], // mip 3: yellow
        [255, 0, 255, 255], // mip 4: magenta
        [0, 255, 255, 255], // mip 5: cyan
    ];

    let mut checker_upload = Vec::new();
    let mut mip_color_upload = Vec::new();
    let mut mip_layouts = Vec::with_capacity(MIP_COUNT as usize);
    let mut offset = 0u64;
    for mip in 0..MIP_COUNT {
        let dim = (TEX_SIZE >> mip).max(1);
        let pitch = aligned_pitch(dim * 4);
        let level_bytes = (pitch * dim) as usize;
        let mut checker_lvl = vec![0u8; level_bytes];
        let mut solid_lvl = vec![0u8; level_bytes];
        let solid = MIP_COLORS[mip as usize];
        for y in 0..dim {
            for x in 0..dim {
                let u = (x as f32 + 0.5) / dim as f32;
                let v = (y as f32 + 0.5) / dim as f32;
                let c = checkerboard_color(u, v);
                let p = (y * pitch + x * 4) as usize;
                checker_lvl[p..p + 4].copy_from_slice(&c);
                solid_lvl[p..p + 4].copy_from_slice(&solid);
            }
        }
        checker_upload.extend_from_slice(&checker_lvl);
        mip_color_upload.extend_from_slice(&solid_lvl);
        mip_layouts.push((mip, dim, pitch, offset));
        offset += level_bytes as u64;
    }

    // Quad geometry in D3D12 NDC (+Y up, -Y down; flipped to +Y-down screen space by negative-height viewport):
    // - Address matrix: four 64x64 quadrants on a 128x128 RT, UV spanning [-0.5, 1.5]
    //   so (du/dx) * TEX_SIZE = (2.0 / 64.0) * 32.0 = 1.0 -> exact base LOD 0.0.
    let mut vb_addr = Vec::new();
    vb_addr.extend_from_slice(&pack_quad_pos_uv(
        [-1.0, 1.0, 0.0, 0.0],
        [-0.5, -0.5, 1.5, 1.5],
    )); // Q0 TL
    vb_addr.extend_from_slice(&pack_quad_pos_uv(
        [0.0, 1.0, 1.0, 0.0],
        [-0.5, -0.5, 1.5, 1.5],
    )); // Q1 TR
    vb_addr.extend_from_slice(&pack_quad_pos_uv(
        [-1.0, 0.0, 0.0, -1.0],
        [-0.5, -0.5, 1.5, 1.5],
    )); // Q2 BL
    vb_addr.extend_from_slice(&pack_quad_pos_uv(
        [0.0, 0.0, 1.0, -1.0],
        [-0.5, -0.5, 1.5, 1.5],
    )); // Q3 BR

    // - MipLODBias matrix: four 32x32 quadrants on a 64x64 RT, UV spanning [0.0, 1.0]
    //   so (du/dx) * TEX_SIZE = (1.0 / 32.0) * 32.0 = 1.0 -> exact base LOD 0.0.
    let mut vb_bias = Vec::new();
    vb_bias.extend_from_slice(&pack_quad_pos_uv(
        [-1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
    )); // Q0 TL
    vb_bias.extend_from_slice(&pack_quad_pos_uv(
        [0.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
    )); // Q1 TR
    vb_bias.extend_from_slice(&pack_quad_pos_uv(
        [-1.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0, 1.0],
    )); // Q2 BL
    vb_bias.extend_from_slice(&pack_quad_pos_uv(
        [0.0, 0.0, 1.0, -1.0],
        [0.0, 0.0, 1.0, 1.0],
    )); // Q3 BR

    const ADDR_W: u32 = 128;
    const ADDR_H: u32 = 128;
    let addr_pitch = aligned_pitch(ADDR_W * 4);
    let addr_rb_bytes = (addr_pitch * ADDR_H) as usize;

    const BIAS_W: u32 = 64;
    const BIAS_H: u32 = 64;
    let bias_pitch = aligned_pitch(BIAS_W * 4);
    let bias_rb_bytes = (bias_pitch * BIAS_H) as usize;

    const ID_TEX_CHECKER: u64 = 1001;
    const ID_TEX_MIPCOL: u64 = 1002;
    const ID_UP_CHECKER: u64 = 1003;
    const ID_UP_MIPCOL: u64 = 1004;
    const ID_VB_ADDR: u64 = 1005;
    const ID_VB_BIAS: u64 = 1006;
    const ID_RT_ADDR: u64 = 1007;
    const ID_RT_BIAS: u64 = 1008;
    const ID_RB_ADDR: u64 = 1009;
    const ID_RB_BIAS: u64 = 1010;
    let all_ids = [
        ID_TEX_CHECKER,
        ID_TEX_MIPCOL,
        ID_UP_CHECKER,
        ID_UP_MIPCOL,
        ID_VB_ADDR,
        ID_VB_BIAS,
        ID_RT_ADDR,
        ID_RT_BIAS,
        ID_RB_ADDR,
        ID_RB_BIAS,
    ];

    let resources = vec![
        make_tex2d_spec(
            ID_TEX_CHECKER,
            TEX_SIZE,
            TEX_SIZE,
            MIP_COUNT,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_TEX_MIPCOL,
            TEX_SIZE,
            TEX_SIZE,
            MIP_COUNT,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(ID_UP_CHECKER, checker_upload.len() as u64, true, false),
        make_buffer_spec(ID_UP_MIPCOL, mip_color_upload.len() as u64, true, false),
        make_buffer_spec(ID_VB_ADDR, vb_addr.len() as u64, true, false),
        make_buffer_spec(ID_VB_BIAS, vb_bias.len() as u64, true, false),
        make_tex2d_spec(
            ID_RT_ADDR,
            ADDR_W,
            ADDR_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            ID_RT_BIAS,
            BIAS_W,
            BIAS_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RB_ADDR, addr_rb_bytes as u64, false, true),
        make_buffer_spec(ID_RB_BIAS, bias_rb_bytes as u64, false, true),
    ];

    let custom_rgba_u8: [u8; 4] = [51, 153, 204, 255];
    let custom_rgba_f32: [f32; 4] = [
        custom_rgba_u8[0] as f32 / 255.0,
        custom_rgba_u8[1] as f32 / 255.0,
        custom_rgba_u8[2] as f32 / 255.0,
        1.0,
    ];

    let make_slots = |tex_id: u64, samp: D3d12ExecResolvedBinding| -> Vec<D3d12ExecBoundSlot> {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: t0_bind.spirv_binding,
                kind: t0_bind.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: tex_id,
                    most_detailed_mip: 0,
                    mip_levels: MIP_COUNT,
                    first_array_slice: 0,
                    array_size: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: 4,
                    shader_4_component_mapping: 0x1688,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: s0_bind.spirv_binding,
                kind: s0_bind.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: samp,
            },
        ]
    };

    let mut cmds = Vec::new();
    for &(mip, dim, pitch, off) in &mip_layouts {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_CHECKER,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_CHECKER,
            src_offset: off,
            row_pitch: pitch,
            width: dim,
            height: dim,
            depth: 1,
        });
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_MIPCOL,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_MIPCOL,
            src_offset: off,
            row_pitch: pitch,
            width: dim,
            height: dim,
            depth: 1,
        });
    }

    // Pass 1: Address-mode matrix (BORDER custom RGBA, WRAP, MIRROR, CLAMP) with ANISOTROPIC 16x.
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_ADDR, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_RT_ADDR,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        ADDR_W as f32,
        ADDR_H as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        ADDR_W as i32,
        ADDR_H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(ID_VB_ADDR, 0, 24)],
    });

    let addr_samplers = [
        aniso_sampler(
            D3D12_TEXTURE_ADDRESS_MODE_BORDER,
            0.0,
            Some(custom_rgba_f32),
            5.0,
        ),
        aniso_sampler(D3D12_TEXTURE_ADDRESS_MODE_WRAP, 0.0, None, 5.0),
        aniso_sampler(D3D12_TEXTURE_ADDRESS_MODE_MIRROR, 0.0, None, 5.0),
        aniso_sampler(D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0.0, None, 5.0),
    ];
    for (q, samp) in addr_samplers.into_iter().enumerate() {
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: make_slots(ID_TEX_CHECKER, samp),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: (q * 6) as u32,
            first_instance: 0,
        });
    }

    // Pass 2: Positive MipLODBias selection (0.0, 2.0, 3.0, 4.0) with ANISOTROPIC 16x.
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_BIAS, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_RT_BIAS,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        BIAS_W as f32,
        BIAS_H as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        BIAS_W as i32,
        BIAS_H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(ID_VB_BIAS, 0, 24)],
    });

    let bias_cases: [(f32, usize); 4] = [(0.0, 0), (2.0, 2), (3.0, 3), (4.0, 4)];
    for (q, &(bias, _expected_mip)) in bias_cases.iter().enumerate() {
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: make_slots(
                ID_TEX_MIPCOL,
                aniso_sampler(D3D12_TEXTURE_ADDRESS_MODE_CLAMP, bias, None, 5.0),
            ),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: (q * 6) as u32,
            first_instance: 0,
        });
    }

    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_ADDR,
        dst_offset: 0,
        row_pitch: addr_pitch,
        width: ADDR_W,
        height: ADDR_H,
        src_tex_id: ID_RT_ADDR,
        src_mip: 0,
        src_array_slice: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_BIAS,
        dst_offset: 0,
        row_pitch: bias_pitch,
        width: BIAS_W,
        height: BIAS_H,
        src_tex_id: ID_RT_BIAS,
        src_mip: 0,
        src_array_slice: 0,
    });

    let out = exec
        .execute_batch(
            &resources,
            &[
                (ID_UP_CHECKER, &checker_upload),
                (ID_UP_MIPCOL, &mip_color_upload),
                (ID_VB_ADDR, &vb_addr),
                (ID_VB_BIAS, &vb_bias),
            ],
            &[(ID_RB_ADDR, addr_rb_bytes), (ID_RB_BIAS, bias_rb_bytes)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("sampler matrix batch");

    let addr_buf = find_rb(&out.readback_buffers, ID_RB_ADDR);
    let mut addr_checked = 0usize;
    let mut border_checked = 0usize;
    let mut max_addr_diff = 0u8;

    // Skip pixels within 0.12 UV of any tile or cell edge so linear/aniso filter taps remain pure.
    let is_safe_coord = |t: f32| -> bool {
        let f = t.rem_euclid(0.5);
        f > 0.12 && f < 0.38
    };
    for q in 0..4u32 {
        let qx = (q % 2) * 64;
        let qy = (q / 2) * 64;
        for ly in 2..62u32 {
            let v = -0.5 + ((ly as f32 + 0.5) / 64.0) * 2.0;
            if !is_safe_coord(v) {
                continue;
            }
            for lx in 2..62u32 {
                let u = -0.5 + ((lx as f32 + 0.5) / 64.0) * 2.0;
                if !is_safe_coord(u) {
                    continue;
                }
                let expected = match q {
                    0 => {
                        if u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 {
                            border_checked += 1;
                            custom_rgba_u8
                        } else {
                            checkerboard_color(u, v)
                        }
                    }
                    1 => checkerboard_color(u.rem_euclid(1.0), v.rem_euclid(1.0)),
                    2 => checkerboard_color(mirror_coord(u), mirror_coord(v)),
                    3 => checkerboard_color(u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)),
                    _ => unreachable!(),
                };
                let got = pixel_at(addr_buf, addr_pitch, qx + lx, qy + ly);
                for c in 0..4 {
                    max_addr_diff = max_addr_diff.max(got[c].abs_diff(expected[c]));
                }
                assert_eq!(
                    got,
                    expected,
                    "{adapter_name}: addr q={q} px=({},{}) uv=({u:.3},{v:.3}) got={got:?} expected={expected:?}",
                    qx + lx,
                    qy + ly,
                );
                addr_checked += 1;
            }
        }
    }
    assert!(
        border_checked >= 500,
        "expected many out-of-range border pixels checked, got {border_checked}"
    );

    let bias_buf = find_rb(&out.readback_buffers, ID_RB_BIAS);
    let mut bias_checked = 0usize;
    let mut max_bias_diff = 0u8;
    for (q, &(bias, expected_mip)) in bias_cases.iter().enumerate() {
        let qx = (q as u32 % 2) * 32;
        let qy = (q as u32 / 2) * 32;
        let expected = MIP_COLORS[expected_mip];
        for ly in 2..30u32 {
            for lx in 2..30u32 {
                let got = pixel_at(bias_buf, bias_pitch, qx + lx, qy + ly);
                for c in 0..4 {
                    max_bias_diff = max_bias_diff.max(got[c].abs_diff(expected[c]));
                }
                assert_eq!(
                    got,
                    expected,
                    "{adapter_name}: MipLODBias={bias} (mip {expected_mip}) px=({},{}) got={got:?} expected={expected:?}",
                    qx + lx,
                    qy + ly,
                );
                bias_checked += 1;
            }
        }
    }

    eprintln!(
        "[entry671 sampler] {adapter_name}: addr_checked={addr_checked} border_checked={border_checked} max_addr_diff={max_addr_diff} bias_checked={bias_checked} max_bias_diff={max_bias_diff}"
    );

    cleanup_and_assert_zero_leaks(&mut exec, &all_ids, "sampler_matrix");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: 8-pass chained Compute-to-Compute UAV barrier ping-pong
// ============================================================================

#[test]
fn chained_8pass_compute_uav_barrier_ping_pong() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("uav_chain8") else {
        return;
    };

    const ELEM_COUNT: u32 = 1024;
    const BUF_BYTES: u64 = (ELEM_COUNT as u64) * 4;
    const PASS_COUNT: u32 = 8;

    const CS_HLSL: &str = r#"
cbuffer Params : register(b0) {
    uint g_pass;
    uint g_count;
    uint g_pad0;
    uint g_pad1;
};
RWStructuredBuffer<uint> g_src : register(u0);
RWStructuredBuffer<uint> g_dst : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    if (i < g_count) {
        g_dst[i] = g_src[i] * 3u + g_pass + 1u;
    }
}
"#;

    let (cs_spv, cs_binds) = compile_hlsl_opt("e671_uav_chain_cs", CS_HLSL, "main", "cs_5_0", 0);
    let b0_bind = find_binding(&cs_binds, 0, 0);
    let u0_bind = find_binding(&cs_binds, 4, 0);
    let u1_bind = find_binding(&cs_binds, 4, 1);

    const CS_PSO_ID: u64 = 67102;
    let cs_pso = D3d12ExecComputePsoSpec {
        id: CS_PSO_ID,
        cs_spirv: cs_spv,
        bindings: cs_binds,
    };

    let mut seed_bytes = Vec::with_capacity(BUF_BYTES as usize);
    for i in 0..ELEM_COUNT {
        seed_bytes.extend_from_slice(&(i * 7 + 3).to_le_bytes());
    }

    // One 256-byte aligned CBV slice per pass so every pass reads its own distinct `k`.
    let mut params_bytes = vec![0u8; (PASS_COUNT as usize) * 256];
    for k in 0..PASS_COUNT {
        let base = (k as usize) * 256;
        params_bytes[base..base + 4].copy_from_slice(&k.to_le_bytes());
        params_bytes[base + 4..base + 8].copy_from_slice(&ELEM_COUNT.to_le_bytes());
    }

    const ID_SEED: u64 = 2001;
    const ID_PARAMS: u64 = 2002;
    const ID_BUF_A: u64 = 2003;
    const ID_BUF_B: u64 = 2004;
    const ID_RB: u64 = 2005;
    let all_ids = [ID_SEED, ID_PARAMS, ID_BUF_A, ID_BUF_B, ID_RB];

    let resources = vec![
        make_buffer_spec(ID_SEED, BUF_BYTES, true, false),
        make_buffer_spec(ID_PARAMS, params_bytes.len() as u64, true, false),
        make_buffer_spec(ID_BUF_A, BUF_BYTES, false, false),
        make_buffer_spec(ID_BUF_B, BUF_BYTES, false, false),
        make_buffer_spec(ID_RB, BUF_BYTES, false, true),
    ];

    let mut cmds = Vec::new();
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: ID_BUF_A,
        dst_offset: 0,
        src_id: ID_SEED,
        src_offset: 0,
        num_bytes: BUF_BYTES,
    });
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: ID_BUF_A,
        before: D3D12_RESOURCE_STATE_COPY_DEST,
        after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    });

    for k in 0..PASS_COUNT {
        let (src_id, dst_id) = if k % 2 == 0 {
            (ID_BUF_A, ID_BUF_B)
        } else {
            (ID_BUF_B, ID_BUF_A)
        };
        let bindings = vec![
            D3d12ExecBoundSlot {
                spirv_binding: b0_bind.spirv_binding,
                kind: b0_bind.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: ID_PARAMS,
                    offset: (k as u64) * 256,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: u0_bind.spirv_binding,
                kind: u0_bind.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: src_id,
                    offset: 0,
                    size: BUF_BYTES,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: u1_bind.spirv_binding,
                kind: u1_bind.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: dst_id,
                    offset: 0,
                    size: BUF_BYTES,
                },
            },
        ];
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: CS_PSO_ID,
            bindings,
            x: ELEM_COUNT / 64,
            y: 1,
            z: 1,
        });
        if k + 1 < PASS_COUNT {
            cmds.push(D3d12ExecCommand::ResourceBarrier {
                resource_id: dst_id,
                before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            });
            cmds.push(D3d12ExecCommand::ResourceBarrier {
                resource_id: src_id,
                before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            });
        }
    }

    // 8 passes starting from A -> B -> A -> B -> A -> B -> A -> B -> A; final output is in A.
    cmds.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: ID_BUF_A,
        before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: ID_RB,
        dst_offset: 0,
        src_id: ID_BUF_A,
        src_offset: 0,
        num_bytes: BUF_BYTES,
    });

    let out = exec
        .execute_batch(
            &resources,
            &[(ID_SEED, &seed_bytes), (ID_PARAMS, &params_bytes)],
            &[(ID_RB, BUF_BYTES as usize)],
            &[],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("8-pass UAV ping-pong batch");

    assert!(
        out.vk_barriers >= 8,
        "{adapter_name}: expected >= 8 Vulkan barriers for 8-pass UAV chain, got {}",
        out.vk_barriers
    );

    let rb = find_rb(&out.readback_buffers, ID_RB);
    for i in 0..ELEM_COUNT {
        let mut expected = i * 7 + 3;
        for k in 0..PASS_COUNT {
            expected = expected.wrapping_mul(3).wrapping_add(k + 1);
        }
        let off = (i as usize) * 4;
        let got = u32::from_le_bytes(rb[off..off + 4].try_into().unwrap());
        assert_eq!(
            got, expected,
            "{adapter_name}: UAV ping-pong mismatch at element {i}: got {got}, expected {expected}"
        );
    }

    eprintln!(
        "[entry671 uav_chain8] {adapter_name}: elements={ELEM_COUNT} passes={PASS_COUNT} exact_match={ELEM_COUNT}/{ELEM_COUNT} vk_barriers={} elem0={} elem1023={}",
        out.vk_barriers,
        u32::from_le_bytes(rb[0..4].try_into().unwrap()),
        u32::from_le_bytes(rb[4092..4096].try_into().unwrap()),
    );

    cleanup_and_assert_zero_leaks(&mut exec, &all_ids, "uav_chain8");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Hardware GPU queries (OCCLUSION, BINARY_OCCLUSION, TIMESTAMP + frequency)
// ============================================================================

#[test]
fn hw_queries_occlusion_binary_and_timestamp() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("hw_queries") else {
        return;
    };

    let freq_hz = exec.timestamp_frequency(D3d12ExecQueueKind::Direct);
    let valid_bits = exec.queue_timestamp_valid_bits(D3d12ExecQueueKind::Direct);
    assert!(
        freq_hz > 0,
        "{adapter_name}: GetTimestampFrequency must be non-zero"
    );

    const VS_HLSL: &str = r#"
struct VSIn {
    float4 pos : POSITION;
};
float4 main(VSIn input) : SV_Position {
    return input.pos;
}
"#;
    const PS_HLSL: &str = r#"
float4 main(float4 pos : SV_Position) : SV_Target {
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;
    let (vs_spv, _) = compile_hlsl_opt("e671_qry_vs", VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt("e671_qry_ps", PS_HLSL, "main", "ps_5_0", 0);

    let input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    const PSO_ID: u64 = 67103;
    let mut pso = make_gfx_pso(
        PSO_ID,
        vs_spv,
        ps_spv,
        Vec::new(),
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso.vs_inputs = vec![("POSITION".to_string(), 0, 0)];

    const W: u32 = 64;
    const H: u32 = 64;
    let rt_pitch = aligned_pitch(W * 4);
    let rt_rb_bytes = (rt_pitch * H) as usize;

    // Two quads covering exact NDC [-0.5, 0.5] x [-0.5, 0.5] = pixels [16..48, 16..48] = 32x32 = 1024 px.
    let quad_verts: [[f32; 4]; 12] = [
        // Visible near quad (z = 0.25)
        [-0.5, -0.5, 0.25, 1.0],
        [0.5, -0.5, 0.25, 1.0],
        [0.5, 0.5, 0.25, 1.0],
        [-0.5, -0.5, 0.25, 1.0],
        [0.5, 0.5, 0.25, 1.0],
        [-0.5, 0.5, 0.25, 1.0],
        // Occluded far quad (z = 0.75, strictly behind z = 0.25)
        [-0.5, -0.5, 0.75, 1.0],
        [0.5, -0.5, 0.75, 1.0],
        [0.5, 0.5, 0.75, 1.0],
        [-0.5, -0.5, 0.75, 1.0],
        [0.5, 0.5, 0.75, 1.0],
        [-0.5, 0.5, 0.75, 1.0],
    ];
    let mut vb_bytes = Vec::with_capacity(quad_verts.len() * 16);
    for v in &quad_verts {
        for f in v {
            vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }

    const QH_OCC: u64 = 67110;
    const QH_TS: u64 = 67111;
    exec.create_query_heap(QH_OCC, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 4)
        .expect("create occlusion query heap");
    exec.create_query_heap(QH_TS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2)
        .expect("create timestamp query heap");

    const ID_RT: u64 = 3001;
    const ID_DSV: u64 = 3002;
    const ID_VB: u64 = 3003;
    const ID_RB_OCC: u64 = 3004;
    const ID_RB_TS: u64 = 3005;
    const ID_RB_RT: u64 = 3006;
    let all_ids = [ID_RT, ID_DSV, ID_VB, ID_RB_OCC, ID_RB_TS, ID_RB_RT];

    let resources = vec![
        make_tex2d_spec(ID_RT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(ID_DSV, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_RB_OCC, 32, false, true),
        make_buffer_spec(ID_RB_TS, 16, false, true),
        make_buffer_spec(ID_RB_RT, rt_rb_bytes as u64, false, true),
    ];

    let cmds = vec![
        // Start GPU timestamp t0.
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DSV, 0)),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 16)],
        },
        // Exact OCCLUSION query 0: visible 32x32 quad (z = 0.25 < 1.0).
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        // Exact OCCLUSION query 1: occluded 32x32 quad (z = 0.75 > 0.25).
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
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
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        // Reset depth and repeat with BINARY_OCCLUSION.
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 2,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 2,
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 3,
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
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 3,
        },
        // End GPU timestamp t1.
        D3d12ExecCommand::EndQuery {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 1,
        },
        // Resolve exact OCCLUSION [0..2] -> offset 0, BINARY_OCCLUSION [2..4] -> offset 16.
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            start_index: 0,
            num_queries: 2,
            dst_res_id: ID_RB_OCC,
            aligned_dst_offset: 0,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_OCC,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            start_index: 2,
            num_queries: 2,
            dst_res_id: ID_RB_OCC,
            aligned_dst_offset: 16,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: QH_TS,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            start_index: 0,
            num_queries: 2,
            dst_res_id: ID_RB_TS,
            aligned_dst_offset: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_RT,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(ID_VB, &vb_bytes)],
            &[(ID_RB_OCC, 32), (ID_RB_TS, 16), (ID_RB_RT, rt_rb_bytes)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("hw queries batch");

    let occ_rb = find_rb(&out.readback_buffers, ID_RB_OCC);
    let occ_vis = u64::from_le_bytes(occ_rb[0..8].try_into().unwrap());
    let occ_hid = u64::from_le_bytes(occ_rb[8..16].try_into().unwrap());
    let bin_vis = u64::from_le_bytes(occ_rb[16..24].try_into().unwrap());
    let bin_hid = u64::from_le_bytes(occ_rb[24..32].try_into().unwrap());

    assert_eq!(
        occ_vis, 1024,
        "{adapter_name}: expected exact 32x32=1024 visible passed pixels, got {occ_vis}"
    );
    assert_eq!(
        occ_hid, 0,
        "{adapter_name}: expected occluded quad passed pixels == 0, got {occ_hid}"
    );
    assert_eq!(
        bin_vis, 1,
        "{adapter_name}: expected exact D3D12 BINARY_OCCLUSION == 1 for visible quad, got {bin_vis}"
    );
    assert_eq!(
        bin_hid, 0,
        "{adapter_name}: expected exact D3D12 BINARY_OCCLUSION == 0 for occluded quad, got {bin_hid}"
    );

    let ts_rb = find_rb(&out.readback_buffers, ID_RB_TS);
    let t0 = u64::from_le_bytes(ts_rb[0..8].try_into().unwrap());
    let t1 = u64::from_le_bytes(ts_rb[8..16].try_into().unwrap());
    assert!(t0 > 0, "{adapter_name}: expected t0 > 0, got {t0}");
    let delta_ticks = if valid_bits > 0 && valid_bits < 64 {
        timestamp_delta_ticks(t0, t1, valid_bits)
    } else {
        assert!(
            t1 >= t0,
            "{adapter_name}: timestamps must be monotonic t1 >= t0, got t0={t0} t1={t1}"
        );
        t1 - t0
    };

    // Confirm rendered color output matches the visible 32x32 quad bounds.
    let rt_rb = find_rb(&out.readback_buffers, ID_RB_RT);
    for y in 0..H {
        for x in 0..W {
            let inside = (16..48).contains(&x) && (16..48).contains(&y);
            let expected = if inside {
                [0, 255, 0, 255]
            } else {
                [0, 0, 0, 255]
            };
            let got = pixel_at(rt_rb, rt_pitch, x, y);
            assert_eq!(
                got, expected,
                "{adapter_name}: RT pixel ({x},{y}) got={got:?} expected={expected:?}"
            );
        }
    }

    eprintln!(
        "[entry671 queries] {adapter_name}: occ_vis={occ_vis} occ_hid={occ_hid} bin_vis={bin_vis} bin_hid={bin_hid} freq_hz={freq_hz} valid_bits={valid_bits} t0={t0} t1={t1} delta_ticks={delta_ticks}"
    );

    exec.destroy_query_heap(QH_OCC);
    exec.destroy_query_heap(QH_TS);
    cleanup_and_assert_zero_leaks(&mut exec, &all_ids, "hw_queries");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
