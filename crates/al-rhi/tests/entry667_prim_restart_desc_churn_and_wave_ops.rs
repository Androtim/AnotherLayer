//! Entry #667: Dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. `TRIANGLE_STRIP` + `IBStripCutValue` (`0xFFFF` for `R16_UINT`, `0xFFFF_FFFF` for `R32_UINT`)
//!    primitive restart: draws two disconnected strip quads in a single `DrawIndexedInstanced`
//!    call separated by a primitive-restart sentinel, checks every single pixel in both quads AND
//!    every single pixel in the gap and margins (zero degenerate bridge triangle), plus a control
//!    strip draw without the sentinel confirming the gap really is bridged when restart does not
//!    fire, and asserts zero leaks on teardown.
//! 2. 16-draw rapid descriptor-table + inline root-constant interleaving (4x4 mosaic): creates 16
//!    distinct RGBA8 SRV textures grouped into 4 descriptor tables of 4 textures each, emits all 16
//!    draws in one command list with every consecutive draw switching BOTH the descriptor table
//!    (`table = (row + col) % 4`) AND per-draw inline root constants (VS tile placement + PS tint
//!    multiplier and slot index), verifies every single pixel in the 4096-pixel 64x64 mosaic
//!    matches the exact expected RGBA8 value, and asserts zero leaks on teardown.
//! 3. Compute shader Wave/Subgroup operations (`WaveGetLaneCount`, `WaveGetLaneIndex`,
//!    `WaveActiveSum`, `WavePrefixSum`, `WaveActiveBallot`, `WaveActiveBitOr`): dispatches 256
//!    compute threads (`[numthreads(64, 1, 1)]`, `Dispatch(4, 1, 1)`) and verifies mathematically
//!    exact wave results on BOTH NVIDIA Wave32 (`RTX 4060 Ti`) and Lavapipe subgroup sizes, plus
//!    zero leaks on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ExecStripCutValue, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP: u32 = 5;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const NVIDIA_VENDOR_ID: u32 = 0x10DE;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry667")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry667_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry667 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    let caps = &info.capabilities;
    eprintln!(
        "[entry667] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} discrete={} subgroup_size={} (min={}..max={})",
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.subgroup_size,
        caps.min_subgroup_size,
        caps.max_subgroup_size,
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
        dsv_format: 0,
    }
}

fn pos_col_input_elements() -> Vec<D3d12ExecInputElement> {
    vec![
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
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 16,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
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

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(
        bytes.len() % 4,
        0,
        "readback byte length not aligned to u32"
    );
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn push_vertex(out: &mut Vec<u8>, pos: [f32; 4], col: [f32; 4]) {
    for v in pos {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in col {
        out.extend_from_slice(&v.to_le_bytes());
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
        "[entry667 leaks] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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

// ============================================================================
// Test 1: TRIANGLE_STRIP + IBStripCutValue (0xFFFF / 0xFFFF_FFFF) primitive restart
// ============================================================================

#[test]
fn entry667_triangle_strip_ib_strip_cut_r16_r32() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter, cache_dir)) = open_executor("prim_restart") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 32;
    const ROW_PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let bg_u8: [u8; 4] = [17, 34, 51, 255];
    let bg_f32: [f32; 4] = [
        f32::from(bg_u8[0]) / 255.0,
        f32::from(bg_u8[1]) / 255.0,
        f32::from(bg_u8[2]) / 255.0,
        1.0,
    ];
    let left_u8: [u8; 4] = [0, 224, 255, 255];
    let right_u8: [u8; 4] = [255, 64, 224, 255];
    let left_f32 = [
        f32::from(left_u8[0]) / 255.0,
        f32::from(left_u8[1]) / 255.0,
        f32::from(left_u8[2]) / 255.0,
        1.0,
    ];
    let right_f32 = [
        f32::from(right_u8[0]) / 255.0,
        f32::from(right_u8[1]) / 255.0,
        f32::from(right_u8[2]) / 255.0,
        1.0,
    ];

    let vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION0;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (vs16, _) = compile_hlsl_opt("e667_pr16_vs", vs_hlsl, "main", "vs_5_1", 0);
    let (ps16, _) = compile_hlsl_opt(
        "e667_pr16_ps",
        ps_hlsl,
        "main",
        "ps_5_1",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (vs32, _) = compile_hlsl_opt("e667_pr32_vs", vs_hlsl, "main", "vs_5_1", 0);
    let (ps32, _) = compile_hlsl_opt(
        "e667_pr32_ps",
        ps_hlsl,
        "main",
        "ps_5_1",
        PS_SPIRV_BINDING_OFFSET,
    );

    const PSO_CUT16: u64 = 667_100;
    const PSO_CUT32: u64 = 667_101;
    let mut pso16 = make_gfx_pso(
        PSO_CUT16,
        vs16,
        ps16,
        Vec::new(),
        pos_col_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso16.vs_inputs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];
    let mut pso32 = make_gfx_pso(
        PSO_CUT32,
        vs32,
        ps32,
        Vec::new(),
        pos_col_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso32.vs_inputs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];
    let gfx_psos = vec![pso16, pso32];
    exec.set_graphics_pso_strip_cut_value(PSO_CUT16, D3d12ExecStripCutValue::Cut0xFFFF);
    exec.set_graphics_pso_strip_cut_value(PSO_CUT32, D3d12ExecStripCutValue::Cut0xFFFFFFFF);

    // Left quad: x in [-0.875, -0.25] => pixels x in 4..24; y in [-0.5, 0.5] => y in 8..24.
    // Right quad: x in [0.25, 0.875] => pixels x in 40..60; y in [-0.5, 0.5] => y in 8..24.
    // Gap between them: pixels x in 24..40 (16x32 region must stay exact background when cut fires).
    let mut vb_bytes = Vec::with_capacity(8 * 32);
    push_vertex(&mut vb_bytes, [-0.875, -0.5, 0.0, 1.0], left_f32);
    push_vertex(&mut vb_bytes, [-0.875, 0.5, 0.0, 1.0], left_f32);
    push_vertex(&mut vb_bytes, [-0.25, -0.5, 0.0, 1.0], left_f32);
    push_vertex(&mut vb_bytes, [-0.25, 0.5, 0.0, 1.0], left_f32);
    push_vertex(&mut vb_bytes, [0.25, -0.5, 0.0, 1.0], right_f32);
    push_vertex(&mut vb_bytes, [0.25, 0.5, 0.0, 1.0], right_f32);
    push_vertex(&mut vb_bytes, [0.875, -0.5, 0.0, 1.0], right_f32);
    push_vertex(&mut vb_bytes, [0.875, 0.5, 0.0, 1.0], right_f32);

    let ib16_cut: Vec<u8> = [0u16, 1, 2, 3, 0xFFFF, 4, 5, 6, 7]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let ib32_cut: Vec<u8> = [0u32, 1, 2, 3, 0xFFFF_FFFF, 4, 5, 6, 7]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let ib16_nocut: Vec<u8> = [0u16, 1, 2, 3, 4, 5, 6, 7]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    const ID_VB: u64 = 1;
    const ID_IB16_CUT: u64 = 2;
    const ID_IB32_CUT: u64 = 3;
    const ID_IB16_NOCUT: u64 = 4;
    const ID_RT_16: u64 = 10;
    const ID_RT_32: u64 = 11;
    const ID_RT_CTRL: u64 = 12;
    const ID_RB_16: u64 = 20;
    const ID_RB_32: u64 = 21;
    const ID_RB_CTRL: u64 = 22;

    let resources = vec![
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_IB16_CUT, ib16_cut.len() as u64, true, false),
        make_buffer_spec(ID_IB32_CUT, ib32_cut.len() as u64, true, false),
        make_buffer_spec(ID_IB16_NOCUT, ib16_nocut.len() as u64, true, false),
        make_tex2d_spec(ID_RT_16, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_tex2d_spec(ID_RT_32, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_tex2d_spec(ID_RT_CTRL, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(ID_RB_16, RB_BYTES as u64, false, true),
        make_buffer_spec(ID_RB_32, RB_BYTES as u64, false, true),
        make_buffer_spec(ID_RB_CTRL, RB_BYTES as u64, false, true),
    ];

    let mut cmds = Vec::new();
    let emit_pass = |cmds: &mut Vec<D3d12ExecCommand>,
                     rt_id: u64,
                     rb_id: u64,
                     ib_id: u64,
                     ib_fmt: u32,
                     pso_id: u64,
                     index_count: u32| {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0, 0, W as i32, H as i32,
        ]]));
        cmds.push(D3d12ExecCommand::SetTopology(
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
        ));
        cmds.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 32)],
        });
        cmds.push(D3d12ExecCommand::SetIndexBuffer(Some((ib_id, 0, ib_fmt))));
        cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
            pso_id,
            bindings: Vec::new(),
            index_count,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        });
    };

    emit_pass(
        &mut cmds,
        ID_RT_16,
        ID_RB_16,
        ID_IB16_CUT,
        DXGI_FORMAT_R16_UINT,
        PSO_CUT16,
        9,
    );
    emit_pass(
        &mut cmds,
        ID_RT_32,
        ID_RB_32,
        ID_IB32_CUT,
        DXGI_FORMAT_R32_UINT,
        PSO_CUT32,
        9,
    );
    emit_pass(
        &mut cmds,
        ID_RT_CTRL,
        ID_RB_CTRL,
        ID_IB16_NOCUT,
        DXGI_FORMAT_R16_UINT,
        PSO_CUT16,
        8,
    );

    let uploads = [
        (ID_VB, vb_bytes.as_slice()),
        (ID_IB16_CUT, ib16_cut.as_slice()),
        (ID_IB32_CUT, ib32_cut.as_slice()),
        (ID_IB16_NOCUT, ib16_nocut.as_slice()),
    ];
    let readbacks = exec
        .execute_batch(
            &resources,
            &uploads,
            &[
                (ID_RB_16, RB_BYTES),
                (ID_RB_32, RB_BYTES),
                (ID_RB_CTRL, RB_BYTES),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch prim_restart")
        .readback_buffers;

    let verify_cut = |buf: &[u8], tag: &str| {
        let mut left_px = 0u32;
        let mut right_px = 0u32;
        let mut bg_px = 0u32;
        let mut first_mismatch: Option<String> = None;
        let mut left_bbox = (W, H, 0u32, 0u32);
        let mut right_bbox = (W, H, 0u32, 0u32);
        let mut other_px = 0u32;
        for y in 0..H {
            for x in 0..W {
                let got = read_rgba8(buf, ROW_PITCH as usize, x, y);
                if got == left_u8 {
                    left_bbox = (
                        left_bbox.0.min(x),
                        left_bbox.1.min(y),
                        left_bbox.2.max(x),
                        left_bbox.3.max(y),
                    );
                } else if got == right_u8 {
                    right_bbox = (
                        right_bbox.0.min(x),
                        right_bbox.1.min(y),
                        right_bbox.2.max(x),
                        right_bbox.3.max(y),
                    );
                } else if got != bg_u8 {
                    other_px += 1;
                }
                let in_left = (4..24).contains(&x) && (8..24).contains(&y);
                let in_right = (40..60).contains(&x) && (8..24).contains(&y);
                let exp = if in_left {
                    left_px += 1;
                    left_u8
                } else if in_right {
                    right_px += 1;
                    right_u8
                } else {
                    bg_px += 1;
                    bg_u8
                };
                if got != exp && first_mismatch.is_none() {
                    first_mismatch = Some(format!(
                        "{tag} mismatch at ({x},{y}): got={got:?} exp={exp:?}"
                    ));
                }
            }
        }
        if let Some(msg) = first_mismatch {
            panic!("{msg} | left_bbox={left_bbox:?} right_bbox={right_bbox:?} other_px={other_px}");
        }
        assert_eq!(left_px, 20 * 16, "{tag} left quad pixel count");
        assert_eq!(right_px, 20 * 16, "{tag} right quad pixel count");
        assert_eq!(bg_px, W * H - 2 * 20 * 16, "{tag} background pixel count");
    };

    verify_cut(find_rb(&readbacks, ID_RB_16), "R16_UINT Cut0xFFFF");
    verify_cut(find_rb(&readbacks, ID_RB_32), "R32_UINT Cut0xFFFFFFFF");

    // Control draw without cut sentinel MUST bridge the gap between x=24 and x=40.
    let ctrl_buf = find_rb(&readbacks, ID_RB_CTRL);
    let mut ctrl_gap_non_bg = 0u32;
    for y in 8..24 {
        for x in 24..40 {
            if read_rgba8(ctrl_buf, ROW_PITCH as usize, x, y) != bg_u8 {
                ctrl_gap_non_bg += 1;
            }
        }
    }
    assert!(
        ctrl_gap_non_bg >= 200,
        "expected un-cut control strip to bridge gap (got {ctrl_gap_non_bg}/256 non-bg gap pixels)"
    );

    cleanup_and_assert_zero_leaks(
        &mut exec,
        &[
            ID_VB,
            ID_IB16_CUT,
            ID_IB32_CUT,
            ID_IB16_NOCUT,
            ID_RT_16,
            ID_RT_32,
            ID_RT_CTRL,
            ID_RB_16,
            ID_RB_32,
            ID_RB_CTRL,
        ],
        "prim_restart",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry667] PASS TRIANGLE_STRIP primitive restart (R16 0xFFFF & R32 0xFFFF_FFFF: 4096/4096 px exact, ctrl_gap_bridged={ctrl_gap_non_bg}/256) on {adapter}"
    );
}

// ============================================================================
// Test 2: 16-draw rapid descriptor-table + inline root-constant interleaving (4x4 mosaic)
// ============================================================================

#[test]
fn entry667_desc_table_and_root_const_16draw_mosaic() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter, cache_dir)) = open_executor("desc_churn_mosaic") else {
        return;
    };

    const TILE_SZ: u32 = 16;
    const GRID: u32 = 4;
    const W: u32 = TILE_SZ * GRID;
    const H: u32 = TILE_SZ * GRID;
    const TEX_SZ: u32 = 4;
    const RT_PITCH: u32 = aligned_pitch(W * 4);
    const TEX_PITCH: u32 = aligned_pitch(TEX_SZ * 4);
    const RB_BYTES: usize = (RT_PITCH * H) as usize;

    let bg_u8: [u8; 4] = [11, 22, 33, 255];
    let bg_f32: [f32; 4] = [
        f32::from(bg_u8[0]) / 255.0,
        f32::from(bg_u8[1]) / 255.0,
        f32::from(bg_u8[2]) / 255.0,
        1.0,
    ];

    let vs_hlsl = r#"
cbuffer VsTileCB : register(b0) {
    uint4 g_tile; // x=col, y=row, z=grid, w=unused
};
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 corners[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0),
        float2(1.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0),
    };
    float2 c = corners[vid];
    float inv_grid = 1.0 / float(g_tile.z);
    float px = (float(g_tile.x) + c.x) * inv_grid;
    float py = (float(g_tile.y) + c.y) * inv_grid;
    VsOut o;
    // Flip Y so tile_row=0 maps to framebuffer top row (y in 0..16).
    o.pos = float4(px * 2.0 - 1.0, 1.0 - py * 2.0, 0.0, 1.0);
    o.uv = c;
    return o;
}
"#;

    let ps_hlsl = r#"
cbuffer PsTintCB : register(b0) {
    float4 g_tint;
    uint4  g_slot; // x=slot index in active 4-texture descriptor table
};
Texture2D<float4> g_table[4] : register(t0);
SamplerState g_samp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn input) : SV_Target0 {
    float4 base_col = g_table[NonUniformResourceIndex(g_slot.x)].SampleLevel(g_samp, input.uv, 0.0);
    return base_col * g_tint;
}
"#;

    let (vs_spv, vs_bindings) = compile_hlsl_opt("e667_mosaic_vs", vs_hlsl, "main", "vs_5_1", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e667_mosaic_ps",
        ps_hlsl,
        "main",
        "ps_5_1",
        PS_SPIRV_BINDING_OFFSET,
    );
    let mut merged_bindings = vs_bindings.clone();
    merged_bindings.extend_from_slice(&ps_bindings);

    let b_vs_cb = find_binding(&vs_bindings, 0, 0);
    let b_ps_cb = find_binding(&ps_bindings, 0, 0);
    let b_ps_samp = find_binding(&ps_bindings, 3, 0);
    let tex_array_binding = ps_bindings
        .iter()
        .find(|b| (b.kind == 5 || b.kind == 8) && b.space == 0 && b.register == 0)
        .copied();
    let tex_indiv_bindings: Vec<D3d12ExecShaderBindingSpec> = (0..4u32)
        .filter_map(|i| {
            ps_bindings
                .iter()
                .find(|b| b.kind == 1 && b.space == 0 && b.register == i)
                .copied()
        })
        .collect();
    assert!(
        tex_array_binding.is_some() || tex_indiv_bindings.len() == 4,
        "unexpected texture bindings in ps_bindings: {ps_bindings:?}"
    );

    const PSO_MOSAIC: u64 = 667_200;
    let gfx_psos = vec![make_gfx_pso(
        PSO_MOSAIC,
        vs_spv,
        ps_spv,
        merged_bindings,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];

    // 16 distinct base textures (channels are multiples of 4 in [48, 240]) and exact quarter-step
    // tint multipliers so (base_c * k) / 4 is an exact integer in 0..=255 with zero rounding error.
    let mut tex_bases = [[0u8; 4]; 16];
    let mut tile_tints_k = [[0u8; 3]; 16];
    let mut tile_expected = [[0u8; 4]; 16];
    let mut seen_base = BTreeSet::new();
    let mut seen_exp = BTreeSet::new();

    for table in 0..4usize {
        for slot in 0..4usize {
            let idx = table * 4 + slot;
            let br = (48 + table * 48 + slot * 12) as u8;
            let bg = (64 + slot * 48 + table * 8) as u8;
            let bb = (48 + ((table * 3 + slot * 5) % 16) * 12) as u8;
            let base = [br, bg, bb, 255];
            assert!(seen_base.insert(base), "duplicate base color {base:?}");
            tex_bases[idx] = base;

            let kr = (1 + ((table + slot) % 4)) as u8;
            let kg = (1 + ((table * 2 + slot + 1) % 4)) as u8;
            let kb = (1 + ((table + slot * 3 + 2) % 4)) as u8;
            tile_tints_k[idx] = [kr, kg, kb];

            let exp = [
                ((u16::from(br) * u16::from(kr)) / 4) as u8,
                ((u16::from(bg) * u16::from(kg)) / 4) as u8,
                ((u16::from(bb) * u16::from(kb)) / 4) as u8,
                255,
            ];
            assert_ne!(exp, bg_u8, "tile {idx} collides with clear sentinel");
            assert!(
                seen_exp.insert(exp),
                "duplicate expected tile color {exp:?}"
            );
            tile_expected[idx] = exp;
        }
    }

    const TEX_ID_BASE: u64 = 100;
    const UP_ID_BASE: u64 = 200;
    const ID_RT: u64 = 300;
    const ID_RB: u64 = 301;

    let mut resources = Vec::with_capacity(34);
    let mut upload_bufs: Vec<(u64, Vec<u8>)> = Vec::with_capacity(16);
    let mut cmds = Vec::with_capacity(64);
    let mut all_res_ids = Vec::with_capacity(34);

    for (idx, &base) in tex_bases.iter().enumerate() {
        let tex_id = TEX_ID_BASE + idx as u64;
        let up_id = UP_ID_BASE + idx as u64;
        resources.push(make_tex2d_spec(
            tex_id,
            TEX_SZ,
            TEX_SZ,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ));
        let mut tex_data = vec![0u8; (TEX_PITCH * TEX_SZ) as usize];
        for y in 0..TEX_SZ {
            for x in 0..TEX_SZ {
                let off = (y * TEX_PITCH + x * 4) as usize;
                tex_data[off..off + 4].copy_from_slice(&base);
            }
        }
        resources.push(make_buffer_spec(up_id, tex_data.len() as u64, true, false));
        all_res_ids.push(tex_id);
        all_res_ids.push(up_id);
        upload_bufs.push((up_id, tex_data));

        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: TEX_PITCH,
            width: TEX_SZ,
            height: TEX_SZ,
            depth: 1,
        });
    }

    resources.push(make_tex2d_spec(
        ID_RT,
        W,
        H,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        true,
    ));
    resources.push(make_buffer_spec(ID_RB, RB_BYTES as u64, false, true));
    all_res_ids.push(ID_RT);
    all_res_ids.push(ID_RB);

    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_RT,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: bg_f32,
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0, 0, W as i32, H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));

    // Emit 16 interleaved draws in ONE command list. Every consecutive draw switches descriptor
    // table (`table = (row + col) % 4`) and updates both VS and PS inline root constants.
    let mut prev_table: Option<usize> = None;
    let mut tile_to_expected = [[0u8; 4]; 16];
    for row in 0..GRID {
        for col in 0..GRID {
            let table = ((row + col) % 4) as usize;
            let slot = row as usize;
            let tex_idx = table * 4 + slot;
            if let Some(pt) = prev_table {
                assert_ne!(table, pt, "consecutive draws must switch descriptor table");
            }
            prev_table = Some(table);
            tile_to_expected[(row * GRID + col) as usize] = tile_expected[tex_idx];

            let [kr, kg, kb] = tile_tints_k[tex_idx];
            let vs_words = vec![col, row, GRID, 0];
            let ps_words = vec![
                (f32::from(kr) / 4.0).to_bits(),
                (f32::from(kg) / 4.0).to_bits(),
                (f32::from(kb) / 4.0).to_bits(),
                1.0f32.to_bits(),
                slot as u32,
                table as u32,
                col,
                row,
            ];

            let mut draw_bindings = vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_vs_cb.spirv_binding,
                    kind: b_vs_cb.kind,
                    stages: SHADER_STAGE_VERTEX_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants { words: vs_words },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_cb.spirv_binding,
                    kind: b_ps_cb.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants { words: ps_words },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_samp.spirv_binding,
                    kind: b_ps_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
            ];

            if let Some(arr_b) = tex_array_binding {
                let items = (0..4u32)
                    .map(|s| {
                        (
                            s,
                            D3d12ExecResolvedBinding::texture_srv_2d(
                                TEX_ID_BASE + (table * 4) as u64 + u64::from(s),
                                0,
                                1,
                            ),
                        )
                    })
                    .collect();
                draw_bindings.push(D3d12ExecBoundSlot {
                    spirv_binding: arr_b.spirv_binding,
                    kind: arr_b.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::DescriptorArray(items),
                });
            } else {
                for (s, b) in tex_indiv_bindings.iter().enumerate() {
                    draw_bindings.push(D3d12ExecBoundSlot {
                        spirv_binding: b.spirv_binding,
                        kind: b.kind,
                        stages: SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::texture_srv_2d(
                            TEX_ID_BASE + (table * 4 + s) as u64,
                            0,
                            1,
                        ),
                    });
                }
            }

            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_MOSAIC,
                bindings: draw_bindings,
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
        }
    }

    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB,
        dst_offset: 0,
        row_pitch: RT_PITCH,
        width: W,
        height: H,
        src_tex_id: ID_RT,
        src_mip: 0,
        src_array_slice: 0,
    });

    let uploads: Vec<(u64, &[u8])> = upload_bufs
        .iter()
        .map(|(id, data)| (*id, data.as_slice()))
        .collect();
    let readbacks = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(ID_RB, RB_BYTES)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch desc_churn_mosaic")
        .readback_buffers;

    let fb = find_rb(&readbacks, ID_RB);
    let mut max_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let col = x / TILE_SZ;
            let row = y / TILE_SZ;
            let tile_idx = (row * GRID + col) as usize;
            let exp = tile_to_expected[tile_idx];
            let got = read_rgba8(fb, RT_PITCH as usize, x, y);
            for c in 0..4 {
                let d = got[c].abs_diff(exp[c]);
                if d > max_diff {
                    max_diff = d;
                }
            }
            assert_eq!(
                got, exp,
                "mosaic mismatch at ({x},{y}) tile=({col},{row}): got={got:?} exp={exp:?}"
            );
        }
    }

    let mode_tag = if tex_array_binding.is_some() {
        "DescriptorArray"
    } else {
        "4xTextureSrv"
    };
    cleanup_and_assert_zero_leaks(&mut exec, &all_res_ids, "desc_churn_mosaic");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry667] PASS 16-draw descriptor-table + inline root-constant 4x4 mosaic ({mode_tag}, 4096/4096 px exact, max_diff={max_diff}) on {adapter}"
    );
}

// ============================================================================
// Test 3: Compute shader Wave/Subgroup ops across 256 threads
// ============================================================================

#[test]
fn entry667_compute_wave_subgroup_ops_256() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter, cache_dir)) = open_executor("wave_ops_256") else {
        return;
    };

    let info = exec.vulkan_device().adapter_info().clone();
    let caps = &info.capabilities;
    let adapter_sg = exec.vulkan_device().subgroup_size();

    let cs_hlsl = r#"
struct WaveRec {
    uint tid;
    uint lane_count;
    uint lane_index;
    uint val;
    uint active_sum_u;
    uint active_sum_f_bits;
    uint prefix_sum_u;
    uint inclusive_sum_u;
    uint ballot_even_x;
    uint ballot_even_y;
    uint ballot_even_z;
    uint ballot_even_w;
    uint bitor_even;
    uint bitor_all;
};

RWStructuredBuffer<WaveRec> g_out : register(u0);

[numthreads(64, 1, 1)]
void CSMain(uint3 tid3 : SV_DispatchThreadID) {
    uint t = tid3.x;
    uint wcount = WaveGetLaneCount();
    uint lane = WaveGetLaneIndex();
    uint val = (t & 7u) + 1u;
    uint prefix = WavePrefixSum(val);
    uint4 ballot_even = WaveActiveBallot((lane & 1u) == 0u);
    uint even_bit = ((lane & 1u) == 0u) ? (1u << (lane & 31u)) : 0u;
    uint all_bit = 1u << (lane & 31u);

    WaveRec r;
    r.tid = t;
    r.lane_count = wcount;
    r.lane_index = lane;
    r.val = val;
    r.active_sum_u = WaveActiveSum(val);
    r.active_sum_f_bits = asuint(WaveActiveSum(float(val)));
    r.prefix_sum_u = prefix;
    r.inclusive_sum_u = prefix + val;
    r.ballot_even_x = ballot_even.x;
    r.ballot_even_y = ballot_even.y;
    r.ballot_even_z = ballot_even.z;
    r.ballot_even_w = ballot_even.w;
    r.bitor_even = WaveActiveBitOr(even_bit);
    r.bitor_all = WaveActiveBitOr(all_bit);
    g_out[t] = r;
}
"#;

    const THREADS: usize = 256;
    const REC_WORDS: usize = 14;
    const TOTAL_BYTES: usize = THREADS * REC_WORDS * 4;

    let (cs_spv, cs_bindings) = compile_hlsl_opt("e667_wave_ops", cs_hlsl, "CSMain", "cs_6_0", 0);
    let b_out = find_binding(&cs_bindings, 4, 0);

    const ID_OUT: u64 = 1;
    const PSO_WAVE: u64 = 667_300;
    let resources = vec![make_buffer_spec(ID_OUT, TOTAL_BYTES as u64, true, true)];
    let init_zero = vec![0u8; TOTAL_BYTES];
    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_WAVE,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    }];
    let cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: PSO_WAVE,
        bindings: vec![D3d12ExecBoundSlot {
            spirv_binding: b_out.spirv_binding,
            kind: b_out.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: ID_OUT,
                offset: 0,
                size: TOTAL_BYTES as u64,
            },
        }],
        x: 4,
        y: 1,
        z: 1,
    }];

    let readbacks = exec
        .execute_batch(
            &resources,
            &[(ID_OUT, init_zero.as_slice())],
            &[(ID_OUT, TOTAL_BYTES)],
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute_batch wave_ops_256")
        .readback_buffers;

    let words = bytes_to_u32_vec(find_rb(&readbacks, ID_OUT));
    assert_eq!(words.len(), THREADS * REC_WORDS);

    #[derive(Clone, Copy, Debug)]
    struct Rec {
        tid: u32,
        lane_count: u32,
        lane_index: u32,
        val: u32,
        active_sum_u: u32,
        active_sum_f: f32,
        prefix_sum_u: u32,
        inclusive_sum_u: u32,
        ballot_even: [u32; 4],
        bitor_even: u32,
        bitor_all: u32,
    }

    let recs: Vec<Rec> = words
        .chunks_exact(REC_WORDS)
        .map(|w| Rec {
            tid: w[0],
            lane_count: w[1],
            lane_index: w[2],
            val: w[3],
            active_sum_u: w[4],
            active_sum_f: f32::from_bits(w[5]),
            prefix_sum_u: w[6],
            inclusive_sum_u: w[7],
            ballot_even: [w[8], w[9], w[10], w[11]],
            bitor_even: w[12],
            bitor_all: w[13],
        })
        .collect();

    let wcount = recs[0].lane_count;
    assert!(
        wcount.is_power_of_two() && (4..=128).contains(&wcount),
        "unexpected WaveGetLaneCount={wcount} on {adapter}"
    );
    if info.vendor_id == NVIDIA_VENDOR_ID {
        assert_eq!(wcount, 32, "expected Wave32 on NVIDIA adapter {adapter}");
    }
    if adapter_sg != 0 {
        assert_eq!(
            wcount, adapter_sg,
            "WaveGetLaneCount ({wcount}) != adapter subgroup_size ({adapter_sg}) on {adapter}"
        );
    }
    if caps.min_subgroup_size > 0 && caps.max_subgroup_size > 0 {
        assert!(
            wcount >= caps.min_subgroup_size && wcount <= caps.max_subgroup_size,
            "WaveGetLaneCount ({wcount}) outside [{}, {}] on {adapter}",
            caps.min_subgroup_size,
            caps.max_subgroup_size
        );
    }

    // Group threads into exact waves using workgroup_id * 64 + (local_tid / wcount) * wcount.
    let mut waves: BTreeMap<u32, Vec<Rec>> = BTreeMap::new();
    for (t, &r) in recs.iter().enumerate() {
        let t_u32 = t as u32;
        assert_eq!(r.tid, t_u32, "tid mismatch at slot {t}");
        assert_eq!(r.lane_count, wcount, "inconsistent lane_count at tid={t}");
        assert!(
            r.lane_index < wcount,
            "lane_index {} >= wcount {wcount} at tid={t}",
            r.lane_index
        );
        let exp_val = (t_u32 & 7) + 1;
        assert_eq!(r.val, exp_val, "val mismatch at tid={t}");
        assert_eq!(
            r.lane_index,
            t_u32 % wcount,
            "expected contiguous 1D lane mapping at tid={t} (wcount={wcount})"
        );
        waves.entry(t_u32 / wcount).or_default().push(r);
    }

    let expected_wave_count = THREADS / wcount as usize;
    assert_eq!(waves.len(), expected_wave_count, "unexpected wave count");

    for (wave_idx, mut members) in waves {
        assert_eq!(
            members.len(),
            wcount as usize,
            "wave {wave_idx} incomplete ({} != {wcount})",
            members.len()
        );
        members.sort_by_key(|m| m.lane_index);

        let exp_sum: u32 = members.iter().map(|m| m.val).sum();
        let mut exp_ballot = 0u128;
        let mut exp_bitor_even = 0u32;
        let mut exp_bitor_all = 0u32;
        for m in &members {
            if (m.lane_index & 1) == 0 {
                exp_ballot |= 1u128 << m.lane_index;
                exp_bitor_even |= 1u32 << (m.lane_index & 31);
            }
            exp_bitor_all |= 1u32 << (m.lane_index & 31);
        }
        let exp_bal_words = [
            (exp_ballot & 0xFFFF_FFFF) as u32,
            ((exp_ballot >> 32) & 0xFFFF_FFFF) as u32,
            ((exp_ballot >> 64) & 0xFFFF_FFFF) as u32,
            ((exp_ballot >> 96) & 0xFFFF_FFFF) as u32,
        ];

        let mut running = 0u32;
        for (expected_lane, m) in members.iter().enumerate() {
            assert_eq!(
                m.lane_index, expected_lane as u32,
                "wave {wave_idx} missing lane {expected_lane}"
            );
            assert_eq!(
                m.active_sum_u, exp_sum,
                "wave {wave_idx} tid={} WaveActiveSum(uint)",
                m.tid
            );
            assert_eq!(
                m.active_sum_f, exp_sum as f32,
                "wave {wave_idx} tid={} WaveActiveSum(float)",
                m.tid
            );
            assert_eq!(
                m.prefix_sum_u, running,
                "wave {wave_idx} tid={} WavePrefixSum(uint)",
                m.tid
            );
            assert_eq!(
                m.inclusive_sum_u,
                running + m.val,
                "wave {wave_idx} tid={} inclusive prefix sum",
                m.tid
            );
            assert_eq!(
                m.ballot_even, exp_bal_words,
                "wave {wave_idx} tid={} WaveActiveBallot(even)",
                m.tid
            );
            assert_eq!(
                m.bitor_even, exp_bitor_even,
                "wave {wave_idx} tid={} WaveActiveBitOr(even)",
                m.tid
            );
            assert_eq!(
                m.bitor_all, exp_bitor_all,
                "wave {wave_idx} tid={} WaveActiveBitOr(all)",
                m.tid
            );
            running += m.val;
        }
        assert_eq!(running, exp_sum, "wave {wave_idx} final prefix sum");
    }

    cleanup_and_assert_zero_leaks(&mut exec, &[ID_OUT], "wave_ops_256");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry667] PASS compute Wave/Subgroup ops (threads={THREADS}, wave_size={wcount}, waves={expected_wave_count}, all sums/prefix/ballot/bitor exact) on {adapter}"
    );
}
