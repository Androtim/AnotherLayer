//! Entry #679: Dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Depth-bounds testing (`OMSetDepthBounds` / `DepthBoundsTestEnable`) and depth clip toggle
//!    (`DepthClipEnable = false` vs `true`): pre-populates a `64x64` `D32_FLOAT` depth buffer with
//!    4 vertical bands at depths `0.15, 0.35, 0.65, 0.85`, tests `OMSetDepthBounds(0.25, 0.75)`
//!    (only `0.35` and `0.65` receive writes) and a dynamic update `OMSetDepthBounds(0.50, 0.75)`
//!    on the same PSO (only `0.65` receives writes), plus tests a far-clipped quad at NDC `z=1.25`
//!    under `DepthClipEnable = false` vs `true` when supported.
//! 2. Instanced drawing (`SV_InstanceID`, `InstanceDataStepRate = 1` and `2`,
//!    `StartInstanceLocation = 2`, `BaseVertexLocation = 4`): renders an 8-quad grid via
//!    `DrawIndexedInstanced(6, 8, 0, 4, 2)` across 3 vertex buffer slots with poisoned sentinels
//!    in skipped leading slots, verifying exact RGB values (`max_diff = 0`) across all 8 cells and
//!    every untouched background pixel.
//! 3. Compute `ByteAddressBuffer` / `RWByteAddressBuffer` (`Load4`/`Store4`,
//!    `InterlockedAdd`/`InterlockedMin`/`InterlockedMax`/`InterlockedCompareExchange`, and
//!    `groupshared` parallel reduction with `GroupMemoryBarrierWithGroupSync`): uploads `4,096`
//!    deterministic `u32` inputs, dispatches 16 workgroups of 256 threads, and asserts byte-exact
//!    equality against a CPU reference for all 16 per-group summaries and all 4 global atomics.
//! 4. Asserts `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0
//!    recycled=(0, 0)` on teardown for all 3 tests on both adapters.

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
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

struct AdapterCaps {
    name: String,
    depth_bounds: bool,
    depth_clamp: bool,
    depth_clip_enable: bool,
    vertex_divisor: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry679")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry679_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry679 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        depth_bounds: vk_dev.supports_depth_bounds(),
        depth_clamp: vk_dev.supports_depth_clamp(),
        depth_clip_enable: vk_dev.supports_depth_clip_enable(),
        vertex_divisor: vk_dev.supports_vertex_attribute_divisor(),
    };
    eprintln!(
        "[entry679] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} depth_bounds={} depth_clamp={} depth_clip_enable={} vertex_divisor={}",
        caps.name,
        info.vendor_id,
        info.device_id,
        caps.depth_bounds,
        caps.depth_clamp,
        caps.depth_clip_enable,
        caps.vertex_divisor,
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

fn make_rtv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn make_dsv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

fn make_base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let num_rts = u32::from(rtv_format != 0);
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
        bindings: Vec::new(),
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
        num_rts,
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
        "[entry679 leaks] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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

fn read_rgba(buf: &[u8], row_pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * row_pitch + x as usize * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_px_quad_pos3(out: &mut Vec<u8>, rect: [f32; 4], z: f32, w: f32, h: f32) {
    let [x0, y0, x1, y1] = rect;
    let nx0 = (x0 / w) * 2.0 - 1.0;
    let nx1 = (x1 / w) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 / h) * 2.0;
    let ny1 = 1.0 - (y1 / h) * 2.0;
    let verts = [
        [nx0, ny0, z],
        [nx1, ny0, z],
        [nx0, ny1, z],
        [nx1, ny0, z],
        [nx1, ny1, z],
        [nx0, ny1, z],
    ];
    for [x, y, zv] in verts {
        push_f32(out, x);
        push_f32(out, y);
        push_f32(out, zv);
    }
}

#[test]
fn entry679_depth_bounds_and_depth_clip_toggle() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("depth_bounds_clip") else {
        return;
    };

    assert!(
        caps.depth_bounds,
        "{}: expected hardware/software depthBounds support for entry679",
        caps.name
    );

    const W: u32 = 64;
    const H: u32 = 64;
    const BG: [u8; 4] = [16, 24, 48, 255];
    const HIT_WIDE: [u8; 4] = [240, 110, 40, 255];
    const HIT_NARROW: [u8; 4] = [40, 200, 120, 255];
    const CLIP_BG: [u8; 4] = [10, 20, 30, 255];
    const CLIP_SURVIVE: [u8; 4] = [32, 220, 96, 255];

    let row_pitch = aligned_pitch(W * 4);
    let rb_bytes = (row_pitch * H) as u64;

    let vs_hlsl = r#"
        struct VsIn {
            float3 pos : POSITION;
        };
        float4 main(VsIn input) : SV_Position {
            return float4(input.pos, 1.0);
        }
    "#;
    let ps_wide_hlsl = r#"
        float4 main() : SV_Target {
            return float4(240.0 / 255.0, 110.0 / 255.0, 40.0 / 255.0, 1.0);
        }
    "#;
    let ps_narrow_hlsl = r#"
        float4 main() : SV_Target {
            return float4(40.0 / 255.0, 200.0 / 255.0, 120.0 / 255.0, 1.0);
        }
    "#;
    let ps_clip_hlsl = r#"
        float4 main() : SV_Target {
            return float4(32.0 / 255.0, 220.0 / 255.0, 96.0 / 255.0, 1.0);
        }
    "#;

    let (vs_spv, _) = compile_hlsl_opt("e679_db_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_wide_spv, _) = compile_hlsl_opt(
        "e679_db_ps_wide",
        ps_wide_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_narrow_spv, _) = compile_hlsl_opt(
        "e679_db_ps_narrow",
        ps_narrow_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_clip_spv, _) = compile_hlsl_opt(
        "e679_db_ps_clip",
        ps_clip_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let pos_inputs = vec![("POSITION".to_string(), 0, 0)];
    let pos_elems = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    const PSO_DEPTH_PRE: u64 = 67901;
    const PSO_DB_WIDE: u64 = 67902;
    const PSO_DB_NARROW: u64 = 67903;
    const PSO_CLIP_ON: u64 = 67904;
    const PSO_CLIP_OFF: u64 = 67905;

    let mut pso_depth_pre = make_base_gfx_pso(
        PSO_DEPTH_PRE,
        vs_spv.clone(),
        None,
        pos_inputs.clone(),
        pos_elems.clone(),
        0,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_depth_pre.depth_enable = true;
    pso_depth_pre.depth_write = true;
    pso_depth_pre.depth_func = D3D12_COMPARISON_FUNC_ALWAYS;

    let mut pso_db_wide = make_base_gfx_pso(
        PSO_DB_WIDE,
        vs_spv.clone(),
        Some(ps_wide_spv),
        pos_inputs.clone(),
        pos_elems.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_db_wide.depth_bounds_test_enable = true;

    let mut pso_db_narrow = make_base_gfx_pso(
        PSO_DB_NARROW,
        vs_spv.clone(),
        Some(ps_narrow_spv),
        pos_inputs.clone(),
        pos_elems.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_db_narrow.depth_bounds_test_enable = true;

    let mut pso_clip_on = make_base_gfx_pso(
        PSO_CLIP_ON,
        vs_spv.clone(),
        Some(ps_clip_spv.clone()),
        pos_inputs.clone(),
        pos_elems.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_clip_on.depth_clamp_enable = false;

    let mut pso_clip_off = make_base_gfx_pso(
        PSO_CLIP_OFF,
        vs_spv,
        Some(ps_clip_spv),
        pos_inputs,
        pos_elems,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_clip_off.depth_clamp_enable = true;

    // Build vertex buffer:
    // - verts 0..24: 4 vertical bands at depths 0.15, 0.35, 0.65, 0.85
    // - verts 24..30: fullscreen quad at z = 0.50 (for depth-bounds color passes)
    // - verts 30..36: fullscreen quad at z = 1.25 (past far plane, for DepthClipEnable test)
    let mut vb_bytes = Vec::new();
    let band_depths = [0.15f32, 0.35, 0.65, 0.85];
    for (i, &dz) in band_depths.iter().enumerate() {
        let x0 = (i * 16) as f32;
        let x1 = ((i + 1) * 16) as f32;
        push_px_quad_pos3(
            &mut vb_bytes,
            [x0, 0.0, x1, H as f32],
            dz,
            W as f32,
            H as f32,
        );
    }
    push_px_quad_pos3(
        &mut vb_bytes,
        [0.0, 0.0, W as f32, H as f32],
        0.50,
        W as f32,
        H as f32,
    );
    push_px_quad_pos3(
        &mut vb_bytes,
        [0.0, 0.0, W as f32, H as f32],
        1.25,
        W as f32,
        H as f32,
    );

    const VB_ID: u64 = 67910;
    const DSV_ID: u64 = 67911;
    const RT_WIDE_ID: u64 = 67912;
    const RT_NARROW_ID: u64 = 67913;
    const RT_CLIP_ON_ID: u64 = 67914;
    const RT_CLIP_OFF_ID: u64 = 67915;
    const RB_WIDE_ID: u64 = 67916;
    const RB_NARROW_ID: u64 = 67917;
    const RB_CLIP_ON_ID: u64 = 67918;
    const RB_CLIP_OFF_ID: u64 = 67919;

    let mut resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_dsv_spec(DSV_ID, W, H, DXGI_FORMAT_D32_FLOAT),
        make_rtv_spec(RT_WIDE_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_rtv_spec(RT_NARROW_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(RB_WIDE_ID, rb_bytes, false, true),
        make_buffer_spec(RB_NARROW_ID, rb_bytes, false, true),
    ];
    let mut readback_reqs = vec![
        (RB_WIDE_ID, rb_bytes as usize),
        (RB_NARROW_ID, rb_bytes as usize),
    ];
    let mut psos = vec![pso_depth_pre, pso_db_wide, pso_db_narrow];

    let mut cmds = vec![
        D3d12ExecCommand::ClearDsv {
            resource_id: DSV_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_WIDE_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                BG[0] as f32 / 255.0,
                BG[1] as f32 / 255.0,
                BG[2] as f32 / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_NARROW_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                BG[0] as f32 / 255.0,
                BG[1] as f32 / 255.0,
                BG[2] as f32 / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 12)],
        },
        // Pre-populate depth buffer with 4 vertical bands: 0.15, 0.35, 0.65, 0.85.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(DSV_ID, 0)),
        },
    ];
    for i in 0..4u32 {
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH_PRE,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: i * 6,
            first_instance: 0,
        });
    }
    // Wide bounds [0.25, 0.75] -> only bands 0.35 and 0.65 receive color writes.
    cmds.extend([
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_WIDE_ID, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DSV_ID, 0)),
        },
        D3d12ExecCommand::SetDepthBounds {
            min: 0.25,
            max: 0.75,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DB_WIDE,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        // Narrow bounds [0.50, 0.75] -> only band 0.65 receives color writes.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_NARROW_ID, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DSV_ID, 0)),
        },
        D3d12ExecCommand::SetDepthBounds {
            min: 0.50,
            max: 0.75,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DB_NARROW,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_WIDE_ID,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: RT_WIDE_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_NARROW_ID,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: RT_NARROW_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let run_clip_test = caps.depth_clamp || caps.depth_clip_enable;
    let mut res_ids = vec![
        VB_ID,
        DSV_ID,
        RT_WIDE_ID,
        RT_NARROW_ID,
        RB_WIDE_ID,
        RB_NARROW_ID,
    ];
    if run_clip_test {
        resources.extend([
            make_rtv_spec(RT_CLIP_ON_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
            make_rtv_spec(RT_CLIP_OFF_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
            make_buffer_spec(RB_CLIP_ON_ID, rb_bytes, false, true),
            make_buffer_spec(RB_CLIP_OFF_ID, rb_bytes, false, true),
        ]);
        readback_reqs.extend([
            (RB_CLIP_ON_ID, rb_bytes as usize),
            (RB_CLIP_OFF_ID, rb_bytes as usize),
        ]);
        psos.extend([pso_clip_on, pso_clip_off]);
        res_ids.extend([RT_CLIP_ON_ID, RT_CLIP_OFF_ID, RB_CLIP_ON_ID, RB_CLIP_OFF_ID]);
        cmds.extend([
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_CLIP_ON_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [
                    CLIP_BG[0] as f32 / 255.0,
                    CLIP_BG[1] as f32 / 255.0,
                    CLIP_BG[2] as f32 / 255.0,
                    1.0,
                ],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_CLIP_ON_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLIP_ON,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 30,
                first_instance: 0,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_CLIP_OFF_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [
                    CLIP_BG[0] as f32 / 255.0,
                    CLIP_BG[1] as f32 / 255.0,
                    CLIP_BG[2] as f32 / 255.0,
                    1.0,
                ],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_CLIP_OFF_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLIP_OFF,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 30,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_CLIP_ON_ID,
                dst_offset: 0,
                row_pitch,
                width: W,
                height: H,
                src_tex_id: RT_CLIP_ON_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_CLIP_OFF_ID,
                dst_offset: 0,
                row_pitch,
                width: W,
                height: H,
                src_tex_id: RT_CLIP_OFF_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    } else {
        eprintln!(
            "[entry679] depth_clip: adapter `{}` lacks depthClamp/VK_EXT_depth_clip_enable, skipping clip sub-check",
            caps.name
        );
    }

    let result = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(VB_ID, vb_bytes.as_slice())],
            &readback_reqs,
            &psos,
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("execute_batch depth bounds + clip");

    let wide_buf = find_rb(&result.readback_buffers, RB_WIDE_ID);
    let narrow_buf = find_rb(&result.readback_buffers, RB_NARROW_ID);
    let pitch = row_pitch as usize;

    let mut wide_hits = [0u32; 4];
    let mut narrow_hits = [0u32; 4];
    for y in 0..H {
        for x in 0..W {
            let band = (x / 16) as usize;
            let expected_wide = if band == 1 || band == 2 { HIT_WIDE } else { BG };
            let got_wide = read_rgba(wide_buf, pitch, x, y);
            assert_eq!(
                got_wide, expected_wide,
                "{}: wide depth bounds mismatch at ({x},{y}) band={band} (z={})",
                caps.name, band_depths[band]
            );
            if got_wide == HIT_WIDE {
                wide_hits[band] += 1;
            }

            let expected_narrow = if band == 2 { HIT_NARROW } else { BG };
            let got_narrow = read_rgba(narrow_buf, pitch, x, y);
            assert_eq!(
                got_narrow, expected_narrow,
                "{}: narrow depth bounds mismatch at ({x},{y}) band={band} (z={})",
                caps.name, band_depths[band]
            );
            if got_narrow == HIT_NARROW {
                narrow_hits[band] += 1;
            }
        }
    }
    assert_eq!(wide_hits, [0, 1024, 1024, 0]);
    assert_eq!(narrow_hits, [0, 0, 1024, 0]);

    let mut clip_summary = "skipped".to_string();
    if run_clip_test {
        let clip_on_buf = find_rb(&result.readback_buffers, RB_CLIP_ON_ID);
        let clip_off_buf = find_rb(&result.readback_buffers, RB_CLIP_OFF_ID);
        let mut clipped_bg_count = 0u32;
        let mut clamped_hit_count = 0u32;
        for y in 0..H {
            for x in 0..W {
                let got_on = read_rgba(clip_on_buf, pitch, x, y);
                assert_eq!(
                    got_on, CLIP_BG,
                    "{}: DepthClipEnable=true should clip z=1.25 at ({x},{y})",
                    caps.name
                );
                clipped_bg_count += 1;

                let got_off = read_rgba(clip_off_buf, pitch, x, y);
                assert_eq!(
                    got_off, CLIP_SURVIVE,
                    "{}: DepthClipEnable=false should clamp and keep z=1.25 at ({x},{y})",
                    caps.name
                );
                clamped_hit_count += 1;
            }
        }
        clip_summary = format!(
            "depth_clip_enable_ext={} clipped_bg={clipped_bg_count} clamped_hit={clamped_hit_count}",
            caps.depth_clip_enable
        );
    }

    eprintln!(
        "[entry679 ok] depth_bounds_clip ({}): wide_hits={wide_hits:?} narrow_hits={narrow_hits:?} {clip_summary}",
        caps.name
    );

    cleanup_and_assert_zero_leaks(&mut exec, &res_ids, "depth_bounds_clip");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry679_instanced_grid_step_rates_offsets_and_sv_instance_id() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("instanced_grid") else {
        return;
    };

    assert!(
        caps.vertex_divisor,
        "{}: expected vertex_attribute_divisor support for InstanceDataStepRate=2",
        caps.name
    );

    const W: u32 = 64;
    const H: u32 = 64;
    const BG: [u8; 4] = [12, 18, 30, 255];
    const CELL_W: u32 = 12;
    const CELL_H: u32 = 20;
    const START_VERTEX: i32 = 4;
    const START_INSTANCE: u32 = 2;

    let row_pitch = aligned_pitch(W * 4);
    let rb_bytes = (row_pitch * H) as u64;

    // Slot 0: unit quad in [0, 1] x [0, 1], offset by BaseVertexLocation = 4.
    // Slot 1 (step rate 1): (cell_x0_ndc, cell_y0_ndc, r_base_norm, g_norm), offset by StartInstanceLocation = 2.
    // Slot 2 (step rate 2): (b_norm, 0, 0, 0), offset by StartInstanceLocation = 2 (per D3D12 & VK_EXT_vertex_attribute_divisor).
    // SV_InstanceID is folded directly into R so an un-subtracted gl_InstanceIndex fails immediately.
    let vs_hlsl = r#"
        struct VsIn {
            float2 unit_pos : POSITION;
            float4 inst1 : TEXCOORD0;
            float4 inst2 : TEXCOORD1;
            uint iid : SV_InstanceID;
        };
        struct PsIn {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };
        PsIn main(VsIn input) {
            PsIn o;
            float2 cell_size_ndc = float2((12.0 / 64.0) * 2.0, (20.0 / 64.0) * 2.0);
            float ndc_x = input.inst1.x + input.unit_pos.x * cell_size_ndc.x;
            float ndc_y = input.inst1.y - input.unit_pos.y * cell_size_ndc.y;
            o.pos = float4(ndc_x, ndc_y, 0.5, 1.0);
            float r = input.inst1.z + (float(input.iid) * 16.0) / 255.0;
            float g = input.inst1.w;
            float b = input.inst2.x;
            o.color = float4(r, g, b, 1.0);
            return o;
        }
    "#;
    let ps_hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            float4 color : COLOR0;
        };
        float4 main(PsIn input) : SV_Target {
            return input.color;
        }
    "#;

    let (vs_spv, _) = compile_hlsl_opt("e679_inst_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e679_inst_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let vs_inputs = vec![
        ("POSITION".to_string(), 0, 0),
        ("TEXCOORD".to_string(), 0, 1),
        ("TEXCOORD".to_string(), 1, 2),
    ];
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
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_string(),
            semantic_index: 1,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 2,
            aligned_byte_offset: 0,
            input_slot_class: 1,
            instance_data_step_rate: 2,
        },
    ];

    const PSO_INST: u64 = 67920;
    let pso = make_base_gfx_pso(
        PSO_INST,
        vs_spv,
        Some(ps_spv),
        vs_inputs,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    // Slot 0 VB: 4 poisoned vertices at 0..4 (giant oversized quad) + 4 valid unit quad vertices at 4..8.
    let mut vb0_bytes = Vec::new();
    for [x, y] in [
        [-4.0f32, -4.0],
        [4.0, -4.0],
        [-4.0, 4.0],
        [4.0, 4.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ] {
        push_f32(&mut vb0_bytes, x);
        push_f32(&mut vb0_bytes, y);
    }

    // Index buffer: 2 triangles covering the unit quad [0, 1, 2, 1, 3, 2].
    let indices: [u32; 6] = [0, 1, 2, 1, 3, 2];
    let mut ib_bytes = Vec::with_capacity(indices.len() * 4);
    for idx in indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    // 4x2 grid cell top-left pixel coordinates inside 64x64 RT with margins and gutters.
    let col_x: [u32; 4] = [2, 18, 34, 50];
    let row_y: [u32; 2] = [8, 36];
    let r_bases: [u8; 8] = [20, 40, 60, 80, 100, 120, 130, 140];
    let g_vals: [u8; 8] = [32, 64, 96, 128, 160, 192, 224, 248];
    let b_pair_vals: [u8; 4] = [48, 112, 176, 240];

    // Slot 1 VB: 2 poisoned entries at 0..2 + 8 valid entries at 2..10.
    let mut vb1_bytes = Vec::new();
    for _ in 0..START_INSTANCE {
        for v in [-1.0f32, 1.0, 1.0, 0.0] {
            push_f32(&mut vb1_bytes, v);
        }
    }
    for iid in 0..8usize {
        let cx = col_x[iid % 4] as f32;
        let cy = row_y[iid / 4] as f32;
        let nx0 = (cx / W as f32) * 2.0 - 1.0;
        let ny0 = 1.0 - (cy / H as f32) * 2.0;
        push_f32(&mut vb1_bytes, nx0);
        push_f32(&mut vb1_bytes, ny0);
        push_f32(&mut vb1_bytes, r_bases[iid] as f32 / 255.0);
        push_f32(&mut vb1_bytes, g_vals[iid] as f32 / 255.0);
    }

    // Slot 2 VB (InstanceDataStepRate = 2): 2 poisoned entries at 0..2 + 4 valid pair entries at 2..6.
    let mut vb2_bytes = Vec::new();
    for _ in 0..START_INSTANCE {
        for v in [1.0f32, 1.0, 1.0, 1.0] {
            push_f32(&mut vb2_bytes, v);
        }
    }
    for &b in &b_pair_vals {
        push_f32(&mut vb2_bytes, b as f32 / 255.0);
        push_f32(&mut vb2_bytes, 0.0);
        push_f32(&mut vb2_bytes, 0.0);
        push_f32(&mut vb2_bytes, 0.0);
    }

    const VB0_ID: u64 = 67930;
    const VB1_ID: u64 = 67931;
    const VB2_ID: u64 = 67932;
    const IB_ID: u64 = 67933;
    const RT_ID: u64 = 67934;
    const RB_ID: u64 = 67935;

    let resources = vec![
        make_buffer_spec(VB0_ID, vb0_bytes.len() as u64, true, false),
        make_buffer_spec(VB1_ID, vb1_bytes.len() as u64, true, false),
        make_buffer_spec(VB2_ID, vb2_bytes.len() as u64, true, false),
        make_buffer_spec(IB_ID, ib_bytes.len() as u64, true, false),
        make_rtv_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                BG[0] as f32 / 255.0,
                BG[1] as f32 / 255.0,
                BG[2] as f32 / 255.0,
                1.0,
            ],
            rects: Vec::new(),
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
            views: vec![(VB0_ID, 0, 8), (VB1_ID, 0, 16), (VB2_ID, 0, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_ID, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_INST,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 8,
            first_index: 0,
            vertex_offset: START_VERTEX,
            first_instance: START_INSTANCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[
                (VB0_ID, vb0_bytes.as_slice()),
                (VB1_ID, vb1_bytes.as_slice()),
                (VB2_ID, vb2_bytes.as_slice()),
                (IB_ID, ib_bytes.as_slice()),
            ],
            &[(RB_ID, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("execute_batch instanced grid");

    let buf = find_rb(&result.readback_buffers, RB_ID);
    let pitch = row_pitch as usize;
    let mut cell_px = 0u32;
    let mut bg_px = 0u32;
    let mut max_diff = 0u8;

    for y in 0..H {
        for x in 0..W {
            let mut hit_cell: Option<usize> = None;
            for iid in 0..8usize {
                let x0 = col_x[iid % 4];
                let y0 = row_y[iid / 4];
                if x >= x0 && x < x0 + CELL_W && y >= y0 && y < y0 + CELL_H {
                    hit_cell = Some(iid);
                    break;
                }
            }
            let got = read_rgba(buf, pitch, x, y);
            let expected = if let Some(iid) = hit_cell {
                cell_px += 1;
                [
                    r_bases[iid] + (iid as u8) * 16,
                    g_vals[iid],
                    b_pair_vals[iid / 2],
                    255,
                ]
            } else {
                bg_px += 1;
                BG
            };
            for ch in 0..4 {
                max_diff = max_diff.max(got[ch].abs_diff(expected[ch]));
            }
            assert_eq!(
                got, expected,
                "{}: instanced pixel mismatch at ({x},{y}) cell={hit_cell:?}",
                caps.name
            );
        }
    }
    assert_eq!(cell_px, 8 * CELL_W * CELL_H);
    assert_eq!(bg_px, W * H - 8 * CELL_W * CELL_H);
    assert_eq!(max_diff, 0);

    eprintln!(
        "[entry679 ok] instanced_grid ({}): cell_px={cell_px} bg_px={bg_px} max_diff={max_diff}",
        caps.name
    );

    cleanup_and_assert_zero_leaks(
        &mut exec,
        &[VB0_ID, VB1_ID, VB2_ID, IB_ID, RT_ID, RB_ID],
        "instanced_grid",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry679_rwbyteaddress_load4_store4_groupshared_and_cas_atomics() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("rwbyteaddress_atomics") else {
        return;
    };

    const NUM_GROUPS: usize = 16;
    const GROUP_THREADS: usize = 256;
    const INPUT_COUNT: usize = NUM_GROUPS * GROUP_THREADS; // 4,096 u32s
    const INPUT_BYTES: u64 = (INPUT_COUNT * 4) as u64; // 16,384 bytes
    const OUTPUT_WORDS: usize = 128; // 512 bytes (4 global atomics + 16*4 group Store4 + sentinel tail)
    const OUTPUT_BYTES: u64 = (OUTPUT_WORDS * 4) as u64;
    const SENTINEL: u32 = 0xDEAD_BEEF;

    // 4,096 deterministic u32 values in [17, 250_000], with the single maximum forced odd
    // so max_even != global_max.
    let mut state: u32 = 0x6790_ABCD;
    let mut inputs = Vec::with_capacity(INPUT_COUNT);
    for i in 0..INPUT_COUNT {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let mut v = 17 + ((state >> 8) % 100_000);
        if i == 2345 {
            v = 249_999; // odd global max
        } else if i == 1111 {
            v = 249_996; // even global max_even (< global_max)
        }
        inputs.push(v);
    }

    // CPU reference.
    let mut ref_total_sum = 0u32;
    let mut ref_min = u32::MAX;
    let mut ref_max = 0u32;
    let mut ref_max_even = 0u32;
    let mut ref_groups = [[0u32; 4]; NUM_GROUPS];
    for (g, g_out) in ref_groups.iter_mut().enumerate() {
        let slice = &inputs[g * GROUP_THREADS..(g + 1) * GROUP_THREADS];
        let mut g_sum = 0u32;
        let mut g_min = u32::MAX;
        let mut g_max = 0u32;
        let mut g_max_even = 0u32;
        for &v in slice {
            g_sum = g_sum.wrapping_add(v);
            g_min = g_min.min(v);
            g_max = g_max.max(v);
            if (v & 1) == 0 {
                g_max_even = g_max_even.max(v);
            }
        }
        *g_out = [g_sum, g_min, g_max, g_max_even];
        ref_total_sum = ref_total_sum.wrapping_add(g_sum);
        ref_min = ref_min.min(g_min);
        ref_max = ref_max.max(g_max);
        ref_max_even = ref_max_even.max(g_max_even);
    }
    assert_eq!(ref_max, 249_999);
    assert_eq!(ref_max_even, 249_996);

    let cs_hlsl = r#"
        ByteAddressBuffer g_in : register(t0);
        RWByteAddressBuffer g_out : register(u0);

        groupshared uint s_sum[256];
        groupshared uint s_min[256];
        groupshared uint s_max[256];
        groupshared uint s_max_even[256];

        [numthreads(256, 1, 1)]
        void main(
            uint3 gtid : SV_GroupThreadID,
            uint3 gpid : SV_GroupID
        ) {
            uint lane = gtid.x;
            if (lane < 64u) {
                uint base_u32 = gpid.x * 256u + lane * 4u;
                uint4 v = g_in.Load4(base_u32 * 4u);
                s_sum[lane] = v.x + v.y + v.z + v.w;
                s_min[lane] = min(min(v.x, v.y), min(v.z, v.w));
                s_max[lane] = max(max(v.x, v.y), max(v.z, v.w));
                uint me = 0u;
                if ((v.x & 1u) == 0u) me = max(me, v.x);
                if ((v.y & 1u) == 0u) me = max(me, v.y);
                if ((v.z & 1u) == 0u) me = max(me, v.z);
                if ((v.w & 1u) == 0u) me = max(me, v.w);
                s_max_even[lane] = me;
            } else {
                s_sum[lane] = 0u;
                s_min[lane] = 0xFFFFFFFFu;
                s_max[lane] = 0u;
                s_max_even[lane] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

            [unroll]
            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                if (lane < stride) {
                    s_sum[lane] += s_sum[lane + stride];
                    s_min[lane] = min(s_min[lane], s_min[lane + stride]);
                    s_max[lane] = max(s_max[lane], s_max[lane + stride]);
                    s_max_even[lane] = max(s_max_even[lane], s_max_even[lane + stride]);
                }
                GroupMemoryBarrierWithGroupSync();
            }

            if (lane == 0u) {
                uint g_sum = s_sum[0];
                uint g_min = s_min[0];
                uint g_max = s_max[0];
                uint g_max_even = s_max_even[0];

                g_out.Store4(16u + gpid.x * 16u, uint4(g_sum, g_min, g_max, g_max_even));

                uint ignored = 0u;
                g_out.InterlockedAdd(0u, g_sum, ignored);
                g_out.InterlockedMin(4u, g_min, ignored);
                g_out.InterlockedMax(8u, g_max, ignored);

                // CAS-based global max-even update.
                uint cur = g_out.Load(12u);
                [loop]
                for (uint iter = 0u; iter < 64u; ++iter) {
                    if (g_max_even <= cur) break;
                    uint orig = 0u;
                    g_out.InterlockedCompareExchange(12u, cur, g_max_even, orig);
                    if (orig == cur) break;
                    cur = orig;
                }
            }
        }
    "#;

    let (cs_spv, cs_bindings) = compile_hlsl_opt("e679_bab_cs", cs_hlsl, "main", "cs_5_0", 0);
    let srv_slot = find_binding(&cs_bindings, 2, 0);
    let uav_slot = find_binding(&cs_bindings, 4, 0);

    const PSO_CS: u64 = 67940;
    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    };

    let mut in_bytes = Vec::with_capacity(INPUT_BYTES as usize);
    for &v in &inputs {
        in_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let mut init_words = vec![SENTINEL; OUTPUT_WORDS];
    init_words[0] = 0; // sum
    init_words[1] = u32::MAX; // min
    init_words[2] = 0; // max
    init_words[3] = 0; // max_even
    let mut init_bytes = Vec::with_capacity(OUTPUT_BYTES as usize);
    for &w in &init_words {
        init_bytes.extend_from_slice(&w.to_le_bytes());
    }

    const IN_UP_ID: u64 = 67950;
    const IN_DEV_ID: u64 = 67951;
    const OUT_UP_ID: u64 = 67952;
    const OUT_DEV_ID: u64 = 67953;
    const OUT_RB_ID: u64 = 67954;

    let resources = vec![
        make_buffer_spec(IN_UP_ID, INPUT_BYTES, true, false),
        make_buffer_spec(IN_DEV_ID, INPUT_BYTES, false, false),
        make_buffer_spec(OUT_UP_ID, OUTPUT_BYTES, true, false),
        make_buffer_spec(OUT_DEV_ID, OUTPUT_BYTES, false, false),
        make_buffer_spec(OUT_RB_ID, OUTPUT_BYTES, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: IN_DEV_ID,
            dst_offset: 0,
            src_id: IN_UP_ID,
            src_offset: 0,
            num_bytes: INPUT_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: OUT_DEV_ID,
            dst_offset: 0,
            src_id: OUT_UP_ID,
            src_offset: 0,
            num_bytes: OUTPUT_BYTES,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: OUT_DEV_ID,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: srv_slot.spirv_binding,
                    kind: 2,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: IN_DEV_ID,
                        offset: 0,
                        size: INPUT_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: uav_slot.spirv_binding,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: OUT_DEV_ID,
                        offset: 0,
                        size: OUTPUT_BYTES,
                    },
                },
            ],
            x: NUM_GROUPS as u32,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: OUT_DEV_ID,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: OUT_RB_ID,
            dst_offset: 0,
            src_id: OUT_DEV_ID,
            src_offset: 0,
            num_bytes: OUTPUT_BYTES,
        },
    ];

    let result = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[
                (IN_UP_ID, in_bytes.as_slice()),
                (OUT_UP_ID, init_bytes.as_slice()),
            ],
            &[(OUT_RB_ID, OUTPUT_BYTES as usize)],
            &[],
            &[cs_pso],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("execute_batch rwbyteaddress atomics");

    let out_bytes = find_rb(&result.readback_buffers, OUT_RB_ID);
    let read_word = |idx: usize| -> u32 {
        u32::from_le_bytes(out_bytes[idx * 4..(idx + 1) * 4].try_into().unwrap())
    };

    let got_sum = read_word(0);
    let got_min = read_word(1);
    let got_max = read_word(2);
    let got_max_even = read_word(3);

    assert_eq!(got_sum, ref_total_sum, "{}: global sum mismatch", caps.name);
    assert_eq!(got_min, ref_min, "{}: global min mismatch", caps.name);
    assert_eq!(got_max, ref_max, "{}: global max mismatch", caps.name);
    assert_eq!(
        got_max_even, ref_max_even,
        "{}: CAS global max_even mismatch",
        caps.name
    );

    for (g, expected) in ref_groups.iter().enumerate() {
        let base = 4 + g * 4;
        let got = [
            read_word(base),
            read_word(base + 1),
            read_word(base + 2),
            read_word(base + 3),
        ];
        assert_eq!(got, *expected, "{}: group {g} Store4 mismatch", caps.name);
    }
    for idx in (4 + NUM_GROUPS * 4)..OUTPUT_WORDS {
        assert_eq!(
            read_word(idx),
            SENTINEL,
            "{}: trailing sentinel word[{idx}] corrupted",
            caps.name
        );
    }

    eprintln!(
        "[entry679 ok] rwbyteaddress_atomics ({}): sum={got_sum} min={got_min} max={got_max} max_even={got_max_even} groups_checked={NUM_GROUPS}",
        caps.name
    );

    cleanup_and_assert_zero_leaks(
        &mut exec,
        &[IN_UP_ID, IN_DEV_ID, OUT_UP_ID, OUT_DEV_ID, OUT_RB_ID],
        "rwbyteaddress_atomics",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
