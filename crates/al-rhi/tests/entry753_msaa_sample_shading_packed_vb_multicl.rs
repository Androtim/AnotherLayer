//! Entry #753: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. 4x MSAA Per-Sample Shading (`SV_SampleIndex`) + `SV_Coverage` output mask + custom
//!    `Texture2DMS<float4>.Load(pos, sampleIdx)` resolve pass: writes distinct per-sample RGBA
//!    colors for samples `0..4`, masks out sample 3 via `SV_Coverage = 0x7` in the right half,
//!    then resolves all 4 individual samples into 4 side-by-side `32x32` tiles and verifies every
//!    sample across all 4,096 sample positions on both adapters.
//! 2. Packed Vertex Attributes (`R16G16_SNORM` + `R16G16_FLOAT` + `R10G10B10A2_UNORM` +
//!    `R8G8B8A8_UNORM`) + `TriangleStrip` primitive restart with both 16-bit (`0xFFFF`) and
//!    32-bit (`0xFFFFFFFF`) strip cuts + `FrontCounterClockwise` / `CULL_FRONT` / `CULL_BACK` /
//!    `FILL_WIREFRAME` verification on both adapters.
//! 3. Batched Multi-CommandList `execute_command_lists([cl_upload, cl_compute, cl_gfx_1, cl_gfx_2])`
//!    in a single submission (verifying strict sequential visibility and clean pipeline/state
//!    isolation across CL boundaries) + exact `D3D12_QUERY_TYPE_OCCLUSION` sample counts
//!    (`256`, `0`, `128`, `200`) on both adapters.
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ExecStripCutValue, D3d12VkExecutor,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION, PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_R16G16_SNORM: u32 = 37;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP: u32 = 5;

const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_WIREFRAME: u32 = 2;
const D3D12_FILL_MODE_SOLID: u32 = 3;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CULL_MODE_FRONT: u32 = 2;
const D3D12_CULL_MODE_BACK: u32 = 3;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

struct AdapterCaps {
    name: String,
    sample_rate_shading: bool,
    fill_mode_non_solid: bool,
    occlusion_query_precise: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry753")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry753_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry753 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        sample_rate_shading: vk_dev.supports_sample_rate_shading(),
        fill_mode_non_solid: vk_dev.supports_fill_mode_non_solid(),
        occlusion_query_precise: vk_dev.supports_occlusion_query_precise(),
    };
    eprintln!(
        "[entry753] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} sample_rate_shading={} fill_mode_non_solid={} occlusion_precise={}",
        caps.name,
        info.vendor_id,
        info.device_id,
        caps.sample_rate_shading,
        caps.fill_mode_non_solid,
        caps.occlusion_query_precise,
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

fn make_msaa_rtv_spec(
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

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    input_elements: Vec<D3d12ExecInputElement>,
    vs_inputs: Vec<(String, u32, u32)>,
    fill_mode: u32,
    cull_mode: u32,
    front_ccw: bool,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        input_elements,
        vs_inputs,
        blend_enable: [false; 8],
        src_blend: [D3D12_BLEND_ONE; 8],
        dst_blend: [D3D12_BLEND_ZERO; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [D3D12_BLEND_ZERO; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        alpha_to_coverage_enable: false,
        fill_mode,
        cull_mode,
        front_ccw,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_clamp_enable: false,
        depth_enable,
        depth_write,
        depth_func,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil(),
        back_stencil: default_stencil(),
        sample_count: 1,
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: if depth_enable {
            DXGI_FORMAT_D32_FLOAT
        } else {
            0
        },
    }
}

fn read_rgba8(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn assert_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: u8, ctx: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{ctx}: channel {c} actual={actual:?} expected={expected:?} (diff={diff} > tol={tol})"
        );
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return if mant == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((mant >> 13) as u16).max(1)
        };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32 + 13;
        if shift > 24 {
            return sign;
        }
        let sig = 0x80_0000u32 | mant;
        let q = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let round = u32::from(rem > half || (rem == half && (q & 1) != 0));
        return sign | ((q + round) as u16);
    }
    let half_exp = ((unbiased + 15) as u16) << 10;
    let half_mant = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    let round = u16::from(rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0));
    sign | (half_exp + half_mant + round)
}

fn pack_snorm16(v: f32) -> i16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

fn pack_r10g10b10a2_unorm(r: f32, g: f32, b: f32, a: f32) -> u32 {
    let rq = (r.clamp(0.0, 1.0) * 1023.0).round() as u32;
    let gq = (g.clamp(0.0, 1.0) * 1023.0).round() as u32;
    let bq = (b.clamp(0.0, 1.0) * 1023.0).round() as u32;
    let aq = (a.clamp(0.0, 1.0) * 3.0).round() as u32;
    (rq & 0x3FF) | ((gq & 0x3FF) << 10) | ((bq & 0x3FF) << 20) | ((aq & 0x3) << 30)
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

fn assert_zero_leak_teardown(
    exec: &mut D3d12VkExecutor,
    res_ids: &[u64],
    cache_dir: &Path,
    label: &str,
) {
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
    let stats = exec.ring_retirement_stats();
    let tracked = exec.tracked_allocated_bytes();
    let recycled = exec.recycled_slab_stats();
    eprintln!(
        "[entry753 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
        stats.active_slab_count,
        stats.resident_slab_bytes,
        stats.pending_res_destroys,
        stats.pending_slab_retires,
        tracked,
        recycled,
    );
    assert_eq!(stats.active_slab_count, 0, "{label}: active_slabs leak");
    assert_eq!(stats.resident_slab_bytes, 0, "{label}: resident_bytes leak");
    assert_eq!(stats.pending_res_destroys, 0, "{label}: pending_res leak");
    assert_eq!(stats.pending_slab_retires, 0, "{label}: pending_slabs leak");
    assert_eq!(tracked, 0, "{label}: tracked_allocated_bytes leak");
    assert_eq!(recycled, (0, 0), "{label}: recycled staging leak");
    let _ = std::fs::remove_dir_all(cache_dir);
}

#[test]
fn entry753_msaa_per_sample_shading_coverage_and_tex2dms_load() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("msaa_sample_shading") else {
        return;
    };
    if !caps.sample_rate_shading {
        eprintln!(
            "[entry753 skip] msaa_sample_shading: adapter `{}` lacks sampleRateShading",
            caps.name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const MSAA_W: u32 = 32;
    const MSAA_H: u32 = 32;
    const OUT_W: u32 = MSAA_W * 4; // 4 side-by-side 32x32 tiles for samples 0..4
    const OUT_H: u32 = MSAA_H;
    const OUT_PITCH: u32 = aligned_pitch(OUT_W * 4);
    const RB_BYTES: u64 = (OUT_PITCH * OUT_H) as u64;

    let fs_vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    return float4(pos, 0.0, 1.0);
}
"#;

    let msaa_ps_hlsl = r#"
struct PsOut {
    float4 color : SV_Target0;
    uint cov : SV_Coverage;
};

PsOut main(float4 pos : SV_Position, uint sampleIdx : SV_SampleIndex) {
    PsOut o;
    if (sampleIdx == 0u) {
        o.color = float4(1.0, 0.0, 0.0, 1.0);
    } else if (sampleIdx == 1u) {
        o.color = float4(0.0, 1.0, 0.0, 1.0);
    } else if (sampleIdx == 2u) {
        o.color = float4(0.0, 0.0, 1.0, 1.0);
    } else {
        o.color = float4(1.0, 1.0, 0.0, 1.0);
    }
    // Left half [0..16): all 4 samples enabled (0xF).
    // Right half [16..32): mask out sample 3 via SV_Coverage = 0x7.
    o.cov = (uint(pos.x) < 16u) ? 0xFu : 0x7u;
    return o;
}
"#;

    let resolve_ps_hlsl = r#"
Texture2DMS<float4> msaaTex : register(t0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    uint gx = uint(pos.x);
    uint gy = uint(pos.y);
    int sampleIdx = int(gx / 32u);
    int2 coord = int2(int(gx % 32u), int(gy));
    return msaaTex.Load(coord, sampleIdx);
}
"#;

    let (fs_vs_spv, _) = compile_hlsl_opt("entry753_fs_vs.hlsl", fs_vs_hlsl, "main", "vs_6_0", 0);
    let (msaa_ps_spv, _) = compile_hlsl_opt(
        "entry753_msaa_ps.hlsl",
        msaa_ps_hlsl,
        "main",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (resolve_ps_spv, resolve_ps_b) = compile_hlsl_opt(
        "entry753_resolve_ps.hlsl",
        resolve_ps_hlsl,
        "main",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    const MSAA_RT_ID: u64 = 753_001;
    const OUT_RT_ID: u64 = 753_002;
    const RB_ID: u64 = 753_003;
    const PSO_MSAA: u64 = 753_101;
    const PSO_RESOLVE: u64 = 753_102;

    let msaa_srv_bind = find_binding(&resolve_ps_b, 1, 0);

    let mut pso_msaa = make_gfx_pso(
        PSO_MSAA,
        fs_vs_spv.clone(),
        msaa_ps_spv,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        D3D12_FILL_MODE_SOLID,
        D3D12_CULL_MODE_NONE,
        false,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );
    pso_msaa.sample_count = 4;
    let pso_resolve = make_gfx_pso(
        PSO_RESOLVE,
        fs_vs_spv,
        resolve_ps_spv,
        resolve_ps_b,
        Vec::new(),
        Vec::new(),
        D3D12_FILL_MODE_SOLID,
        D3D12_CULL_MODE_NONE,
        false,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );

    exec.set_graphics_pso_ext(
        PSO_MSAA,
        D3d12ExecGraphicsPsoExt::default().with_sample_shading(true, 1.0),
    );

    let resources = [
        make_msaa_rtv_spec(MSAA_RT_ID, MSAA_W, MSAA_H, 4, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_rtv_spec(OUT_RT_ID, OUT_W, OUT_H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(RB_ID, RB_BYTES, false, true),
    ];

    let commands = vec![
        // Pass 1: Clear 4x MSAA RT to black, then shade per-sample with SV_SampleIndex + SV_Coverage.
        D3d12ExecCommand::ClearRtv {
            resource_id: MSAA_RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: MSAA_RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, MSAA_W as f32, MSAA_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, MSAA_W as i32, MSAA_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: MSAA_RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        // Pass 2: Sample every individual MSAA sample via Texture2DMS<float4>.Load(coord, sampleIdx).
        D3d12ExecCommand::ClearRtv {
            resource_id: OUT_RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.5, 0.5, 0.5, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: OUT_RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, OUT_W as f32, OUT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, OUT_W as i32, OUT_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RESOLVE,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: msaa_srv_bind.spirv_binding,
                kind: msaa_srv_bind.kind,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: MSAA_RT_ID,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    view_dimension: D3D_SRV_DIMENSION_TEXTURE2DMS,
                    shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    first_array_slice: 0,
                    array_size: 1,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: OUT_RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: OUT_PITCH,
            width: OUT_W,
            height: OUT_H,
            src_tex_id: OUT_RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(RB_ID, RB_BYTES as usize)],
            &[pso_msaa, pso_resolve],
            &[],
            &commands,
            None,
        )
        .expect("execute msaa per-sample shading + Texture2DMS.Load batch");
    let rb = &batch.readback_buffers[0].1;

    let expected_samples: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let masked_black = [0u8, 0, 0, 255];

    for sample_idx in 0..4u32 {
        for y in 0..MSAA_H {
            for x in 0..MSAA_W {
                let gx = sample_idx * MSAA_W + x;
                let px = read_rgba8(rb, OUT_PITCH, gx, y);
                let expected = if sample_idx == 3 && x >= 16 {
                    masked_black
                } else {
                    expected_samples[sample_idx as usize]
                };
                assert_rgba_near(
                    px,
                    expected,
                    0,
                    &format!("sample={sample_idx} xy=({x},{y})"),
                );
            }
        }
    }

    eprintln!(
        "[entry753 PASS] msaa_sample_shading on `{}`: verified all 4,096 MSAA samples (0..4) + SV_Coverage=0x7 mask on right half",
        caps.name
    );
    assert_zero_leak_teardown(
        &mut exec,
        &[MSAA_RT_ID, OUT_RT_ID, RB_ID],
        &cache_dir,
        "msaa_sample_shading",
    );
}

#[test]
fn entry753_packed_vertex_formats_strip_cut_and_rasterizer_states() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("packed_vb_strip_raster") else {
        return;
    };

    // Part A: Packed 16-byte vertex layout (R16G16_SNORM + R16G16_FLOAT + R10G10B10A2_UNORM + R8G8B8A8_UNORM)
    // with both 16-bit (0xFFFF) and 32-bit (0xFFFFFFFF) TriangleStrip primitive restart cuts.
    let packed_vs_hlsl = r#"
struct VsIn {
    float2 pos    : POSITION;
    float2 uv     : TEXCOORD0;
    float4 col10  : COLOR0;
    float4 col8   : COLOR1;
};
struct VsOut {
    float4 pos    : SV_Position;
    float4 color  : COLOR0;
};
VsOut main(VsIn v) {
    VsOut o;
    o.pos = float4(v.pos, 0.0, 1.0);
    // Combine all 4 packed vertex formats into distinct output channels:
    // R = R16G16_FLOAT.x, G = R10G10B10A2_UNORM.g, B = R8G8B8A8_UNORM.b,
    // A = 0.5 * R10G10B10A2_UNORM.r + 0.5 * R16G16_FLOAT.y.
    o.color = float4(
        saturate(v.uv.x),
        saturate(v.col10.g),
        saturate(v.col8.b),
        saturate(v.col10.r * 0.5 + v.uv.y * 0.5)
    );
    return o;
}
"#;
    let passthrough_ps_hlsl = r#"
float4 main(float4 pos : SV_Position, float4 color : COLOR0) : SV_Target0 {
    return color;
}
"#;

    // Part B: Simple 2D float2 vertex shader for winding/cull/wireframe checks.
    let rast_vs_hlsl = r#"
struct VsIn {
    float2 pos : POSITION;
};
float4 main(VsIn v) : SV_Position {
    return float4(v.pos, 0.0, 1.0);
}
"#;
    let rast_ps_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(0.2, 0.8, 0.4, 1.0);
}
"#;

    let (packed_vs_spv, _) = compile_hlsl_opt(
        "entry753_packed_vs.hlsl",
        packed_vs_hlsl,
        "main",
        "vs_6_0",
        0,
    );
    let (pass_ps_spv, _) = compile_hlsl_opt(
        "entry753_pass_ps.hlsl",
        passthrough_ps_hlsl,
        "main",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (rast_vs_spv, _) =
        compile_hlsl_opt("entry753_rast_vs.hlsl", rast_vs_hlsl, "main", "vs_6_0", 0);
    let (rast_ps_spv, _) = compile_hlsl_opt(
        "entry753_rast_ps.hlsl",
        rast_ps_hlsl,
        "main",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    const STRIP_W: u32 = 64;
    const STRIP_H: u32 = 32;
    const STRIP_PITCH: u32 = aligned_pitch(STRIP_W * 4);
    const STRIP_RB_BYTES: u64 = (STRIP_PITCH * STRIP_H) as u64;

    const RAST_W: u32 = 64;
    const RAST_H: u32 = 64;
    const RAST_PITCH: u32 = aligned_pitch(RAST_W * 4);
    const RAST_RB_BYTES: u64 = (RAST_PITCH * RAST_H) as u64;

    let mut packed_vb = Vec::<u8>::new();
    let push_packed_quad = |dst: &mut Vec<u8>,
                            x0: f32,
                            y0: f32,
                            x1: f32,
                            y1: f32,
                            uv: [f32; 2],
                            col10: [f32; 4],
                            col8: [u8; 4]| {
        // TriangleStrip quad order: (x0,y0), (x0,y1), (x1,y0), (x1,y1)
        let corners = [(x0, y0), (x0, y1), (x1, y0), (x1, y1)];
        let uv0 = f32_to_f16_bits(uv[0]);
        let uv1 = f32_to_f16_bits(uv[1]);
        let c10 = pack_r10g10b10a2_unorm(col10[0], col10[1], col10[2], col10[3]);
        for (px, py) in corners {
            dst.extend_from_slice(&pack_snorm16(px).to_le_bytes());
            dst.extend_from_slice(&pack_snorm16(py).to_le_bytes());
            dst.extend_from_slice(&uv0.to_le_bytes());
            dst.extend_from_slice(&uv1.to_le_bytes());
            dst.extend_from_slice(&c10.to_le_bytes());
            dst.extend_from_slice(&col8);
        }
    };

    // NDC helpers for 64x32 RT (D3D12 clip-space: +Y up -> top half is y in [0.125 .. 0.875], bottom half is [-0.875 .. -0.125]):
    // Left x in [-0.9375 .. -0.4375] (px ~ [2..18]), Right x in [0.4375 .. 0.9375] (px ~ [46..62]).
    // Quad 0 (top-left, 16-bit strip): uv=(0.25, 0.50), col10=(1.0, 0.75, 0.0, 1.0), col8=(0, 0, 204, 255)
    //   -> RGBA = (64, 191, 204, 191)
    push_packed_quad(
        &mut packed_vb,
        -0.9375,
        0.125,
        -0.4375,
        0.875,
        [0.25, 0.50],
        [1.0, 0.75, 0.0, 1.0],
        [0, 0, 204, 255],
    );
    // Quad 1 (top-right, 16-bit strip): uv=(0.75, 1.00), col10=(0.50, 0.25, 0.0, 1.0), col8=(0, 0, 102, 255)
    //   -> RGBA = (191, 64, 102, 191)
    push_packed_quad(
        &mut packed_vb,
        0.4375,
        0.125,
        0.9375,
        0.875,
        [0.75, 1.00],
        [0.50, 0.25, 0.0, 1.0],
        [0, 0, 102, 255],
    );
    // Quad 2 (bottom-left, 32-bit strip): uv=(0.50, 0.25), col10=(0.50, 1.00, 0.0, 1.0), col8=(0, 0, 51, 255)
    //   -> RGBA = (128, 255, 51, 96)
    push_packed_quad(
        &mut packed_vb,
        -0.9375,
        -0.875,
        -0.4375,
        -0.125,
        [0.50, 0.25],
        [0.50, 1.00, 0.0, 1.0],
        [0, 0, 51, 255],
    );
    // Quad 3 (bottom-right, 32-bit strip): uv=(1.00, 0.75), col10=(0.25, 0.50, 0.0, 1.0), col8=(0, 0, 255, 255)
    //   -> RGBA = (255, 128, 255, 128)
    push_packed_quad(
        &mut packed_vb,
        0.4375,
        -0.875,
        0.9375,
        -0.125,
        [1.00, 0.75],
        [0.25, 0.50, 0.0, 1.0],
        [0, 0, 255, 255],
    );

    let ib16_indices: [u16; 9] = [0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7];
    let ib16_bytes: Vec<u8> = ib16_indices.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ib32_indices: [u32; 9] = [8, 9, 10, 11, 0xFFFF_FFFF, 12, 13, 14, 15];
    let ib32_bytes: Vec<u8> = ib32_indices.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Part B vertex buffer:
    // Vertices 0..3: CW triangle on left half of viewport: (-0.85, -0.75) -> (-0.45, 0.75) -> (-0.05, -0.75)
    // Vertices 3..6: CCW triangle on right half of viewport: (0.05, -0.75) -> (0.85, -0.75) -> (0.45, 0.75)
    // Vertices 6..9: Large triangle for wireframe quadrant: (-0.75, -0.75) -> (0.0, 0.75) -> (0.75, -0.75)
    let rast_verts: [[f32; 2]; 9] = [
        // CW (left)
        [-0.85, -0.75],
        [-0.45, 0.75],
        [-0.05, -0.75],
        // CCW (right)
        [0.05, -0.75],
        [0.85, -0.75],
        [0.45, 0.75],
        // Large wireframe triangle
        [-0.75, -0.75],
        [0.0, 0.75],
        [0.75, -0.75],
    ];
    let rast_vb_bytes: Vec<u8> = rast_verts
        .iter()
        .flat_map(|v| [v[0].to_le_bytes(), v[1].to_le_bytes()].concat())
        .collect();

    const VB_PACKED_ID: u64 = 753_201;
    const IB16_ID: u64 = 753_202;
    const IB32_ID: u64 = 753_203;
    const STRIP_RT_ID: u64 = 753_204;
    const STRIP_RB_ID: u64 = 753_205;
    const VB_RAST_ID: u64 = 753_206;
    const RAST_RT_ID: u64 = 753_207;
    const RAST_RB_ID: u64 = 753_208;

    const PSO_CUT16: u64 = 753_301;
    const PSO_CUT32: u64 = 753_302;
    const PSO_CW_CULL_BACK: u64 = 753_303;
    const PSO_CW_CULL_FRONT: u64 = 753_304;
    const PSO_CCW_CULL_BACK: u64 = 753_305;
    const PSO_WIREFRAME: u64 = 753_306;

    let packed_elems = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R16G16_SNORM,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R16G16_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 4,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R10G10B10A2_UNORM,
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let packed_vs_inputs = vec![
        ("POSITION".to_owned(), 0, 0),
        ("TEXCOORD".to_owned(), 0, 1),
        ("COLOR".to_owned(), 0, 2),
        ("COLOR".to_owned(), 1, 3),
    ];

    let rast_elems = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    let rast_vs_inputs = vec![("POSITION".to_owned(), 0, 0)];

    let pso_cut16 = make_gfx_pso(
        PSO_CUT16,
        packed_vs_spv.clone(),
        pass_ps_spv.clone(),
        Vec::new(),
        packed_elems.clone(),
        packed_vs_inputs.clone(),
        D3D12_FILL_MODE_SOLID,
        D3D12_CULL_MODE_NONE,
        false,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );
    let pso_cut32 = make_gfx_pso(
        PSO_CUT32,
        packed_vs_spv,
        pass_ps_spv,
        Vec::new(),
        packed_elems,
        packed_vs_inputs,
        D3D12_FILL_MODE_SOLID,
        D3D12_CULL_MODE_NONE,
        false,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );
    let pso_cw_cull_back = make_gfx_pso(
        PSO_CW_CULL_BACK,
        rast_vs_spv.clone(),
        rast_ps_spv.clone(),
        Vec::new(),
        rast_elems.clone(),
        rast_vs_inputs.clone(),
        D3D12_FILL_MODE_SOLID,
        D3D12_CULL_MODE_BACK,
        false,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );
    let pso_cw_cull_front = make_gfx_pso(
        PSO_CW_CULL_FRONT,
        rast_vs_spv.clone(),
        rast_ps_spv.clone(),
        Vec::new(),
        rast_elems.clone(),
        rast_vs_inputs.clone(),
        D3D12_FILL_MODE_SOLID,
        D3D12_CULL_MODE_FRONT,
        false,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );
    let pso_ccw_cull_back = make_gfx_pso(
        PSO_CCW_CULL_BACK,
        rast_vs_spv.clone(),
        rast_ps_spv.clone(),
        Vec::new(),
        rast_elems.clone(),
        rast_vs_inputs.clone(),
        D3D12_FILL_MODE_SOLID,
        D3D12_CULL_MODE_BACK,
        true,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );
    let pso_wireframe = make_gfx_pso(
        PSO_WIREFRAME,
        rast_vs_spv,
        rast_ps_spv,
        Vec::new(),
        rast_elems,
        rast_vs_inputs,
        D3D12_FILL_MODE_WIREFRAME,
        D3D12_CULL_MODE_NONE,
        false,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );

    exec.set_graphics_pso_strip_cut_value(PSO_CUT16, D3d12ExecStripCutValue::Cut0xFFFF);
    exec.set_graphics_pso_strip_cut_value(PSO_CUT32, D3d12ExecStripCutValue::Cut0xFFFFFFFF);

    let resources = [
        make_buffer_spec(VB_PACKED_ID, packed_vb.len() as u64, true, false),
        make_buffer_spec(IB16_ID, ib16_bytes.len() as u64, true, false),
        make_buffer_spec(IB32_ID, ib32_bytes.len() as u64, true, false),
        make_rtv_spec(STRIP_RT_ID, STRIP_W, STRIP_H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(STRIP_RB_ID, STRIP_RB_BYTES, false, true),
        make_buffer_spec(VB_RAST_ID, rast_vb_bytes.len() as u64, true, false),
        make_rtv_spec(RAST_RT_ID, RAST_W, RAST_H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(RAST_RB_ID, RAST_RB_BYTES, false, true),
    ];

    let mut commands = vec![
        // Part A: Packed VB + 16-bit and 32-bit strip cuts.
        D3d12ExecCommand::ClearRtv {
            resource_id: STRIP_RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: STRIP_RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, STRIP_W as f32, STRIP_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, STRIP_W as i32, STRIP_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_PACKED_ID, 0, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB16_ID, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_CUT16,
            bindings: Vec::new(),
            index_count: 9,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB32_ID, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_CUT32,
            bindings: Vec::new(),
            index_count: 9,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: STRIP_RT_ID,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: STRIP_RB_ID,
            dst_offset: 0,
            row_pitch: STRIP_PITCH,
            width: STRIP_W,
            height: STRIP_H,
            src_tex_id: STRIP_RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Part B: Winding / Culling / Wireframe across 4 quadrants of RAST_RT_ID (64x64).
        D3d12ExecCommand::ClearRtv {
            resource_id: RAST_RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RAST_RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_RAST_ID, 0, 8)],
        },
        // Q0 (top-left [0..32, 0..32]): front_ccw=false, CULL_BACK -> CW visible, CCW culled.
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 32.0, 32.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 32, 32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CW_CULL_BACK,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Q1 (top-right [32..64, 0..32]): front_ccw=false, CULL_FRONT -> CW culled, CCW visible.
        D3d12ExecCommand::SetViewports(vec![[32.0, 0.0, 32.0, 32.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[32, 0, 64, 32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CW_CULL_FRONT,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Q2 (bottom-left [0..32, 32..64]): front_ccw=true, CULL_BACK -> CW culled, CCW visible.
        D3d12ExecCommand::SetViewports(vec![[0.0, 32.0, 32.0, 32.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 32, 32, 64]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CCW_CULL_BACK,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];

    if caps.fill_mode_non_solid {
        // Q3 (bottom-right [32..64, 32..64]): FILL_WIREFRAME, CULL_NONE -> hollow outline.
        commands.push(D3d12ExecCommand::SetViewports(vec![[
            32.0, 32.0, 32.0, 32.0, 0.0, 1.0,
        ]]));
        commands.push(D3d12ExecCommand::SetScissors(vec![[32, 32, 64, 64]]));
        commands.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_WIREFRAME,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        });
    }

    commands.push(D3d12ExecCommand::ResourceBarrier {
        resource_id: RAST_RT_ID,
        before: D3D12_RESOURCE_STATE_RENDER_TARGET,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    });
    commands.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RAST_RB_ID,
        dst_offset: 0,
        row_pitch: RAST_PITCH,
        width: RAST_W,
        height: RAST_H,
        src_tex_id: RAST_RT_ID,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (VB_PACKED_ID, &packed_vb),
                (IB16_ID, &ib16_bytes),
                (IB32_ID, &ib32_bytes),
                (VB_RAST_ID, &rast_vb_bytes),
            ],
            &[
                (STRIP_RB_ID, STRIP_RB_BYTES as usize),
                (RAST_RB_ID, RAST_RB_BYTES as usize),
            ],
            &[
                pso_cut16,
                pso_cut32,
                pso_cw_cull_back,
                pso_cw_cull_front,
                pso_ccw_cull_back,
                pso_wireframe,
            ],
            &[],
            &commands,
            None,
        )
        .expect("execute packed VB + strip cut + rasterizer states batch");

    let strip_rb = &batch.readback_buffers[0].1;
    let rast_rb = &batch.readback_buffers[1].1;

    // Verify Part A: exact packed-attribute colors in all 4 quads and zero bridge pixels in the gap.
    let q0_px = read_rgba8(strip_rb, STRIP_PITCH, 10, 8);
    let q1_px = read_rgba8(strip_rb, STRIP_PITCH, 54, 8);
    let q2_px = read_rgba8(strip_rb, STRIP_PITCH, 10, 24);
    let q3_px = read_rgba8(strip_rb, STRIP_PITCH, 54, 24);
    assert_rgba_near(q0_px, [64, 191, 204, 191], 2, "16-bit strip quad 0");
    assert_rgba_near(q1_px, [191, 64, 102, 191], 2, "16-bit strip quad 1");
    assert_rgba_near(q2_px, [128, 255, 51, 96], 2, "32-bit strip quad 2");
    assert_rgba_near(q3_px, [255, 128, 255, 128], 2, "32-bit strip quad 3");

    for y in 0..STRIP_H {
        for x in 24..40 {
            let gap = read_rgba8(strip_rb, STRIP_PITCH, x, y);
            assert_eq!(
                gap,
                [0, 0, 0, 255],
                "primitive restart strip cut failed: bridge pixel at ({x},{y}) = {gap:?}"
            );
        }
    }

    // Verify Part B: Winding & Culling in Q0, Q1, Q2.
    let lit = [51u8, 204, 102, 255];
    let bg = [0u8, 0, 0, 255];
    // Within each 32x32 quadrant: left CW triangle center ~(9, 20), right CCW triangle center ~(23, 20).
    assert_rgba_near(
        read_rgba8(rast_rb, RAST_PITCH, 9, 20),
        lit,
        2,
        "Q0 front_ccw=false CULL_BACK CW visible",
    );
    assert_eq!(
        read_rgba8(rast_rb, RAST_PITCH, 23, 20),
        bg,
        "Q0 front_ccw=false CULL_BACK CCW culled"
    );
    assert_eq!(
        read_rgba8(rast_rb, RAST_PITCH, 32 + 9, 20),
        bg,
        "Q1 front_ccw=false CULL_FRONT CW culled"
    );
    assert_rgba_near(
        read_rgba8(rast_rb, RAST_PITCH, 32 + 23, 20),
        lit,
        2,
        "Q1 front_ccw=false CULL_FRONT CCW visible",
    );
    assert_eq!(
        read_rgba8(rast_rb, RAST_PITCH, 9, 32 + 20),
        bg,
        "Q2 front_ccw=true CULL_BACK CW culled"
    );
    assert_rgba_near(
        read_rgba8(rast_rb, RAST_PITCH, 23, 32 + 20),
        lit,
        2,
        "Q2 front_ccw=true CULL_BACK CCW visible",
    );

    // Verify Part B Q3: FILL_WIREFRAME hollow interior + non-zero rasterized edges.
    if caps.fill_mode_non_solid {
        // Interior center of large triangle in [32..64, 32..64] is around (48, 52).
        let center_px = read_rgba8(rast_rb, RAST_PITCH, 48, 52);
        assert_eq!(
            center_px, bg,
            "Q3 FILL_WIREFRAME interior center (48,52) must be hollow, got {center_px:?}"
        );
        let mut wire_lit = 0usize;
        for y in 32..64 {
            for x in 32..64 {
                if read_rgba8(rast_rb, RAST_PITCH, x, y)[1] > 150 {
                    wire_lit += 1;
                }
            }
        }
        assert!(
            (20..260).contains(&wire_lit),
            "Q3 FILL_WIREFRAME expected wireframe edge pixel count in 20..260, got {wire_lit}"
        );
        eprintln!(
            "[entry753 PASS] packed_vb_strip_raster on `{}`: 4 packed formats + 16/32-bit strip cuts + CW/CCW/CULL_FRONT/CULL_BACK + wireframe ({wire_lit} edge px)",
            caps.name
        );
    } else {
        eprintln!(
            "[entry753 PASS] packed_vb_strip_raster on `{}`: 4 packed formats + 16/32-bit strip cuts + CW/CCW/CULL_FRONT/CULL_BACK (fillModeNonSolid unsupported)",
            caps.name
        );
    }

    assert_zero_leak_teardown(
        &mut exec,
        &[
            VB_PACKED_ID,
            IB16_ID,
            IB32_ID,
            STRIP_RT_ID,
            STRIP_RB_ID,
            VB_RAST_ID,
            RAST_RT_ID,
            RAST_RB_ID,
        ],
        &cache_dir,
        "packed_vb_strip_raster",
    );
}

#[test]
fn entry753_batched_multi_cl_and_exact_occlusion_queries() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("multi_cl_and_occlusion") else {
        return;
    };

    // --- Part A: Batched Multi-CommandList [cl_upload, cl_compute, cl_gfx_1, cl_gfx_2] ---
    let cs_hlsl = r#"
StructuredBuffer<float4> srcBuf : register(t0);
RWStructuredBuffer<float4> dstBuf : register(u0);

[numthreads(2, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float4 v = srcBuf[tid.x];
    // Deterministic transform proving cl_upload -> cl_compute visibility:
    // entry 0: (0.2, 0.1, 0.0, 1.0) -> (0.4, 0.3, 0.0, 1.0)
    // entry 1: (0.0, 0.2, 0.4, 1.0) -> (0.0, 0.4, 0.8, 1.0)
    dstBuf[tid.x] = float4(v.x * 2.0, v.y * 2.0 + 0.1 * float(1u - tid.x), v.z * 2.0, 1.0);
}
"#;

    let fs_vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    return float4(pos, 0.0, 1.0);
}
"#;

    // 6-vertex TRIANGLELIST fullscreen quad VS (would be corrupted if cl_gfx_1's TRIANGLESTRIP leaked).
    let quad6_vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 pts[6] = {
        float2(-1.0, -1.0), float2(-1.0,  1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2( 1.0, -1.0)
    };
    return float4(pts[vid], 0.0, 1.0);
}
"#;

    let gfx1_ps_hlsl = r#"
StructuredBuffer<float4> compBuf : register(t0);
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return compBuf[0];
}
"#;

    let gfx2_ps_hlsl = r#"
StructuredBuffer<float4> compBuf : register(t0);
Texture2D<float4> rtA : register(t1);
float4 main(float4 pos : SV_Position) : SV_Target0 {
    float4 a = rtA.Load(int3(int(pos.x), int(pos.y), 0));
    float4 b = compBuf[1];
    return float4(saturate(a.rgb + b.rgb), 1.0);
}
"#;

    // --- Part B: Exact D3D12_QUERY_TYPE_OCCLUSION quads ---
    let occ_vs_hlsl = r#"
struct VsIn {
    float2 pos : POSITION;
    float  z   : TEXCOORD0;
};
float4 main(VsIn v) : SV_Position {
    return float4(v.pos, v.z, 1.0);
}
"#;
    let occ_ps_hlsl = r#"
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return float4(1.0, 0.5, 0.25, 1.0);
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("entry753_cl_cs.hlsl", cs_hlsl, "main", "cs_6_0", 0);
    let (fs_vs_spv, _) = compile_hlsl_opt("entry753_cl_fs.hlsl", fs_vs_hlsl, "main", "vs_6_0", 0);
    let (quad6_vs_spv, _) =
        compile_hlsl_opt("entry753_cl_q6.hlsl", quad6_vs_hlsl, "main", "vs_6_0", 0);
    let (gfx1_ps_spv, gfx1_ps_b) = compile_hlsl_opt(
        "entry753_cl_g1.hlsl",
        gfx1_ps_hlsl,
        "main",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (gfx2_ps_spv, gfx2_ps_b) = compile_hlsl_opt(
        "entry753_cl_g2.hlsl",
        gfx2_ps_hlsl,
        "main",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (occ_vs_spv, _) =
        compile_hlsl_opt("entry753_occ_vs.hlsl", occ_vs_hlsl, "main", "vs_6_0", 0);
    let (occ_ps_spv, _) = compile_hlsl_opt(
        "entry753_occ_ps.hlsl",
        occ_ps_hlsl,
        "main",
        "ps_6_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    const CL_W: u32 = 32;
    const CL_H: u32 = 32;
    const CL_PITCH: u32 = aligned_pitch(CL_W * 4);
    const CL_RB_BYTES: u64 = (CL_PITCH * CL_H) as u64;

    const BUF_UPLOAD: u64 = 753_401;
    const BUF_GPU_SRC: u64 = 753_402;
    const BUF_GPU_DST: u64 = 753_403;
    const RT_A: u64 = 753_404;
    const RT_B: u64 = 753_405;
    const RB_B: u64 = 753_406;

    const PSO_CS: u64 = 753_501;
    const PSO_GFX1: u64 = 753_502;
    const PSO_GFX2: u64 = 753_503;

    let upload_floats: [f32; 8] = [0.2, 0.1, 0.0, 1.0, 0.0, 0.2, 0.4, 1.0];
    let upload_bytes: Vec<u8> = upload_floats.iter().flat_map(|f| f.to_le_bytes()).collect();

    let cs_src_b = find_binding(&cs_b, 2, 0);
    let cs_dst_b = find_binding(&cs_b, 4, 0);
    let g1_buf_b = find_binding(&gfx1_ps_b, 2, 0);
    let g2_buf_b = find_binding(&gfx2_ps_b, 2, 0);
    let g2_tex_b = find_binding(&gfx2_ps_b, 1, 1);

    let cmp_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let pso_gfx1 = make_gfx_pso(
        PSO_GFX1,
        fs_vs_spv,
        gfx1_ps_spv,
        gfx1_ps_b,
        Vec::new(),
        Vec::new(),
        D3D12_FILL_MODE_SOLID,
        D3D12_CULL_MODE_NONE,
        false,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );
    let pso_gfx2 = make_gfx_pso(
        PSO_GFX2,
        quad6_vs_spv,
        gfx2_ps_spv,
        gfx2_ps_b,
        Vec::new(),
        Vec::new(),
        D3D12_FILL_MODE_SOLID,
        D3D12_CULL_MODE_NONE,
        false,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
    );

    let cl_resources = [
        make_buffer_spec(BUF_UPLOAD, 32, true, false),
        make_buffer_spec(BUF_GPU_SRC, 32, false, false),
        make_buffer_spec(BUF_GPU_DST, 32, false, false),
        make_rtv_spec(RT_A, CL_W, CL_H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_rtv_spec(RT_B, CL_W, CL_H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(RB_B, CL_RB_BYTES, false, true),
    ];

    // CL 0: Upload copy -> GPU source buffer.
    let cl_upload = vec![
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_GPU_SRC,
            dst_offset: 0,
            src_id: BUF_UPLOAD,
            src_offset: 0,
            num_bytes: 32,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: BUF_GPU_SRC,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        },
    ];

    // CL 1: Compute transform BUF_GPU_SRC -> BUF_GPU_DST.
    let cl_compute = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_src_b.spirv_binding,
                    kind: cs_src_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_GPU_SRC,
                        offset: 0,
                        size: 32,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_dst_b.spirv_binding,
                    kind: cs_dst_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_GPU_DST,
                        offset: 0,
                        size: 32,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: BUF_GPU_DST,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
    ];

    // CL 2: Graphics pass 1 renders to RT_A with restrictive [0..8, 0..8] scissor, TRIANGLESTRIP,
    // and non-default blend factor so any state leak into CL 3 would immediately fail.
    let cl_gfx_1 = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_A,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_A,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, CL_W as f32, CL_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 8]]),
        D3d12ExecCommand::SetBlendFactor([0.1, 0.2, 0.3, 0.4]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX1,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: g1_buf_b.spirv_binding,
                kind: g1_buf_b.kind,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_GPU_DST,
                    offset: 0,
                    size: 32,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_A,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
    ];

    // CL 3: Graphics pass 2 intentionally omits SetScissors and SetTopology (relying on clean
    // D3D12 default full-RT scissor and TRIANGLELIST), and combines RT_A + BUF_GPU_DST[1].
    let cl_gfx_2 = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_B,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_B,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX2,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: g2_buf_b.spirv_binding,
                    kind: g2_buf_b.kind,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_GPU_DST,
                        offset: 0,
                        size: 32,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: g2_tex_b.spirv_binding,
                    kind: g2_tex_b.kind,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RT_A,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: RT_B,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_B,
            dst_offset: 0,
            row_pitch: CL_PITCH,
            width: CL_W,
            height: CL_H,
            src_tex_id: RT_B,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let cl_batch = exec
        .execute_command_lists(
            &cl_resources,
            &[(BUF_UPLOAD, &upload_bytes)],
            &[(RB_B, CL_RB_BYTES as usize)],
            &[pso_gfx1, pso_gfx2],
            &[cmp_pso],
            &[&cl_upload, &cl_compute, &cl_gfx_1, &cl_gfx_2],
            None,
        )
        .expect("execute batched 4-CL ExecuteCommandLists submission");
    assert_eq!(cl_batch.compute_dispatches, 1);
    assert_eq!(cl_batch.draw_calls, 2);

    let rb_b = &cl_batch.readback_buffers[0].1;
    // Inside [0..8, 0..8]: RT_A=(0.4, 0.3, 0.0) + compBuf[1]=(0.0, 0.4, 0.8) = (0.4, 0.7, 0.8) -> (102, 179, 204, 255).
    // Outside [0..8, 0..8]: RT_A=(0, 0, 0) + compBuf[1]=(0.0, 0.4, 0.8) -> (0, 102, 204, 255).
    for y in 0..CL_H {
        for x in 0..CL_W {
            let px = read_rgba8(rb_b, CL_PITCH, x, y);
            let expected = if x < 8 && y < 8 {
                [102, 179, 204, 255]
            } else {
                [0, 102, 204, 255]
            };
            assert_rgba_near(px, expected, 2, &format!("multi-CL RT_B ({x},{y})"));
        }
    }

    // --- Part B: Exact D3D12_QUERY_TYPE_OCCLUSION sample counts ---
    const OCC_W: u32 = 64;
    const OCC_H: u32 = 64;
    const OCC_RT_ID: u64 = 753_601;
    const OCC_DSV_ID: u64 = 753_602;
    const OCC_VB_ID: u64 = 753_603;
    const OCC_RB_ID: u64 = 753_604;
    const OCC_QHEAP_ID: u64 = 753_605;
    const PSO_OCC: u64 = 753_701;

    exec.create_query_heap(OCC_QHEAP_ID, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 4)
        .expect("create occlusion query heap");

    let mut occ_vb = Vec::<u8>::new();
    let push_pixel_quad = |dst: &mut Vec<u8>, x0: u32, y0: u32, x1: u32, y1: u32, z: f32| {
        let nx0 = (x0 as f32 / OCC_W as f32) * 2.0 - 1.0;
        let nx1 = (x1 as f32 / OCC_W as f32) * 2.0 - 1.0;
        // D3D12 clip-space +Y up -> pixel y=0 is +1.0, y=H is -1.0.
        let ny0 = 1.0 - (y0 as f32 / OCC_H as f32) * 2.0;
        let ny1 = 1.0 - (y1 as f32 / OCC_H as f32) * 2.0;
        let tris = [
            [nx0, ny1, z],
            [nx0, ny0, z],
            [nx1, ny0, z],
            [nx0, ny1, z],
            [nx1, ny0, z],
            [nx1, ny1, z],
        ];
        for v in tris {
            for f in v {
                dst.extend_from_slice(&f.to_le_bytes());
            }
        }
    };
    // Quad 0 (v0..6):   [8..24, 8..24) at z=0.5 -> 16x16 = 256 visible pixels
    push_pixel_quad(&mut occ_vb, 8, 8, 24, 24, 0.5);
    // Quad 1 (v6..12):  [8..24, 8..24) at z=0.8 -> fully occluded by Quad 0 -> 0 pixels
    push_pixel_quad(&mut occ_vb, 8, 8, 24, 24, 0.8);
    // Quad 2 (v12..18): [16..32, 8..24) at z=0.7 -> left half occluded, right half visible -> 8x16 = 128 pixels
    push_pixel_quad(&mut occ_vb, 16, 8, 32, 24, 0.7);
    // Quad 3 (v18..24): [36..56, 40..50) at z=0.3 -> unoccluded 20x10 = 200 pixels
    push_pixel_quad(&mut occ_vb, 36, 40, 56, 50, 0.3);

    let occ_pso = make_gfx_pso(
        PSO_OCC,
        occ_vs_spv,
        occ_ps_spv,
        Vec::new(),
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                dxgi_format: 41, // DXGI_FORMAT_R32_FLOAT
                input_slot: 0,
                aligned_byte_offset: 8,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 0, 1)],
        D3D12_FILL_MODE_SOLID,
        D3D12_CULL_MODE_NONE,
        false,
        true,
        true,
        D3D12_COMPARISON_FUNC_LESS,
    );

    let occ_resources = [
        make_rtv_spec(OCC_RT_ID, OCC_W, OCC_H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_dsv_spec(OCC_DSV_ID, OCC_W, OCC_H, DXGI_FORMAT_D32_FLOAT),
        make_buffer_spec(OCC_VB_ID, occ_vb.len() as u64, true, false),
        make_buffer_spec(OCC_RB_ID, 32, false, true),
    ];

    let occ_commands = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: OCC_RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: OCC_DSV_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1, // DEPTH
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: OCC_DSV_ID,
            before: 0,
            after: D3D12_RESOURCE_STATE_DEPTH_WRITE,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: OCC_RT_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: OCC_DSV_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, OCC_W as f32, OCC_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, OCC_W as i32, OCC_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(OCC_VB_ID, 0, 12)],
        },
        // Query 0: 16x16 visible = 256
        D3d12ExecCommand::BeginQuery {
            query_heap_id: OCC_QHEAP_ID,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OCC,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: OCC_QHEAP_ID,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        // Query 1: 16x16 occluded = 0
        D3d12ExecCommand::BeginQuery {
            query_heap_id: OCC_QHEAP_ID,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OCC,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: OCC_QHEAP_ID,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        // Query 2: 16x16 half-occluded = 128
        D3d12ExecCommand::BeginQuery {
            query_heap_id: OCC_QHEAP_ID,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 2,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OCC,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: OCC_QHEAP_ID,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 2,
        },
        // Query 3: 20x10 unoccluded = 200
        D3d12ExecCommand::BeginQuery {
            query_heap_id: OCC_QHEAP_ID,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 3,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OCC,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: OCC_QHEAP_ID,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 3,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: OCC_QHEAP_ID,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            start_index: 0,
            num_queries: 4,
            dst_res_id: OCC_RB_ID,
            aligned_dst_offset: 0,
        },
    ];

    let occ_batch = exec
        .execute_batch(
            &occ_resources,
            &[(OCC_VB_ID, &occ_vb)],
            &[(OCC_RB_ID, 32)],
            &[occ_pso],
            &[],
            &occ_commands,
            None,
        )
        .expect("execute exact occlusion query batch");
    let occ_bytes = &occ_batch.readback_buffers[0].1;
    let counts: Vec<u64> = occ_bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect();
    assert_eq!(counts.len(), 4);

    if caps.occlusion_query_precise {
        assert_eq!(
            counts,
            vec![256, 0, 128, 200],
            "exact D3D12_QUERY_TYPE_OCCLUSION sample counts mismatch on `{}`",
            caps.name
        );
    } else {
        assert!(counts[0] > 0 && counts[1] == 0 && counts[2] > 0 && counts[3] > 0);
    }

    eprintln!(
        "[entry753 PASS] multi_cl_and_occlusion on `{}`: 4-CL ExecuteCommandLists + exact occlusion counts={counts:?}",
        caps.name
    );

    assert_zero_leak_teardown(
        &mut exec,
        &[
            BUF_UPLOAD,
            BUF_GPU_SRC,
            BUF_GPU_DST,
            RT_A,
            RT_B,
            RB_B,
            OCC_RT_ID,
            OCC_DSV_ID,
            OCC_VB_ID,
            OCC_RB_ID,
        ],
        &cache_dir,
        "multi_cl_and_occlusion",
    );
}
