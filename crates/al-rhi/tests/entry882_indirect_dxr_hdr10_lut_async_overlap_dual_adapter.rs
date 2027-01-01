//! Entry #882: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Indirect DXR Multi-Hitgroup SBT (`AnyHit`/`ClosestHit`/`Miss`) + 2-Geometry BLAS +
//!    2-Instance TLAS + Primary & Shadow Rays
//!    (`entry882_indirect_dxr_multi_hitgroup_anyhit_shadow_dual_adapter`):**
//!    - A `cs_5_0` compute shader writes `VkTraceRaysIndirectCommandKHR { 8, 8, 1 }` into a
//!      device-local buffer.
//!    - Builds a 2-geometry BLAS (Geometry 0 non-opaque, Geometry 1 opaque) and a 2-instance
//!      TLAS with distinct `instanceCustomIndex` (`10`, `20`) and
//!      `instanceShaderBindingTableRecordOffset` (`0`, `2`).
//!    - Packs a 4-hitgroup + 2-miss SBT (`HG0` with checkerboard `AnyHitCutout` + `ClosestHit0`,
//!      `HG1..HG3` with distinct `ClosestHit` tags, `PrimaryMiss`, and `ShadowMiss`).
//!    - Executes `DispatchRaysIndirect` from the device-local indirect args buffer, tracing an
//!      `8x8` primary ray grid plus secondary angled shadow rays (`Opaque | TerminateOnFirstHit
//!      | SkipClosestHit`), verifying exact `64/64` pixel parity against a CPU analytical
//!      raytracer + zero-leak teardown.
//!
//! 2. **`R10G10B10A2_UNORM` 10-Bit Render Target + `Texture1D` 256-Entry LUT Color Grading
//!    (`entry882_hdr10_r10g10b10a2_rtv_and_texture1d_lut_color_grading_dual_adapter`):**
//!    - Renders a smooth 10-bit RGB gradient (spanning >8-bit granularity) and all four 2-bit
//!      alpha bands (`0, 1, 2, 3`) into a `64x64` `DXGI_FORMAT_R10G10B10A2_UNORM` RTV.
//!    - Reads back the raw bit-packed 32-bit words (`r10 | g10<<10 | b10<<20 | a2<<30`) and
//!      verifies exact 10-bit RGB (`<= 1` 10-bit LSB) and exact 2-bit alpha packing across all
//!      `4096/4096` pixels.
//!    - Feeds the `R10G10B10A2_UNORM` SRV through a `256`-entry `Texture1D` color-grading LUT
//!      (non-linear S-curve + warm/cool channel curves) into `R8G8B8A8_UNORM`, verifying exact
//!      `4096/4096` graded output parity (`<= 1 LSB`) + zero-leak teardown.
//!
//! 3. **Half-Float Vertex Input (`R16G16_FLOAT` Positions + `R16G16B16A16_SNORM` Normals/Colors)
//!    and `R16G16B16A16_FLOAT` UAV Compute Sharpening Filter
//!    (`entry882_fp16_snorm16_vb_and_fp16_uav_sharpen_dual_adapter`):**
//!    - Packs vertex positions in IEEE-754 binary16 (`DXGI_FORMAT_R16G16_FLOAT`) and signed
//!      attributes in normalized `i16` (`DXGI_FORMAT_R16G16B16A16_SNORM`, exercising both
//!      negative and positive channels).
//!    - Renders 4 distinct signed-color quadrants into a `64x64` `R16G16B16A16_FLOAT` RTV, runs
//!      a 5-tap Laplacian sharpening compute shader (`2*c - 0.25*(l+r+u+d)`) into an
//!      `RWTexture2D<float4>` (`R16G16B16A16_FLOAT`), and verifies exact `4096/4096` pre-filter
//!      and post-filter parity (including signed HDR overshoot `|v| > 1.0`) + zero-leak teardown.
//!
//! 4. **4-Frame Overlapping Async Compute + Direct Graphics Timeline Pipeline Stress
//!    (`entry882_async_compute_direct_4frame_overlap_timeline_stress_dual_adapter`):**
//!    - Overlaps 4 frames across `D3d12ExecQueueKind::Compute` and `D3d12ExecQueueKind::Direct`
//!      so `Compute` generates frame `N+1`'s `R16G16B16A16_FLOAT` height/color field while
//!      `Direct` hill-shades and renders frame `N`, synchronized exclusively via monotonic
//!      cross-queue `VK_KHR_timeline_semaphore` fence values (`sync_wait: false` until final
//!      completion).
//!    - Verifies `4/4` unique frames (`16384/16384` total pixels, `<= 1 LSB`) with zero race
//!      conditions and zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage,
    D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12VkExecutor, SbtAlignment, SbtRecord, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R16G16B16A16_SNORM: u32 = 13;
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_RESOURCE_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_SRV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: u32 = 0;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_RT_ALL_BITS: u32 = 0x0000_3F00;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    ray_tracing_pipeline: bool,
    trace_rays_indirect: bool,
    rt_shader_group_handle_size: u32,
    rt_shader_group_handle_alignment: u32,
    rt_shader_group_base_alignment: u32,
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
    let dir = std::env::temp_dir().join(format!("al_entry882_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry882 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let trace_rays_indirect = vk_dev.supports_trace_rays_indirect();
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        ray_tracing_pipeline: info.capabilities.ray_tracing_pipeline,
        trace_rays_indirect,
        rt_shader_group_handle_size: info.rt_shader_group_handle_size,
        rt_shader_group_handle_alignment: info.rt_shader_group_handle_alignment,
        rt_shader_group_base_alignment: info.rt_shader_group_base_alignment,
    };
    eprintln!(
        "[entry882] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} rt_pipeline={} rt_indirect={}",
        caps.device_name,
        caps.vendor_id,
        caps.device_id,
        caps.ray_tracing_pipeline,
        caps.trace_rays_indirect,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry882 skip] {label}: executor init failed ({e:?})");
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

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        for &b in *list {
            if !out.iter().any(|e: &D3d12ExecShaderBindingSpec| {
                e.spirv_binding == b.spirv_binding && e.kind == b.kind
            }) {
                out.push(b);
            }
        }
    }
    out
}

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kinds: &[u32],
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| kinds.contains(&b.kind) && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kinds={kinds:?} reg={register} in {bindings:?}"))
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

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    }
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
            size_bytes: size_bytes.max(256),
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

fn make_tex1d_spec(id: u64, width: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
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
    ps_spirv: Option<Vec<u32>>,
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
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv,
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
        depth_func: D3D12_COMPARISON_FUNC_LESS,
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

fn read_rgba8(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn push_fullscreen_pos3_quad(out: &mut Vec<u8>) {
    let verts = [
        [-1.0f32, 1.0, 0.5],
        [1.0, 1.0, 0.5],
        [-1.0, -1.0, 0.5],
        [1.0, 1.0, 0.5],
        [1.0, -1.0, 0.5],
        [-1.0, -1.0, 0.5],
    ];
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
}

fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 1 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        return sign | ((m >> shift) as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = 127 - 14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (frac << 13))
}

fn f32_to_snorm16(v: f32) -> i16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

fn snorm16_to_f32(s: i16) -> f32 {
    (f32::from(s) / 32767.0).clamp(-1.0, 1.0)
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

    let (mat_res, mat_heaps) = exec.materialized_ids();
    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry882 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        mat_res.len(),
        mat_heaps.len(),
    );
    assert!(
        mat_res.is_empty(),
        "{label}: materialized resources leaked: {mat_res:?}"
    );
    assert!(
        mat_heaps.is_empty(),
        "{label}: materialized heaps leaked: {mat_heaps:?}"
    );
    assert_eq!(
        ring.active_slab_count, 0,
        "{label}: active ring slabs leaked"
    );
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident ring slab bytes leaked"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys leaked"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires leaked"
    );
    assert_eq!(tracked, 0, "{label}: tracked allocated bytes leaked");
    assert_eq!(recycled, (0, 0), "{label}: recycled ring slabs leaked");
}

// ============================================================================
// Test 1: Indirect DXR Multi-Hitgroup SBT (AnyHit/ClosestHit/Miss) +
//         2-Geometry BLAS + 2-Instance TLAS + Primary & Shadow Rays
// ============================================================================

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_4: u32 = 0x0001_0400;

const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_MUL: u16 = 132;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_AND: u16 = 199;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TYPE_ACCEL_STRUCT_KHR: u16 = 5341;

const CAP_SHADER: u32 = 1;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_RAY_GEN_KHR: u32 = 5313;
const EXEC_ANY_HIT_KHR: u32 = 5315;
const EXEC_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MISS_KHR: u32 = 5317;
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const BUILTIN_LAUNCH_ID_KHR: u32 = 5319;
const BUILTIN_LAUNCH_SIZE_KHR: u32 = 5320;
const BUILTIN_INSTANCE_CUSTOM_INDEX_KHR: u32 = 5327;

struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![SPV_MAGIC, SPV_VERSION_1_4, 0, 0, 0],
            next_id: 1,
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(&mut self, opcode: u16, operands: &[u32]) {
        let word_count = (operands.len() as u32) + 1;
        self.words.push((word_count << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn emit_extension(&mut self, name: &str) {
        let ops = Self::encode_str(name);
        self.emit(OP_EXTENSION, &ops);
    }

    fn emit_entry_point(&mut self, exec_model: u32, func_id: u32, name: &str, interface: &[u32]) {
        let mut ops = Vec::with_capacity(2 + name.len() / 4 + 2 + interface.len());
        ops.push(exec_model);
        ops.push(func_id);
        ops.extend(Self::encode_str(name));
        ops.extend_from_slice(interface);
        self.emit(OP_ENTRY_POINT, &ops);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Primary + shadow RayGen shader:
/// - Primary ray: origin `(x + 0.5, y + 0.5, 0.0)`, dir `(0, 0, 1)`, `sbtStride = 1`, `miss = 0`.
/// - If primary hit (`(res & 1) != 0`), traces angled shadow ray from `(ox, oy, hit_z)` along
///   `(0.4472136, 0.0, -0.8944272)` with `flags = Opaque | TerminateOnFirstHit | SkipClosestHit`
///   (`13`) and `miss = 1` (`ShadowMiss` sets payload to `1`, occlusion leaves it `0`).
/// - Writes `primary_res | (shadow_lit << 16)` into `out_buf[y * width + x]`.
fn build_primary_shadow_raygen_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_launch_id = b.alloc_id();
    let var_launch_size = b.alloc_id();
    let var_payload = b.alloc_id();
    let var_tlas = b.alloc_id();
    let var_out_buf = b.alloc_id();

    b.emit_entry_point(
        EXEC_RAY_GEN_KHR,
        main_fn,
        "main",
        &[
            var_launch_id,
            var_launch_size,
            var_payload,
            var_tlas,
            var_out_buf,
        ],
    );

    let ty_void = b.alloc_id();
    let ty_bool = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    let ty_uvec3 = b.alloc_id();
    let ty_vec3 = b.alloc_id();
    let ty_as = b.alloc_id();
    let ty_rta_u32 = b.alloc_id();
    let ty_ssbo = b.alloc_id();

    let ptr_in_uvec3 = b.alloc_id();
    let ptr_payload = b.alloc_id();
    let ptr_uc_as = b.alloc_id();
    let ptr_ssbo = b.alloc_id();
    let ptr_ssbo_u32 = b.alloc_id();

    b.emit(
        OP_DECORATE,
        &[var_launch_id, DEC_BUILTIN, BUILTIN_LAUNCH_ID_KHR],
    );
    b.emit(
        OP_DECORATE,
        &[var_launch_size, DEC_BUILTIN, BUILTIN_LAUNCH_SIZE_KHR],
    );
    b.emit(OP_DECORATE, &[var_payload, DEC_LOCATION, 0]);
    b.emit(OP_DECORATE, &[var_tlas, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[var_tlas, DEC_BINDING, 0]);
    b.emit(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    b.emit(OP_DECORATE, &[ty_ssbo, DEC_BLOCK]);
    b.emit(OP_MEMBER_DECORATE, &[ty_ssbo, 0, DEC_OFFSET, 0]);
    b.emit(OP_DECORATE, &[var_out_buf, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[var_out_buf, DEC_BINDING, 1]);

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_BOOL, &[ty_bool]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[ty_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    b.emit(OP_TYPE_VECTOR, &[ty_vec3, ty_f32, 3]);
    b.emit(OP_TYPE_ACCEL_STRUCT_KHR, &[ty_as]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    b.emit(OP_TYPE_STRUCT, &[ty_ssbo, ty_rta_u32]);
    b.emit(OP_TYPE_POINTER, &[ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    b.emit(OP_TYPE_POINTER, &[ptr_payload, SC_RAY_PAYLOAD_KHR, ty_u32]);
    b.emit(OP_TYPE_POINTER, &[ptr_uc_as, SC_UNIFORM_CONSTANT, ty_as]);
    b.emit(OP_TYPE_POINTER, &[ptr_ssbo, SC_STORAGE_BUFFER, ty_ssbo]);
    b.emit(OP_TYPE_POINTER, &[ptr_ssbo_u32, SC_STORAGE_BUFFER, ty_u32]);

    let c_u0 = b.alloc_id();
    let c_u1 = b.alloc_id();
    let c_u8 = b.alloc_id();
    let c_u10 = b.alloc_id();
    let c_u13 = b.alloc_id();
    let c_u16 = b.alloc_id();
    let c_u_ff = b.alloc_id();
    let c_u_sentinel = b.alloc_id();
    let c_f0 = b.alloc_id();
    let c_f05 = b.alloc_id();
    let c_f001 = b.alloc_id();
    let c_f1 = b.alloc_id();
    let c_f19 = b.alloc_id();
    let c_f39 = b.alloc_id();
    let c_f10 = b.alloc_id();
    let c_f_sx = b.alloc_id();
    let c_f_sz = b.alloc_id();
    let c_primary_dir = b.alloc_id();
    let c_shadow_dir = b.alloc_id();

    b.emit(OP_CONSTANT, &[ty_u32, c_u0, 0]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u1, 1]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u8, 8]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u10, 10]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u13, 13]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u16, 16]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u_ff, 0xFF]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u_sentinel, 0xBAD0_0000]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f0, 0.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f05, 0.5f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f001, 0.01f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f1, 1.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f19, 1.9f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f39, 3.9f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f10, 10.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f_sx, 0.4472136f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f_sz, (-0.8944272f32).to_bits()]);
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[ty_vec3, c_primary_dir, c_f0, c_f0, c_f1],
    );
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[ty_vec3, c_shadow_dir, c_f_sx, c_f0, c_f_sz],
    );

    b.emit(OP_VARIABLE, &[ptr_in_uvec3, var_launch_id, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_in_uvec3, var_launch_size, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_payload, var_payload, SC_RAY_PAYLOAD_KHR]);
    b.emit(OP_VARIABLE, &[ptr_uc_as, var_tlas, SC_UNIFORM_CONSTANT]);
    b.emit(OP_VARIABLE, &[ptr_ssbo, var_out_buf, SC_STORAGE_BUFFER]);

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    let entry_lbl = b.alloc_id();
    let hit_lbl = b.alloc_id();
    let merge_lbl = b.alloc_id();
    b.emit(OP_LABEL, &[entry_lbl]);

    let lid = b.alloc_id();
    let lsz = b.alloc_id();
    let lx = b.alloc_id();
    let ly = b.alloc_id();
    let sx = b.alloc_id();
    let fx = b.alloc_id();
    let fy = b.alloc_id();
    let ox = b.alloc_id();
    let oy = b.alloc_id();
    let origin = b.alloc_id();
    let accel = b.alloc_id();
    let primary_res = b.alloc_id();
    let hit_bit = b.alloc_id();
    let is_hit = b.alloc_id();

    b.emit(OP_LOAD, &[ty_uvec3, lid, var_launch_id]);
    b.emit(OP_LOAD, &[ty_uvec3, lsz, var_launch_size]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lx, lid, 0]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, ly, lid, 1]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, sx, lsz, 0]);
    b.emit(OP_CONVERT_U_TO_F, &[ty_f32, fx, lx]);
    b.emit(OP_CONVERT_U_TO_F, &[ty_f32, fy, ly]);
    b.emit(OP_F_ADD, &[ty_f32, ox, fx, c_f05]);
    b.emit(OP_F_ADD, &[ty_f32, oy, fy, c_f05]);
    b.emit(OP_COMPOSITE_CONSTRUCT, &[ty_vec3, origin, ox, oy, c_f0]);

    b.emit(OP_STORE, &[var_payload, c_u_sentinel]);
    b.emit(OP_LOAD, &[ty_as, accel, var_tlas]);
    b.emit(
        OP_TRACE_RAY_KHR,
        &[
            accel,
            c_u0,          // rayFlags = 0
            c_u_ff,        // cullMask = 0xFF
            c_u0,          // sbtRecordOffset = 0
            c_u1,          // sbtRecordStride = 1 (2 geometries per instance!)
            c_u0,          // missIndex = 0 (PrimaryMiss)
            origin,        // origin
            c_f001,        // TMin
            c_primary_dir, // dir
            c_f10,         // TMax
            var_payload,
        ],
    );
    b.emit(OP_LOAD, &[ty_u32, primary_res, var_payload]);
    b.emit(OP_BITWISE_AND, &[ty_u32, hit_bit, primary_res, c_u1]);
    b.emit(OP_I_NOT_EQUAL, &[ty_bool, is_hit, hit_bit, c_u0]);
    b.emit(OP_SELECTION_MERGE, &[merge_lbl, 0]);
    b.emit(OP_BRANCH_CONDITIONAL, &[is_hit, hit_lbl, merge_lbl]);

    // Hit branch: trace angled shadow ray toward light; ShadowMiss sets payload = 1.
    b.emit(OP_LABEL, &[hit_lbl]);
    let shifted_inst = b.alloc_id();
    let inst_id = b.alloc_id();
    let is_inst0 = b.alloc_id();
    let hit_z = b.alloc_id();
    let shadow_origin = b.alloc_id();
    let shadow_lit = b.alloc_id();
    let shadow_bits = b.alloc_id();
    let combined = b.alloc_id();

    b.emit(
        OP_SHIFT_RIGHT_LOGICAL,
        &[ty_u32, shifted_inst, primary_res, c_u8],
    );
    b.emit(OP_BITWISE_AND, &[ty_u32, inst_id, shifted_inst, c_u_ff]);
    b.emit(OP_I_EQUAL, &[ty_bool, is_inst0, inst_id, c_u10]);
    b.emit(OP_SELECT, &[ty_f32, hit_z, is_inst0, c_f19, c_f39]);
    b.emit(
        OP_COMPOSITE_CONSTRUCT,
        &[ty_vec3, shadow_origin, ox, oy, hit_z],
    );
    b.emit(OP_STORE, &[var_payload, c_u0]);
    b.emit(
        OP_TRACE_RAY_KHR,
        &[
            accel,
            c_u13,         // OpaqueKHR | TerminateOnFirstHitKHR | SkipClosestHitShaderKHR
            c_u_ff,        // cullMask = 0xFF
            c_u0,          // sbtRecordOffset = 0
            c_u1,          // sbtRecordStride = 1
            c_u1,          // missIndex = 1 (ShadowMiss)
            shadow_origin, // origin
            c_f001,        // TMin
            c_shadow_dir,  // dir
            c_f10,         // TMax
            var_payload,
        ],
    );
    b.emit(OP_LOAD, &[ty_u32, shadow_lit, var_payload]);
    b.emit(
        OP_SHIFT_LEFT_LOGICAL,
        &[ty_u32, shadow_bits, shadow_lit, c_u16],
    );
    b.emit(OP_BITWISE_OR, &[ty_u32, combined, primary_res, shadow_bits]);
    b.emit(OP_STORE, &[var_payload, combined]);
    b.emit(OP_BRANCH, &[merge_lbl]);

    // Merge: write final value (either 0 on miss or combined hit+shadow word) to output buffer.
    b.emit(OP_LABEL, &[merge_lbl]);
    let final_val = b.alloc_id();
    let row_off = b.alloc_id();
    let pix_idx = b.alloc_id();
    let dst_ptr = b.alloc_id();
    b.emit(OP_LOAD, &[ty_u32, final_val, var_payload]);
    b.emit(OP_I_MUL, &[ty_u32, row_off, ly, sx]);
    b.emit(OP_I_ADD, &[ty_u32, pix_idx, row_off, lx]);
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_ssbo_u32, dst_ptr, var_out_buf, c_u0, pix_idx],
    );
    b.emit(OP_STORE, &[dst_ptr, final_val]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Minimal `MissKHR` shader that writes `const_val` into `IncomingRayPayloadKHR`.
fn build_miss_spirv(const_val: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_payload = b.alloc_id();
    b.emit_entry_point(EXEC_MISS_KHR, main_fn, "main", &[var_payload]);

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ptr_payload = b.alloc_id();
    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_payload, SC_INCOMING_RAY_PAYLOAD_KHR, ty_u32],
    );

    let c_val = b.alloc_id();
    b.emit(OP_CONSTANT, &[ty_u32, c_val, const_val]);
    b.emit(
        OP_VARIABLE,
        &[ptr_payload, var_payload, SC_INCOMING_RAY_PAYLOAD_KHR],
    );

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    let entry_lbl = b.alloc_id();
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_STORE, &[var_payload, c_val]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// `ClosestHitKHR` shader that encodes `1 | (hit_group_tag << 1) | ((InstanceCustomIndexKHR & 0xFF) << 8)`.
fn build_closest_hit_spirv(hit_group_tag: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_payload = b.alloc_id();
    let var_inst_id = b.alloc_id();
    b.emit_entry_point(
        EXEC_CLOSEST_HIT_KHR,
        main_fn,
        "main",
        &[var_payload, var_inst_id],
    );

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ptr_payload = b.alloc_id();
    let ptr_in_u32 = b.alloc_id();

    b.emit(
        OP_DECORATE,
        &[var_inst_id, DEC_BUILTIN, BUILTIN_INSTANCE_CUSTOM_INDEX_KHR],
    );

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_payload, SC_INCOMING_RAY_PAYLOAD_KHR, ty_u32],
    );
    b.emit(OP_TYPE_POINTER, &[ptr_in_u32, SC_INPUT, ty_u32]);

    let c_base = b.alloc_id();
    let c_ff = b.alloc_id();
    let c_8 = b.alloc_id();
    b.emit(OP_CONSTANT, &[ty_u32, c_base, 1 | (hit_group_tag << 1)]);
    b.emit(OP_CONSTANT, &[ty_u32, c_ff, 0xFF]);
    b.emit(OP_CONSTANT, &[ty_u32, c_8, 8]);

    b.emit(
        OP_VARIABLE,
        &[ptr_payload, var_payload, SC_INCOMING_RAY_PAYLOAD_KHR],
    );
    b.emit(OP_VARIABLE, &[ptr_in_u32, var_inst_id, SC_INPUT]);

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    let entry_lbl = b.alloc_id();
    b.emit(OP_LABEL, &[entry_lbl]);

    let inst = b.alloc_id();
    let masked = b.alloc_id();
    let shifted = b.alloc_id();
    let encoded = b.alloc_id();
    b.emit(OP_LOAD, &[ty_u32, inst, var_inst_id]);
    b.emit(OP_BITWISE_AND, &[ty_u32, masked, inst, c_ff]);
    b.emit(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, shifted, masked, c_8]);
    b.emit(OP_BITWISE_OR, &[ty_u32, encoded, c_base, shifted]);
    b.emit(OP_STORE, &[var_payload, encoded]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// `AnyHitKHR` checkerboard cutout shader: ignores candidate hit when `((LaunchId.x + LaunchId.y) & 1) == 1`.
fn build_any_hit_checker_cutout_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_launch_id = b.alloc_id();
    b.emit_entry_point(EXEC_ANY_HIT_KHR, main_fn, "main", &[var_launch_id]);

    let ty_void = b.alloc_id();
    let ty_bool = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_uvec3 = b.alloc_id();
    let ptr_in_uvec3 = b.alloc_id();

    b.emit(
        OP_DECORATE,
        &[var_launch_id, DEC_BUILTIN, BUILTIN_LAUNCH_ID_KHR],
    );

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_BOOL, &[ty_bool]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    b.emit(OP_TYPE_POINTER, &[ptr_in_uvec3, SC_INPUT, ty_uvec3]);

    let c_u1 = b.alloc_id();
    b.emit(OP_CONSTANT, &[ty_u32, c_u1, 1]);
    b.emit(OP_VARIABLE, &[ptr_in_uvec3, var_launch_id, SC_INPUT]);

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    let entry_lbl = b.alloc_id();
    let ignore_lbl = b.alloc_id();
    let merge_lbl = b.alloc_id();
    b.emit(OP_LABEL, &[entry_lbl]);

    let lid = b.alloc_id();
    let lx = b.alloc_id();
    let ly = b.alloc_id();
    let sum = b.alloc_id();
    let parity = b.alloc_id();
    let is_odd = b.alloc_id();

    b.emit(OP_LOAD, &[ty_uvec3, lid, var_launch_id]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lx, lid, 0]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, ly, lid, 1]);
    b.emit(OP_I_ADD, &[ty_u32, sum, lx, ly]);
    b.emit(OP_BITWISE_AND, &[ty_u32, parity, sum, c_u1]);
    b.emit(OP_I_EQUAL, &[ty_bool, is_odd, parity, c_u1]);
    b.emit(OP_SELECTION_MERGE, &[merge_lbl, 0]);
    b.emit(OP_BRANCH_CONDITIONAL, &[is_odd, ignore_lbl, merge_lbl]);

    b.emit(OP_LABEL, &[ignore_lbl]);
    b.emit(OP_IGNORE_INTERSECTION_KHR, &[]);

    b.emit(OP_LABEL, &[merge_lbl]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

fn make_tlas_instance_bytes(
    tx: f32,
    ty: f32,
    tz: f32,
    custom_index: u32,
    mask: u32,
    sbt_record_offset: u32,
) -> [u8; 64] {
    let mut inst = [0u8; 64];
    for (i, val) in [1.0f32, 0.0, 0.0, tx, 0.0, 1.0, 0.0, ty, 0.0, 0.0, 1.0, tz]
        .iter()
        .enumerate()
    {
        inst[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let custom_and_mask = (custom_index & 0x00FF_FFFF) | ((mask & 0xFF) << 24);
    let sbt_and_flags = sbt_record_offset & 0x00FF_FFFF;
    inst[48..52].copy_from_slice(&custom_and_mask.to_le_bytes());
    inst[52..56].copy_from_slice(&sbt_and_flags.to_le_bytes());
    inst
}

fn cpu_analytical_dxr_pixel(x: u32, y: u32) -> u32 {
    let ox = x as f32 + 0.5;
    let oy = y as f32 + 0.5;
    let odd = ((x + y) & 1) == 1;

    // Instance 0 (z=2.0, tx=0.0): Geom 0 [0,4]x[0,8] (AnyHit cutout on odd), Geom 1 [4,7]x[1,7]
    let in_inst0_g0 = (0.0..4.0).contains(&ox) && (0.0..8.0).contains(&oy);
    let in_inst0_g1 = (4.0..7.0).contains(&ox) && (1.0..7.0).contains(&oy);

    // Instance 1 (z=4.0, tx=1.0): Geom 0 [1,5]x[0,8], Geom 1 [5,8]x[1,7]
    let in_inst1_g0 = (1.0..5.0).contains(&ox) && (0.0..8.0).contains(&oy);
    let in_inst1_g1 = (5.0..8.0).contains(&ox) && (1.0..7.0).contains(&oy);

    let (hit_tag, inst_id) = if in_inst0_g0 && !odd {
        (1u32, 10u32)
    } else if in_inst0_g1 {
        (2u32, 10u32)
    } else if in_inst1_g0 {
        (3u32, 20u32)
    } else if in_inst1_g1 {
        (4u32, 20u32)
    } else {
        return 0;
    };

    // Shadow ray from (ox, oy, hit_z) along (0.4472136, 0.0, -0.8944272):
    // Instance 0 hits at z=1.9 have nothing at z<1.9 -> unshadowed (lit=1).
    // Instance 1 hits at z=3.9 intersect z=2.0 at sx = ox + (3.9 - 2.0) * 0.5 = ox + 0.95.
    let shadow_lit = if inst_id == 10 {
        1u32
    } else {
        let sx = ox + 0.95;
        let sy = oy;
        let occ_g0 = (0.0..4.0).contains(&sx) && (0.0..8.0).contains(&sy);
        let occ_g1 = (4.0..7.0).contains(&sx) && (1.0..7.0).contains(&sy);
        u32::from(!(occ_g0 || occ_g1))
    };

    1 | (hit_tag << 1) | ((inst_id & 0xFF) << 8) | (shadow_lit << 16)
}

#[test]
fn entry882_indirect_dxr_multi_hitgroup_anyhit_shadow_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("indirect_dxr_multi_hg") else {
        return;
    };
    if !caps.ray_tracing_pipeline || !caps.trace_rays_indirect {
        eprintln!(
            "[entry882 skip] indirect_dxr_multi_hg: `{}` lacks ray_tracing_pipeline ({}) or trace_rays_indirect ({})",
            caps.device_name, caps.ray_tracing_pipeline, caps.trace_rays_indirect
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    // Compute shader writes VkTraceRaysIndirectCommandKHR { 8, 8, 1 } into device-local buffer.
    const WRITE_ARGS_CS_HLSL: &str = r#"
RWStructuredBuffer<uint> gIndirectArgs : register(u0);

[numthreads(1, 1, 1)]
void CSWriteArgs(uint3 tid : SV_DispatchThreadID) {
    gIndirectArgs[0] = 8u;
    gIndirectArgs[1] = 8u;
    gIndirectArgs[2] = 1u;
}
"#;
    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e882_rt_args.hlsl",
        WRITE_ARGS_CS_HLSL,
        "CSWriteArgs",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let cs_args_uav = find_binding(&cs_b, &[4], 0);

    let rg_spv = build_primary_shadow_raygen_spirv();
    let ah_spv = build_any_hit_checker_cutout_spirv();
    let ch0_spv = build_closest_hit_spirv(1);
    let ch1_spv = build_closest_hit_spirv(2);
    let ch2_spv = build_closest_hit_spirv(3);
    let ch3_spv = build_closest_hit_spirv(4);
    let miss_primary_spv = build_miss_spirv(0);
    let miss_shadow_spv = build_miss_spirv(1);

    for (name, spv) in [
        ("RayGen", &rg_spv),
        ("AnyHitCutout", &ah_spv),
        ("CH0", &ch0_spv),
        ("CH1", &ch1_spv),
        ("CH2", &ch2_spv),
        ("CH3", &ch3_spv),
        ("MissPrimary", &miss_primary_spv),
        ("MissShadow", &miss_shadow_spv),
    ] {
        validate_spirv(spv)
            .unwrap_or_else(|e| panic!("RT shader {name} failed validate_spirv: {e}"));
    }

    let rg_bindings = vec![
        D3d12ExecShaderBindingSpec {
            kind: 11, // AccelerationStructure
            register: 0,
            space: 0,
            spirv_binding: 0,
        },
        D3d12ExecShaderBindingSpec {
            kind: 4, // StorageBuffer
            register: 0,
            space: 0,
            spirv_binding: 1,
        },
    ];

    const PSO_CS_ARGS: u64 = 882_101;
    const PSO_RT: u64 = 882_102;

    let rt_pso_spec = D3d12ExecRtPsoSpec {
        id: PSO_RT,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGen".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: rg_spv,
                bindings: rg_bindings,
            },
            D3d12ExecRtShaderSpec {
                export_name: "MissPrimary".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: miss_primary_spv,
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "MissShadow".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: miss_shadow_spv,
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "AnyHitCutout".to_owned(),
                stage: D3d12ExecRtShaderStage::AnyHit,
                spirv: ah_spv,
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CH0".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch0_spv,
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CH1".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch1_spv,
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CH2".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch2_spv,
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "CH3".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: ch3_spv,
                bindings: Vec::new(),
            },
        ],
        hit_groups: vec![
            D3d12ExecRtHitGroupSpec {
                name: "HG0".to_owned(),
                group_type: 0,
                closest_hit_export: Some("CH0".to_owned()),
                any_hit_export: Some("AnyHitCutout".to_owned()),
                intersection_export: None,
            },
            D3d12ExecRtHitGroupSpec {
                name: "HG1".to_owned(),
                group_type: 0,
                closest_hit_export: Some("CH1".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            },
            D3d12ExecRtHitGroupSpec {
                name: "HG2".to_owned(),
                group_type: 0,
                closest_hit_export: Some("CH2".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            },
            D3d12ExecRtHitGroupSpec {
                name: "HG3".to_owned(),
                group_type: 0,
                closest_hit_export: Some("CH3".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            },
        ],
        max_recursion_depth: 1,
    };

    let handles = exec
        .ensure_rt_pso(&rt_pso_spec)
        .expect("create multi-hitgroup RT PSO");
    let align = SbtAlignment::from_adapter_props(
        caps.rt_shader_group_handle_size,
        caps.rt_shader_group_handle_alignment,
        caps.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RayGen"]),
        &[
            SbtRecord::handle_only(&handles["MissPrimary"]),
            SbtRecord::handle_only(&handles["MissShadow"]),
        ],
        &[
            SbtRecord::handle_only(&handles["HG0"]),
            SbtRecord::handle_only(&handles["HG1"]),
            SbtRecord::handle_only(&handles["HG2"]),
            SbtRecord::handle_only(&handles["HG3"]),
        ],
        &[],
    )
    .expect("pack multi-hitgroup SBT");

    // 2-geometry BLAS vertices:
    //   Geom 0 (non-opaque): [0, 4] x [0, 8] at z=0 (6 verts, 72 bytes, offset 0)
    //   Geom 1 (opaque):     [4, 7] x [1, 7] at z=0 (6 verts, 72 bytes, offset 72)
    let verts: [f32; 36] = [
        // Geom 0
        0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 4.0, 8.0, 0.0, 0.0, 0.0, 0.0, 4.0, 8.0, 0.0, 0.0, 8.0, 0.0,
        // Geom 1
        4.0, 1.0, 0.0, 7.0, 1.0, 0.0, 7.0, 7.0, 0.0, 4.0, 1.0, 0.0, 7.0, 7.0, 0.0, 4.0, 7.0, 0.0,
    ];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    const RES_VB: u64 = 882_110;
    const RES_BLAS: u64 = 882_111;
    const RES_TLAS: u64 = 882_112;
    const RES_SCRATCH: u64 = 882_113;
    const RES_INST: u64 = 882_114;
    const RES_SBT: u64 = 882_115;
    const RES_INDIRECT_ARGS: u64 = 882_116;
    const RES_OUT_DEV: u64 = 882_117;
    const RES_OUT_RB: u64 = 882_118;

    let tri_specs = [
        D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: RES_VB,
            vertex_offset: 0,
            vertex_count: 6,
            vertex_stride: 12,
            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
            index_res_id: None,
            index_offset: 0,
            index_count: 0,
            index_format: 0,
            opaque: false,
        },
        D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: RES_VB,
            vertex_offset: 72,
            vertex_count: 6,
            vertex_stride: 12,
            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
            index_res_id: None,
            index_offset: 0,
            index_count: 0,
            index_format: 0,
            opaque: true,
        },
    ];
    let blas_info = exec
        .query_rt_as_prebuild_info(false, &tri_specs, 0)
        .expect("BLAS prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 2)
        .expect("TLAS prebuild info");

    let mut inst_bytes = Vec::with_capacity(128);
    inst_bytes.extend_from_slice(&make_tlas_instance_bytes(0.0, 0.0, 2.0, 10, 0xFF, 0));
    inst_bytes.extend_from_slice(&make_tlas_instance_bytes(1.0, 0.0, 4.0, 20, 0xFF, 2));

    let out_bytes_len = 64 * 4usize;

    let resources = vec![
        make_buffer_spec(RES_VB, 256, true, false),
        make_buffer_spec(
            RES_BLAS,
            blas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(
            RES_TLAS,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(
            RES_SCRATCH,
            blas_info
                .scratch_data_size_bytes
                .max(tlas_info.scratch_data_size_bytes)
                .max(65536),
            false,
            false,
        ),
        make_buffer_spec(RES_INST, 256, true, false),
        make_buffer_spec(RES_SBT, sbt_layout.total_bytes.max(256), true, false),
        // Device-local indirect arguments buffer populated by compute shader!
        make_buffer_spec(RES_INDIRECT_ARGS, 256, false, false),
        make_buffer_spec(RES_OUT_DEV, 256, false, false),
        make_buffer_spec(RES_OUT_RB, 256, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS_ARGS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let rt_bound_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: 0,
            kind: 11,
            stages: SHADER_STAGE_RT_ALL_BITS,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: RES_TLAS,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: 1,
            kind: 4,
            stages: SHADER_STAGE_RT_ALL_BITS,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: RES_OUT_DEV,
                offset: 0,
                size: out_bytes_len as u64,
            },
        },
    ];

    let cmds = vec![
        barrier_cmd(
            RES_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_ARGS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cs_args_uav.spirv_binding,
                kind: cs_args_uav.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: RES_INDIRECT_ARGS,
                    offset: 0,
                    size: 16,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            RES_INDIRECT_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: RES_BLAS,
            dst_offset: 0,
            scratch_res_id: RES_SCRATCH,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_specs.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: RES_TLAS,
            dst_offset: 0,
            scratch_res_id: RES_SCRATCH,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: RES_INST,
                instance_buf_offset: 0,
                instance_count: 2,
                instance_blas_targets: vec![(RES_BLAS, 0), (RES_BLAS, 0)],
            },
        },
        barrier_cmd(
            RES_OUT_DEV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::DispatchRaysIndirect {
            pso_id: PSO_RT,
            bindings: rt_bound_slots,
            raygen: sbt_layout.raygen.to_dispatch_region(RES_SBT),
            miss: sbt_layout.miss.to_dispatch_region(RES_SBT),
            hit_group: sbt_layout.hit_group.to_dispatch_region(RES_SBT),
            callable: sbt_layout.callable.to_dispatch_region(RES_SBT),
            arg_buf_id: RES_INDIRECT_ARGS,
            arg_offset: 0,
        },
        barrier_cmd(
            RES_OUT_DEV,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_OUT_RB,
            dst_offset: 0,
            src_id: RES_OUT_DEV,
            src_offset: 0,
            num_bytes: out_bytes_len as u64,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[
                (RES_VB, &vb_bytes),
                (RES_INST, &inst_bytes),
                (RES_SBT, &sbt_bytes),
            ],
            &[(RES_OUT_RB, out_bytes_len)],
            &[],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("execute indirect multi-hitgroup DXR batch");

    let raw = find_rb(&out.readback_buffers, RES_OUT_RB);
    let mut hg_counts = [0usize; 5]; // 0=miss, 1..=4=HG0..HG3
    let mut shadowed_count = 0usize;
    let mut lit_count = 0usize;
    for y in 0..8u32 {
        for x in 0..8u32 {
            let idx = (y * 8 + x) as usize;
            let got = u32::from_le_bytes(raw[idx * 4..idx * 4 + 4].try_into().unwrap());
            let exp = cpu_analytical_dxr_pixel(x, y);
            assert_eq!(
                got, exp,
                "DXR pixel ({x},{y}) mismatch on `{}`: got=0x{got:08x} exp=0x{exp:08x}",
                caps.device_name
            );
            if got == 0 {
                hg_counts[0] += 1;
            } else {
                let tag = ((got >> 1) & 0x7) as usize;
                hg_counts[tag] += 1;
                if ((got >> 16) & 1) == 1 {
                    lit_count += 1;
                } else {
                    shadowed_count += 1;
                }
            }
        }
    }
    assert!(
        hg_counts.iter().all(|&c| c > 0),
        "expected every hit group and miss shader to fire: {hg_counts:?}"
    );
    assert!(
        shadowed_count > 0 && lit_count > 0,
        "expected both shadowed ({shadowed_count}) and lit ({lit_count}) pixels"
    );

    eprintln!(
        "[entry882 PASS] indirect_dxr_multi_hg on `{}`: 64/64 exact (miss={} hg0={} hg1={} hg2={} hg3={} lit={} shadowed={})",
        caps.device_name,
        hg_counts[0],
        hg_counts[1],
        hg_counts[2],
        hg_counts[3],
        hg_counts[4],
        lit_count,
        shadowed_count,
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, "indirect_dxr_multi_hg");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: R10G10B10A2_UNORM 10-Bit RTV + Texture1D 256-Entry LUT Color Grading
// ============================================================================

fn build_lut_256() -> Vec<[u8; 4]> {
    let mut lut = Vec::with_capacity(256);
    for i in 0..256u32 {
        let t = i as f32 / 255.0;
        let r = t.powf(0.85);
        let g = t * t * (3.0 - 2.0 * t);
        let b = t.powf(1.25);
        let a = 1.0 - 0.5 * t;
        lut.push([unorm8(r), unorm8(g), unorm8(b), unorm8(a)]);
    }
    lut
}

fn sample_lut_1d_linear(lut: &[[u8; 4]], v: f32, channel: usize) -> f32 {
    let pos = v.clamp(0.0, 1.0) * 255.0;
    let i0 = (pos.floor() as usize).min(255);
    let i1 = (i0 + 1).min(255);
    let frac = pos - i0 as f32;
    let c0 = f32::from(lut[i0][channel]) / 255.0;
    let c1 = f32::from(lut[i1][channel]) / 255.0;
    c0 + (c1 - c0) * frac
}

#[test]
fn entry882_hdr10_r10g10b10a2_rtv_and_texture1d_lut_color_grading_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("hdr10_lut_1d") else {
        return;
    };

    const GEN10_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_POSITION;
};

VsOut VSMain(float3 pos : POSITION) {
    VsOut o;
    o.pos = float4(pos, 1.0);
    return o;
}

float4 PSMain(VsOut i) : SV_Target0 {
    uint x = (uint)i.pos.x;
    uint y = (uint)i.pos.y;
    float r = (float)(x * 16u + (y & 15u)) / 1023.0;
    float g = (float)(y * 16u + (x & 15u)) / 1023.0;
    float b = (float)((63u - x) * 16u + ((63u - y) & 15u)) / 1023.0;
    float a = (float)(y / 16u) / 3.0;
    return float4(r, g, b, a);
}
"#;

    const GRADE_HLSL: &str = r#"
Texture2D<float4> gSrc10 : register(t0);
Texture1D<float4> gLut1D : register(t1);
SamplerState gLinClamp : register(s0);

struct VsOut {
    float4 pos : SV_POSITION;
};

VsOut VSMain(float3 pos : POSITION) {
    VsOut o;
    o.pos = float4(pos, 1.0);
    return o;
}

float4 PSMain(VsOut i) : SV_Target0 {
    int3 coord = int3((int)i.pos.x, (int)i.pos.y, 0);
    float4 src = gSrc10.Load(coord);
    float ur = (src.r * 255.0 + 0.5) / 256.0;
    float ug = (src.g * 255.0 + 0.5) / 256.0;
    float ub = (src.b * 255.0 + 0.5) / 256.0;
    float gr = gLut1D.SampleLevel(gLinClamp, ur, 0.0).r;
    float gg = gLut1D.SampleLevel(gLinClamp, ug, 0.0).g;
    float gb = gLut1D.SampleLevel(gLinClamp, ub, 0.0).b;
    float ga = 0.25 + 0.75 * src.a;
    return float4(gr, gg, gb, ga);
}
"#;

    let (gen_vs, gen_vs_b) = compile_hlsl_stage(
        "e882_gen10.hlsl",
        GEN10_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (gen_ps, gen_ps_b) = compile_hlsl_stage(
        "e882_gen10.hlsl",
        GEN10_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (grade_vs, grade_vs_b) = compile_hlsl_stage(
        "e882_grade.hlsl",
        GRADE_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (grade_ps, grade_ps_b) = compile_hlsl_stage(
        "e882_grade.hlsl",
        GRADE_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_src10 = find_binding(&grade_ps_b, &[1], 0);
    let b_lut1d = find_binding(&grade_ps_b, &[1], 1);
    let b_samp = find_binding(&grade_ps_b, &[3], 0);

    const RES_VB: u64 = 882_201;
    const RES_RT10: u64 = 882_202;
    const RES_RB10: u64 = 882_203;
    const RES_LUT_UP: u64 = 882_204;
    const RES_LUT_1D: u64 = 882_205;
    const RES_RT8: u64 = 882_206;
    const RES_RB8: u64 = 882_207;

    const PSO_GEN10: u64 = 882_250;
    const PSO_GRADE: u64 = 882_251;

    let mut vb_bytes = Vec::new();
    push_fullscreen_pos3_quad(&mut vb_bytes);

    let lut = build_lut_256();
    let lut_pitch = aligned_pitch(256 * 4);
    let mut lut_upload = vec![0u8; lut_pitch as usize];
    for (i, px) in lut.iter().enumerate() {
        lut_upload[i * 4..i * 4 + 4].copy_from_slice(px);
    }

    let img_pitch = aligned_pitch(IMG_W * 4);
    let img_rb_size = u64::from(img_pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(RES_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            RES_RT10,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB10, img_rb_size, false, true),
        make_buffer_spec(RES_LUT_UP, u64::from(lut_pitch), true, false),
        make_tex1d_spec(RES_LUT_1D, 256, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_tex2d_spec(
            RES_RT8,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_RB8, img_rb_size, false, true),
    ];

    let pos_inputs = vec![("POSITION".to_owned(), 0, 0)];
    let pos_elems = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        instance_data_step_rate: 0,
    }];

    let gfx_psos = vec![
        base_gfx_pso(
            PSO_GEN10,
            gen_vs,
            Some(gen_ps),
            merge_bindings(&[&gen_vs_b, &gen_ps_b]),
            pos_inputs.clone(),
            pos_elems.clone(),
            DXGI_FORMAT_R10G10B10A2_UNORM,
        ),
        base_gfx_pso(
            PSO_GRADE,
            grade_vs,
            Some(grade_ps),
            merge_bindings(&[&grade_vs_b, &grade_ps_b]),
            pos_inputs,
            pos_elems,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
    ];

    let cmds = vec![
        barrier_cmd(
            RES_LUT_1D,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RES_LUT_1D,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RES_LUT_UP,
            src_offset: 0,
            row_pitch: lut_pitch,
            width: 256,
            height: 1,
            depth: 1,
        },
        barrier_cmd(
            RES_LUT_1D,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_RT10,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT10, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GEN10,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_RT10,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB10,
            dst_offset: 0,
            row_pitch: img_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_RT10,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            RES_RT10,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_RT8,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT8, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GRADE,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_src10.spirv_binding,
                    kind: b_src10.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_RT10,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R10G10B10A2_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_lut1d.spirv_binding,
                    kind: b_lut1d.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_LUT_1D,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE1D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_samp.spirv_binding,
                    kind: b_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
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
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_RT8,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB8,
            dst_offset: 0,
            row_pitch: img_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_RT8,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(RES_VB, &vb_bytes), (RES_LUT_UP, &lut_upload)],
            &[
                (RES_RB10, img_rb_size as usize),
                (RES_RB8, img_rb_size as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute R10G10B10A2 + Texture1D LUT batch");

    let rb10 = find_rb(&out.readback_buffers, RES_RB10);
    let rb8 = find_rb(&out.readback_buffers, RES_RB8);

    let mut max_10bit_diff = 0u32;
    let mut max_lut_diff = 0u8;
    let mut alpha_counts = [0usize; 4];

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let off = (y * img_pitch + x * 4) as usize;
            let word = u32::from_le_bytes(rb10[off..off + 4].try_into().unwrap());
            let r10 = word & 0x3FF;
            let g10 = (word >> 10) & 0x3FF;
            let b10 = (word >> 20) & 0x3FF;
            let a2 = (word >> 30) & 0x3;

            let exp_r10 = x * 16 + (y & 15);
            let exp_g10 = y * 16 + (x & 15);
            let exp_b10 = (63 - x) * 16 + ((63 - y) & 15);
            let exp_a2 = y / 16;

            let d10 = r10
                .abs_diff(exp_r10)
                .max(g10.abs_diff(exp_g10))
                .max(b10.abs_diff(exp_b10));
            max_10bit_diff = max_10bit_diff.max(d10);
            assert!(
                d10 <= 1,
                "10-bit RGB mismatch at ({x},{y}) on `{}`: got=({r10},{g10},{b10}) exp=({exp_r10},{exp_g10},{exp_b10})",
                caps.device_name
            );
            assert_eq!(
                a2, exp_a2,
                "2-bit alpha mismatch at ({x},{y}) on `{}`: got={a2} exp={exp_a2}",
                caps.device_name
            );
            alpha_counts[a2 as usize] += 1;

            let src_r = r10 as f32 / 1023.0;
            let src_g = g10 as f32 / 1023.0;
            let src_b = b10 as f32 / 1023.0;
            let src_a = a2 as f32 / 3.0;
            let exp_graded = [
                unorm8(sample_lut_1d_linear(&lut, src_r, 0)),
                unorm8(sample_lut_1d_linear(&lut, src_g, 1)),
                unorm8(sample_lut_1d_linear(&lut, src_b, 2)),
                unorm8(0.25 + 0.75 * src_a),
            ];
            let got_graded = read_rgba8(rb8, img_pitch, x, y);
            let d8 = max_rgba_diff(got_graded, exp_graded);
            max_lut_diff = max_lut_diff.max(d8);
            assert!(
                d8 <= 1,
                "Texture1D LUT graded mismatch at ({x},{y}) on `{}`: got={got_graded:?} exp={exp_graded:?}",
                caps.device_name
            );
        }
    }
    assert_eq!(alpha_counts, [1024, 1024, 1024, 1024]);

    eprintln!(
        "[entry882 PASS] hdr10_lut_1d on `{}`: r10g10b10a2=4096/4096 (max_10bit_diff={max_10bit_diff} LSB, a2_bands={alpha_counts:?}), lut1d_graded=4096/4096 (max_diff={max_lut_diff} LSB)",
        caps.device_name
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, "hdr10_lut_1d");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Half-Float Vertex Input (R16G16_FLOAT + R16G16B16A16_SNORM) +
//         R16G16B16A16_FLOAT UAV Compute Sharpening Filter
// ============================================================================

fn push_packed_fp16_snorm16_quad(
    out: &mut Vec<u8>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    snorm_rgba: [f32; 4],
) {
    let verts = [[x0, y1], [x1, y1], [x0, y0], [x1, y1], [x1, y0], [x0, y0]];
    let s = [
        f32_to_snorm16(snorm_rgba[0]),
        f32_to_snorm16(snorm_rgba[1]),
        f32_to_snorm16(snorm_rgba[2]),
        f32_to_snorm16(snorm_rgba[3]),
    ];
    for [x, y] in verts {
        out.extend_from_slice(&f32_to_f16(x).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(y).to_le_bytes());
        for c in s {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
}

fn read_rgba16f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 4] {
    let off = (y * pitch + x * 8) as usize;
    [
        f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 4], bytes[off + 5]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 6], bytes[off + 7]])),
    ]
}

#[test]
fn entry882_fp16_snorm16_vb_and_fp16_uav_sharpen_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("fp16_snorm16_sharpen") else {
        return;
    };

    const GFX_HLSL: &str = r#"
struct VsIn {
    float2 pos : POSITION;
    float4 col : NORMAL;
};
struct VsOut {
    float4 pos : SV_POSITION;
    float4 col : COLOR0;
};
VsOut VSMain(VsIn i) {
    VsOut o;
    o.pos = float4(i.pos.x, i.pos.y, 0.5, 1.0);
    o.col = i.col;
    return o;
}
float4 PSMain(VsOut i) : SV_Target0 {
    return i.col;
}
"#;

    const SHARPEN_CS_HLSL: &str = r#"
Texture2D<float4> gSrc : register(t0);
RWTexture2D<float4> gDst : register(u0);

[numthreads(8, 8, 1)]
void CSSharpen(uint3 tid : SV_DispatchThreadID) {
    int x = (int)tid.x;
    int y = (int)tid.y;
    int xm = max(x - 1, 0);
    int xp = min(x + 1, 63);
    int ym = max(y - 1, 0);
    int yp = min(y + 1, 63);

    float4 c = gSrc.Load(int3(x, y, 0));
    float4 l = gSrc.Load(int3(xm, y, 0));
    float4 r = gSrc.Load(int3(xp, y, 0));
    float4 u = gSrc.Load(int3(x, ym, 0));
    float4 d = gSrc.Load(int3(x, yp, 0));

    float4 sharp = 2.0 * c - 0.25 * (l + r + u + d);
    gDst[tid.xy] = sharp;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e882_fp16_vb.hlsl",
        GFX_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e882_fp16_vb.hlsl",
        GFX_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e882_sharpen.hlsl",
        SHARPEN_CS_HLSL,
        "CSSharpen",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );

    let cs_src_srv = find_binding(&cs_b, &[1], 0);
    let cs_dst_uav = find_binding(&cs_b, &[10], 0);

    // 4 quadrants in NDC (top-left y>0 => screen y in 0..32):
    let q_tl = [-0.75f32, 0.50, -0.25, 1.0];
    let q_tr = [0.625f32, -0.375, 0.875, 1.0];
    let q_bl = [-0.25f32, -0.75, 0.50, 1.0];
    let q_br = [0.875f32, 0.75, -0.50, 1.0];

    let mut vb_bytes = Vec::new();
    push_packed_fp16_snorm16_quad(&mut vb_bytes, -1.0, 0.0, 0.0, 1.0, q_tl);
    push_packed_fp16_snorm16_quad(&mut vb_bytes, 0.0, 0.0, 1.0, 1.0, q_tr);
    push_packed_fp16_snorm16_quad(&mut vb_bytes, -1.0, -1.0, 0.0, 0.0, q_bl);
    push_packed_fp16_snorm16_quad(&mut vb_bytes, 0.0, -1.0, 1.0, 0.0, q_br);

    const RES_VB: u64 = 882_301;
    const RES_SRC_FP16: u64 = 882_302;
    const RES_DST_FP16: u64 = 882_303;
    const RES_RB_SRC: u64 = 882_304;
    const RES_RB_DST: u64 = 882_305;

    const PSO_GFX: u64 = 882_350;
    const PSO_SHARPEN: u64 = 882_351;

    let fp16_pitch = aligned_pitch(IMG_W * 8);
    let fp16_rb_size = u64::from(fp16_pitch * IMG_H);

    let resources = vec![
        make_buffer_spec(RES_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            RES_SRC_FP16,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_DST_FP16,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(RES_RB_SRC, fp16_rb_size, false, true),
        make_buffer_spec(RES_RB_DST, fp16_rb_size, false, true),
    ];

    let gfx_pso = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_owned(), 0, 0), ("NORMAL".to_owned(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R16G16_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "NORMAL".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R16G16B16A16_SNORM,
                input_slot: 0,
                aligned_byte_offset: 4,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R16G16B16A16_FLOAT,
    );

    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_SHARPEN,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let cmds = vec![
        barrier_cmd(
            RES_SRC_FP16,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_SRC_FP16, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            vertex_count: 24,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_SRC_FP16,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_SRC,
            dst_offset: 0,
            row_pitch: fp16_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_SRC_FP16,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            RES_SRC_FP16,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_DST_FP16,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SHARPEN,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_src_srv.spirv_binding,
                    kind: cs_src_srv.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_SRC_FP16,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_dst_uav.spirv_binding,
                    kind: cs_dst_uav.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: RES_DST_FP16,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
            ],
            x: IMG_W / 8,
            y: IMG_H / 8,
            z: 1,
        },
        barrier_cmd(
            RES_DST_FP16,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_DST,
            dst_offset: 0,
            row_pitch: fp16_pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_DST_FP16,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(RES_VB, &vb_bytes)],
            &[
                (RES_RB_SRC, fp16_rb_size as usize),
                (RES_RB_DST, fp16_rb_size as usize),
            ],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("execute FP16/SNORM16 VB + FP16 UAV sharpen batch");

    let rb_src = find_rb(&out.readback_buffers, RES_RB_SRC);
    let rb_dst = find_rb(&out.readback_buffers, RES_RB_DST);

    let cpu_src = |x: u32, y: u32| -> [f32; 4] {
        let q = match (x < 32, y < 32) {
            (true, true) => q_tl,
            (false, true) => q_tr,
            (true, false) => q_bl,
            (false, false) => q_br,
        };
        [
            snorm16_to_f32(f32_to_snorm16(q[0])),
            snorm16_to_f32(f32_to_snorm16(q[1])),
            snorm16_to_f32(f32_to_snorm16(q[2])),
            snorm16_to_f32(f32_to_snorm16(q[3])),
        ]
    };

    let mut max_src_err = 0.0f32;
    let mut max_dst_err = 0.0f32;
    let mut hdr_overshoot_pixels = 0usize;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let exp_s = cpu_src(x, y);
            let got_s = read_rgba16f(rb_src, fp16_pitch, x, y);
            for c in 0..4 {
                let err = (got_s[c] - exp_s[c]).abs();
                max_src_err = max_src_err.max(err);
                assert!(
                    err <= 2e-3,
                    "FP16 src mismatch at ({x},{y}) ch {c} on `{}`: got={} exp={}",
                    caps.device_name,
                    got_s[c],
                    exp_s[c]
                );
            }

            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(IMG_W - 1);
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(IMG_H - 1);
            let l = cpu_src(xm, y);
            let r = cpu_src(xp, y);
            let u = cpu_src(x, ym);
            let d = cpu_src(x, yp);
            let got_d = read_rgba16f(rb_dst, fp16_pitch, x, y);
            let mut has_hdr = false;
            for c in 0..4 {
                let exp_d = 2.0 * exp_s[c] - 0.25 * (l[c] + r[c] + u[c] + d[c]);
                let err = (got_d[c] - exp_d).abs();
                max_dst_err = max_dst_err.max(err);
                assert!(
                    err <= 3e-3,
                    "FP16 sharpen mismatch at ({x},{y}) ch {c} on `{}`: got={} exp={}",
                    caps.device_name,
                    got_d[c],
                    exp_d
                );
                if got_d[c].abs() > 1.05 {
                    has_hdr = true;
                }
            }
            if has_hdr {
                hdr_overshoot_pixels += 1;
            }
        }
    }
    assert!(
        hdr_overshoot_pixels > 0,
        "expected signed HDR overshoot along quadrant edges"
    );

    eprintln!(
        "[entry882 PASS] fp16_snorm16_sharpen on `{}`: src=4096/4096 (max_err={max_src_err:.5}), dst=4096/4096 (max_err={max_dst_err:.5}, hdr_edge_pixels={hdr_overshoot_pixels})",
        caps.device_name
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, "fp16_snorm16_sharpen");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: 4-Frame Overlapping Async Compute + Direct Graphics Timeline Stress
// ============================================================================

fn cpu_async_frame_height_color(frame: u32, x: u32, y: u32) -> [f32; 4] {
    let fx = x as f32 / 63.0;
    let fy = y as f32 / 63.0;
    let phase = frame as f32 * 0.75;
    let h = 0.5 + 0.25 * (fx * 6.283_185_5 + phase).sin() + 0.25 * (fy * 6.283_185_5 - phase).cos();
    let r = (0.20 + 0.65 * fx + 0.05 * frame as f32).clamp(0.0, 1.0);
    let g = (0.15 + 0.60 * fy + 0.06 * ((frame + 1) & 3) as f32).clamp(0.0, 1.0);
    let b = (0.25 + 0.50 * (1.0 - fx) + 0.05 * (3 - frame) as f32).clamp(0.0, 1.0);
    [h, r, g, b]
}

fn cpu_async_frame_pixel(frame: u32, x: u32, y: u32) -> [u8; 4] {
    let c = cpu_async_frame_height_color(frame, x, y);
    let l = cpu_async_frame_height_color(frame, x.saturating_sub(1), y);
    let r = cpu_async_frame_height_color(frame, (x + 1).min(IMG_W - 1), y);
    let u = cpu_async_frame_height_color(frame, x, y.saturating_sub(1));
    let d = cpu_async_frame_height_color(frame, x, (y + 1).min(IMG_H - 1));
    let dhdx = (r[0] - l[0]) * 4.0;
    let dhdy = (d[0] - u[0]) * 4.0;
    let shade = (0.60 + 0.30 * dhdx - 0.20 * dhdy).clamp(0.15, 1.0);
    [
        unorm8(c[1] * shade),
        unorm8(c[2] * shade),
        unorm8(c[3] * shade),
        255,
    ]
}

#[test]
fn entry882_async_compute_direct_4frame_overlap_timeline_stress_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("async_overlap_4frame") else {
        return;
    };

    const GEN_FIELD_CS_HLSL: &str = r#"
cbuffer FrameParams : register(b0) {
    uint gFrameIndex;
    uint gPad0;
    uint gPad1;
    uint gPad2;
};

RWTexture2D<float4> gField : register(u0);

[numthreads(8, 8, 1)]
void CSGenField(uint3 tid : SV_DispatchThreadID) {
    float fx = (float)tid.x / 63.0;
    float fy = (float)tid.y / 63.0;
    float phase = (float)gFrameIndex * 0.75;
    float h = 0.5 + 0.25 * sin(fx * 6.2831855 + phase) + 0.25 * cos(fy * 6.2831855 - phase);
    float r = saturate(0.20 + 0.65 * fx + 0.05 * (float)gFrameIndex);
    float g = saturate(0.15 + 0.60 * fy + 0.06 * (float)((gFrameIndex + 1u) & 3u));
    float b = saturate(0.25 + 0.50 * (1.0 - fx) + 0.05 * (float)(3u - gFrameIndex));
    gField[tid.xy] = float4(h, r, g, b);
}
"#;

    const HILLSHADE_GFX_HLSL: &str = r#"
Texture2D<float4> gField : register(t0);

struct VsOut {
    float4 pos : SV_POSITION;
};

VsOut VSMain(float3 pos : POSITION) {
    VsOut o;
    o.pos = float4(pos, 1.0);
    return o;
}

float4 PSMain(VsOut i) : SV_Target0 {
    int x = (int)i.pos.x;
    int y = (int)i.pos.y;
    int xm = max(x - 1, 0);
    int xp = min(x + 1, 63);
    int ym = max(y - 1, 0);
    int yp = min(y + 1, 63);

    float4 c = gField.Load(int3(x, y, 0));
    float hl = gField.Load(int3(xm, y, 0)).x;
    float hr = gField.Load(int3(xp, y, 0)).x;
    float hu = gField.Load(int3(x, ym, 0)).x;
    float hd = gField.Load(int3(x, yp, 0)).x;

    float dhdx = (hr - hl) * 4.0;
    float dhdy = (hd - hu) * 4.0;
    float shade = saturate(0.60 + 0.30 * dhdx - 0.20 * dhdy);
    shade = max(shade, 0.15);
    return float4(c.y * shade, c.z * shade, c.w * shade, 1.0);
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e882_async_field.hlsl",
        GEN_FIELD_CS_HLSL,
        "CSGenField",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e882_hillshade.hlsl",
        HILLSHADE_GFX_HLSL,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e882_hillshade.hlsl",
        HILLSHADE_GFX_HLSL,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_cb = find_binding(&cs_b, &[0], 0);
    let cs_uav = find_binding(&cs_b, &[10], 0);
    let ps_srv = find_binding(&ps_b, &[1], 0);

    const NUM_FRAMES: u32 = 4;
    const FENCE_COMPUTE: u64 = 882_401;
    const FENCE_DIRECT: u64 = 882_402;
    const RES_VB: u64 = 882_410;
    const RES_CB_BASE: u64 = 882_420;
    const RES_FIELD_BASE: u64 = 882_430;
    const RES_RT_BASE: u64 = 882_440;
    const RES_RB_BASE: u64 = 882_450;

    const PSO_CS: u64 = 882_480;
    const PSO_GFX: u64 = 882_481;

    let mut vb_bytes = Vec::new();
    push_fullscreen_pos3_quad(&mut vb_bytes);

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(pitch * IMG_H);

    let mut resources = vec![make_buffer_spec(RES_VB, vb_bytes.len() as u64, true, false)];
    let mut cb_uploads: Vec<(u64, Vec<u8>)> = Vec::new();
    for f in 0..NUM_FRAMES {
        let mut cb = vec![0u8; 256];
        cb[0..4].copy_from_slice(&f.to_le_bytes());
        let cb_id = RES_CB_BASE + u64::from(f);
        cb_uploads.push((cb_id, cb));
        resources.push(make_buffer_spec(cb_id, 256, true, false));
        resources.push(make_tex2d_spec(
            RES_FIELD_BASE + u64::from(f),
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ));
        resources.push(make_tex2d_spec(
            RES_RT_BASE + u64::from(f),
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ));
        resources.push(make_buffer_spec(
            RES_RB_BASE + u64::from(f),
            rb_size,
            false,
            true,
        ));
    }

    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let gfx_pso = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_owned(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    exec.create_fence(FENCE_COMPUTE, 0)
        .expect("create compute timeline fence");
    exec.create_fence(FENCE_DIRECT, 0)
        .expect("create direct timeline fence");

    let mut initial_uploads: Vec<(u64, &[u8])> = vec![(RES_VB, vb_bytes.as_slice())];
    for (id, data) in &cb_uploads {
        initial_uploads.push((*id, data.as_slice()));
    }

    let make_compute_cmds = |f: u32| -> Vec<D3d12ExecCommand> {
        let cb_id = RES_CB_BASE + u64::from(f);
        let field_id = RES_FIELD_BASE + u64::from(f);
        vec![
            barrier_cmd(
                field_id,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3d12ExecCommand::Dispatch {
                pso_id: PSO_CS,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_cb.spirv_binding,
                        kind: cs_cb.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: cb_id,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: cs_uav.spirv_binding,
                        kind: cs_uav.kind,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageImage {
                            resource_id: field_id,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                        },
                    },
                ],
                x: IMG_W / 8,
                y: IMG_H / 8,
                z: 1,
            },
        ]
    };

    let make_direct_cmds = |f: u32| -> Vec<D3d12ExecCommand> {
        let field_id = RES_FIELD_BASE + u64::from(f);
        let rt_id = RES_RT_BASE + u64::from(f);
        let rb_id = RES_RB_BASE + u64::from(f);
        vec![
            barrier_cmd(
                field_id,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            barrier_cmd(
                rt_id,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(RES_VB, 0, 12)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_GFX,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: ps_srv.spirv_binding,
                    kind: ps_srv.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: field_id,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                }],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            barrier_cmd(
                rt_id,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: pitch,
                width: IMG_W,
                height: IMG_H,
                src_tex_id: rt_id,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]
    };

    // Frame 0 Compute (materializes all resources + uploads VB/CBs, signals COMPUTE=1).
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Compute,
        &resources,
        &initial_uploads,
        &[],
        &[gfx_pso],
        &[cs_pso],
        &make_compute_cmds(0),
        &[],
        &[(FENCE_COMPUTE, 1)],
        false,
        None,
    )
    .expect("async overlap compute frame 0");

    // Overlapping pipeline: Compute(f+1) submitted concurrently with Direct(f).
    for f in 0..(NUM_FRAMES - 1) {
        let next_f = f + 1;
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &[],
            &make_compute_cmds(next_f),
            &[],
            &[(FENCE_COMPUTE, u64::from(next_f + 1))],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("async overlap compute frame {next_f}: {e:?}"));

        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &[],
            &[],
            &make_direct_cmds(f),
            &[(FENCE_COMPUTE, u64::from(f + 1))],
            &[(FENCE_DIRECT, u64::from(f + 1))],
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("async overlap direct frame {f}: {e:?}"));
    }

    // Final Direct frame 3 waits on COMPUTE=4 and signals DIRECT=4.
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        &[],
        &[],
        &[],
        &[],
        &[],
        &make_direct_cmds(NUM_FRAMES - 1),
        &[(FENCE_COMPUTE, u64::from(NUM_FRAMES))],
        &[(FENCE_DIRECT, u64::from(NUM_FRAMES))],
        false,
        None,
    )
    .expect("async overlap direct frame 3");

    exec.fence_wait_cpu(FENCE_DIRECT, u64::from(NUM_FRAMES))
        .expect("wait final direct timeline value");
    let comp_val = exec
        .fence_completed_value(FENCE_COMPUTE)
        .expect("query compute fence");
    let dir_val = exec
        .fence_completed_value(FENCE_DIRECT)
        .expect("query direct fence");
    assert_eq!(comp_val, u64::from(NUM_FRAMES));
    assert_eq!(dir_val, u64::from(NUM_FRAMES));

    let mut max_diff = 0u8;
    for f in 0..NUM_FRAMES {
        let rb_id = RES_RB_BASE + u64::from(f);
        let rb = exec
            .readback_buffer_slice_nowait(rb_id, 0, rb_size as usize)
            .unwrap_or_else(|e| panic!("readback frame {f} failed: {e:?}"));
        assert_eq!(rb.len(), rb_size as usize);
        for y in 0..IMG_H {
            for x in 0..IMG_W {
                let exp = cpu_async_frame_pixel(f, x, y);
                let got = read_rgba8(&rb, pitch, x, y);
                let d = max_rgba_diff(got, exp);
                max_diff = max_diff.max(d);
                assert!(
                    d <= 1,
                    "async overlap frame {f} mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?}",
                    caps.device_name
                );
            }
        }
    }

    eprintln!(
        "[entry882 PASS] async_overlap_4frame on `{}`: frames=4/4 compute_fence={comp_val} direct_fence={dir_val} pixels=16384/16384 max_diff={max_diff} LSB",
        caps.device_name
    );

    exec.destroy_fence(FENCE_COMPUTE);
    exec.destroy_fence(FENCE_DIRECT);
    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, "async_overlap_4frame");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
