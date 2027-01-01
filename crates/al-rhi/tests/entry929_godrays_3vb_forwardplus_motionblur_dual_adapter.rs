//! Entry #929: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Screen-Space Volumetric God-Rays Radial Blur
//!    (`entry929_screen_space_volumetric_godrays_radial_blur_dual_adapter`):**
//!    - Pass 1 renders a bright warm sun core plus an opaque black occluder silhouette into a
//!      `64x64` `R8G8B8A8_UNORM` occlusion target.
//!    - Pass 2 compute shader marches 16 radial taps from each pixel toward the sun center,
//!      accumulating unoccluded volumetric shafts with exponential decay into an `R8G8B8A8_UNORM`
//!      storage image.
//!    - Pass 3 graphics pass additive-blends (`ONE + ONE`) the radial shafts onto a twilight sky
//!      background into `R8G8B8A8_UNORM`.
//!    - Readback verifies bright golden shafts emerging around the occluder edges and on the
//!      unoccluded side while completely blocked inside the occluder shadow core, plus all
//!      `4096/4096` pixels match exact analytical CPU references and strict zero-leak teardown.
//!
//! 2. **3-Slot Multi-Stream VB + `InstanceDataStepRate` 1 & 2
//!    (`entry929_3slot_multistream_vb_instance_step_rate_dual_adapter`):**
//!    - Binds 3 simultaneous vertex buffer slots (`Slot 0` per-vertex position, `Slot 1`
//!      per-vertex color shading, `Slot 2` per-instance offset + tint).
//!    - Draw 1 uses `InstanceDataStepRate = 1` across 4 instances in the upper half (each
//!      instance advances to its own unique tint).
//!    - Draw 2 uses `InstanceDataStepRate = 2` across 4 instances in the lower half (instance
//!      pairs `(0, 1)` and `(2, 3)` share/advance step-rate tints accurately).
//!    - Readback verifies every instance and both per-vertex triangles on both adapters, plus
//!      strict zero-leak teardown.
//!
//! 3. **Forward+ Tiled Bitmask Light Culling (`InterlockedOr`)
//!    (`entry929_forwardplus_tiled_bitmask_light_culling_dual_adapter`):**
//!    - Compute Pass 1 dispatches `8x8` tile groups (`[numthreads(8, 1, 1)]`) testing 8 colored
//!      point lights against each `8x8` pixel tile AABB and atomically setting active bits via
//!      `InterlockedOr` into `RWStructuredBuffer<uint>`.
//!    - Graphics Pass 2 pixel shader reads its tile bitmask and accumulates active point lights
//!      with smooth quadratic falloff into `R8G8B8A8_UNORM`.
//!    - Readback verifies all `64/64` tile bitmasks and all `4096/4096` lit pixels against exact
//!      CPU references, plus strict zero-leak teardown.
//!
//! 4. **`Texture3D` Sub-Box Copy + `R16G16_FLOAT` Velocity Motion Blur
//!    (`entry929_texture3d_subbox_copy_r16g16f_motion_blur_dual_adapter`):**
//!    - Populates a `16x16x4` `Texture3D` via `CopyBufferToTexture` (base fill + middle sub-box
//!      on slices `z = 1..2`) and `CopyTextureToTextureRegion` (sub-box patch on slices
//!      `z = 2..3`).
//!    - Graphics Pass 1 (MRT) renders the `Texture3D`-sampled static background (`vel = (0, 0)`)
//!      and a moving coral-red object (`vel = (+8.0, 0.0)` px) into `R8G8B8A8_UNORM` scene color
//!      and `R16G16_FLOAT` velocity targets.
//!    - Graphics Pass 2 runs an 8-tap directional motion-blur gather along `-vel`.
//!    - Readback verifies all 3 `Texture3D` sub-box regions, exact `R16G16_FLOAT` velocity values,
//!      directional motion-blur trail on the trailing edge, solid leading edge, crisp static
//!      background, and all `4096/4096` pixels on both adapters, plus strict zero-leak teardown.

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
    HlslCompileOptions, ShaderStage,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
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
    let dir = std::env::temp_dir().join(format!("al_entry929_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry929 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
    };
    eprintln!(
        "[entry929] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry929 skip] {label}: executor init failed ({e:?})");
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

fn make_tex3d_spec(
    id: u64,
    width: u32,
    height: u32,
    depth: u32,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 4,
            width,
            height,
            depth_or_array_size: depth,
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
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_formats_slice: &[u32],
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    for (i, &fmt) in rtv_formats_slice.iter().take(8).enumerate() {
        rtv_formats[i] = fmt;
    }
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
        num_rts: rtv_formats_slice.len() as u32,
        rtv_formats,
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

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

fn read_rg16f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 2] {
    let off = (y * pitch + x * 4) as usize;
    let h0 = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    let h1 = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
    [f16_to_f32(h0), f16_to_f32(h1)]
}

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .max(a[3].abs_diff(b[3]))
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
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
        "[entry929 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
    assert_eq!(ring.pending_submits, 0, "{label}: pending_submits leak");
}

fn push_pixel_quad_pos_attr(
    out: &mut Vec<f32>,
    dims: [u32; 2],
    rect: [u32; 4],
    z: f32,
    attr: [f32; 4],
) {
    let [w, h] = dims;
    let [x0, y0, x1, y1] = rect;
    let nx0 = (x0 as f32 / w as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / w as f32) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 as f32 / h as f32) * 2.0;
    let ny1 = 1.0 - (y1 as f32 / h as f32) * 2.0;
    let verts = [
        [nx0, ny0, z, 1.0],
        [nx1, ny0, z, 1.0],
        [nx1, ny1, z, 1.0],
        [nx0, ny0, z, 1.0],
        [nx1, ny1, z, 1.0],
        [nx0, ny1, z, 1.0],
    ];
    for pos in verts {
        out.extend_from_slice(&pos);
        out.extend_from_slice(&attr);
    }
}

fn fullscreen_quad_pos_bytes() -> Vec<u8> {
    let verts: [[f32; 4]; 6] = [
        [-1.0, 1.0, 0.5, 1.0],
        [1.0, 1.0, 0.5, 1.0],
        [1.0, -1.0, 0.5, 1.0],
        [-1.0, 1.0, 0.5, 1.0],
        [1.0, -1.0, 0.5, 1.0],
        [-1.0, -1.0, 0.5, 1.0],
    ];
    let mut flat = Vec::with_capacity(24);
    for v in verts {
        flat.extend_from_slice(&v);
    }
    f32s_to_bytes(&flat)
}

const POS_ONLY_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos : POSITION;
};

struct VsOut {
    float4 pos : SV_Position;
};

VsOut main(VsIn inp) {
    VsOut o;
    o.pos = inp.pos;
    return o;
}
"#;

const POS_COLOR_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos   : POSITION;
    float4 color : COLOR0;
};

struct VsOut {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

VsOut main(VsIn inp) {
    VsOut o;
    o.pos = inp.pos;
    o.color = inp.color;
    return o;
}
"#;

const POS_COLOR_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.color;
}
"#;

// ============================================================================
// Test 1: Screen-Space Volumetric God-Rays Radial Blur
// ============================================================================

const GODRAYS_RADIAL_CS_HLSL: &str = r#"
Texture2D<float4>   gOcclusion : register(t0);
RWTexture2D<float4> gShafts    : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    float2 sun_px = float2(32.0, 32.0);
    float2 pos = float2(float(gid.x) + 0.5, float(gid.y) + 0.5);
    float2 step_delta = (sun_px - pos) / 16.0;

    float3 accum = float3(0.0, 0.0, 0.0);
    float illum_decay = 1.0;
    float decay = 0.92;
    float weight = 0.14;

    for (int i = 0; i < 16; ++i) {
        int2 sp = clamp(int2(pos), int2(0, 0), int2(63, 63));
        float3 sample_col = gOcclusion.Load(int3(sp, 0)).rgb;
        accum += sample_col * (illum_decay * weight);
        illum_decay *= decay;
        pos += step_delta;
    }

    gShafts[gid.xy] = float4(saturate(accum), 1.0);
}
"#;

const GODRAYS_ADD_COMPOSITE_PS_HLSL: &str = r#"
Texture2D<float4> gShafts : register(t0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    float3 shaft = gShafts.Load(int3(p, 0)).rgb;
    return float4(shaft, 1.0);
}
"#;

#[test]
fn entry929_screen_space_volumetric_godrays_radial_blur_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "screen_space_volumetric_godrays_radial_blur";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH_RGBA8 * H) as usize;

    let sun_color = [1.0f32, 0.90, 0.60, 1.0];
    let sky_color = [0.06f32, 0.09, 0.16, 1.0];

    // Pass 1 geometry:
    //   1. Bright sun disc square [20..44, 20..44] in warm gold.
    //   2. Opaque black occluder silhouette [31..56, 29..35] blocking rightward rays.
    let mut occ_verts = Vec::new();
    push_pixel_quad_pos_attr(&mut occ_verts, [W, H], [20, 20, 44, 44], 0.5, sun_color);
    push_pixel_quad_pos_attr(
        &mut occ_verts,
        [W, H],
        [31, 29, 56, 35],
        0.4,
        [0.0, 0.0, 0.0, 1.0],
    );
    let occ_vb_bytes = f32s_to_bytes(&occ_verts);
    let fs_vb_bytes = fullscreen_quad_pos_bytes();

    const BUF_OCC_VB: u64 = 929_1001;
    const BUF_FS_VB: u64 = 929_1002;
    const TEX_OCCLUSION: u64 = 929_1003;
    const TEX_SHAFTS: u64 = 929_1004;
    const TEX_FINAL: u64 = 929_1005;
    const BUF_RB_SHAFTS: u64 = 929_1006;
    const BUF_RB_FINAL: u64 = 929_1007;

    const PSO_OCCLUSION: u64 = 929_1101;
    const PSO_RADIAL: u64 = 929_1102;
    const PSO_COMPOSITE: u64 = 929_1103;

    let (occ_vs_spv, occ_vs_b) = compile_hlsl_stage(
        "entry929_t1_occ_vs.hlsl",
        POS_COLOR_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (occ_ps_spv, occ_ps_b) = compile_hlsl_stage(
        "entry929_t1_occ_ps.hlsl",
        POS_COLOR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (rad_cs_spv, rad_cs_b) = compile_hlsl_stage(
        "entry929_t1_rad_cs.hlsl",
        GODRAYS_RADIAL_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (comp_vs_spv, comp_vs_b) = compile_hlsl_stage(
        "entry929_t1_comp_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (comp_ps_spv, comp_ps_b) = compile_hlsl_stage(
        "entry929_t1_comp_ps.hlsl",
        GODRAYS_ADD_COMPOSITE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_rad_occ = find_binding(&rad_cs_b, &[1], 0);
    let b_rad_out = find_binding(&rad_cs_b, &[10], 0);
    let b_comp_shafts = find_binding(&comp_ps_b, &[1], 0);

    let resources = [
        make_buffer_spec(BUF_OCC_VB, occ_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            TEX_OCCLUSION,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            TEX_SHAFTS,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(TEX_FINAL, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_SHAFTS, RB_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_FINAL, RB_BYTES as u64, false, true),
    ];

    let pso_occ = base_gfx_pso(
        PSO_OCCLUSION,
        occ_vs_spv,
        Some(occ_ps_spv),
        merge_bindings(&[&occ_vs_b, &occ_ps_b]),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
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
        ],
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let pso_rad = D3d12ExecComputePsoSpec {
        id: PSO_RADIAL,
        cs_spirv: rad_cs_spv,
        bindings: rad_cs_b,
    };

    let mut pso_comp = base_gfx_pso(
        PSO_COMPOSITE,
        comp_vs_spv,
        Some(comp_ps_spv),
        merge_bindings(&[&comp_vs_b, &comp_ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );
    // Hardware additive blend: dst = 1 * src + 1 * dst.
    pso_comp.blend_enable[0] = true;
    pso_comp.src_blend[0] = D3D12_BLEND_ONE;
    pso_comp.dst_blend[0] = D3D12_BLEND_ONE;
    pso_comp.blend_op[0] = D3D12_BLEND_OP_ADD;
    pso_comp.src_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_comp.dst_blend_alpha[0] = D3D12_BLEND_ZERO;
    pso_comp.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    let commands = vec![
        // Pass 1: Sun disc + opaque occluder silhouette -> TEX_OCCLUSION
        barrier_cmd(
            TEX_OCCLUSION,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_OCCLUSION,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OCCLUSION, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_OCC_VB, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OCCLUSION,
            bindings: vec![],
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: 16-tap radial volumetric blur compute -> TEX_SHAFTS
        barrier_cmd(
            TEX_OCCLUSION,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_SHAFTS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_RADIAL,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_rad_occ.spirv_binding,
                    kind: b_rad_occ.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_OCCLUSION, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_rad_out.spirv_binding,
                    kind: b_rad_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_SHAFTS,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                },
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        // Pass 3: Additive composite onto twilight sky -> TEX_FINAL
        barrier_cmd(
            TEX_SHAFTS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_FINAL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: sky_color,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_FINAL, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_FS_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_COMPOSITE,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_comp_shafts.spirv_binding,
                kind: b_comp_shafts.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_SHAFTS, 0, 1),
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Readback both TEX_SHAFTS and TEX_FINAL
        barrier_cmd(
            TEX_SHAFTS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_SHAFTS,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: TEX_SHAFTS,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_FINAL,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: TEX_FINAL,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch(
            &resources,
            &[(BUF_OCC_VB, &occ_vb_bytes), (BUF_FS_VB, &fs_vb_bytes)],
            &[(BUF_RB_SHAFTS, RB_BYTES), (BUF_RB_FINAL, RB_BYTES)],
            &[pso_occ, pso_comp],
            &[pso_rad],
            &commands,
            None,
        )
        .unwrap_or_else(|e| {
            panic!(
                "{label} execute_batch failed on `{}`: {e:?}",
                caps.device_name
            )
        });

    let shafts_rb = find_rb(&result.readback_buffers, BUF_RB_SHAFTS);
    let final_rb = find_rb(&result.readback_buffers, BUF_RB_FINAL);

    // Analytical CPU reference matching the Pass 1 + Pass 2 + Pass 3 math.
    let occ_sample = |x: i32, y: i32| -> [f32; 3] {
        let cx = x.clamp(0, (W - 1) as i32) as u32;
        let cy = y.clamp(0, (H - 1) as i32) as u32;
        let in_occluder = (31..56).contains(&cx) && (29..35).contains(&cy);
        let in_sun = (20..44).contains(&cx) && (20..44).contains(&cy);
        if in_occluder {
            [0.0, 0.0, 0.0]
        } else if in_sun {
            [
                unorm8(sun_color[0]) as f32 / 255.0,
                unorm8(sun_color[1]) as f32 / 255.0,
                unorm8(sun_color[2]) as f32 / 255.0,
            ]
        } else {
            [0.0, 0.0, 0.0]
        }
    };

    let mut max_shaft_diff: u8 = 0;
    let mut max_final_diff: u8 = 0;
    for y in 0..H {
        for x in 0..W {
            let mut pos_x = x as f32 + 0.5;
            let mut pos_y = y as f32 + 0.5;
            let dx = (32.0 - pos_x) / 16.0;
            let dy = (32.0 - pos_y) / 16.0;
            let mut accum = [0.0f32; 3];
            let mut illum_decay = 1.0f32;
            for _ in 0..16 {
                let s = occ_sample(pos_x as i32, pos_y as i32);
                accum[0] += s[0] * (illum_decay * 0.14);
                accum[1] += s[1] * (illum_decay * 0.14);
                accum[2] += s[2] * (illum_decay * 0.14);
                illum_decay *= 0.92;
                pos_x += dx;
                pos_y += dy;
            }
            let exp_shaft = [unorm8(accum[0]), unorm8(accum[1]), unorm8(accum[2]), 255];
            let exp_final = [
                unorm8(sky_color[0] + exp_shaft[0] as f32 / 255.0),
                unorm8(sky_color[1] + exp_shaft[1] as f32 / 255.0),
                unorm8(sky_color[2] + exp_shaft[2] as f32 / 255.0),
                255,
            ];
            let got_shaft = read_rgba8(shafts_rb, PITCH_RGBA8, x, y);
            let got_final = read_rgba8(final_rb, PITCH_RGBA8, x, y);
            let sd = max_rgba_diff(got_shaft, exp_shaft);
            let fd = max_rgba_diff(got_final, exp_final);
            max_shaft_diff = max_shaft_diff.max(sd);
            max_final_diff = max_final_diff.max(fd);
            assert!(
                sd <= 2,
                "{label} shafts ({x},{y}) mismatch on `{}`: got={got_shaft:?} exp={exp_shaft:?}",
                caps.device_name
            );
            assert!(
                fd <= 2,
                "{label} final ({x},{y}) mismatch on `{}`: got={got_final:?} exp={exp_final:?}",
                caps.device_name
            );
        }
    }

    let shadow_core_shaft = read_rgba8(shafts_rb, PITCH_RGBA8, 52, 32);
    let shadow_core_final = read_rgba8(final_rb, PITCH_RGBA8, 52, 32);
    let upper_edge_shaft = read_rgba8(shafts_rb, PITCH_RGBA8, 48, 20);
    let lower_edge_shaft = read_rgba8(shafts_rb, PITCH_RGBA8, 48, 43);
    let left_shaft = read_rgba8(shafts_rb, PITCH_RGBA8, 12, 32);
    let sun_core_shaft = read_rgba8(shafts_rb, PITCH_RGBA8, 26, 32);

    eprintln!(
        "[entry929 PASS] {label} on `{}`: shadow_core={shadow_core_shaft:?} upper_edge={upper_edge_shaft:?} lower_edge={lower_edge_shaft:?} left_shaft={left_shaft:?} sun_core={sun_core_shaft:?} max_shaft_diff={max_shaft_diff} max_final_diff={max_final_diff}",
        caps.device_name
    );

    assert_eq!(
        shadow_core_shaft,
        [0, 0, 0, 255],
        "shadow core behind occluder must be completely blocked"
    );
    assert!(
        max_rgba_diff(
            shadow_core_final,
            [
                unorm8(sky_color[0]),
                unorm8(sky_color[1]),
                unorm8(sky_color[2]),
                255
            ]
        ) <= 1,
        "shadow core final must remain twilight sky: {shadow_core_final:?}"
    );
    assert!(
        upper_edge_shaft[0] >= 80 && upper_edge_shaft[0] > upper_edge_shaft[2],
        "upper occluder-edge shaft must be bright warm gold: {upper_edge_shaft:?}"
    );
    assert!(
        lower_edge_shaft[0] >= 80 && lower_edge_shaft[0] > lower_edge_shaft[2],
        "lower occluder-edge shaft must be bright warm gold: {lower_edge_shaft:?}"
    );
    assert!(
        left_shaft[0] >= 120 && sun_core_shaft[0] >= 240,
        "unoccluded left shaft ({left_shaft:?}) and sun core ({sun_core_shaft:?}) must be bright"
    );

    let all_res = [
        BUF_OCC_VB,
        BUF_FS_VB,
        TEX_OCCLUSION,
        TEX_SHAFTS,
        TEX_FINAL,
        BUF_RB_SHAFTS,
        BUF_RB_FINAL,
    ];
    cleanup_and_check_leaks(&mut exec, &all_res, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: 3-Slot Multi-Stream VB + InstanceDataStepRate 1 & 2
// ============================================================================

const MULTISTREAM_3VB_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos      : POSITION;
    float4 vcolor   : COLOR0;
    float4 instOff  : TEXCOORD0;
    float4 instTint : COLOR1;
    uint   iid      : SV_InstanceID;
};

struct VsOut {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

VsOut main(VsIn inp) {
    VsOut o;
    float col_x = float(inp.iid) * 0.5;
    o.pos = float4(inp.pos.x + col_x + inp.instOff.x, inp.pos.y + inp.instOff.y, inp.pos.z, 1.0);
    o.color = float4(inp.vcolor.rgb * inp.instTint.rgb, 1.0);
    return o;
}
"#;

#[test]
fn entry929_3slot_multistream_vb_instance_step_rate_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "3slot_multistream_vb_instance_step_rate";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH_RGBA8 * H) as usize;

    // Slot 0: Per-vertex local quad covering pixel [2..14, 4..28] in column 0.
    // NDC: x in [-1 + 2/32, -1 + 14/32] = [-0.9375, -0.5625]
    //      y in [1 - 4/32, 1 - 28/32] = [0.875, 0.125]
    let nx0 = (2.0f32 / W as f32) * 2.0 - 1.0;
    let nx1 = (14.0f32 / W as f32) * 2.0 - 1.0;
    let ny0 = 1.0 - (4.0f32 / H as f32) * 2.0;
    let ny1 = 1.0 - (28.0f32 / H as f32) * 2.0;
    let slot0_pos: [[f32; 4]; 6] = [
        // Triangle 0 (upper-left half)
        [nx0, ny0, 0.5, 1.0],
        [nx1, ny0, 0.5, 1.0],
        [nx0, ny1, 0.5, 1.0],
        // Triangle 1 (lower-right half)
        [nx1, ny0, 0.5, 1.0],
        [nx1, ny1, 0.5, 1.0],
        [nx0, ny1, 0.5, 1.0],
    ];
    let mut slot0_flat = Vec::with_capacity(24);
    for v in slot0_pos {
        slot0_flat.extend_from_slice(&v);
    }
    let vb0_bytes = f32s_to_bytes(&slot0_flat);

    // Slot 1: Per-vertex shading factor (1.0 on upper-left triangle, 0.5 on lower-right triangle).
    let slot1_vcol: [[f32; 4]; 6] = [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.5, 0.5, 0.5, 1.0],
        [0.5, 0.5, 0.5, 1.0],
        [0.5, 0.5, 0.5, 1.0],
    ];
    let mut slot1_flat = Vec::with_capacity(24);
    for v in slot1_vcol {
        slot1_flat.extend_from_slice(&v);
    }
    let vb1_bytes = f32s_to_bytes(&slot1_flat);

    // Slot 2 (Draw 1, step_rate = 1): 4 distinct instance tints in top row (y_off = 0.0).
    let step1_tints: [[f32; 4]; 4] = [
        [1.0, 0.2, 0.2, 1.0], // inst 0: red
        [0.2, 1.0, 0.2, 1.0], // inst 1: green
        [0.2, 0.4, 1.0, 1.0], // inst 2: blue
        [1.0, 0.9, 0.2, 1.0], // inst 3: yellow
    ];
    let mut vb2_step1_flat = Vec::with_capacity(32);
    for tint in step1_tints {
        vb2_step1_flat.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);
        vb2_step1_flat.extend_from_slice(&tint);
    }
    let vb2_step1_bytes = f32s_to_bytes(&vb2_step1_flat);

    // Slot 2 (Draw 2, step_rate = 2): shifted down by -1.0 in NDC (32 px -> y in [36..60]).
    // Instances 0 & 1 both read entry 0 (cyan); instances 2 & 3 both read entry 1 (magenta).
    let step2_tints: [[f32; 4]; 4] = [
        [0.2, 1.0, 1.0, 1.0], // entry 0 (instances 0 & 1): cyan
        [1.0, 0.2, 1.0, 1.0], // entry 1 (instances 2 & 3): magenta
        [1.0, 0.5, 0.0, 1.0], // entry 2 (unused under step_rate = 2): orange
        [1.0, 1.0, 1.0, 1.0], // entry 3 (unused under step_rate = 2): white
    ];
    let mut vb2_step2_flat = Vec::with_capacity(32);
    for tint in step2_tints {
        vb2_step2_flat.extend_from_slice(&[0.0, -1.0, 0.0, 0.0]);
        vb2_step2_flat.extend_from_slice(&tint);
    }
    let vb2_step2_bytes = f32s_to_bytes(&vb2_step2_flat);

    const BUF_VB0_POS: u64 = 929_2001;
    const BUF_VB1_VCOL: u64 = 929_2002;
    const BUF_VB2_STEP1: u64 = 929_2003;
    const BUF_VB2_STEP2: u64 = 929_2004;
    const TEX_OUT: u64 = 929_2005;
    const BUF_RB: u64 = 929_2006;

    const PSO_STEP1: u64 = 929_2101;
    const PSO_STEP2: u64 = 929_2102;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry929_t2_vs.hlsl",
        MULTISTREAM_3VB_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry929_t2_ps.hlsl",
        POS_COLOR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let make_step_pso = |pso_id: u64, step_rate: u32| {
        base_gfx_pso(
            pso_id,
            vs_spv.clone(),
            Some(ps_spv.clone()),
            merge_bindings(&[&vs_b, &ps_b]),
            vec![
                ("POSITION".to_string(), 0, 0),
                ("COLOR".to_string(), 0, 1),
                ("TEXCOORD".to_string(), 0, 2),
                ("COLOR".to_string(), 1, 3),
            ],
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
                    input_slot: 1,
                    aligned_byte_offset: 0,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
                D3d12ExecInputElement {
                    semantic_name: "TEXCOORD".to_string(),
                    semantic_index: 0,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    input_slot: 2,
                    aligned_byte_offset: 0,
                    input_slot_class: 1,
                    instance_data_step_rate: step_rate,
                },
                D3d12ExecInputElement {
                    semantic_name: "COLOR".to_string(),
                    semantic_index: 1,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    input_slot: 2,
                    aligned_byte_offset: 16,
                    input_slot_class: 1,
                    instance_data_step_rate: step_rate,
                },
            ],
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            0,
        )
    };

    let pso_step1 = make_step_pso(PSO_STEP1, 1);
    let pso_step2 = make_step_pso(PSO_STEP2, 2);

    let resources = [
        make_buffer_spec(BUF_VB0_POS, vb0_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VB1_VCOL, vb1_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VB2_STEP1, vb2_step1_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VB2_STEP2, vb2_step2_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB, RB_BYTES as u64, false, true),
    ];

    let commands = vec![
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Draw 1: 3 simultaneous VB slots with InstanceDataStepRate = 1
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![
                (BUF_VB0_POS, 0, 16),
                (BUF_VB1_VCOL, 0, 16),
                (BUF_VB2_STEP1, 0, 32),
            ],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STEP1,
            bindings: vec![],
            vertex_count: 6,
            instance_count: 4,
            first_vertex: 0,
            first_instance: 0,
        },
        // Draw 2: Swap Slot 2 to step_rate = 2 instance buffer
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 2,
            views: vec![(BUF_VB2_STEP2, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STEP2,
            bindings: vec![],
            vertex_count: 6,
            instance_count: 4,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch(
            &resources,
            &[
                (BUF_VB0_POS, &vb0_bytes),
                (BUF_VB1_VCOL, &vb1_bytes),
                (BUF_VB2_STEP1, &vb2_step1_bytes),
                (BUF_VB2_STEP2, &vb2_step2_bytes),
            ],
            &[(BUF_RB, RB_BYTES)],
            &[pso_step1, pso_step2],
            &[],
            &commands,
            None,
        )
        .unwrap_or_else(|e| {
            panic!(
                "{label} execute_batch failed on `{}`: {e:?}",
                caps.device_name
            )
        });

    let rb = find_rb(&result.readback_buffers, BUF_RB);
    let mut max_diff: u8 = 0;

    for inst in 0..4u32 {
        let base_x = inst * 16;
        // Upper row (step_rate = 1): sample upper-left triangle (1.0x) and lower-right triangle (0.5x).
        let t1 = step1_tints[inst as usize];
        let exp_s1_hi = [unorm8(t1[0]), unorm8(t1[1]), unorm8(t1[2]), 255];
        let exp_s1_lo = [
            unorm8(t1[0] * 0.5),
            unorm8(t1[1] * 0.5),
            unorm8(t1[2] * 0.5),
            255,
        ];
        let got_s1_hi = read_rgba8(rb, PITCH_RGBA8, base_x + 4, 8);
        let got_s1_lo = read_rgba8(rb, PITCH_RGBA8, base_x + 11, 24);
        let d1_hi = max_rgba_diff(got_s1_hi, exp_s1_hi);
        let d1_lo = max_rgba_diff(got_s1_lo, exp_s1_lo);
        max_diff = max_diff.max(d1_hi).max(d1_lo);
        assert!(
            d1_hi <= 1,
            "{label} step1 inst={inst} upper-left mismatch on `{}`: got={got_s1_hi:?} exp={exp_s1_hi:?}",
            caps.device_name
        );
        assert!(
            d1_lo <= 1,
            "{label} step1 inst={inst} lower-right mismatch on `{}`: got={got_s1_lo:?} exp={exp_s1_lo:?}",
            caps.device_name
        );

        // Lower row (step_rate = 2): pair (0, 1) -> entry 0 (cyan), pair (2, 3) -> entry 1 (magenta).
        let t2 = step2_tints[(inst / 2) as usize];
        let exp_s2_hi = [unorm8(t2[0]), unorm8(t2[1]), unorm8(t2[2]), 255];
        let exp_s2_lo = [
            unorm8(t2[0] * 0.5),
            unorm8(t2[1] * 0.5),
            unorm8(t2[2] * 0.5),
            255,
        ];
        let got_s2_hi = read_rgba8(rb, PITCH_RGBA8, base_x + 4, 40);
        let got_s2_lo = read_rgba8(rb, PITCH_RGBA8, base_x + 11, 56);
        let d2_hi = max_rgba_diff(got_s2_hi, exp_s2_hi);
        let d2_lo = max_rgba_diff(got_s2_lo, exp_s2_lo);
        max_diff = max_diff.max(d2_hi).max(d2_lo);
        assert!(
            d2_hi <= 1,
            "{label} step2 inst={inst} upper-left mismatch on `{}`: got={got_s2_hi:?} exp={exp_s2_hi:?}",
            caps.device_name
        );
        assert!(
            d2_lo <= 1,
            "{label} step2 inst={inst} lower-right mismatch on `{}`: got={got_s2_lo:?} exp={exp_s2_lo:?}",
            caps.device_name
        );
    }

    // Confirm background outside instances stayed black.
    assert_eq!(read_rgba8(rb, PITCH_RGBA8, 0, 0), [0, 0, 0, 255]);
    assert_eq!(read_rgba8(rb, PITCH_RGBA8, 32, 32), [0, 0, 0, 255]);

    eprintln!(
        "[entry929 PASS] {label} on `{}`: 4x step_rate=1 + 4x step_rate=2 (pairs share cyan/magenta), per-vertex Slot 1 1.0x/0.5x verified, max_diff={max_diff}",
        caps.device_name
    );

    let all_res = [
        BUF_VB0_POS,
        BUF_VB1_VCOL,
        BUF_VB2_STEP1,
        BUF_VB2_STEP2,
        TEX_OUT,
        BUF_RB,
    ];
    cleanup_and_check_leaks(&mut exec, &all_res, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Forward+ Tiled Bitmask Light Culling (InterlockedOr)
// ============================================================================

const FORWARDPLUS_CULL_CS_HLSL: &str = r#"
struct PointLight {
    float2 pos_px;
    float  radius_px;
    float  intensity;
    float3 color;
    float  pad;
};

StructuredBuffer<PointLight> gLights    : register(t0);
RWStructuredBuffer<uint>     gTileMasks : register(u0);

[numthreads(8, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint3 local_id : SV_GroupThreadID) {
    uint tx = group_id.x;
    uint ty = group_id.y;
    uint light_idx = local_id.x;
    if (tx >= 8u || ty >= 8u || light_idx >= 8u) {
        return;
    }

    float2 tile_min = float2(float(tx * 8u), float(ty * 8u));
    float2 tile_max = tile_min + float2(8.0, 8.0);
    PointLight L = gLights[light_idx];

    float2 closest = clamp(L.pos_px, tile_min, tile_max);
    float2 d = L.pos_px - closest;
    if (dot(d, d) <= L.radius_px * L.radius_px) {
        uint tile_idx = ty * 8u + tx;
        InterlockedOr(gTileMasks[tile_idx], (1u << light_idx));
    }
}
"#;

const FORWARDPLUS_SHADE_PS_HLSL: &str = r#"
struct PointLight {
    float2 pos_px;
    float  radius_px;
    float  intensity;
    float3 color;
    float  pad;
};

StructuredBuffer<PointLight> gLights    : register(t0);
StructuredBuffer<uint>       gTileMasks : register(t1);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    uint px = uint(inp.pos.x);
    uint py = uint(inp.pos.y);
    uint tx = min(px / 8u, 7u);
    uint ty = min(py / 8u, 7u);
    uint mask = gTileMasks[ty * 8u + tx];

    float2 p = float2(float(px) + 0.5, float(py) + 0.5);
    float3 accum = float3(0.05, 0.05, 0.07);

    for (uint i = 0u; i < 8u; ++i) {
        if ((mask & (1u << i)) != 0u) {
            PointLight L = gLights[i];
            float dist = length(p - L.pos_px);
            float att = saturate(1.0 - dist / L.radius_px);
            accum += L.color * (att * att * L.intensity);
        }
    }

    return float4(saturate(accum), 1.0);
}
"#;

#[derive(Clone, Copy)]
struct CpuPointLight {
    pos_px: [f32; 2],
    radius_px: f32,
    intensity: f32,
    color: [f32; 3],
}

#[test]
fn entry929_forwardplus_tiled_bitmask_light_culling_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "forwardplus_tiled_bitmask_light_culling";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const TILES_X: u32 = 8;
    const TILES_Y: u32 = 8;
    const NUM_TILES: usize = (TILES_X * TILES_Y) as usize;
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);
    const RB_IMG_BYTES: usize = (PITCH_RGBA8 * H) as usize;

    // 8 colored point lights covering distinct tiles and overlapping in central/corner clusters,
    // leaving bottom-right tile (7, 7) completely unlit (mask == 0).
    let lights: [CpuPointLight; 8] = [
        CpuPointLight {
            pos_px: [12.0, 12.0],
            radius_px: 14.0,
            intensity: 0.90,
            color: [1.0, 0.15, 0.10],
        },
        CpuPointLight {
            pos_px: [20.0, 14.0],
            radius_px: 14.0,
            intensity: 0.85,
            color: [0.10, 0.95, 0.20],
        },
        CpuPointLight {
            pos_px: [16.0, 22.0],
            radius_px: 13.0,
            intensity: 0.85,
            color: [0.15, 0.30, 1.0],
        },
        CpuPointLight {
            pos_px: [48.0, 12.0],
            radius_px: 12.0,
            intensity: 0.90,
            color: [1.0, 0.85, 0.10],
        },
        CpuPointLight {
            pos_px: [12.0, 48.0],
            radius_px: 12.0,
            intensity: 0.85,
            color: [0.10, 0.95, 0.95],
        },
        CpuPointLight {
            pos_px: [32.0, 32.0],
            radius_px: 15.0,
            intensity: 0.80,
            color: [0.95, 0.20, 0.90],
        },
        CpuPointLight {
            pos_px: [38.0, 36.0],
            radius_px: 13.0,
            intensity: 0.75,
            color: [1.0, 0.50, 0.10],
        },
        CpuPointLight {
            pos_px: [30.0, 52.0],
            radius_px: 10.0,
            intensity: 0.90,
            color: [0.60, 0.90, 0.25],
        },
    ];

    let mut light_floats = Vec::with_capacity(8 * 8);
    for l in lights {
        light_floats.extend_from_slice(&[
            l.pos_px[0],
            l.pos_px[1],
            l.radius_px,
            l.intensity,
            l.color[0],
            l.color[1],
            l.color[2],
            0.0,
        ]);
    }
    let lights_bytes = f32s_to_bytes(&light_floats);
    let fs_vb_bytes = fullscreen_quad_pos_bytes();

    const BUF_FS_VB: u64 = 929_3001;
    const BUF_LIGHTS: u64 = 929_3002;
    const BUF_TILE_MASKS: u64 = 929_3003;
    const TEX_FINAL: u64 = 929_3004;
    const BUF_RB_MASKS: u64 = 929_3005;
    const BUF_RB_FINAL: u64 = 929_3006;

    const PSO_CULL: u64 = 929_3101;
    const PSO_SHADE: u64 = 929_3102;

    let (cull_cs_spv, cull_cs_b) = compile_hlsl_stage(
        "entry929_t3_cull_cs.hlsl",
        FORWARDPLUS_CULL_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (shade_vs_spv, shade_vs_b) = compile_hlsl_stage(
        "entry929_t3_shade_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (shade_ps_spv, shade_ps_b) = compile_hlsl_stage(
        "entry929_t3_shade_ps.hlsl",
        FORWARDPLUS_SHADE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cull_lights = find_binding(&cull_cs_b, &[2], 0);
    let b_cull_masks = find_binding(&cull_cs_b, &[4], 0);
    let b_shade_lights = find_binding(&shade_ps_b, &[2], 0);
    let b_shade_masks = find_binding(&shade_ps_b, &[2], 1);

    let mask_buf_bytes = (NUM_TILES * 4) as u64;
    let resources = [
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_LIGHTS, lights_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_TILE_MASKS, mask_buf_bytes, false, false),
        make_tex2d_spec(TEX_FINAL, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_MASKS, mask_buf_bytes, false, true),
        make_buffer_spec(BUF_RB_FINAL, RB_IMG_BYTES as u64, false, true),
    ];

    let pso_cull = D3d12ExecComputePsoSpec {
        id: PSO_CULL,
        cs_spirv: cull_cs_spv,
        bindings: cull_cs_b,
    };

    let pso_shade = base_gfx_pso(
        PSO_SHADE,
        shade_vs_spv,
        Some(shade_ps_spv),
        merge_bindings(&[&shade_vs_b, &shade_ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let commands = vec![
        // Zero-initialize tile bitmask buffer before InterlockedOr pass.
        barrier_cmd(
            BUF_TILE_MASKS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::FillBuffer {
            dst_id: BUF_TILE_MASKS,
            dst_offset: 0,
            num_bytes: mask_buf_bytes,
            pattern: vec![0, 0, 0, 0],
        },
        barrier_cmd(
            BUF_TILE_MASKS,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Pass 1: Compute tiled bitmask light culling via InterlockedOr
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CULL,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cull_lights.spirv_binding,
                    kind: b_cull_lights.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_LIGHTS,
                        offset: 0,
                        size: lights_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cull_masks.spirv_binding,
                    kind: b_cull_masks.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_TILE_MASKS,
                        offset: 0,
                        size: mask_buf_bytes,
                    },
                },
            ],
            x: TILES_X,
            y: TILES_Y,
            z: 1,
        },
        // Pass 2: Forward+ graphics lighting pass reading tile bitmasks
        barrier_cmd(
            BUF_TILE_MASKS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_FINAL, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_FS_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SHADE,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_shade_lights.spirv_binding,
                    kind: b_shade_lights.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_LIGHTS,
                        offset: 0,
                        size: lights_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_shade_masks.spirv_binding,
                    kind: b_shade_masks.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_TILE_MASKS,
                        offset: 0,
                        size: mask_buf_bytes,
                    },
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Readback tile bitmasks and shaded image
        barrier_cmd(
            BUF_TILE_MASKS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_MASKS,
            dst_offset: 0,
            src_id: BUF_TILE_MASKS,
            src_offset: 0,
            num_bytes: mask_buf_bytes,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_FINAL,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: TEX_FINAL,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch(
            &resources,
            &[(BUF_FS_VB, &fs_vb_bytes), (BUF_LIGHTS, &lights_bytes)],
            &[
                (BUF_RB_MASKS, mask_buf_bytes as usize),
                (BUF_RB_FINAL, RB_IMG_BYTES),
            ],
            &[pso_shade],
            &[pso_cull],
            &commands,
            None,
        )
        .unwrap_or_else(|e| {
            panic!(
                "{label} execute_batch failed on `{}`: {e:?}",
                caps.device_name
            )
        });

    let masks_rb = find_rb(&result.readback_buffers, BUF_RB_MASKS);
    let final_rb = find_rb(&result.readback_buffers, BUF_RB_FINAL);

    let mut exp_masks = [0u32; NUM_TILES];
    let mut multi_light_tiles = 0u32;
    let mut empty_tiles = 0u32;
    let mut union_bits = 0u32;

    for ty in 0..TILES_Y {
        for tx in 0..TILES_X {
            let tile_idx = (ty * TILES_X + tx) as usize;
            let min_x = (tx * 8) as f32;
            let min_y = (ty * 8) as f32;
            let max_x = min_x + 8.0;
            let max_y = min_y + 8.0;
            let mut m = 0u32;
            for (i, l) in lights.iter().enumerate() {
                let cx = l.pos_px[0].clamp(min_x, max_x);
                let cy = l.pos_px[1].clamp(min_y, max_y);
                let dx = l.pos_px[0] - cx;
                let dy = l.pos_px[1] - cy;
                if dx * dx + dy * dy <= l.radius_px * l.radius_px {
                    m |= 1u32 << i;
                }
            }
            exp_masks[tile_idx] = m;
            let got =
                u32::from_le_bytes(masks_rb[tile_idx * 4..tile_idx * 4 + 4].try_into().unwrap());
            assert_eq!(
                got, m,
                "{label} tile ({tx},{ty}) bitmask mismatch on `{}`: got=0x{got:02x} exp=0x{m:02x}",
                caps.device_name
            );
            union_bits |= got;
            if got == 0 {
                empty_tiles += 1;
            } else if got.count_ones() >= 2 {
                multi_light_tiles += 1;
            }
        }
    }

    assert_eq!(
        union_bits, 0xFF,
        "all 8 light bits must be active across the tile grid"
    );
    assert!(
        multi_light_tiles >= 8,
        "expected >= 8 multi-light overlap tiles, got {multi_light_tiles}"
    );
    assert!(
        empty_tiles >= 4,
        "expected >= 4 unlit tiles, got {empty_tiles}"
    );
    assert_eq!(
        exp_masks[7 * 8 + 7],
        0,
        "bottom-right tile (7, 7) must have zero lights"
    );

    let mut max_diff: u8 = 0;
    for y in 0..H {
        for x in 0..W {
            let tile_idx = ((y / 8) * TILES_X + (x / 8)) as usize;
            let mask = exp_masks[tile_idx];
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let mut accum = [0.05f32, 0.05, 0.07];
            for (i, l) in lights.iter().enumerate() {
                if (mask & (1u32 << i)) != 0 {
                    let dx = px - l.pos_px[0];
                    let dy = py - l.pos_px[1];
                    let dist = (dx * dx + dy * dy).sqrt();
                    let att = (1.0 - dist / l.radius_px).clamp(0.0, 1.0);
                    let w = att * att * l.intensity;
                    accum[0] += l.color[0] * w;
                    accum[1] += l.color[1] * w;
                    accum[2] += l.color[2] * w;
                }
            }
            let exp_px = [unorm8(accum[0]), unorm8(accum[1]), unorm8(accum[2]), 255];
            let got_px = read_rgba8(final_rb, PITCH_RGBA8, x, y);
            let d = max_rgba_diff(got_px, exp_px);
            max_diff = max_diff.max(d);
            assert!(
                d <= 1,
                "{label} pixel ({x},{y}) mismatch on `{}`: got={got_px:?} exp={exp_px:?}",
                caps.device_name
            );
        }
    }

    let triple_tile_mask = exp_masks[2 * 8 + 2];
    let triple_px = read_rgba8(final_rb, PITCH_RGBA8, 17, 17);
    let unlit_px = read_rgba8(final_rb, PITCH_RGBA8, 60, 60);
    eprintln!(
        "[entry929 PASS] {label} on `{}`: 64/64 tile masks exact (multi={multi_light_tiles}, empty={empty_tiles}, tile(2,2)=0x{triple_tile_mask:02x}), 4096/4096 px max_diff={max_diff} triple_px={triple_px:?} unlit_px={unlit_px:?}",
        caps.device_name
    );

    let all_res = [
        BUF_FS_VB,
        BUF_LIGHTS,
        BUF_TILE_MASKS,
        TEX_FINAL,
        BUF_RB_MASKS,
        BUF_RB_FINAL,
    ];
    cleanup_and_check_leaks(&mut exec, &all_res, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Texture3D Sub-Box Copy + R16G16_FLOAT Velocity Motion Blur
// ============================================================================

const VOL_BG_MRT_PS_HLSL: &str = r#"
Texture3D<float4> gVolume : register(t0);

struct PsIn {
    float4 pos : SV_Position;
};

struct MrtOut {
    float4 color : SV_Target0;
    float2 vel   : SV_Target1;
};

MrtOut main(PsIn inp) {
    uint px = min(uint(inp.pos.x), 63u);
    uint py = min(uint(inp.pos.y), 63u);
    // Map 64x64 into 4 horizontal 16x64 bands corresponding to Texture3D slices z = 0..3.
    int vz = int(px / 16u);
    int vx = int(px % 16u);
    int vy = int(py / 4u);
    MrtOut o;
    o.color = gVolume.Load(int4(vx, vy, vz, 0));
    o.vel = float2(0.0, 0.0);
    return o;
}
"#;

const MOVING_OBJ_MRT_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

struct MrtOut {
    float4 color : SV_Target0;
    float2 vel   : SV_Target1;
};

MrtOut main(PsIn inp) {
    MrtOut o;
    o.color = inp.color;
    // Rightward motion vector (+8.0 px in X, 0.0 px in Y) stored in R16G16_FLOAT.
    o.vel = float2(8.0, 0.0);
    return o;
}
"#;

const MOTION_BLUR_GATHER_PS_HLSL: &str = r#"
Texture2D<float4> gScene    : register(t0);
Texture2D<float2> gVelocity : register(t1);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    float2 vel = gVelocity.Load(int3(p, 0));

    float3 accum = float3(0.0, 0.0, 0.0);
    for (int i = 0; i < 8; ++i) {
        float t = float(i) / 7.0;
        float2 sp_f = float2(float(p.x), float(p.y)) - vel * t;
        int2 sp = clamp(int2(round(sp_f)), int2(0, 0), int2(63, 63));
        accum += gScene.Load(int3(sp, 0)).rgb;
    }

    return float4(accum / 8.0, 1.0);
}
"#;

fn pack_tex3d_upload(
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
    fill_fn: impl Fn(u32, u32, u32) -> [u8; 4],
) -> Vec<u8> {
    let slice_bytes = (row_pitch * height) as usize;
    let mut out = vec![0u8; slice_bytes * depth as usize];
    for z in 0..depth {
        for y in 0..height {
            for x in 0..width {
                let off = z as usize * slice_bytes + (y * row_pitch + x * 4) as usize;
                let px = fill_fn(x, y, z);
                out[off..off + 4].copy_from_slice(&px);
            }
        }
    }
    out
}

#[test]
fn entry929_texture3d_subbox_copy_r16g16f_motion_blur_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "texture3d_subbox_copy_r16g16f_motion_blur";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const VOL_W: u32 = 16;
    const VOL_H: u32 = 16;
    const VOL_D: u32 = 4;

    const PITCH_VOL_FULL: u32 = aligned_pitch(VOL_W * 4);
    const PITCH_VOL_MID: u32 = aligned_pitch(8 * 4);
    const PITCH_VOL_SRC: u32 = aligned_pitch(4 * 4);
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);
    const PITCH_RG16F: u32 = aligned_pitch(W * 4);
    const RB_RGBA8_BYTES: usize = (PITCH_RGBA8 * H) as usize;
    const RB_RG16F_BYTES: usize = (PITCH_RG16F * H) as usize;

    // 1. Base 16x16x4 volume fill: distinct per-slice cool slate-blue tint.
    let vol_base_bytes = pack_tex3d_upload(VOL_W, VOL_H, VOL_D, PITCH_VOL_FULL, |_x, _y, z| {
        [
            24 + (z as u8) * 16,
            48 + (z as u8) * 12,
            96 + (z as u8) * 20,
            255,
        ]
    });
    // 2. Sub-box upload 8x8x2 -> dst (4, 4, 1) covering slices z = 1..2 with warm gold.
    let vol_mid_bytes = pack_tex3d_upload(8, 8, 2, PITCH_VOL_MID, |_x, _y, z| {
        [220, 170 + (z as u8) * 20, 40, 255]
    });
    // 3. Source 4x4x2 Texture3D -> CopyTextureToTextureRegion into dst (8, 8, 2) covering z = 2..3 with cyan-emerald.
    let vol_src_bytes = pack_tex3d_upload(4, 4, 2, PITCH_VOL_SRC, |_x, _y, z| {
        [30, 210, 180 + (z as u8) * 30, 255]
    });

    // Moving object quad [24..40, 24..40] in bright coral-red.
    let obj_color = [1.0f32, 0.25, 0.15, 1.0];
    let mut obj_verts = Vec::new();
    push_pixel_quad_pos_attr(&mut obj_verts, [W, H], [24, 24, 40, 40], 0.5, obj_color);
    let obj_vb_bytes = f32s_to_bytes(&obj_verts);
    let fs_vb_bytes = fullscreen_quad_pos_bytes();

    const BUF_FS_VB: u64 = 929_4001;
    const BUF_OBJ_VB: u64 = 929_4002;
    const BUF_VOL_BASE: u64 = 929_4003;
    const BUF_VOL_MID: u64 = 929_4004;
    const BUF_VOL_SRC: u64 = 929_4005;
    const TEX_VOL_SRC: u64 = 929_4006;
    const TEX_VOL_LUT: u64 = 929_4007;
    const TEX_SCENE: u64 = 929_4008;
    const TEX_VELOCITY: u64 = 929_4009;
    const TEX_BLURRED: u64 = 929_4010;
    const BUF_RB_SCENE: u64 = 929_4011;
    const BUF_RB_VEL: u64 = 929_4012;
    const BUF_RB_BLUR: u64 = 929_4013;

    const PSO_BG_MRT: u64 = 929_4101;
    const PSO_OBJ_MRT: u64 = 929_4102;
    const PSO_BLUR: u64 = 929_4103;

    let (fs_vs_spv, fs_vs_b) = compile_hlsl_stage(
        "entry929_t4_fs_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (bg_ps_spv, bg_ps_b) = compile_hlsl_stage(
        "entry929_t4_bg_ps.hlsl",
        VOL_BG_MRT_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (obj_vs_spv, obj_vs_b) = compile_hlsl_stage(
        "entry929_t4_obj_vs.hlsl",
        POS_COLOR_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (obj_ps_spv, obj_ps_b) = compile_hlsl_stage(
        "entry929_t4_obj_ps.hlsl",
        MOVING_OBJ_MRT_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (blur_ps_spv, blur_ps_b) = compile_hlsl_stage(
        "entry929_t4_blur_ps.hlsl",
        MOTION_BLUR_GATHER_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_bg_vol = find_binding(&bg_ps_b, &[1], 0);
    let b_blur_scene = find_binding(&blur_ps_b, &[1], 0);
    let b_blur_vel = find_binding(&blur_ps_b, &[1], 1);

    let resources = [
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_OBJ_VB, obj_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VOL_BASE, vol_base_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VOL_MID, vol_mid_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_VOL_SRC, vol_src_bytes.len() as u64, true, false),
        make_tex3d_spec(TEX_VOL_SRC, 4, 4, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_tex3d_spec(
            TEX_VOL_LUT,
            VOL_W,
            VOL_H,
            VOL_D,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_tex2d_spec(TEX_SCENE, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(TEX_VELOCITY, W, H, 1, DXGI_FORMAT_R16G16_FLOAT, false, true),
        make_tex2d_spec(
            TEX_BLURRED,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_RB_SCENE, RB_RGBA8_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_VEL, RB_RG16F_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_BLUR, RB_RGBA8_BYTES as u64, false, true),
    ];

    let pso_bg = base_gfx_pso(
        PSO_BG_MRT,
        fs_vs_spv.clone(),
        Some(bg_ps_spv),
        merge_bindings(&[&fs_vs_b, &bg_ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        &[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16_FLOAT],
        0,
    );

    let pso_obj = base_gfx_pso(
        PSO_OBJ_MRT,
        obj_vs_spv,
        Some(obj_ps_spv),
        merge_bindings(&[&obj_vs_b, &obj_ps_b]),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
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
        ],
        &[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16_FLOAT],
        0,
    );

    let pso_blur = base_gfx_pso(
        PSO_BLUR,
        fs_vs_spv,
        Some(blur_ps_spv),
        merge_bindings(&[&fs_vs_b, &blur_ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let commands = vec![
        // Populate TEX_VOL_LUT via CopyBufferToTexture (full + sub-box) and CopyTextureToTextureRegion (sub-box).
        barrier_cmd(
            TEX_VOL_LUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            TEX_VOL_SRC,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_VOL_LUT,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_VOL_BASE,
            src_offset: 0,
            row_pitch: PITCH_VOL_FULL,
            width: VOL_W,
            height: VOL_H,
            depth: VOL_D,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_VOL_LUT,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 4,
            dst_y: 4,
            dst_z: 1,
            src_buf_id: BUF_VOL_MID,
            src_offset: 0,
            row_pitch: PITCH_VOL_MID,
            width: 8,
            height: 8,
            depth: 2,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_VOL_SRC,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_VOL_SRC,
            src_offset: 0,
            row_pitch: PITCH_VOL_SRC,
            width: 4,
            height: 4,
            depth: 2,
        },
        barrier_cmd(
            TEX_VOL_SRC,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: TEX_VOL_LUT,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [8, 8, 2],
            src_id: TEX_VOL_SRC,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0, 0],
            extent: [4, 4, 2],
        },
        barrier_cmd(
            TEX_VOL_LUT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        // Pass 1 (MRT): Render Texture3D-backed static background + moving object into Scene + Velocity.
        barrier_cmd(
            TEX_SCENE,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            TEX_VELOCITY,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(TEX_SCENE, 0),
                D3d12ExecRenderTarget::mip(TEX_VELOCITY, 0),
            ],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_FS_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BG_MRT,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_bg_vol.spirv_binding,
                kind: b_bg_vol.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: TEX_VOL_LUT,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: 0,
                    view_dimension: 8, // D3D12_SRV_DIMENSION_TEXTURE3D
                    shader_4_component_mapping: 0x1688,
                    first_array_slice: 0,
                    array_size: 1,
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_OBJ_VB, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OBJ_MRT,
            bindings: vec![],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Pass 2: Directional motion-blur gather along R16G16_FLOAT velocity vector.
        barrier_cmd(
            TEX_SCENE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_VELOCITY,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_BLURRED,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_BLURRED, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_FS_VB, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BLUR,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_blur_scene.spirv_binding,
                    kind: b_blur_scene.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_SCENE, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_blur_vel.spirv_binding,
                    kind: b_blur_vel.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_VELOCITY, 0, 1),
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Readback Scene, Velocity, and Blurred output.
        barrier_cmd(
            TEX_SCENE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_VELOCITY,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_BLURRED,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_SCENE,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: TEX_SCENE,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_VEL,
            dst_offset: 0,
            row_pitch: PITCH_RG16F,
            width: W,
            height: H,
            src_tex_id: TEX_VELOCITY,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_BLUR,
            dst_offset: 0,
            row_pitch: PITCH_RGBA8,
            width: W,
            height: H,
            src_tex_id: TEX_BLURRED,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch(
            &resources,
            &[
                (BUF_FS_VB, &fs_vb_bytes),
                (BUF_OBJ_VB, &obj_vb_bytes),
                (BUF_VOL_BASE, &vol_base_bytes),
                (BUF_VOL_MID, &vol_mid_bytes),
                (BUF_VOL_SRC, &vol_src_bytes),
            ],
            &[
                (BUF_RB_SCENE, RB_RGBA8_BYTES),
                (BUF_RB_VEL, RB_RG16F_BYTES),
                (BUF_RB_BLUR, RB_RGBA8_BYTES),
            ],
            &[pso_bg, pso_obj, pso_blur],
            &[],
            &commands,
            None,
        )
        .unwrap_or_else(|e| {
            panic!(
                "{label} execute_batch failed on `{}`: {e:?}",
                caps.device_name
            )
        });

    let scene_rb = find_rb(&result.readback_buffers, BUF_RB_SCENE);
    let vel_rb = find_rb(&result.readback_buffers, BUF_RB_VEL);
    let blur_rb = find_rb(&result.readback_buffers, BUF_RB_BLUR);

    // Build expected Texture3D LUT and Pass 1 scene/velocity buffers on CPU.
    let expected_vol_voxel = |vx: u32, vy: u32, vz: u32| -> [u8; 4] {
        // Region 3 (CopyTextureToTextureRegion): [8..12, 8..12, 2..4]
        if (8..12).contains(&vx) && (8..12).contains(&vy) && (2..4).contains(&vz) {
            return [30, 210, 180 + ((vz - 2) as u8) * 30, 255];
        }
        // Region 2 (CopyBufferToTexture sub-box): [4..12, 4..12, 1..3]
        if (4..12).contains(&vx) && (4..12).contains(&vy) && (1..3).contains(&vz) {
            return [220, 170 + ((vz - 1) as u8) * 20, 40, 255];
        }
        // Region 1 (Base fill):
        [
            24 + (vz as u8) * 16,
            48 + (vz as u8) * 12,
            96 + (vz as u8) * 20,
            255,
        ]
    };

    let mut cpu_scene = [[0u8; 4]; (W * H) as usize];
    let mut cpu_vel = [[0.0f32; 2]; (W * H) as usize];
    let obj_u8 = [
        unorm8(obj_color[0]),
        unorm8(obj_color[1]),
        unorm8(obj_color[2]),
        255,
    ];

    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) as usize;
            let in_obj = (24..40).contains(&x) && (24..40).contains(&y);
            if in_obj {
                cpu_scene[idx] = obj_u8;
                cpu_vel[idx] = [8.0, 0.0];
            } else {
                let vz = x / 16;
                let vx = x % 16;
                let vy = y / 4;
                cpu_scene[idx] = expected_vol_voxel(vx, vy, vz);
                cpu_vel[idx] = [0.0, 0.0];
            }

            let got_scene = read_rgba8(scene_rb, PITCH_RGBA8, x, y);
            let sd = max_rgba_diff(got_scene, cpu_scene[idx]);
            assert!(
                sd <= 1,
                "{label} scene ({x},{y}) mismatch on `{}`: got={got_scene:?} exp={:?}",
                caps.device_name,
                cpu_scene[idx]
            );

            let got_vel = read_rg16f(vel_rb, PITCH_RG16F, x, y);
            assert!(
                (got_vel[0] - cpu_vel[idx][0]).abs() < 1e-3
                    && (got_vel[1] - cpu_vel[idx][1]).abs() < 1e-3,
                "{label} vel ({x},{y}) mismatch on `{}`: got={got_vel:?} exp={:?}",
                caps.device_name,
                cpu_vel[idx]
            );
        }
    }

    let mut max_blur_diff: u8 = 0;
    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) as usize;
            let vel = cpu_vel[idx];
            let mut accum = [0.0f32; 3];
            for i in 0..8 {
                let t = i as f32 / 7.0;
                let spx = ((x as f32 - vel[0] * t).round() as i32).clamp(0, (W - 1) as i32) as u32;
                let spy = ((y as f32 - vel[1] * t).round() as i32).clamp(0, (H - 1) as i32) as u32;
                let s = cpu_scene[(spy * W + spx) as usize];
                accum[0] += s[0] as f32 / 255.0;
                accum[1] += s[1] as f32 / 255.0;
                accum[2] += s[2] as f32 / 255.0;
            }
            let exp_blur = [
                unorm8(accum[0] / 8.0),
                unorm8(accum[1] / 8.0),
                unorm8(accum[2] / 8.0),
                255,
            ];
            let got_blur = read_rgba8(blur_rb, PITCH_RGBA8, x, y);
            let bd = max_rgba_diff(got_blur, exp_blur);
            max_blur_diff = max_blur_diff.max(bd);
            assert!(
                bd <= 1,
                "{label} blur ({x},{y}) mismatch on `{}`: got={got_blur:?} exp={exp_blur:?}",
                caps.device_name
            );
        }
    }

    // Explicit semantic checks:
    // 1. Static background from all 3 Texture3D regions stayed crisp (unblurred).
    let static_base = read_rgba8(blur_rb, PITCH_RGBA8, 4, 8); // z=0 base
    let static_mid = read_rgba8(blur_rb, PITCH_RGBA8, 16 + 6, 20); // z=1 gold sub-box
    let static_src = read_rgba8(blur_rb, PITCH_RGBA8, 48 + 10, 40); // z=3 cyan-emerald sub-box
    assert_eq!(static_base, read_rgba8(scene_rb, PITCH_RGBA8, 4, 8));
    assert_eq!(static_mid, [220, 170, 40, 255]);
    assert_eq!(static_src, [30, 210, 210, 255]);

    // 2. Trailing left edge (24, 32) of moving object blends strongly with background to its left,
    //    while leading right edge (38, 32) remains solid coral-red (proving +X blur direction).
    let trailing_px = read_rgba8(blur_rb, PITCH_RGBA8, 24, 32);
    let leading_px = read_rgba8(blur_rb, PITCH_RGBA8, 38, 32);
    assert!(
        leading_px[0] >= 250 && leading_px[1] <= 70,
        "leading edge must remain solid coral-red: {leading_px:?}"
    );
    assert!(
        trailing_px[0] + 80 < leading_px[0]
            && trailing_px[1] > leading_px[1] + 30
            && trailing_px[2] > leading_px[2] + 30,
        "trailing edge ({trailing_px:?}) must show directional motion blur trail blended with background behind it (leading={leading_px:?})"
    );

    eprintln!(
        "[entry929 PASS] {label} on `{}`: 3D sub-box regions(base={static_base:?}, mid={static_mid:?}, src={static_src:?}), trailing_blur={trailing_px:?}, leading_solid={leading_px:?}, 4096/4096 px max_blur_diff={max_blur_diff}",
        caps.device_name
    );

    let all_res = [
        BUF_FS_VB,
        BUF_OBJ_VB,
        BUF_VOL_BASE,
        BUF_VOL_MID,
        BUF_VOL_SRC,
        TEX_VOL_SRC,
        TEX_VOL_LUT,
        TEX_SCENE,
        TEX_VELOCITY,
        TEX_BLURRED,
        BUF_RB_SCENE,
        BUF_RB_VEL,
        BUF_RB_BLUR,
    ];
    cleanup_and_check_leaks(&mut exec, &all_res, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
