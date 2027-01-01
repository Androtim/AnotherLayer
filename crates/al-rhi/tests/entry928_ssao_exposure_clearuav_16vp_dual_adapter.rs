//! Entry #928: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Compute SSAO + Bilateral Blur Composite
//!    (`entry928_compute_ssao_bilateral_blur_composite_dual_adapter`):**
//!    - Renders a recessed 3D depth corner/step (raised L-shaped occluder walls at `z = 0.25`
//!      bordering a recessed floor at `z = 0.75`) into `D32_FLOAT` + `R16G16B16A16_SNORM` normal
//!      G-buffer targets.
//!    - Compute Pass 1 evaluates a 16-tap hemisphere SSAO occlusion kernel into `R8_UNORM`.
//!    - Compute Pass 2 applies a 5x5 depth-aware bilateral blur into `R8_UNORM` without bleeding
//!      occlusion across the depth discontinuity.
//!    - Graphics Pass 3 composites the blurred AO onto a stone albedo into `R8G8B8A8_UNORM`.
//!    - Readback verifies the inner recessed corner is measurably darker than single-wall edge
//!      crevices, both are measurably darker than open flat surfaces, and the raised wall edge
//!      preserves sharp depth-aware AO, plus strict zero-leak teardown.
//!
//! 2. **HDR `R32G32B32A32_FLOAT` Parallel Min/Max/Avg Luminance Reduction + Auto-Exposure
//!    (`entry928_hdr_luminance_reduction_auto_exposure_dual_adapter`):**
//!    - Populates a `64x64` `R32G32B32A32_FLOAT` HDR texture with bright highlights (`16.0`),
//!      warm/cool midtones, and shadows (`0.05`).
//!    - Compute Pass 1 reduces per-threadgroup min, max, and sum luminance across `8x8` groups
//!      using a `groupshared` parallel tree reduction.
//!    - Compute Pass 2 reduces the 64 partial group stats into global min, max, average luminance,
//!      and auto-exposure scale (`1.0 / avg_lum`).
//!    - Graphics Pass 3 applies exposure and Reinhard tone mapping to produce `R8G8B8A8_UNORM`.
//!    - Readback verifies exact reduced stats and all `4096/4096` exposed output pixels against
//!      analytical CPU references, plus strict zero-leak teardown.
//!
//! 3. **`ClearUnorderedAccessViewFloat` + `ClearUnorderedAccessViewUint` + Compute RMW
//!    (`entry928_clearuav_float_uint_compute_rmw_dual_adapter`):**
//!    - Pre-poisons a `32x32` `R32G32B32A32_FLOAT` UAV texture and a 256-element `uint` UAV
//!      buffer with sentinel values, then explicitly clears the texture via
//!      `ClearUnorderedAccessViewFloat` (`ClearTextureRegion`, full + sub-rect) and the buffer
//!      via `ClearUnorderedAccessViewUint` (`FillBuffer`, full + upper-half offset).
//!    - Issues a UAV barrier, then runs a compute Read-Modify-Write pass adding known per-texel
//!      and per-element deltas.
//!    - Readback verifies all `1024/1024` float4 texels and `256/256` uint elements match exact
//!      `clear_value + delta`, plus strict zero-leak teardown.
//!
//! 4. **16-Draw Dynamic `SetGraphicsRoot32BitConstants` + 4x4 `RSSetViewports` Grid
//!    (`entry928_16draw_root_constants_4x4_viewports_dual_adapter`):**
//!    - Single render pass reusing ONE PSO and ONE fullscreen-quad VB across 16 draws.
//!    - Updates `RSSetViewports` to each of the 16 `16x16` cells of a `64x64` `R8G8B8A8_UNORM`
//!      RTV and updates 4x 32-bit inline root constants (`RGBA` color) per draw.
//!    - Readback verifies all 16 tiles (`4096/4096` pixels) match exact unique root-constant
//!      colors cleanly, plus strict zero-leak teardown.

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
const DXGI_FORMAT_R16G16B16A16_SNORM: u32 = 13;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R8_UNORM: u32 = 61;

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
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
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
    let dir = std::env::temp_dir().join(format!("al_entry928_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry928 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry928] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry928 skip] {label}: executor init failed ({e:?})");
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

fn read_r8(bytes: &[u8], pitch: u32, x: u32, y: u32) -> u8 {
    bytes[(y * pitch + x) as usize]
}

fn read_rgba32f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 4] {
    let off = (y * pitch + x * 16) as usize;
    [
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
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
        "[entry928 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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

// ============================================================================
// Test 1: Compute SSAO + Bilateral Blur Composite
// ============================================================================

const GBUF_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos  : POSITION;
    float4 norm : NORMAL0;
};

struct VsOut {
    float4 pos  : SV_Position;
    float4 norm : NORMAL0;
};

VsOut main(VsIn inp) {
    VsOut o;
    o.pos = inp.pos;
    o.norm = inp.norm;
    return o;
}
"#;

const GBUF_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos  : SV_Position;
    float4 norm : NORMAL0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.norm;
}
"#;

const SSAO_CS_HLSL: &str = r#"
Texture2D<float>   gDepth  : register(t0);
Texture2D<float4>  gNormal : register(t1);
RWTexture2D<float> gAoRaw  : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    int2 p = int2(gid.xy);
    float d_c = gDepth.Load(int3(p, 0));
    float3 n_c = normalize(gNormal.Load(int3(p, 0)).xyz);

    int2 offsets[16] = {
        int2( 3,  0), int2(-3,  0), int2( 0,  3), int2( 0, -3),
        int2( 2,  2), int2(-2,  2), int2( 2, -2), int2(-2, -2),
        int2( 6,  0), int2(-6,  0), int2( 0,  6), int2( 0, -6),
        int2( 4,  4), int2(-4,  4), int2( 4, -4), int2(-4, -4)
    };

    float occ = 0.0;
    for (int i = 0; i < 16; ++i) {
        int2 sp = clamp(p + offsets[i], int2(0, 0), int2(63, 63));
        float d_s = gDepth.Load(int3(sp, 0));
        float dz = d_c - d_s;
        if (dz > 0.02 && dz < 0.85) {
            float3 v = float3(float(sp.x - p.x) * 0.04, float(sp.y - p.y) * 0.04, dz * 2.0);
            float ndotv = dot(n_c, normalize(v));
            if (ndotv > 0.15) {
                occ += ndotv;
            }
        }
    }

    float ao = saturate(1.0 - (occ / 16.0) * 1.35);
    gAoRaw[gid.xy] = ao;
}
"#;

const BILATERAL_BLUR_CS_HLSL: &str = r#"
Texture2D<float>   gAoRaw  : register(t0);
Texture2D<float>   gDepth  : register(t1);
RWTexture2D<float> gAoBlur : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    int2 p = int2(gid.xy);
    float d_c = gDepth.Load(int3(p, 0));

    float sum_ao = 0.0;
    float sum_w = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int2 sp = clamp(p + int2(dx, dy), int2(0, 0), int2(63, 63));
            float d_s = gDepth.Load(int3(sp, 0));
            if (abs(d_s - d_c) < 0.05) {
                float dist2 = float(dx * dx + dy * dy);
                float w = exp(-dist2 * 0.25);
                sum_ao += gAoRaw.Load(int3(sp, 0)) * w;
                sum_w += w;
            }
        }
    }
    gAoBlur[gid.xy] = sum_ao / max(sum_w, 1e-5);
}
"#;

const SSAO_COMPOSITE_PS_HLSL: &str = r#"
Texture2D<float>  gAoBlur : register(t0);
Texture2D<float4> gNormal : register(t1);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    float ao = gAoBlur.Load(int3(p, 0));
    float3 n = normalize(gNormal.Load(int3(p, 0)).xyz);
    float ndotl = saturate(dot(n, float3(0.0, 0.0, 1.0)));
    float3 albedo = float3(0.85, 0.80, 0.72);
    return float4(albedo * ao * ndotl, 1.0);
}
"#;

#[test]
fn entry928_compute_ssao_bilateral_blur_composite_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "compute_ssao_bilateral_blur_composite";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_R8: u32 = aligned_pitch(W);
    const PITCH_RGBA8: u32 = aligned_pitch(W * 4);
    const RB_R8_BYTES: usize = (PITCH_R8 * H) as usize;
    const RB_RGBA8_BYTES: usize = (PITCH_RGBA8 * H) as usize;

    // G-buffer geometry:
    //   1. Recessed floor covering full [0..64, 0..64] at z = 0.75, normal = (0, 0, 1)
    //   2. Left raised occluder wall [0..24, 0..64] at z = 0.25, normal = (0, 0, 1)
    //   3. Top raised occluder wall [0..64, 0..24] at z = 0.25, normal = (0, 0, 1)
    let mut gbuf_verts = Vec::new();
    push_pixel_quad_pos_attr(
        &mut gbuf_verts,
        [W, H],
        [0, 0, W, H],
        0.75,
        [0.0, 0.0, 1.0, 0.0],
    );
    push_pixel_quad_pos_attr(
        &mut gbuf_verts,
        [W, H],
        [0, 0, 24, H],
        0.25,
        [0.0, 0.0, 1.0, 0.0],
    );
    push_pixel_quad_pos_attr(
        &mut gbuf_verts,
        [W, H],
        [0, 0, W, 24],
        0.25,
        [0.0, 0.0, 1.0, 0.0],
    );
    let gbuf_vb_bytes = f32s_to_bytes(&gbuf_verts);
    let fs_vb_bytes = fullscreen_quad_pos_bytes();

    const BUF_GBUF_VB: u64 = 928_1001;
    const BUF_FS_VB: u64 = 928_1002;
    const TEX_DEPTH: u64 = 928_1003;
    const TEX_NORMAL: u64 = 928_1004;
    const TEX_AO_RAW: u64 = 928_1005;
    const TEX_AO_BLUR: u64 = 928_1006;
    const TEX_FINAL: u64 = 928_1007;
    const BUF_RB_AO_BLUR: u64 = 928_1008;
    const BUF_RB_FINAL: u64 = 928_1009;

    const PSO_GBUF: u64 = 928_1101;
    const PSO_SSAO: u64 = 928_1102;
    const PSO_BLUR: u64 = 928_1103;
    const PSO_COMP: u64 = 928_1104;

    let (gbuf_vs_spv, gbuf_vs_b) = compile_hlsl_stage(
        "entry928_t1_gbuf_vs.hlsl",
        GBUF_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (gbuf_ps_spv, gbuf_ps_b) = compile_hlsl_stage(
        "entry928_t1_gbuf_ps.hlsl",
        GBUF_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ssao_cs_spv, ssao_cs_b) = compile_hlsl_stage(
        "entry928_t1_ssao_cs.hlsl",
        SSAO_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (blur_cs_spv, blur_cs_b) = compile_hlsl_stage(
        "entry928_t1_blur_cs.hlsl",
        BILATERAL_BLUR_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (comp_vs_spv, comp_vs_b) = compile_hlsl_stage(
        "entry928_t1_comp_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (comp_ps_spv, comp_ps_b) = compile_hlsl_stage(
        "entry928_t1_comp_ps.hlsl",
        SSAO_COMPOSITE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_ssao_depth = find_binding(&ssao_cs_b, &[1], 0);
    let b_ssao_norm = find_binding(&ssao_cs_b, &[1], 1);
    let b_ssao_out = find_binding(&ssao_cs_b, &[10], 0);

    let b_blur_raw = find_binding(&blur_cs_b, &[1], 0);
    let b_blur_depth = find_binding(&blur_cs_b, &[1], 1);
    let b_blur_out = find_binding(&blur_cs_b, &[10], 0);

    let b_comp_ao = find_binding(&comp_ps_b, &[1], 0);
    let b_comp_norm = find_binding(&comp_ps_b, &[1], 1);

    let resources = [
        make_buffer_spec(BUF_GBUF_VB, gbuf_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_DEPTH, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_tex2d_spec(
            TEX_NORMAL,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_SNORM,
            false,
            true,
        ),
        make_tex2d_spec(TEX_AO_RAW, W, H, 1, DXGI_FORMAT_R8_UNORM, false, false),
        make_tex2d_spec(TEX_AO_BLUR, W, H, 1, DXGI_FORMAT_R8_UNORM, false, false),
        make_tex2d_spec(TEX_FINAL, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_AO_BLUR, RB_R8_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_FINAL, RB_RGBA8_BYTES as u64, false, true),
    ];

    let mut pso_gbuf = base_gfx_pso(
        PSO_GBUF,
        gbuf_vs_spv,
        Some(gbuf_ps_spv),
        merge_bindings(&[&gbuf_vs_b, &gbuf_ps_b]),
        vec![("POSITION".to_string(), 0, 0), ("NORMAL".to_string(), 0, 1)],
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
                semantic_name: "NORMAL".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        &[DXGI_FORMAT_R16G16B16A16_SNORM],
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_gbuf.depth_enable = true;
    pso_gbuf.depth_write = true;
    pso_gbuf.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let pso_comp = base_gfx_pso(
        PSO_COMP,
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

    let compute_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_SSAO,
            cs_spirv: ssao_cs_spv,
            bindings: ssao_cs_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_BLUR,
            cs_spirv: blur_cs_spv,
            bindings: blur_cs_b,
        },
    ];

    let cmds = vec![
        // Pass 0: G-Buffer (D32_FLOAT depth + R16G16B16A16_SNORM normal)
        barrier_cmd(
            TEX_DEPTH,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        barrier_cmd(
            TEX_NORMAL,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: vec![],
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_NORMAL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 0.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_NORMAL, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_GBUF_VB, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GBUF,
            bindings: vec![],
            vertex_count: 18,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Compute Pass 1: SSAO hemisphere occlusion -> R8_UNORM
        barrier_cmd(
            TEX_DEPTH,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_NORMAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_AO_RAW,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SSAO,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_ssao_depth.spirv_binding,
                    kind: b_ssao_depth.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_DEPTH, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ssao_norm.spirv_binding,
                    kind: b_ssao_norm.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_NORMAL, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ssao_out.spirv_binding,
                    kind: b_ssao_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_AO_RAW,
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
        // Compute Pass 2: Bilateral Blur -> R8_UNORM
        barrier_cmd(
            TEX_AO_RAW,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_AO_BLUR,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLUR,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_blur_raw.spirv_binding,
                    kind: b_blur_raw.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_AO_RAW, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_blur_depth.spirv_binding,
                    kind: b_blur_depth.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_DEPTH, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_blur_out.spirv_binding,
                    kind: b_blur_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_AO_BLUR,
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
        // Graphics Pass 3: Composite AO onto albedo -> R8G8B8A8_UNORM
        barrier_cmd(
            TEX_AO_BLUR,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_NORMAL,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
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
            color: [0.0, 0.0, 0.0, 1.0],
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
            pso_id: PSO_COMP,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_comp_ao.spirv_binding,
                    kind: b_comp_ao.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_AO_BLUR, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_comp_norm.spirv_binding,
                    kind: b_comp_norm.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_NORMAL, 0, 1),
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Readbacks
        barrier_cmd(
            TEX_AO_BLUR,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_FINAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_AO_BLUR,
            dst_offset: 0,
            row_pitch: PITCH_R8,
            width: W,
            height: H,
            src_tex_id: TEX_AO_BLUR,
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

    let uploads = [
        (BUF_GBUF_VB, gbuf_vb_bytes.as_slice()),
        (BUF_FS_VB, fs_vb_bytes.as_slice()),
    ];
    let readbacks = [
        (BUF_RB_AO_BLUR, RB_R8_BYTES),
        (BUF_RB_FINAL, RB_RGBA8_BYTES),
    ];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &[pso_gbuf, pso_comp],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry928 Test 1 SSAO + bilateral blur batch failed");

    let ao_bytes = find_rb(&res.readback_buffers, BUF_RB_AO_BLUR);
    let final_bytes = find_rb(&res.readback_buffers, BUF_RB_FINAL);

    let ao_open_floor = read_r8(ao_bytes, PITCH_R8, 54, 54);
    let ao_raised_top = read_r8(ao_bytes, PITCH_R8, 10, 10);
    let ao_raised_edge = read_r8(ao_bytes, PITCH_R8, 22, 26);
    let ao_edge_crevice = read_r8(ao_bytes, PITCH_R8, 26, 48);
    let ao_inner_corner = read_r8(ao_bytes, PITCH_R8, 26, 26);

    let px_open_floor = read_rgba8(final_bytes, PITCH_RGBA8, 54, 54);
    let px_raised_edge = read_rgba8(final_bytes, PITCH_RGBA8, 22, 26);
    let px_edge_crevice = read_rgba8(final_bytes, PITCH_RGBA8, 26, 48);
    let px_inner_corner = read_rgba8(final_bytes, PITCH_RGBA8, 26, 26);

    eprintln!(
        "[entry928 T1 PASS] adapter=`{}` ao(open={}, raised_top={}, raised_edge={}, edge_crevice={}, inner_corner={}) px(open={:?}, edge={:?}, corner={:?})",
        caps.device_name,
        ao_open_floor,
        ao_raised_top,
        ao_raised_edge,
        ao_edge_crevice,
        ao_inner_corner,
        px_open_floor,
        px_edge_crevice,
        px_inner_corner,
    );

    // Open flat regions have zero occlusion (ao ~= 1.0 -> 255).
    assert!(
        ao_open_floor >= 250,
        "open floor AO should be unoccluded (~255), got {ao_open_floor}"
    );
    assert!(
        ao_raised_top >= 250,
        "raised plateau AO should be unoccluded (~255), got {ao_raised_top}"
    );
    // Bilateral blur must preserve depth edge: raised wall right next to recessed corner stays bright.
    assert!(
        ao_raised_edge >= 250,
        "raised wall edge should stay unoccluded under bilateral blur, got {ao_raised_edge}"
    );
    // Recessed edge crevice is measurably darker than open floor.
    assert!(
        ao_edge_crevice < 210,
        "single-wall edge crevice AO should be darkened (<210), got {ao_edge_crevice}"
    );
    // Inner corner (bounded by two raised walls) is strictly darker than single-wall edge crevice.
    assert!(
        ao_inner_corner + 25 < ao_edge_crevice,
        "inner corner AO ({ao_inner_corner}) must be significantly darker than edge crevice ({ao_edge_crevice})"
    );

    // Composite albedo verification: open floor matches stone albedo (0.85, 0.80, 0.72) -> [217, 204, 184, 255].
    let expected_open = [unorm8(0.85), unorm8(0.80), unorm8(0.72), 255];
    assert!(
        max_rgba_diff(px_open_floor, expected_open) <= 2,
        "open floor composite mismatch: got {px_open_floor:?}, expected {expected_open:?}"
    );
    assert!(
        max_rgba_diff(px_raised_edge, expected_open) <= 2,
        "raised edge composite mismatch: got {px_raised_edge:?}, expected {expected_open:?}"
    );
    assert!(
        px_inner_corner[0] + 15 < px_edge_crevice[0] && px_edge_crevice[0] + 25 < px_open_floor[0],
        "composite luminance ordering failed: corner={px_inner_corner:?} edge={px_edge_crevice:?} open={px_open_floor:?}"
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: HDR R32G32B32A32_FLOAT Parallel Luminance Reduction + Auto-Exposure
// ============================================================================

const LUM_REDUCE_P1_CS_HLSL: &str = r#"
Texture2D<float4>          gHdr        : register(t0);
RWStructuredBuffer<float4> gGroupStats : register(u0);

groupshared float sMin[64];
groupshared float sMax[64];
groupshared float sSum[64];

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 groupId : SV_GroupID) {
    uint lid = gtid.y * 8u + gtid.x;
    float3 rgb = gHdr.Load(int3(gid.xy, 0)).rgb;
    float lum = dot(rgb, float3(0.2126, 0.7152, 0.0722));

    sMin[lid] = lum;
    sMax[lid] = lum;
    sSum[lid] = lum;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sMin[lid] = min(sMin[lid], sMin[lid + stride]);
            sMax[lid] = max(sMax[lid], sMax[lid + stride]);
            sSum[lid] = sSum[lid] + sSum[lid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0u) {
        uint groupIdx = groupId.y * 8u + groupId.x;
        gGroupStats[groupIdx] = float4(sMin[0], sMax[0], sSum[0], 64.0);
    }
}
"#;

const LUM_REDUCE_P2_CS_HLSL: &str = r#"
StructuredBuffer<float4>   gGroupStats : register(t0);
RWStructuredBuffer<float4> gExposure   : register(u0);

groupshared float sMin[64];
groupshared float sMax[64];
groupshared float sSum[64];

[numthreads(64, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    float4 st = gGroupStats[lid];
    sMin[lid] = st.x;
    sMax[lid] = st.y;
    sSum[lid] = st.z;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sMin[lid] = min(sMin[lid], sMin[lid + stride]);
            sMax[lid] = max(sMax[lid], sMax[lid + stride]);
            sSum[lid] = sSum[lid] + sSum[lid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0u) {
        float avg_lum = sSum[0] / 4096.0;
        float exposure = 1.0 / max(avg_lum, 1e-4);
        gExposure[0] = float4(sMin[0], sMax[0], avg_lum, exposure);
    }
}
"#;

const EXPOSURE_TONEMAP_PS_HLSL: &str = r#"
Texture2D<float4>        gHdr      : register(t0);
StructuredBuffer<float4> gExposure : register(t1);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    float3 hdr = gHdr.Load(int3(p, 0)).rgb;
    float exposure = gExposure[0].w;
    float3 exposed = hdr * exposure;
    float3 mapped = exposed / (1.0 + exposed);
    return float4(mapped, 1.0);
}
"#;

#[test]
fn entry928_hdr_luminance_reduction_auto_exposure_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "hdr_luminance_reduction_auto_exposure";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const HDR_PITCH: u32 = aligned_pitch(W * 16);
    const HDR_UPLOAD_BYTES: usize = (HDR_PITCH * H) as usize;
    const RB_IMG_PITCH: u32 = aligned_pitch(W * 4);
    const RB_IMG_BYTES: usize = (RB_IMG_PITCH * H) as usize;
    const GROUP_STATS_BYTES: u64 = 64 * 16;
    const EXPOSURE_BYTES: u64 = 256;

    // 4 equal 32x32 HDR quadrants:
    //   TL: highlight (16.0, 16.0, 16.0) -> L = 16.0
    //   TR: warm mid  ( 2.0,  1.5,  0.5) -> L = 1.5341
    //   BL: cool mid  ( 0.5,  1.0,  2.0) -> L = 0.9659
    //   BR: shadow    (0.05, 0.05, 0.05) -> L = 0.05
    let q_colors: [[f32; 4]; 4] = [
        [16.0, 16.0, 16.0, 1.0],
        [2.0, 1.5, 0.5, 1.0],
        [0.5, 1.0, 2.0, 1.0],
        [0.05, 0.05, 0.05, 1.0],
    ];
    let mut hdr_upload = vec![0u8; HDR_UPLOAD_BYTES];
    for y in 0..H {
        for x in 0..W {
            let qi = (usize::from(y >= 32) << 1) | usize::from(x >= 32);
            let c = q_colors[qi];
            let off = (y * HDR_PITCH + x * 16) as usize;
            hdr_upload[off..off + 4].copy_from_slice(&c[0].to_le_bytes());
            hdr_upload[off + 4..off + 8].copy_from_slice(&c[1].to_le_bytes());
            hdr_upload[off + 8..off + 12].copy_from_slice(&c[2].to_le_bytes());
            hdr_upload[off + 12..off + 16].copy_from_slice(&c[3].to_le_bytes());
        }
    }

    let expected_min = 0.05f32;
    let expected_max = 16.0f32;
    let expected_avg = (16.0 + 1.5341 + 0.9659 + 0.05) / 4.0;
    let expected_exp = 1.0 / expected_avg;
    let fs_vb_bytes = fullscreen_quad_pos_bytes();

    const BUF_HDR_UP: u64 = 928_2001;
    const BUF_FS_VB: u64 = 928_2002;
    const TEX_HDR: u64 = 928_2003;
    const BUF_GROUP_STATS: u64 = 928_2004;
    const BUF_EXPOSURE: u64 = 928_2005;
    const TEX_LDR: u64 = 928_2006;
    const BUF_RB_EXP: u64 = 928_2007;
    const BUF_RB_LDR: u64 = 928_2008;

    const PSO_RED1: u64 = 928_2101;
    const PSO_RED2: u64 = 928_2102;
    const PSO_TONEMAP: u64 = 928_2103;

    let (red1_cs_spv, red1_cs_b) = compile_hlsl_stage(
        "entry928_t2_red1_cs.hlsl",
        LUM_REDUCE_P1_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (red2_cs_spv, red2_cs_b) = compile_hlsl_stage(
        "entry928_t2_red2_cs.hlsl",
        LUM_REDUCE_P2_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (tm_vs_spv, tm_vs_b) = compile_hlsl_stage(
        "entry928_t2_tm_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (tm_ps_spv, tm_ps_b) = compile_hlsl_stage(
        "entry928_t2_tm_ps.hlsl",
        EXPOSURE_TONEMAP_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_r1_hdr = find_binding(&red1_cs_b, &[1], 0);
    let b_r1_out = find_binding(&red1_cs_b, &[4], 0);

    let b_r2_in = find_binding(&red2_cs_b, &[2], 0);
    let b_r2_out = find_binding(&red2_cs_b, &[4], 0);

    let b_tm_hdr = find_binding(&tm_ps_b, &[1], 0);
    let b_tm_exp = find_binding(&tm_ps_b, &[2], 1);

    let resources = [
        make_buffer_spec(BUF_HDR_UP, HDR_UPLOAD_BYTES as u64, true, false),
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            TEX_HDR,
            W,
            H,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(BUF_GROUP_STATS, GROUP_STATS_BYTES, false, false),
        make_buffer_spec(BUF_EXPOSURE, EXPOSURE_BYTES, false, false),
        make_tex2d_spec(TEX_LDR, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_EXP, EXPOSURE_BYTES, false, true),
        make_buffer_spec(BUF_RB_LDR, RB_IMG_BYTES as u64, false, true),
    ];

    let pso_tonemap = base_gfx_pso(
        PSO_TONEMAP,
        tm_vs_spv,
        Some(tm_ps_spv),
        merge_bindings(&[&tm_vs_b, &tm_ps_b]),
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

    let compute_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_RED1,
            cs_spirv: red1_cs_spv,
            bindings: red1_cs_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_RED2,
            cs_spirv: red2_cs_spv,
            bindings: red2_cs_b,
        },
    ];

    let cmds = vec![
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_HDR,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_HDR_UP,
            src_offset: 0,
            row_pitch: HDR_PITCH,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_GROUP_STATS,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Compute Pass 1: 8x8 groups -> 64 partial (min, max, sum, count)
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_RED1,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_r1_hdr.spirv_binding,
                    kind: b_r1_hdr.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_HDR, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_r1_out.spirv_binding,
                    kind: b_r1_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_GROUP_STATS,
                        offset: 0,
                        size: GROUP_STATS_BYTES,
                    },
                },
            ],
            x: 8,
            y: 8,
            z: 1,
        },
        barrier_cmd(
            BUF_GROUP_STATS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_EXPOSURE,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Compute Pass 2: 1 group of 64 threads -> final (min, max, avg, exposure)
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_RED2,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_r2_in.spirv_binding,
                    kind: b_r2_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_GROUP_STATS,
                        offset: 0,
                        size: GROUP_STATS_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_r2_out.spirv_binding,
                    kind: b_r2_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_EXPOSURE,
                        offset: 0,
                        size: 16,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Graphics Pass 3: Exposure + Reinhard Tone Mapping -> R8G8B8A8_UNORM
        barrier_cmd(
            TEX_HDR,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_EXPOSURE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_LDR,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_LDR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_LDR, 0)],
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
            pso_id: PSO_TONEMAP,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_tm_hdr.spirv_binding,
                    kind: b_tm_hdr.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_HDR, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_tm_exp.spirv_binding,
                    kind: b_tm_exp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_EXPOSURE,
                        offset: 0,
                        size: 16,
                    },
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Readbacks
        barrier_cmd(
            BUF_EXPOSURE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_LDR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_EXP,
            dst_offset: 0,
            src_id: BUF_EXPOSURE,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_LDR,
            dst_offset: 0,
            row_pitch: RB_IMG_PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_LDR,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let uploads = [
        (BUF_HDR_UP, hdr_upload.as_slice()),
        (BUF_FS_VB, fs_vb_bytes.as_slice()),
    ];
    let readbacks = [(BUF_RB_EXP, 16usize), (BUF_RB_LDR, RB_IMG_BYTES)];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &[pso_tonemap],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry928 Test 2 HDR reduction + auto-exposure batch failed");

    let exp_bytes = find_rb(&res.readback_buffers, BUF_RB_EXP);
    let got_min = f32::from_le_bytes(exp_bytes[0..4].try_into().unwrap());
    let got_max = f32::from_le_bytes(exp_bytes[4..8].try_into().unwrap());
    let got_avg = f32::from_le_bytes(exp_bytes[8..12].try_into().unwrap());
    let got_exp = f32::from_le_bytes(exp_bytes[12..16].try_into().unwrap());

    assert!(
        (got_min - expected_min).abs() <= 1e-5,
        "min luminance mismatch: got {got_min}, expected {expected_min}"
    );
    assert!(
        (got_max - expected_max).abs() <= 1e-4,
        "max luminance mismatch: got {got_max}, expected {expected_max}"
    );
    assert!(
        (got_avg - expected_avg).abs() <= 1e-3,
        "avg luminance mismatch: got {got_avg}, expected {expected_avg}"
    );
    assert!(
        (got_exp - expected_exp).abs() <= 1e-4,
        "exposure scale mismatch: got {got_exp}, expected {expected_exp}"
    );

    let ldr_bytes = find_rb(&res.readback_buffers, BUF_RB_LDR);
    let mut expected_quads = [[0u8; 4]; 4];
    for (i, c) in q_colors.iter().enumerate() {
        let mut px = [0u8, 0, 0, 255];
        for ch in 0..3 {
            let e = c[ch] * expected_exp;
            px[ch] = unorm8(e / (1.0 + e));
        }
        expected_quads[i] = px;
    }

    let mut max_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let qi = (usize::from(y >= 32) << 1) | usize::from(x >= 32);
            let got = read_rgba8(ldr_bytes, RB_IMG_PITCH, x, y);
            let diff = max_rgba_diff(got, expected_quads[qi]);
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1,
                "HDR exposed pixel ({x},{y}) quad {qi} mismatch: got {got:?}, expected {:?}",
                expected_quads[qi]
            );
        }
    }

    eprintln!(
        "[entry928 T2 PASS] adapter=`{}` min={got_min:.4} max={got_max:.2} avg={got_avg:.4} exp={got_exp:.5} 4096/4096 pixels max_diff={max_diff} quads={expected_quads:?}",
        caps.device_name,
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: ClearUnorderedAccessViewFloat + ClearUnorderedAccessViewUint + RMW
// ============================================================================

const CLEAR_UAV_RMW_CS_HLSL: &str = r#"
RWTexture2D<float4>      gTex : register(u0);
RWStructuredBuffer<uint> gBuf : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 32u || gid.y >= 32u) {
        return;
    }
    float4 cur = gTex[gid.xy];
    float4 delta = float4(float(gid.x) * 0.0625, float(gid.y) * 0.0625, 0.125, 0.5);
    gTex[gid.xy] = cur + delta;

    uint idx = gid.y * 32u + gid.x;
    if (idx < 256u) {
        uint v = gBuf[idx];
        gBuf[idx] = v + (idx * 7u + 13u);
    }
}
"#;

#[test]
fn entry928_clearuav_float_uint_compute_rmw_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "clearuav_float_uint_compute_rmw";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const TEX_PITCH: u32 = aligned_pitch(W * 16);
    const TEX_BYTES: usize = (TEX_PITCH * H) as usize;
    const BUF_ELEMS: usize = 256;
    const BUF_BYTES: u64 = (BUF_ELEMS * 4) as u64;

    // Pre-poison both resources so we prove ClearUnorderedAccessViewFloat/Uint overwrote stale data.
    let mut poison_tex = vec![0u8; TEX_BYTES];
    let poison_f4 = [-999.0f32, 777.0, -555.0, 333.0];
    for y in 0..H {
        for x in 0..W {
            let off = (y * TEX_PITCH + x * 16) as usize;
            for ch in 0..4 {
                poison_tex[off + ch * 4..off + (ch + 1) * 4]
                    .copy_from_slice(&poison_f4[ch].to_le_bytes());
            }
        }
    }
    let mut poison_buf = Vec::with_capacity(BUF_BYTES as usize);
    for _ in 0..BUF_ELEMS {
        poison_buf.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    }

    const BUF_TEX_POISON: u64 = 928_3001;
    const BUF_BUF_POISON: u64 = 928_3002;
    const TEX_UAV_F4: u64 = 928_3003;
    const BUF_UAV_U32: u64 = 928_3004;
    const BUF_RB_TEX: u64 = 928_3005;
    const BUF_RB_BUF: u64 = 928_3006;

    const PSO_RMW: u64 = 928_3101;

    let (rmw_cs_spv, rmw_cs_b) = compile_hlsl_stage(
        "entry928_t3_rmw_cs.hlsl",
        CLEAR_UAV_RMW_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_tex = find_binding(&rmw_cs_b, &[10], 0);
    let b_buf = find_binding(&rmw_cs_b, &[4], 1);

    let resources = [
        make_buffer_spec(BUF_TEX_POISON, TEX_BYTES as u64, true, false),
        make_buffer_spec(BUF_BUF_POISON, BUF_BYTES, true, false),
        make_tex2d_spec(
            TEX_UAV_F4,
            W,
            H,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            false,
        ),
        make_buffer_spec(BUF_UAV_U32, BUF_BYTES, false, false),
        make_buffer_spec(BUF_RB_TEX, TEX_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_BUF, BUF_BYTES, false, true),
    ];

    let compute_psos = [D3d12ExecComputePsoSpec {
        id: PSO_RMW,
        cs_spirv: rmw_cs_spv,
        bindings: rmw_cs_b,
    }];

    let clear_base_f4 = [0.25f32, 0.50, 0.75, 1.00];
    let clear_sub_f4 = [2.0f32, 4.0, 6.0, 8.0];
    let clear_lo_u32: u32 = 0x0001_0000;
    let clear_hi_u32: u32 = 0x0002_0000;

    let cmds = vec![
        // Poison both UAV resources first
        barrier_cmd(
            TEX_UAV_F4,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_UAV_F4,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_TEX_POISON,
            src_offset: 0,
            row_pitch: TEX_PITCH,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            BUF_UAV_U32,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_UAV_U32,
            dst_offset: 0,
            src_id: BUF_BUF_POISON,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
        barrier_cmd(
            TEX_UAV_F4,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_UAV_U32,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // ClearUnorderedAccessViewFloat (full + sub-rect [8..24, 8..24])
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: TEX_UAV_F4,
            mip_slice: 0,
            array_slice: 0,
            color_bits: clear_base_f4.map(f32::to_bits),
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: TEX_UAV_F4,
            mip_slice: 0,
            array_slice: 0,
            color_bits: clear_sub_f4.map(f32::to_bits),
            dst_box: Some([8, 8, 0, 16, 16, 1]),
        },
        // ClearUnorderedAccessViewUint (full + upper-half offset 512..1024)
        D3d12ExecCommand::FillBuffer {
            dst_id: BUF_UAV_U32,
            dst_offset: 0,
            num_bytes: BUF_BYTES,
            pattern: clear_lo_u32.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: BUF_UAV_U32,
            dst_offset: BUF_BYTES / 2,
            num_bytes: BUF_BYTES / 2,
            pattern: clear_hi_u32.to_le_bytes().to_vec(),
        },
        // Explicit UAV barriers before compute RMW
        barrier_cmd(
            TEX_UAV_F4,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_UAV_U32,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Compute RMW pass adding known per-element deltas
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_RMW,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_tex.spirv_binding,
                    kind: b_tex.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_UAV_F4,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_buf.spirv_binding,
                    kind: b_buf.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_UAV_U32,
                        offset: 0,
                        size: BUF_BYTES,
                    },
                },
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        // Readbacks
        barrier_cmd(
            TEX_UAV_F4,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            BUF_UAV_U32,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_TEX,
            dst_offset: 0,
            row_pitch: TEX_PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_UAV_F4,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_BUF,
            dst_offset: 0,
            src_id: BUF_UAV_U32,
            src_offset: 0,
            num_bytes: BUF_BYTES,
        },
    ];

    let uploads = [
        (BUF_TEX_POISON, poison_tex.as_slice()),
        (BUF_BUF_POISON, poison_buf.as_slice()),
    ];
    let readbacks = [(BUF_RB_TEX, TEX_BYTES), (BUF_RB_BUF, BUF_BYTES as usize)];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &[],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry928 Test 3 ClearUAV + compute RMW batch failed");

    let tex_rb = find_rb(&res.readback_buffers, BUF_RB_TEX);
    let buf_rb = find_rb(&res.readback_buffers, BUF_RB_BUF);

    let mut max_f_err = 0.0f32;
    for y in 0..H {
        for x in 0..W {
            let in_sub = (8..24).contains(&x) && (8..24).contains(&y);
            let base = if in_sub { clear_sub_f4 } else { clear_base_f4 };
            let exp = [
                base[0] + x as f32 * 0.0625,
                base[1] + y as f32 * 0.0625,
                base[2] + 0.125,
                base[3] + 0.5,
            ];
            let got = read_rgba32f(tex_rb, TEX_PITCH, x, y);
            for ch in 0..4 {
                let err = (got[ch] - exp[ch]).abs();
                max_f_err = max_f_err.max(err);
                assert!(
                    err <= 1e-5,
                    "ClearUAVFloat RMW texel ({x},{y}) ch={ch} mismatch: got {got:?}, expected {exp:?}"
                );
            }
        }
    }

    for i in 0..BUF_ELEMS {
        let base = if i < BUF_ELEMS / 2 {
            clear_lo_u32
        } else {
            clear_hi_u32
        };
        let exp = base + (i as u32 * 7 + 13);
        let got = u32::from_le_bytes(buf_rb[i * 4..(i + 1) * 4].try_into().unwrap());
        assert_eq!(
            got, exp,
            "ClearUAVUint RMW buffer elem {i} mismatch: got 0x{got:08x}, expected 0x{exp:08x}"
        );
    }

    eprintln!(
        "[entry928 T3 PASS] adapter=`{}` 1024/1024 float4 texels (max_err={max_f_err:.1e}) + 256/256 uint elements verified exact",
        caps.device_name,
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: 16-Draw Dynamic SetGraphicsRoot32BitConstants + 4x4 RSSetViewports
// ============================================================================

const TILE_ROOT_CONST_PS_HLSL: &str = r#"
cbuffer TileColor : register(b0) {
    float4 gColor;
};

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    return gColor;
}
"#;

#[test]
fn entry928_16draw_root_constants_4x4_viewports_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "16draw_root_constants_4x4_viewports";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const CELL: u32 = 16;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    let fs_vb_bytes = fullscreen_quad_pos_bytes();

    const BUF_VB: u64 = 928_4001;
    const TEX_RTV: u64 = 928_4002;
    const BUF_RB: u64 = 928_4003;
    const PSO_TILE: u64 = 928_4101;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry928_t4_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry928_t4_ps.hlsl",
        TILE_ROOT_CONST_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_cb = find_binding(&ps_b, &[0], 0);

    let resources = [
        make_buffer_spec(BUF_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB, RB_BYTES as u64, false, true),
    ];

    let pso_tile = base_gfx_pso(
        PSO_TILE,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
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

    let mut tile_colors = [[0.0f32; 4]; 16];
    for row in 0..4u32 {
        for col in 0..4u32 {
            let idx = (row * 4 + col) as usize;
            let r = (col * 64 + 31) as f32 / 255.0;
            let g = (row * 64 + 31) as f32 / 255.0;
            let b = (((row + col) % 4) * 64 + 47) as f32 / 255.0;
            tile_colors[idx] = [r, g, b, 1.0];
        }
    }

    let mut cmds = vec![
        barrier_cmd(
            TEX_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 16)],
        },
    ];

    // Single render pass: 16 draws reusing ONE PSO and ONE VB with dynamic RSSetViewports + 4x32-bit root constants.
    for row in 0..4u32 {
        for col in 0..4u32 {
            let idx = (row * 4 + col) as usize;
            let c = tile_colors[idx];
            cmds.push(D3d12ExecCommand::SetViewports(vec![[
                (col * CELL) as f32,
                (row * CELL) as f32,
                CELL as f32,
                CELL as f32,
                0.0,
                1.0,
            ]]));
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_TILE,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: b_cb.spirv_binding,
                    kind: b_cb.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: c.map(f32::to_bits).to_vec(),
                    },
                }],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
        }
    }

    cmds.push(barrier_cmd(
        TEX_RTV,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: BUF_RB,
        dst_offset: 0,
        row_pitch: PITCH,
        width: W,
        height: H,
        src_tex_id: TEX_RTV,
        src_mip: 0,
        src_array_slice: 0,
    });

    let uploads = [(BUF_VB, fs_vb_bytes.as_slice())];
    let readbacks = [(BUF_RB, RB_BYTES)];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &[pso_tile],
            &[],
            &cmds,
            None,
        )
        .expect("entry928 Test 4 16-draw root constants + 4x4 viewports batch failed");

    assert_eq!(
        res.draw_calls, 16,
        "expected exactly 16 draws in single render pass"
    );

    let rb = find_rb(&res.readback_buffers, BUF_RB);
    let mut max_diff = 0u8;
    for y in 0..H {
        for x in 0..W {
            let col = x / CELL;
            let row = y / CELL;
            let idx = (row * 4 + col) as usize;
            let c = tile_colors[idx];
            let exp = [unorm8(c[0]), unorm8(c[1]), unorm8(c[2]), 255];
            let got = read_rgba8(rb, PITCH, x, y);
            let diff = max_rgba_diff(got, exp);
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1,
                "tile ({col},{row}) pixel ({x},{y}) mismatch: got {got:?}, expected {exp:?}"
            );
        }
    }

    eprintln!(
        "[entry928 T4 PASS] adapter=`{}` 16/16 viewport tiles (4096/4096 pixels, max_diff={max_diff}, draw_calls={})",
        caps.device_name, res.draw_calls,
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    cleanup_and_check_leaks(&mut exec, &all_ids, label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
