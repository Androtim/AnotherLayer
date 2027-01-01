//! Entry #888: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **5-MRT Deferred G-Buffer (`Albedo`, `Normal`, `Roughness/Metallic`, `Emissive`, `Velocity`) + `D32_FLOAT` Depth -> Cook-Torrance PBR Multi-Light Composite (`entry888_deferred_pbr_5mrt_multilight_dual_adapter`):**
//!    - Renders 6 depth-tested geometry quads (including an overlapping near/far occluder pair)
//!      writing 5 `R8G8B8A8_UNORM` MRTs + `D32_FLOAT` depth (`R32_TYPELESS` backing).
//!    - Transitions all 6 targets to `PIXEL_SHADER_RESOURCE`, evaluates a fullscreen Cook-Torrance
//!      GGX PBR lighting pass with 3 analytical lights (1 directional + 2 point lights) plus
//!      ambient, emissive, and velocity-energy response.
//!    - Verifies exact `4096/4096` pixel parity (`<= 1 LSB`) vs CPU PBR reference + zero-leak
//!      teardown.
//!
//! 2. **Compute Groupshared Blelloch Exclusive Prefix-Sum Scan over 512 Elements (`entry888_compute_blelloch_exclusive_scan_512_dual_adapter`):**
//!    - Dispatches a `cs_6_0` workgroup of `256` threads executing an in-workgroup Blelloch
//!      up-sweep + down-sweep exclusive prefix-sum scan over `512` deterministic `u32` inputs
//!      using `groupshared` memory and `GroupMemoryBarrierWithGroupSync`.
//!    - Reads back the `512` scanned outputs plus total sum (`out[512]`) and verifies exact
//!      bit-for-bit `512/512` element parity + exact total sum vs CPU reference + zero-leak
//!      teardown.
//!
//! 3. **`4x` MSAA Resolve into Specific `Texture2DArray` Subresource Slices + `CopyTextureRegion` Cross-Slice Blit + Composite Sampling (`entry888_msaa4x_resolve_tex2darray_cross_slice_blit_dual_adapter`):**
//!    - Renders two distinct antialiased diagonal + solid-block scenes into two `4x` MSAA targets,
//!      resolves them into slice `0` and slice `1` of a 3-slice `Texture2DArray`, copies slice `1`
//!      into slice `2` via `CopyTextureToTextureRegion`, and composites all 3 slices into a
//!      `64x64` output.
//!    - Verifies genuine `4x` MSAA diagonal antialiasing on both resolved slices, bit-exact
//!      (`0 LSB`) slice `1` vs copied slice `2` parity across all `1024/1024` quadrant pixels,
//!      `4096/4096` composite parity (`<= 1 LSB`) vs CPU reference + zero-leak teardown.
//!
//! 4. **`TRIANGLESTRIP` + `IBStripCutValue` Primitive Restart (`0xFFFF` 16-bit & `0xFFFFFFFF` 32-bit Index Buffers) (`entry888_trianglestrip_ibstripcut_primitive_restart_dual_adapter`):**
//!    - Draws 4 disconnected colored quads in a single `DrawIndexedInstanced` `TRIANGLESTRIP` call
//!      separated by strip-cut sentinel indices (`0xFFFF` for `R16_UINT` in Subtest A,
//!      `0xFFFFFFFF` for `R32_UINT` in Subtest B).
//!    - Verifies `4096/4096` exact (`0 LSB`) pixel parity on both subtests with zero degenerate
//!      bridging triangles in the 16-pixel corridors between quads + zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ExecStripCutValue, D3d12VkExecutor,
    PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP: u32 = 5;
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
const D3D12_CLEAR_FLAG_DEPTH: u8 = 0x1;

const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: u32 = 0;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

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

const IMG_W: u32 = 64;
const IMG_H: u32 = 64;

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
    let dir = std::env::temp_dir().join(format!("al_entry888_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor_in_dir(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, AdapterCaps)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry888 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry888] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry888 skip] {label}: executor init failed ({e:?})");
            return None;
        }
    };
    Some((exec, caps))
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let Some((exec, caps)) = open_executor_in_dir(label, &cache_dir) else {
        let _ = std::fs::remove_dir_all(&cache_dir);
        return None;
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
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut rtv_formats = [0u32; 8];
    let num_rts = if rtv_format != 0 {
        rtv_formats[0] = rtv_format;
        1
    } else {
        0
    };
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
        num_rts,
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

fn quantize_unorm8(v: f32) -> f32 {
    f32::from(unorm8(v)) / 255.0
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
        "[entry888 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
    assert_eq!(tracked, 0, "{label}: tracked_allocated_bytes leaked");
    assert_eq!(recycled, (0, 0), "{label}: recycled slabs leaked");
}

// ============================================================================
// Test 1: 5-MRT Deferred G-Buffer + Depth -> Cook-Torrance PBR Multi-Light Pass
// ============================================================================

const PBR_GBUF_VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 albedo : COLOR0;
    float4 normal_enc : COLOR1;
    float4 rough_metal : COLOR2;
    float4 emissive : COLOR3;
    float4 velocity_enc : COLOR4;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 albedo : COLOR0;
    float4 normal_enc : COLOR1;
    float4 rough_metal : COLOR2;
    float4 emissive : COLOR3;
    float4 velocity_enc : COLOR4;
};

VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.albedo = input.albedo;
    o.normal_enc = input.normal_enc;
    o.rough_metal = input.rough_metal;
    o.emissive = input.emissive;
    o.velocity_enc = input.velocity_enc;
    return o;
}
"#;

const PBR_GBUF_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 albedo : COLOR0;
    float4 normal_enc : COLOR1;
    float4 rough_metal : COLOR2;
    float4 emissive : COLOR3;
    float4 velocity_enc : COLOR4;
};

struct PsOut {
    float4 rt0_albedo : SV_Target0;
    float4 rt1_normal : SV_Target1;
    float4 rt2_rough_metal : SV_Target2;
    float4 rt3_emissive : SV_Target3;
    float4 rt4_velocity : SV_Target4;
};

PsOut main(PsIn input) {
    PsOut o;
    o.rt0_albedo = input.albedo;
    o.rt1_normal = input.normal_enc;
    o.rt2_rough_metal = input.rough_metal;
    o.rt3_emissive = input.emissive;
    o.rt4_velocity = input.velocity_enc;
    return o;
}
"#;

const PBR_LIGHT_VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};

float4 main(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

const PBR_LIGHT_PS_HLSL: &str = r#"
Texture2D<float4> g_albedo : register(t0);
Texture2D<float4> g_normal : register(t1);
Texture2D<float4> g_rough_metal : register(t2);
Texture2D<float4> g_emissive : register(t3);
Texture2D<float4> g_velocity : register(t4);
Texture2D<float> g_depth : register(t5);

static const float PI = 3.14159265359;

float3 fresnel_schlick(float cos_theta, float3 f0) {
    float one_minus = saturate(1.0 - cos_theta);
    float p2 = one_minus * one_minus;
    return f0 + (1.0 - f0) * (p2 * p2 * one_minus);
}

float distribution_ggx(float ndoth, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometry_schlick_ggx(float ndotv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) * 0.125;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-6);
}

float3 eval_cook_torrance(
    float3 n,
    float3 v,
    float3 l,
    float3 radiance,
    float3 albedo,
    float roughness,
    float metallic
) {
    float ndotl = max(dot(n, l), 0.0);
    float ndotv = max(dot(n, v), 1e-4);
    if (ndotl <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 h = normalize(v + l);
    float ndoth = max(dot(n, h), 0.0);
    float hdotv = max(dot(h, v), 0.0);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 f = fresnel_schlick(hdotv, f0);
    float d = distribution_ggx(ndoth, roughness);
    float g = geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);

    float3 spec = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    float3 kd = (1.0 - f) * (1.0 - metallic);
    float3 diff = kd * albedo / PI;
    return (diff + spec) * radiance * ndotl;
}

float4 main(float4 sv_pos : SV_Position) : SV_Target0 {
    int3 coord = int3(int(sv_pos.x), int(sv_pos.y), 0);
    float depth = g_depth.Load(coord);
    if (depth >= 0.999) {
        return float4(0.04, 0.06, 0.10, 1.0);
    }

    float3 albedo = g_albedo.Load(coord).rgb;
    float3 n_raw = g_normal.Load(coord).xyz * 2.0 - 1.0;
    float3 n = normalize(n_raw);
    float4 rm = g_rough_metal.Load(coord);
    float roughness = clamp(rm.r, 0.08, 1.0);
    float metallic = saturate(rm.g);
    float ao = saturate(rm.b);
    float3 emissive = g_emissive.Load(coord).rgb;
    float2 vel = g_velocity.Load(coord).xy * 2.0 - 1.0;

    float2 uv = (sv_pos.xy) / 64.0;
    float3 world_pos = float3(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth * 2.0);
    float3 cam_pos = float3(0.0, 0.0, -1.5);
    float3 v = normalize(cam_pos - world_pos);

    // Light 0: warm directional sun light
    float3 l0_dir = normalize(float3(0.45, 0.65, -0.61));
    float3 lo = eval_cook_torrance(n, v, l0_dir, float3(1.10, 1.00, 0.88), albedo, roughness, metallic);

    // Light 1: warm key point light
    float3 l1_vec = float3(-0.65, 0.55, -0.25) - world_pos;
    float l1_d2 = dot(l1_vec, l1_vec);
    float3 l1_dir = l1_vec * rsqrt(max(l1_d2, 1e-6));
    float3 l1_rad = float3(1.40, 0.85, 0.55) / (1.0 + 1.5 * l1_d2);
    lo += eval_cook_torrance(n, v, l1_dir, l1_rad, albedo, roughness, metallic);

    // Light 2: cool fill point light
    float3 l2_vec = float3(0.70, -0.50, -0.20) - world_pos;
    float l2_d2 = dot(l2_vec, l2_vec);
    float3 l2_dir = l2_vec * rsqrt(max(l2_d2, 1e-6));
    float3 l2_rad = float3(0.55, 0.88, 1.45) / (1.0 + 1.5 * l2_d2);
    lo += eval_cook_torrance(n, v, l2_dir, l2_rad, albedo, roughness, metallic);

    float3 ambient = 0.06 * albedo * ao;
    float3 vel_tint = 0.08 * length(vel) * float3(0.4, 0.6, 1.0);
    float3 hdr = ambient + lo + emissive + vel_tint;
    float3 mapped = hdr / (1.0 + hdr);
    return float4(saturate(mapped), 1.0);
}
"#;

#[derive(Clone, Copy)]
struct PbrQuadSpec {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    depth: f32,
    albedo: [f32; 3],
    normal: [f32; 3],
    roughness: f32,
    metallic: f32,
    ao: f32,
    emissive: [f32; 3],
    velocity: [f32; 2],
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn eval_cook_torrance_cpu(
    n: [f32; 3],
    v: [f32; 3],
    l: [f32; 3],
    radiance: [f32; 3],
    albedo: [f32; 3],
    roughness: f32,
    metallic: f32,
) -> [f32; 3] {
    let pi = std::f32::consts::PI;
    let ndotl = dot3(n, l).max(0.0);
    let ndotv = dot3(n, v).max(1e-4);
    if ndotl <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let h = normalize3([v[0] + l[0], v[1] + l[1], v[2] + l[2]]);
    let ndoth = dot3(n, h).max(0.0);
    let hdotv = dot3(h, v).max(0.0);

    let f0 = [
        0.04 * (1.0 - metallic) + albedo[0] * metallic,
        0.04 * (1.0 - metallic) + albedo[1] * metallic,
        0.04 * (1.0 - metallic) + albedo[2] * metallic,
    ];
    let one_minus = (1.0 - hdotv).clamp(0.0, 1.0);
    let pow5 = one_minus * one_minus * one_minus * one_minus * one_minus;
    let f = [
        f0[0] + (1.0 - f0[0]) * pow5,
        f0[1] + (1.0 - f0[1]) * pow5,
        f0[2] + (1.0 - f0[2]) * pow5,
    ];

    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 / (pi * denom * denom).max(1e-6);

    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    let gv = ndotv / (ndotv * (1.0 - k) + k).max(1e-6);
    let gl = ndotl / (ndotl * (1.0 - k) + k).max(1e-6);
    let g = gv * gl;

    let inv_4 = 1.0 / (4.0 * ndotv * ndotl).max(1e-4);
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let spec = d * g * f[c] * inv_4;
        let kd = (1.0 - f[c]) * (1.0 - metallic);
        let diff = kd * albedo[c] / pi;
        out[c] = (diff + spec) * radiance[c] * ndotl;
    }
    out
}

fn push_pbr_quad(out: &mut Vec<u8>, q: &PbrQuadSpec) {
    let l = (q.x0 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let r = (q.x1 as f32 / IMG_W as f32) * 2.0 - 1.0;
    let t = 1.0 - (q.y0 as f32 / IMG_H as f32) * 2.0;
    let b = 1.0 - (q.y1 as f32 / IMG_H as f32) * 2.0;
    let n = normalize3(q.normal);
    let n_enc = [n[0] * 0.5 + 0.5, n[1] * 0.5 + 0.5, n[2] * 0.5 + 0.5, 1.0];
    let alb = [q.albedo[0], q.albedo[1], q.albedo[2], 1.0];
    let rm = [q.roughness, q.metallic, q.ao, 1.0];
    let em = [q.emissive[0], q.emissive[1], q.emissive[2], 1.0];
    let vel = [
        q.velocity[0] * 0.5 + 0.5,
        q.velocity[1] * 0.5 + 0.5,
        0.0,
        1.0,
    ];
    let positions = [
        [l, t, q.depth],
        [r, t, q.depth],
        [l, b, q.depth],
        [r, t, q.depth],
        [r, b, q.depth],
        [l, b, q.depth],
    ];
    for p in positions {
        for f in p {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for arr in [alb, n_enc, rm, em, vel] {
            for f in arr {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
}

#[test]
fn entry888_deferred_pbr_5mrt_multilight_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "deferred_pbr_5mrt_multilight";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let (gbuf_vs_spv, gbuf_vs_b) = compile_hlsl_stage(
        "entry888_pbr_gbuf_vs.hlsl",
        PBR_GBUF_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (gbuf_ps_spv, gbuf_ps_b) = compile_hlsl_stage(
        "entry888_pbr_gbuf_ps.hlsl",
        PBR_GBUF_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (light_vs_spv, light_vs_b) = compile_hlsl_stage(
        "entry888_pbr_light_vs.hlsl",
        PBR_LIGHT_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (light_ps_spv, light_ps_b) = compile_hlsl_stage(
        "entry888_pbr_light_ps.hlsl",
        PBR_LIGHT_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const RES_GBUF_ALBEDO: u64 = 1001;
    const RES_GBUF_NORMAL: u64 = 1002;
    const RES_GBUF_ROUGH_METAL: u64 = 1003;
    const RES_GBUF_EMISSIVE: u64 = 1004;
    const RES_GBUF_VELOCITY: u64 = 1005;
    const RES_GBUF_DEPTH: u64 = 1006;
    const RES_LIGHT_OUT: u64 = 1007;
    const RES_VB_GBUF: u64 = 1008;
    const RES_VB_FS: u64 = 1009;
    const RES_RB_LIGHT: u64 = 1010;
    const PSO_GBUF: u64 = 1101;
    const PSO_LIGHT: u64 = 1102;

    let quads = [
        // 4 quadrant materials with distinct albedo, normal, roughness/metallic, emissive, velocity
        PbrQuadSpec {
            x0: 4,
            y0: 4,
            x1: 28,
            y1: 28,
            depth: 0.30,
            albedo: [0.82, 0.28, 0.16],
            normal: [0.25, 0.20, -0.95],
            roughness: 0.65,
            metallic: 0.05,
            ao: 0.90,
            emissive: [0.02, 0.0, 0.0],
            velocity: [0.20, -0.10],
        },
        PbrQuadSpec {
            x0: 36,
            y0: 4,
            x1: 60,
            y1: 28,
            depth: 0.45,
            albedo: [0.95, 0.78, 0.32],
            normal: [-0.30, 0.15, -0.94],
            roughness: 0.28,
            metallic: 0.92,
            ao: 1.00,
            emissive: [0.0, 0.03, 0.01],
            velocity: [-0.15, 0.25],
        },
        PbrQuadSpec {
            x0: 4,
            y0: 36,
            x1: 28,
            y1: 60,
            depth: 0.60,
            albedo: [0.14, 0.72, 0.68],
            normal: [0.10, -0.35, -0.93],
            roughness: 0.22,
            metallic: 0.18,
            ao: 0.85,
            emissive: [0.01, 0.04, 0.06],
            velocity: [0.30, 0.30],
        },
        PbrQuadSpec {
            x0: 36,
            y0: 36,
            x1: 60,
            y1: 60,
            depth: 0.35,
            albedo: [0.55, 0.30, 0.85],
            normal: [-0.18, -0.22, -0.96],
            roughness: 0.45,
            metallic: 0.65,
            ao: 0.95,
            emissive: [0.18, 0.06, 0.24],
            velocity: [-0.25, -0.20],
        },
        // Overlapping center pair: near quad drawn FIRST at depth 0.20, far quad drawn SECOND at
        // depth 0.75 so hardware depth test LESS must keep the near quad in [24..40] and only
        // allow the far quad in the outer ring [20..44] \ [24..40].
        PbrQuadSpec {
            x0: 24,
            y0: 24,
            x1: 40,
            y1: 40,
            depth: 0.20,
            albedo: [0.90, 0.90, 0.92],
            normal: [0.0, 0.0, -1.0],
            roughness: 0.35,
            metallic: 0.80,
            ao: 1.00,
            emissive: [0.05, 0.05, 0.02],
            velocity: [0.40, 0.0],
        },
        PbrQuadSpec {
            x0: 20,
            y0: 20,
            x1: 44,
            y1: 44,
            depth: 0.75,
            albedo: [0.22, 0.78, 0.26],
            normal: [0.15, 0.15, -0.98],
            roughness: 0.55,
            metallic: 0.10,
            ao: 0.80,
            emissive: [0.0, 0.08, 0.02],
            velocity: [0.0, -0.35],
        },
    ];

    let mut gbuf_vb = Vec::new();
    for q in &quads {
        push_pbr_quad(&mut gbuf_vb, q);
    }
    let gbuf_vert_count = (quads.len() * 6) as u32;
    let gbuf_stride = (3 + 4 * 5) * 4u32; // 92 bytes

    let mut fs_vb = Vec::new();
    push_fullscreen_pos3_quad(&mut fs_vb);

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(pitch * IMG_H);

    let resources = vec![
        make_tex2d_spec(
            RES_GBUF_ALBEDO,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_GBUF_NORMAL,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_GBUF_ROUGH_METAL,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_GBUF_EMISSIVE,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_GBUF_VELOCITY,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_GBUF_DEPTH,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R32_TYPELESS,
            true,
            false,
        ),
        make_tex2d_spec(
            RES_LIGHT_OUT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_VB_GBUF, gbuf_vb.len() as u64, true, false),
        make_buffer_spec(RES_VB_FS, fs_vb.len() as u64, true, false),
        make_buffer_spec(RES_RB_LIGHT, rb_size, false, true),
    ];

    let mut gbuf_pso = base_gfx_pso(
        PSO_GBUF,
        gbuf_vs_spv,
        Some(gbuf_ps_spv),
        merge_bindings(&[&gbuf_vs_b, &gbuf_ps_b]),
        vec![
            ("POSITION".to_string(), 0, 0),
            ("COLOR".to_string(), 0, 1),
            ("COLOR".to_string(), 1, 2),
            ("COLOR".to_string(), 2, 3),
            ("COLOR".to_string(), 3, 4),
            ("COLOR".to_string(), 4, 5),
        ],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 28,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 2,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 44,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 3,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 60,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 4,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 76,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    gbuf_pso.num_rts = 5;
    gbuf_pso.rtv_formats[0..5].fill(DXGI_FORMAT_R8G8B8A8_UNORM);
    gbuf_pso.depth_enable = true;
    gbuf_pso.depth_write = true;
    gbuf_pso.depth_func = D3D12_COMPARISON_FUNC_LESS;
    gbuf_pso.dsv_format = DXGI_FORMAT_D32_FLOAT;

    let light_pso = base_gfx_pso(
        PSO_LIGHT,
        light_vs_spv,
        Some(light_ps_spv),
        merge_bindings(&[&light_vs_b, &light_ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let t0_b = find_binding(&light_ps_b, &[1], 0);
    let t1_b = find_binding(&light_ps_b, &[1], 1);
    let t2_b = find_binding(&light_ps_b, &[1], 2);
    let t3_b = find_binding(&light_ps_b, &[1], 3);
    let t4_b = find_binding(&light_ps_b, &[1], 4);
    let t5_b = find_binding(&light_ps_b, &[1], 5);

    let light_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: t0_b.spirv_binding,
            kind: t0_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_GBUF_ALBEDO, 0, 1),
        },
        D3d12ExecBoundSlot {
            spirv_binding: t1_b.spirv_binding,
            kind: t1_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_GBUF_NORMAL, 0, 1),
        },
        D3d12ExecBoundSlot {
            spirv_binding: t2_b.spirv_binding,
            kind: t2_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_GBUF_ROUGH_METAL, 0, 1),
        },
        D3d12ExecBoundSlot {
            spirv_binding: t3_b.spirv_binding,
            kind: t3_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_GBUF_EMISSIVE, 0, 1),
        },
        D3d12ExecBoundSlot {
            spirv_binding: t4_b.spirv_binding,
            kind: t4_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::texture_srv_2d(RES_GBUF_VELOCITY, 0, 1),
        },
        D3d12ExecBoundSlot {
            spirv_binding: t5_b.spirv_binding,
            kind: t5_b.kind,
            stages: SHADER_STAGE_FRAGMENT_BIT,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: RES_GBUF_DEPTH,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32_FLOAT,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                first_array_slice: 0,
                array_size: 1,
            },
        },
    ];

    let cmds = vec![
        barrier_cmd(
            RES_GBUF_ALBEDO,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_GBUF_NORMAL,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_GBUF_ROUGH_METAL,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_GBUF_EMISSIVE,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_GBUF_VELOCITY,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_GBUF_DEPTH,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_GBUF_ALBEDO,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_GBUF_NORMAL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.5, 0.5, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_GBUF_ROUGH_METAL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_GBUF_EMISSIVE,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_GBUF_VELOCITY,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.5, 0.5, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: RES_GBUF_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(RES_GBUF_ALBEDO, 0),
                D3d12ExecRenderTarget::mip(RES_GBUF_NORMAL, 0),
                D3d12ExecRenderTarget::mip(RES_GBUF_ROUGH_METAL, 0),
                D3d12ExecRenderTarget::mip(RES_GBUF_EMISSIVE, 0),
                D3d12ExecRenderTarget::mip(RES_GBUF_VELOCITY, 0),
            ],
            dsv: Some(D3d12ExecRenderTarget::mip(RES_GBUF_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_GBUF, 0, gbuf_stride)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GBUF,
            bindings: Vec::new(),
            vertex_count: gbuf_vert_count,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition all 6 G-buffer resources -> PIXEL_SHADER_RESOURCE
        barrier_cmd(
            RES_GBUF_ALBEDO,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_GBUF_NORMAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_GBUF_ROUGH_METAL,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_GBUF_EMISSIVE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_GBUF_VELOCITY,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_GBUF_DEPTH,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_LIGHT_OUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_LIGHT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_LIGHT_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_FS, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_LIGHT,
            bindings: light_slots,
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_LIGHT_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_LIGHT,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_LIGHT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (RES_VB_GBUF, gbuf_vb.as_slice()),
                (RES_VB_FS, fs_vb.as_slice()),
            ],
            &[(RES_RB_LIGHT, rb_size as usize)],
            &[gbuf_pso, light_pso],
            &[],
            &cmds,
            None,
        )
        .expect("5-MRT deferred PBR batch failed");
    assert_eq!(batch.draw_calls, 2);

    let rb = find_rb(&batch.readback_buffers, RES_RB_LIGHT);
    let mut max_diff = 0u8;
    let mut matched = 0u32;
    let mut sky_pixels = 0u32;
    let mut lit_pixels = 0u32;
    let mut near_occluder_pixels = 0u32;

    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let mut best: Option<&PbrQuadSpec> = None;
            let mut best_depth = 1.0f32;
            for q in &quads {
                if x >= q.x0 && x < q.x1 && y >= q.y0 && y < q.y1 && q.depth < best_depth {
                    best_depth = q.depth;
                    best = Some(q);
                }
            }

            let expected = if let Some(q) = best {
                lit_pixels += 1;
                if (q.depth - 0.20).abs() < 1e-4 {
                    near_occluder_pixels += 1;
                }
                let n_unit = normalize3(q.normal);
                let albedo = [
                    quantize_unorm8(q.albedo[0]),
                    quantize_unorm8(q.albedo[1]),
                    quantize_unorm8(q.albedo[2]),
                ];
                let n_dec = [
                    quantize_unorm8(n_unit[0] * 0.5 + 0.5) * 2.0 - 1.0,
                    quantize_unorm8(n_unit[1] * 0.5 + 0.5) * 2.0 - 1.0,
                    quantize_unorm8(n_unit[2] * 0.5 + 0.5) * 2.0 - 1.0,
                ];
                let n = normalize3(n_dec);
                let roughness = quantize_unorm8(q.roughness).clamp(0.08, 1.0);
                let metallic = quantize_unorm8(q.metallic).clamp(0.0, 1.0);
                let ao = quantize_unorm8(q.ao).clamp(0.0, 1.0);
                let emissive = [
                    quantize_unorm8(q.emissive[0]),
                    quantize_unorm8(q.emissive[1]),
                    quantize_unorm8(q.emissive[2]),
                ];
                let vel = [
                    quantize_unorm8(q.velocity[0] * 0.5 + 0.5) * 2.0 - 1.0,
                    quantize_unorm8(q.velocity[1] * 0.5 + 0.5) * 2.0 - 1.0,
                ];

                let uv_x = (x as f32 + 0.5) / 64.0;
                let uv_y = (y as f32 + 0.5) / 64.0;
                let world_pos = [uv_x * 2.0 - 1.0, 1.0 - uv_y * 2.0, q.depth * 2.0];
                let cam_pos = [0.0, 0.0, -1.5];
                let v = normalize3([
                    cam_pos[0] - world_pos[0],
                    cam_pos[1] - world_pos[1],
                    cam_pos[2] - world_pos[2],
                ]);

                let l0_dir = normalize3([0.45, 0.65, -0.61]);
                let c0 = eval_cook_torrance_cpu(
                    n,
                    v,
                    l0_dir,
                    [1.10, 1.00, 0.88],
                    albedo,
                    roughness,
                    metallic,
                );

                let l1_vec = [
                    -0.65 - world_pos[0],
                    0.55 - world_pos[1],
                    -0.25 - world_pos[2],
                ];
                let l1_d2 = dot3(l1_vec, l1_vec);
                let l1_inv = 1.0 / l1_d2.max(1e-6).sqrt();
                let l1_dir = [l1_vec[0] * l1_inv, l1_vec[1] * l1_inv, l1_vec[2] * l1_inv];
                let l1_att = 1.0 / (1.0 + 1.5 * l1_d2);
                let c1 = eval_cook_torrance_cpu(
                    n,
                    v,
                    l1_dir,
                    [1.40 * l1_att, 0.85 * l1_att, 0.55 * l1_att],
                    albedo,
                    roughness,
                    metallic,
                );

                let l2_vec = [
                    0.70 - world_pos[0],
                    -0.50 - world_pos[1],
                    -0.20 - world_pos[2],
                ];
                let l2_d2 = dot3(l2_vec, l2_vec);
                let l2_inv = 1.0 / l2_d2.max(1e-6).sqrt();
                let l2_dir = [l2_vec[0] * l2_inv, l2_vec[1] * l2_inv, l2_vec[2] * l2_inv];
                let l2_att = 1.0 / (1.0 + 1.5 * l2_d2);
                let c2 = eval_cook_torrance_cpu(
                    n,
                    v,
                    l2_dir,
                    [0.55 * l2_att, 0.88 * l2_att, 1.45 * l2_att],
                    albedo,
                    roughness,
                    metallic,
                );

                let vel_len = (vel[0] * vel[0] + vel[1] * vel[1]).sqrt();
                let vel_tint = [
                    0.08 * vel_len * 0.4,
                    0.08 * vel_len * 0.6,
                    0.08 * vel_len * 1.0,
                ];
                let mut out_px = [0u8; 4];
                for c in 0..3 {
                    let hdr =
                        0.06 * albedo[c] * ao + c0[c] + c1[c] + c2[c] + emissive[c] + vel_tint[c];
                    let mapped = hdr / (1.0 + hdr);
                    out_px[c] = unorm8(mapped);
                }
                out_px[3] = 255;
                out_px
            } else {
                sky_pixels += 1;
                [unorm8(0.04), unorm8(0.06), unorm8(0.10), 255]
            };

            let got = read_rgba8(rb, pitch, x, y);
            let diff = max_rgba_diff(got, expected);
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1,
                "{label} ({}): pixel ({x},{y}) mismatch: got={got:?} expected={expected:?} diff={diff}",
                caps.device_name,
            );
            matched += 1;
        }
    }

    assert_eq!(matched, IMG_W * IMG_H);
    assert_eq!(near_occluder_pixels, 16 * 16);
    assert!(sky_pixels > 1000 && lit_pixels > 2000);
    eprintln!(
        "[entry888 PASS] {label} on `{}`: matched={matched}/{} max_diff={max_diff} LSB lit={lit_pixels} sky={sky_pixels} near_occluder={near_occluder_pixels}",
        caps.device_name,
        IMG_W * IMG_H,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RES_GBUF_ALBEDO,
            RES_GBUF_NORMAL,
            RES_GBUF_ROUGH_METAL,
            RES_GBUF_EMISSIVE,
            RES_GBUF_VELOCITY,
            RES_GBUF_DEPTH,
            RES_LIGHT_OUT,
            RES_VB_GBUF,
            RES_VB_FS,
            RES_RB_LIGHT,
        ],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Compute Groupshared Blelloch Exclusive Prefix-Sum Scan (512 Elements)
// ============================================================================

const BLELLOCH_SCAN_CS_HLSL: &str = r#"
StructuredBuffer<uint> g_in : register(t0);
RWStructuredBuffer<uint> g_out : register(u0);

groupshared uint s_data[512];

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint ai = 2u * tid;
    uint bi = ai + 1u;

    s_data[ai] = g_in[ai];
    s_data[bi] = g_in[bi];

    // Up-sweep (parallel reduction) phase
    uint offset = 1u;
    [unroll]
    for (uint d = 256u; d > 0u; d >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (tid < d) {
            uint idx_a = offset * (2u * tid + 1u) - 1u;
            uint idx_b = offset * (2u * tid + 2u) - 1u;
            s_data[idx_b] += s_data[idx_a];
        }
        offset <<= 1u;
    }

    // Record total sum and zero root for exclusive scan
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        g_out[512] = s_data[511];
        s_data[511] = 0u;
    }

    // Down-sweep phase
    [unroll]
    for (uint d2 = 1u; d2 < 512u; d2 <<= 1u) {
        offset >>= 1u;
        GroupMemoryBarrierWithGroupSync();
        if (tid < d2) {
            uint idx_a = offset * (2u * tid + 1u) - 1u;
            uint idx_b = offset * (2u * tid + 2u) - 1u;
            uint t = s_data[idx_a];
            s_data[idx_a] = s_data[idx_b];
            s_data[idx_b] += t;
        }
    }

    GroupMemoryBarrierWithGroupSync();
    g_out[ai] = s_data[ai];
    g_out[bi] = s_data[bi];
}
"#;

#[test]
fn entry888_compute_blelloch_exclusive_scan_512_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "compute_blelloch_exclusive_scan_512";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry888_blelloch_scan_cs.hlsl",
        BLELLOCH_SCAN_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );

    const N: usize = 512;
    const RES_IN_UPLOAD: u64 = 2001;
    const RES_IN_DEV: u64 = 2002;
    const RES_OUT_DEV: u64 = 2003;
    const RES_OUT_RB: u64 = 2004;
    const PSO_SCAN: u64 = 2101;

    let mut inputs = Vec::with_capacity(N);
    let mut in_bytes = Vec::with_capacity(N * 4);
    for i in 0..N {
        let v = (((i as u32).wrapping_mul(37).wrapping_add(13)) % 251) + 1;
        inputs.push(v);
        in_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let mut expected_scan = Vec::with_capacity(N);
    let mut running = 0u32;
    for &v in &inputs {
        expected_scan.push(running);
        running = running.wrapping_add(v);
    }
    let expected_total = running;

    let in_size = (N * 4) as u64;
    let out_size = ((N + 1) * 4) as u64;

    let resources = vec![
        make_buffer_spec(RES_IN_UPLOAD, in_size, true, false),
        make_buffer_spec(RES_IN_DEV, in_size, false, false),
        make_buffer_spec(RES_OUT_DEV, out_size, false, false),
        make_buffer_spec(RES_OUT_RB, out_size, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_SCAN,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    };

    let t0_b = find_binding(&cs_b, &[2], 0);
    let u0_b = find_binding(&cs_b, &[4], 0);

    let cs_slots = vec![
        D3d12ExecBoundSlot {
            spirv_binding: t0_b.spirv_binding,
            kind: t0_b.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: RES_IN_DEV,
                offset: 0,
                size: in_size,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: u0_b.spirv_binding,
            kind: u0_b.kind,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: RES_OUT_DEV,
                offset: 0,
                size: out_size,
            },
        },
    ];

    let cmds = vec![
        barrier_cmd(
            RES_IN_DEV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RES_IN_DEV,
            dst_offset: 0,
            src_id: RES_IN_UPLOAD,
            src_offset: 0,
            num_bytes: in_size,
        },
        barrier_cmd(
            RES_IN_DEV,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_OUT_DEV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SCAN,
            bindings: cs_slots,
            x: 1,
            y: 1,
            z: 1,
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
            num_bytes: out_size,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(RES_IN_UPLOAD, in_bytes.as_slice())],
            &[(RES_OUT_RB, out_size as usize)],
            &[],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("Blelloch scan batch failed");
    assert_eq!(batch.compute_dispatches, 1);

    let rb = find_rb(&batch.readback_buffers, RES_OUT_RB);
    assert!(rb.len() >= (N + 1) * 4);
    for (i, &exp) in expected_scan.iter().enumerate() {
        let off = i * 4;
        let got = u32::from_le_bytes([rb[off], rb[off + 1], rb[off + 2], rb[off + 3]]);
        assert_eq!(
            got, exp,
            "{label} ({}): scan[{i}] mismatch: got={got} expected={exp}",
            caps.device_name,
        );
    }
    let total_off = N * 4;
    let got_total = u32::from_le_bytes([
        rb[total_off],
        rb[total_off + 1],
        rb[total_off + 2],
        rb[total_off + 3],
    ]);
    assert_eq!(
        got_total, expected_total,
        "{label} ({}): total sum mismatch: got={got_total} expected={expected_total}",
        caps.device_name,
    );
    eprintln!(
        "[entry888 PASS] {label} on `{}`: exact={N}/{N} total_sum={got_total}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[RES_IN_UPLOAD, RES_IN_DEV, RES_OUT_DEV, RES_OUT_RB],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 4x MSAA Resolve -> Texture2DArray Slices + Cross-Slice Copy + Blit
// ============================================================================

const MSAA_SCENE_VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 color : COLOR0;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.color = input.color;
    return o;
}
"#;

const MSAA_SCENE_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 color : COLOR0;
};

float4 main(PsIn input) : SV_Target0 {
    return input.color;
}
"#;

const ARRAY_COMPOSITE_VS_HLSL: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};

float4 main(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

const ARRAY_COMPOSITE_PS_HLSL: &str = r#"
Texture2DArray<float4> g_slices : register(t0);

float4 main(float4 sv_pos : SV_Position) : SV_Target0 {
    int px = int(sv_pos.x);
    int py = int(sv_pos.y);
    int sx = (px % 32) * 2;
    int sy = (py % 32) * 2;

    if (px < 32 && py < 32) {
        return g_slices.Load(int4(sx, sy, 0, 0));
    } else if (px >= 32 && py < 32) {
        return g_slices.Load(int4(sx, sy, 1, 0));
    } else if (px < 32 && py >= 32) {
        return g_slices.Load(int4(sx, sy, 2, 0));
    } else {
        float4 c0 = g_slices.Load(int4(sx, sy, 0, 0));
        float4 c2 = g_slices.Load(int4(sx, sy, 2, 0));
        return float4(0.5 * c0.rgb + 0.5 * c2.rgb, 1.0);
    }
}
"#;

fn push_colored_tri(out: &mut Vec<u8>, p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], col: [f32; 4]) {
    for p in [p0, p1, p2] {
        for f in p {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for c in col {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_colored_px_rect(
    out: &mut Vec<u8>,
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    col: [f32; 4],
) {
    let l = (x0 as f32 / w as f32) * 2.0 - 1.0;
    let r = (x1 as f32 / w as f32) * 2.0 - 1.0;
    let t = 1.0 - (y0 as f32 / h as f32) * 2.0;
    let b = 1.0 - (y1 as f32 / h as f32) * 2.0;
    push_colored_tri(out, [l, t, 0.5], [r, t, 0.5], [l, b, 0.5], col);
    push_colored_tri(out, [r, t, 0.5], [r, b, 0.5], [l, b, 0.5], col);
}

#[test]
fn entry888_msaa4x_resolve_tex2darray_cross_slice_blit_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "msaa4x_resolve_tex2darray_cross_slice_blit";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let (scene_vs_spv, scene_vs_b) = compile_hlsl_stage(
        "entry888_msaa_scene_vs.hlsl",
        MSAA_SCENE_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (scene_ps_spv, scene_ps_b) = compile_hlsl_stage(
        "entry888_msaa_scene_ps.hlsl",
        MSAA_SCENE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (comp_vs_spv, comp_vs_b) = compile_hlsl_stage(
        "entry888_arr_comp_vs.hlsl",
        ARRAY_COMPOSITE_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (comp_ps_spv, comp_ps_b) = compile_hlsl_stage(
        "entry888_arr_comp_ps.hlsl",
        ARRAY_COMPOSITE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const RES_MSAA_A: u64 = 3001;
    const RES_MSAA_B: u64 = 3002;
    const RES_TEX_ARR: u64 = 3003;
    const RES_COMP_OUT: u64 = 3004;
    const RES_VB_A: u64 = 3005;
    const RES_VB_B: u64 = 3006;
    const RES_VB_FS: u64 = 3007;
    const RES_RB_SLICE0: u64 = 3008;
    const RES_RB_SLICE1: u64 = 3009;
    const RES_RB_SLICE2: u64 = 3010;
    const RES_RB_COMP: u64 = 3011;
    const PSO_MSAA: u64 = 3101;
    const PSO_COMP: u64 = 3102;

    // Scene A: slightly tilted red triangle (produces 4x MSAA partial-coverage edge pixels)
    // + solid pure-green interior rect [8..24, 38..54].
    let mut vb_a = Vec::new();
    push_colored_tri(
        &mut vb_a,
        [-0.95, 0.90, 0.5],
        [-0.95, -0.95, 0.5],
        [0.90, -0.85, 0.5],
        [1.0, 0.0, 0.0, 1.0],
    );
    push_colored_px_rect(&mut vb_a, IMG_W, IMG_H, 8, 38, 24, 54, [0.0, 1.0, 0.0, 1.0]);

    // Scene B: slightly tilted blue triangle in upper-right + solid pure-yellow interior rect [38..54, 8..24].
    let mut vb_b = Vec::new();
    push_colored_tri(
        &mut vb_b,
        [-0.90, 0.95, 0.5],
        [0.95, 0.95, 0.5],
        [0.85, -0.90, 0.5],
        [0.0, 0.0, 1.0, 1.0],
    );
    push_colored_px_rect(&mut vb_b, IMG_W, IMG_H, 38, 8, 54, 24, [1.0, 1.0, 0.0, 1.0]);

    let mut vb_fs = Vec::new();
    push_fullscreen_pos3_quad(&mut vb_fs);

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(pitch * IMG_H);

    let resources = vec![
        D3d12ExecResourceSpec {
            id: RES_MSAA_A,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: IMG_W,
                height: IMG_H,
                mip_levels: 1,
                sample_count: 4,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RES_MSAA_B,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: IMG_W,
                height: IMG_H,
                mip_levels: 1,
                sample_count: 4,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: RES_TEX_ARR,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3, // TEXTURE2D
                width: IMG_W,
                height: IMG_H,
                depth_or_array_size: 3,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        make_tex2d_spec(
            RES_COMP_OUT,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_VB_A, vb_a.len() as u64, true, false),
        make_buffer_spec(RES_VB_B, vb_b.len() as u64, true, false),
        make_buffer_spec(RES_VB_FS, vb_fs.len() as u64, true, false),
        make_buffer_spec(RES_RB_SLICE0, rb_size, false, true),
        make_buffer_spec(RES_RB_SLICE1, rb_size, false, true),
        make_buffer_spec(RES_RB_SLICE2, rb_size, false, true),
        make_buffer_spec(RES_RB_COMP, rb_size, false, true),
    ];

    let mut msaa_pso = base_gfx_pso(
        PSO_MSAA,
        scene_vs_spv,
        Some(scene_ps_spv),
        merge_bindings(&[&scene_vs_b, &scene_ps_b]),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    msaa_pso.sample_count = 4;

    let comp_pso = base_gfx_pso(
        PSO_COMP,
        comp_vs_spv,
        Some(comp_ps_spv),
        merge_bindings(&[&comp_vs_b, &comp_ps_b]),
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let arr_t0 = find_binding(&comp_ps_b, &[1, 8], 0);
    let comp_slots = vec![D3d12ExecBoundSlot {
        spirv_binding: arr_t0.spirv_binding,
        kind: arr_t0.kind,
        stages: SHADER_STAGE_FRAGMENT_BIT,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id: RES_TEX_ARR,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 3,
        },
    }];

    let cmds = vec![
        // Render Scene A into 4x MSAA target A
        barrier_cmd(
            RES_MSAA_A,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_MSAA_A,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.2, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_MSAA_A, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_A, 0, 28)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA,
            bindings: Vec::new(),
            vertex_count: 9,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Render Scene B into 4x MSAA target B
        barrier_cmd(
            RES_MSAA_B,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_MSAA_B,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.2, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_MSAA_B, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_B, 0, 28)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MSAA,
            bindings: Vec::new(),
            vertex_count: 9,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Resolve MSAA A -> slice 0, MSAA B -> slice 1
        D3d12ExecCommand::ResolveSubresource {
            dst_id: RES_TEX_ARR,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: RES_MSAA_A,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [IMG_W, IMG_H],
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: RES_TEX_ARR,
            dst_mip: 0,
            dst_array_slice: 1,
            dst_offset: [0, 0],
            src_id: RES_MSAA_B,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [IMG_W, IMG_H],
        },
        // Cross-slice CopyTextureRegion: slice 1 -> slice 2 inside the same Texture2DArray
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: RES_TEX_ARR,
            dst_mip: 0,
            dst_array_slice: 2,
            dst_offset: [0, 0, 0],
            src_id: RES_TEX_ARR,
            src_mip: 0,
            src_array_slice: 1,
            src_offset: [0, 0, 0],
            extent: [IMG_W, IMG_H, 1],
        },
        // Composite all 3 slices into RES_COMP_OUT
        barrier_cmd(
            RES_TEX_ARR,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            RES_COMP_OUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_COMP_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_COMP_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB_FS, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_COMP,
            bindings: comp_slots,
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Read back all 3 array slices + composite output
        barrier_cmd(
            RES_TEX_ARR,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_COMP_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_SLICE0,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_TEX_ARR,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_SLICE1,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_TEX_ARR,
            src_mip: 0,
            src_array_slice: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_SLICE2,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_TEX_ARR,
            src_mip: 0,
            src_array_slice: 2,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_COMP,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_COMP_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (RES_VB_A, vb_a.as_slice()),
                (RES_VB_B, vb_b.as_slice()),
                (RES_VB_FS, vb_fs.as_slice()),
            ],
            &[
                (RES_RB_SLICE0, rb_size as usize),
                (RES_RB_SLICE1, rb_size as usize),
                (RES_RB_SLICE2, rb_size as usize),
                (RES_RB_COMP, rb_size as usize),
            ],
            &[msaa_pso, comp_pso],
            &[],
            &cmds,
            None,
        )
        .expect("4x MSAA resolve + Texture2DArray cross-slice batch failed");
    assert_eq!(batch.draw_calls, 3);

    let s0 = find_rb(&batch.readback_buffers, RES_RB_SLICE0);
    let s1 = find_rb(&batch.readback_buffers, RES_RB_SLICE1);
    let s2 = find_rb(&batch.readback_buffers, RES_RB_SLICE2);
    let comp = find_rb(&batch.readback_buffers, RES_RB_COMP);

    // 1. Verify genuine 4x MSAA intermediate coverage pixels on both resolved slices
    let mut aa_pixels_s0 = 0u32;
    let mut aa_pixels_s1 = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let p0 = read_rgba8(s0, pitch, x, y);
            if p0[0] > 0 && p0[0] < 255 && p0[1] == 0 {
                aa_pixels_s0 += 1;
            }
            let p1 = read_rgba8(s1, pitch, x, y);
            if p1[2] > 0 && p1[2] < 255 && p1[0] == 0 {
                aa_pixels_s1 += 1;
            }
            // 2. Verify slice 2 is bit-exact identical to slice 1 across all 4096 texels
            let p2 = read_rgba8(s2, pitch, x, y);
            assert_eq!(
                p2, p1,
                "{label} ({}): cross-slice copy mismatch at ({x},{y}): slice2={p2:?} slice1={p1:?}",
                caps.device_name,
            );
        }
    }
    assert!(
        aa_pixels_s0 >= 20,
        "{label} ({}): expected >=20 4x MSAA antialiased pixels on slice 0, got {aa_pixels_s0}",
        caps.device_name,
    );
    assert!(
        aa_pixels_s1 >= 20,
        "{label} ({}): expected >=20 4x MSAA antialiased pixels on slice 1, got {aa_pixels_s1}",
        caps.device_name,
    );

    // Verify solid interior blocks on slice 0 (green) and slice 1/2 (yellow)
    assert_eq!(read_rgba8(s0, pitch, 16, 46), [0, 255, 0, 255]);
    assert_eq!(read_rgba8(s1, pitch, 46, 16), [255, 255, 0, 255]);
    assert_eq!(read_rgba8(s2, pitch, 46, 16), [255, 255, 0, 255]);

    // 3. Verify composite output matches CPU reference across all 4096/4096 pixels
    let mut comp_max_diff = 0u8;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let sx = (x % 32) * 2;
            let sy = (y % 32) * 2;
            let expected = if x < 32 && y < 32 {
                read_rgba8(s0, pitch, sx, sy)
            } else if x >= 32 && y < 32 {
                read_rgba8(s1, pitch, sx, sy)
            } else if x < 32 && y >= 32 {
                read_rgba8(s2, pitch, sx, sy)
            } else {
                let c0 = read_rgba8(s0, pitch, sx, sy);
                let c2 = read_rgba8(s2, pitch, sx, sy);
                [
                    unorm8(0.5 * (f32::from(c0[0]) / 255.0) + 0.5 * (f32::from(c2[0]) / 255.0)),
                    unorm8(0.5 * (f32::from(c0[1]) / 255.0) + 0.5 * (f32::from(c2[1]) / 255.0)),
                    unorm8(0.5 * (f32::from(c0[2]) / 255.0) + 0.5 * (f32::from(c2[2]) / 255.0)),
                    255,
                ]
            };
            let got = read_rgba8(comp, pitch, x, y);
            let diff = max_rgba_diff(got, expected);
            comp_max_diff = comp_max_diff.max(diff);
            assert!(
                diff <= 1,
                "{label} ({}): composite ({x},{y}) mismatch: got={got:?} expected={expected:?} diff={diff}",
                caps.device_name,
            );
        }
    }

    // Verify top-right quadrant (slice 1) == bottom-left quadrant (slice 2) bit-exact
    for y in 0..32 {
        for x in 0..32 {
            let q_tr = read_rgba8(comp, pitch, x + 32, y);
            let q_bl = read_rgba8(comp, pitch, x, y + 32);
            assert_eq!(
                q_tr, q_bl,
                "{label}: quadrant slice1 vs slice2 mismatch at ({x},{y})"
            );
        }
    }

    eprintln!(
        "[entry888 PASS] {label} on `{}`: aa_s0={aa_pixels_s0} aa_s1={aa_pixels_s1} slice1_vs_slice2=4096/4096 bit-exact comp=4096/4096 max_diff={comp_max_diff} LSB",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RES_MSAA_A,
            RES_MSAA_B,
            RES_TEX_ARR,
            RES_COMP_OUT,
            RES_VB_A,
            RES_VB_B,
            RES_VB_FS,
            RES_RB_SLICE0,
            RES_RB_SLICE1,
            RES_RB_SLICE2,
            RES_RB_COMP,
        ],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: TRIANGLESTRIP + IBStripCutValue Primitive Restart (0xFFFF & 0xFFFFFFFF)
// ============================================================================

#[test]
fn entry888_trianglestrip_ibstripcut_primitive_restart_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "trianglestrip_ibstripcut_primitive_restart";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry888_stripcut_vs.hlsl",
        MSAA_SCENE_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry888_stripcut_ps.hlsl",
        MSAA_SCENE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    const RES_RT_16: u64 = 4001;
    const RES_RT_32: u64 = 4002;
    const RES_VB: u64 = 4003;
    const RES_IB_16: u64 = 4004;
    const RES_IB_32: u64 = 4005;
    const RES_RB_16: u64 = 4006;
    const RES_RB_32: u64 = 4007;
    const PSO_CUT16: u64 = 4101;
    const PSO_CUT32: u64 = 4102;

    let clear_rgba = [16u8, 16, 24, 255];
    let clear_f32 = [
        f32::from(clear_rgba[0]) / 255.0,
        f32::from(clear_rgba[1]) / 255.0,
        f32::from(clear_rgba[2]) / 255.0,
        1.0,
    ];

    struct StripQuad {
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
        rgba: [u8; 4],
    }

    let quads = [
        StripQuad {
            x0: 6,
            y0: 6,
            x1: 24,
            y1: 24,
            rgba: [255, 48, 48, 255],
        },
        StripQuad {
            x0: 40,
            y0: 6,
            x1: 58,
            y1: 24,
            rgba: [48, 255, 48, 255],
        },
        StripQuad {
            x0: 6,
            y0: 40,
            x1: 24,
            y1: 58,
            rgba: [48, 96, 255, 255],
        },
        StripQuad {
            x0: 40,
            y0: 40,
            x1: 58,
            y1: 58,
            rgba: [255, 224, 48, 255],
        },
    ];

    // 4 disconnected quads = 16 vertices (4 per quad in TRIANGLESTRIP order: TL, TR, BL, BR)
    let mut vb_bytes = Vec::new();
    for q in &quads {
        let l = (q.x0 as f32 / IMG_W as f32) * 2.0 - 1.0;
        let r = (q.x1 as f32 / IMG_W as f32) * 2.0 - 1.0;
        let t = 1.0 - (q.y0 as f32 / IMG_H as f32) * 2.0;
        let b = 1.0 - (q.y1 as f32 / IMG_H as f32) * 2.0;
        let col = [
            f32::from(q.rgba[0]) / 255.0,
            f32::from(q.rgba[1]) / 255.0,
            f32::from(q.rgba[2]) / 255.0,
            1.0,
        ];
        for p in [[l, t, 0.5], [r, t, 0.5], [l, b, 0.5], [r, b, 0.5]] {
            for f in p {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
            for c in col {
                vb_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
    }

    let indices_16: [u16; 19] = [
        0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7, 0xFFFF, 8, 9, 10, 11, 0xFFFF, 12, 13, 14, 15,
    ];
    let mut ib16_bytes = Vec::with_capacity(indices_16.len() * 2);
    for idx in indices_16 {
        ib16_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    let indices_32: [u32; 19] = [
        0,
        1,
        2,
        3,
        0xFFFF_FFFF,
        4,
        5,
        6,
        7,
        0xFFFF_FFFF,
        8,
        9,
        10,
        11,
        0xFFFF_FFFF,
        12,
        13,
        14,
        15,
    ];
    let mut ib32_bytes = Vec::with_capacity(indices_32.len() * 4);
    for idx in indices_32 {
        ib32_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    let pitch = aligned_pitch(IMG_W * 4);
    let rb_size = u64::from(pitch * IMG_H);

    let resources = vec![
        make_tex2d_spec(
            RES_RT_16,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(
            RES_RT_32,
            IMG_W,
            IMG_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(RES_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(RES_IB_16, ib16_bytes.len() as u64, true, false),
        make_buffer_spec(RES_IB_32, ib32_bytes.len() as u64, true, false),
        make_buffer_spec(RES_RB_16, rb_size, false, true),
        make_buffer_spec(RES_RB_32, rb_size, false, true),
    ];

    let input_elems = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 12,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
    ];
    let merged_b = merge_bindings(&[&vs_b, &ps_b]);
    let pso_16 = base_gfx_pso(
        PSO_CUT16,
        vs_spv.clone(),
        Some(ps_spv.clone()),
        merged_b.clone(),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        input_elems.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let pso_32 = base_gfx_pso(
        PSO_CUT32,
        vs_spv,
        Some(ps_spv),
        merged_b,
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        input_elems,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    exec.set_graphics_pso_ext(
        PSO_CUT16,
        D3d12ExecGraphicsPsoExt::default().with_strip_cut_value(D3d12ExecStripCutValue::Cut0xFFFF),
    );
    exec.set_graphics_pso_ext(
        PSO_CUT32,
        D3d12ExecGraphicsPsoExt::default()
            .with_strip_cut_value(D3d12ExecStripCutValue::Cut0xFFFFFFFF),
    );

    let cmds = vec![
        // Subtest A: 16-bit R16_UINT index buffer with 0xFFFF primitive restart
        barrier_cmd(
            RES_RT_16,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RT_16,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT_16, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, IMG_W as f32, IMG_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, IMG_W as i32, IMG_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB, 0, 28)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((RES_IB_16, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_CUT16,
            bindings: Vec::new(),
            index_count: 19,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_RT_16,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_16,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_RT_16,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Subtest B: 32-bit R32_UINT index buffer with 0xFFFFFFFF primitive restart
        barrier_cmd(
            RES_RT_32,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RT_32,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RT_32, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(RES_VB, 0, 28)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((RES_IB_32, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_CUT32,
            bindings: Vec::new(),
            index_count: 19,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_RT_32,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_32,
            dst_offset: 0,
            row_pitch: pitch,
            width: IMG_W,
            height: IMG_H,
            src_tex_id: RES_RT_32,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (RES_VB, vb_bytes.as_slice()),
                (RES_IB_16, ib16_bytes.as_slice()),
                (RES_IB_32, ib32_bytes.as_slice()),
            ],
            &[(RES_RB_16, rb_size as usize), (RES_RB_32, rb_size as usize)],
            &[pso_16, pso_32],
            &[],
            &cmds,
            None,
        )
        .expect("TRIANGLESTRIP IBStripCutValue batch failed");
    assert_eq!(batch.draw_calls, 2);

    let rb16 = find_rb(&batch.readback_buffers, RES_RB_16);
    let rb32 = find_rb(&batch.readback_buffers, RES_RB_32);

    let mut quad_pixels = 0u32;
    let mut bg_pixels = 0u32;
    for y in 0..IMG_H {
        for x in 0..IMG_W {
            let mut expected = clear_rgba;
            let mut in_quad = false;
            for q in &quads {
                if x >= q.x0 && x < q.x1 && y >= q.y0 && y < q.y1 {
                    expected = q.rgba;
                    in_quad = true;
                    break;
                }
            }
            if in_quad {
                quad_pixels += 1;
            } else {
                bg_pixels += 1;
            }
            let got16 = read_rgba8(rb16, pitch, x, y);
            let got32 = read_rgba8(rb32, pitch, x, y);
            assert_eq!(
                got16, expected,
                "{label} ({}): 0xFFFF strip-cut mismatch at ({x},{y}): got={got16:?} expected={expected:?}",
                caps.device_name,
            );
            assert_eq!(
                got32, expected,
                "{label} ({}): 0xFFFFFFFF strip-cut mismatch at ({x},{y}): got={got32:?} expected={expected:?}",
                caps.device_name,
            );
        }
    }
    assert_eq!(quad_pixels, 4 * 18 * 18);
    assert_eq!(bg_pixels, IMG_W * IMG_H - quad_pixels);
    eprintln!(
        "[entry888 PASS] {label} on `{}`: 0xFFFF=4096/4096 (0 LSB), 0xFFFFFFFF=4096/4096 (0 LSB), quad_px={quad_pixels} corridor_bg_px={bg_pixels}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RES_RT_16, RES_RT_32, RES_VB, RES_IB_16, RES_IB_32, RES_RB_16, RES_RB_32,
        ],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
