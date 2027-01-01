//! Entry #897: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Compute Sphere-Traced SDF Scene (`entry897_compute_sdf_soft_shadows_ao_dual_adapter`):**
//!    - Runs a `64x64` `cs_6_0` sphere-tracer evaluating an analytical sphere over a checkerboard
//!      plane with 6-tap finite-difference surface normals, secondary soft-shadow ray march, and
//!      4-step SDF ambient occlusion.
//!    - Verifies exact `4096/4096` pixel parity (`<= 1 LSB`) against a pure-Rust CPU reference
//!      raymarcher, confirms physical sky/sphere/shadow/AO contrast, and verifies zero-leak
//!      teardown.
//!
//! 2. **Signed & Unsigned Integer Texture UAV Read-Modify-Write (`entry897_int_uav_rmw_uint16_sint8_dual_adapter`):**
//!    - Uploads deterministic initial integer patterns into `32x32` `R16G16B16A16_UINT` and
//!      `R8G8B8A8_SINT` textures (including negative signed `i8` channels covering `-128..=127`).
//!    - Dispatches a `cs_6_0` compute shader performing in-place bitwise XOR, bit-shifts, and
//!      signed clamping RMW on both storage images simultaneously.
//!    - Reads back exact bytes and verifies bit-exact `1024/1024` texel parity (`0` mismatches)
//!      across all `4096` `u16` channels and all `4096` `i8` channels + zero-leak teardown.
//!
//! 3. **Dynamic Scissor-Rect Clipping (`RSSetScissorRects`) over 4 Full-Screen Draws (`entry897_dynamic_scissor_rect_clipping_4pass_dual_adapter`):**
//!    - Clears a `64x64` `R8G8B8A8_UNORM` RTV and issues 4 overlapping full-screen solid-color
//!      draws within a single render pass, changing only `SetScissors` (nested concentric frames
//!      plus an offset quadrant) and the 256-byte CBV color offset between draws.
//!    - Verifies exact `4096/4096` (`0 LSB`) pixel parity and exact 1-pixel boundary transitions
//!      along every scissor edge + zero-leak teardown.
//!
//! 4. **4-CommandList Single `ExecuteCommandLists` Batch Execution (`entry897_four_command_list_single_execute_batch_dual_adapter`):**
//!    - Records 4 separate D3D12 command lists:
//!      - List 0: Clear target RTV to sentinel magenta + upload `64x64` source texture.
//!      - List 1: Compute shader fills left half (`x < 32`) from source texture via storage UAV.
//!      - List 2: Graphics shader draws right half (`x >= 32`, clipped via scissor) sampling the
//!        source texture via SRV + point sampler.
//!      - List 3: Transitions target to `COPY_SOURCE` and copies to readback buffer.
//!    - Submits all 4 lists in a single `execute_command_lists(&[&cl0, &cl1, &cl2, &cl3])` call,
//!      verifying strict sequential cross-list ordering (`4096/4096` exact pixels, `0 LSB`) and
//!      zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R16G16B16A16_UINT: u32 = 12;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_SINT: u32 = 32;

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

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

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
    let dir = std::env::temp_dir().join(format!("al_entry897_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor_in_dir(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, AdapterCaps)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry897 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry897] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry897 skip] {label}: executor init failed ({e:?})");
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
        max_lod: 15.0,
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

fn make_fullscreen_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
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
        "[entry897 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        mat_res.len(),
        mat_heaps.len(),
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: active slab leak");
    assert_eq!(ring.resident_slab_bytes, 0, "{label}: resident slab leak");
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroy leak"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retire leak"
    );
    assert_eq!(tracked, 0, "{label}: tracked allocated bytes leak");
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
    assert!(
        mat_res.is_empty(),
        "{label}: materialized resource leak: {mat_res:?}"
    );
    assert!(
        mat_heaps.is_empty(),
        "{label}: materialized heap leak: {mat_heaps:?}"
    );
}

// ============================================================================
// Test 1: Compute Sphere-Traced SDF Scene (Sphere + Plane + Soft Shadow + AO)
// ============================================================================

const SDF_RAYMARCH_CS_HLSL: &str = r#"
RWTexture2D<float4> gOut : register(u0);

float sdf_sphere(float3 p, float3 c, float r) {
    return length(p - c) - r;
}

float sdf_scene(float3 p) {
    float d_sphere = sdf_sphere(p, float3(0.0, 0.85, 0.0), 0.75);
    float d_plane = p.y;
    return min(d_sphere, d_plane);
}

float3 calc_normal(float3 p) {
    float e = 0.002;
    float nx = sdf_scene(p + float3(e, 0.0, 0.0)) - sdf_scene(p - float3(e, 0.0, 0.0));
    float ny = sdf_scene(p + float3(0.0, e, 0.0)) - sdf_scene(p - float3(0.0, e, 0.0));
    float nz = sdf_scene(p + float3(0.0, 0.0, e)) - sdf_scene(p - float3(0.0, 0.0, e));
    return normalize(float3(nx, ny, nz));
}

float calc_soft_shadow(float3 ro, float3 rd) {
    float res = 1.0;
    float t = 0.05;
    for (int i = 0; i < 24; i++) {
        float h = sdf_scene(ro + rd * t);
        if (h < 0.001) {
            return 0.0;
        }
        res = min(res, 6.0 * h / t);
        t += clamp(h, 0.04, 0.40);
        if (t > 8.0) {
            break;
        }
    }
    return saturate(res);
}

float calc_ao(float3 p, float3 n) {
    float occ = 0.0;
    float w = 1.0;
    for (int i = 1; i <= 4; i++) {
        float dist = 0.08 * float(i);
        float d = sdf_scene(p + n * dist);
        occ += (dist - d) * w;
        w *= 0.65;
    }
    return saturate(1.0 - 2.2 * occ);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 64 || tid.y >= 64) {
        return;
    }

    float u = (float(tid.x) + 0.5) / 64.0 * 2.0 - 1.0;
    float v = 1.0 - (float(tid.y) + 0.5) / 64.0 * 2.0;

    float3 ro = float3(0.0, 1.30, -3.00);
    float3 rd = normalize(float3(u * 0.72, v * 0.72 - 0.16, 1.0));

    float t = 0.0;
    bool hit = false;
    for (int i = 0; i < 48; i++) {
        float d = sdf_scene(ro + rd * t);
        if (d < 0.0015) {
            hit = true;
            break;
        }
        t += d;
        if (t > 16.0) {
            break;
        }
    }

    float3 col;
    if (!hit) {
        float sky_t = saturate(v * 0.5 + 0.5);
        col = lerp(float3(0.65, 0.78, 0.92), float3(0.20, 0.42, 0.78), sky_t);
    } else {
        float3 p = ro + rd * t;
        float3 n = calc_normal(p);
        float3 l = normalize(float3(0.60, 0.80, -0.50));

        float d_sphere = sdf_sphere(p, float3(0.0, 0.85, 0.0), 0.75);
        float3 albedo;
        if (d_sphere < p.y) {
            albedo = float3(0.86, 0.34, 0.22);
        } else {
            // Smoothly modulated checkerboard to avoid 1-ULP integer boundary flips.
            float cx = sin(p.x * 3.14159265 + 0.37);
            float cz = sin(p.z * 3.14159265 + 0.19);
            float chk = (cx * cz >= 0.0) ? 1.0 : 0.0;
            albedo = lerp(float3(0.26, 0.28, 0.32), float3(0.82, 0.84, 0.88), chk);
        }

        float ndl = saturate(dot(n, l));
        float sh = calc_soft_shadow(p + n * 0.01, l);
        float ao = calc_ao(p, n);

        float3 ambient = albedo * (0.24 * ao);
        float3 diffuse = albedo * (0.76 * ndl * (0.15 + 0.85 * sh));
        col = saturate(ambient + diffuse);
    }

    gOut[tid.xy] = float4(col, 1.0);
}
"#;

fn v3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_mul(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn v3_len(a: [f32; 3]) -> f32 {
    v3_dot(a, a).sqrt()
}

fn v3_norm(a: [f32; 3]) -> [f32; 3] {
    let inv = 1.0 / v3_len(a);
    v3_mul(a, inv)
}

fn v3_lerp(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn cpu_sdf_sphere(p: [f32; 3], c: [f32; 3], r: f32) -> f32 {
    v3_len(v3_sub(p, c)) - r
}

fn cpu_sdf_scene(p: [f32; 3]) -> f32 {
    cpu_sdf_sphere(p, [0.0, 0.85, 0.0], 0.75).min(p[1])
}

fn cpu_sdf_normal(p: [f32; 3]) -> [f32; 3] {
    let e = 0.002f32;
    let nx = cpu_sdf_scene([p[0] + e, p[1], p[2]]) - cpu_sdf_scene([p[0] - e, p[1], p[2]]);
    let ny = cpu_sdf_scene([p[0], p[1] + e, p[2]]) - cpu_sdf_scene([p[0], p[1] - e, p[2]]);
    let nz = cpu_sdf_scene([p[0], p[1], p[2] + e]) - cpu_sdf_scene([p[0], p[1], p[2] - e]);
    v3_norm([nx, ny, nz])
}

fn cpu_soft_shadow(ro: [f32; 3], rd: [f32; 3]) -> f32 {
    let mut res = 1.0f32;
    let mut t = 0.05f32;
    for _ in 0..24 {
        let h = cpu_sdf_scene(v3_add(ro, v3_mul(rd, t)));
        if h < 0.001 {
            return 0.0;
        }
        res = res.min(6.0 * h / t);
        t += h.clamp(0.04, 0.40);
        if t > 8.0 {
            break;
        }
    }
    res.clamp(0.0, 1.0)
}

fn cpu_ao(p: [f32; 3], n: [f32; 3]) -> f32 {
    let mut occ = 0.0f32;
    let mut w = 1.0f32;
    for i in 1..=4 {
        let dist = 0.08 * (i as f32);
        let d = cpu_sdf_scene(v3_add(p, v3_mul(n, dist)));
        occ += (dist - d) * w;
        w *= 0.65;
    }
    (1.0 - 2.2 * occ).clamp(0.0, 1.0)
}

struct CpuSdfSample {
    rgba: [u8; 4],
    hit: bool,
    shadow: f32,
    ao: f32,
}

fn cpu_sdf_pixel(x: u32, y: u32) -> CpuSdfSample {
    let u = (x as f32 + 0.5) / 64.0 * 2.0 - 1.0;
    let v = 1.0 - (y as f32 + 0.5) / 64.0 * 2.0;

    let ro = [0.0f32, 1.30, -3.00];
    let rd = v3_norm([u * 0.72, v * 0.72 - 0.16, 1.0]);

    let mut t = 0.0f32;
    let mut hit = false;
    for _ in 0..48 {
        let d = cpu_sdf_scene(v3_add(ro, v3_mul(rd, t)));
        if d < 0.0015 {
            hit = true;
            break;
        }
        t += d;
        if t > 16.0 {
            break;
        }
    }

    let mut out_sh = 1.0f32;
    let mut out_ao = 1.0f32;
    let col = if !hit {
        let sky_t = (v * 0.5 + 0.5).clamp(0.0, 1.0);
        v3_lerp([0.65, 0.78, 0.92], [0.20, 0.42, 0.78], sky_t)
    } else {
        let p = v3_add(ro, v3_mul(rd, t));
        let n = cpu_sdf_normal(p);
        let l = v3_norm([0.60, 0.80, -0.50]);

        let d_sphere = cpu_sdf_sphere(p, [0.0, 0.85, 0.0], 0.75);
        let albedo = if d_sphere < p[1] {
            [0.86, 0.34, 0.22]
        } else {
            let cx = (p[0] * std::f32::consts::PI + 0.37).sin();
            let cz = (p[2] * std::f32::consts::PI + 0.19).sin();
            let chk = if cx * cz >= 0.0 { 1.0 } else { 0.0 };
            v3_lerp([0.26, 0.28, 0.32], [0.82, 0.84, 0.88], chk)
        };

        let ndl = v3_dot(n, l).clamp(0.0, 1.0);
        let sh = cpu_soft_shadow(v3_add(p, v3_mul(n, 0.01)), l);
        let ao = cpu_ao(p, n);
        out_sh = sh;
        out_ao = ao;

        let r = (albedo[0] * (0.24 * ao) + albedo[0] * (0.76 * ndl * (0.15 + 0.85 * sh)))
            .clamp(0.0, 1.0);
        let g = (albedo[1] * (0.24 * ao) + albedo[1] * (0.76 * ndl * (0.15 + 0.85 * sh)))
            .clamp(0.0, 1.0);
        let b = (albedo[2] * (0.24 * ao) + albedo[2] * (0.76 * ndl * (0.15 + 0.85 * sh)))
            .clamp(0.0, 1.0);
        [r, g, b]
    };

    CpuSdfSample {
        rgba: [
            (col[0] * 255.0).round() as u8,
            (col[1] * 255.0).round() as u8,
            (col[2] * 255.0).round() as u8,
            255,
        ],
        hit,
        shadow: out_sh,
        ao: out_ao,
    }
}

#[test]
fn entry897_compute_sdf_soft_shadows_ao_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "sdf_soft_shadows_ao";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    const RES_OUT: u64 = 897_1001;
    const RES_RB: u64 = 897_1002;
    const PSO_CS: u64 = 897_1101;

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry897_sdf_cs.hlsl",
        SDF_RAYMARCH_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_out = find_binding(&cs_bindings, &[10], 0);

    let resources = [
        make_tex2d_spec(RES_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, false),
        make_buffer_spec(RES_RB, RB_BYTES as u64, false, true),
    ];
    let cmp_psos = [D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    }];

    let cmds = vec![
        barrier_cmd(
            RES_OUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_out.spirv_binding,
                kind: b_out.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: RES_OUT,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                },
            }],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            RES_OUT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(RES_RB, RB_BYTES)],
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("entry897 sdf execute_batch");

    let rb = find_rb(&batch.readback_buffers, RES_RB);
    let mut max_err: u8 = 0;
    let mut mismatched = 0usize;
    let mut shadow_pixels = 0usize;
    let mut ao_pixels = 0usize;
    let mut first_mismatch: Option<(u32, u32, [u8; 4], [u8; 4])> = None;
    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(rb, PITCH, x, y);
            let sample = cpu_sdf_pixel(x, y);
            if sample.hit && sample.shadow < 0.5 {
                shadow_pixels += 1;
            }
            if sample.hit && sample.ao < 0.8 {
                ao_pixels += 1;
            }
            let err = (0..4)
                .map(|c| got[c].abs_diff(sample.rgba[c]))
                .max()
                .unwrap_or(0);
            if err > max_err {
                max_err = err;
            }
            if err > 1 {
                mismatched += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some((x, y, got, sample.rgba));
                }
            }
        }
    }

    let sky_px = read_rgba8(rb, PITCH, 32, 4);
    let sphere_px = read_rgba8(rb, PITCH, 32, 30);

    eprintln!(
        "[entry897 PASS] {label} on `{}`: pixels=4096/4096 max_err={max_err} LSB mismatched={mismatched} shadow_px={shadow_pixels} ao_px={ao_pixels} sky={sky_px:?} sphere={sphere_px:?}",
        caps.device_name,
    );
    assert_eq!(
        mismatched, 0,
        "{label}: {mismatched} pixels exceeded 1 LSB tolerance (first={first_mismatch:?})"
    );
    assert!(
        shadow_pixels > 50,
        "{label}: expected active soft-shadow coverage ({shadow_pixels})"
    );
    assert!(
        ao_pixels > 50,
        "{label}: expected active SDF AO darkening coverage ({ao_pixels})"
    );
    assert!(
        sky_px[2] > sky_px[0],
        "{label}: top sky pixel should be blue-tinted ({sky_px:?})"
    );
    assert!(
        sphere_px[0] > sphere_px[2] + 40,
        "{label}: center sphere pixel should be warm red-orange ({sphere_px:?})"
    );

    cleanup_and_check_leaks(&mut exec, &[RES_OUT, RES_RB], label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Signed & Unsigned Integer Texture UAV RMW (R16G16B16A16_UINT + R8G8B8A8_SINT)
// ============================================================================

const INT_UAV_RMW_CS_HLSL: &str = r#"
RWTexture2D<uint4> gU16 : register(u0);
RWTexture2D<int4>  gS8  : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 32 || tid.y >= 32) {
        return;
    }

    uint4 u = gU16[tid.xy];
    uint ur = (u.x ^ 0xA55Au) & 0xFFFFu;
    uint ug = (((u.y << 3u) | (u.y >> 13u)) ^ (tid.x * 257u + tid.y)) & 0xFFFFu;
    uint ub = ((u.z >> 2u) ^ (u.x & 0x0FF0u)) & 0xFFFFu;
    uint ua = (u.w + 1337u) & 0xFFFFu;
    gU16[tid.xy] = uint4(ur, ug, ub, ua);

    int4 s = gS8[tid.xy];
    int sr = clamp(s.x - 19, -128, 127);
    int sg = clamp(-s.y + (int(tid.x) - 16), -128, 127);
    int sb = clamp((s.z >> 1) ^ 0x15, -128, 127);
    int sa = clamp(s.w + s.x, -128, 127);
    gS8[tid.xy] = int4(sr, sg, sb, sa);
}
"#;

fn init_u16_texel(x: u32, y: u32) -> [u16; 4] {
    let idx = y * 32 + x;
    let r = ((idx.wrapping_mul(197) ^ 0x5A3C) & 0xFFFF) as u16;
    let g = ((x.wrapping_mul(2053) + y.wrapping_mul(997)) & 0xFFFF) as u16;
    let b = (0x8000u32 | ((idx.wrapping_mul(73)) & 0x7FFF)) as u16;
    let a = if ((x + y) & 1) == 0 {
        0xFFFFu16.wrapping_sub((idx * 17) as u16)
    } else {
        (idx * 29) as u16
    };
    [r, g, b, a]
}

fn expected_u16_rmw(v: [u16; 4], x: u32, y: u32) -> [u16; 4] {
    let ux = u32::from(v[0]);
    let uy = u32::from(v[1]);
    let uz = u32::from(v[2]);
    let uw = u32::from(v[3]);
    let ur = (ux ^ 0xA55A) & 0xFFFF;
    let ug = (((uy << 3) | (uy >> 13)) ^ (x * 257 + y)) & 0xFFFF;
    let ub = ((uz >> 2) ^ (ux & 0x0FF0)) & 0xFFFF;
    let ua = (uw + 1337) & 0xFFFF;
    [ur as u16, ug as u16, ub as u16, ua as u16]
}

fn init_s8_texel(x: u32, y: u32) -> [i8; 4] {
    let r = ((x as i32) * 8 - 128).clamp(-128, 127) as i8;
    let g = (127 - (y as i32) * 8).clamp(-128, 127) as i8;
    let b = ((((x as i32) - 16) * 7) + (((y as i32) - 16) * 3)).clamp(-128, 127) as i8;
    let a = if (x ^ y) & 1 == 0 {
        -(((x + y) as i32) * 2).clamp(-128, 127) as i8
    } else {
        (((x + y) as i32) * 2 - 40).clamp(-128, 127) as i8
    };
    [r, g, b, a]
}

fn expected_s8_rmw(v: [i8; 4], x: u32) -> [i8; 4] {
    let sx = i32::from(v[0]);
    let sy = i32::from(v[1]);
    let sz = i32::from(v[2]);
    let sw = i32::from(v[3]);
    let sr = (sx - 19).clamp(-128, 127) as i8;
    let sg = (-sy + (x as i32 - 16)).clamp(-128, 127) as i8;
    let sb = ((sz >> 1) ^ 0x15).clamp(-128, 127) as i8;
    let sa = (sw + sx).clamp(-128, 127) as i8;
    [sr, sg, sb, sa]
}

#[test]
fn entry897_int_uav_rmw_uint16_sint8_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "int_uav_rmw_uint16_sint8";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const U16_PITCH: u32 = aligned_pitch(W * 8); // 32 * 8 = 256
    const S8_PITCH: u32 = aligned_pitch(W * 4); // 32 * 4 = 128 -> 256
    const U16_BYTES: usize = (U16_PITCH * H) as usize;
    const S8_BYTES: usize = (S8_PITCH * H) as usize;

    const RES_UP_U16: u64 = 897_2001;
    const RES_UP_S8: u64 = 897_2002;
    const RES_TEX_U16: u64 = 897_2003;
    const RES_TEX_S8: u64 = 897_2004;
    const RES_RB_U16: u64 = 897_2005;
    const RES_RB_S8: u64 = 897_2006;
    const PSO_CS: u64 = 897_2101;

    let mut up_u16 = vec![0u8; U16_BYTES];
    let mut up_s8 = vec![0u8; S8_BYTES];
    let mut neg_in_channels = 0usize;
    for y in 0..H {
        for x in 0..W {
            let u = init_u16_texel(x, y);
            let u_off = (y * U16_PITCH + x * 8) as usize;
            for c in 0..4 {
                let le = u[c].to_le_bytes();
                up_u16[u_off + c * 2] = le[0];
                up_u16[u_off + c * 2 + 1] = le[1];
            }
            let s = init_s8_texel(x, y);
            let s_off = (y * S8_PITCH + x * 4) as usize;
            for c in 0..4 {
                if s[c] < 0 {
                    neg_in_channels += 1;
                }
                up_s8[s_off + c] = s[c] as u8;
            }
        }
    }
    assert!(
        neg_in_channels > 1500,
        "{label}: expected rich negative i8 coverage in upload"
    );

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry897_int_uav_rmw_cs.hlsl",
        INT_UAV_RMW_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_u16 = find_binding(&cs_bindings, &[10], 0);
    let b_s8 = find_binding(&cs_bindings, &[10], 1);

    let resources = [
        make_buffer_spec(RES_UP_U16, U16_BYTES as u64, true, false),
        make_buffer_spec(RES_UP_S8, S8_BYTES as u64, true, false),
        make_tex2d_spec(
            RES_TEX_U16,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_UINT,
            false,
            false,
        ),
        make_tex2d_spec(RES_TEX_S8, W, H, 1, DXGI_FORMAT_R8G8B8A8_SINT, false, false),
        make_buffer_spec(RES_RB_U16, U16_BYTES as u64, false, true),
        make_buffer_spec(RES_RB_S8, S8_BYTES as u64, false, true),
    ];
    let cmp_psos = [D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    }];

    let cmds = vec![
        barrier_cmd(
            RES_TEX_U16,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        barrier_cmd(
            RES_TEX_S8,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RES_TEX_U16,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RES_UP_U16,
            src_offset: 0,
            row_pitch: U16_PITCH,
            width: W,
            height: H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RES_TEX_S8,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RES_UP_S8,
            src_offset: 0,
            row_pitch: S8_PITCH,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            RES_TEX_U16,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            RES_TEX_S8,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_u16.spirv_binding,
                    kind: b_u16.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: RES_TEX_U16,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_s8.spirv_binding,
                    kind: b_s8.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: RES_TEX_S8,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            RES_TEX_U16,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            RES_TEX_S8,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_U16,
            dst_offset: 0,
            row_pitch: U16_PITCH,
            width: W,
            height: H,
            src_tex_id: RES_TEX_U16,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB_S8,
            dst_offset: 0,
            row_pitch: S8_PITCH,
            width: W,
            height: H,
            src_tex_id: RES_TEX_S8,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(RES_UP_U16, &up_u16), (RES_UP_S8, &up_s8)],
            &[(RES_RB_U16, U16_BYTES), (RES_RB_S8, S8_BYTES)],
            &[],
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("entry897 int uav rmw execute_batch");

    let rb_u16 = find_rb(&batch.readback_buffers, RES_RB_U16);
    let rb_s8 = find_rb(&batch.readback_buffers, RES_RB_S8);

    let mut u16_mismatches = 0usize;
    let mut s8_mismatches = 0usize;
    let mut neg_out_channels = 0usize;
    let mut first_u16_err: Option<(u32, u32, [u16; 4], [u16; 4])> = None;
    let mut first_s8_err: Option<(u32, u32, [i8; 4], [i8; 4])> = None;

    for y in 0..H {
        for x in 0..W {
            let u_off = (y * U16_PITCH + x * 8) as usize;
            let got_u = [
                u16::from_le_bytes([rb_u16[u_off], rb_u16[u_off + 1]]),
                u16::from_le_bytes([rb_u16[u_off + 2], rb_u16[u_off + 3]]),
                u16::from_le_bytes([rb_u16[u_off + 4], rb_u16[u_off + 5]]),
                u16::from_le_bytes([rb_u16[u_off + 6], rb_u16[u_off + 7]]),
            ];
            let exp_u = expected_u16_rmw(init_u16_texel(x, y), x, y);
            if got_u != exp_u {
                u16_mismatches += 1;
                if first_u16_err.is_none() {
                    first_u16_err = Some((x, y, got_u, exp_u));
                }
            }

            let s_off = (y * S8_PITCH + x * 4) as usize;
            let got_s = [
                rb_s8[s_off] as i8,
                rb_s8[s_off + 1] as i8,
                rb_s8[s_off + 2] as i8,
                rb_s8[s_off + 3] as i8,
            ];
            for ch in got_s {
                if ch < 0 {
                    neg_out_channels += 1;
                }
            }
            let exp_s = expected_s8_rmw(init_s8_texel(x, y), x);
            if got_s != exp_s {
                s8_mismatches += 1;
                if first_s8_err.is_none() {
                    first_s8_err = Some((x, y, got_s, exp_s));
                }
            }
        }
    }

    eprintln!(
        "[entry897 PASS] {label} on `{}`: u16_exact={}/1024 s8_exact={}/1024 neg_i8_in={neg_in_channels} neg_i8_out={neg_out_channels}",
        caps.device_name,
        1024 - u16_mismatches,
        1024 - s8_mismatches,
    );
    assert_eq!(
        u16_mismatches, 0,
        "{label}: R16G16B16A16_UINT RMW mismatch ({u16_mismatches}, first={first_u16_err:?})"
    );
    assert_eq!(
        s8_mismatches, 0,
        "{label}: R8G8B8A8_SINT RMW mismatch ({s8_mismatches}, first={first_s8_err:?})"
    );
    assert!(
        neg_out_channels > 1500,
        "{label}: expected rich negative i8 coverage in RMW output"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            RES_UP_U16,
            RES_UP_S8,
            RES_TEX_U16,
            RES_TEX_S8,
            RES_RB_U16,
            RES_RB_S8,
        ],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Dynamic Scissor-Rect Clipping (`RSSetScissorRects`) across 4 Passes
// ============================================================================

const FULLSCREEN_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}
"#;

const SOLID_CBV_PS_HLSL: &str = r#"
cbuffer ColorCb : register(b0) {
    float4 gColor;
};

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn i) : SV_Target {
    return gColor;
}
"#;

#[test]
fn entry897_dynamic_scissor_rect_clipping_4pass_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "dynamic_scissor_4pass";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    const RES_RTV: u64 = 897_3001;
    const RES_CBV: u64 = 897_3002;
    const RES_RB: u64 = 897_3003;
    const PSO_GFX: u64 = 897_3101;

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry897_fs_vs.hlsl",
        FULLSCREEN_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry897_solid_ps.hlsl",
        SOLID_CBV_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_cbv = find_binding(&ps_bindings, &[0], 0);
    let merged = merge_bindings(&[&vs_bindings, &ps_bindings]);

    let clear_u8: [u8; 4] = [16, 24, 32, 255];
    let clear_f32: [f32; 4] = [
        f32::from(clear_u8[0]) / 255.0,
        f32::from(clear_u8[1]) / 255.0,
        f32::from(clear_u8[2]) / 255.0,
        1.0,
    ];

    let passes: [([i32; 4], [u8; 4]); 4] = [
        ([4, 4, 60, 60], [220, 40, 40, 255]), // Pass 0: outer concentric frame
        ([12, 12, 52, 52], [40, 200, 60, 255]), // Pass 1: middle concentric frame
        ([20, 20, 44, 44], [40, 90, 230, 255]), // Pass 2: inner concentric box
        ([32, 8, 56, 40], [240, 190, 30, 255]), // Pass 3: offset overlapping quadrant
    ];

    let mut cbv_bytes = vec![0u8; 4 * 256];
    for (i, &(_, rgba)) in passes.iter().enumerate() {
        let base = i * 256;
        for (c, &v) in rgba.iter().enumerate() {
            let f = f32::from(v) / 255.0;
            cbv_bytes[base + c * 4..base + c * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
    }

    let resources = [
        make_tex2d_spec(RES_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RES_CBV, cbv_bytes.len() as u64, true, false),
        make_buffer_spec(RES_RB, RB_BYTES as u64, false, true),
    ];
    let gfx_psos = [make_fullscreen_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        merged,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];

    let mut cmds = vec![
        barrier_cmd(
            RES_RTV,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_RTV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
    ];

    for (i, &(scissor, _)) in passes.iter().enumerate() {
        cmds.push(D3d12ExecCommand::SetScissors(vec![scissor]));
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_cbv.spirv_binding,
                kind: b_cbv.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: RES_CBV,
                    offset: (i * 256) as u64,
                    size: 256,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    cmds.push(barrier_cmd(
        RES_RTV,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RES_RB,
        dst_offset: 0,
        row_pitch: PITCH,
        width: W,
        height: H,
        src_tex_id: RES_RTV,
        src_mip: 0,
        src_array_slice: 0,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &[(RES_CBV, &cbv_bytes)],
            &[(RES_RB, RB_BYTES)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry897 dynamic scissor execute_batch");

    let rb = find_rb(&batch.readback_buffers, RES_RB);
    let mut mismatches = 0usize;
    let mut first_err: Option<(u32, u32, [u8; 4], [u8; 4])> = None;

    for y in 0..H {
        for x in 0..W {
            let mut exp = clear_u8;
            for &(sc, col) in &passes {
                let xi = x as i32;
                let yi = y as i32;
                if xi >= sc[0] && xi < sc[2] && yi >= sc[1] && yi < sc[3] {
                    exp = col;
                }
            }
            let got = read_rgba8(rb, PITCH, x, y);
            if got != exp {
                mismatches += 1;
                if first_err.is_none() {
                    first_err = Some((x, y, got, exp));
                }
            }
        }
    }

    // Explicit 1-pixel boundary spot checks across every scissor edge.
    assert_eq!(read_rgba8(rb, PITCH, 3, 3), clear_u8);
    assert_eq!(read_rgba8(rb, PITCH, 4, 4), passes[0].1);
    assert_eq!(read_rgba8(rb, PITCH, 59, 59), passes[0].1);
    assert_eq!(read_rgba8(rb, PITCH, 60, 60), clear_u8);
    assert_eq!(read_rgba8(rb, PITCH, 11, 20), passes[0].1);
    assert_eq!(read_rgba8(rb, PITCH, 12, 20), passes[1].1);
    assert_eq!(read_rgba8(rb, PITCH, 19, 24), passes[1].1);
    assert_eq!(read_rgba8(rb, PITCH, 20, 24), passes[2].1);
    assert_eq!(read_rgba8(rb, PITCH, 31, 24), passes[2].1);
    assert_eq!(read_rgba8(rb, PITCH, 32, 24), passes[3].1);
    assert_eq!(read_rgba8(rb, PITCH, 55, 8), passes[3].1);
    assert_eq!(read_rgba8(rb, PITCH, 56, 8), passes[0].1);
    assert_eq!(read_rgba8(rb, PITCH, 40, 39), passes[3].1);
    assert_eq!(read_rgba8(rb, PITCH, 40, 40), passes[2].1);

    eprintln!(
        "[entry897 PASS] {label} on `{}`: exact={}/4096 pixels across 4 dynamic scissor passes",
        caps.device_name,
        4096 - mismatches,
    );
    assert_eq!(
        mismatches, 0,
        "{label}: {mismatches} scissor pixels mismatched (first={first_err:?})"
    );

    cleanup_and_check_leaks(&mut exec, &[RES_RTV, RES_CBV, RES_RB], label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: 4-CommandList Single ExecuteCommandLists Batch Execution
// ============================================================================

const LEFT_HALF_CS_HLSL: &str = r#"
Texture2D<float4>   gSrc : register(t0);
RWTexture2D<float4> gDst : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 32 || tid.y >= 64) {
        return;
    }
    float4 src = gSrc.Load(int3(tid.xy, 0));
    gDst[tid.xy] = float4(1.0 - src.r, src.g, 0.25, 1.0);
}
"#;

const RIGHT_HALF_PS_HLSL: &str = r#"
Texture2D<float4> gSrc : register(t0);
SamplerState      gSmp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn i) : SV_Target {
    float4 src = gSrc.SampleLevel(gSmp, i.uv, 0.0);
    return float4(src.b, 1.0 - src.g, src.r, 1.0);
}
"#;

#[test]
fn entry897_four_command_list_single_execute_batch_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "four_cmdlist_single_execute";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const IMG_BYTES: usize = (PITCH * H) as usize;

    const RES_UP_SRC: u64 = 897_4001;
    const RES_SRC_TEX: u64 = 897_4002;
    const RES_TARGET: u64 = 897_4003;
    const RES_RB: u64 = 897_4004;
    const PSO_CS: u64 = 897_4101;
    const PSO_GFX: u64 = 897_4102;

    let mut up_src = vec![0u8; IMG_BYTES];
    for y in 0..H {
        for x in 0..W {
            let off = (y * PITCH + x * 4) as usize;
            up_src[off] = (x * 4) as u8;
            up_src[off + 1] = (y * 4) as u8;
            up_src[off + 2] = (((x + y) * 2) & 0xFF) as u8;
            up_src[off + 3] = 255;
        }
    }

    let (cs_spv, cs_bindings) = compile_hlsl_stage(
        "entry897_left_cs.hlsl",
        LEFT_HALF_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_cs_src = find_binding(&cs_bindings, &[1], 0);
    let b_cs_dst = find_binding(&cs_bindings, &[10], 0);

    let (vs_spv, vs_bindings) = compile_hlsl_stage(
        "entry897_right_vs.hlsl",
        FULLSCREEN_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_bindings) = compile_hlsl_stage(
        "entry897_right_ps.hlsl",
        RIGHT_HALF_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_ps_src = find_binding(&ps_bindings, &[1], 0);
    let b_ps_smp = find_binding(&ps_bindings, &[3], 0);
    let gfx_merged = merge_bindings(&[&vs_bindings, &ps_bindings]);

    let resources = [
        make_buffer_spec(RES_UP_SRC, IMG_BYTES as u64, true, false),
        make_tex2d_spec(
            RES_SRC_TEX,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(RES_TARGET, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RES_RB, IMG_BYTES as u64, false, true),
    ];
    let cmp_psos = [D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    }];
    let gfx_psos = [make_fullscreen_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        gfx_merged,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];

    // List 0: Clear target to magenta sentinel + upload source texture.
    let cl0 = vec![
        barrier_cmd(
            RES_TARGET,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_TARGET,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        barrier_cmd(
            RES_SRC_TEX,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: RES_SRC_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: RES_UP_SRC,
            src_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            RES_SRC_TEX,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
    ];

    // List 1: Compute shader fills left half (x in 0..32) from RES_SRC_TEX.
    let cl1 = vec![
        barrier_cmd(
            RES_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_src.spirv_binding,
                    kind: b_cs_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_SRC_TEX,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_dst.spirv_binding,
                    kind: b_cs_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: RES_TARGET,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
            ],
            x: (W / 2) / 8,
            y: H / 8,
            z: 1,
        },
    ];

    // List 2: Graphics pass draws right half (x in 32..64) sampling RES_SRC_TEX.
    let cl2 = vec![
        barrier_cmd(
            RES_TARGET,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            RES_SRC_TEX,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_TARGET, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[32, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_src.spirv_binding,
                    kind: b_ps_src.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: RES_SRC_TEX,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_smp.spirv_binding,
                    kind: b_ps_smp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];

    // List 3: Transition target to COPY_SOURCE and copy to readback buffer.
    let cl3 = vec![
        barrier_cmd(
            RES_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RES_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: RES_TARGET,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    // Submit ALL FOUR command lists in a single ExecuteCommandLists batch!
    let batch = exec
        .execute_command_lists(
            &resources,
            &[(RES_UP_SRC, &up_src)],
            &[(RES_RB, IMG_BYTES)],
            &gfx_psos,
            &cmp_psos,
            &[&cl0, &cl1, &cl2, &cl3],
            None,
        )
        .expect("entry897 4-cmdlist execute_command_lists");

    let rb = find_rb(&batch.readback_buffers, RES_RB);
    let mut left_exact = 0usize;
    let mut right_exact = 0usize;
    let mut mismatches = 0usize;
    let mut first_err: Option<(u32, u32, [u8; 4], [u8; 4])> = None;

    for y in 0..H {
        for x in 0..W {
            let src_r = (x * 4) as u8;
            let src_g = (y * 4) as u8;
            let src_b = (((x + y) * 2) & 0xFF) as u8;
            let exp = if x < 32 {
                // List 1 compute output: (1 - r, g, 0.25, 1.0)
                [255 - src_r, src_g, 64, 255]
            } else {
                // List 2 graphics output: (b, 1 - g, r, 1.0)
                [src_b, 255 - src_g, src_r, 255]
            };
            let got = read_rgba8(rb, PITCH, x, y);
            let err = (0..4).map(|c| got[c].abs_diff(exp[c])).max().unwrap_or(0);
            if err == 0 {
                if x < 32 {
                    left_exact += 1;
                } else {
                    right_exact += 1;
                }
            } else {
                mismatches += 1;
                if first_err.is_none() {
                    first_err = Some((x, y, got, exp));
                }
            }
        }
    }

    eprintln!(
        "[entry897 PASS] {label} on `{}`: left_compute={left_exact}/2048 right_graphics={right_exact}/2048 total_exact={}/4096 (single ExecuteCommandLists of 4 CLs)",
        caps.device_name,
        left_exact + right_exact,
    );
    assert_eq!(
        mismatches, 0,
        "{label}: {mismatches} pixels mismatched across 4-CL batch (first={first_err:?})"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[RES_UP_SRC, RES_SRC_TEX, RES_TARGET, RES_RB],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
