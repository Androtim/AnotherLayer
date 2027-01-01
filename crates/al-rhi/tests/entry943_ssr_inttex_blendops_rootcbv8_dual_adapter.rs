//! Entry #943: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Screen-Space Reflections Depth-March Floor Mirror
//!    (`entry943_ssr_depth_march_floor_mirror_dual_adapter`):**
//!    - Renders a vertical gradient-colored pillar standing over a sloped horizontal floor into
//!      `R8G8B8A8_UNORM` + `D32_FLOAT` (`64x64`).
//!    - Transitions both scene color and depth to `NON_PIXEL_SHADER_RESOURCE` and dispatches a
//!      compute SSR depth-march pass that marches reflected rays upward across the `D32_FLOAT`
//!      depth buffer and blends reflected pillar color onto floor pixels in front of the pillar.
//!    - Readback verifies all `4096/4096` pixels match the CPU SSR depth-march reference, confirms
//!      vivid reflected pillar color on the floor in front of the pillar, confirms unreflected dark
//!      floor pixels outside the pillar X-span, and verifies strict zero-leak teardown.
//!
//! 2. **`R16G16B16A16_SINT` + `R32G32_UINT` Integer UAV->SRV Pack/Unpack
//!    (`entry943_inttex_r16g16b16a16_sint_r32g32_uint_dual_adapter`):**
//!    - Compute shader writes signed negative and positive 16-bit integers into
//!      `RWTexture2D<int4>` (`DXGI_FORMAT_R16G16B16A16_SINT`, DXGI 14) and 64-bit bit-patterns
//!      (with high bit set) into `RWTexture2D<uint2>` (`DXGI_FORMAT_R32G32_UINT`, DXGI 17).
//!    - Transitions both integer textures from `UNORDERED_ACCESS` to `PIXEL_SHADER_RESOURCE`,
//!      then a pixel shader loads both via `.Load(int3(p, 0))` and outputs bit-exact verification
//!      colors into `R8G8B8A8_UNORM`.
//!    - Readback verifies every texel of raw `R16G16B16A16_SINT` (`1024/1024`), raw
//!      `R32G32_UINT` (`1024/1024`), and the decoded `RGBA8` verification image (`1024/1024`), plus
//!      strict zero-leak teardown.
//!
//! 3. **All 5 D3D12 Blend-Ops Matrix (`entry943_blend_ops_5strip_matrix_dual_adapter`):**
//!    - Clears a `160x32` `R8G8B8A8_UNORM` RTV to `[100, 120, 140, 255]`, then draws 5 vertical
//!      `32x32` strips with source `[180, 70, 140, 255]` exercising all 5 D3D12 blend ops:
//!      `ADD`, `SUBTRACT`, `REV_SUBTRACT`, `MIN`, and `MAX`.
//!    - Readback verifies exact per-strip arithmetic across all `5120/5120` pixels on both
//!      adapters and strict zero-leak teardown.
//!
//! 4. **8-Offset Inline `SetGraphicsRootConstantBufferView` GPU VA Ring
//!    (`entry943_root_cbv_8offset_va_ring_dual_adapter`):**
//!    - Allocates ONE 4 KiB upload buffer containing 8 distinct 256-byte-aligned CBV structs at
//!      byte offsets `0, 256, 512, 768, 1024, 1280, 1536, 1792`.
//!    - Issues 8 draws in a single render pass binding `UniformBuffer { resource_id, offset: i * 256,
//!      size: 256 }` (lowered from `SetGraphicsRootConstantBufferView(0, base_va + i * 256)`) into
//!      a `4x2` grid of `32x32` screen tiles (`128x64`).
//!    - Readback verifies every pixel across all 8 tiles (`8192/8192`) renders its exact VA-offset
//!      CBV color with zero offset lag and strict zero-leak teardown.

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
const DXGI_FORMAT_R16G16B16A16_SINT: u32 = 14;
const DXGI_FORMAT_R32G32_UINT: u32 = 17;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_BLEND_OP_SUBTRACT: u32 = 2;
const D3D12_BLEND_OP_REV_SUBTRACT: u32 = 3;
const D3D12_BLEND_OP_MIN: u32 = 4;
const D3D12_BLEND_OP_MAX: u32 = 5;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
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
    let dir = std::env::temp_dir().join(format!("al_entry943_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry943 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry943] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry943 skip] {label}: executor init failed ({e:?})");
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

fn f32s_to_u32_words(vals: &[f32]) -> Vec<u32> {
    vals.iter().map(|&v| v.to_bits()).collect()
}

fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn push_pixel_quad(out: &mut Vec<f32>, dims: [u32; 2], rect: [u32; 4], z: f32) {
    let [w, h] = dims;
    let [x0, y0, x1, y1] = rect;
    let nx0 = (x0 as f32 / w as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / w as f32) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 as f32 / h as f32) * 2.0;
    let ny1 = 1.0 - (y1 as f32 / h as f32) * 2.0;
    let tl = [nx0, ny0, z, 1.0];
    let tr = [nx1, ny0, z, 1.0];
    let br = [nx1, ny1, z, 1.0];
    let bl = [nx0, ny1, z, 1.0];
    for pos in [tl, tr, br, tl, br, bl] {
        out.extend_from_slice(&pos);
    }
}

fn push_colored_quad(
    out: &mut Vec<f32>,
    dims: [u32; 2],
    rect: [u32; 4],
    z_top: f32,
    z_bot: f32,
    col_top: [f32; 4],
    col_bot: [f32; 4],
) {
    let [w, h] = dims;
    let [x0, y0, x1, y1] = rect;
    let nx0 = (x0 as f32 / w as f32) * 2.0 - 1.0;
    let nx1 = (x1 as f32 / w as f32) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 as f32 / h as f32) * 2.0;
    let ny1 = 1.0 - (y1 as f32 / h as f32) * 2.0;
    let tl = ([nx0, ny0, z_top, 1.0], col_top);
    let tr = ([nx1, ny0, z_top, 1.0], col_top);
    let br = ([nx1, ny1, z_bot, 1.0], col_bot);
    let bl = ([nx0, ny1, z_bot, 1.0], col_bot);
    for (pos, col) in [tl, tr, br, tl, br, bl] {
        out.extend_from_slice(&pos);
        out.extend_from_slice(&col);
    }
}

fn fullscreen_quad_pos_bytes(w: u32, h: u32) -> Vec<u8> {
    let mut verts = Vec::with_capacity(24);
    push_pixel_quad(&mut verts, [w, h], [0, 0, w, h], 0.5);
    f32s_to_bytes(&verts)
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
        "[entry943 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
    float4 pos : POSITION;
    float4 col : COLOR0;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VsOut main(VsIn inp) {
    VsOut o;
    o.pos = inp.pos;
    o.col = inp.col;
    return o;
}
"#;

const PASSTHROUGH_COLOR_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.col;
}
"#;

const SOLID_COLOR_PS_HLSL: &str = r#"
cbuffer ColorParams : register(b0) {
    float4 gColor;
};

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    return gColor;
}
"#;

// ============================================================================
// Test 1: Screen-Space Reflections Depth-March Floor Mirror
// ============================================================================

const SSR_DEPTH_MARCH_CS_HLSL: &str = r#"
Texture2D<float4> gSceneColor : register(t0);
Texture2D<float> gSceneDepth : register(t1);
RWTexture2D<float4> gSsrOut : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    int2 p = int2(gid.xy);
    float4 base_col = gSceneColor.Load(int3(p, 0));
    float base_z = gSceneDepth.Load(int3(p, 0));

    // Only horizontal floor pixels (y >= 38) with valid geometry depth receive SSR.
    if (p.y < 38 || base_z >= 0.95) {
        gSsrOut[p] = base_col;
        return;
    }

    // March reflected ray upward across the D32_FLOAT depth buffer.
    // Floor depth increases by +0.0143 per pixel upward while ray_z increases by +0.006,
    // so the ray never self-intersects the floor and cleanly hits the standing pillar at z=0.56.
    float ray_z = base_z;
    float3 refl_col = base_col.rgb;
    bool hit = false;
    for (int step = 1; step <= 48; ++step) {
        int my = p.y - step;
        if (my < 0) {
            break;
        }
        ray_z += 0.006;
        float sample_z = gSceneDepth.Load(int3(p.x, my, 0));
        if (sample_z < 0.95 && sample_z <= ray_z && (ray_z - sample_z) < 0.22) {
            refl_col = gSceneColor.Load(int3(p.x, my, 0)).rgb;
            hit = true;
            break;
        }
    }

    if (hit) {
        float3 blended = lerp(base_col.rgb, refl_col, 0.70);
        gSsrOut[p] = float4(blended, 1.0);
    } else {
        gSsrOut[p] = base_col;
    }
}
"#;

#[test]
fn entry943_ssr_depth_march_floor_mirror_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "ssr_depth_march_floor_mirror";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);

    const SKY_COL: [f32; 4] = [0.06, 0.08, 0.14, 1.0];
    const FLOOR_COL: [f32; 4] = [0.12, 0.14, 0.18, 1.0];
    const PILLAR_TOP_COL: [f32; 4] = [0.15, 0.92, 0.96, 1.0];
    const PILLAR_BOT_COL: [f32; 4] = [0.96, 0.22, 0.78, 1.0];

    let mut scene_verts = Vec::<f32>::new();
    // Floor: x in [0..64), y in [36..64), z_top = 0.70 (horizon), z_bot = 0.30 (near camera).
    push_colored_quad(
        &mut scene_verts,
        [W, H],
        [0, 36, 64, 64],
        0.70,
        0.30,
        FLOOR_COL,
        FLOOR_COL,
    );
    // Vertical pillar: x in [24..40), y in [10..38), constant depth z = 0.56.
    // Base (y in [36..38)) sits cleanly in front of floor (floor z ~ 0.67..0.70).
    push_colored_quad(
        &mut scene_verts,
        [W, H],
        [24, 10, 40, 38],
        0.56,
        0.56,
        PILLAR_TOP_COL,
        PILLAR_BOT_COL,
    );
    let scene_vb_bytes = f32s_to_bytes(&scene_verts);

    const BUF_SCENE_VB: u64 = 943_1001;
    const TEX_SCENE_COLOR: u64 = 943_1002;
    const TEX_SCENE_DEPTH: u64 = 943_1003;
    const TEX_SSR_OUT: u64 = 943_1004;
    const BUF_RB_SCENE: u64 = 943_1005;
    const BUF_RB_SSR: u64 = 943_1006;

    const PSO_SCENE_GFX: u64 = 943_1101;
    const PSO_SSR_CS: u64 = 943_1102;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry943_t1_scene_vs.hlsl",
        POS_COLOR_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry943_t1_scene_ps.hlsl",
        PASSTHROUGH_COLOR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry943_t1_ssr_cs.hlsl",
        SSR_DEPTH_MARCH_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );

    let b_cs_color = find_binding(&cs_b, &[1], 0);
    let b_cs_depth = find_binding(&cs_b, &[1], 1);
    let b_cs_out = find_binding(&cs_b, &[10], 0);

    let mut pso_scene = base_gfx_pso(
        PSO_SCENE_GFX,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".into(), 0, 0), ("COLOR".into(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_scene.depth_enable = true;
    pso_scene.depth_write = true;
    pso_scene.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let pso_ssr = D3d12ExecComputePsoSpec {
        id: PSO_SSR_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let resources = vec![
        make_buffer_spec(BUF_SCENE_VB, scene_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            TEX_SCENE_COLOR,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_spec(TEX_SCENE_DEPTH, W, H, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_tex2d_spec(
            TEX_SSR_OUT,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(BUF_RB_SCENE, u64::from(PITCH * H), false, true),
        make_buffer_spec(BUF_RB_SSR, u64::from(PITCH * H), false, true),
    ];

    let cmds = vec![
        barrier_cmd(
            TEX_SCENE_COLOR,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        barrier_cmd(
            TEX_SCENE_DEPTH,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_SCENE_COLOR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: SKY_COL,
            rects: vec![],
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_SCENE_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_SCENE_COLOR, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_SCENE_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_SCENE_VB, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SCENE_GFX,
            bindings: vec![],
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_SCENE_COLOR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_SCENE_DEPTH,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_SSR_OUT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SSR_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_color.spirv_binding,
                    kind: b_cs_color.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_SCENE_COLOR, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_depth.spirv_binding,
                    kind: b_cs_depth.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_SCENE_DEPTH, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_out.spirv_binding,
                    kind: b_cs_out.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_SSR_OUT,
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
        barrier_cmd(
            TEX_SCENE_COLOR,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_SSR_OUT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_SCENE,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_SCENE_COLOR,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_SSR,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_SSR_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(BUF_SCENE_VB, scene_vb_bytes.as_slice())],
            &[
                (BUF_RB_SCENE, (PITCH * H) as usize),
                (BUF_RB_SSR, (PITCH * H) as usize),
            ],
            &[pso_scene],
            &[pso_ssr],
            &cmds,
            None,
        )
        .expect("entry943_t1 execute_batch failed");

    let rb_scene = find_rb(&batch.readback_buffers, BUF_RB_SCENE);
    let rb_ssr = find_rb(&batch.readback_buffers, BUF_RB_SSR);

    // Build exact CPU reference for scene depth + color + SSR depth-march.
    let mut cpu_scene_z = vec![1.0f32; (W * H) as usize];
    let mut cpu_scene_col = vec![SKY_COL; (W * H) as usize];
    for y in 0..H {
        let yc = y as f32 + 0.5;
        for x in 0..W {
            let idx = (y * W + x) as usize;
            if (36..64).contains(&y) {
                let t = (yc - 36.0) / 28.0;
                cpu_scene_z[idx] = 0.70 + (0.30 - 0.70) * t;
                cpu_scene_col[idx] = FLOOR_COL;
            }
            if (24..40).contains(&x) && (10..38).contains(&y) && 0.56 < cpu_scene_z[idx] {
                let t = (yc - 10.0) / 28.0;
                cpu_scene_z[idx] = 0.56;
                cpu_scene_col[idx] = [
                    PILLAR_TOP_COL[0] + (PILLAR_BOT_COL[0] - PILLAR_TOP_COL[0]) * t,
                    PILLAR_TOP_COL[1] + (PILLAR_BOT_COL[1] - PILLAR_TOP_COL[1]) * t,
                    PILLAR_TOP_COL[2] + (PILLAR_BOT_COL[2] - PILLAR_TOP_COL[2]) * t,
                    1.0,
                ];
            }
        }
    }

    let mut max_scene_err = 0u8;
    let mut max_ssr_err = 0u8;
    let mut reflected_floor_px = 0u32;
    let mut unreflected_floor_px = 0u32;

    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) as usize;
            let exp_scene = [
                unorm8(cpu_scene_col[idx][0]),
                unorm8(cpu_scene_col[idx][1]),
                unorm8(cpu_scene_col[idx][2]),
                255,
            ];
            let got_scene = read_rgba8(rb_scene, PITCH, x, y);
            let sd = max_rgba_diff(got_scene, exp_scene);
            max_scene_err = max_scene_err.max(sd);
            assert!(
                sd <= 2,
                "scene pixel ({x},{y}) mismatch: got={got_scene:?} exp={exp_scene:?}"
            );

            let mut exp_ssr_f = cpu_scene_col[idx];
            if y >= 38 && cpu_scene_z[idx] < 0.95 {
                let mut ray_z = cpu_scene_z[idx];
                let mut hit = false;
                for step in 1..=48i32 {
                    let my = y as i32 - step;
                    if my < 0 {
                        break;
                    }
                    ray_z += 0.006;
                    let sidx = (my as u32 * W + x) as usize;
                    let sample_z = cpu_scene_z[sidx];
                    if sample_z < 0.95 && sample_z <= ray_z && (ray_z - sample_z) < 0.22 {
                        let rc = cpu_scene_col[sidx];
                        exp_ssr_f = [
                            exp_ssr_f[0] * 0.30 + rc[0] * 0.70,
                            exp_ssr_f[1] * 0.30 + rc[1] * 0.70,
                            exp_ssr_f[2] * 0.30 + rc[2] * 0.70,
                            1.0,
                        ];
                        hit = true;
                        break;
                    }
                }
                if hit {
                    reflected_floor_px += 1;
                } else {
                    unreflected_floor_px += 1;
                }
            }
            let exp_ssr = [
                unorm8(exp_ssr_f[0]),
                unorm8(exp_ssr_f[1]),
                unorm8(exp_ssr_f[2]),
                255,
            ];
            let got_ssr = read_rgba8(rb_ssr, PITCH, x, y);
            let rd = max_rgba_diff(got_ssr, exp_ssr);
            max_ssr_err = max_ssr_err.max(rd);
            assert!(
                rd <= 2,
                "SSR pixel ({x},{y}) mismatch: got={got_ssr:?} exp={exp_ssr:?}"
            );
        }
    }

    // Confirm vivid reflection on floor directly in front of pillar (near base and further down),
    // and unreflected dark floor to the left and right of the pillar.
    let refl_near_base = read_rgba8(rb_ssr, PITCH, 32, 42);
    let refl_mid_floor = read_rgba8(rb_ssr, PITCH, 32, 56);
    let refl_far_floor = read_rgba8(rb_ssr, PITCH, 32, 62);
    let floor_left = read_rgba8(rb_ssr, PITCH, 10, 50);
    let floor_right = read_rgba8(rb_ssr, PITCH, 54, 50);
    assert!(
        refl_near_base[0] >= 160 && refl_near_base[2] >= 130,
        "expected bright magenta-coral reflection near pillar base, got {refl_near_base:?}"
    );
    assert!(
        refl_far_floor[1] > refl_near_base[1] + 25,
        "expected vertical gradient reflection on floor (near_base={refl_near_base:?}, far_floor={refl_far_floor:?})"
    );
    assert!(
        max_rgba_diff(floor_left, [31, 36, 46, 255]) <= 2
            && max_rgba_diff(floor_right, [31, 36, 46, 255]) <= 2,
        "expected dark unreflected floor outside pillar X-span, got left={floor_left:?} right={floor_right:?}"
    );
    assert!(
        reflected_floor_px >= 350,
        "expected >= 350 reflected floor pixels, got {reflected_floor_px}"
    );

    eprintln!(
        "[entry943 PASS] {label} on `{}`: reflected_floor_px={reflected_floor_px} unreflected_floor_px={unreflected_floor_px} near_base={refl_near_base:?} mid={refl_mid_floor:?} far={refl_far_floor:?} max_scene_err={max_scene_err} max_ssr_err={max_ssr_err}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_SCENE_VB,
            TEX_SCENE_COLOR,
            TEX_SCENE_DEPTH,
            TEX_SSR_OUT,
            BUF_RB_SCENE,
            BUF_RB_SSR,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: R16G16B16A16_SINT + R32G32_UINT Integer UAV->SRV Pack/Unpack
// ============================================================================

const INTTEX_WRITE_CS_HLSL: &str = r#"
RWTexture2D<int4> gOutSint : register(u0);
RWTexture2D<uint2> gOutUint : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 32u || gid.y >= 32u) {
        return;
    }
    int2 p = int2(gid.xy);
    int ix = int(gid.x);
    int iy = int(gid.y);

    int s0 = -32000 + ix * 2000;
    int s1 = 30000 - iy * 1900;
    int s2 = (ix - 16) * (iy - 16) * 100;
    int s3 = -1 - (ix + iy) * 37;
    gOutSint[p] = int4(s0, s1, s2, s3);

    uint ux = gid.x;
    uint uy = gid.y;
    uint u0 = 0xA5000000u | (ux << 16u) | (uy << 8u) | ((ux ^ uy) & 0xFFu);
    uint u1 = 0xDEADBEEFu ^ (ux * 0x01010101u) ^ (uy * 0x00100100u);
    gOutUint[p] = uint2(u0, u1);
}
"#;

const INTTEX_VERIFY_PS_HLSL: &str = r#"
Texture2D<int4> gInSint : register(t0);
Texture2D<uint2> gInUint : register(t1);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    int ix = p.x;
    int iy = p.y;
    uint ux = uint(p.x);
    uint uy = uint(p.y);

    int4 s = gInSint.Load(int3(p, 0));
    uint2 u = gInUint.Load(int3(p, 0));

    int4 exp_s = int4(
        -32000 + ix * 2000,
        30000 - iy * 1900,
        (ix - 16) * (iy - 16) * 100,
        -1 - (ix + iy) * 37
    );
    uint2 exp_u = uint2(
        0xA5000000u | (ux << 16u) | (uy << 8u) | ((ux ^ uy) & 0xFFu),
        0xDEADBEEFu ^ (ux * 0x01010101u) ^ (uy * 0x00100100u)
    );

    bool sint_ok = (s.x == exp_s.x) && (s.y == exp_s.y) && (s.z == exp_s.z) && (s.w == exp_s.w);
    bool uint_ok = (u.x == exp_u.x) && (u.y == exp_u.y);

    float r = sint_ok ? float((s.x + 32000) / 250) / 255.0 : 0.0;
    float g = uint_ok ? float(u.x & 0xFFu) / 255.0 : 0.0;
    float b = (sint_ok && uint_ok) ? 1.0 : 0.0;
    return float4(r, g, b, 1.0);
}
"#;

#[test]
fn entry943_inttex_r16g16b16a16_sint_r32g32_uint_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "inttex_r16g16b16a16_sint_r32g32_uint";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const PITCH_8B: u32 = aligned_pitch(W * 8);
    const PITCH_4B: u32 = aligned_pitch(W * 4);

    let fs_vb_bytes = fullscreen_quad_pos_bytes(W, H);

    const BUF_FS_VB: u64 = 943_2001;
    const TEX_SINT: u64 = 943_2002;
    const TEX_UINT: u64 = 943_2003;
    const TEX_VERIFY: u64 = 943_2004;
    const BUF_RB_SINT: u64 = 943_2005;
    const BUF_RB_UINT: u64 = 943_2006;
    const BUF_RB_VERIFY: u64 = 943_2007;

    const PSO_WRITE_CS: u64 = 943_2101;
    const PSO_VERIFY_GFX: u64 = 943_2102;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry943_t2_write_cs.hlsl",
        INTTEX_WRITE_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry943_t2_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry943_t2_verify_ps.hlsl",
        INTTEX_VERIFY_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_sint = find_binding(&cs_b, &[10], 0);
    let b_cs_uint = find_binding(&cs_b, &[10], 1);
    let b_ps_sint = find_binding(&ps_b, &[1], 0);
    let b_ps_uint = find_binding(&ps_b, &[1], 1);

    let pso_cs = D3d12ExecComputePsoSpec {
        id: PSO_WRITE_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };
    let pso_gfx = base_gfx_pso(
        PSO_VERIFY_GFX,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".into(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".into(),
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

    let resources = vec![
        make_buffer_spec(BUF_FS_VB, fs_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            TEX_SINT,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16B16A16_SINT,
            false,
            false,
        ),
        make_tex2d_spec(TEX_UINT, W, H, 1, DXGI_FORMAT_R32G32_UINT, false, false),
        make_tex2d_spec(TEX_VERIFY, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_SINT, u64::from(PITCH_8B * H), false, true),
        make_buffer_spec(BUF_RB_UINT, u64::from(PITCH_8B * H), false, true),
        make_buffer_spec(BUF_RB_VERIFY, u64::from(PITCH_4B * H), false, true),
    ];

    let cmds = vec![
        barrier_cmd(
            TEX_SINT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            TEX_UINT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_WRITE_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_sint.spirv_binding,
                    kind: b_cs_sint.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_SINT,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: 4,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_uint.spirv_binding,
                    kind: b_cs_uint.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_UINT,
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
        barrier_cmd(
            TEX_SINT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_UINT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_VERIFY,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_VERIFY,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_VERIFY, 0)],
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
            pso_id: PSO_VERIFY_GFX,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_sint.spirv_binding,
                    kind: b_ps_sint.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_SINT, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_uint.spirv_binding,
                    kind: b_ps_uint.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_UINT, 0, 1),
                },
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_SINT,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_UINT,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_VERIFY,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_SINT,
            dst_offset: 0,
            row_pitch: PITCH_8B,
            width: W,
            height: H,
            src_tex_id: TEX_SINT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_UINT,
            dst_offset: 0,
            row_pitch: PITCH_8B,
            width: W,
            height: H,
            src_tex_id: TEX_UINT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_VERIFY,
            dst_offset: 0,
            row_pitch: PITCH_4B,
            width: W,
            height: H,
            src_tex_id: TEX_VERIFY,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(BUF_FS_VB, fs_vb_bytes.as_slice())],
            &[
                (BUF_RB_SINT, (PITCH_8B * H) as usize),
                (BUF_RB_UINT, (PITCH_8B * H) as usize),
                (BUF_RB_VERIFY, (PITCH_4B * H) as usize),
            ],
            &[pso_gfx],
            &[pso_cs],
            &cmds,
            None,
        )
        .expect("entry943_t2 execute_batch failed");

    let rb_sint = find_rb(&batch.readback_buffers, BUF_RB_SINT);
    let rb_uint = find_rb(&batch.readback_buffers, BUF_RB_UINT);
    let rb_verify = find_rb(&batch.readback_buffers, BUF_RB_VERIFY);

    let mut sint_exact = 0u32;
    let mut uint_exact = 0u32;
    let mut verify_exact = 0u32;

    for y in 0..H {
        for x in 0..W {
            let ix = x as i32;
            let iy = y as i32;
            let exp_s = [
                (-32000 + ix * 2000) as i16,
                (30000 - iy * 1900) as i16,
                ((ix - 16) * (iy - 16) * 100) as i16,
                (-1 - (ix + iy) * 37) as i16,
            ];
            let off8 = (y * PITCH_8B + x * 8) as usize;
            let got_s = [
                i16::from_le_bytes([rb_sint[off8], rb_sint[off8 + 1]]),
                i16::from_le_bytes([rb_sint[off8 + 2], rb_sint[off8 + 3]]),
                i16::from_le_bytes([rb_sint[off8 + 4], rb_sint[off8 + 5]]),
                i16::from_le_bytes([rb_sint[off8 + 6], rb_sint[off8 + 7]]),
            ];
            assert_eq!(got_s, exp_s, "R16G16B16A16_SINT mismatch at ({x},{y})");
            sint_exact += 1;

            let exp_u = [
                0xA500_0000u32 | (x << 16) | (y << 8) | ((x ^ y) & 0xFF),
                0xDEAD_BEEFu32 ^ x.wrapping_mul(0x0101_0101) ^ y.wrapping_mul(0x0010_0100),
            ];
            let got_u = [
                u32::from_le_bytes([
                    rb_uint[off8],
                    rb_uint[off8 + 1],
                    rb_uint[off8 + 2],
                    rb_uint[off8 + 3],
                ]),
                u32::from_le_bytes([
                    rb_uint[off8 + 4],
                    rb_uint[off8 + 5],
                    rb_uint[off8 + 6],
                    rb_uint[off8 + 7],
                ]),
            ];
            assert_eq!(got_u, exp_u, "R32G32_UINT mismatch at ({x},{y})");
            uint_exact += 1;

            let exp_px = [
                (((i32::from(exp_s[0]) + 32000) / 250) as u8),
                ((exp_u[0] & 0xFF) as u8),
                255,
                255,
            ];
            let got_px = read_rgba8(rb_verify, PITCH_4B, x, y);
            assert!(
                max_rgba_diff(got_px, exp_px) <= 1 && got_px[2] == 255,
                "PS Load verification mismatch at ({x},{y}): got={got_px:?} exp={exp_px:?}"
            );
            verify_exact += 1;
        }
    }

    eprintln!(
        "[entry943 PASS] {label} on `{}`: sint_exact={sint_exact}/1024 uint_exact={uint_exact}/1024 ps_verify_exact={verify_exact}/1024",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_FS_VB,
            TEX_SINT,
            TEX_UINT,
            TEX_VERIFY,
            BUF_RB_SINT,
            BUF_RB_UINT,
            BUF_RB_VERIFY,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: All 5 D3D12 Blend-Ops Matrix (ADD, SUBTRACT, REV_SUBTRACT, MIN, MAX)
// ============================================================================

#[test]
fn entry943_blend_ops_5strip_matrix_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "blend_ops_5strip_matrix";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const STRIP_W: u32 = 32;
    const STRIPS: u32 = 5;
    const W: u32 = STRIP_W * STRIPS;
    const H: u32 = 32;
    const PITCH: u32 = aligned_pitch(W * 4);

    // Base clear color [100, 120, 140, 255], source draw color [180, 70, 140, 255].
    let base_rgba = [100.0 / 255.0, 120.0 / 255.0, 140.0 / 255.0, 1.0];
    let src_rgba = [180.0 / 255.0, 70.0 / 255.0, 140.0 / 255.0, 1.0];

    let blend_specs: [(&str, u32, [u8; 4]); 5] = [
        ("ADD", D3D12_BLEND_OP_ADD, [255, 190, 255, 255]),
        ("SUBTRACT", D3D12_BLEND_OP_SUBTRACT, [80, 0, 0, 255]),
        ("REV_SUBTRACT", D3D12_BLEND_OP_REV_SUBTRACT, [0, 50, 0, 255]),
        ("MIN", D3D12_BLEND_OP_MIN, [100, 70, 140, 255]),
        ("MAX", D3D12_BLEND_OP_MAX, [180, 120, 140, 255]),
    ];

    let mut strip_verts = Vec::<f32>::new();
    for s in 0..STRIPS {
        push_pixel_quad(
            &mut strip_verts,
            [W, H],
            [s * STRIP_W, 0, (s + 1) * STRIP_W, H],
            0.5,
        );
    }
    let strip_vb_bytes = f32s_to_bytes(&strip_verts);

    const BUF_VB: u64 = 943_3001;
    const TEX_RTV: u64 = 943_3002;
    const BUF_RB: u64 = 943_3003;
    const PSO_BASE: u64 = 943_3100;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry943_t3_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry943_t3_ps.hlsl",
        SOLID_COLOR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_ps_cb = find_binding(&ps_b, &[0], 0);
    let merged_b = merge_bindings(&[&vs_b, &ps_b]);

    let mut gfx_psos = Vec::with_capacity(5);
    for (i, &(_name, op, _exp)) in blend_specs.iter().enumerate() {
        let mut pso = base_gfx_pso(
            PSO_BASE + i as u64,
            vs_spv.clone(),
            Some(ps_spv.clone()),
            merged_b.clone(),
            vec![("POSITION".into(), 0, 0)],
            vec![D3d12ExecInputElement {
                semantic_name: "POSITION".into(),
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
        pso.blend_enable[0] = true;
        pso.src_blend[0] = D3D12_BLEND_ONE;
        pso.dst_blend[0] = D3D12_BLEND_ONE;
        pso.blend_op[0] = op;
        pso.src_blend_alpha[0] = D3D12_BLEND_ONE;
        pso.dst_blend_alpha[0] = D3D12_BLEND_ZERO;
        pso.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;
        gfx_psos.push(pso);
    }

    let resources = vec![
        make_buffer_spec(BUF_VB, strip_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB, u64::from(PITCH * H), false, true),
    ];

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
            color: base_rgba,
            rects: vec![],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RTV, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 16)],
        },
    ];

    let src_words = f32s_to_u32_words(&src_rgba);
    for i in 0..STRIPS {
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BASE + u64::from(i),
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_ps_cb.spirv_binding,
                kind: b_ps_cb.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: src_words.clone(),
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: i * 6,
            first_instance: 0,
        });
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

    let batch = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, strip_vb_bytes.as_slice())],
            &[(BUF_RB, (PITCH * H) as usize)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("entry943_t3 execute_batch failed");

    let rb = find_rb(&batch.readback_buffers, BUF_RB);
    let mut max_err = 0u8;
    let mut summary = Vec::with_capacity(5);
    for (s, &(name, _op, exp)) in blend_specs.iter().enumerate() {
        let x0 = s as u32 * STRIP_W;
        let x1 = x0 + STRIP_W;
        let mut strip_max_err = 0u8;
        for y in 0..H {
            for x in x0..x1 {
                let got = read_rgba8(rb, PITCH, x, y);
                let diff = max_rgba_diff(got, exp);
                strip_max_err = strip_max_err.max(diff);
                max_err = max_err.max(diff);
                assert!(
                    diff <= 1,
                    "blend strip {s} ({name}) mismatch at ({x},{y}): got={got:?} exp={exp:?}"
                );
            }
        }
        let sample = read_rgba8(rb, PITCH, x0 + STRIP_W / 2, H / 2);
        summary.push(format!("{name}={sample:?}(err={strip_max_err})"));
    }

    eprintln!(
        "[entry943 PASS] {label} on `{}`: {} max_err={max_err}",
        caps.device_name,
        summary.join(" "),
    );

    cleanup_and_check_leaks(&mut exec, &[BUF_VB, TEX_RTV, BUF_RB], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: 8-Offset Inline SetGraphicsRootConstantBufferView GPU VA Ring
// ============================================================================

const ROOT_CBV_TILE_PS_HLSL: &str = r#"
cbuffer TileCbv : register(b0) {
    float4 gBaseColor;
    float4 gAccentBias;
};

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    return float4(saturate(gBaseColor.rgb + gAccentBias.rgb), 1.0);
}
"#;

#[test]
fn entry943_root_cbv_8offset_va_ring_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "root_cbv_8offset_va_ring";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const TILE_W: u32 = 32;
    const TILE_H: u32 = 32;
    const COLS: u32 = 4;
    const ROWS: u32 = 2;
    const TILES: usize = 8;
    const W: u32 = TILE_W * COLS;
    const H: u32 = TILE_H * ROWS;
    const PITCH: u32 = aligned_pitch(W * 4);
    const CBV_STRIDE: usize = 256;
    const RING_BYTES: usize = 4096;

    // 8 distinct 256-byte-aligned CBV payloads (gBaseColor + gAccentBias) packed into ONE 4 KiB buffer.
    let tile_cbvs: [([f32; 4], [f32; 4]); TILES] = [
        ([0.85, 0.10, 0.10, 1.0], [0.05, 0.02, 0.00, 0.0]), // Tile 0: crimson
        ([0.10, 0.80, 0.15, 1.0], [0.02, 0.08, 0.05, 0.0]), // Tile 1: emerald
        ([0.10, 0.25, 0.85, 1.0], [0.05, 0.05, 0.10, 0.0]), // Tile 2: cobalt
        ([0.90, 0.75, 0.05, 1.0], [0.06, 0.10, 0.05, 0.0]), // Tile 3: gold
        ([0.75, 0.10, 0.80, 1.0], [0.10, 0.05, 0.12, 0.0]), // Tile 4: magenta
        ([0.05, 0.75, 0.80, 1.0], [0.05, 0.15, 0.10, 0.0]), // Tile 5: cyan
        ([0.88, 0.42, 0.08, 1.0], [0.08, 0.08, 0.04, 0.0]), // Tile 6: tangerine
        ([0.55, 0.55, 0.65, 1.0], [0.15, 0.20, 0.25, 0.0]), // Tile 7: silver-blue
    ];

    let mut cbv_ring_bytes = vec![0u8; RING_BYTES];
    let mut tile_verts = Vec::<f32>::new();
    for (i, &(base, bias)) in tile_cbvs.iter().enumerate() {
        let off = i * CBV_STRIDE;
        let payload = f32s_to_bytes(&[
            base[0], base[1], base[2], base[3], bias[0], bias[1], bias[2], bias[3],
        ]);
        cbv_ring_bytes[off..off + payload.len()].copy_from_slice(&payload);

        let tx = (i as u32) % COLS;
        let ty = (i as u32) / COLS;
        push_pixel_quad(
            &mut tile_verts,
            [W, H],
            [
                tx * TILE_W,
                ty * TILE_H,
                (tx + 1) * TILE_W,
                (ty + 1) * TILE_H,
            ],
            0.5,
        );
    }
    let tile_vb_bytes = f32s_to_bytes(&tile_verts);

    const BUF_VB: u64 = 943_4001;
    const BUF_CBV_RING: u64 = 943_4002;
    const TEX_RTV: u64 = 943_4003;
    const BUF_RB: u64 = 943_4004;
    const PSO_TILE: u64 = 943_4101;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry943_t4_vs.hlsl",
        POS_ONLY_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry943_t4_ps.hlsl",
        ROOT_CBV_TILE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_ps_cb = find_binding(&ps_b, &[0], 0);

    let pso = base_gfx_pso(
        PSO_TILE,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".into(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".into(),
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

    let resources = vec![
        make_buffer_spec(BUF_VB, tile_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_CBV_RING, RING_BYTES as u64, true, false),
        make_tex2d_spec(TEX_RTV, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB, u64::from(PITCH * H), false, true),
    ];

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
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 16)],
        },
    ];

    // 8 draws into 8 tiles, each calling SetGraphicsRootConstantBufferView(0, base_va + i * 256).
    for i in 0..TILES {
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_TILE,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_ps_cb.spirv_binding,
                kind: b_ps_cb.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: BUF_CBV_RING,
                    offset: (i * CBV_STRIDE) as u64,
                    size: CBV_STRIDE as u64,
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: (i as u32) * 6,
            first_instance: 0,
        });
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

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (BUF_VB, tile_vb_bytes.as_slice()),
                (BUF_CBV_RING, cbv_ring_bytes.as_slice()),
            ],
            &[(BUF_RB, (PITCH * H) as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry943_t4 execute_batch failed");

    let rb = find_rb(&batch.readback_buffers, BUF_RB);
    let mut max_err = 0u8;
    let mut tile_samples = Vec::with_capacity(TILES);
    for (i, &(base, bias)) in tile_cbvs.iter().enumerate() {
        let exp = [
            unorm8((base[0] + bias[0]).clamp(0.0, 1.0)),
            unorm8((base[1] + bias[1]).clamp(0.0, 1.0)),
            unorm8((base[2] + bias[2]).clamp(0.0, 1.0)),
            255,
        ];
        let tx = (i as u32) % COLS;
        let ty = (i as u32) / COLS;
        let x0 = tx * TILE_W;
        let y0 = ty * TILE_H;
        for y in y0..(y0 + TILE_H) {
            for x in x0..(x0 + TILE_W) {
                let got = read_rgba8(rb, PITCH, x, y);
                let diff = max_rgba_diff(got, exp);
                max_err = max_err.max(diff);
                assert!(
                    diff <= 1,
                    "CBV ring tile {i} (offset={}) mismatch at ({x},{y}): got={got:?} exp={exp:?}",
                    i * CBV_STRIDE
                );
            }
        }
        let sample = read_rgba8(rb, PITCH, x0 + TILE_W / 2, y0 + TILE_H / 2);
        tile_samples.push(format!("t{i}={sample:?}"));
    }

    eprintln!(
        "[entry943 PASS] {label} on `{}`: {} max_err={max_err}",
        caps.device_name,
        tile_samples.join(" "),
    );

    cleanup_and_check_leaks(&mut exec, &[BUF_VB, BUF_CBV_RING, TEX_RTV, BUF_RB], label);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
