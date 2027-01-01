//! Entry #913: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Multi-Pass Compute Sobel Edge Detector + `R8_UNORM` / `R16_FLOAT` Overlay
//!    (`entry913_sobel_edge_detector_r8_r16f_overlay_dual_adapter`):**
//!    - Uploads a `64x64` high-contrast test pattern (bright square `[16..48) x [16..48)` on a
//!      dark navy background) into an `R8G8B8A8_UNORM` texture.
//!    - Compute Pass 1 (`cs_6_0`) converts RGB to Rec.709 luminance in an `R8_UNORM` storage
//!      image UAV.
//!    - Compute Pass 2 (`cs_6_0`) evaluates a 3x3 Sobel edge magnitude filter into an
//!      `R16_FLOAT` storage image UAV (preserving HDR magnitudes > 1.0 on crisp boundaries).
//!    - Graphics Pass 3 (`vs_6_0` + `ps_6_0`) composites bright cyan edge glow over the source
//!      RGB into an `R8G8B8A8_UNORM` RTV.
//!    - Readback verifies both the `R16_FLOAT` Sobel field and the composited overlay: strong
//!      edge magnitude and glow strictly on the square boundary and exact zero false edges inside
//!      flat interior and exterior regions, plus strict zero-leak teardown.
//!
//! 2. **Geometry Shader `SV_RenderTargetArrayIndex` 6-Slice Layered `Texture2DArray` RTV
//!    (`entry913_gs_rt_array_index_6slice_layered_rtv_dual_adapter`):**
//!    - Creates a `32x32x6` `R8G8B8A8_UNORM` `Texture2DArray` RTV and binds a single layered RTV
//!      spanning slices `0..6`.
//!    - Executes a single draw call with a `gs_5_0` geometry shader emitting 6 distinct colored
//!      fullscreen triangles routed via `SV_RenderTargetArrayIndex = 0..5`.
//!    - Composites all 6 slices via `Texture2DArray<float4>` SRV into a 6-tile `96x64` atlas RTV.
//!    - Readback verifies all `6144/6144` atlas pixels (`1024` per slice) match their exact
//!      unique slice color with zero slice bleed, plus strict zero-leak teardown.
//!
//! 3. **8-Iteration Ping-Pong Compute 2D Jacobi Heat Diffusion with Explicit UAV Barriers
//!    (`entry913_jacobi_2d_heat_diffusion_8iter_pingpong_dual_adapter`):**
//!    - Uploads a `32x32` float temperature field into `BUF_A` with fixed hot left boundary
//!      (`x == 0 -> 1.0`), fixed cold right boundary (`x == 31 -> 0.0`), and a non-uniform 2D
//!      initial interior block.
//!    - Runs 8 compute iterations ping-ponging `BUF_A <-> BUF_B` (`RWStructuredBuffer<float>`)
//!      with explicit UAV-to-UAV barriers (`UNORDERED_ACCESS -> UNORDERED_ACCESS`) between every
//!      step.
//!    - Readback verifies all `1024/1024` floats match the CPU reference within `1e-4` with zero
//!      UAV race, plus strict zero-leak teardown.
//!
//! 4. **Single Render Pass Mid-Pass `IASetIndexBuffer` Switch (`R16_UINT` <-> `R32_UINT`)
//!    (`entry913_mid_pass_ib_switch_r16_r32_dual_adapter`):**
//!    - Uploads a shared 8-vertex persistent upload buffer (left orange-red quad on vertices
//!      `0..4`, right sky-cyan quad on vertices `4..8`), a 16-bit index buffer (`R16_UINT`) for
//!      the left mesh, and a 32-bit index buffer (`R32_UINT`) for the right mesh.
//!    - Inside a single render pass, binds `R16_UINT` and draws the left mesh, then switches
//!      `SetIndexBuffer` mid-pass to `R32_UINT` and draws the right mesh.
//!    - Readback verifies all `4096/4096` pixels match exact geometry and colors for both meshes
//!      and background, plus strict zero-leak teardown.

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
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R16_FLOAT: u32 = 54;
const DXGI_FORMAT_R16_UINT: u32 = 57;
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
    geometry_shader: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry913_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry913 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        geometry_shader: vk_dev.supports_geometry_shader(),
    };
    eprintln!(
        "[entry913] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} gs={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.geometry_shader,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry913 skip] {label}: executor init failed ({e:?})");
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

fn make_tex2d_array_spec(
    id: u64,
    width: u32,
    height: u32,
    array_size: u32,
    dxgi_format: u32,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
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
    dsv_format: u32,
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

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

fn read_r16f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> f32 {
    let off = (y * pitch + x * 2) as usize;
    f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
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
        "[entry913 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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

const FULLSCREEN_TRI_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
};

VsOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? -3.0 : 1.0);
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

// ============================================================================
// Test 1: Multi-Pass Compute Sobel Edge Detector + R8_UNORM / R16_FLOAT Overlay
// ============================================================================

const SOBEL_LUMA_CS_HLSL: &str = r#"
Texture2D<float4> gSrc : register(t0);
RWTexture2D<float> gLuma : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    float4 c = gSrc.Load(int3(int(gid.x), int(gid.y), 0));
    float luma = dot(c.rgb, float3(0.2126, 0.7152, 0.0722));
    gLuma[gid.xy] = luma;
}
"#;

const SOBEL_MAG_CS_HLSL: &str = r#"
Texture2D<float> gLuma : register(t0);
RWTexture2D<float> gEdge : register(u0);

float sample_luma(int x, int y) {
    int cx = clamp(x, 0, 63);
    int cy = clamp(y, 0, 63);
    return gLuma.Load(int3(cx, cy, 0));
}

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }
    int x = int(gid.x);
    int y = int(gid.y);
    float tl = sample_luma(x - 1, y - 1);
    float tm = sample_luma(x,     y - 1);
    float tr = sample_luma(x + 1, y - 1);
    float ml = sample_luma(x - 1, y);
    float mr = sample_luma(x + 1, y);
    float bl = sample_luma(x - 1, y + 1);
    float bm = sample_luma(x,     y + 1);
    float br = sample_luma(x + 1, y + 1);

    float gx = (-tl + tr) + (-2.0 * ml + 2.0 * mr) + (-bl + br);
    float gy = (-tl - 2.0 * tm - tr) + (bl + 2.0 * bm + br);
    float mag = sqrt(gx * gx + gy * gy);
    gEdge[gid.xy] = mag;
}
"#;

const SOBEL_OVERLAY_PS_HLSL: &str = r#"
Texture2D<float4> gSrc : register(t0);
Texture2D<float> gEdge : register(t1);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    float4 src = gSrc.Load(int3(p, 0));
    float mag = gEdge.Load(int3(p, 0));
    float glow = saturate(mag * 0.35);
    float3 edge_color = float3(0.0, 1.0, 1.0);
    float3 out_rgb = lerp(src.rgb, edge_color, glow);
    return float4(out_rgb, 1.0);
}
"#;

#[test]
fn entry913_sobel_edge_detector_r8_r16f_overlay_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "sobel_edge_detector_r8_r16f_overlay";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH_RGBA: u32 = aligned_pitch(W * 4);
    const PITCH_R16F: u32 = aligned_pitch(W * 2);
    const IMG_RGBA_BYTES: usize = (PITCH_RGBA * H) as usize;
    const IMG_R16F_BYTES: usize = (PITCH_R16F * H) as usize;

    let bg_px: [u8; 4] = [20, 30, 50, 255];
    let fg_px: [u8; 4] = [240, 240, 240, 255];
    let mut src_upload = vec![0u8; IMG_RGBA_BYTES];
    for y in 0..H {
        for x in 0..W {
            let off = (y * PITCH_RGBA + x * 4) as usize;
            let px = if (16..48).contains(&x) && (16..48).contains(&y) {
                fg_px
            } else {
                bg_px
            };
            src_upload[off..off + 4].copy_from_slice(&px);
        }
    }

    const BUF_UPLOAD: u64 = 913_1001;
    const TEX_SRC: u64 = 913_1002;
    const TEX_LUMA: u64 = 913_1003;
    const TEX_EDGE: u64 = 913_1004;
    const TEX_OUT: u64 = 913_1005;
    const BUF_RB_OUT: u64 = 913_1006;
    const BUF_RB_EDGE: u64 = 913_1007;

    const PSO_LUMA: u64 = 913_1101;
    const PSO_SOBEL: u64 = 913_1102;
    const PSO_OVERLAY: u64 = 913_1103;

    let (luma_spv, luma_b) = compile_hlsl_stage(
        "entry913_t1_luma.hlsl",
        SOBEL_LUMA_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (sobel_spv, sobel_b) = compile_hlsl_stage(
        "entry913_t1_sobel.hlsl",
        SOBEL_MAG_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry913_t1_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry913_t1_ps.hlsl",
        SOBEL_OVERLAY_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_luma_src = find_binding(&luma_b, &[1], 0);
    let b_luma_uav = find_binding(&luma_b, &[10], 0);
    let b_sobel_in = find_binding(&sobel_b, &[1], 0);
    let b_sobel_uav = find_binding(&sobel_b, &[10], 0);
    let b_ps_src = find_binding(&ps_b, &[1], 0);
    let b_ps_edge = find_binding(&ps_b, &[1], 1);

    let resources = [
        make_buffer_spec(BUF_UPLOAD, IMG_RGBA_BYTES as u64, true, false),
        make_tex2d_spec(TEX_SRC, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false),
        make_tex2d_spec(TEX_LUMA, W, H, DXGI_FORMAT_R8_UNORM, false),
        make_tex2d_spec(TEX_EDGE, W, H, DXGI_FORMAT_R16_FLOAT, false),
        make_tex2d_spec(TEX_OUT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(BUF_RB_OUT, IMG_RGBA_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_EDGE, IMG_R16F_BYTES as u64, false, true),
    ];

    let compute_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_LUMA,
            cs_spirv: luma_spv,
            bindings: luma_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_SOBEL,
            cs_spirv: sobel_spv,
            bindings: sobel_b,
        },
    ];
    let gfx_psos = [base_gfx_pso(
        PSO_OVERLAY,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    )];

    let cmds = vec![
        // Upload crisp pattern into TEX_SRC.
        barrier_cmd(
            TEX_SRC,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_SRC,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_UPLOAD,
            src_offset: 0,
            row_pitch: PITCH_RGBA,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            TEX_SRC,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_LUMA,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Compute Pass 1: RGB -> R8_UNORM luminance UAV.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_LUMA,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_luma_src.spirv_binding,
                    kind: b_luma_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_SRC, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_luma_uav.spirv_binding,
                    kind: b_luma_uav.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_LUMA,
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
            TEX_LUMA,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_EDGE,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Compute Pass 2: 3x3 Sobel edge magnitude -> R16_FLOAT UAV.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SOBEL,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_sobel_in.spirv_binding,
                    kind: b_sobel_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_LUMA, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_sobel_uav.spirv_binding,
                    kind: b_sobel_uav.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_EDGE,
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
            TEX_SRC,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_EDGE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        // Graphics Pass 3: composite cyan edge glow over source RGB.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_OVERLAY,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_src.spirv_binding,
                    kind: b_ps_src.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_SRC, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_edge.spirv_binding,
                    kind: b_ps_edge.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_EDGE, 0, 1),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Read back composited overlay and raw R16_FLOAT Sobel edge map.
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_OUT,
            dst_offset: 0,
            row_pitch: PITCH_RGBA,
            width: W,
            height: H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            TEX_EDGE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_EDGE,
            dst_offset: 0,
            row_pitch: PITCH_R16F,
            width: W,
            height: H,
            src_tex_id: TEX_EDGE,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[(BUF_UPLOAD, src_upload.as_slice())],
            &[(BUF_RB_OUT, IMG_RGBA_BYTES), (BUF_RB_EDGE, IMG_R16F_BYTES)],
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("execute Sobel multi-pass batch");

    let rb_out = find_rb(&outcome.readback_buffers, BUF_RB_OUT);
    let rb_edge = find_rb(&outcome.readback_buffers, BUF_RB_EDGE);

    let mut flat_interior_count = 0u32;
    let mut flat_exterior_count = 0u32;
    let mut straight_edge_count = 0u32;
    let mut corner_edge_count = 0u32;
    let mut min_straight_mag = f32::MAX;
    let mut max_flat_mag = 0.0f32;

    for y in 0..H {
        for x in 0..W {
            let in_sq = (16..48).contains(&x) && (16..48).contains(&y);
            let in_outer_ring = (15..49).contains(&x) && (15..49).contains(&y);
            let in_inner_flat = (17..47).contains(&x) && (17..47).contains(&y);
            let is_boundary = in_outer_ring && !in_inner_flat;

            let mag = read_r16f(rb_edge, PITCH_R16F, x, y);
            let out_px = read_rgba8(rb_out, PITCH_RGBA, x, y);
            assert!(
                mag.is_finite() && mag >= 0.0,
                "invalid R16F Sobel magnitude at ({x},{y}) on `{}`: {mag}",
                caps.device_name,
            );

            if !is_boundary {
                max_flat_mag = max_flat_mag.max(mag);
                assert!(
                    mag <= 1e-4,
                    "false Sobel edge inside flat region at ({x},{y}) on `{}`: mag={mag}",
                    caps.device_name,
                );
                let exp_px = if in_sq { fg_px } else { bg_px };
                assert!(
                    max_rgba_diff(out_px, exp_px) <= 1,
                    "flat overlay mismatch at ({x},{y}) on `{}`: got={out_px:?} exp={exp_px:?}",
                    caps.device_name,
                );
                if in_sq {
                    flat_interior_count += 1;
                } else {
                    flat_exterior_count += 1;
                }
            } else {
                // Distinguish 4 outer corners ((15,15),(15,48),(48,15),(48,48)) where only 1
                // diagonal neighbor differs (mag ~ sqrt(2) * delta_luma ~ 1.17) vs straight
                // boundary pixels (mag ~ 3.2..3.3).
                let is_outer_corner = (x == 15 || x == 48) && (y == 15 || y == 48);
                if is_outer_corner {
                    corner_edge_count += 1;
                    assert!(
                        mag > 1.0,
                        "weak corner Sobel edge at ({x},{y}) on `{}`: mag={mag}",
                        caps.device_name,
                    );
                    assert!(
                        out_px[1] >= 120 && out_px[2] >= 130,
                        "corner edge glow missing at ({x},{y}) on `{}`: got={out_px:?}",
                        caps.device_name,
                    );
                } else {
                    straight_edge_count += 1;
                    min_straight_mag = min_straight_mag.min(mag);
                    assert!(
                        mag > 2.0,
                        "weak boundary Sobel edge at ({x},{y}) on `{}`: mag={mag}",
                        caps.device_name,
                    );
                    // glow = saturate(mag * 0.35) >= 0.7 -> strong cyan glow over source.
                    assert!(
                        out_px[1] >= 230 && out_px[2] >= 230 && out_px[0] <= 80,
                        "boundary cyan glow mismatch at ({x},{y}) on `{}`: got={out_px:?} mag={mag}",
                        caps.device_name,
                    );
                }
            }
        }
    }

    assert_eq!(flat_interior_count, 900, "30x30 flat interior pixel count");
    assert_eq!(
        flat_exterior_count, 2940,
        "flat exterior pixel count (4096 - 34*34)"
    );
    assert_eq!(corner_edge_count, 4, "4 outer square corners");
    assert_eq!(
        straight_edge_count, 252,
        "256 boundary pixels minus 4 outer corners"
    );

    eprintln!(
        "[entry913 PASS] {label} on `{}`: pixels=4096/4096 straight_edges={straight_edge_count} (min_mag={min_straight_mag:.3}) corners={corner_edge_count} flat_in={flat_interior_count} flat_out={flat_exterior_count} (max_flat_mag={max_flat_mag:.2e})",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_UPLOAD,
            TEX_SRC,
            TEX_LUMA,
            TEX_EDGE,
            TEX_OUT,
            BUF_RB_OUT,
            BUF_RB_EDGE,
        ],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: GS SV_RenderTargetArrayIndex 6-Slice Layered Texture2DArray RTV
// ============================================================================

const GS_RTARRAY_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
};

VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 p = (vid == 0u) ? float2(-1.0, -1.0)
             : (vid == 1u) ? float2( 3.0, -1.0)
                           : float2(-1.0,  3.0);
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;

const GS_RTARRAY_GS_HLSL: &str = r#"
struct GsIn {
    float4 pos : SV_Position;
};

struct GsOut {
    float4 pos    : SV_Position;
    float4 col    : TEXCOORD0;
    uint   rt_idx : SV_RenderTargetArrayIndex;
};

[maxvertexcount(18)]
void main(triangle GsIn inp[3], inout TriangleStream<GsOut> stream) {
    float4 colors[6] = {
        float4(230.0 / 255.0,  50.0 / 255.0,  50.0 / 255.0, 1.0),
        float4( 50.0 / 255.0, 215.0 / 255.0,  70.0 / 255.0, 1.0),
        float4( 55.0 / 255.0, 105.0 / 255.0, 240.0 / 255.0, 1.0),
        float4(240.0 / 255.0, 200.0 / 255.0,  40.0 / 255.0, 1.0),
        float4(215.0 / 255.0,  60.0 / 255.0, 225.0 / 255.0, 1.0),
        float4( 45.0 / 255.0, 220.0 / 255.0, 225.0 / 255.0, 1.0),
    };
    for (uint slice = 0u; slice < 6u; slice = slice + 1u) {
        GsOut o;
        o.col = colors[slice];
        o.rt_idx = slice;
        for (uint i = 0u; i < 3u; i = i + 1u) {
            o.pos = inp[i].pos;
            stream.Append(o);
        }
        stream.RestartStrip();
    }
}
"#;

const GS_RTARRAY_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.col;
}
"#;

const ATLAS_COMPOSITE_PS_HLSL: &str = r#"
Texture2DArray<float4> gSlices : register(t0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    int2 p = int2(inp.pos.xy);
    int tile_x = p.x / 32;
    int tile_y = p.y / 32;
    int slice = tile_y * 3 + tile_x;
    int local_x = p.x - tile_x * 32;
    int local_y = p.y - tile_y * 32;
    return gSlices.Load(int4(local_x, local_y, slice, 0));
}
"#;

#[test]
fn entry913_gs_rt_array_index_6slice_layered_rtv_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "gs_rt_array_index_6slice_layered_rtv";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    if !caps.geometry_shader {
        eprintln!(
            "[entry913 skip] {label}: geometry_shader=false on `{}`",
            caps.device_name,
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const SLICE_W: u32 = 32;
    const SLICE_H: u32 = 32;
    const SLICES: u32 = 6;
    const ATLAS_W: u32 = 96;
    const ATLAS_H: u32 = 64;
    const ATLAS_PITCH: u32 = aligned_pitch(ATLAS_W * 4);
    const ATLAS_BYTES: usize = (ATLAS_PITCH * ATLAS_H) as usize;

    const TEX_ARR: u64 = 913_2001;
    const TEX_ATLAS: u64 = 913_2002;
    const BUF_RB: u64 = 913_2003;
    const PSO_LAYERED: u64 = 913_2101;
    const PSO_ATLAS: u64 = 913_2102;

    let (vs_gs_spv, vs_gs_b) = compile_hlsl_stage(
        "entry913_t2_vs.hlsl",
        GS_RTARRAY_VS_HLSL,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (gs_spv, gs_b) = compile_hlsl_stage(
        "entry913_t2_gs.hlsl",
        GS_RTARRAY_GS_HLSL,
        "main",
        "gs_5_0",
        ShaderStage::Geometry,
        0,
    );
    let (ps_gs_spv, ps_gs_b) = compile_hlsl_stage(
        "entry913_t2_ps.hlsl",
        GS_RTARRAY_PS_HLSL,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let (vs_atlas_spv, vs_atlas_b) = compile_hlsl_stage(
        "entry913_t2_atlas_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_atlas_spv, ps_atlas_b) = compile_hlsl_stage(
        "entry913_t2_atlas_ps.hlsl",
        ATLAS_COMPOSITE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_slices = find_binding(&ps_atlas_b, &[1], 0);

    let resources = [
        make_tex2d_array_spec(
            TEX_ARR,
            SLICE_W,
            SLICE_H,
            SLICES,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        make_tex2d_spec(
            TEX_ATLAS,
            ATLAS_W,
            ATLAS_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true,
        ),
        make_buffer_spec(BUF_RB, ATLAS_BYTES as u64, false, true),
    ];

    let mut pso_layered = base_gfx_pso(
        PSO_LAYERED,
        vs_gs_spv,
        Some(ps_gs_spv),
        merge_bindings(&[&vs_gs_b, &gs_b, &ps_gs_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_layered.gs_spirv = Some(gs_spv);

    let pso_atlas = base_gfx_pso(
        PSO_ATLAS,
        vs_atlas_spv,
        Some(ps_atlas_spv),
        merge_bindings(&[&vs_atlas_b, &ps_atlas_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let gfx_psos = [pso_layered, pso_atlas];

    let slice_colors: [[u8; 4]; 6] = [
        [230, 50, 50, 255],
        [50, 215, 70, 255],
        [55, 105, 240, 255],
        [240, 200, 40, 255],
        [215, 60, 225, 255],
        [45, 220, 225, 255],
    ];

    let cmds = vec![
        // Clear all 6 slices to dark sentinel color.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_ARR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: SLICES,
            color: [10.0 / 255.0, 10.0 / 255.0, 10.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        // Bind single layered RTV spanning slices 0..6.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: TEX_ARR,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: SLICES,
            }],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SLICE_W as f32, SLICE_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SLICE_W as i32, SLICE_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        // Single draw call emits 6 colored triangles routed via SV_RenderTargetArrayIndex.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_LAYERED,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_ARR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        // Composite all 6 slices into 96x64 6-tile atlas RTV.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_ATLAS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_ATLAS, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, ATLAS_W as f32, ATLAS_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, ATLAS_W as i32, ATLAS_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ATLAS,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_slices.spirv_binding,
                kind: b_slices.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: TEX_ARR,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: 0,
                    view_dimension: 5, // D3D12_SRV_DIMENSION_TEXTURE2DARRAY
                    shader_4_component_mapping: 0x1688,
                    first_array_slice: 0,
                    array_size: SLICES,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_ATLAS,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
            dst_offset: 0,
            row_pitch: ATLAS_PITCH,
            width: ATLAS_W,
            height: ATLAS_H,
            src_tex_id: TEX_ATLAS,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[],
            &[(BUF_RB, ATLAS_BYTES)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute GS SV_RenderTargetArrayIndex 6-slice layered RTV batch");

    let rb = find_rb(&outcome.readback_buffers, BUF_RB);
    let mut slice_counts = [0u32; 6];
    for y in 0..ATLAS_H {
        for x in 0..ATLAS_W {
            let tile_x = x / SLICE_W;
            let tile_y = y / SLICE_H;
            let slice = (tile_y * 3 + tile_x) as usize;
            let got = read_rgba8(rb, ATLAS_PITCH, x, y);
            let exp = slice_colors[slice];
            assert!(
                max_rgba_diff(got, exp) <= 1,
                "layered RTV slice {slice} pixel mismatch at atlas ({x},{y}) on `{}`: got={got:?} exp={exp:?}",
                caps.device_name,
            );
            slice_counts[slice] += 1;
        }
    }
    for (s, &cnt) in slice_counts.iter().enumerate() {
        assert_eq!(cnt, 1024, "slice {s} pixel count must be 32x32=1024");
    }

    eprintln!(
        "[entry913 PASS] {label} on `{}`: atlas=6144/6144 slices={slice_counts:?} (zero slice bleed)",
        caps.device_name,
    );

    cleanup_and_check_leaks(&mut exec, &[TEX_ARR, TEX_ATLAS, BUF_RB], label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 8-Iteration Ping-Pong Compute 2D Jacobi Heat Diffusion (UAV Barriers)
// ============================================================================

const JACOBI_STEP_CS_HLSL: &str = r#"
RWStructuredBuffer<float> gSrc : register(u0);
RWStructuredBuffer<float> gDst : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint x = gid.x;
    uint y = gid.y;
    if (x >= 32u || y >= 32u) {
        return;
    }
    uint idx = y * 32u + x;
    if (x == 0u) {
        gDst[idx] = 1.0;
        return;
    }
    if (x == 31u) {
        gDst[idx] = 0.0;
        return;
    }
    uint ym = (y > 0u) ? (y - 1u) : 0u;
    uint yp = (y + 1u < 32u) ? (y + 1u) : 31u;
    float left  = gSrc[y * 32u + (x - 1u)];
    float right = gSrc[y * 32u + (x + 1u)];
    float up    = gSrc[ym * 32u + x];
    float down  = gSrc[yp * 32u + x];
    gDst[idx] = 0.25 * (left + right + up + down);
}
"#;

#[test]
fn entry913_jacobi_2d_heat_diffusion_8iter_pingpong_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "jacobi_2d_heat_diffusion_8iter_pingpong";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: usize = 32;
    const H: usize = 32;
    const CELLS: usize = W * H;
    const GRID_BYTES: usize = CELLS * 4;
    const ITERS: usize = 8;

    let mut init_grid = vec![0.0f32; CELLS];
    for y in 0..H {
        for x in 0..W {
            let v = if x == 0 {
                1.0
            } else if x == W - 1 {
                0.0
            } else if x < 16 && y < 16 {
                0.25
            } else {
                0.0
            };
            init_grid[y * W + x] = v;
        }
    }

    // Exact CPU reference for 8 Jacobi iterations.
    let mut cpu_a = init_grid.clone();
    let mut cpu_b = vec![0.0f32; CELLS];
    for iter in 0..ITERS {
        let (src, dst) = if iter % 2 == 0 {
            (&cpu_a, &mut cpu_b)
        } else {
            (&cpu_b, &mut cpu_a)
        };
        for y in 0..H {
            for x in 0..W {
                let idx = y * W + x;
                if x == 0 {
                    dst[idx] = 1.0;
                } else if x == W - 1 {
                    dst[idx] = 0.0;
                } else {
                    let ym = y.saturating_sub(1);
                    let yp = (y + 1).min(H - 1);
                    dst[idx] = 0.25
                        * (src[y * W + (x - 1)]
                            + src[y * W + (x + 1)]
                            + src[ym * W + x]
                            + src[yp * W + x]);
                }
            }
        }
    }
    let cpu_final = &cpu_a; // Even number of iterations lands back in cpu_a.

    let mut upload_bytes = Vec::with_capacity(GRID_BYTES);
    for &v in &init_grid {
        upload_bytes.extend_from_slice(&v.to_le_bytes());
    }

    const BUF_UPLOAD: u64 = 913_3001;
    const BUF_A: u64 = 913_3002;
    const BUF_B: u64 = 913_3003;
    const BUF_RB: u64 = 913_3004;
    const PSO_JACOBI: u64 = 913_3101;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry913_t3_jacobi.hlsl",
        JACOBI_STEP_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let b_src = find_binding(&cs_b, &[4], 0);
    let b_dst = find_binding(&cs_b, &[4], 1);

    let resources = [
        make_buffer_spec(BUF_UPLOAD, GRID_BYTES as u64, true, false),
        make_buffer_spec(BUF_A, GRID_BYTES as u64, false, false),
        make_buffer_spec(BUF_B, GRID_BYTES as u64, false, false),
        make_buffer_spec(BUF_RB, GRID_BYTES as u64, false, true),
    ];

    let compute_psos = [D3d12ExecComputePsoSpec {
        id: PSO_JACOBI,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];

    let mut cmds = vec![
        barrier_cmd(
            BUF_A,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_A,
            dst_offset: 0,
            src_id: BUF_UPLOAD,
            src_offset: 0,
            num_bytes: GRID_BYTES as u64,
        },
        barrier_cmd(
            BUF_A,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_B,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
    ];

    for iter in 0..ITERS {
        let (src_id, dst_id) = if iter % 2 == 0 {
            (BUF_A, BUF_B)
        } else {
            (BUF_B, BUF_A)
        };
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_JACOBI,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_src.spirv_binding,
                    kind: b_src.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: src_id,
                        offset: 0,
                        size: GRID_BYTES as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_dst.spirv_binding,
                    kind: b_dst.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: dst_id,
                        offset: 0,
                        size: GRID_BYTES as u64,
                    },
                },
            ],
            x: (W / 8) as u32,
            y: (H / 8) as u32,
            z: 1,
        });
        // Explicit UAV-to-UAV barrier on the written buffer before the next iteration reads it.
        cmds.push(barrier_cmd(
            dst_id,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
    }

    cmds.push(barrier_cmd(
        BUF_A,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: BUF_RB,
        dst_offset: 0,
        src_id: BUF_A,
        src_offset: 0,
        num_bytes: GRID_BYTES as u64,
    });

    let outcome = exec
        .execute_batch(
            &resources,
            &[(BUF_UPLOAD, upload_bytes.as_slice())],
            &[(BUF_RB, GRID_BYTES)],
            &[],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("execute 8-iteration Jacobi ping-pong batch");

    let rb = find_rb(&outcome.readback_buffers, BUF_RB);
    let mut max_err = 0.0f32;
    for y in 0..H {
        for x in 0..W {
            let idx = y * W + x;
            let off = idx * 4;
            let got = f32::from_le_bytes([rb[off], rb[off + 1], rb[off + 2], rb[off + 3]]);
            let exp = cpu_final[idx];
            let err = (got - exp).abs();
            max_err = max_err.max(err);
            assert!(
                err <= 1e-4,
                "Jacobi mismatch at ({x},{y}) on `{}`: got={got} exp={exp} err={err}",
                caps.device_name,
            );
            if x == 0 {
                assert!(
                    (got - 1.0).abs() <= 1e-6,
                    "left hot boundary must stay 1.0 at (0,{y}): got={got}"
                );
            } else if x == W - 1 {
                assert!(
                    got.abs() <= 1e-6,
                    "right cold boundary must stay 0.0 at (31,{y}): got={got}"
                );
            }
        }
    }

    // Confirm monotonic left-to-right heat diffusion along bottom row (y=28, started at 0.0).
    let row_y = 28usize;
    let mut prev = 1.0f32;
    for x in 1..=8 {
        let off = (row_y * W + x) * 4;
        let v = f32::from_le_bytes([rb[off], rb[off + 1], rb[off + 2], rb[off + 3]]);
        assert!(
            v > 0.0 && v < prev,
            "expected strict diffusion decay at ({x},{row_y}): prev={prev} cur={v}"
        );
        prev = v;
    }

    eprintln!(
        "[entry913 PASS] {label} on `{}`: cells=1024/1024 iters={ITERS} max_err={max_err:.2e} row28_x1={:.4} row28_x8={:.6}",
        caps.device_name,
        cpu_final[row_y * W + 1],
        cpu_final[row_y * W + 8],
    );

    cleanup_and_check_leaks(&mut exec, &[BUF_UPLOAD, BUF_A, BUF_B, BUF_RB], label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Single Render Pass Mid-Pass IASetIndexBuffer Switch (R16 <-> R32)
// ============================================================================

const IB_SWITCH_VS_HLSL: &str = r#"
struct VsIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};

struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VsOut main(VsIn inp) {
    VsOut o;
    o.pos = float4(inp.pos, 0.0, 1.0);
    o.col = inp.col;
    return o;
}
"#;

const IB_SWITCH_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.col;
}
"#;

#[test]
fn entry913_mid_pass_ib_switch_r16_r32_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "mid_pass_ib_switch_r16_r32";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    let px_to_ndc_x = |px: f32| -> f32 { (px / W as f32) * 2.0 - 1.0 };
    let px_to_ndc_y = |py: f32| -> f32 { 1.0 - (py / H as f32) * 2.0 };

    let bg_u8: [u8; 4] = [16, 20, 28, 255];
    let left_u8: [u8; 4] = [235, 85, 45, 255];
    let right_u8: [u8; 4] = [45, 195, 235, 255];
    let left_f = [
        f32::from(left_u8[0]) / 255.0,
        f32::from(left_u8[1]) / 255.0,
        f32::from(left_u8[2]) / 255.0,
        1.0,
    ];
    let right_f = [
        f32::from(right_u8[0]) / 255.0,
        f32::from(right_u8[1]) / 255.0,
        f32::from(right_u8[2]) / 255.0,
        1.0,
    ];

    // Left quad: [4..28) x [8..56) using vertices 0..4 (indexed via R16_UINT).
    // Right quad: [36..60) x [16..48) using vertices 4..8 (indexed via R32_UINT).
    let verts: [([f32; 2], [f32; 4]); 8] = [
        ([px_to_ndc_x(4.0), px_to_ndc_y(8.0)], left_f),
        ([px_to_ndc_x(28.0), px_to_ndc_y(8.0)], left_f),
        ([px_to_ndc_x(28.0), px_to_ndc_y(56.0)], left_f),
        ([px_to_ndc_x(4.0), px_to_ndc_y(56.0)], left_f),
        ([px_to_ndc_x(36.0), px_to_ndc_y(16.0)], right_f),
        ([px_to_ndc_x(60.0), px_to_ndc_y(16.0)], right_f),
        ([px_to_ndc_x(60.0), px_to_ndc_y(48.0)], right_f),
        ([px_to_ndc_x(36.0), px_to_ndc_y(48.0)], right_f),
    ];
    let mut vb_bytes = Vec::with_capacity(8 * 24);
    for (pos, col) in verts {
        for f in pos {
            vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in col {
            vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }

    let ib16_indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut ib16_bytes = Vec::with_capacity(12);
    for idx in ib16_indices {
        ib16_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    let ib32_indices: [u32; 6] = [4, 5, 6, 4, 6, 7];
    let mut ib32_bytes = Vec::with_capacity(24);
    for idx in ib32_indices {
        ib32_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    const BUF_VB: u64 = 913_4001;
    const BUF_IB16: u64 = 913_4002;
    const BUF_IB32: u64 = 913_4003;
    const TEX_RT: u64 = 913_4004;
    const BUF_RB: u64 = 913_4005;
    const PSO_MESH: u64 = 913_4101;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry913_t4_vs.hlsl",
        IB_SWITCH_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry913_t4_ps.hlsl",
        IB_SWITCH_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let resources = [
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_IB16, ib16_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_IB32, ib32_bytes.len() as u64, true, false),
        make_tex2d_spec(TEX_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(BUF_RB, RB_BYTES as u64, false, true),
    ];

    let gfx_psos = [base_gfx_pso(
        PSO_MESH,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".into(), 0, 0), ("COLOR".into(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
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
                aligned_byte_offset: 8,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    )];

    let bg_f = [
        f32::from(bg_u8[0]) / 255.0,
        f32::from(bg_u8[1]) / 255.0,
        f32::from(bg_u8[2]) / 255.0,
        1.0,
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        // Single render pass for both indexed draws.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 24)],
        },
        // Draw 1: 16-bit index buffer (DXGI_FORMAT_R16_UINT) -> left mesh.
        D3d12ExecCommand::SetIndexBuffer(Some((BUF_IB16, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_MESH,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        // Mid-pass switch to 32-bit index buffer (DXGI_FORMAT_R32_UINT) -> right mesh.
        D3d12ExecCommand::SetIndexBuffer(Some((BUF_IB32, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_MESH,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[
                (BUF_VB, vb_bytes.as_slice()),
                (BUF_IB16, ib16_bytes.as_slice()),
                (BUF_IB32, ib32_bytes.as_slice()),
            ],
            &[(BUF_RB, RB_BYTES)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute mid-pass R16/R32 index buffer switch batch");

    let rb = find_rb(&outcome.readback_buffers, BUF_RB);
    let mut left_count = 0u32;
    let mut right_count = 0u32;
    let mut bg_count = 0u32;

    for y in 0..H {
        for x in 0..W {
            let in_left = (4..28).contains(&x) && (8..56).contains(&y);
            let in_right = (36..60).contains(&x) && (16..48).contains(&y);
            let exp = if in_left {
                left_count += 1;
                left_u8
            } else if in_right {
                right_count += 1;
                right_u8
            } else {
                bg_count += 1;
                bg_u8
            };
            let got = read_rgba8(rb, PITCH, x, y);
            assert!(
                max_rgba_diff(got, exp) <= 1,
                "mid-pass IB16/IB32 pixel mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?}",
                caps.device_name,
            );
        }
    }

    assert_eq!(left_count, 1152, "left R16_UINT mesh pixel count (24x48)");
    assert_eq!(right_count, 768, "right R32_UINT mesh pixel count (24x32)");
    assert_eq!(bg_count, 2176, "background pixel count");

    eprintln!(
        "[entry913 PASS] {label} on `{}`: pixels=4096/4096 left_r16={left_count} right_r32={right_count} bg={bg_count}",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[BUF_VB, BUF_IB16, BUF_IB32, TEX_RT, BUF_RB],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
