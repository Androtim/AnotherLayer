//! Entry #910: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **Hardware sRGB Linear/Gamma Roundtrip Pipeline
//!    (`entry910_srgb_hw_linear_gamma_roundtrip_dual_adapter`):**
//!    - Uploads a `64x64` alternating black/white (`0`/`255`) 1x1 checkerboard into an
//!      `R8G8B8A8_UNORM_SRGB` texture.
//!    - Samples it with a hardware linear sampler (`D3D12_FILTER_MIN_MAG_MIP_LINEAR`, `WRAP`)
//!      into an `R8G8B8A8_UNORM_SRGB` RTV:
//!      - Top half (`y < 32`) samples exact 2x2 texel midpoints (linear average = `0.5`),
//!        proving hardware sRGB-to-linear decode + linear filtering + hardware linear-to-sRGB
//!        encoding lands near `188` (`0.735`), NOT naive non-sRGB `128` (`0.5`).
//!      - Bottom half (`y >= 32`) samples exact texel centers, proving clean `0` and `255`
//!        endpoint roundtrip.
//!    - Verifies all `4096/4096` pixels and strict zero-leak teardown.
//!
//! 2. **Placed-Heap Multi-Format `AliasingBarrier` Reuse
//!    (`entry910_placed_heap_multi_format_aliasing_reuse_dual_adapter`):**
//!    - Allocates a single 2 MiB device-local `ID3D12Heap` (`D3d12ExecHeapSpec`).
//!    - Places Resource A (`64x64` `R8G8B8A8_UNORM` RTV) at heap offset `0`, renders procedural
//!      pattern A, and reads it back to confirm A populated the shared memory.
//!    - Issues an explicit `D3d12ExecCommand::AliasingBarrier` (`RES_A -> RES_B`).
//!    - Places Resource B (`96x48` `R16G16B16A16_FLOAT` RTV, different dimensions and format) at
//!      heap offset `0`, clears it to an HDR border color, renders an interior HDR pattern
//!      containing both negative and `> 1.0` float values, and reads it back.
//!    - Verifies all `4096/4096` pixels of A and all `4608/4608` FP16 pixels of B are 100% clean
//!      with zero corruption from A, plus strict zero-leak teardown.
//!
//! 3. **Heterogeneous 3-MRT Single-Draw Pass (`R8G8B8A8_UNORM` Masked + `R32_FLOAT` +
//!    `R16G16_SNORM`) (`entry910_heterogeneous_3mrt_masked_f32_snorm_dual_adapter`):**
//!    - Binds 3 heterogeneous `64x64` render targets in one graphics pass:
//!      - `RT0`: `R8G8B8A8_UNORM` pre-cleared to `G=200, A=240` with PSO
//!        `write_mask = RED | BLUE` (`0x5`) while the PS attempts to write poison `G=10, A=0`.
//!      - `RT1`: `R32_FLOAT` receiving exact per-pixel signed float scalars outside `[0, 1]`.
//!      - `RT2`: `R16G16_SNORM` receiving signed negative and positive XY normal components in
//!        `[-1.0, +1.0]`.
//!    - Readback verifies all `4096` pixels across all 3 targets: `RT0` preserves exact `G=200`
//!      and `A=240` while updating `R` and `B`, `RT1` matches exact float within `1e-4`, and
//!      `RT2` preserves signed negative and positive values cleanly, plus zero-leak teardown.
//!
//! 4. **Geometry Shader `SV_ViewportArrayIndex` 4-Viewport + 4-Scissor Routing
//!    (`entry910_gs_viewport_array_4vp_4scissor_routing_dual_adapter`):**
//!    - Configures 4 quadrant viewports (`32x32` each) and 4 inset scissor rectangles (`24x24`
//!      each, leaving a 4px clipped border on all 4 sides of each quadrant).
//!    - Runs a single draw call with a `gs_5_0` geometry shader emitting 4 distinct colored
//!      triangles routed via `SV_ViewportArrayIndex` (`0..3`).
//!    - Readback verifies all `4096/4096` pixels: all `2304` interior pixels (`576` per
//!      quadrant) match their exact quadrant colors and all `1792` scissor-clipped border
//!      pixels preserve the exact background clear color, plus zero-leak teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec,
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

const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
const DXGI_FORMAT_R16G16_SNORM: u32 = 37;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_RED: u8 = 0x1;
const D3D12_COLOR_WRITE_ENABLE_BLUE: u8 = 0x4;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_STENCIL_OP_KEEP: u32 = 1;

const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    geometry_shader: bool,
    multi_viewport: bool,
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
    let dir = std::env::temp_dir().join(format!("al_entry910_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry910 skip] {label}: no Vulkan adapter ({e:?})");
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
        multi_viewport: vk_dev.supports_multi_viewport(),
    };
    eprintln!(
        "[entry910] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} gs={} multi_vp={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.geometry_shader, caps.multi_viewport,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry910 skip] {label}: executor init failed ({e:?})");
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
    placed_heap: Option<(u64, u64)>,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: size_bytes.max(256),
            is_upload,
            is_readback,
        },
        placed_heap,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    mip_levels: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
    placed_heap: Option<(u64, u64)>,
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
        placed_heap,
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

fn read_rgba16f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 4] {
    let off = (y * pitch + x * 8) as usize;
    [
        f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 4], bytes[off + 5]])),
        f16_to_f32(u16::from_le_bytes([bytes[off + 6], bytes[off + 7]])),
    ]
}

fn read_r32f(bytes: &[u8], pitch: u32, x: u32, y: u32) -> f32 {
    let off = (y * pitch + x * 4) as usize;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_rg16_snorm_raw(bytes: &[u8], pitch: u32, x: u32, y: u32) -> [i16; 2] {
    let off = (y * pitch + x * 4) as usize;
    [
        i16::from_le_bytes([bytes[off], bytes[off + 1]]),
        i16::from_le_bytes([bytes[off + 2], bytes[off + 3]]),
    ]
}

fn snorm16_to_f32(v: i16) -> f32 {
    (f32::from(v) / 32767.0).clamp(-1.0, 1.0)
}

fn cleanup_and_check_leaks(
    exec: &mut D3d12VkExecutor,
    resource_ids: &[u64],
    heap_ids: &[u64],
    label: &str,
) {
    for &id in resource_ids {
        exec.destroy_resource(id);
    }
    for &hid in heap_ids {
        exec.destroy_heap(hid);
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
        "[entry910 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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
// Test 1: Hardware sRGB Linear/Gamma Roundtrip Pipeline
// ============================================================================

const SRGB_SAMPLE_PS_HLSL: &str = r#"
Texture2D<float4> gChecker : register(t0);
SamplerState gLinearSamp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    float2 px = floor(inp.pos.xy);
    // Top half (y < 32): sample exact 2x2 texel boundary so linear filter averages
    // 2 black (0.0) + 2 white (1.0) texels into exact 0.5 linear.
    // Bottom half (y >= 32): sample exact texel centers for 0/255 endpoint roundtrip.
    float2 uv = (px.y < 32.0)
        ? ((px + float2(1.0, 1.0)) / 64.0)
        : ((px + float2(0.5, 0.5)) / 64.0);
    return gChecker.SampleLevel(gLinearSamp, uv, 0.0);
}
"#;

#[test]
fn entry910_srgb_hw_linear_gamma_roundtrip_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "srgb_hw_linear_gamma_roundtrip";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const IMG_BYTES: usize = (PITCH * H) as usize;

    // Build 64x64 1x1 alternating black (0) / white (255) checkerboard.
    let mut checker_upload = vec![0u8; IMG_BYTES];
    for y in 0..H {
        for x in 0..W {
            let off = (y * PITCH + x * 4) as usize;
            let v = if ((x + y) & 1) == 0 { 0u8 } else { 255u8 };
            checker_upload[off] = v;
            checker_upload[off + 1] = v;
            checker_upload[off + 2] = v;
            checker_upload[off + 3] = 255;
        }
    }

    const BUF_UPLOAD: u64 = 910_1001;
    const TEX_CHECKER: u64 = 910_1002;
    const TEX_RTV_SRGB: u64 = 910_1003;
    const BUF_RB: u64 = 910_1004;
    const PSO_SRGB: u64 = 910_1101;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry910_t1_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry910_t1_ps.hlsl",
        SRGB_SAMPLE_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_tex = find_binding(&ps_b, &[1], 0);
    let b_samp = find_binding(&ps_b, &[3], 0);

    let resources = [
        make_buffer_spec(BUF_UPLOAD, IMG_BYTES as u64, true, false, None),
        make_tex2d_spec(
            TEX_CHECKER,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            false,
            false,
            None,
        ),
        make_tex2d_spec(
            TEX_RTV_SRGB,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            false,
            true,
            None,
        ),
        make_buffer_spec(BUF_RB, IMG_BYTES as u64, false, true, None),
    ];

    let gfx_psos = [base_gfx_pso(
        PSO_SRGB,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        0,
    )];

    let cmds = vec![
        barrier_cmd(
            TEX_CHECKER,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_CHECKER,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_UPLOAD,
            src_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            depth: 1,
        },
        barrier_cmd(
            TEX_CHECKER,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RTV_SRGB,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RTV_SRGB, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_SRGB,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_tex.spirv_binding,
                    kind: b_tex.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(TEX_CHECKER, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_samp.spirv_binding,
                    kind: b_samp.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                        address_u: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        address_v: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        address_w: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: 0,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 0.0,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_RTV_SRGB,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_RTV_SRGB,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[(BUF_UPLOAD, checker_upload.as_slice())],
            &[(BUF_RB, IMG_BYTES)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute sRGB roundtrip batch");

    let rb = find_rb(&outcome.readback_buffers, BUF_RB);
    // Exact IEC 61966-2-1 linear-to-sRGB(0.5) = 1.055 * 0.5^(1/2.4) - 0.055 = 0.735357 -> 187.52 (~188).
    let expected_srgb_mid: u8 = 188;
    let mut min_mid = 255u8;
    let mut max_mid = 0u8;
    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(rb, PITCH, x, y);
            if y < 32 {
                for (ch, &val) in got.iter().enumerate().take(3) {
                    min_mid = min_mid.min(val);
                    max_mid = max_mid.max(val);
                    assert!(
                        val.abs_diff(expected_srgb_mid) <= 2,
                        "sRGB midpoint mismatch at ({x},{y}) ch={ch} on `{}`: got={val} expected=~{expected_srgb_mid} (naive linear would be 128)",
                        caps.device_name,
                    );
                    assert!(
                        val.abs_diff(128) >= 50,
                        "sRGB midpoint too close to naive 128 at ({x},{y}) ch={ch}: got={val}",
                    );
                }
                assert_eq!(got[3], 255, "sRGB alpha must remain 255 at ({x},{y})");
            } else {
                let exp_v = if ((x + y) & 1) == 0 { 0u8 } else { 255u8 };
                let exp = [exp_v, exp_v, exp_v, 255];
                assert_eq!(
                    got, exp,
                    "sRGB endpoint checkerboard mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?}",
                    caps.device_name,
                );
            }
        }
    }

    eprintln!(
        "[entry910 PASS] {label} on `{}`: pixels=4096/4096 midpoint_srgb_range=[{min_mid}..={max_mid}] (expected ~188, naive=128)",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[BUF_UPLOAD, TEX_CHECKER, TEX_RTV_SRGB, BUF_RB],
        &[],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Placed-Heap Multi-Format AliasingBarrier Reuse
// ============================================================================

const ALIAS_PATTERN_A_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    uint x = (uint)inp.pos.x;
    uint y = (uint)inp.pos.y;
    uint chk = ((x >> 2) ^ (y >> 2)) & 1u;
    float r = float((x * 3u + 17u) & 255u) / 255.0;
    float g = float((y * 3u + 41u) & 255u) / 255.0;
    float b = (chk != 0u) ? (230.0 / 255.0) : (35.0 / 255.0);
    return float4(r, g, b, 1.0);
}
"#;

const ALIAS_PATTERN_B_HDR_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn inp) : SV_Target0 {
    uint x = (uint)inp.pos.x;
    uint y = (uint)inp.pos.y;
    // Distinct HDR FP16 values including negative and > 1.0 magnitudes.
    float r = -1.25 + float(x) * 0.0625;
    float g =  3.50 - float(y) * 0.0625;
    float b = (((x + y) & 1u) != 0u) ? 2.25 : -0.75;
    return float4(r, g, b, 1.5);
}
"#;

#[test]
fn entry910_placed_heap_multi_format_aliasing_reuse_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "placed_heap_multi_format_aliasing_reuse";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const WA: u32 = 64;
    const HA: u32 = 64;
    const PITCH_A: u32 = aligned_pitch(WA * 4);
    const RB_A_BYTES: usize = (PITCH_A * HA) as usize;

    const WB: u32 = 96;
    const HB: u32 = 48;
    const PITCH_B: u32 = aligned_pitch(WB * 8);
    const RB_B_BYTES: usize = (PITCH_B * HB) as usize;

    const HEAP_ALIAS: u64 = 910_2001;
    const RES_A: u64 = 910_2011;
    const RES_B: u64 = 910_2012;
    const BUF_RB_A: u64 = 910_2013;
    const BUF_RB_B: u64 = 910_2014;

    const PSO_A: u64 = 910_2101;
    const PSO_B: u64 = 910_2102;

    exec.create_heap(D3d12ExecHeapSpec {
        id: HEAP_ALIAS,
        size_bytes: 2 * 1024 * 1024, // 2 MiB placed heap
        host_visible: false,
    })
    .expect("create 2 MiB placed heap");

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry910_t2_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_a_spv, ps_a_b) = compile_hlsl_stage(
        "entry910_t2_ps_a.hlsl",
        ALIAS_PATTERN_A_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (ps_b_spv, ps_b_b) = compile_hlsl_stage(
        "entry910_t2_ps_b.hlsl",
        ALIAS_PATTERN_B_HDR_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let resources = [
        make_tex2d_spec(
            RES_A,
            WA,
            HA,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            Some((HEAP_ALIAS, 0)),
        ),
        make_tex2d_spec(
            RES_B,
            WB,
            HB,
            1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
            Some((HEAP_ALIAS, 0)),
        ),
        make_buffer_spec(BUF_RB_A, RB_A_BYTES as u64, false, true, None),
        make_buffer_spec(BUF_RB_B, RB_B_BYTES as u64, false, true, None),
    ];

    let gfx_psos = [
        base_gfx_pso(
            PSO_A,
            vs_spv.clone(),
            Some(ps_a_spv),
            merge_bindings(&[&vs_b, &ps_a_b]),
            Vec::new(),
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        ),
        base_gfx_pso(
            PSO_B,
            vs_spv,
            Some(ps_b_spv),
            merge_bindings(&[&vs_b, &ps_b_b]),
            Vec::new(),
            Vec::new(),
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            0,
        ),
    ];

    let clear_b = [0.25f32, 0.5, 1.5, 1.0];

    let cmds = vec![
        // Phase 1: Render Pattern A into placed RES_A (64x64 R8G8B8A8_UNORM) at offset 0.
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_A,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_A, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, WA as f32, HA as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, WA as i32, HA as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_A,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_A,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_A,
            dst_offset: 0,
            row_pitch: PITCH_A,
            width: WA,
            height: HA,
            src_tex_id: RES_A,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase 2: Explicit D3D12_RESOURCE_BARRIER_TYPE_ALIASING from RES_A to RES_B.
        D3d12ExecCommand::AliasingBarrier {
            before_id: RES_A,
            after_id: RES_B,
        },
        // Phase 3: Clear RES_B (96x48 R16G16B16A16_FLOAT at offset 0) and render Pattern B
        // inside an inset scissor [8..88) x [6..42) so both cleared border and rendered HDR
        // interior are verified.
        D3d12ExecCommand::ClearRtv {
            resource_id: RES_B,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_b,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RES_B, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, WB as f32, HB as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[8, 6, 88, 42]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_B,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RES_B,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_B,
            dst_offset: 0,
            row_pitch: PITCH_B,
            width: WB,
            height: HB,
            src_tex_id: RES_B,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[],
            &[(BUF_RB_A, RB_A_BYTES), (BUF_RB_B, RB_B_BYTES)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute placed-heap multi-format aliasing batch");

    let rb_a = find_rb(&outcome.readback_buffers, BUF_RB_A);
    for y in 0..HA {
        for x in 0..WA {
            let chk = ((x >> 2) ^ (y >> 2)) & 1;
            let exp = [
                ((x * 3 + 17) & 255) as u8,
                ((y * 3 + 41) & 255) as u8,
                if chk != 0 { 230 } else { 35 },
                255,
            ];
            let got = read_rgba8(rb_a, PITCH_A, x, y);
            assert!(
                max_rgba_diff(got, exp) <= 1,
                "RES_A pattern mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?}",
                caps.device_name,
            );
        }
    }

    let rb_b = find_rb(&outcome.readback_buffers, BUF_RB_B);
    let mut border_pixels = 0u32;
    let mut interior_pixels = 0u32;
    for y in 0..HB {
        for x in 0..WB {
            let got = read_rgba16f(rb_b, PITCH_B, x, y);
            let in_interior = (8..88).contains(&x) && (6..42).contains(&y);
            let exp = if in_interior {
                interior_pixels += 1;
                [
                    -1.25 + (x as f32) * 0.0625,
                    3.50 - (y as f32) * 0.0625,
                    if ((x + y) & 1) != 0 { 2.25 } else { -0.75 },
                    1.5,
                ]
            } else {
                border_pixels += 1;
                clear_b
            };
            for ch in 0..4 {
                assert!(
                    (got[ch] - exp[ch]).abs() <= 1e-2,
                    "RES_B FP16 mismatch at ({x},{y}) ch={ch} interior={in_interior} on `{}`: got={} exp={}",
                    caps.device_name,
                    got[ch],
                    exp[ch],
                );
            }
        }
    }
    assert_eq!(interior_pixels, 80 * 36);
    assert_eq!(border_pixels, WB * HB - 80 * 36);

    eprintln!(
        "[entry910 PASS] {label} on `{}`: RES_A=4096/4096 RES_B=4608/4608 (interior={interior_pixels} border={border_pixels})",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[RES_A, RES_B, BUF_RB_A, BUF_RB_B],
        &[HEAP_ALIAS],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Heterogeneous 3-MRT Single-Draw Pass
//         (R8G8B8A8_UNORM Masked + R32_FLOAT + R16G16_SNORM)
// ============================================================================

const HETERO_3MRT_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
};

struct PsOut {
    float4 rt0 : SV_Target0;
    float  rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

PsOut main(PsIn inp) {
    uint x = (uint)inp.pos.x;
    uint y = (uint)inp.pos.y;

    PsOut o;
    // RT0 has write_mask = RED | BLUE only; poison G=10/255 and A=0.0 must be masked out.
    o.rt0 = float4(float(x * 4u) / 255.0, 10.0 / 255.0, float(y * 4u) / 255.0, 0.0);
    // RT1: exact R32_FLOAT scalar spanning negative and positive values outside [0, 1].
    o.rt1 = float(x) * 1.25 - float(y) * 0.5 + 13.375;
    // RT2: R16G16_SNORM signed normal XY in [-1.0, +1.0].
    float nx = (float(x) / 63.0) * 2.0 - 1.0;
    float ny = 1.0 - (float(y) / 63.0) * 2.0;
    o.rt2 = float2(nx, ny);
    return o;
}
"#;

#[test]
fn entry910_heterogeneous_3mrt_masked_f32_snorm_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "heterogeneous_3mrt_masked_f32_snorm";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    const TEX_RT0: u64 = 910_3001;
    const TEX_RT1: u64 = 910_3002;
    const TEX_RT2: u64 = 910_3003;
    const BUF_RB0: u64 = 910_3011;
    const BUF_RB1: u64 = 910_3012;
    const BUF_RB2: u64 = 910_3013;
    const PSO_MRT: u64 = 910_3101;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry910_t3_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry910_t3_ps.hlsl",
        HETERO_3MRT_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let resources = [
        make_tex2d_spec(
            TEX_RT0,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            None,
        ),
        make_tex2d_spec(TEX_RT1, W, H, 1, DXGI_FORMAT_R32_FLOAT, false, true, None),
        make_tex2d_spec(
            TEX_RT2,
            W,
            H,
            1,
            DXGI_FORMAT_R16G16_SNORM,
            false,
            true,
            None,
        ),
        make_buffer_spec(BUF_RB0, RB_BYTES as u64, false, true, None),
        make_buffer_spec(BUF_RB1, RB_BYTES as u64, false, true, None),
        make_buffer_spec(BUF_RB2, RB_BYTES as u64, false, true, None),
    ];

    let mut pso_mrt = base_gfx_pso(
        PSO_MRT,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_mrt.num_rts = 3;
    pso_mrt.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    pso_mrt.rtv_formats[1] = DXGI_FORMAT_R32_FLOAT;
    pso_mrt.rtv_formats[2] = DXGI_FORMAT_R16G16_SNORM;
    pso_mrt.write_mask[0] = D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_BLUE;
    pso_mrt.write_mask[1] = D3D12_COLOR_WRITE_ENABLE_ALL;
    pso_mrt.write_mask[2] = D3D12_COLOR_WRITE_ENABLE_ALL;
    let gfx_psos = [pso_mrt];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RT0,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [10.0 / 255.0, 200.0 / 255.0, 20.0 / 255.0, 240.0 / 255.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RT1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [-999.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_RT2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![
                D3d12ExecRenderTarget::mip(TEX_RT0, 0),
                D3d12ExecRenderTarget::mip(TEX_RT1, 0),
                D3d12ExecRenderTarget::mip(TEX_RT2, 0),
            ],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_MRT,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_RT0,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_RT1,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_RT2,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB0,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_RT0,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB1,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_RT1,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB2,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_RT2,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (BUF_RB0, RB_BYTES),
                (BUF_RB1, RB_BYTES),
                (BUF_RB2, RB_BYTES),
            ],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute heterogeneous 3-MRT batch");

    let rb0 = find_rb(&outcome.readback_buffers, BUF_RB0);
    let rb1 = find_rb(&outcome.readback_buffers, BUF_RB1);
    let rb2 = find_rb(&outcome.readback_buffers, BUF_RB2);

    let mut max_f32_err = 0.0f32;
    let mut max_snorm_err = 0.0f32;
    let mut min_snorm_x = i16::MAX;
    let mut max_snorm_x = i16::MIN;
    let mut min_snorm_y = i16::MAX;
    let mut max_snorm_y = i16::MIN;

    for y in 0..H {
        for x in 0..W {
            // RT0: R8G8B8A8_UNORM with RED | BLUE write mask; G=200 and A=240 must be preserved.
            let got0 = read_rgba8(rb0, PITCH, x, y);
            let exp_r = (x * 4) as u8;
            let exp_b = (y * 4) as u8;
            assert!(
                got0[0].abs_diff(exp_r) <= 1,
                "RT0 R mismatch at ({x},{y}) on `{}`: got={} exp={exp_r}",
                caps.device_name,
                got0[0],
            );
            assert_eq!(
                got0[1], 200,
                "RT0 G write-mask violation at ({x},{y}) on `{}`: got={} expected preserved 200",
                caps.device_name, got0[1],
            );
            assert!(
                got0[2].abs_diff(exp_b) <= 1,
                "RT0 B mismatch at ({x},{y}) on `{}`: got={} exp={exp_b}",
                caps.device_name,
                got0[2],
            );
            assert_eq!(
                got0[3], 240,
                "RT0 A write-mask violation at ({x},{y}) on `{}`: got={} expected preserved 240",
                caps.device_name, got0[3],
            );

            // RT1: R32_FLOAT exact scalar within 1e-4.
            let got1 = read_r32f(rb1, PITCH, x, y);
            let exp1 = (x as f32) * 1.25 - (y as f32) * 0.5 + 13.375;
            let err1 = (got1 - exp1).abs();
            max_f32_err = max_f32_err.max(err1);
            assert!(
                err1 <= 1e-4,
                "RT1 R32_FLOAT mismatch at ({x},{y}) on `{}`: got={got1} exp={exp1} err={err1}",
                caps.device_name,
            );

            // RT2: R16G16_SNORM signed normal XY in [-1.0, +1.0].
            let raw2 = read_rg16_snorm_raw(rb2, PITCH, x, y);
            min_snorm_x = min_snorm_x.min(raw2[0]);
            max_snorm_x = max_snorm_x.max(raw2[0]);
            min_snorm_y = min_snorm_y.min(raw2[1]);
            max_snorm_y = max_snorm_y.max(raw2[1]);
            let got2_x = snorm16_to_f32(raw2[0]);
            let got2_y = snorm16_to_f32(raw2[1]);
            let exp2_x = (x as f32 / 63.0) * 2.0 - 1.0;
            let exp2_y = 1.0 - (y as f32 / 63.0) * 2.0;
            let err2 = (got2_x - exp2_x).abs().max((got2_y - exp2_y).abs());
            max_snorm_err = max_snorm_err.max(err2);
            assert!(
                err2 <= 1e-3,
                "RT2 R16G16_SNORM mismatch at ({x},{y}) on `{}`: raw={raw2:?} got=({got2_x},{got2_y}) exp=({exp2_x},{exp2_y})",
                caps.device_name,
            );
        }
    }

    assert!(
        min_snorm_x < -32000 && max_snorm_x > 32000,
        "RT2 SNORM X must span full signed range: min={min_snorm_x} max={max_snorm_x}"
    );
    assert!(
        min_snorm_y < -32000 && max_snorm_y > 32000,
        "RT2 SNORM Y must span full signed range: min={min_snorm_y} max={max_snorm_y}"
    );

    eprintln!(
        "[entry910 PASS] {label} on `{}`: 3-MRT 4096/4096 RT0(G=200,A=240 preserved) RT1(max_err={max_f32_err:.2e}) RT2(snorm_x=[{min_snorm_x}..{max_snorm_x}] snorm_y=[{min_snorm_y}..{max_snorm_y}] max_err={max_snorm_err:.2e})",
        caps.device_name,
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[TEX_RT0, TEX_RT1, TEX_RT2, BUF_RB0, BUF_RB1, BUF_RB2],
        &[],
        label,
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Geometry Shader SV_ViewportArrayIndex 4-Viewport / 4-Scissor Routing
// ============================================================================

const GS_VP_VS_HLSL: &str = r#"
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

const GS_VP_GS_HLSL: &str = r#"
struct GsIn {
    float4 pos : SV_Position;
};

struct GsOut {
    float4 pos    : SV_Position;
    float4 col    : TEXCOORD0;
    uint   vp_idx : SV_ViewportArrayIndex;
};

[maxvertexcount(12)]
void main(triangle GsIn inp[3], inout TriangleStream<GsOut> stream) {
    float4 colors[4] = {
        float4(235.0 / 255.0,  60.0 / 255.0,  55.0 / 255.0, 1.0),
        float4( 45.0 / 255.0, 210.0 / 255.0,  85.0 / 255.0, 1.0),
        float4( 55.0 / 255.0, 115.0 / 255.0, 240.0 / 255.0, 1.0),
        float4(245.0 / 255.0, 195.0 / 255.0,  40.0 / 255.0, 1.0),
    };
    for (uint vp = 0u; vp < 4u; vp = vp + 1u) {
        GsOut o;
        o.col = colors[vp];
        o.vp_idx = vp;
        for (uint i = 0u; i < 3u; i = i + 1u) {
            o.pos = inp[i].pos;
            stream.Append(o);
        }
        stream.RestartStrip();
    }
}
"#;

const GS_VP_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target0 {
    return inp.col;
}
"#;

#[test]
fn entry910_gs_viewport_array_4vp_4scissor_routing_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "gs_viewport_array_4vp_4scissor_routing";
    let Some((mut exec, caps, cache_dir)) = open_executor(label) else {
        return;
    };

    if !caps.geometry_shader || !caps.multi_viewport {
        eprintln!(
            "[entry910 skip] {label}: gs={} multi_vp={} on `{}`",
            caps.geometry_shader, caps.multi_viewport, caps.device_name,
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    const TEX_RT: u64 = 910_4001;
    const BUF_RB: u64 = 910_4002;
    const PSO_GSVP: u64 = 910_4101;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry910_t4_vs.hlsl",
        GS_VP_VS_HLSL,
        "main",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (gs_spv, gs_b) = compile_hlsl_stage(
        "entry910_t4_gs.hlsl",
        GS_VP_GS_HLSL,
        "main",
        "gs_5_0",
        ShaderStage::Geometry,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry910_t4_ps.hlsl",
        GS_VP_PS_HLSL,
        "main",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let resources = [
        make_tex2d_spec(
            TEX_RT,
            W,
            H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            None,
        ),
        make_buffer_spec(BUF_RB, RB_BYTES as u64, false, true, None),
    ];

    let mut pso_gsvp = base_gfx_pso(
        PSO_GSVP,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &gs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_gsvp.gs_spirv = Some(gs_spv);
    let gfx_psos = [pso_gsvp];

    // 4 quadrant viewports (each 32x32) with 4px inset scissor borders on every side.
    let viewports = vec![
        [0.0, 0.0, 32.0, 32.0, 0.0, 1.0],
        [32.0, 0.0, 32.0, 32.0, 0.0, 1.0],
        [0.0, 32.0, 32.0, 32.0, 0.0, 1.0],
        [32.0, 32.0, 32.0, 32.0, 0.0, 1.0],
    ];
    let scissors = vec![
        [4, 4, 28, 28],
        [36, 4, 60, 28],
        [4, 36, 28, 60],
        [36, 36, 60, 60],
    ];

    let bg_u8 = [16u8, 20, 28, 255];
    let bg_f = [
        f32::from(bg_u8[0]) / 255.0,
        f32::from(bg_u8[1]) / 255.0,
        f32::from(bg_u8[2]) / 255.0,
        1.0,
    ];
    let vp_colors: [[u8; 4]; 4] = [
        [235, 60, 55, 255],
        [45, 210, 85, 255],
        [55, 115, 240, 255],
        [245, 195, 40, 255],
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
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(viewports),
        D3d12ExecCommand::SetScissors(scissors),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GSVP,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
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
            &[],
            &[(BUF_RB, RB_BYTES)],
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute GS SV_ViewportArrayIndex 4-viewport/4-scissor batch");

    let rb = find_rb(&outcome.readback_buffers, BUF_RB);
    let expected_rects: [(u32, u32, u32, u32); 4] = [
        (4, 4, 28, 28),
        (36, 4, 60, 28),
        (4, 36, 28, 60),
        (36, 36, 60, 60),
    ];

    let mut counts = [0u32; 5]; // [q0, q1, q2, q3, border_bg]
    for y in 0..H {
        for x in 0..W {
            let mut exp = bg_u8;
            let mut bucket = 4usize;
            for (i, &(x0, y0, x1, y1)) in expected_rects.iter().enumerate() {
                if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
                    exp = vp_colors[i];
                    bucket = i;
                    break;
                }
            }
            counts[bucket] += 1;
            let got = read_rgba8(rb, PITCH, x, y);
            assert!(
                max_rgba_diff(got, exp) <= 1,
                "GS multi-vp/scissor pixel mismatch at ({x},{y}) on `{}`: got={got:?} exp={exp:?}",
                caps.device_name,
            );
        }
    }

    assert_eq!(counts[0], 576, "quadrant 0 interior pixel count");
    assert_eq!(counts[1], 576, "quadrant 1 interior pixel count");
    assert_eq!(counts[2], 576, "quadrant 2 interior pixel count");
    assert_eq!(counts[3], 576, "quadrant 3 interior pixel count");
    assert_eq!(counts[4], 1792, "clipped border pixel count");

    eprintln!(
        "[entry910 PASS] {label} on `{}`: pixels=4096/4096 (vp0={} vp1={} vp2={} vp3={} border_bg={})",
        caps.device_name, counts[0], counts[1], counts[2], counts[3], counts[4],
    );

    cleanup_and_check_leaks(&mut exec, &[TEX_RT, BUF_RB], &[], label);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
