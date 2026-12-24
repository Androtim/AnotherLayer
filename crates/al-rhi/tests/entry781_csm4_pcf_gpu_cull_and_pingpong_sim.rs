//! Entry #781: Dual-adapter AAA Shadow/Culling/Simulation GPU verification
//! (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **4-Cascade Shadow Map (`Texture2DArray` `D32_FLOAT` Depth-Only Passes) + Hardware
//!    `SampleCmpLevelZero` 3x3 PCF Receiver Pass:**
//!    - Creates a `32x32x4` `R32_TYPELESS` (`D32_FLOAT` DSV / `R32_FLOAT` SRV) 4-slice
//!      `Texture2DArray` shadow atlas, clears all 4 slices to `1.0`, and renders 4 distinct
//!      depth-only occluder passes (slices `0..4`) with constant + slope-scaled depth bias.
//!    - Transitions `DEPTH_WRITE -> PIXEL_SHADER_RESOURCE` and runs a `64x64` receiver pass
//!      divided into 4 horizontal cascade bands (`y in [0..16), [16..32), [32..48), [48..64)`),
//!      sampling all 4 slices via `Texture2DArray<float>::SampleCmpLevelZero` with a hardware
//!      `LESS_EQUAL` linear comparison sampler in a 3x3 PCF kernel.
//!    - Verifies exact deep-shadow (`R=0`), full-light (`R=255`), strictly intermediate penumbra
//!      (`0 < R < 255`) around every cascade's distinct shadow boundary, and exact cascade slice
//!      isolation on both RTX 4060 Ti and Lavapipe.
//!
//! 2. **GPU-Driven Frustum Culling + Atomic Stream Compaction -> `ExecuteIndirect`
//!    `DrawIndexedIndirect` with `CountBuffer`:**
//!    - Uploads 64 object bounding spheres (24 scattered inside the 6-plane frustum, 40 outside
//!      across all 6 frustum planes) and 64 tile quads covering an `8x8` grid (`64x64` RT).
//!    - Runs a compute frustum culler (`cs_5_0`) that tests all 6 frustum planes and compacts
//!      visible `DrawIndexedInstanced` records via `InterlockedAdd` into a device-local indirect
//!      argument buffer and device-local GPU count buffer.
//!    - Executes `DrawIndexedIndirect` with `count_buf_id = Some(COUNT_BUF)` (`max_count = 64`),
//!      proving exact GPU visible count (`24 / 64`) and bit-exact pixel coverage (`4096 / 4096`)
//!      of only the 24 visible tiles while all 40 culled tiles remain exact background.
//!
//! 3. **10-Step Double-Buffered Compute Particle Advection Ping-Pong + `R32_UINT` Atomic Density
//!    Splatting + Graphics Visualization:**
//!    - Runs 10 sequential deterministic compute advection steps alternating `Buffer A <-> Buffer B`
//!      for 256 particles on a toroidal `32x32` grid with explicit UAV barriers between every step.
//!    - Clears a `32x32` `R32_UINT` storage texture, splats final particle positions via
//!      `InterlockedAdd` on `RWTexture2D<uint>` with deliberate multi-particle cell contention,
//!      transitions `UNORDERED_ACCESS -> PIXEL_SHADER_RESOURCE`, and renders a false-color
//!      graphics visualization pass.
//!    - Verifies exact particle mass conservation (`sum == 256`), bit-exact `1024 / 1024` density
//!      grid texels against the CPU reference, bit-exact `1024 / 1024` visualization pixels, and
//!      zero leaked slabs/resources/descriptors on teardown across all 3 tests on both adapters.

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

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR: u32 = 0x95;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    draw_indirect_count: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry781")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry781_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry781 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        draw_indirect_count: vk_dev.supports_draw_indirect_count(),
    };
    eprintln!(
        "[entry781] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} indirect_count={}",
        caps.device_name, caps.vendor_id, caps.device_id, caps.draw_indirect_count,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry781 skip] {label}: executor init failed ({e:?})");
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

fn make_tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth,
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
    is_depth: bool,
    is_rtv: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3, // D3D12_RESOURCE_DIMENSION_TEXTURE2D
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth,
            is_rtv,
        },
        placed_heap: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_formats: [u32; 8],
    num_rts: u32,
    dsv_format: u32,
    depth_enable: bool,
    depth_write: bool,
    depth_bias: i32,
    slope_scaled_depth_bias: f32,
) -> D3d12ExecGraphicsPsoSpec {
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
        depth_bias,
        slope_scaled_depth_bias,
        depth_enable,
        depth_write,
        depth_func: if depth_enable {
            D3D12_COMPARISON_FUNC_LESS_EQUAL
        } else {
            D3D12_COMPARISON_FUNC_ALWAYS
        },
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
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

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn push_f32s(dst: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_u32s(dst: &mut Vec<u8>, vals: &[u32]) {
    for &v in vals {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_i32s(dst: &mut Vec<u8>, vals: &[i32]) {
    for &v in vals {
        dst.extend_from_slice(&v.to_le_bytes());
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry781 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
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
}

// ============================================================================
// Test 1: 4-Cascade Shadow Map (Texture2DArray D32_FLOAT) + 3x3 Hardware PCF
// ============================================================================

#[test]
fn entry781_csm4_tex2d_array_pcf_3x3_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("csm4_pcf_3x3") else {
        return;
    };

    const DEPTH_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
};
float4 VSMain(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

    const RECEIVER_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut VSMain(uint vid : SV_VertexID) {
    VsOut o;
    float2 p = (vid == 0) ? float2(-1.0, -1.0)
             : (vid == 1) ? float2(-1.0,  3.0)
                          : float2( 3.0, -1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}
"#;

    const RECEIVER_PS: &str = r#"
Texture2DArray<float> gShadowAtlas : register(t0);
SamplerComparisonState gShadowCmp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 PSMain(PsIn input) : SV_Target0 {
    float cascade = floor(clamp(input.uv.y * 4.0, 0.0, 3.0));
    float2 texel = float2(1.0 / 32.0, 1.0 / 32.0);
    float sum = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float2 uv = clamp(float2(input.uv.x, 0.5) + float2((float)dx, (float)dy) * texel, 0.0, 1.0);
            sum += gShadowAtlas.SampleCmpLevelZero(gShadowCmp, float3(uv, cascade), 0.5);
        }
    }
    float lit = sum / 9.0;
    float penumbra = (lit > 0.05 && lit < 0.95) ? 1.0 : 0.0;
    return float4(lit, cascade / 3.0, penumbra, 1.0);
}
"#;

    let (depth_vs_spv, depth_vs_b) = compile_hlsl_stage(
        "e781_csm_dvs",
        DEPTH_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (recv_vs_spv, recv_vs_b) = compile_hlsl_stage(
        "e781_csm_rvs",
        RECEIVER_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (recv_ps_spv, recv_ps_b) = compile_hlsl_stage(
        "e781_csm_rps",
        RECEIVER_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let recv_bindings = merge_bindings(&[&recv_vs_b, &recv_ps_b]);
    let t0_slot = find_binding(&recv_ps_b, &[1, 8], 0);
    let s0_slot = find_binding(&recv_ps_b, &[3], 0);

    // 4 cascade occluders at z = 0.25 with distinct horizontal NDC ranges:
    //   Cascade 0: u in [0.00, 0.25] -> NDC x in [-1.0, -0.5]
    //   Cascade 1: u in [0.00, 0.50] -> NDC x in [-1.0,  0.0]
    //   Cascade 2: u in [0.00, 0.75] -> NDC x in [-1.0,  0.5]
    //   Cascade 3: u in [0.25, 0.75] -> NDC x in [-0.5,  0.5] (center blocker, lit on both sides)
    let cascade_ranges: [(f32, f32); 4] = [(-1.0, -0.5), (-1.0, 0.0), (-1.0, 0.5), (-0.5, 0.5)];
    let mut vb_bytes = Vec::with_capacity(4 * 6 * 12);
    for (x0, x1) in cascade_ranges {
        let quad: [[f32; 3]; 6] = [
            [x0, -1.0, 0.25],
            [x1, -1.0, 0.25],
            [x1, 1.0, 0.25],
            [x0, -1.0, 0.25],
            [x1, 1.0, 0.25],
            [x0, 1.0, 0.25],
        ];
        for v in quad {
            push_f32s(&mut vb_bytes, &v);
        }
    }

    const SHADOW_SZ: u32 = 32;
    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    let rt_pitch = aligned_pitch(RT_W * 4);
    let rb_bytes = u64::from(rt_pitch) * u64::from(RT_H);

    const ID_VB: u64 = 781_101;
    const ID_SHADOW_ATLAS: u64 = 781_102;
    const ID_OUT_RT: u64 = 781_103;
    const ID_RB: u64 = 781_104;
    const PSO_DEPTH: u64 = 781_150;
    const PSO_RECEIVER: u64 = 781_151;

    let resources = vec![
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_tex2d_array_spec(
            ID_SHADOW_ATLAS,
            SHADOW_SZ,
            SHADOW_SZ,
            4,
            DXGI_FORMAT_R32_TYPELESS,
            true,
            false,
        ),
        make_tex2d_spec(
            ID_OUT_RT,
            RT_W,
            RT_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RB, rb_bytes, false, true),
    ];

    let pso_depth = make_gfx_pso(
        PSO_DEPTH,
        depth_vs_spv,
        None,
        depth_vs_b,
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        [0u32; 8],
        0,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
        2,   // constant depth bias
        1.0, // slope-scaled depth bias
    );

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso_receiver = make_gfx_pso(
        PSO_RECEIVER,
        recv_vs_spv,
        Some(recv_ps_spv),
        recv_bindings,
        Vec::new(),
        Vec::new(),
        rtv_formats,
        1,
        0,
        false,
        false,
        0,
        0.0,
    );

    let mut cmds = vec![
        barrier_cmd(ID_VB, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        barrier_cmd(ID_SHADOW_ATLAS, 0, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_SHADOW_ATLAS,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 4,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[
            0.0,
            0.0,
            SHADOW_SZ as f32,
            SHADOW_SZ as f32,
            0.0,
            1.0,
        ]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, SHADOW_SZ as i32, SHADOW_SZ as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 12)],
        },
    ];

    for slice in 0..4u32 {
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: ID_SHADOW_ATLAS,
                mip_slice: 0,
                first_array_slice: slice,
                array_size: 1,
            }),
        });
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: slice * 6,
            first_instance: 0,
        });
    }

    cmds.extend([
        barrier_cmd(
            ID_SHADOW_ATLAS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_OUT_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_OUT_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_RECEIVER,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: t0_slot.spirv_binding,
                    kind: t0_slot.kind,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: ID_SHADOW_ATLAS,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 4,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: s0_slot.spirv_binding,
                    kind: s0_slot.kind,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: D3D12_COMPARISON_FUNC_LESS_EQUAL,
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
            ID_OUT_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: ID_OUT_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_VB, vb_bytes.as_slice())],
            &[(ID_RB, rb_bytes as usize)],
            &[pso_depth, pso_receiver],
            &[],
            &cmds,
            None,
        )
        .expect("entry781 csm4_pcf_3x3 execute_batch");
    assert_eq!(batch.draw_calls, 5, "expected 4 shadow draws + 1 receiver");

    let img = find_rb(&batch.readback_buffers, ID_RB);

    // Verify all 4 cascade bands (rows y = 8, 24, 40, 56):
    //   Cascade 0 (y=8):  shadow [0..16), edge at x=16, lit [16..64)
    //   Cascade 1 (y=24): shadow [0..32), edge at x=32, lit [32..64)
    //   Cascade 2 (y=40): shadow [0..48), edge at x=48, lit [48..64)
    //   Cascade 3 (y=56): lit [0..16), edge at x=16, shadow [16..48), edge at x=48, lit [48..64)
    let expected_g = [0u8, 85u8, 170u8, 255u8];

    let check_band = |cascade: usize,
                      y: u32,
                      shadow_xs: &[u32],
                      lit_xs: &[u32],
                      edge_xs: &[u32]|
     -> (u8, u8, Vec<u8>) {
        let mut s_val = 0u8;
        for &x in shadow_xs {
            let px = read_rgba8(img, rt_pitch, x, y);
            assert_eq!(
                px[0], 0,
                "cascade {cascade} shadowed ({x},{y}) expected R=0, got {px:?} on {}",
                caps.device_name
            );
            assert!(
                px[1].abs_diff(expected_g[cascade]) <= 1,
                "cascade {cascade} tag G mismatch at ({x},{y}): {px:?}"
            );
            assert_eq!(
                px[2], 0,
                "cascade {cascade} deep shadow must not be penumbra"
            );
            s_val = px[0];
        }
        let mut l_val = 0u8;
        for &x in lit_xs {
            let px = read_rgba8(img, rt_pitch, x, y);
            assert_eq!(
                px[0], 255,
                "cascade {cascade} lit ({x},{y}) expected R=255, got {px:?} on {}",
                caps.device_name
            );
            assert!(
                px[1].abs_diff(expected_g[cascade]) <= 1,
                "cascade {cascade} tag G mismatch at ({x},{y}): {px:?}"
            );
            assert_eq!(px[2], 0, "cascade {cascade} full lit must not be penumbra");
            l_val = px[0];
        }
        let mut pen_vals = Vec::new();
        for &ex in edge_xs {
            let mut found_penumbra = false;
            for dx in -2i32..=2i32 {
                let x = (ex as i32 + dx) as u32;
                let px = read_rgba8(img, rt_pitch, x, y);
                if px[0] > 10 && px[0] < 245 && px[2] == 255 {
                    found_penumbra = true;
                    pen_vals.push(px[0]);
                }
            }
            assert!(
                found_penumbra,
                "cascade {cascade} edge x={ex} y={y} missing 3x3 PCF penumbra on {}",
                caps.device_name
            );
        }
        (s_val, l_val, pen_vals)
    };

    let (c0_s, c0_l, c0_p) = check_band(0, 8, &[2, 6, 10], &[24, 36, 56], &[16]);
    let (c1_s, c1_l, c1_p) = check_band(1, 24, &[4, 16, 24], &[40, 50, 60], &[32]);
    let (c2_s, c2_l, c2_p) = check_band(2, 40, &[4, 24, 40], &[54, 58, 62], &[48]);
    let (c3_s, c3_l, c3_p) = check_band(3, 56, &[22, 32, 42], &[4, 8, 56, 60], &[16, 48]);

    eprintln!(
        "[entry781 PASS] csm4_pcf_3x3 on `{}`: c0=(s={c0_s},l={c0_l},pen={c0_p:?}) c1=(s={c1_s},l={c1_l},pen={c1_p:?}) c2=(s={c2_s},l={c2_l},pen={c2_p:?}) c3=(s={c3_s},l={c3_l},pen={c3_p:?})",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_VB, ID_SHADOW_ATLAS, ID_OUT_RT, ID_RB],
        "csm4_pcf_3x3",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: GPU Frustum Culling + Atomic Stream Compaction -> DrawIndexedIndirect
// ============================================================================

#[test]
fn entry781_gpu_frustum_cull_compact_indirect_count_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("gpu_frustum_cull_compact") else {
        return;
    };
    if !caps.draw_indirect_count {
        eprintln!(
            "[entry781 skip] gpu_frustum_cull_compact: adapter `{}` lacks drawIndirectCount",
            caps.device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const CULL_CS: &str = r#"
cbuffer FrustumCB : register(b0) {
    float4 gPlanes[6];
    uint gObjectCount;
    uint gPad0;
    uint gPad1;
    uint gPad2;
};

struct ObjectInfo {
    float4 sphere;
    uint tile_index;
    uint pad0;
    uint pad1;
    uint pad2;
};

StructuredBuffer<ObjectInfo> gObjects : register(t0);
RWStructuredBuffer<uint> gIndirectArgs : register(u0);
RWStructuredBuffer<uint> gDrawCount : register(u1);

[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= gObjectCount) {
        return;
    }
    ObjectInfo obj = gObjects[idx];
    float3 c = obj.sphere.xyz;
    float r = obj.sphere.w;
    bool visible = true;
    [unroll]
    for (uint p = 0; p < 6; ++p) {
        float dist = dot(gPlanes[p].xyz, c) + gPlanes[p].w;
        if (dist < -r) {
            visible = false;
        }
    }
    if (visible) {
        uint slot = 0;
        InterlockedAdd(gDrawCount[0], 1, slot);
        uint base = slot * 5;
        gIndirectArgs[base + 0] = 6;                  // IndexCountPerInstance
        gIndirectArgs[base + 1] = 1;                  // InstanceCount
        gIndirectArgs[base + 2] = 0;                  // StartIndexLocation
        gIndirectArgs[base + 3] = obj.tile_index * 4; // BaseVertexLocation
        gIndirectArgs[base + 4] = 0;                  // StartInstanceLocation
    }
}
"#;

    const DRAW_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float4 col : COLOR;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.col = input.col;
    return o;
}
"#;

    const DRAW_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "e781_cull_cs",
        CULL_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e781_cull_vs",
        DRAW_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e781_cull_ps",
        DRAW_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let gfx_bindings = merge_bindings(&[&vs_b, &ps_b]);

    let cb0_slot = find_binding(&cs_b, &[0], 0);
    let obj_srv_slot = find_binding(&cs_b, &[2], 0);
    let arg_uav_slot = find_binding(&cs_b, &[4], 0);
    let cnt_uav_slot = find_binding(&cs_b, &[4], 1);

    const GRID: u32 = 8;
    const TILE_PX: u32 = 8;
    const RT_W: u32 = GRID * TILE_PX;
    const RT_H: u32 = GRID * TILE_PX;
    const NUM_OBJECTS: usize = 64;
    const EXPECTED_VISIBLE: usize = 24;

    // Select exactly 24 scattered visible tiles across all 8 rows and 8 columns.
    let mut visible_mask = [false; NUM_OBJECTS];
    let visible_indices: [usize; EXPECTED_VISIBLE] = [
        0, 3, 6, 9, 11, 14, 17, 20, 22, 25, 28, 31, 33, 36, 39, 41, 44, 46, 49, 52, 55, 57, 60, 63,
    ];
    for idx in visible_indices {
        visible_mask[idx] = true;
    }

    // Frustum box: x in [-1, 1], y in [-1, 1], z in [0, 1].
    // Plane equations: dot(n, p) + d >= -r.
    let planes: [[f32; 4]; 6] = [
        [1.0, 0.0, 0.0, 1.0],  // left:   x >= -1
        [-1.0, 0.0, 0.0, 1.0], // right:  x <= +1
        [0.0, 1.0, 0.0, 1.0],  // bottom: y >= -1
        [0.0, -1.0, 0.0, 1.0], // top:    y <= +1
        [0.0, 0.0, 1.0, 0.0],  // near:   z >= 0
        [0.0, 0.0, -1.0, 1.0], // far:    z <= 1
    ];
    let mut cb_words = Vec::with_capacity(28);
    for p in planes {
        for f in p {
            cb_words.push(f.to_bits());
        }
    }
    cb_words.extend_from_slice(&[NUM_OBJECTS as u32, 0, 0, 0]);

    // Build 64 ObjectInfo records: 24 inside frustum, 40 culled across all 6 planes.
    let mut obj_bytes = Vec::with_capacity(NUM_OBJECTS * 32);
    let mut culled_idx = 0usize;
    for (i, &is_vis) in visible_mask.iter().enumerate() {
        let sphere = if is_vis {
            let fx = -0.6 + ((i % 8) as f32) * 0.16;
            let fy = -0.6 + ((i / 8) as f32) * 0.16;
            let fz = 0.25 + ((i % 4) as f32) * 0.15;
            [fx, fy, fz, 0.15]
        } else {
            let mode = culled_idx % 6;
            culled_idx += 1;
            match mode {
                0 => [-2.5, 0.0, 0.5, 0.2], // outside left
                1 => [2.5, 0.0, 0.5, 0.2],  // outside right
                2 => [0.0, -2.5, 0.5, 0.2], // outside bottom
                3 => [0.0, 2.5, 0.5, 0.2],  // outside top
                4 => [0.0, 0.0, -1.5, 0.2], // behind near
                _ => [0.0, 0.0, 2.5, 0.2],  // beyond far
            }
        };
        push_f32s(&mut obj_bytes, &sphere);
        push_u32s(&mut obj_bytes, &[i as u32, 0, 0, 0]);
    }
    assert_eq!(culled_idx, NUM_OBJECTS - EXPECTED_VISIBLE);

    // Unique deterministic tile colors strictly distinct from background [12, 18, 24, 255].
    let tile_color_u8 = |tile: usize| -> [u8; 4] {
        let r = 40u8 + ((tile % 8) as u8) * 28;
        let g = 40u8 + ((tile / 8) as u8) * 28;
        let b = 230u8 - ((tile % 8) as u8) * 24;
        [r, g, b, 255]
    };

    let mut vb_bytes = Vec::with_capacity(NUM_OBJECTS * 4 * 28);
    for tile in 0..NUM_OBJECTS {
        let col = (tile % (GRID as usize)) as f32;
        let row = (tile / (GRID as usize)) as f32;
        let x0 = -1.0 + col * (2.0 / GRID as f32);
        let x1 = x0 + (2.0 / GRID as f32);
        let y_top = 1.0 - row * (2.0 / GRID as f32);
        let y_bot = y_top - (2.0 / GRID as f32);
        let c_u8 = tile_color_u8(tile);
        let c_f32 = [
            f32::from(c_u8[0]) / 255.0,
            f32::from(c_u8[1]) / 255.0,
            f32::from(c_u8[2]) / 255.0,
            1.0,
        ];
        let quad = [
            [x0, y_top, 0.0f32],
            [x1, y_top, 0.0],
            [x0, y_bot, 0.0],
            [x1, y_bot, 0.0],
        ];
        for p in quad {
            push_f32s(&mut vb_bytes, &p);
            push_f32s(&mut vb_bytes, &c_f32);
        }
    }
    let indices: [u32; 6] = [0, 1, 2, 2, 1, 3];
    let ib_bytes: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zero_count_bytes = [0u8; 16];

    let rt_pitch = aligned_pitch(RT_W * 4);
    let rt_rb_bytes = u64::from(rt_pitch) * u64::from(RT_H);
    const ARG_BUF_SIZE: u64 = (NUM_OBJECTS as u64) * 20;
    const COUNT_BUF_SIZE: u64 = 16;

    const ID_RT: u64 = 781_200;
    const ID_VB: u64 = 781_201;
    const ID_IB: u64 = 781_202;
    const ID_OBJECTS: u64 = 781_203;
    const ID_ZERO_UP: u64 = 781_204;
    const ID_ARG_BUF: u64 = 781_205;
    const ID_COUNT_BUF: u64 = 781_206;
    const ID_RB_IMG: u64 = 781_207;
    const ID_RB_COUNT: u64 = 781_208;
    const CS_PSO: u64 = 781_250;
    const GFX_PSO: u64 = 781_251;

    let resources = vec![
        make_tex2d_spec(ID_RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(ID_IB, ib_bytes.len() as u64, true, false),
        make_buffer_spec(ID_OBJECTS, obj_bytes.len() as u64, true, false),
        make_buffer_spec(ID_ZERO_UP, zero_count_bytes.len() as u64, true, false),
        make_buffer_spec(ID_ARG_BUF, ARG_BUF_SIZE, false, false),
        make_buffer_spec(ID_COUNT_BUF, COUNT_BUF_SIZE, false, false),
        make_buffer_spec(ID_RB_IMG, rt_rb_bytes, false, true),
        make_buffer_spec(ID_RB_COUNT, COUNT_BUF_SIZE, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: CS_PSO,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let gfx_pso = make_gfx_pso(
        GFX_PSO,
        vs_spv,
        Some(ps_spv),
        gfx_bindings,
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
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
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        rtv_formats,
        1,
        0,
        false,
        false,
        0,
        0.0,
    );

    let bg_rgba = [12u8, 18u8, 24u8, 255u8];
    let bg_f32 = [
        f32::from(bg_rgba[0]) / 255.0,
        f32::from(bg_rgba[1]) / 255.0,
        f32::from(bg_rgba[2]) / 255.0,
        1.0,
    ];

    let cmds = vec![
        barrier_cmd(ID_VB, 0, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        barrier_cmd(ID_IB, 0, D3D12_RESOURCE_STATE_INDEX_BUFFER),
        barrier_cmd(
            ID_OBJECTS,
            0,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_ZERO_UP, 0, D3D12_RESOURCE_STATE_COPY_SOURCE),
        barrier_cmd(ID_COUNT_BUF, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_COUNT_BUF,
            dst_offset: 0,
            src_id: ID_ZERO_UP,
            src_offset: 0,
            num_bytes: COUNT_BUF_SIZE,
        },
        barrier_cmd(
            ID_COUNT_BUF,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(ID_ARG_BUF, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: CS_PSO,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cb0_slot.spirv_binding,
                    kind: cb0_slot.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants { words: cb_words },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: obj_srv_slot.spirv_binding,
                    kind: obj_srv_slot.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_OBJECTS,
                        offset: 0,
                        size: obj_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: arg_uav_slot.spirv_binding,
                    kind: arg_uav_slot.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_ARG_BUF,
                        offset: 0,
                        size: ARG_BUF_SIZE,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cnt_uav_slot.spirv_binding,
                    kind: cnt_uav_slot.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_COUNT_BUF,
                        offset: 0,
                        size: COUNT_BUF_SIZE,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_ARG_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            ID_COUNT_BUF,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(ID_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 28)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IB, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: GFX_PSO,
            bindings: Vec::new(),
            arg_buf_id: ID_ARG_BUF,
            arg_offset: 0,
            count_buf_id: Some(ID_COUNT_BUF),
            count_offset: 0,
            max_count: NUM_OBJECTS as u32,
            stride: 20,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_IMG,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            ID_COUNT_BUF,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_COUNT,
            dst_offset: 0,
            src_id: ID_COUNT_BUF,
            src_offset: 0,
            num_bytes: COUNT_BUF_SIZE,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[
                (ID_VB, vb_bytes.as_slice()),
                (ID_IB, ib_bytes.as_slice()),
                (ID_OBJECTS, obj_bytes.as_slice()),
                (ID_ZERO_UP, zero_count_bytes.as_slice()),
            ],
            &[
                (ID_RB_IMG, rt_rb_bytes as usize),
                (ID_RB_COUNT, COUNT_BUF_SIZE as usize),
            ],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("entry781 gpu_frustum_cull_compact execute_batch");
    assert_eq!(batch.compute_dispatches, 1);
    assert_eq!(batch.draw_calls, 1);

    let count_rb = find_rb(&batch.readback_buffers, ID_RB_COUNT);
    let gpu_visible_count = read_u32(count_rb, 0);
    assert_eq!(
        gpu_visible_count, EXPECTED_VISIBLE as u32,
        "GPU compacted draw count mismatch on {}",
        caps.device_name
    );

    let img = find_rb(&batch.readback_buffers, ID_RB_IMG);
    let mut visible_pixels_verified = 0u32;
    let mut culled_pixels_verified = 0u32;
    for y in 0..RT_H {
        for x in 0..RT_W {
            let tile = ((y / TILE_PX) * GRID + (x / TILE_PX)) as usize;
            let px = read_rgba8(img, rt_pitch, x, y);
            if visible_mask[tile] {
                let exp = tile_color_u8(tile);
                assert_eq!(
                    px, exp,
                    "visible tile {tile} pixel ({x},{y}) mismatch on {}",
                    caps.device_name
                );
                visible_pixels_verified += 1;
            } else {
                assert_eq!(
                    px, bg_rgba,
                    "culled tile {tile} pixel ({x},{y}) was drawn on {}",
                    caps.device_name
                );
                culled_pixels_verified += 1;
            }
        }
    }
    assert_eq!(visible_pixels_verified, (EXPECTED_VISIBLE as u32) * 64);
    assert_eq!(
        culled_pixels_verified,
        ((NUM_OBJECTS - EXPECTED_VISIBLE) as u32) * 64
    );

    eprintln!(
        "[entry781 PASS] gpu_frustum_cull_compact on `{}`: visible_count={gpu_visible_count}/{NUM_OBJECTS}, visible_px={visible_pixels_verified}, culled_px={culled_pixels_verified} (4096/4096 bit-exact)",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_RT,
            ID_VB,
            ID_IB,
            ID_OBJECTS,
            ID_ZERO_UP,
            ID_ARG_BUF,
            ID_COUNT_BUF,
            ID_RB_IMG,
            ID_RB_COUNT,
        ],
        "gpu_frustum_cull_compact",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 10-Step Double-Buffered Compute Advection + R32_UINT Atomic Splatting
//         + Graphics False-Color Visualization
// ============================================================================

#[test]
fn entry781_pingpong_10step_advection_atomic_splat_viz_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("pingpong_10step_sim") else {
        return;
    };

    const ADVECT_CS: &str = r#"
cbuffer StepCB : register(b0) {
    uint gStep;
    uint gCount;
    uint gGridW;
    uint gGridH;
};

struct Particle {
    uint px;
    uint py;
    int vx;
    int vy;
};

RWStructuredBuffer<Particle> gInParticles : register(u0);
RWStructuredBuffer<Particle> gOutParticles : register(u1);

[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= gCount) {
        return;
    }
    Particle p = gInParticles[idx];
    int kick_x = ((gStep & 1u) == 0u) ? 1 : 0;
    int kick_y = ((gStep % 3u) == 0u) ? 1 : 0;
    int nx = (int)p.px + p.vx + kick_x;
    int ny = (int)p.py + p.vy + kick_y;
    int w = (int)gGridW;
    int h = (int)gGridH;
    nx = ((nx % w) + w) % w;
    ny = ((ny % h) + h) % h;
    Particle out_p;
    out_p.px = (uint)nx;
    out_p.py = (uint)ny;
    out_p.vx = p.vx;
    out_p.vy = p.vy;
    gOutParticles[idx] = out_p;
}
"#;

    const CLEAR_GRID_CS: &str = r#"
RWTexture2D<uint> gDensity : register(u0);

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    gDensity[tid.xy] = 0u;
}
"#;

    const SPLAT_CS: &str = r#"
cbuffer SplatCB : register(b0) {
    uint gCount;
    uint gPad0;
    uint gPad1;
    uint gPad2;
};

struct Particle {
    uint px;
    uint py;
    int vx;
    int vy;
};

RWStructuredBuffer<Particle> gParticles : register(u0);
RWTexture2D<uint> gDensity : register(u1);

[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= gCount) {
        return;
    }
    Particle p = gParticles[idx];
    InterlockedAdd(gDensity[uint2(p.px, p.py)], 1u);
}
"#;

    const VIZ_VS: &str = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 p = (vid == 0) ? float2(-1.0, -1.0)
             : (vid == 1) ? float2(-1.0,  3.0)
                          : float2( 3.0, -1.0);
    return float4(p, 0.0, 1.0);
}
"#;

    const VIZ_PS: &str = r#"
Texture2D<uint> gDensityTex : register(t0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint d = gDensityTex.Load(int3(int2(pos.xy), 0));
    if (d == 0u) {
        return float4(0.0, 0.0, 24.0 / 255.0, 1.0);
    } else if (d == 1u) {
        return float4(0.0, 180.0 / 255.0, 1.0, 1.0);
    } else if (d == 2u) {
        return float4(60.0 / 255.0, 1.0, 120.0 / 255.0, 1.0);
    } else if (d == 3u) {
        return float4(1.0, 220.0 / 255.0, 0.0, 1.0);
    } else {
        return float4(1.0, 40.0 / 255.0, 40.0 / 255.0, 1.0);
    }
}
"#;

    let (advect_spv, advect_b) = compile_hlsl_stage(
        "e781_advect_cs",
        ADVECT_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (clear_spv, clear_b) = compile_hlsl_stage(
        "e781_clear_grid_cs",
        CLEAR_GRID_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (splat_spv, splat_b) = compile_hlsl_stage(
        "e781_splat_cs",
        SPLAT_CS,
        "CSMain",
        "cs_5_0",
        ShaderStage::Compute,
        0,
    );
    let (viz_vs_spv, viz_vs_b) = compile_hlsl_stage(
        "e781_viz_vs",
        VIZ_VS,
        "VSMain",
        "vs_5_0",
        ShaderStage::Vertex,
        0,
    );
    let (viz_ps_spv, viz_ps_b) = compile_hlsl_stage(
        "e781_viz_ps",
        VIZ_PS,
        "PSMain",
        "ps_5_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let viz_bindings = merge_bindings(&[&viz_vs_b, &viz_ps_b]);

    let adv_cb0 = find_binding(&advect_b, &[0], 0);
    let adv_u0 = find_binding(&advect_b, &[4], 0);
    let adv_u1 = find_binding(&advect_b, &[4], 1);
    let clr_u0 = find_binding(&clear_b, &[10], 0);
    let spl_cb0 = find_binding(&splat_b, &[0], 0);
    let spl_u0 = find_binding(&splat_b, &[4], 0);
    let spl_u1 = find_binding(&splat_b, &[10], 1);
    let viz_t0 = find_binding(&viz_ps_b, &[1], 0);

    const NUM_PARTICLES: u32 = 256;
    const STEPS: u32 = 10;
    const GRID_W: u32 = 32;
    const GRID_H: u32 = 32;

    // Build 256 deterministic particles with intentional clustering so multiple particles
    // converge on shared cells (testing 2-way, 3-way, and 4-way atomic InterlockedAdd contention
    // and exercising all 5 false-color visualization bands: 0, 1, 2, 3, 4+).
    let mut init_particles: Vec<(u32, u32, i32, i32)> = Vec::with_capacity(NUM_PARTICLES as usize);
    let mut init_bytes = Vec::with_capacity((NUM_PARTICLES as usize) * 16);
    for i in 0..NUM_PARTICLES {
        let (px, py, vx, vy) = if i < 4 {
            // 4-way cluster -> density >= 4 (red band)
            (7, 9, 1, -1)
        } else if i < 7 {
            // 3-way cluster -> density >= 3 (yellow band)
            (19, 14, -1, 2)
        } else {
            let px = (i * 3) % GRID_W;
            let py = ((i / 4) * 5) % GRID_H;
            let vx = ((i % 5) as i32) - 2; // [-2, -1, 0, +1, +2]
            let vy = (((i / 5) % 5) as i32) - 2;
            (px, py, vx, vy)
        };
        init_particles.push((px, py, vx, vy));
        push_u32s(&mut init_bytes, &[px, py]);
        push_i32s(&mut init_bytes, &[vx, vy]);
    }

    // Exact CPU reference simulation for 10 ping-pong steps.
    let mut cpu_grid = vec![0u32; (GRID_W * GRID_H) as usize];
    for &(mut px, mut py, vx, vy) in &init_particles {
        for step in 0..STEPS {
            let kick_x = if (step & 1) == 0 { 1 } else { 0 };
            let kick_y = if (step % 3) == 0 { 1 } else { 0 };
            let nx = (px as i32 + vx + kick_x).rem_euclid(GRID_W as i32) as u32;
            let ny = (py as i32 + vy + kick_y).rem_euclid(GRID_H as i32) as u32;
            px = nx;
            py = ny;
        }
        cpu_grid[(py * GRID_W + px) as usize] += 1;
    }
    let cpu_total: u32 = cpu_grid.iter().sum();
    let cpu_max_density: u32 = *cpu_grid.iter().max().unwrap_or(&0);
    assert_eq!(cpu_total, NUM_PARTICLES);
    assert!(
        cpu_max_density >= 4,
        "test setup must produce 4-way atomic contention (max_density={cpu_max_density})"
    );

    let particle_buf_bytes = (NUM_PARTICLES as u64) * 16;
    let density_pitch = aligned_pitch(GRID_W * 4);
    let density_rb_bytes = u64::from(density_pitch) * u64::from(GRID_H);
    let viz_pitch = aligned_pitch(GRID_W * 4);
    let viz_rb_bytes = u64::from(viz_pitch) * u64::from(GRID_H);

    const ID_INIT_UP: u64 = 781_300;
    const ID_BUF_A: u64 = 781_301;
    const ID_BUF_B: u64 = 781_302;
    const ID_DENSITY_TEX: u64 = 781_303;
    const ID_VIZ_RT: u64 = 781_304;
    const ID_RB_DENSITY: u64 = 781_305;
    const ID_RB_VIZ: u64 = 781_306;
    const PSO_ADVECT: u64 = 781_350;
    const PSO_CLEAR: u64 = 781_351;
    const PSO_SPLAT: u64 = 781_352;
    const PSO_VIZ: u64 = 781_353;

    let resources = vec![
        make_buffer_spec(ID_INIT_UP, particle_buf_bytes, true, false),
        make_buffer_spec(ID_BUF_A, particle_buf_bytes, false, false),
        make_buffer_spec(ID_BUF_B, particle_buf_bytes, false, false),
        make_tex2d_spec(
            ID_DENSITY_TEX,
            GRID_W,
            GRID_H,
            DXGI_FORMAT_R32_UINT,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_VIZ_RT,
            GRID_W,
            GRID_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(ID_RB_DENSITY, density_rb_bytes, false, true),
        make_buffer_spec(ID_RB_VIZ, viz_rb_bytes, false, true),
    ];

    let pso_advect = D3d12ExecComputePsoSpec {
        id: PSO_ADVECT,
        cs_spirv: advect_spv,
        bindings: advect_b,
    };
    let pso_clear = D3d12ExecComputePsoSpec {
        id: PSO_CLEAR,
        cs_spirv: clear_spv,
        bindings: clear_b,
    };
    let pso_splat = D3d12ExecComputePsoSpec {
        id: PSO_SPLAT,
        cs_spirv: splat_spv,
        bindings: splat_b,
    };

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso_viz = make_gfx_pso(
        PSO_VIZ,
        viz_vs_spv,
        Some(viz_ps_spv),
        viz_bindings,
        Vec::new(),
        Vec::new(),
        rtv_formats,
        1,
        0,
        false,
        false,
        0,
        0.0,
    );

    let mut cmds = vec![
        barrier_cmd(ID_INIT_UP, 0, D3D12_RESOURCE_STATE_COPY_SOURCE),
        barrier_cmd(ID_BUF_A, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_BUF_A,
            dst_offset: 0,
            src_id: ID_INIT_UP,
            src_offset: 0,
            num_bytes: particle_buf_bytes,
        },
        barrier_cmd(
            ID_BUF_A,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(ID_BUF_B, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    ];

    // 10 ping-pong steps: even steps A -> B, odd steps B -> A, with UAV barrier after every step.
    for step in 0..STEPS {
        let (src_id, dst_id) = if (step & 1) == 0 {
            (ID_BUF_A, ID_BUF_B)
        } else {
            (ID_BUF_B, ID_BUF_A)
        };
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: PSO_ADVECT,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: adv_cb0.spirv_binding,
                    kind: adv_cb0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![step, NUM_PARTICLES, GRID_W, GRID_H],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: adv_u0.spirv_binding,
                    kind: adv_u0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: src_id,
                        offset: 0,
                        size: particle_buf_bytes,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: adv_u1.spirv_binding,
                    kind: adv_u1.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: dst_id,
                        offset: 0,
                        size: particle_buf_bytes,
                    },
                },
            ],
            x: NUM_PARTICLES / 64,
            y: 1,
            z: 1,
        });
        cmds.push(barrier_cmd(
            dst_id,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
    }

    // Clear 32x32 R32_UINT density texture, then atomic-splat final particles from Buffer A.
    cmds.extend([
        barrier_cmd(ID_DENSITY_TEX, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CLEAR,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: clr_u0.spirv_binding,
                kind: clr_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: ID_DENSITY_TEX,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                },
            }],
            x: GRID_W / 8,
            y: GRID_H / 8,
            z: 1,
        },
        barrier_cmd(
            ID_DENSITY_TEX,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SPLAT,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: spl_cb0.spirv_binding,
                    kind: spl_cb0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![NUM_PARTICLES, 0, 0, 0],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: spl_u0.spirv_binding,
                    kind: spl_u0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_BUF_A,
                        offset: 0,
                        size: particle_buf_bytes,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: spl_u1.spirv_binding,
                    kind: spl_u1.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: ID_DENSITY_TEX,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
            ],
            x: NUM_PARTICLES / 64,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_DENSITY_TEX,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_VIZ_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_VIZ_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, GRID_W as f32, GRID_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, GRID_W as i32, GRID_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_VIZ,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: viz_t0.spirv_binding,
                kind: viz_t0.kind,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: ID_DENSITY_TEX,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R32_UINT,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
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
        barrier_cmd(
            ID_DENSITY_TEX,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_DENSITY,
            dst_offset: 0,
            row_pitch: density_pitch,
            width: GRID_W,
            height: GRID_H,
            src_tex_id: ID_DENSITY_TEX,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            ID_VIZ_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_VIZ,
            dst_offset: 0,
            row_pitch: viz_pitch,
            width: GRID_W,
            height: GRID_H,
            src_tex_id: ID_VIZ_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let batch = exec
        .execute_batch(
            &resources,
            &[(ID_INIT_UP, init_bytes.as_slice())],
            &[
                (ID_RB_DENSITY, density_rb_bytes as usize),
                (ID_RB_VIZ, viz_rb_bytes as usize),
            ],
            &[pso_viz],
            &[pso_advect, pso_clear, pso_splat],
            &cmds,
            None,
        )
        .expect("entry781 pingpong_10step_sim execute_batch");
    assert_eq!(batch.compute_dispatches, (STEPS + 2) as usize);
    assert_eq!(batch.draw_calls, 1);

    let density_rb = find_rb(&batch.readback_buffers, ID_RB_DENSITY);
    let viz_rb = find_rb(&batch.readback_buffers, ID_RB_VIZ);

    let expected_viz_color = |d: u32| -> [u8; 4] {
        match d {
            0 => [0, 0, 24, 255],
            1 => [0, 180, 255, 255],
            2 => [60, 255, 120, 255],
            3 => [255, 220, 0, 255],
            _ => [255, 40, 40, 255],
        }
    };

    let mut gpu_total = 0u32;
    let mut gpu_nonzero_cells = 0u32;
    let mut gpu_max_density = 0u32;
    for y in 0..GRID_H {
        for x in 0..GRID_W {
            let d = read_u32(density_rb, (y * density_pitch + x * 4) as usize);
            let exp_d = cpu_grid[(y * GRID_W + x) as usize];
            assert_eq!(
                d, exp_d,
                "density grid mismatch at ({x},{y}) on {}",
                caps.device_name
            );
            gpu_total += d;
            if d > 0 {
                gpu_nonzero_cells += 1;
            }
            if d > gpu_max_density {
                gpu_max_density = d;
            }

            let px = read_rgba8(viz_rb, viz_pitch, x, y);
            let exp_px = expected_viz_color(exp_d);
            assert_eq!(
                px, exp_px,
                "false-color viz mismatch at ({x},{y}) density={exp_d} on {}",
                caps.device_name
            );
        }
    }
    assert_eq!(
        gpu_total, NUM_PARTICLES,
        "particle mass conservation failed on {}",
        caps.device_name
    );

    eprintln!(
        "[entry781 PASS] pingpong_10step_sim on `{}`: mass={gpu_total}/{NUM_PARTICLES}, occupied_cells={gpu_nonzero_cells}/1024, max_cell_density={gpu_max_density} (1024/1024 density + 1024/1024 viz bit-exact)",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_INIT_UP,
            ID_BUF_A,
            ID_BUF_B,
            ID_DENSITY_TEX,
            ID_VIZ_RT,
            ID_RB_DENSITY,
            ID_RB_VIZ,
        ],
        "pingpong_10step_sim",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
