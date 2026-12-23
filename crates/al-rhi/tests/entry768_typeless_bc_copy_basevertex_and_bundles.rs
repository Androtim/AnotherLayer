//! Entry #768: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Typeless Texture Format Reinterpretation + GPU-Generated BC3 Block Copy:
//!    - `R32G32B32A32_TYPELESS` (`16x16`): compute `RWTexture2D<uint4>` (`R32G32B32A32_UINT` UAV)
//!      writes IEEE-754 float bit-patterns via `asuint`, then pixel shader reads the exact same
//!      backing image as `R32G32B32A32_FLOAT` SRV (`256/256` bit-exact floats).
//!    - `R8G8B8A8_TYPELESS` (`32x32`): renders 4 quadrants through an `R8G8B8A8_UNORM` RTV
//!      (`SetRenderTargetFormatOverrides`), then binds the exact same image simultaneously as
//!      `R8G8B8A8_UNORM_SRGB` SRV (hardware sRGB-to-linear decode) AND `R8G8B8A8_UINT` SRV
//!      (raw integer codes) in one pixel shader (`1024/1024` exact pixels).
//!    - `R32_TYPELESS` (`32x32`, `is_depth = true`): renders depth `0.25` (left) and `0.75` (right)
//!      as `D32_FLOAT` DSV, then reads back as `R32_FLOAT` SRV (`SampleLevel` == `Load` across
//!      all `1024/1024` pixels).
//!    - GPU-Generated BC3 Block Copy + `VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT`:
//!      compute shader generates `16x16` raw 128-bit BC3 blocks (4 color+alpha quadrants) into a
//!      `16x16` `R32G32B32A32_UINT` UAV image, copies directly into a `64x64` `BC3_TYPELESS` image
//!      (`CopyTextureToTexture`), verifies a reverse sub-region copy (`CopyTextureToTextureRegion`
//!      from `BC3_TYPELESS` -> `R32G32B32A32_UINT`), samples the `BC3_TYPELESS` texture via
//!      `BC3_UNORM` SRV (`4096/4096` exact RGB+Alpha decoded pixels), and reads raw 128-bit blocks
//!      directly from `BC3_TYPELESS` via an `R32G32B32A32_UINT` block-texel view (`256/256` exact).
//! 2. Signed `BaseVertexLocation` (Positive AND Negative), `StartIndexLocation`,
//!    `StartInstanceLocation`, and GPU-Computed Counter-Driven `DrawIndexedIndirect`:
//!    - Packs 4 meshes into one shared VB, one per-instance tint VB (slot 1), and one shared IB.
//!    - Draws 4 quadrants using positive `BaseVertex = +4` with `StartInstance = 1, Instances = 2`
//!      (Q0), negative `BaseVertex = -100` with `StartIndex = 6, StartInstance = 3` (Q1), positive
//!      `BaseVertex = +12` with `StartIndex = 12, StartInstance = 5` (Q2), and GPU-computed
//!      `DrawIndexedIndirect` with negative `vertexOffset = -200`, `firstIndex = 18`,
//!      `firstInstance = 6`, and a GPU-written count buffer (`count = 1` clamping 3 trap draws)
//!      (Q3), verifying all `4096/4096` pixels bit-exact.
//! 3. Reusable Secondary Command Buffer Bundle Replay + Dynamic State Isolation:
//!    - Writes 4 distinct stencil ref masks (`0x11`, `0x22`, `0x33`, `0x44`) into 4 quadrant boxes.
//!    - Replays one reusable `ExecuteBundle` (indexed draw with `STENCIL_FUNC_EQUAL` and
//!      `BLEND_FACTOR` / `INV_BLEND_FACTOR` blending) 4 times with distinct viewports, tighter
//!      scissors, stencil refs, and blend factors in a single submission, followed by a primary
//!      center draw proving full primary state restoration (`4096/4096` exact pixels).
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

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
    HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_TYPELESS: u32 = 1;
const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R8G8B8A8_TYPELESS: u32 = 27;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
const DXGI_FORMAT_R8G8B8A8_UINT: u32 = 30;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_BC3_TYPELESS: u32 = 76;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
const D3D12_BLEND_INV_BLEND_FACTOR: u32 = 15;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;
const D3D12_CLEAR_FLAG_DEPTH_STENCIL: u8 = 3;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry768")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry768_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry768 skip] {label}: no Vulkan adapter ({e:?})");
            let _ = std::fs::remove_dir_all(&cache_dir);
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
    };
    eprintln!(
        "[entry768] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, info.vendor_id, info.device_id,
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

fn compile_hlsl(
    source: &str,
    entry: &str,
    target: &str,
    shift_offset: u32,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: "entry768.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("compile_hlsl({entry}/{target}) failed: {e:?}"));
    let mut words = compiled.spirv.words;
    if shift_offset != 0 {
        shift_spirv_bindings(&mut words, shift_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv({entry}/{target}) failed: {e:?}"));
    let (opt_words, _) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv({entry}/{target}) failed: {e:?}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv({entry}/{target}) failed: {e:?}"));
    let bindings = convert_bindings(&compiled.bindings, shift_offset);
    (opt_words, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, register: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .map(|b| b.spirv_binding)
        .unwrap_or_else(|| {
            panic!("missing shader binding kind={kind} register={register} in {bindings:?}")
        })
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

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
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
        depth_enable: dsv_format != 0,
        depth_write: dsv_format != 0,
        depth_func: if dsv_format != 0 {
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
        num_rts: if rtv_format != 0 { 1 } else { 0 },
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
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

fn point_clamp_sampler() -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 0,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 16.0,
    }
}

fn find_rb(rbs: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    rbs.iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_rgba8(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_f32x4(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        f32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn read_u32x4(bytes: &[u8], pitch: usize, x: u32, y: u32) -> [u32; 4] {
    let off = y as usize * pitch + x as usize * 16;
    [
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = f32::from(v) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn assert_zero_leak_teardown(exec: &mut D3d12VkExecutor, res_ids: &[u64], label: &str) {
    for &id in res_ids {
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
    let _ = exec.evict_resources(res_ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry768 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: Typeless Format Reinterpretation + GPU-Generated BC3 Block Copy
// ============================================================================

#[test]
fn entry768_typeless_reinterpretation_and_gpu_bc3_block_copy() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("typeless_bc3") else {
        return;
    };

    const FS_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    VsOut o;
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.5, 1.0);
    o.uv = uv;
    return o;
}
"#;

    // 1A: R32G32B32A32_TYPELESS UAV (uint4 bit-patterns) -> SRV (float4)
    const RGBA32_WRITE_CS: &str = r#"
RWTexture2D<uint4> uOut : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 16 || tid.y >= 16) return;
    float r = float(tid.x) * 0.0625 - 0.5;
    float g = float(tid.y) * 0.0625;
    float b = float(tid.x + tid.y) * 0.03125;
    float a = -0.25 * float((tid.x + tid.y) & 3u);
    uOut[tid.xy] = asuint(float4(r, g, b, a));
}
"#;
    const RGBA32_READ_PS: &str = r#"
Texture2D<float4> tIn : register(t0);
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
    return tIn.Load(int3(int(pos.x), int(pos.y), 0));
}
"#;

    // 1B: R8G8B8A8_TYPELESS RTV (UNORM) -> simultaneous SRGB + UINT SRV reads
    const RGBA8_WRITE_PS: &str = r#"
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
    uint x = uint(pos.x);
    uint y = uint(pos.y);
    if (x < 16u && y < 16u) {
        return float4(128.0 / 255.0, 64.0 / 255.0, 32.0 / 255.0, 1.0);
    } else if (x >= 16u && y < 16u) {
        return float4(188.0 / 255.0, 128.0 / 255.0, 64.0 / 255.0, 1.0);
    } else if (x < 16u && y >= 16u) {
        return float4(64.0 / 255.0, 188.0 / 255.0, 128.0 / 255.0, 1.0);
    } else {
        return float4(255.0 / 255.0, 0.0, 188.0 / 255.0, 1.0);
    }
}
"#;
    const RGBA8_DUAL_READ_PS: &str = r#"
Texture2D<float4> tSrgb : register(t0);
Texture2D<uint4>  tUint : register(t1);
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
    int3 coord = int3(int(pos.x), int(pos.y), 0);
    float4 lin = tSrgb.Load(coord);
    uint4  raw = tUint.Load(coord);
    return float4(lin.r, lin.g, float(raw.r), float(raw.b));
}
"#;

    // 1C: R32_TYPELESS D32_FLOAT DSV write -> R32_FLOAT SRV read
    const DEPTH_HALF_VS: &str = r#"
cbuffer Params : register(b0) {
    float4 x_range_z; // (x_min, x_max, z_val, 0)
};
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 corners[6] = {
        float2(0.0, -1.0), float2(1.0, -1.0), float2(1.0, 1.0),
        float2(0.0, -1.0), float2(1.0,  1.0), float2(0.0, 1.0)
    };
    float2 c = corners[vid];
    float x = lerp(x_range_z.x, x_range_z.y, c.x);
    return float4(x, c.y, x_range_z.z, 1.0);
}
"#;
    const DEPTH_EMPTY_PS: &str = r#"
void main(float4 pos : SV_Position) {}
"#;
    const DEPTH_READ_PS: &str = r#"
Texture2D<float> tDepth : register(t0);
SamplerState sPoint : register(s0);
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
    float s = tDepth.SampleLevel(sPoint, uv, 0.0);
    float l = tDepth.Load(int3(int(pos.x), int(pos.y), 0));
    return float4(s, l, 0.0, 1.0);
}
"#;

    // 1D: Compute-generated 128-bit BC3 blocks -> CopyTextureToTexture -> BC3_TYPELESS
    const BC3_GEN_CS: &str = r#"
RWTexture2D<uint4> uBlocks : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 16 || tid.y >= 16) return;
    uint alpha0;
    uint rgb565;
    if (tid.x < 8u && tid.y < 8u) {
        alpha0 = 255u;
        rgb565 = 0xF800u; // Pure Red
    } else if (tid.x >= 8u && tid.y < 8u) {
        alpha0 = 192u;
        rgb565 = 0x07E0u; // Pure Green
    } else if (tid.x < 8u && tid.y >= 8u) {
        alpha0 = 128u;
        rgb565 = 0x001Fu; // Pure Blue
    } else {
        alpha0 = 64u;
        rgb565 = 0xFFE0u; // Pure Yellow
    }
    uint w0 = alpha0 | (alpha0 << 8u);
    uint w1 = 0u;
    uint w2 = rgb565 | (rgb565 << 16u);
    uint w3 = 0u;
    uBlocks[tid.xy] = uint4(w0, w1, w2, w3);
}
"#;
    const BC3_SAMPLE_PS: &str = r#"
Texture2D<float4> tBc3 : register(t0);
SamplerState sPoint : register(s0);
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
    return tBc3.SampleLevel(sPoint, uv, 0.0);
}
"#;
    const BC3_BLOCK_VIEW_CS: &str = r#"
Texture2D<uint4> tRawBlocks : register(t0);
RWStructuredBuffer<uint4> uOut : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 16 || tid.y >= 16) return;
    uOut[tid.y * 16u + tid.x] = tRawBlocks.Load(int3(int(tid.x), int(tid.y), 0));
}
"#;

    let (fs_vs_spv, fs_vs_b) = compile_hlsl(FS_VS, "main", "vs_5_0", 0);
    let (rgba32_cs_spv, rgba32_cs_b) = compile_hlsl(RGBA32_WRITE_CS, "main", "cs_5_0", 0);
    let (rgba32_ps_spv, rgba32_ps_b) =
        compile_hlsl(RGBA32_READ_PS, "main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (rgba8_w_ps_spv, rgba8_w_ps_b) =
        compile_hlsl(RGBA8_WRITE_PS, "main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (rgba8_r_ps_spv, rgba8_r_ps_b) = compile_hlsl(
        RGBA8_DUAL_READ_PS,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (depth_vs_spv, depth_vs_b) = compile_hlsl(DEPTH_HALF_VS, "main", "vs_5_0", 0);
    let (depth_empty_ps_spv, depth_empty_ps_b) =
        compile_hlsl(DEPTH_EMPTY_PS, "main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (depth_r_ps_spv, depth_r_ps_b) =
        compile_hlsl(DEPTH_READ_PS, "main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (bc3_gen_spv, bc3_gen_b) = compile_hlsl(BC3_GEN_CS, "main", "cs_5_0", 0);
    let (bc3_sample_ps_spv, bc3_sample_ps_b) =
        compile_hlsl(BC3_SAMPLE_PS, "main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (bc3_bview_cs_spv, bc3_bview_cs_b) = compile_hlsl(BC3_BLOCK_VIEW_CS, "main", "cs_5_0", 0);

    const TEX_RGBA32_TYPELESS: u64 = 101;
    const RT_RGBA32_OUT: u64 = 102;
    const RB_RGBA32_OUT: u64 = 103;
    const TEX_RGBA8_TYPELESS: u64 = 104;
    const RT_RGBA8_VERIFY: u64 = 105;
    const RB_RGBA8_VERIFY: u64 = 106;
    const TEX_R32_DEPTH: u64 = 107;
    const RT_DEPTH_VERIFY: u64 = 108;
    const RB_DEPTH_VERIFY: u64 = 109;
    const TEX_BC3_SRC_UINT: u64 = 110;
    const TEX_BC3_TYPELESS: u64 = 111;
    const RT_BC3_DECODE: u64 = 112;
    const RB_BC3_DECODE: u64 = 113;
    const TEX_BC3_REV_UINT: u64 = 114;
    const RB_BC3_REV_UINT: u64 = 115;
    const BUF_BC3_BVIEW: u64 = 116;
    const RB_BC3_BVIEW: u64 = 117;

    let pitch_16_f32x4 = aligned_pitch(16 * 16);
    let pitch_32_f32x4 = aligned_pitch(32 * 16);
    let pitch_64_f32x4 = aligned_pitch(64 * 16);
    let pitch_8_u32x4 = aligned_pitch(8 * 16);

    let resources = vec![
        make_tex2d_spec(
            TEX_RGBA32_TYPELESS,
            16,
            16,
            DXGI_FORMAT_R32G32B32A32_TYPELESS,
            false,
            false,
        ),
        make_tex2d_spec(
            RT_RGBA32_OUT,
            16,
            16,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(RB_RGBA32_OUT, u64::from(pitch_16_f32x4 * 16), false, true),
        make_tex2d_spec(
            TEX_RGBA8_TYPELESS,
            32,
            32,
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
            false,
            true,
        ),
        make_tex2d_spec(
            RT_RGBA8_VERIFY,
            32,
            32,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(RB_RGBA8_VERIFY, u64::from(pitch_32_f32x4 * 32), false, true),
        make_tex2d_spec(TEX_R32_DEPTH, 32, 32, DXGI_FORMAT_R32_TYPELESS, true, false),
        make_tex2d_spec(
            RT_DEPTH_VERIFY,
            32,
            32,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(RB_DEPTH_VERIFY, u64::from(pitch_32_f32x4 * 32), false, true),
        make_tex2d_spec(
            TEX_BC3_SRC_UINT,
            16,
            16,
            DXGI_FORMAT_R32G32B32A32_UINT,
            false,
            false,
        ),
        make_tex2d_spec(
            TEX_BC3_TYPELESS,
            64,
            64,
            DXGI_FORMAT_BC3_TYPELESS,
            false,
            false,
        ),
        make_tex2d_spec(
            RT_BC3_DECODE,
            64,
            64,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(RB_BC3_DECODE, u64::from(pitch_64_f32x4 * 64), false, true),
        make_tex2d_spec(
            TEX_BC3_REV_UINT,
            8,
            8,
            DXGI_FORMAT_R32G32B32A32_UINT,
            false,
            false,
        ),
        make_buffer_spec(RB_BC3_REV_UINT, u64::from(pitch_8_u32x4 * 8), false, true),
        make_buffer_spec(BUF_BC3_BVIEW, 16 * 16 * 16, false, false),
        make_buffer_spec(RB_BC3_BVIEW, 16 * 16 * 16, false, true),
    ];

    const PSO_CS_RGBA32: u64 = 1;
    const PSO_CS_BC3_GEN: u64 = 2;
    const PSO_CS_BC3_BVIEW: u64 = 3;
    const PSO_GFX_RGBA32_READ: u64 = 10;
    const PSO_GFX_RGBA8_WRITE: u64 = 11;
    const PSO_GFX_RGBA8_DUAL: u64 = 12;
    const PSO_GFX_DEPTH_WRITE: u64 = 13;
    const PSO_GFX_DEPTH_READ: u64 = 14;
    const PSO_GFX_BC3_SAMPLE: u64 = 15;

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_CS_RGBA32,
            cs_spirv: rgba32_cs_spv,
            bindings: rgba32_cs_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_CS_BC3_GEN,
            cs_spirv: bc3_gen_spv,
            bindings: bc3_gen_b.clone(),
        },
        D3d12ExecComputePsoSpec {
            id: PSO_CS_BC3_BVIEW,
            cs_spirv: bc3_bview_cs_spv,
            bindings: bc3_bview_cs_b.clone(),
        },
    ];

    let mut b_rgba32_read = fs_vs_b.clone();
    b_rgba32_read.extend(rgba32_ps_b.clone());
    let mut b_rgba8_write = fs_vs_b.clone();
    b_rgba8_write.extend(rgba8_w_ps_b.clone());
    let mut b_rgba8_dual = fs_vs_b.clone();
    b_rgba8_dual.extend(rgba8_r_ps_b.clone());
    let mut b_depth_write = depth_vs_b.clone();
    b_depth_write.extend(depth_empty_ps_b.clone());
    let mut b_depth_read = fs_vs_b.clone();
    b_depth_read.extend(depth_r_ps_b.clone());
    let mut b_bc3_sample = fs_vs_b.clone();
    b_bc3_sample.extend(bc3_sample_ps_b.clone());

    let gfx_psos = vec![
        make_gfx_pso(
            PSO_GFX_RGBA32_READ,
            fs_vs_spv.clone(),
            rgba32_ps_spv,
            b_rgba32_read,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            0,
        ),
        make_gfx_pso(
            PSO_GFX_RGBA8_WRITE,
            fs_vs_spv.clone(),
            rgba8_w_ps_spv,
            b_rgba8_write,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
        ),
        make_gfx_pso(
            PSO_GFX_RGBA8_DUAL,
            fs_vs_spv.clone(),
            rgba8_r_ps_spv,
            b_rgba8_dual,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            0,
        ),
        make_gfx_pso(
            PSO_GFX_DEPTH_WRITE,
            depth_vs_spv,
            depth_empty_ps_spv,
            b_depth_write,
            0,
            DXGI_FORMAT_D32_FLOAT,
        ),
        make_gfx_pso(
            PSO_GFX_DEPTH_READ,
            fs_vs_spv.clone(),
            depth_r_ps_spv,
            b_depth_read,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            0,
        ),
        make_gfx_pso(
            PSO_GFX_BC3_SAMPLE,
            fs_vs_spv,
            bc3_sample_ps_spv,
            b_bc3_sample,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            0,
        ),
    ];

    let rgba32_u0 = find_binding(&rgba32_cs_b, 10, 0);
    let rgba32_t0 = find_binding(&rgba32_ps_b, 1, 0);
    let rgba8_t0_srgb = find_binding(&rgba8_r_ps_b, 1, 0);
    let rgba8_t1_uint = find_binding(&rgba8_r_ps_b, 1, 1);
    let depth_b0 = find_binding(&depth_vs_b, 0, 0);
    let depth_t0 = find_binding(&depth_r_ps_b, 1, 0);
    let depth_s0 = find_binding(&depth_r_ps_b, 3, 0);
    let bc3_gen_u0 = find_binding(&bc3_gen_b, 10, 0);
    let bc3_sample_t0 = find_binding(&bc3_sample_ps_b, 1, 0);
    let bc3_sample_s0 = find_binding(&bc3_sample_ps_b, 3, 0);
    let bc3_bview_t0 = find_binding(&bc3_bview_cs_b, 1, 0);
    let bc3_bview_u0 = find_binding(&bc3_bview_cs_b, 4, 0);

    let cmds = vec![
        // 1A: Compute write uint4 bit-patterns into R32G32B32A32_TYPELESS -> sample as FLOAT
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_RGBA32,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: rgba32_u0,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: TEX_RGBA32_TYPELESS,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                },
            }],
            x: 2,
            y: 2,
            z: 1,
        },
        barrier_cmd(
            TEX_RGBA32_TYPELESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_RGBA32_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 16.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_RGBA32_READ,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: rgba32_t0,
                kind: 1,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: TEX_RGBA32_TYPELESS,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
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
            RT_RGBA32_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RGBA32_OUT,
            dst_offset: 0,
            row_pitch: pitch_16_f32x4,
            width: 16,
            height: 16,
            src_tex_id: RT_RGBA32_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // 1B: Render R8G8B8A8_TYPELESS via UNORM RTV -> read simultaneously as SRGB + UINT SRVs
        D3d12ExecCommand::SetRenderTargetFormatOverrides {
            rtv_dxgi_formats: vec![Some(DXGI_FORMAT_R8G8B8A8_UNORM)],
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_RGBA8_TYPELESS, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 32.0, 32.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 32, 32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_RGBA8_WRITE,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetRenderTargetFormatOverrides {
            rtv_dxgi_formats: Vec::new(),
        },
        barrier_cmd(
            TEX_RGBA8_TYPELESS,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_RGBA8_VERIFY, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_RGBA8_DUAL,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: rgba8_t0_srgb,
                    kind: 1,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_RGBA8_TYPELESS,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: rgba8_t1_uint,
                    kind: 1,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_RGBA8_TYPELESS,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UINT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_RGBA8_VERIFY,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RGBA8_VERIFY,
            dst_offset: 0,
            row_pitch: pitch_32_f32x4,
            width: 32,
            height: 32,
            src_tex_id: RT_RGBA8_VERIFY,
            src_mip: 0,
            src_array_slice: 0,
        },
        // 1C: R32_TYPELESS D32_FLOAT DSV write -> R32_FLOAT SRV read
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_R32_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(TEX_R32_DEPTH, 0)),
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_DEPTH_WRITE,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: depth_b0,
                kind: 0,
                stages: 0x01,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![
                        (-1.0_f32).to_bits(),
                        0.0_f32.to_bits(),
                        0.25_f32.to_bits(),
                        0,
                    ],
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_DEPTH_WRITE,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: depth_b0,
                kind: 0,
                stages: 0x01,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: vec![0.0_f32.to_bits(), 1.0_f32.to_bits(), 0.75_f32.to_bits(), 0],
                },
            }],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_R32_DEPTH,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_DEPTH_VERIFY, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_DEPTH_READ,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: depth_t0,
                    kind: 1,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_R32_DEPTH,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32_FLOAT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: depth_s0,
                    kind: 3,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_DEPTH_VERIFY,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_DEPTH_VERIFY,
            dst_offset: 0,
            row_pitch: pitch_32_f32x4,
            width: 32,
            height: 32,
            src_tex_id: RT_DEPTH_VERIFY,
            src_mip: 0,
            src_array_slice: 0,
        },
        // 1D: Compute-generate 16x16 BC3 blocks -> CopyTextureToTexture -> 64x64 BC3_TYPELESS
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_BC3_GEN,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: bc3_gen_u0,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: TEX_BC3_SRC_UINT,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                },
            }],
            x: 2,
            y: 2,
            z: 1,
        },
        barrier_cmd(
            TEX_BC3_SRC_UINT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToTexture {
            dst_id: TEX_BC3_TYPELESS,
            src_id: TEX_BC3_SRC_UINT,
            dst_mip: 0,
            dst_array_slice: 0,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Reverse sub-region copy: Q3 (32x32 BC3 texels = 8x8 blocks) -> TEX_BC3_REV_UINT
        barrier_cmd(
            TEX_BC3_TYPELESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: TEX_BC3_REV_UINT,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0, 0],
            src_id: TEX_BC3_TYPELESS,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [32, 32, 0],
            extent: [32, 32, 1],
        },
        barrier_cmd(
            TEX_BC3_REV_UINT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_BC3_REV_UINT,
            dst_offset: 0,
            row_pitch: pitch_8_u32x4,
            width: 8,
            height: 8,
            src_tex_id: TEX_BC3_REV_UINT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Sample BC3_TYPELESS via BC3_UNORM SRV
        barrier_cmd(
            TEX_BC3_TYPELESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_BC3_DECODE, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 64, 64]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX_BC3_SAMPLE,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: bc3_sample_t0,
                    kind: 1,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_BC3_TYPELESS,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_BC3_UNORM,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: bc3_sample_s0,
                    kind: 3,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: point_clamp_sampler(),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            RT_BC3_DECODE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_BC3_DECODE,
            dst_offset: 0,
            row_pitch: pitch_64_f32x4,
            width: 64,
            height: 64,
            src_tex_id: RT_BC3_DECODE,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Block-texel view: read BC3_TYPELESS directly as R32G32B32A32_UINT SRV in compute
        barrier_cmd(
            TEX_BC3_TYPELESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_BC3_BVIEW,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: bc3_bview_t0,
                    kind: 1,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_BC3_TYPELESS,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R32G32B32A32_UINT,
                        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: bc3_bview_u0,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_BC3_BVIEW,
                        offset: 0,
                        size: 16 * 16 * 16,
                    },
                },
            ],
            x: 2,
            y: 2,
            z: 1,
        },
        barrier_cmd(
            BUF_BC3_BVIEW,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_BC3_BVIEW,
            dst_offset: 0,
            src_id: BUF_BC3_BVIEW,
            src_offset: 0,
            num_bytes: 16 * 16 * 16,
        },
    ];

    let readbacks = vec![
        (RB_RGBA32_OUT, (pitch_16_f32x4 * 16) as usize),
        (RB_RGBA8_VERIFY, (pitch_32_f32x4 * 32) as usize),
        (RB_DEPTH_VERIFY, (pitch_32_f32x4 * 32) as usize),
        (RB_BC3_DECODE, (pitch_64_f32x4 * 64) as usize),
        (RB_BC3_REV_UINT, (pitch_8_u32x4 * 8) as usize),
        (RB_BC3_BVIEW, 16 * 16 * 16),
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &readbacks,
            &gfx_psos,
            &compute_psos,
            &cmds,
            None,
        )
        .expect("execute_batch(typeless_bc3)");

    // Verify 1A: R32G32B32A32_TYPELESS UAV uint4 -> SRV float4 bit-exact
    let rb_rgba32 = find_rb(&res.readback_buffers, RB_RGBA32_OUT);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let got = read_f32x4(rb_rgba32, pitch_16_f32x4 as usize, x, y);
            let exp = [
                x as f32 * 0.0625 - 0.5,
                y as f32 * 0.0625,
                (x + y) as f32 * 0.03125,
                -0.25 * ((x + y) & 3) as f32,
            ];
            for c in 0..4 {
                assert_eq!(
                    got[c].to_bits(),
                    exp[c].to_bits(),
                    "1A R32G32B32A32_TYPELESS mismatch at ({x},{y}) ch={c}: got={} exp={}",
                    got[c],
                    exp[c]
                );
            }
        }
    }

    // Verify 1B: R8G8B8A8_TYPELESS simultaneous SRGB + UINT SRV reads
    let rb_rgba8 = find_rb(&res.readback_buffers, RB_RGBA8_VERIFY);
    for y in 0..32u32 {
        for x in 0..32u32 {
            let got = read_f32x4(rb_rgba8, pitch_32_f32x4 as usize, x, y);
            let (er, eg, eb): (u8, u8, u8) = match (x < 16, y < 16) {
                (true, true) => (128, 64, 32),
                (false, true) => (188, 128, 64),
                (true, false) => (64, 188, 128),
                (false, false) => (255, 0, 188),
            };
            let exp_lin_r = srgb_u8_to_linear(er);
            let exp_lin_g = srgb_u8_to_linear(eg);
            assert!(
                (got[0] - exp_lin_r).abs() <= 2e-3 && (got[1] - exp_lin_g).abs() <= 2e-3,
                "1B sRGB decode mismatch at ({x},{y}): got=({}, {}) exp=({exp_lin_r}, {exp_lin_g})",
                got[0],
                got[1]
            );
            assert_eq!(
                got[2] as u32,
                u32::from(er),
                "1B UINT R mismatch at ({x},{y})"
            );
            assert_eq!(
                got[3] as u32,
                u32::from(eb),
                "1B UINT B mismatch at ({x},{y})"
            );
        }
    }

    // Verify 1C: R32_TYPELESS D32_FLOAT -> R32_FLOAT SRV
    let rb_depth = find_rb(&res.readback_buffers, RB_DEPTH_VERIFY);
    for y in 0..32u32 {
        for x in 0..32u32 {
            let got = read_f32x4(rb_depth, pitch_32_f32x4 as usize, x, y);
            let exp = if x < 16 { 0.25 } else { 0.75 };
            assert!(
                (got[0] - exp).abs() <= 1e-5 && (got[1] - exp).abs() <= 1e-5,
                "1C R32_TYPELESS depth mismatch at ({x},{y}): got={got:?} exp={exp}"
            );
        }
    }

    // Verify 1D-1: BC3_UNORM decoded RGB+Alpha across all 64x64 pixels
    let rb_bc3 = find_rb(&res.readback_buffers, RB_BC3_DECODE);
    for y in 0..64u32 {
        for x in 0..64u32 {
            let got = read_f32x4(rb_bc3, pitch_64_f32x4 as usize, x, y);
            let exp: [f32; 4] = match (x < 32, y < 32) {
                (true, true) => [1.0, 0.0, 0.0, 1.0],
                (false, true) => [0.0, 1.0, 0.0, 192.0 / 255.0],
                (true, false) => [0.0, 0.0, 1.0, 128.0 / 255.0],
                (false, false) => [1.0, 1.0, 0.0, 64.0 / 255.0],
            };
            for c in 0..4 {
                assert!(
                    (got[c] - exp[c]).abs() <= 1.0 / 255.0 + 1e-4,
                    "1D BC3_UNORM decode mismatch at ({x},{y}) ch={c}: got={got:?} exp={exp:?}"
                );
            }
        }
    }

    // Verify 1D-2: Reverse CopyTextureToTextureRegion (BC3_TYPELESS Q3 -> 8x8 R32G32B32A32_UINT)
    let rb_rev = find_rb(&res.readback_buffers, RB_BC3_REV_UINT);
    let exp_q3_block = [
        64u32 | (64u32 << 8),
        0u32,
        0xFFE0u32 | (0xFFE0u32 << 16),
        0u32,
    ];
    for by in 0..8u32 {
        for bx in 0..8u32 {
            let got = read_u32x4(rb_rev, pitch_8_u32x4 as usize, bx, by);
            assert_eq!(
                got, exp_q3_block,
                "1D reverse BC3->UINT region copy mismatch at block ({bx},{by})"
            );
        }
    }

    // Verify 1D-3: Block-texel view (BC3_TYPELESS viewed directly as R32G32B32A32_UINT SRV)
    let rb_bview = find_rb(&res.readback_buffers, RB_BC3_BVIEW);
    for by in 0..16u32 {
        for bx in 0..16u32 {
            let off = ((by * 16 + bx) * 16) as usize;
            let got = [
                u32::from_le_bytes(rb_bview[off..off + 4].try_into().unwrap()),
                u32::from_le_bytes(rb_bview[off + 4..off + 8].try_into().unwrap()),
                u32::from_le_bytes(rb_bview[off + 8..off + 12].try_into().unwrap()),
                u32::from_le_bytes(rb_bview[off + 12..off + 16].try_into().unwrap()),
            ];
            let (a0, rgb565): (u32, u32) = match (bx < 8, by < 8) {
                (true, true) => (255, 0xF800),
                (false, true) => (192, 0x07E0),
                (true, false) => (128, 0x001F),
                (false, false) => (64, 0xFFE0),
            };
            let exp = [a0 | (a0 << 8), 0, rgb565 | (rgb565 << 16), 0];
            assert_eq!(
                got, exp,
                "1D block-texel view SRV mismatch at block ({bx},{by})"
            );
        }
    }

    eprintln!(
        "[entry768 PASS] typeless_bc3 ({}): rgba32_uav_to_srv=256/256 rgba8_srgb_uint=1024/1024 r32_depth_srv=1024/1024 bc3_decode=4096/4096 bc3_rev_copy=64/64 bc3_block_view=256/256",
        caps.device_name
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    assert_zero_leak_teardown(&mut exec, &all_ids, "typeless_bc3");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Signed BaseVertex (+ and -), StartIndex, StartInstance + Indirect Count
// ============================================================================

#[test]
fn entry768_signed_basevertex_start_offsets_and_indirect_count() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("basevertex_indirect") else {
        return;
    };

    const VS_SRC: &str = r#"
struct VsIn {
    float4 pos       : POSITION;
    float4 color     : COLOR0;
    float4 inst_tint : COLOR1;
    uint   iid       : SV_InstanceID;
    uint   vid       : SV_VertexID;
};
struct VsOut {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};
VsOut main(VsIn v) {
    VsOut o;
    float y_shift = (v.inst_tint.w > 0.5) ? (-0.5 * float(v.iid)) : 0.0;
    o.pos = float4(v.pos.x, v.pos.y + y_shift, 0.5, 1.0);
    float vid_ok = (v.vid < 16u) ? 1.0 : 0.0;
    o.color = float4(v.color.rgb * v.inst_tint.rgb, vid_ok);
    return o;
}
"#;
    const PS_SRC: &str = r#"
struct PsIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};
float4 main(PsIn i) : SV_Target {
    return i.color;
}
"#;

    // Compute shader writes 4 DrawIndexedIndirect records (20 bytes each = 5 uints) + count = 1.
    // Record 0: Q3 using NEGATIVE vertexOffset = -200, firstIndex = 18, firstInstance = 6!
    // Records 1..3: trap draws using firstInstance = 7 (magenta) over Q0..Q2; MUST be skipped by count = 1.
    const INDIRECT_GEN_CS: &str = r#"
RWByteAddressBuffer uArgs  : register(u0);
RWByteAddressBuffer uCount : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    // Record 0 (offset 0): indexCount=6, instanceCount=1, firstIndex=18, vertexOffset=-200, firstInstance=6
    uArgs.Store(0,  6u);
    uArgs.Store(4,  1u);
    uArgs.Store(8,  18u);
    uArgs.Store(12, asuint(-200));
    uArgs.Store(16, 6u);
    // Trap records 1..3 (must not execute because count = 1)
    uArgs.Store(20, 6u); uArgs.Store(24, 1u); uArgs.Store(28, 0u);  uArgs.Store(32, 4u);            uArgs.Store(36, 7u);
    uArgs.Store(40, 6u); uArgs.Store(44, 1u); uArgs.Store(48, 6u);  uArgs.Store(52, asuint(-100));  uArgs.Store(56, 7u);
    uArgs.Store(60, 6u); uArgs.Store(64, 1u); uArgs.Store(68, 12u); uArgs.Store(72, 12u);           uArgs.Store(76, 7u);
    uCount.Store(0, 1u);
}
"#;

    let (vs_spv, vs_b) = compile_hlsl(VS_SRC, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl(PS_SRC, "main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (cs_spv, cs_b) = compile_hlsl(INDIRECT_GEN_CS, "main", "cs_5_0", 0);

    // Build shared Vertex Buffer (16 vertices * 32 bytes = 512 bytes):
    // [0..4)  = Q3 (bottom-right: x in [0, 1], y in [-1, 0])  color = (1, 1, 1)
    // [4..8)  = Q0 top half (top-left: x in [-1, 0], y in [0.5, 1.0]) color = (1, 1, 1)
    //           instance 1 shifts y by -0.5 -> covers [0.0, 0.5]!
    // [8..12) = Q1 (top-right: x in [0, 1], y in [0, 1])      color = (1, 1, 1)
    // [12..16)= Q2 (bottom-left: x in [-1, 0], y in [-1, 0])  color = (1, 1, 1)
    let mut vb_bytes = Vec::with_capacity(16 * 32);
    let mut push_quad = |x0: f32, x1: f32, y0: f32, y1: f32, rgb: [f32; 3]| {
        let verts = [
            [x0, y0, 0.5, 1.0],
            [x1, y0, 0.5, 1.0],
            [x1, y1, 0.5, 1.0],
            [x0, y1, 0.5, 1.0],
        ];
        for p in verts {
            for f in p {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
            for f in [rgb[0], rgb[1], rgb[2], 1.0] {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
    };
    push_quad(0.0, 1.0, -1.0, 0.0, [1.0, 1.0, 1.0]); // [0..4): Q3
    push_quad(-1.0, 0.0, 0.5, 1.0, [1.0, 1.0, 1.0]); // [4..8): Q0 (2 instanced stripes)
    push_quad(0.0, 1.0, 0.0, 1.0, [1.0, 1.0, 1.0]); // [8..12): Q1
    push_quad(-1.0, 0.0, -1.0, 0.0, [1.0, 1.0, 1.0]); // [12..16): Q2

    // Instance palette VB (slot 1, 8 entries * 16 bytes = 128 bytes):
    // w > 0.5 enables the -0.5 * SV_InstanceID vertical stripe shift (used by Q0 instances 1 & 2)
    let inst_tints: [[f32; 4]; 8] = [
        [0.0, 0.0, 0.0, 0.0], // 0: unused sentinel
        [1.0, 0.0, 0.0, 1.0], // 1: Q0 inst 0 -> Red
        [1.0, 0.5, 0.0, 1.0], // 2: Q0 inst 1 -> Orange
        [0.0, 1.0, 0.0, 0.0], // 3: Q1 (BaseVertex = -100) -> Green
        [0.0, 0.0, 0.0, 0.0], // 4: unused sentinel
        [0.0, 0.0, 1.0, 0.0], // 5: Q2 (BaseVertex = +12) -> Blue
        [0.0, 1.0, 1.0, 0.0], // 6: Q3 (Indirect BaseVertex = -200) -> Cyan
        [1.0, 0.0, 1.0, 0.0], // 7: Trap magenta (must never appear!)
    ];
    let mut inst_vb_bytes = Vec::with_capacity(8 * 16);
    for t in inst_tints {
        for f in t {
            inst_vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }

    // Shared Index Buffer (24 u32 indices = 96 bytes):
    let indices: [u32; 24] = [
        0, 1, 2, 0, 2, 3, // [0..6):  + BaseVertex(+4)   -> [4..8)   (Q0)
        108, 109, 110, 108, 110, 111, // [6..12): + BaseVertex(-100) -> [8..12)  (Q1)
        0, 1, 2, 0, 2, 3, // [12..18):+ BaseVertex(+12)  -> [12..16) (Q2)
        200, 201, 202, 200, 202, 203, // [18..24):+ BaseVertex(-200) -> [0..4)   (Q3 indirect)
    ];
    let mut ib_bytes = Vec::with_capacity(indices.len() * 4);
    for idx in indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    const VB_MESH: u64 = 201;
    const VB_INST: u64 = 202;
    const IB_SHARED: u64 = 203;
    const BUF_ARGS: u64 = 204;
    const BUF_COUNT: u64 = 205;
    const RT_OUT: u64 = 206;
    const RB_OUT: u64 = 207;

    let pitch = aligned_pitch(64 * 4);
    let resources = vec![
        make_buffer_spec(VB_MESH, vb_bytes.len() as u64, true, false),
        make_buffer_spec(VB_INST, inst_vb_bytes.len() as u64, true, false),
        make_buffer_spec(IB_SHARED, ib_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_ARGS, 256, false, false),
        make_buffer_spec(BUF_COUNT, 64, false, false),
        make_tex2d_spec(RT_OUT, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_OUT, u64::from(pitch * 64), false, true),
    ];
    let uploads: Vec<(u64, &[u8])> = vec![
        (VB_MESH, &vb_bytes),
        (VB_INST, &inst_vb_bytes),
        (IB_SHARED, &ib_bytes),
    ];

    const PSO_CS_GEN: u64 = 20;
    const PSO_GFX: u64 = 21;

    let compute_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_CS_GEN,
        cs_spirv: cs_spv,
        bindings: cs_b.clone(),
    }];

    let mut gfx_bindings = vs_b;
    gfx_bindings.extend(ps_b);
    let mut pso_gfx = make_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        gfx_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    pso_gfx.vs_inputs = vec![
        ("POSITION".to_owned(), 0, 0),
        ("COLOR".to_owned(), 0, 1),
        ("COLOR".to_owned(), 1, 2),
    ];
    pso_gfx.input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 16,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3d12ExecInputElement {
            semantic_name: "COLOR".to_owned(),
            semantic_index: 1,
            dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: 1,
            instance_data_step_rate: 1,
        },
    ];

    let cs_u0 = find_binding(&cs_b, 4, 0);
    let cs_u1 = find_binding(&cs_b, 4, 1);

    let cmds = vec![
        // Compute writes indirect args + count = 1
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_GEN,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs_u0,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_ARGS,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs_u1,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_COUNT,
                        offset: 0,
                        size: 64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            BUF_COUNT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 64, 64]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_MESH, 0, 32), (VB_INST, 0, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_SHARED, 0, DXGI_FORMAT_R32_UINT))),
        // Q0: positive BaseVertex = +4, StartIndex = 0, StartInstance = 1, InstanceCount = 2
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 2,
            first_index: 0,
            vertex_offset: 4,
            first_instance: 1,
        },
        // Q1: NEGATIVE BaseVertex = -100, StartIndex = 6, StartInstance = 3
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 6,
            vertex_offset: -100,
            first_instance: 3,
        },
        // Q2: positive BaseVertex = +12, StartIndex = 12, StartInstance = 5
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 12,
            vertex_offset: 12,
            first_instance: 5,
        },
        // Q3: GPU-computed DrawIndexedIndirect with count buffer (count=1, vertexOffset=-200)
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            arg_buf_id: BUF_ARGS,
            arg_offset: 0,
            count_buf_id: Some(BUF_COUNT),
            count_offset: 0,
            max_count: 4,
            stride: 20,
        },
        barrier_cmd(
            RT_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_OUT,
            dst_offset: 0,
            row_pitch: pitch,
            width: 64,
            height: 64,
            src_tex_id: RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(RB_OUT, (pitch * 64) as usize)],
            &[pso_gfx],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("execute_batch(basevertex_indirect)");

    let rb = find_rb(&res.readback_buffers, RB_OUT);
    let mut counts = [0u32; 5];
    for y in 0..64u32 {
        for x in 0..64u32 {
            let px = read_rgba8(rb, pitch as usize, x, y);
            let (exp, bucket): ([u8; 4], usize) = match (x < 32, y < 32) {
                (true, true) => {
                    if y < 16 {
                        ([255, 0, 0, 255], 0) // Q0 inst 0: Red
                    } else {
                        ([255, 128, 0, 255], 1) // Q0 inst 1: Orange
                    }
                }
                (false, true) => ([0, 255, 0, 255], 2), // Q1 (BaseVertex=-100): Green
                (true, false) => ([0, 0, 255, 255], 3), // Q2 (BaseVertex=+12): Blue
                (false, false) => ([0, 255, 255, 255], 4), // Q3 (Indirect -200, count=1): Cyan
            };
            for c in 0..4 {
                assert!(
                    px[c].abs_diff(exp[c]) <= 1,
                    "basevertex_indirect mismatch at ({x},{y}): got={px:?} exp={exp:?}"
                );
            }
            counts[bucket] += 1;
        }
    }
    assert_eq!(counts, [512, 512, 1024, 1024, 1024]);

    eprintln!(
        "[entry768 PASS] basevertex_indirect ({}): q0_pos4_inst0=512 q0_pos4_inst1=512 q1_neg100=1024 q2_pos12=1024 q3_indirect_neg200=1024",
        caps.device_name
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    assert_zero_leak_teardown(&mut exec, &all_ids, "basevertex_indirect");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Reusable Secondary Command Buffer Bundle Replay + Dynamic State Isolation
// ============================================================================

#[test]
fn entry768_secondary_bundle_replay_and_dynamic_state_isolation() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("secondary_bundle_isolation") else {
        return;
    };

    const QUAD_VS: &str = r#"
struct VsIn {
    float4 pos : POSITION;
};
float4 main(VsIn v) : SV_Position {
    return v.pos;
}
"#;
    const WHITE_PS: &str = r#"
float4 main(float4 pos : SV_Position) : SV_Target {
    return float4(1.0, 1.0, 1.0, 1.0);
}
"#;
    const MASK_PS: &str = r#"
void main(float4 pos : SV_Position) {}
"#;

    let (vs_spv, vs_b) = compile_hlsl(QUAD_VS, "main", "vs_5_0", 0);
    let (white_ps_spv, white_ps_b) =
        compile_hlsl(WHITE_PS, "main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);
    let (mask_ps_spv, mask_ps_b) = compile_hlsl(MASK_PS, "main", "ps_5_0", PS_SPIRV_BINDING_OFFSET);

    // Fullscreen quad VB (4 vertices * 16 bytes) + IB (6 u32 indices)
    let verts: [[f32; 4]; 4] = [
        [-1.0, -1.0, 0.5, 1.0],
        [1.0, -1.0, 0.5, 1.0],
        [1.0, 1.0, 0.5, 1.0],
        [-1.0, 1.0, 0.5, 1.0],
    ];
    let mut vb_bytes = Vec::with_capacity(64);
    for v in verts {
        for f in v {
            vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let mut ib_bytes = Vec::with_capacity(24);
    for idx in indices {
        ib_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    const VB_QUAD: u64 = 301;
    const IB_QUAD: u64 = 302;
    const RT_OUT: u64 = 303;
    const DS_MASK: u64 = 304;
    const RB_OUT: u64 = 305;

    let pitch = aligned_pitch(64 * 4);
    let resources = vec![
        make_buffer_spec(VB_QUAD, vb_bytes.len() as u64, true, false),
        make_buffer_spec(IB_QUAD, ib_bytes.len() as u64, true, false),
        make_tex2d_spec(RT_OUT, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(DS_MASK, 64, 64, DXGI_FORMAT_D24_UNORM_S8_UINT, true, false),
        make_buffer_spec(RB_OUT, u64::from(pitch * 64), false, true),
    ];
    let uploads: Vec<(u64, &[u8])> = vec![(VB_QUAD, &vb_bytes), (IB_QUAD, &ib_bytes)];

    const PSO_STENCIL_MASK: u64 = 30;
    const PSO_BUNDLE_BLEND: u64 = 31;

    let input_elems = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    // PSO 1: Writes StencilRef into DSV without modifying color
    let mut mask_bindings = vs_b.clone();
    mask_bindings.extend(mask_ps_b);
    let mut pso_mask = make_gfx_pso(
        PSO_STENCIL_MASK,
        vs_spv.clone(),
        mask_ps_spv,
        mask_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_mask.vs_inputs = vec![("POSITION".to_owned(), 0, 0)];
    pso_mask.input_elements = input_elems.clone();
    pso_mask.depth_enable = false;
    pso_mask.depth_write = false;
    pso_mask.write_mask[0] = 0; // Color write disabled during stencil mask pass
    pso_mask.stencil_enable = true;
    pso_mask.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_mask.back_stencil = pso_mask.front_stencil;

    // PSO 2: Stencil EQUAL + BLEND_FACTOR / INV_BLEND_FACTOR blending
    let mut blend_bindings = vs_b;
    blend_bindings.extend(white_ps_b);
    let mut pso_blend = make_gfx_pso(
        PSO_BUNDLE_BLEND,
        vs_spv,
        white_ps_spv,
        blend_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
    );
    pso_blend.vs_inputs = vec![("POSITION".to_owned(), 0, 0)];
    pso_blend.input_elements = input_elems;
    pso_blend.depth_enable = false;
    pso_blend.depth_write = false;
    pso_blend.stencil_enable = true;
    pso_blend.front_stencil = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    pso_blend.back_stencil = pso_blend.front_stencil;
    pso_blend.blend_enable[0] = true;
    pso_blend.src_blend[0] = D3D12_BLEND_BLEND_FACTOR;
    pso_blend.dst_blend[0] = D3D12_BLEND_INV_BLEND_FACTOR;
    pso_blend.src_blend_alpha[0] = D3D12_BLEND_ONE;
    pso_blend.dst_blend_alpha[0] = D3D12_BLEND_ZERO;

    // One reusable secondary command bundle: draws the indexed fullscreen quad inheriting
    // primary viewport, scissor, stencil ref, and blend factor.
    let reusable_bundle = vec![D3d12ExecCommand::DrawIndexedInstanced {
        pso_id: PSO_BUNDLE_BLEND,
        bindings: Vec::new(),
        index_count: 6,
        instance_count: 1,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    }];

    struct TileConfig {
        vp: [f32; 6],
        mask_sc: [i32; 4],
        draw_sc: [i32; 4],
        sref: u32,
        bf: [f32; 4],
    }

    // Background clear: (0.2, 0.2, 0.2, 1.0) -> byte ~51.
    // Blended output = blend_factor * 1.0 + (1 - blend_factor) * 0.2
    let tile_configs = [
        TileConfig {
            vp: [0.0, 0.0, 32.0, 32.0, 0.0, 1.0],
            mask_sc: [4, 4, 28, 28],
            draw_sc: [6, 6, 26, 26],
            sref: 0x11,
            bf: [1.0, 0.0, 0.0, 1.0],
        },
        TileConfig {
            vp: [32.0, 0.0, 32.0, 32.0, 0.0, 1.0],
            mask_sc: [36, 4, 60, 28],
            draw_sc: [38, 6, 58, 26],
            sref: 0x22,
            bf: [0.0, 1.0, 0.0, 1.0],
        },
        TileConfig {
            vp: [0.0, 32.0, 32.0, 32.0, 0.0, 1.0],
            mask_sc: [4, 36, 28, 60],
            draw_sc: [6, 38, 26, 58],
            sref: 0x33,
            bf: [0.0, 0.0, 1.0, 1.0],
        },
        TileConfig {
            vp: [32.0, 32.0, 32.0, 32.0, 0.0, 1.0],
            mask_sc: [36, 36, 60, 60],
            draw_sc: [38, 38, 58, 58],
            sref: 0x44,
            bf: [1.0, 1.0, 0.0, 1.0],
        },
    ];

    let mut cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.2, 0.2, 0.2, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DS_MASK,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH_STENCIL,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_OUT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DS_MASK, 0)),
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_QUAD, 0, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_QUAD, 0, DXGI_FORMAT_R32_UINT))),
    ];

    // Pass 1: Stamp 4 distinct stencil ref masks into the 4 quadrant inner boxes
    for tc in &tile_configs {
        cmds.push(D3d12ExecCommand::SetViewports(vec![tc.vp]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![tc.mask_sc]));
        cmds.push(D3d12ExecCommand::SetStencilRef(tc.sref));
        cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_STENCIL_MASK,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        });
    }

    // Pass 2: Replay the exact same ExecuteBundle 4 times with isolated dynamic state
    for tc in &tile_configs {
        cmds.push(D3d12ExecCommand::SetViewports(vec![tc.vp]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![tc.draw_sc]));
        cmds.push(D3d12ExecCommand::SetStencilRef(tc.sref));
        cmds.push(D3d12ExecCommand::SetBlendFactor(tc.bf));
        cmds.push(D3d12ExecCommand::ExecuteBundle(reusable_bundle.clone()));
    }

    // Pass 3: Post-bundle primary draw in center [28..36, 28..36] (where stencil == 0)
    // proving primary dynamic state is cleanly restored after secondary CB replay.
    let center_bf = [0.5_f32, 0.5, 1.0, 1.0];
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, 64.0, 64.0, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[28, 28, 36, 36]]));
    cmds.push(D3d12ExecCommand::SetStencilRef(0x00));
    cmds.push(D3d12ExecCommand::SetBlendFactor(center_bf));
    cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
        pso_id: PSO_BUNDLE_BLEND,
        bindings: Vec::new(),
        index_count: 6,
        instance_count: 1,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    });

    cmds.push(barrier_cmd(
        RT_OUT,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: RB_OUT,
        dst_offset: 0,
        row_pitch: pitch,
        width: 64,
        height: 64,
        src_tex_id: RT_OUT,
        src_mip: 0,
        src_array_slice: 0,
    });

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(RB_OUT, (pitch * 64) as usize)],
            &[pso_mask, pso_blend],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch(secondary_bundle_isolation)");

    let blend_u8 = |bf: [f32; 4]| -> [u8; 4] {
        let ch = |f: f32| ((f + (1.0 - f) * 0.2) * 255.0).round() as u8;
        [ch(bf[0]), ch(bf[1]), ch(bf[2]), 255]
    };
    let bg_px: [u8; 4] = [51, 51, 51, 255];
    let tile_px = [
        blend_u8(tile_configs[0].bf),
        blend_u8(tile_configs[1].bf),
        blend_u8(tile_configs[2].bf),
        blend_u8(tile_configs[3].bf),
    ];
    let center_px = blend_u8(center_bf);

    let rb = find_rb(&res.readback_buffers, RB_OUT);
    let mut tile_hits = [0u32; 4];
    let mut center_hits = 0u32;
    let mut bg_hits = 0u32;
    for y in 0..64u32 {
        for x in 0..64u32 {
            let px = read_rgba8(rb, pitch as usize, x, y);
            let exp = if (6..26).contains(&x) && (6..26).contains(&y) {
                tile_hits[0] += 1;
                tile_px[0]
            } else if (38..58).contains(&x) && (6..26).contains(&y) {
                tile_hits[1] += 1;
                tile_px[1]
            } else if (6..26).contains(&x) && (38..58).contains(&y) {
                tile_hits[2] += 1;
                tile_px[2]
            } else if (38..58).contains(&x) && (38..58).contains(&y) {
                tile_hits[3] += 1;
                tile_px[3]
            } else if (28..36).contains(&x) && (28..36).contains(&y) {
                center_hits += 1;
                center_px
            } else {
                bg_hits += 1;
                bg_px
            };
            for c in 0..4 {
                assert!(
                    px[c].abs_diff(exp[c]) <= 1,
                    "bundle isolation mismatch at ({x},{y}): got={px:?} exp={exp:?}"
                );
            }
        }
    }
    assert_eq!(tile_hits, [400, 400, 400, 400]);
    assert_eq!(center_hits, 64);
    assert_eq!(bg_hits, 4096 - 1600 - 64);

    eprintln!(
        "[entry768 PASS] secondary_bundle_isolation ({}): tiles={tile_hits:?} center_primary_restore={center_hits} bg_unbled={bg_hits}",
        caps.device_name
    );

    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    assert_zero_leak_teardown(&mut exec, &all_ids, "secondary_bundle_isolation");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
