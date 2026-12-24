//! Entry #777: Dual-adapter AAA Frame-Graph & MT Recording GPU verification
//! (RTX 4060 Ti + WSL Lavapipe, advances #84):
//!
//! 1. **5-Pass Deferred PBR + Compute Tile Light-Culling + HDR Bloom + ACES Tone-Map Frame Graph:**
//!    - Pass 1: Graphics geometry pass writing 3 MRT G-Buffer targets
//!      (Albedo `R8G8B8A8_UNORM`, Normal `R16G16B16A16_FLOAT`, Roughness/Metal `R8G8B8A8_UNORM`)
//!      plus `D32_FLOAT` Depth (`64x64`).
//!    - Pass 2: Compute tile light-culling (`8x8` tiles = 64 tiles) reading Depth SRV (`R32_FLOAT`)
//!      and 32 dynamic point lights, computing groupshared tile `[minZ, maxZ]` depth bounds with
//!      `InterlockedMin`/`InterlockedMax`, and writing per-tile culled light lists into
//!      `RWStructuredBuffer<uint>`.
//!    - Pass 3: Compute Deferred PBR lighting reading all 3 G-Buffer SRVs, Depth SRV, lights, and
//!      per-tile light lists, evaluating Cook-Torrance GGX PBR into `R16G16B16A16_FLOAT` HDR UAV.
//!    - Pass 4: Compute HDR bright-pass + separable 5-tap Gaussian blur (horizontal + vertical) into
//!      half-res (`32x32`) `R16G16B16A16_FLOAT` bloom targets.
//!    - Pass 5: Graphics ACES filmic tone-map + linear-upsampled bloom composite into
//!      `R8G8B8A8_UNORM_SRGB` output target.
//!    - Verifies per-tile light culling counts, bright hero region, non-zero bloom halo in unlit
//!      adjacent border, lit metallic and matte regions, untouched dark void, and cross-adapter
//!      RTX 4060 Ti vs Lavapipe parity.
//!
//! 2. **32-Texture Bindless Material Array + Single `ExecuteIndirect` 32-Draw Scene:**
//!    - Uploads 32 distinct `2x2` `R8G8B8A8_UNORM` checkerboard textures into a bindless
//!      `Texture2D<float4> gMaterials[32]` descriptor array.
//!    - Populates a 32-draw multi-argument indirect command buffer (`stride = 64`, VS tile xform
//!      root constants + PS permuted `material_id` root constants + `DrawIndexedInstanced`).
//!    - Executes all 32 draws in a single `ExecuteIndirect` call using `NonUniformResourceIndex`
//!      sampling across an `8x4` tile grid (`128x64`) and verifies all `8192/8192` pixels bit-exact.
//!
//! 3. **4-Thread Concurrent Command-List Recording + Deterministic Batched `ExecuteCommandLists`:**
//!    - Spawns 4 OS threads synchronized at a `Barrier(4)` that concurrently record 4 independent
//!      quadrant command lists (`16` sub-tile draws total, zero shared mutable state).
//!    - Joins and submits all command lists in one batched `execute_command_lists` call, verifies
//!      all `4096/4096` pixels bit-exact, and asserts zero leaked slabs/resources/descriptors on
//!      teardown (`active_slabs=0`, `resident_bytes=0`, `pending_res=0`, `pending_slabs=0`,
//!      `tracked=0`, `recycled=(0, 0)`) across all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecIndirectArg, D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, ShaderStage,
};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry777")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry777_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry777 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry777] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry777 skip] {label}: executor init failed ({e:?})");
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

fn pad_rows_to_256(pixels: &[u8], width: u32, height: u32, bpp: u32) -> (Vec<u8>, u32) {
    let row_bytes = (width * bpp) as usize;
    let pitch = aligned_pitch(width * bpp);
    let mut out = vec![0u8; (pitch * height) as usize];
    for y in 0..height as usize {
        let src = &pixels[y * row_bytes..(y + 1) * row_bytes];
        let dst = &mut out[y * pitch as usize..y * pitch as usize + row_bytes];
        dst.copy_from_slice(src);
    }
    (out, pitch)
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

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_formats: [u32; 8],
    num_rts: u32,
    dsv_format: u32,
    depth_enable: bool,
    depth_write: bool,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings,
        vs_inputs,
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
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

fn sampler_binding(filter: u32, address_mode: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::Sampler {
        filter,
        address_u: address_mode,
        address_v: address_mode,
        address_w: address_mode,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        custom_border_rgba: None,
        min_lod: 0.0,
        max_lod: 0.0,
    }
}

fn tex2d_srv(resource_id: u64, dxgi_format: u32) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::TextureSrv {
        resource_id,
        most_detailed_mip: 0,
        mip_levels: 1,
        dxgi_format,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        first_array_slice: 0,
        array_size: 1,
    }
}

fn tex2d_uav(resource_id: u64) -> D3d12ExecResolvedBinding {
    D3d12ExecResolvedBinding::StorageImage {
        resource_id,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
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

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry777 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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
// Test 1: 5-Pass Deferred PBR + Compute Tile Light-Culling + HDR Bloom + ACES
// ============================================================================

#[test]
fn entry777_5pass_deferred_pbr_tile_cull_bloom_aces_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("deferred_pbr_5pass") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const HALF_W: u32 = W / 2;
    const HALF_H: u32 = H / 2;
    const TILES_X: u32 = W / 8;
    const TILES_Y: u32 = H / 8;
    const NUM_TILES: u32 = TILES_X * TILES_Y;
    const NUM_LIGHTS: u32 = 32;
    const TILE_STRIDE_U32: u32 = 33; // [count, idx0..idx31]

    // Pass 1: Geometry pass writing 3 MRT G-Buffer targets + D32_FLOAT Depth.
    const GBUF_VS: &str = r#"
struct VsIn {
    float3 pos : POSITION;
    float3 nrm : NORMAL;
    float4 alb : COLOR;
    float2 rm  : TEXCOORD;
};
struct VsOut {
    float4 pos : SV_Position;
    float3 nrm : TEXCOORD0;
    float4 alb : TEXCOORD1;
    float2 rm  : TEXCOORD2;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos, 1.0);
    o.nrm = input.nrm;
    o.alb = input.alb;
    o.rm  = input.rm;
    return o;
}
"#;

    const GBUF_PS: &str = r#"
struct PsIn {
    float4 pos : SV_Position;
    float3 nrm : TEXCOORD0;
    float4 alb : TEXCOORD1;
    float2 rm  : TEXCOORD2;
};
struct GBufferOut {
    float4 albedo      : SV_Target0;
    float4 normal      : SV_Target1;
    float4 rough_metal : SV_Target2;
};
GBufferOut main(PsIn input) {
    GBufferOut o;
    o.albedo = float4(input.alb.rgb, 1.0);
    o.normal = float4(normalize(input.nrm), 1.0);
    o.rough_metal = float4(input.rm.x, input.rm.y, 0.0, 1.0);
    return o;
}
"#;

    // Pass 2: Compute tile light-culling reading Depth SRV + 32 dynamic point lights
    // with groupshared tile [minZ, maxZ] bounds -> RWStructuredBuffer<uint> tile lists.
    const TILE_CULL_CS: &str = r#"
struct PointLight {
    float4 pos_radius;      // xy = pixel coords [0..64], z = depth [0..1], w = xy radius in pixels
    float4 color_intensity; // rgb = linear color, w = intensity
};

Texture2D<float> gDepth : register(t0);
StructuredBuffer<PointLight> gLights : register(t1);
RWStructuredBuffer<uint> gTileLists : register(u0);

groupshared uint gs_min_z;
groupshared uint gs_max_z;
groupshared uint gs_count;
groupshared uint gs_indices[32];

[numthreads(8, 8, 1)]
void main(
    uint3 dtid : SV_DispatchThreadID,
    uint3 gid  : SV_GroupID,
    uint  gi   : SV_GroupIndex
) {
    if (gi == 0u) {
        gs_min_z = 0xFFFFFFFFu;
        gs_max_z = 0u;
        gs_count = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    float d = gDepth.Load(int3(dtid.xy, 0));
    if (d < 0.999) {
        uint z_bits = asuint(d);
        InterlockedMin(gs_min_z, z_bits);
        InterlockedMax(gs_max_z, z_bits);
    }
    GroupMemoryBarrierWithGroupSync();

    bool has_geom = (gs_min_z <= gs_max_z);
    float min_z = has_geom ? asfloat(gs_min_z) : 1.0;
    float max_z = has_geom ? asfloat(gs_max_z) : 0.0;

    float2 tile_min = float2(gid.xy) * 8.0;
    float2 tile_max = tile_min + float2(8.0, 8.0);

    if (gi < 32u && has_geom) {
        PointLight l = gLights[gi];
        float2 closest = clamp(l.pos_radius.xy, tile_min, tile_max);
        float2 delta = l.pos_radius.xy - closest;
        float dist_sq = dot(delta, delta);
        float r = l.pos_radius.w;
        float z_range = 0.12;
        bool xy_hit = (dist_sq <= r * r);
        bool z_hit = (l.pos_radius.z + z_range >= min_z) && (l.pos_radius.z - z_range <= max_z);
        if (xy_hit && z_hit) {
            uint slot = 0u;
            InterlockedAdd(gs_count, 1u, slot);
            if (slot < 32u) {
                gs_indices[slot] = gi;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint tile_idx = gid.y * 8u + gid.x;
    uint tile_base = tile_idx * 33u;
    uint final_count = min(gs_count, 32u);
    if (gi == 0u) {
        gTileLists[tile_base] = final_count;
    }
    if (gi < final_count) {
        gTileLists[tile_base + 1u + gi] = gs_indices[gi];
    }
}
"#;

    // Pass 3: Compute Deferred PBR lighting reading G-Buffer SRVs + tile lists -> RGBA16F HDR UAV.
    const DEFERRED_PBR_CS: &str = r#"
struct PointLight {
    float4 pos_radius;
    float4 color_intensity;
};

Texture2D<float4> gAlbedo     : register(t0);
Texture2D<float4> gNormal     : register(t1);
Texture2D<float4> gRoughMetal : register(t2);
Texture2D<float>  gDepth      : register(t3);
StructuredBuffer<PointLight> gLights : register(t4);
StructuredBuffer<uint> gTileLists    : register(t5);
RWTexture2D<float4> gHdrOut   : register(u0);

static const float PI = 3.14159265;

float ndf_ggx(float ndoth, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (ndoth * ndoth) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 0.0001);
}

float geom_schlick_ggx(float ndotv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 0.0001);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    float depth = gDepth.Load(int3(dtid.xy, 0));
    if (depth >= 0.999) {
        gHdrOut[dtid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float3 albedo = gAlbedo.Load(int3(dtid.xy, 0)).rgb;
    float3 N = normalize(gNormal.Load(int3(dtid.xy, 0)).xyz);
    float2 rm = gRoughMetal.Load(int3(dtid.xy, 0)).xy;
    float roughness = clamp(rm.x, 0.08, 1.0);
    float metallic = saturate(rm.y);

    float3 P = float3(float(dtid.x) + 0.5, float(dtid.y) + 0.5, depth * 64.0);
    float3 V = float3(0.0, 0.0, 1.0);
    float ndotv = max(dot(N, V), 0.001);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);

    uint tile_idx = gid.y * 8u + gid.x;
    uint tile_base = tile_idx * 33u;
    uint count = min(gTileLists[tile_base], 32u);

    float3 Lo = albedo * 0.02;
    for (uint i = 0u; i < count; i = i + 1u) {
        uint light_id = gTileLists[tile_base + 1u + i];
        PointLight l = gLights[light_id];
        float3 Lpos = float3(l.pos_radius.xy, l.pos_radius.z * 64.0 - 4.0);
        float3 to_l = Lpos - P;
        float dist = length(to_l);
        float r = max(l.pos_radius.w, 1.0);
        float norm_d = saturate(dist / r);
        float atten = (1.0 - norm_d * norm_d);
        atten = atten * atten;
        if (atten <= 0.0001) {
            continue;
        }

        // Flip Z direction so light in front of surface (smaller depth) gives positive dot(N, L).
        float3 L = normalize(float3(to_l.x, to_l.y, abs(to_l.z) + 2.0));
        float3 H = normalize(V + L);
        float ndotl = max(dot(N, L), 0.0);
        float ndoth = max(dot(N, H), 0.0);
        float hdotv = max(dot(H, V), 0.0);

        float D = ndf_ggx(ndoth, roughness);
        float G = geom_schlick_ggx(ndotv, roughness) * geom_schlick_ggx(ndotl, roughness);
        float3 F = F0 + (1.0 - F0) * pow(1.0 - hdotv, 5.0);

        float3 spec = (D * G * F) / max(4.0 * ndotv * ndotl, 0.001);
        float3 kD = (1.0 - F) * (1.0 - metallic);
        float3 radiance = l.color_intensity.rgb * (l.color_intensity.w * atten);
        Lo = Lo + (kD * albedo / PI + spec) * radiance * ndotl;
    }

    gHdrOut[dtid.xy] = float4(Lo, 1.0);
}
"#;

    // Pass 4a: Compute half-res HDR bright-pass + 5-tap horizontal Gaussian blur -> BLOOM_A (32x32).
    const BLOOM_H_CS: &str = r#"
Texture2D<float4> gHdr : register(t0);
RWTexture2D<float4> gBloomA : register(u0);

float3 sample_bright_half(int2 hc) {
    int2 c = clamp(hc, int2(0, 0), int2(31, 31));
    int2 base = c * 2;
    float3 avg = 0.25 * (
        gHdr.Load(int3(base + int2(0, 0), 0)).rgb +
        gHdr.Load(int3(base + int2(1, 0), 0)).rgb +
        gHdr.Load(int3(base + int2(0, 1), 0)).rgb +
        gHdr.Load(int3(base + int2(1, 1), 0)).rgb
    );
    return max(avg - float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0));
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    int2 p = int2(dtid.xy);
    float weights[5] = { 0.0625, 0.25, 0.375, 0.25, 0.0625 };
    float3 acc = float3(0.0, 0.0, 0.0);
    for (int dx = -2; dx <= 2; dx = dx + 1) {
        acc = acc + sample_bright_half(p + int2(dx, 0)) * weights[dx + 2];
    }
    gBloomA[dtid.xy] = float4(acc, 1.0);
}
"#;

    // Pass 4b: Compute separable 5-tap vertical Gaussian blur -> BLOOM_B (32x32).
    const BLOOM_V_CS: &str = r#"
Texture2D<float4> gBloomA : register(t0);
RWTexture2D<float4> gBloomB : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    int2 p = int2(dtid.xy);
    float weights[5] = { 0.0625, 0.25, 0.375, 0.25, 0.0625 };
    float3 acc = float3(0.0, 0.0, 0.0);
    for (int dy = -2; dy <= 2; dy = dy + 1) {
        int2 q = clamp(p + int2(0, dy), int2(0, 0), int2(31, 31));
        acc = acc + gBloomA.Load(int3(q, 0)).rgb * weights[dy + 2];
    }
    gBloomB[dtid.xy] = float4(acc, 1.0);
}
"#;

    // Pass 5: Fullscreen graphics ACES filmic tone-map + bloom composite -> RGBA8_UNORM_SRGB.
    const FULLSCREEN_VS: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    VsOut o;
    o.pos = float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    o.uv  = p;
    return o;
}
"#;

    const ACES_PS: &str = r#"
Texture2D<float4> gHdr   : register(t0);
Texture2D<float4> gBloom : register(t1);
SamplerState gLinSamp    : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float3 aces_filmic(float3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float4 main(PsIn input) : SV_Target0 {
    float3 scene = gHdr.Load(int3(int2(input.pos.xy), 0)).rgb;
    float3 bloom = gBloom.Sample(gLinSamp, input.uv).rgb;
    float3 mapped = aces_filmic(scene + bloom * 0.85);
    return float4(mapped, 1.0);
}
"#;

    let (gbuf_vs_spv, gbuf_vs_b) = compile_hlsl_stage(
        "e777_gbuf_vs",
        GBUF_VS,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (gbuf_ps_spv, gbuf_ps_b) = compile_hlsl_stage(
        "e777_gbuf_ps",
        GBUF_PS,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (cull_cs_spv, cull_cs_b) = compile_hlsl_stage(
        "e777_tile_cull_cs",
        TILE_CULL_CS,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (pbr_cs_spv, pbr_cs_b) = compile_hlsl_stage(
        "e777_deferred_pbr_cs",
        DEFERRED_PBR_CS,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (bloom_h_spv, bloom_h_b) = compile_hlsl_stage(
        "e777_bloom_h_cs",
        BLOOM_H_CS,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (bloom_v_spv, bloom_v_b) = compile_hlsl_stage(
        "e777_bloom_v_cs",
        BLOOM_V_CS,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (fs_vs_spv, fs_vs_b) = compile_hlsl_stage(
        "e777_fs_vs",
        FULLSCREEN_VS,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (aces_ps_spv, aces_ps_b) = compile_hlsl_stage(
        "e777_aces_ps",
        ACES_PS,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    // Build 3 scene quads (18 vertices, 48 bytes/vertex = 12 floats: pos3, nrm3, alb4, rm2).
    let mut vb_floats: Vec<f32> = Vec::new();
    let mut push_quad =
        |x0: u32, y0: u32, x1: u32, y1: u32, z: f32, nrm: [f32; 3], alb: [f32; 4], rm: [f32; 2]| {
            let nx0 = (x0 as f32 / W as f32) * 2.0 - 1.0;
            let nx1 = (x1 as f32 / W as f32) * 2.0 - 1.0;
            let ny0 = 1.0 - (y0 as f32 / H as f32) * 2.0;
            let ny1 = 1.0 - (y1 as f32 / H as f32) * 2.0;
            let corners = [
                [nx0, ny1, z],
                [nx0, ny0, z],
                [nx1, ny0, z],
                [nx0, ny1, z],
                [nx1, ny0, z],
                [nx1, ny1, z],
            ];
            for pos in corners {
                vb_floats.extend_from_slice(&pos);
                vb_floats.extend_from_slice(&nrm);
                vb_floats.extend_from_slice(&alb);
                vb_floats.extend_from_slice(&rm);
            }
        };
    // Quad 0 (Hero bright quad): [8..24, 8..24) at z=0.25, warm gold-white, low roughness.
    push_quad(
        8,
        8,
        24,
        24,
        0.25,
        [0.0, 0.0, 1.0],
        [0.95, 0.85, 0.70, 1.0],
        [0.25, 0.15],
    );
    // Quad 1 (Metallic blue-teal quad): [36..56, 8..24) at z=0.50, tilted normal, high metallic.
    push_quad(
        36,
        8,
        56,
        24,
        0.50,
        [0.18, 0.10, 0.98],
        [0.25, 0.75, 0.95, 1.0],
        [0.22, 0.85],
    );
    // Quad 2 (Matte green quad): [8..28, 36..56) at z=0.75, high roughness, dielectric.
    push_quad(
        8,
        36,
        28,
        56,
        0.75,
        [0.0, 0.0, 1.0],
        [0.25, 0.82, 0.35, 1.0],
        [0.85, 0.0],
    );
    let vb_bytes: Vec<u8> = vb_floats.iter().flat_map(|f| f.to_le_bytes()).collect();

    // Build 32 dynamic point lights (each 32 bytes = 8 floats).
    let mut lights_floats: Vec<f32> = Vec::with_capacity((NUM_LIGHTS * 8) as usize);
    // Light 0: Intense HDR key light directly over Hero quad (z=0.25), exceeds bloom threshold.
    lights_floats.extend_from_slice(&[16.0, 16.0, 0.25, 18.0, 1.0, 0.92, 0.78, 18.0]);
    // Light 1: Secondary HDR rim light on Hero quad (same depth band).
    lights_floats.extend_from_slice(&[14.0, 18.0, 0.27, 14.0, 1.0, 0.80, 0.55, 8.0]);
    // Light 2: Cool-white key light over Metallic blue-teal quad (z=0.50).
    lights_floats.extend_from_slice(&[46.0, 16.0, 0.50, 18.0, 0.85, 0.95, 1.0, 4.5]);
    // Light 3: Soft daylight fill over Matte green quad (z=0.75).
    lights_floats.extend_from_slice(&[18.0, 46.0, 0.75, 18.0, 0.90, 1.0, 0.85, 4.0]);
    // Lights 4..32: 28 dynamic lights placed either in far depth layers (e.g. z=0.92, culled by
    // depth bounds on quads 0/1) or in the empty void region [42..60, 42..60) so tile culling
    // rejects them on geometry tiles.
    for i in 4..NUM_LIGHTS {
        let px = 44.0 + ((i - 4) % 4) as f32 * 4.0;
        let py = 44.0 + ((i - 4) / 4) as f32 * 2.5;
        let pz = 0.05 + (i % 3) as f32 * 0.42;
        lights_floats.extend_from_slice(&[px, py, pz, 6.0, 1.0, 0.3, 0.3, 2.0]);
    }
    let lights_bytes: Vec<u8> = lights_floats.iter().flat_map(|f| f.to_le_bytes()).collect();

    const VB_ID: u64 = 777_101;
    const LIGHTS_ID: u64 = 777_102;
    const GBUF_ALB_ID: u64 = 777_103;
    const GBUF_NRM_ID: u64 = 777_104;
    const GBUF_RM_ID: u64 = 777_105;
    const GBUF_DEPTH_ID: u64 = 777_106;
    const TILE_LISTS_ID: u64 = 777_107;
    const HDR_TEX_ID: u64 = 777_108;
    const BLOOM_A_ID: u64 = 777_109;
    const BLOOM_B_ID: u64 = 777_110;
    const FINAL_SRGB_ID: u64 = 777_111;
    const RB_FINAL_ID: u64 = 777_112;
    const RB_TILES_ID: u64 = 777_113;

    let all_ids = [
        VB_ID,
        LIGHTS_ID,
        GBUF_ALB_ID,
        GBUF_NRM_ID,
        GBUF_RM_ID,
        GBUF_DEPTH_ID,
        TILE_LISTS_ID,
        HDR_TEX_ID,
        BLOOM_A_ID,
        BLOOM_B_ID,
        FINAL_SRGB_ID,
        RB_FINAL_ID,
        RB_TILES_ID,
    ];

    let final_pitch = aligned_pitch(W * 4);
    let final_rb_bytes = u64::from(final_pitch) * u64::from(H);
    let tile_lists_bytes = u64::from(NUM_TILES * TILE_STRIDE_U32 * 4);

    let resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(LIGHTS_ID, lights_bytes.len() as u64, true, false),
        make_tex2d_spec(GBUF_ALB_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(
            GBUF_NRM_ID,
            W,
            H,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
        ),
        make_tex2d_spec(GBUF_RM_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(GBUF_DEPTH_ID, W, H, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(TILE_LISTS_ID, tile_lists_bytes, false, false),
        make_tex2d_spec(
            HDR_TEX_ID,
            W,
            H,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            BLOOM_A_ID,
            HALF_W,
            HALF_H,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            BLOOM_B_ID,
            HALF_W,
            HALF_H,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            false,
        ),
        make_tex2d_spec(
            FINAL_SRGB_ID,
            W,
            H,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            false,
            true,
        ),
        make_buffer_spec(RB_FINAL_ID, final_rb_bytes, false, true),
        make_buffer_spec(RB_TILES_ID, tile_lists_bytes, false, true),
    ];

    const PSO_GBUF: u64 = 777_150;
    const PSO_CULL: u64 = 777_151;
    const PSO_PBR: u64 = 777_152;
    const PSO_BLOOM_H: u64 = 777_153;
    const PSO_BLOOM_V: u64 = 777_154;
    const PSO_ACES: u64 = 777_155;

    let mut gbuf_rtvs = [0u32; 8];
    gbuf_rtvs[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    gbuf_rtvs[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    gbuf_rtvs[2] = DXGI_FORMAT_R8G8B8A8_UNORM;

    let pso_gbuf = make_gfx_pso(
        PSO_GBUF,
        gbuf_vs_spv,
        gbuf_ps_spv,
        merge_bindings(&[&gbuf_vs_b, &gbuf_ps_b]),
        vec![
            ("POSITION".to_owned(), 0, 0),
            ("NORMAL".to_owned(), 0, 1),
            ("COLOR".to_owned(), 0, 2),
            ("TEXCOORD".to_owned(), 0, 3),
        ],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "NORMAL".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 12,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 24,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 40,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        gbuf_rtvs,
        3,
        DXGI_FORMAT_D32_FLOAT,
        true,
        true,
    );

    let mut aces_rtvs = [0u32; 8];
    aces_rtvs[0] = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    let pso_aces = make_gfx_pso(
        PSO_ACES,
        fs_vs_spv,
        aces_ps_spv,
        merge_bindings(&[&fs_vs_b, &aces_ps_b]),
        Vec::new(),
        Vec::new(),
        aces_rtvs,
        1,
        0,
        false,
        false,
    );

    // Resolve shader bindings for passes 2..5.
    let cull_depth_b = find_binding(&cull_cs_b, &[1], 0);
    let cull_lights_b = find_binding(&cull_cs_b, &[2], 1);
    let cull_out_b = find_binding(&cull_cs_b, &[4], 0);

    let pbr_alb_b = find_binding(&pbr_cs_b, &[1], 0);
    let pbr_nrm_b = find_binding(&pbr_cs_b, &[1], 1);
    let pbr_rm_b = find_binding(&pbr_cs_b, &[1], 2);
    let pbr_depth_b = find_binding(&pbr_cs_b, &[1], 3);
    let pbr_lights_b = find_binding(&pbr_cs_b, &[2], 4);
    let pbr_tiles_b = find_binding(&pbr_cs_b, &[2], 5);
    let pbr_out_b = find_binding(&pbr_cs_b, &[10], 0);

    let bh_hdr_b = find_binding(&bloom_h_b, &[1], 0);
    let bh_out_b = find_binding(&bloom_h_b, &[10], 0);
    let bv_in_b = find_binding(&bloom_v_b, &[1], 0);
    let bv_out_b = find_binding(&bloom_v_b, &[10], 0);

    let aces_hdr_b = find_binding(&aces_ps_b, &[1], 0);
    let aces_bloom_b = find_binding(&aces_ps_b, &[1], 1);
    let aces_samp_b = find_binding(&aces_ps_b, &[3], 0);

    let compute_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_CULL,
            cs_spirv: cull_cs_spv,
            bindings: cull_cs_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_PBR,
            cs_spirv: pbr_cs_spv,
            bindings: pbr_cs_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_BLOOM_H,
            cs_spirv: bloom_h_spv,
            bindings: bloom_h_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_BLOOM_V,
            cs_spirv: bloom_v_spv,
            bindings: bloom_v_b,
        },
    ];

    let cmds = vec![
        barrier_cmd(
            VB_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            LIGHTS_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // ---- Pass 1: 3-MRT G-Buffer + D32_FLOAT Depth ----
        D3d12ExecCommand::ClearRtv {
            resource_id: GBUF_ALB_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: GBUF_NRM_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: GBUF_RM_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.5, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: GBUF_DEPTH_ID,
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
                D3d12ExecRenderTarget::mip(GBUF_ALB_ID, 0),
                D3d12ExecRenderTarget::mip(GBUF_NRM_ID, 0),
                D3d12ExecRenderTarget::mip(GBUF_RM_ID, 0),
            ],
            dsv: Some(D3d12ExecRenderTarget::mip(GBUF_DEPTH_ID, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 48)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GBUF,
            bindings: Vec::new(),
            vertex_count: 18,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition G-Buffer MRTs + Depth -> Compute SRV.
        barrier_cmd(
            GBUF_ALB_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            GBUF_NRM_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            GBUF_RM_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            GBUF_DEPTH_ID,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // ---- Pass 2: Compute Tile Light-Culling (8x8 tiles) ----
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CULL,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cull_depth_b.spirv_binding,
                    kind: cull_depth_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: tex2d_srv(GBUF_DEPTH_ID, DXGI_FORMAT_R32_FLOAT),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cull_lights_b.spirv_binding,
                    kind: cull_lights_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: LIGHTS_ID,
                        offset: 0,
                        size: lights_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cull_out_b.spirv_binding,
                    kind: cull_out_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: TILE_LISTS_ID,
                        offset: 0,
                        size: tile_lists_bytes,
                    },
                },
            ],
            x: TILES_X,
            y: TILES_Y,
            z: 1,
        },
        barrier_cmd(
            TILE_LISTS_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // ---- Pass 3: Compute Deferred PBR Lighting -> RGBA16F HDR UAV ----
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_PBR,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: pbr_alb_b.spirv_binding,
                    kind: pbr_alb_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: tex2d_srv(GBUF_ALB_ID, DXGI_FORMAT_R8G8B8A8_UNORM),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: pbr_nrm_b.spirv_binding,
                    kind: pbr_nrm_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: tex2d_srv(GBUF_NRM_ID, DXGI_FORMAT_R16G16B16A16_FLOAT),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: pbr_rm_b.spirv_binding,
                    kind: pbr_rm_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: tex2d_srv(GBUF_RM_ID, DXGI_FORMAT_R8G8B8A8_UNORM),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: pbr_depth_b.spirv_binding,
                    kind: pbr_depth_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: tex2d_srv(GBUF_DEPTH_ID, DXGI_FORMAT_R32_FLOAT),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: pbr_lights_b.spirv_binding,
                    kind: pbr_lights_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: LIGHTS_ID,
                        offset: 0,
                        size: lights_bytes.len() as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: pbr_tiles_b.spirv_binding,
                    kind: pbr_tiles_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: TILE_LISTS_ID,
                        offset: 0,
                        size: tile_lists_bytes,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: pbr_out_b.spirv_binding,
                    kind: pbr_out_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: tex2d_uav(HDR_TEX_ID),
                },
            ],
            x: TILES_X,
            y: TILES_Y,
            z: 1,
        },
        barrier_cmd(
            HDR_TEX_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // ---- Pass 4a: Compute HDR Bright-Pass + Horizontal Blur (32x32 half-res) ----
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLOOM_H,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: bh_hdr_b.spirv_binding,
                    kind: bh_hdr_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: tex2d_srv(HDR_TEX_ID, DXGI_FORMAT_R16G16B16A16_FLOAT),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: bh_out_b.spirv_binding,
                    kind: bh_out_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: tex2d_uav(BLOOM_A_ID),
                },
            ],
            x: HALF_W / 8,
            y: HALF_H / 8,
            z: 1,
        },
        barrier_cmd(
            BLOOM_A_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        // ---- Pass 4b: Compute Separable Vertical Blur (32x32 half-res) ----
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_BLOOM_V,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: bv_in_b.spirv_binding,
                    kind: bv_in_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: tex2d_srv(BLOOM_A_ID, DXGI_FORMAT_R16G16B16A16_FLOAT),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: bv_out_b.spirv_binding,
                    kind: bv_out_b.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: tex2d_uav(BLOOM_B_ID),
                },
            ],
            x: HALF_W / 8,
            y: HALF_H / 8,
            z: 1,
        },
        barrier_cmd(
            HDR_TEX_ID,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BLOOM_B_ID,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        // ---- Pass 5: Graphics ACES Tone-Map + Bloom Composite -> RGBA8_UNORM_SRGB ----
        D3d12ExecCommand::ClearRtv {
            resource_id: FINAL_SRGB_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(FINAL_SRGB_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ACES,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: aces_hdr_b.spirv_binding,
                    kind: aces_hdr_b.kind,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: tex2d_srv(HDR_TEX_ID, DXGI_FORMAT_R16G16B16A16_FLOAT),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: aces_bloom_b.spirv_binding,
                    kind: aces_bloom_b.kind,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: tex2d_srv(BLOOM_B_ID, DXGI_FORMAT_R16G16B16A16_FLOAT),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: aces_samp_b.spirv_binding,
                    kind: aces_samp_b.kind,
                    stages: SHADER_STAGE_PIXEL_BIT,
                    payload: sampler_binding(
                        D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                        D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    ),
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            FINAL_SRGB_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_FINAL_ID,
            dst_offset: 0,
            row_pitch: final_pitch,
            width: W,
            height: H,
            src_tex_id: FINAL_SRGB_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
        barrier_cmd(
            TILE_LISTS_ID,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_TILES_ID,
            dst_offset: 0,
            src_id: TILE_LISTS_ID,
            src_offset: 0,
            num_bytes: tile_lists_bytes,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(VB_ID, &vb_bytes), (LIGHTS_ID, &lights_bytes)],
            &[
                (RB_FINAL_ID, final_rb_bytes as usize),
                (RB_TILES_ID, tile_lists_bytes as usize),
            ],
            &[pso_gbuf, pso_aces],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("entry777 5-pass deferred PBR execute_batch");

    assert_eq!(batch.draw_calls, 2, "expected 2 graphics passes");
    assert_eq!(
        batch.compute_dispatches, 4,
        "expected 4 compute dispatches (cull + pbr + bloomH + bloomV)"
    );

    let rb_final = find_rb(&batch.readback_buffers, RB_FINAL_ID);
    let rb_tiles = find_rb(&batch.readback_buffers, RB_TILES_ID);

    // 1. Verify compute tile light-culling per-tile counts.
    let tile_count = |tx: u32, ty: u32| -> u32 {
        let base = ((ty * TILES_X + tx) * TILE_STRIDE_U32 * 4) as usize;
        u32::from_le_bytes([
            rb_tiles[base],
            rb_tiles[base + 1],
            rb_tiles[base + 2],
            rb_tiles[base + 3],
        ])
    };
    let hero_tile_lights = tile_count(1, 1); // [8..16, 8..16) -> lights 0 & 1
    let metal_tile_lights = tile_count(5, 1); // [40..48, 8..16) -> light 2
    let matte_tile_lights = tile_count(2, 5); // [16..24, 40..48) -> light 3
    let sky_tile_lights = tile_count(6, 6); // [48..56, 48..56) -> empty depth=1.0 -> 0 lights
    assert_eq!(
        hero_tile_lights, 2,
        "[{}] hero tile (1,1) should cull 30/32 lights leaving lights 0 & 1",
        caps.device_name
    );
    assert_eq!(
        metal_tile_lights, 1,
        "[{}] metallic tile (5,1) should cull 31/32 lights leaving light 2",
        caps.device_name
    );
    assert_eq!(
        matte_tile_lights, 1,
        "[{}] matte tile (2,5) should cull 31/32 lights leaving light 3",
        caps.device_name
    );
    assert_eq!(
        sky_tile_lights, 0,
        "[{}] empty sky tile (6,6) should have 0 active lights",
        caps.device_name
    );

    // 2. Verify final ACES-tonemapped sRGB regions + non-zero bloom halo.
    let px_hero = read_rgba8(rb_final, final_pitch, 16, 16);
    let px_halo = read_rgba8(rb_final, final_pitch, 6, 16); // unlit border 2px outside hero quad
    let px_metal = read_rgba8(rb_final, final_pitch, 46, 16);
    let px_matte = read_rgba8(rb_final, final_pitch, 18, 46);
    let px_dark = read_rgba8(rb_final, final_pitch, 52, 52);

    assert!(
        px_hero[0] >= 220 && px_hero[1] >= 200 && px_hero[2] >= 170 && px_hero[3] == 255,
        "[{}] hero bright center (16,16) unexpectedly dim: {px_hero:?}",
        caps.device_name
    );
    assert!(
        px_halo[0] >= 20 && px_halo[1] >= 15 && px_halo[0] < px_hero[0] && px_halo[3] == 255,
        "[{}] bloom halo (6,16) missing or clipped: {px_halo:?}",
        caps.device_name
    );
    assert!(
        px_metal[2] >= 100 && px_metal[2] > px_metal[0] && px_metal[3] == 255,
        "[{}] metallic blue-teal quad (46,16) mismatch: {px_metal:?}",
        caps.device_name
    );
    assert!(
        px_matte[1] >= 80
            && px_matte[1] > px_matte[0]
            && px_matte[1] > px_matte[2]
            && px_matte[3] == 255,
        "[{}] matte green quad (18,46) mismatch: {px_matte:?}",
        caps.device_name
    );
    assert_eq!(
        px_dark,
        [0, 0, 0, 255],
        "[{}] dark void (52,52) should be untouched black: {px_dark:?}",
        caps.device_name
    );

    // Count bloom halo pixels outside the 3 quads where RGB > 0.
    let mut halo_px_count = 0u32;
    let mut dark_px_count = 0u32;
    for y in 0..H {
        for x in 0..W {
            let in_hero = (8..24).contains(&x) && (8..24).contains(&y);
            let in_metal = (36..56).contains(&x) && (8..24).contains(&y);
            let in_matte = (8..28).contains(&x) && (36..56).contains(&y);
            if !in_hero && !in_metal && !in_matte {
                let p = read_rgba8(rb_final, final_pitch, x, y);
                if p[0] > 0 || p[1] > 0 || p[2] > 0 {
                    halo_px_count += 1;
                } else {
                    dark_px_count += 1;
                }
            }
        }
    }
    assert!(
        halo_px_count >= 120,
        "[{}] expected substantial bloom halo pixels around hero quad, got {halo_px_count}",
        caps.device_name
    );
    assert!(
        dark_px_count >= 1500,
        "[{}] expected dark background away from bloom, got {dark_px_count}",
        caps.device_name
    );

    eprintln!(
        "[entry777 PASS] 5pass_deferred_pbr ({}): tiles=(hero={hero_tile_lights},metal={metal_tile_lights},matte={matte_tile_lights},sky={sky_tile_lights}) hero={px_hero:?} halo={px_halo:?} metal={px_metal:?} matte={px_matte:?} dark={px_dark:?} halo_px={halo_px_count} dark_px={dark_px_count}",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "deferred_pbr_5pass");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: 32-Texture Bindless Material Array + Single ExecuteIndirect 32 Draws
// ============================================================================

#[test]
fn entry777_bindless32_materials_and_execute_indirect_32draws_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("bindless32_indirect32") else {
        return;
    };

    const NUM_MATS: usize = 32;
    const COLS: u32 = 8;
    const ROWS: u32 = 4;
    const TILE_W: u32 = 16;
    const TILE_H: u32 = 16;
    const W: u32 = COLS * TILE_W; // 128
    const H: u32 = ROWS * TILE_H; // 64

    const VS_HLSL: &str = r#"
cbuffer VsTileConst : register(b0) {
    float4 gOffsetScale; // xy = NDC offset, zw = NDC half-size scale
};
struct VsIn {
    float2 pos : POSITION;
    float2 uv  : TEXCOORD;
};
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = float4(input.pos * gOffsetScale.zw + gOffsetScale.xy, 0.0, 1.0);
    o.uv  = input.uv;
    return o;
}
"#;

    const PS_HLSL: &str = r#"
cbuffer PsMatConst : register(b0) {
    uint4 gMatInfo; // x = material_id in [0..31]
};
Texture2D<float4> gMaterials[32] : register(t0);
SamplerState gPointClamp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PsIn input) : SV_Target0 {
    return gMaterials[NonUniformResourceIndex(gMatInfo.x)].Sample(gPointClamp, input.uv);
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e777_b32_vs",
        VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e777_b32_ps",
        PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let vs_rc_b = find_binding(&vs_b, &[0], 0);
    let ps_rc_b = find_binding(&ps_b, &[0], 0);
    let mats_b = find_binding(&ps_b, &[1, 5, 8], 0);
    let samp_b = find_binding(&ps_b, &[3], 0);

    const PSO_ID: u64 = 777_200;
    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso = make_gfx_pso(
        PSO_ID,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_b, &ps_b]),
        vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 8,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        rtv_formats,
        1,
        0,
        false,
        false,
    );

    // Unit quad in [-1..1]x[-1..1] with UV [0..1]x[0..1] (top-left = (0,0), bottom-right = (1,1)).
    let quad_verts: [f32; 16] = [
        -1.0, 1.0, 0.0, 0.0, // TL
        1.0, 1.0, 1.0, 0.0, // TR
        -1.0, -1.0, 0.0, 1.0, // BL
        1.0, -1.0, 1.0, 1.0, // BR
    ];
    let vb_bytes: Vec<u8> = quad_verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let quad_indices: [u32; 6] = [0, 1, 2, 2, 1, 3];
    let ib_bytes: Vec<u8> = quad_indices.iter().flat_map(|i| i.to_le_bytes()).collect();

    // Generate 32 distinct 2x2 RGBA8 checkerboard material textures.
    let mut mat_colors: [([u8; 4], [u8; 4]); NUM_MATS] = [([0; 4], [0; 4]); NUM_MATS];
    for (i, pair) in mat_colors.iter_mut().enumerate() {
        let u = i as u8;
        let col_a = [
            20u8.wrapping_add(u.wrapping_mul(7)),
            40u8.wrapping_add(u.wrapping_mul(13)),
            230u8.wrapping_sub(u.wrapping_mul(6)),
            255,
        ];
        let col_b = [
            240u8.wrapping_sub(u.wrapping_mul(7)),
            20u8.wrapping_add(u.wrapping_mul(11)),
            30u8.wrapping_add(u.wrapping_mul(9)),
            255,
        ];
        *pair = (col_a, col_b);
    }

    // Populate 32 multi-arg indirect command records (stride = 64 bytes = 16 u32s).
    const STRIDE: u32 = 64;
    let mut arg_words: Vec<u32> = Vec::with_capacity(NUM_MATS * 16);
    let tile_scale_x = 1.0f32 / COLS as f32;
    let tile_scale_y = 1.0f32 / ROWS as f32;
    for draw_idx in 0..NUM_MATS {
        let col = (draw_idx as u32) % COLS;
        let row = (draw_idx as u32) / COLS;
        let cx = -1.0 + (col as f32 * 2.0 + 1.0) * tile_scale_x;
        let cy = 1.0 - (row as f32 * 2.0 + 1.0) * tile_scale_y;
        let mat_id = ((draw_idx * 7 + 5) % NUM_MATS) as u32;

        // Words 0..4: VS root constants (offset_x, offset_y, scale_x, scale_y)
        arg_words.push(cx.to_bits());
        arg_words.push(cy.to_bits());
        arg_words.push(tile_scale_x.to_bits());
        arg_words.push(tile_scale_y.to_bits());
        // Words 4..8: PS root constants (mat_id, 0, 0, 0)
        arg_words.push(mat_id);
        arg_words.push(0);
        arg_words.push(0);
        arg_words.push(0);
        // Words 8..13: D3D12_DRAW_INDEXED_ARGUMENTS
        arg_words.push(6); // index_count
        arg_words.push(1); // instance_count
        arg_words.push(0); // first_index
        arg_words.push(0); // vertex_offset
        arg_words.push(0); // first_instance
                           // Words 13..16: stride padding
        arg_words.push(0xDEAD_BEEF);
        arg_words.push(0xDEAD_BEEF);
        arg_words.push(0xDEAD_BEEF);
    }
    let arg_bytes: Vec<u8> = arg_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    const VB_ID: u64 = 777_210;
    const IB_ID: u64 = 777_211;
    const ARG_ID: u64 = 777_212;
    const RT_ID: u64 = 777_213;
    const RB_ID: u64 = 777_214;
    const TEX_BASE_ID: u64 = 777_220;
    const UP_BASE_ID: u64 = 777_260;

    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    let mut resources = vec![
        make_buffer_spec(VB_ID, vb_bytes.len() as u64, true, false),
        make_buffer_spec(IB_ID, ib_bytes.len() as u64, true, false),
        make_buffer_spec(ARG_ID, arg_bytes.len() as u64, true, false),
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];
    let mut upload_vecs: Vec<(u64, Vec<u8>)> =
        vec![(VB_ID, vb_bytes), (IB_ID, ib_bytes), (ARG_ID, arg_bytes)];
    let mut all_ids = vec![VB_ID, IB_ID, ARG_ID, RT_ID, RB_ID];

    let mut cmds = vec![
        barrier_cmd(
            VB_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        ),
        barrier_cmd(
            IB_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_INDEX_BUFFER,
        ),
        barrier_cmd(
            ARG_ID,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];

    let mut mat_entries = Vec::with_capacity(NUM_MATS);
    for (i, &(col_a, col_b)) in mat_colors.iter().enumerate() {
        let tex_id = TEX_BASE_ID + i as u64;
        let up_id = UP_BASE_ID + i as u64;
        // 2x2 checkerboard: (0,0)=A, (1,0)=B, (0,1)=B, (1,1)=A
        let mut raw_2x2 = Vec::with_capacity(16);
        raw_2x2.extend_from_slice(&col_a);
        raw_2x2.extend_from_slice(&col_b);
        raw_2x2.extend_from_slice(&col_b);
        raw_2x2.extend_from_slice(&col_a);
        let (padded, tex_pitch) = pad_rows_to_256(&raw_2x2, 2, 2, 4);

        resources.push(make_tex2d_spec(
            tex_id,
            2,
            2,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ));
        resources.push(make_buffer_spec(up_id, padded.len() as u64, true, false));
        upload_vecs.push((up_id, padded));
        all_ids.push(tex_id);
        all_ids.push(up_id);

        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: tex_pitch,
            width: 2,
            height: 2,
            depth: 1,
        });
        cmds.push(barrier_cmd(
            tex_id,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ));
        mat_entries.push((
            i as u32,
            D3d12ExecResolvedBinding::texture_srv_2d(tex_id, 0, 1),
        ));
    }

    let sig_args = vec![
        D3d12ExecIndirectArg::SetRootConstants {
            spirv_binding: vs_rc_b.spirv_binding,
            dest_offset_in_32bit_values: 0,
            num_32bit_values: 4,
        },
        D3d12ExecIndirectArg::SetRootConstants {
            spirv_binding: ps_rc_b.spirv_binding,
            dest_offset_in_32bit_values: 0,
            num_32bit_values: 4,
        },
        D3d12ExecIndirectArg::DrawIndexedInstanced,
    ];
    let base_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: vs_rc_b.spirv_binding,
            kind: 0,
            stages: SHADER_STAGE_VERTEX_BIT,
            payload: D3d12ExecResolvedBinding::InlineConstants {
                words: vec![0u32; 4],
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: ps_rc_b.spirv_binding,
            kind: 0,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::InlineConstants {
                words: vec![0u32; 4],
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: mats_b.spirv_binding,
            kind: mats_b.kind,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::DescriptorArray(mat_entries),
        },
        D3d12ExecBoundSlot {
            spirv_binding: samp_b.spirv_binding,
            kind: samp_b.kind,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: sampler_binding(
                D3D12_FILTER_MIN_MAG_MIP_POINT,
                D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ),
        },
    ];

    cmds.extend([
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_ID, 0, 16)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_ID, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: PSO_ID,
            bindings: base_bindings,
            args: sig_args,
            arg_buf_id: ARG_ID,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: NUM_MATS as u32,
            stride: STRIDE,
        },
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let upload_refs: Vec<(u64, &[u8])> = upload_vecs
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();
    let batch = exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[(RB_ID, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("entry777 bindless32 ExecuteIndirect execute_batch");

    let rb = find_rb(&batch.readback_buffers, RB_ID);
    let mut verified = 0usize;
    for y in 0..H {
        let row = y / TILE_H;
        let ly = y % TILE_H;
        let ty = u32::from(ly >= TILE_H / 2);
        for x in 0..W {
            let col = x / TILE_W;
            let lx = x % TILE_W;
            let tx = u32::from(lx >= TILE_W / 2);
            let draw_idx = (row * COLS + col) as usize;
            let mat_id = (draw_idx * 7 + 5) % NUM_MATS;
            let (col_a, col_b) = mat_colors[mat_id];
            let expected = if (tx ^ ty) == 0 { col_a } else { col_b };
            let actual = read_rgba8(rb, pitch, x, y);
            assert_eq!(
                actual, expected,
                "[{}] bindless32 pixel ({x},{y}) tile=({col},{row}) draw={draw_idx} mat={mat_id}",
                caps.device_name
            );
            verified += 1;
        }
    }

    eprintln!(
        "[entry777 PASS] bindless32_execute_indirect32 ({}): {verified}/8192 bit-exact pixels across 32 bindless textures & 32 indirect draws",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "bindless32_indirect32");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 4-Thread Concurrent CL Recording + Batched ExecuteCommandLists
// ============================================================================

#[test]
fn entry777_mt_4thread_command_list_recording_and_batched_exec_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("mt_4thread_cl_recording") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const QUAD_W: i32 = 32;
    const QUAD_H: i32 = 32;
    const SUB_W: u32 = 16;
    const SUB_H: u32 = 16;

    const VS_HLSL: &str = r#"
cbuffer VsSubTile : register(b0) {
    float4 gRect; // xy = NDC center, zw = NDC half-extent
};
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 corners[6] = {
        float2(-1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0),
        float2(-1.0, -1.0),
        float2( 1.0,  1.0),
        float2( 1.0, -1.0)
    };
    float2 p = corners[vid] * gRect.zw + gRect.xy;
    return float4(p, 0.0, 1.0);
}
"#;

    const PS_HLSL: &str = r#"
cbuffer PsColor : register(b0) {
    float4 gColor;
};
float4 main(float4 pos : SV_Position) : SV_Target0 {
    return gColor;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "e777_mt_vs",
        VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "e777_mt_ps",
        PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let vs_rc_b = find_binding(&vs_b, &[0], 0);
    let ps_rc_b = find_binding(&ps_b, &[0], 0);

    const PSO_ID: u64 = 777_300;
    const RT_ID: u64 = 777_301;
    const RB_ID: u64 = 777_302;
    let all_ids = [RT_ID, RB_ID];

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso = make_gfx_pso(
        PSO_ID,
        vs_spv,
        ps_spv,
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        rtv_formats,
        1,
        0,
        false,
        false,
    );

    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);
    let resources = vec![
        make_tex2d_spec(RT_ID, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_ID, rb_bytes, false, true),
    ];

    let subtile_color = |quad_idx: u32, sub_idx: u32| -> [u8; 4] {
        let id = quad_idx * 4 + sub_idx;
        [
            32 + (id * 13) as u8,
            240 - (id * 11) as u8,
            48 + ((id * 19) % 192) as u8,
            255,
        ]
    };

    // Spawn 4 OS threads synchronized at a Barrier(4) to record 4 independent quadrant CLs
    // concurrently with zero shared mutable state.
    let start_barrier = Arc::new(Barrier::new(4));
    let vs_bind_idx = vs_rc_b.spirv_binding;
    let ps_bind_idx = ps_rc_b.spirv_binding;

    let handles: Vec<_> = (0u32..4)
        .map(|quad_idx| {
            let barrier = Arc::clone(&start_barrier);
            thread::spawn(move || {
                barrier.wait();

                let qx = (quad_idx % 2) as i32 * QUAD_W;
                let qy = (quad_idx / 2) as i32 * QUAD_H;
                let mut cmds = vec![
                    D3d12ExecCommand::SetRenderTargets {
                        rtvs: vec![D3d12ExecRenderTarget::mip(RT_ID, 0)],
                        dsv: None,
                    },
                    D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
                    D3d12ExecCommand::SetScissors(vec![[qx, qy, qx + QUAD_W, qy + QUAD_H]]),
                    D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
                ];

                // Record 4 independent 16x16 sub-tile draws inside this quadrant.
                let half_x = SUB_W as f32 / W as f32;
                let half_y = SUB_H as f32 / H as f32;
                for sub_idx in 0u32..4 {
                    let sx = (qx as u32) + (sub_idx % 2) * SUB_W;
                    let sy = (qy as u32) + (sub_idx / 2) * SUB_H;
                    let cx = ((sx as f32 + SUB_W as f32 * 0.5) / W as f32) * 2.0 - 1.0;
                    let cy = 1.0 - ((sy as f32 + SUB_H as f32 * 0.5) / H as f32) * 2.0;
                    let rgba = subtile_color(quad_idx, sub_idx);

                    cmds.push(D3d12ExecCommand::DrawInstanced {
                        pso_id: PSO_ID,
                        bindings: vec![
                            D3d12ExecBoundSlot {
                                spirv_binding: vs_bind_idx,
                                kind: 0,
                                stages: SHADER_STAGE_VERTEX_BIT,
                                payload: D3d12ExecResolvedBinding::InlineConstants {
                                    words: vec![
                                        cx.to_bits(),
                                        cy.to_bits(),
                                        half_x.to_bits(),
                                        half_y.to_bits(),
                                    ],
                                },
                            },
                            D3d12ExecBoundSlot {
                                spirv_binding: ps_bind_idx,
                                kind: 0,
                                stages: SHADER_STAGE_PIXEL_BIT,
                                payload: D3d12ExecResolvedBinding::InlineConstants {
                                    words: vec![
                                        (f32::from(rgba[0]) / 255.0).to_bits(),
                                        (f32::from(rgba[1]) / 255.0).to_bits(),
                                        (f32::from(rgba[2]) / 255.0).to_bits(),
                                        1.0f32.to_bits(),
                                    ],
                                },
                            },
                        ],
                        vertex_count: 6,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    });
                }
                (quad_idx, cmds)
            })
        })
        .collect();

    let mut quadrant_cls: [Vec<D3d12ExecCommand>; 4] = Default::default();
    for handle in handles {
        let (quad_idx, cl) = handle.join().expect("worker recording thread panicked");
        quadrant_cls[quad_idx as usize] = cl;
    }

    let cl_clear = vec![D3d12ExecCommand::ClearRtv {
        resource_id: RT_ID,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    }];
    let cl_readback = vec![
        barrier_cmd(
            RT_ID,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_ID,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_command_lists(
            &resources,
            &[],
            &[(RB_ID, rb_bytes as usize)],
            &[pso],
            &[],
            &[
                &cl_clear,
                &quadrant_cls[0],
                &quadrant_cls[1],
                &quadrant_cls[2],
                &quadrant_cls[3],
                &cl_readback,
            ],
            None,
        )
        .expect("entry777 batched 4-thread ExecuteCommandLists");

    assert_eq!(
        batch.draw_calls, 16,
        "[{}] expected 16 total draws across 4 concurrent CLs",
        caps.device_name
    );

    let rb = find_rb(&batch.readback_buffers, RB_ID);
    let mut verified = 0usize;
    for y in 0..H {
        for x in 0..W {
            let qcol = x / QUAD_W as u32;
            let qrow = y / QUAD_H as u32;
            let quad_idx = qrow * 2 + qcol;
            let scol = (x % QUAD_W as u32) / SUB_W;
            let srow = (y % QUAD_H as u32) / SUB_H;
            let sub_idx = srow * 2 + scol;
            let expected = subtile_color(quad_idx, sub_idx);
            let actual = read_rgba8(rb, pitch, x, y);
            assert_eq!(
                actual, expected,
                "[{}] mt4 pixel ({x},{y}) quad={quad_idx} sub={sub_idx}",
                caps.device_name
            );
            verified += 1;
        }
    }

    eprintln!(
        "[entry777 PASS] mt_4thread_cl_recording ({}): {verified}/4096 bit-exact pixels across 4 concurrent OS threads (16 draws in 1 ExecuteCommandLists batch)",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &all_ids, "mt_4thread_cl_recording");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
