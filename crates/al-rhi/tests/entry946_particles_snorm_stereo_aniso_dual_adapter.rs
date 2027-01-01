//! Entry #946: M14 `al-rhi` Dual-Adapter Live GPU E2E (RTX 4060 Ti + WSL Lavapipe):
//!
//! 1. **GPU-Driven Bitonic-Sorted Alpha-Blended Particle Quads
//!    (`entry946_gpu_bitonic_sorted_alpha_particles_dual_adapter`):**
//!    - Compute Pass 1 emits 8 translucent particle quads with scrambled Z depths
//!      (`[0.15, 0.85, 0.35, 0.95, 0.25, 0.75, 0.45, 0.65]`) and distinct RGBA colors into a
//!      `RWStructuredBuffer<Particle>` UAV.
//!    - Compute Pass 2 runs an in-place `groupshared` bitonic depth sort (back-to-front,
//!      descending Z) on the particle buffer and writes `DrawInstanced` indirect arguments into a
//!      `RWByteAddressBuffer`.
//!    - Graphics Pass draws all 8 sorted translucent quads via `DrawIndirect` (`ExecuteIndirect`)
//!      with standard alpha blending (`SRC_ALPHA` / `INV_SRC_ALPHA`) into `R8G8B8A8_UNORM`
//!      (`64x64`).
//!    - Readback verifies the GPU-sorted particle buffer is strictly descending in Z, every pixel
//!      (`4096/4096`) matches the exact back-to-front compositing reference, the overlap center
//!      differs dramatically from the unsorted draw order, and teardown leaks zero resources.
//!
//! 2. **Signed Normalized Formats (`R8G8B8A8_SNORM` + `R16G16_SNORM`) UAV->SRV Roundtrip &
//!    Normal-Map Shading (`entry946_snorm_uav_srv_normal_lighting_dual_adapter`):**
//!    - Compute shader writes signed negative and positive normal vectors (`-1.0..+1.0`) into
//!      `RWTexture2D<float4>` (`DXGI_FORMAT_R8G8B8A8_SNORM`, DXGI 31) and signed detail velocity
//!      tilts (`-1.0..+1.0`) into `RWTexture2D<float2>` (`DXGI_FORMAT_R16G16_SNORM`, DXGI 37).
//!    - Transitions both SNORM textures to `PIXEL_SHADER_RESOURCE`, then a pixel shader samples
//!      both textures and computes dual-light directional dot-product shading into
//!      `R8G8B8A8_UNORM` (`32x32`).
//!    - Readback verifies raw signed `i8` (`1024/1024`) and signed `i16` (`1024/1024`) texels
//!      spanning both negative and positive ranges, plus exact shaded RGBA8 output (`1024/1024`)
//!      and strict zero-leak teardown.
//!
//! 3. **Stereo / Multi-View 2-Slice `Texture2DArray` RTV + 2-Slice `D32_FLOAT` DSV Array
//!    (`entry946_stereo_2slice_rtv_dsv_array_dual_adapter`):**
//!    - Renders a 3D scene (near red quad drawn FIRST at `z=2.0`, far blue backdrop quad drawn
//!      SECOND at `z=4.0`) with `instance_count=2` (left eye `eye_x=-0.35`, right eye
//!      `eye_x=+0.35`), routing each eye through Geometry Shader `SV_RenderTargetArrayIndex` into
//!      a 2-slice `64x64x2` `R8G8B8A8_UNORM` `Texture2DArray` RTV paired with a matching 2-slice
//!      `64x64x2` `D32_FLOAT` `Texture2DArray` DSV.
//!    - Readback of BOTH slices verifies exact horizontal parallax shift between eyes,
//!      independent per-slice depth occlusion (far blue quad rejected behind each eye's shifted
//!      near red footprint), pixel-exact agreement across both slices (`4096/4096` each), and
//!      strict zero-leak teardown.
//!
//! 4. **Anisotropic Filtering (`max_anisotropy=16`) + `MipLODBias` + Depth Comparison Sampler
//!    (`SampleCmpLevelZero`) Grazing-Angle Verification
//!    (`entry946_aniso_miplodbias_shadowcmp_dual_adapter`):**
//!    - Uploads a 5-mip `64x64` diagnostic texture (Mip 0: crisp red/blue vertical stripes;
//!      Mip 1: yellow; Mips 2-3: green; Mip 4: magenta) and renders a grazing-angle perspective
//!      plane (`8:1` V-vs-U derivative ratio) across 3 strips comparing:
//!      (0) Isotropic linear (`max_anisotropy=1`, `mip_lod_bias=0.0` -> selects Mip 3 green),
//!      (1) Hardware anisotropic (`D3D12_FILTER_ANISOTROPIC`, `max_anisotropy=16`, `bias=0.0` ->
//!      preserves crisp Mip 0 red/blue stripes), and
//!      (2) Positive `mip_lod_bias=+4.0` (`max_anisotropy=16` -> shifts into Mip 4 magenta).
//!    - Strip 3 renders a `D32_FLOAT` shadow depth map (`0.25` top occluder, `0.75` bottom open)
//!      and samples it via `SampleCmpLevelZero` (`COMPARISON_FUNC_LESS_EQUAL`, `ref_z=0.50`),
//!      verifying dark shadowed top, lit white bottom, PCF-filtered transition edge, and strict
//!      zero-leak teardown.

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
const DXGI_FORMAT_R8G8B8A8_SNORM: u32 = 31;
const DXGI_FORMAT_R16G16_SNORM: u32 = 37;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_SRC_ALPHA: u32 = 5;
const D3D12_BLEND_INV_SRC_ALPHA: u32 = 6;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_LESS_EQUAL: u32 = 4;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_FILTER_MIN_MAG_MIP_LINEAR: u32 = 0x15;
const D3D12_FILTER_ANISOTROPIC: u32 = 0x55;
const D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR: u32 = 0x95;

const D3D12_TEXTURE_ADDRESS_MODE_WRAP: u32 = 1;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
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
    let dir = std::env::temp_dir().join(format!("al_entry946_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry946 skip] {label}: no Vulkan adapter ({e:?})");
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
        "[entry946] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x}",
        caps.device_name, caps.vendor_id, caps.device_id,
    );
    let exec = match D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[entry946 skip] {label}: executor init failed ({e:?})");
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
            dimension: 3,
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

fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn snorm8_i8(v: f32) -> i8 {
    (v.clamp(-1.0, 1.0) * 127.0).round() as i8
}

fn snorm16_i16(v: f32) -> i16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16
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
        "[entry946 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?} mat_res={} mat_heaps={}",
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

// ============================================================================
// Test 1: GPU-Driven Bitonic-Sorted Alpha-Blended Particle Quads
// ============================================================================

const PARTICLE_EMIT_CS_HLSL: &str = r#"
struct Particle {
    float4 rect;   // (x0, y0, x1, y1) in pixel coords [0..64]
    float4 color;  // (r, g, b, a)
    float4 meta;   // (depth, id, 0, 0)
};

RWStructuredBuffer<Particle> gParticles : register(u0);

[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= 8u) {
        return;
    }

    // Scrambled initial Z depths (smaller Z = closer to camera).
    float depths[8] = { 0.15, 0.85, 0.35, 0.95, 0.25, 0.75, 0.45, 0.65 };

    // Vivid distinct translucent colors for each particle.
    float4 colors[8] = {
        float4(0.95, 0.10, 0.15, 0.60), // z=0.15 (frontmost crimson)
        float4(0.90, 0.15, 0.65, 0.55), // z=0.85 (magenta)
        float4(0.10, 0.85, 0.25, 0.50), // z=0.35 (emerald)
        float4(0.10, 0.60, 0.55, 0.60), // z=0.95 (farthest teal)
        float4(0.95, 0.80, 0.10, 0.55), // z=0.25 (gold)
        float4(0.70, 0.15, 0.90, 0.50), // z=0.75 (violet)
        float4(0.10, 0.80, 0.90, 0.50), // z=0.45 (cyan)
        float4(0.15, 0.30, 0.95, 0.50), // z=0.65 (cobalt)
    };

    // Slightly staggered quads that all overlap the central [20..44, 20..44] zone.
    float4 rects[8] = {
        float4(16.0, 16.0, 48.0, 48.0),
        float4(10.0, 12.0, 50.0, 52.0),
        float4(14.0, 10.0, 52.0, 46.0),
        float4( 8.0,  8.0, 56.0, 56.0),
        float4(18.0, 14.0, 54.0, 50.0),
        float4(12.0, 18.0, 46.0, 54.0),
        float4(20.0, 12.0, 48.0, 52.0),
        float4(14.0, 18.0, 52.0, 48.0),
    };

    Particle p;
    p.rect = rects[i];
    p.color = colors[i];
    p.meta = float4(depths[i], float(i), 0.0, 0.0);
    gParticles[i] = p;
}
"#;

const PARTICLE_BITONIC_SORT_CS_HLSL: &str = r#"
struct Particle {
    float4 rect;
    float4 color;
    float4 meta; // meta.x = depth
};

RWStructuredBuffer<Particle> gParticles : register(u0);
RWByteAddressBuffer gIndirectArgs : register(u1);

groupshared Particle sPart[8];

[numthreads(8, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint i = gtid.x;
    sPart[i] = gParticles[i];
    GroupMemoryBarrierWithGroupSync();

    // Bitonic sort for N = 8 in DESCENDING depth order (back-to-front).
    for (uint k = 2u; k <= 8u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint ixj = i ^ j;
            if (ixj > i) {
                bool want_desc = ((i & k) == 0u);
                Particle a = sPart[i];
                Particle b = sPart[ixj];
                bool swap_needed = want_desc ? (a.meta.x < b.meta.x) : (a.meta.x > b.meta.x);
                if (swap_needed) {
                    sPart[i] = b;
                    sPart[ixj] = a;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    gParticles[i] = sPart[i];

    // Write D3D12_DRAW_ARGUMENTS: { VertexCountPerInstance=6, InstanceCount=8, StartVertex=0, StartInstance=0 }
    if (i == 0u) {
        gIndirectArgs.Store4(0u, uint4(6u, 8u, 0u, 0u));
    }
}
"#;

const PARTICLE_QUAD_VS_HLSL: &str = r#"
struct Particle {
    float4 rect;
    float4 color;
    float4 meta;
};

StructuredBuffer<Particle> gSorted : register(t0);

struct VsOut {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    Particle p = gSorted[iid];
    float x0 = (p.rect.x / 64.0) * 2.0 - 1.0;
    float x1 = (p.rect.z / 64.0) * 2.0 - 1.0;
    float y0 = 1.0 - (p.rect.y / 64.0) * 2.0;
    float y1 = 1.0 - (p.rect.w / 64.0) * 2.0;

    float2 corners[6] = {
        float2(x0, y0),
        float2(x1, y0),
        float2(x1, y1),
        float2(x0, y0),
        float2(x1, y1),
        float2(x0, y1),
    };

    VsOut o;
    o.pos = float4(corners[vid], 0.5, 1.0);
    o.color = p.color;
    return o;
}
"#;

const PARTICLE_QUAD_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

float4 main(PsIn inp) : SV_Target {
    return inp.color;
}
"#;

#[test]
fn entry946_gpu_bitonic_sorted_alpha_particles_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "particles_bitonic_sort";
    let Some((mut exec, _caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_IMG_BYTES: usize = (PITCH * H) as usize;
    const PARTICLE_STRIDE: u64 = 48; // 3 * float4
    const PARTICLE_BYTES: usize = (8 * PARTICLE_STRIDE) as usize;
    const INDIRECT_BYTES: usize = 256;

    const BUF_PARTICLES: u64 = 946101;
    const BUF_INDIRECT: u64 = 946102;
    const TEX_OUT: u64 = 946103;
    const BUF_RB_IMG: u64 = 946104;
    const BUF_RB_PARTICLES: u64 = 946105;

    const PSO_EMIT: u64 = 946110;
    const PSO_SORT: u64 = 946111;
    const PSO_DRAW: u64 = 946112;

    let (emit_spv, emit_b) = compile_hlsl_stage(
        "entry946_particle_emit.hlsl",
        PARTICLE_EMIT_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (sort_spv, sort_b) = compile_hlsl_stage(
        "entry946_particle_sort.hlsl",
        PARTICLE_BITONIC_SORT_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry946_particle_vs.hlsl",
        PARTICLE_QUAD_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry946_particle_ps.hlsl",
        PARTICLE_QUAD_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_emit_u0 = find_binding(&emit_b, &[4], 0);
    let b_sort_u0 = find_binding(&sort_b, &[4], 0);
    let b_sort_u1 = find_binding(&sort_b, &[4], 1);
    let b_vs_t0 = find_binding(&vs_b, &[2], 0);

    let resources = [
        make_buffer_spec(BUF_PARTICLES, PARTICLE_BYTES as u64, false, false),
        make_buffer_spec(BUF_INDIRECT, INDIRECT_BYTES as u64, false, false),
        make_tex2d_spec(TEX_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_IMG, RB_IMG_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_PARTICLES, PARTICLE_BYTES as u64, false, true),
    ];

    let compute_psos = [
        D3d12ExecComputePsoSpec {
            id: PSO_EMIT,
            cs_spirv: emit_spv,
            bindings: emit_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_SORT,
            cs_spirv: sort_spv,
            bindings: sort_b,
        },
    ];

    let mut draw_pso = base_gfx_pso(
        PSO_DRAW,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );
    draw_pso.blend_enable[0] = true;
    draw_pso.src_blend[0] = D3D12_BLEND_SRC_ALPHA;
    draw_pso.dst_blend[0] = D3D12_BLEND_INV_SRC_ALPHA;
    draw_pso.blend_op[0] = D3D12_BLEND_OP_ADD;
    draw_pso.src_blend_alpha[0] = D3D12_BLEND_ONE;
    draw_pso.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC_ALPHA;
    draw_pso.blend_op_alpha[0] = D3D12_BLEND_OP_ADD;

    let clear_rgba = [20u8, 30, 50, 255];
    let clear_f = [
        clear_rgba[0] as f32 / 255.0,
        clear_rgba[1] as f32 / 255.0,
        clear_rgba[2] as f32 / 255.0,
        1.0,
    ];

    let cmds = vec![
        // Compute Pass 1: Emit 8 scrambled-depth particles into UAV buffer.
        barrier_cmd(
            BUF_PARTICLES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            BUF_INDIRECT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_EMIT,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_emit_u0.spirv_binding,
                kind: b_emit_u0.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_PARTICLES,
                    offset: 0,
                    size: PARTICLE_BYTES as u64,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        // UAV barrier between emit and bitonic sort.
        barrier_cmd(
            BUF_PARTICLES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        // Compute Pass 2: Bitonic sort back-to-front + write indirect draw args.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SORT,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_sort_u0.spirv_binding,
                    kind: b_sort_u0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_PARTICLES,
                        offset: 0,
                        size: PARTICLE_BYTES as u64,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_sort_u1.spirv_binding,
                    kind: b_sort_u1.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: BUF_INDIRECT,
                        offset: 0,
                        size: INDIRECT_BYTES as u64,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            BUF_PARTICLES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            BUF_INDIRECT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        // Graphics Pass: Clear RTV and DrawIndirect alpha-blended sorted particle quads.
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawIndirect {
            pso_id: PSO_DRAW,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_vs_t0.spirv_binding,
                kind: b_vs_t0.kind,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: BUF_PARTICLES,
                    offset: 0,
                    size: PARTICLE_BYTES as u64,
                },
            }],
            arg_buf_id: BUF_INDIRECT,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 16,
        },
        // Readback both sorted particles and rendered RGBA8 target.
        barrier_cmd(
            BUF_PARTICLES,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: BUF_RB_PARTICLES,
            dst_offset: 0,
            src_id: BUF_PARTICLES,
            src_offset: 0,
            num_bytes: PARTICLE_BYTES as u64,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_IMG,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (BUF_RB_IMG, RB_IMG_BYTES),
                (BUF_RB_PARTICLES, PARTICLE_BYTES),
            ],
            &[draw_pso],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("execute bitonic-sorted particle indirect draw batch");

    // 1) Verify GPU-sorted particle buffer is strictly descending in Z.
    let rb_parts = find_rb(&outcome.readback_buffers, BUF_RB_PARTICLES);
    let mut gpu_depths = [0.0f32; 8];
    for (idx, slot) in gpu_depths.iter_mut().enumerate() {
        let base = idx * 48 + 32; // meta.x = depth
        *slot = f32::from_le_bytes(rb_parts[base..base + 4].try_into().unwrap());
    }
    let expected_depths = [0.95f32, 0.85, 0.75, 0.65, 0.45, 0.35, 0.25, 0.15];
    for i in 0..8 {
        assert!(
            (gpu_depths[i] - expected_depths[i]).abs() < 1e-5,
            "sorted particle[{i}] depth mismatch: gpu={} expected={} all={gpu_depths:?}",
            gpu_depths[i],
            expected_depths[i]
        );
    }

    // 2) Compute exact CPU back-to-front compositing reference (with 8-bit UNORM target
    //    quantization per blend step, matching hardware RGBA8 blending) and unsorted reference.
    #[derive(Clone, Copy)]
    struct CpuParticle {
        rect: [u32; 4],
        color: [f32; 4],
        depth: f32,
    }
    let mut particles = [
        CpuParticle {
            rect: [16, 16, 48, 48],
            color: [0.95, 0.10, 0.15, 0.60],
            depth: 0.15,
        },
        CpuParticle {
            rect: [10, 12, 50, 52],
            color: [0.90, 0.15, 0.65, 0.55],
            depth: 0.85,
        },
        CpuParticle {
            rect: [14, 10, 52, 46],
            color: [0.10, 0.85, 0.25, 0.50],
            depth: 0.35,
        },
        CpuParticle {
            rect: [8, 8, 56, 56],
            color: [0.10, 0.60, 0.55, 0.60],
            depth: 0.95,
        },
        CpuParticle {
            rect: [18, 14, 54, 50],
            color: [0.95, 0.80, 0.10, 0.55],
            depth: 0.25,
        },
        CpuParticle {
            rect: [12, 18, 46, 54],
            color: [0.70, 0.15, 0.90, 0.50],
            depth: 0.75,
        },
        CpuParticle {
            rect: [20, 12, 48, 52],
            color: [0.10, 0.80, 0.90, 0.50],
            depth: 0.45,
        },
        CpuParticle {
            rect: [14, 18, 52, 48],
            color: [0.15, 0.30, 0.95, 0.50],
            depth: 0.65,
        },
    ];
    let composite = |order: &[CpuParticle], x: u32, y: u32| -> [u8; 4] {
        let mut dst = clear_f;
        for p in order {
            if x >= p.rect[0] && x < p.rect[2] && y >= p.rect[1] && y < p.rect[3] {
                let a = p.color[3];
                let r = p.color[0] * a + dst[0] * (1.0 - a);
                let g = p.color[1] * a + dst[1] * (1.0 - a);
                let b = p.color[2] * a + dst[2] * (1.0 - a);
                let oa = a + dst[3] * (1.0 - a);
                // Quantize intermediate render target state to 8-bit UNORM.
                dst = [
                    unorm8(r) as f32 / 255.0,
                    unorm8(g) as f32 / 255.0,
                    unorm8(b) as f32 / 255.0,
                    unorm8(oa) as f32 / 255.0,
                ];
            }
        }
        [
            unorm8(dst[0]),
            unorm8(dst[1]),
            unorm8(dst[2]),
            unorm8(dst[3]),
        ]
    };

    let unsorted_center = composite(&particles, 32, 32);
    particles.sort_by(|a, b| b.depth.total_cmp(&a.depth));
    let sorted_center = composite(&particles, 32, 32);

    let rb_img = find_rb(&outcome.readback_buffers, BUF_RB_IMG);
    let gpu_center = read_rgba8(rb_img, PITCH, 32, 32);
    let mut max_err = 0u8;
    let mut mismatch_count = 0usize;
    for y in 0..H {
        for x in 0..W {
            let got = read_rgba8(rb_img, PITCH, x, y);
            let exp = composite(&particles, x, y);
            let d = max_rgba_diff(got, exp);
            max_err = max_err.max(d);
            if d > 2 {
                mismatch_count += 1;
            }
        }
    }

    let unsorted_diff = max_rgba_diff(gpu_center, unsorted_center);
    eprintln!(
        "[entry946] {label}: gpu_depths={gpu_depths:?} center_gpu={gpu_center:?} center_sorted_ref={sorted_center:?} center_unsorted_ref={unsorted_center:?} unsorted_diff={unsorted_diff} max_err={max_err} mismatches={mismatch_count}"
    );
    assert_eq!(
        mismatch_count, 0,
        "{label}: {mismatch_count} pixels exceeded 2 LSB tolerance (max_err={max_err})"
    );
    assert!(
        unsorted_diff >= 80,
        "{label}: sorted vs unsorted contrast too small ({unsorted_diff}): sorted={gpu_center:?} unsorted={unsorted_center:?}"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            BUF_PARTICLES,
            BUF_INDIRECT,
            TEX_OUT,
            BUF_RB_IMG,
            BUF_RB_PARTICLES,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: Signed Normalized Formats (R8G8B8A8_SNORM + R16G16_SNORM) UAV->SRV
//         Roundtrip & Normal-Map Directional Lighting
// ============================================================================

const SNORM_WRITE_CS_HLSL: &str = r#"
RWTexture2D<float4> gNormalOut : register(u0);
RWTexture2D<float2> gVelOut    : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 32u || tid.y >= 32u) {
        return;
    }
    float u = ((float(tid.x) + 0.5) / 32.0) * 2.0 - 1.0;
    float v = ((float(tid.y) + 0.5) / 32.0) * 2.0 - 1.0;

    float3 n = normalize(float3(u * 0.85, v * 0.85, 0.55));
    float signed_w = u * 0.5;
    gNormalOut[tid.xy] = float4(n, signed_w);

    float2 vel = float2(-u * 0.90, v * 0.75);
    gVelOut[tid.xy] = vel;
}
"#;

const FULLSCREEN_TRI_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VsOut main(uint vid : SV_VertexID) {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    VsOut o;
    o.uv = uv;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return o;
}
"#;

const SNORM_LIGHT_PS_HLSL: &str = r#"
Texture2D<float4> gNormalTex : register(t0);
Texture2D<float2> gVelTex    : register(t1);
SamplerState gPointSamp      : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target {
    float4 raw_n = gNormalTex.SampleLevel(gPointSamp, inp.uv, 0.0);
    float2 raw_v = gVelTex.SampleLevel(gPointSamp, inp.uv, 0.0);

    float3 n = normalize(float3(raw_n.xy + raw_v.xy * 0.25, max(raw_n.z, 0.1)));
    float3 l1 = normalize(float3(0.6, -0.5, 0.6245));
    float3 l2 = normalize(float3(-0.7, 0.4, 0.5916));

    float ndotl1 = saturate(dot(n, l1));
    float ndotl2 = saturate(dot(n, l2));

    float r = ndotl1 * 0.90 + 0.05;
    float g = ndotl2 * 0.85 + saturate(raw_n.w * 0.5 + 0.5) * 0.15;
    float b = saturate(0.5 + 0.5 * raw_v.x) * 0.60 + saturate(0.5 + 0.5 * raw_v.y) * 0.40;
    return float4(r, g, b, 1.0);
}
"#;

#[test]
fn entry946_snorm_uav_srv_normal_lighting_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "snorm_uav_srv_lighting";
    let Some((mut exec, _caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    const TEX_NORM: u64 = 946201;
    const TEX_VEL: u64 = 946202;
    const TEX_OUT: u64 = 946203;
    const BUF_RB_NORM: u64 = 946204;
    const BUF_RB_VEL: u64 = 946205;
    const BUF_RB_OUT: u64 = 946206;

    const PSO_CS: u64 = 946210;
    const PSO_GFX: u64 = 946211;

    let (cs_spv, cs_b) = compile_hlsl_stage(
        "entry946_snorm_write.hlsl",
        SNORM_WRITE_CS_HLSL,
        "main",
        "cs_6_0",
        ShaderStage::Compute,
        0,
    );
    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry946_snorm_vs.hlsl",
        FULLSCREEN_TRI_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry946_snorm_ps.hlsl",
        SNORM_LIGHT_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_cs_u0 = find_binding(&cs_b, &[10], 0);
    let b_cs_u1 = find_binding(&cs_b, &[10], 1);
    let b_ps_t0 = find_binding(&ps_b, &[1], 0);
    let b_ps_t1 = find_binding(&ps_b, &[1], 1);
    let b_ps_s0 = find_binding(&ps_b, &[3], 0);

    let resources = [
        make_tex2d_spec(TEX_NORM, W, H, 1, DXGI_FORMAT_R8G8B8A8_SNORM, false, false),
        make_tex2d_spec(TEX_VEL, W, H, 1, DXGI_FORMAT_R16G16_SNORM, false, false),
        make_tex2d_spec(TEX_OUT, W, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(BUF_RB_NORM, RB_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_VEL, RB_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_OUT, RB_BYTES as u64, false, true),
    ];

    let compute_psos = [D3d12ExecComputePsoSpec {
        id: PSO_CS,
        cs_spirv: cs_spv,
        bindings: cs_b,
    }];
    let gfx_pso = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &ps_b]),
        Vec::new(),
        Vec::new(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let cmds = vec![
        barrier_cmd(
            TEX_NORM,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            TEX_VEL,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_u0.spirv_binding,
                    kind: b_cs_u0.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_NORM,
                        mip_slice: 0,
                        view_dimension: 4,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_cs_u1.spirv_binding,
                    kind: b_cs_u1.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_VEL,
                        mip_slice: 0,
                        view_dimension: 4,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        barrier_cmd(
            TEX_NORM,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            TEX_VEL,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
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
            pso_id: PSO_GFX,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_t0.spirv_binding,
                    kind: b_ps_t0.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_NORM,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_SNORM,
                        view_dimension: 4,
                        shader_4_component_mapping: 0x1688,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_t1.spirv_binding,
                    kind: b_ps_t1.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_VEL,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: DXGI_FORMAT_R16G16_SNORM,
                        view_dimension: 4,
                        shader_4_component_mapping: 0x1688,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ps_s0.spirv_binding,
                    kind: b_ps_s0.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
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
                        max_lod: 1000.0,
                    },
                },
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_NORM,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_VEL,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            TEX_OUT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_NORM,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_NORM,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_VEL,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_VEL,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_OUT,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (BUF_RB_NORM, RB_BYTES),
                (BUF_RB_VEL, RB_BYTES),
                (BUF_RB_OUT, RB_BYTES),
            ],
            &[gfx_pso],
            &compute_psos,
            &cmds,
            None,
        )
        .expect("execute SNORM UAV->SRV lighting batch");

    let rb_norm = find_rb(&outcome.readback_buffers, BUF_RB_NORM);
    let rb_vel = find_rb(&outcome.readback_buffers, BUF_RB_VEL);
    let rb_out = find_rb(&outcome.readback_buffers, BUF_RB_OUT);

    let norm3 = |v: [f32; 3]| -> [f32; 3] {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / len, v[1] / len, v[2] / len]
    };
    let l1 = norm3([0.6, -0.5, 0.6245]);
    let l2 = norm3([-0.7, 0.4, 0.5916]);

    let mut max_snorm8_err = 0i32;
    let mut max_snorm16_err = 0i32;
    let mut max_lit_err = 0u8;
    let mut min_sn8_x = i8::MAX;
    let mut max_sn8_x = i8::MIN;
    let mut min_sn16_x = i16::MAX;
    let mut max_sn16_x = i16::MIN;

    for y in 0..H {
        for x in 0..W {
            let u = ((x as f32 + 0.5) / W as f32) * 2.0 - 1.0;
            let v = ((y as f32 + 0.5) / H as f32) * 2.0 - 1.0;
            let n = norm3([u * 0.85, v * 0.85, 0.55]);
            let sw = u * 0.5;
            let vel = [-u * 0.90, v * 0.75];

            let off = (y * PITCH + x * 4) as usize;
            let got_sn8 = [
                rb_norm[off] as i8,
                rb_norm[off + 1] as i8,
                rb_norm[off + 2] as i8,
                rb_norm[off + 3] as i8,
            ];
            let exp_sn8 = [
                snorm8_i8(n[0]),
                snorm8_i8(n[1]),
                snorm8_i8(n[2]),
                snorm8_i8(sw),
            ];
            min_sn8_x = min_sn8_x.min(got_sn8[0]);
            max_sn8_x = max_sn8_x.max(got_sn8[0]);
            for c in 0..4 {
                max_snorm8_err =
                    max_snorm8_err.max((i32::from(got_sn8[c]) - i32::from(exp_sn8[c])).abs());
            }

            let got_sn16 = [
                i16::from_le_bytes([rb_vel[off], rb_vel[off + 1]]),
                i16::from_le_bytes([rb_vel[off + 2], rb_vel[off + 3]]),
            ];
            let exp_sn16 = [snorm16_i16(vel[0]), snorm16_i16(vel[1])];
            min_sn16_x = min_sn16_x.min(got_sn16[0]);
            max_sn16_x = max_sn16_x.max(got_sn16[0]);
            for c in 0..2 {
                max_snorm16_err =
                    max_snorm16_err.max((i32::from(got_sn16[c]) - i32::from(exp_sn16[c])).abs());
            }

            // Decode quantized SNORM values for exact shading reference.
            let raw_n = [
                (f32::from(exp_sn8[0]) / 127.0).clamp(-1.0, 1.0),
                (f32::from(exp_sn8[1]) / 127.0).clamp(-1.0, 1.0),
                (f32::from(exp_sn8[2]) / 127.0).clamp(-1.0, 1.0),
                (f32::from(exp_sn8[3]) / 127.0).clamp(-1.0, 1.0),
            ];
            let raw_v = [
                (f32::from(exp_sn16[0]) / 32767.0).clamp(-1.0, 1.0),
                (f32::from(exp_sn16[1]) / 32767.0).clamp(-1.0, 1.0),
            ];
            let pn = norm3([
                raw_n[0] + raw_v[0] * 0.25,
                raw_n[1] + raw_v[1] * 0.25,
                raw_n[2].max(0.1),
            ]);
            let ndotl1 = (pn[0] * l1[0] + pn[1] * l1[1] + pn[2] * l1[2]).clamp(0.0, 1.0);
            let ndotl2 = (pn[0] * l2[0] + pn[1] * l2[1] + pn[2] * l2[2]).clamp(0.0, 1.0);
            let exp_lit = [
                unorm8(ndotl1 * 0.90 + 0.05),
                unorm8(ndotl2 * 0.85 + (raw_n[3] * 0.5 + 0.5).clamp(0.0, 1.0) * 0.15),
                unorm8(
                    (0.5 + 0.5 * raw_v[0]).clamp(0.0, 1.0) * 0.60
                        + (0.5 + 0.5 * raw_v[1]).clamp(0.0, 1.0) * 0.40,
                ),
                255,
            ];
            let got_lit = read_rgba8(rb_out, PITCH, x, y);
            max_lit_err = max_lit_err.max(max_rgba_diff(got_lit, exp_lit));
        }
    }

    eprintln!(
        "[entry946] {label}: sn8_x=[{min_sn8_x}..{max_sn8_x}] max_sn8_err={max_snorm8_err} sn16_x=[{min_sn16_x}..{max_sn16_x}] max_sn16_err={max_snorm16_err} max_lit_err={max_lit_err}"
    );
    assert!(
        min_sn8_x < -60 && max_sn8_x > 60,
        "{label}: expected full signed R8G8B8A8_SNORM range, got [{min_sn8_x}..{max_sn8_x}]"
    );
    assert!(
        min_sn16_x < -20000 && max_sn16_x > 20000,
        "{label}: expected full signed R16G16_SNORM range, got [{min_sn16_x}..{max_sn16_x}]"
    );
    assert!(
        max_snorm8_err <= 1,
        "{label}: R8G8B8A8_SNORM readback error {max_snorm8_err} > 1"
    );
    assert!(
        max_snorm16_err <= 2,
        "{label}: R16G16_SNORM readback error {max_snorm16_err} > 2"
    );
    assert!(
        max_lit_err <= 2,
        "{label}: SNORM normal-lit RGBA8 error {max_lit_err} > 2"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            TEX_NORM,
            TEX_VEL,
            TEX_OUT,
            BUF_RB_NORM,
            BUF_RB_VEL,
            BUF_RB_OUT,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: Stereo / Multi-View 2-Slice Texture2DArray RTV + 2-Slice D32_FLOAT
//         DSV Array Rendering
// ============================================================================

const STEREO_VS_HLSL: &str = r#"
cbuffer StereoEyes : register(b0) {
    float4 gEyeX;      // (left_eye_x, right_eye_x, focal, near_far_scale)
    float4 gProjDepth; // (near_z, far_z, 0, 0)
};

struct VsIn {
    float4 world_pos : POSITION;
    float4 color     : COLOR0;
};

struct VsOut {
    float4 pos     : SV_Position;
    float4 color   : COLOR0;
    uint   eye_idx : TEXCOORD0;
};

VsOut main(VsIn inp, uint iid : SV_InstanceID) {
    float eye_x = (iid == 0u) ? gEyeX.x : gEyeX.y;
    float focal = gEyeX.z;
    float z = inp.world_pos.z;
    float near_z = gProjDepth.x;
    float far_z = gProjDepth.y;

    float vx = inp.world_pos.x - eye_x;
    float vy = inp.world_pos.y;
    float ndc_z = (far_z * (z - near_z)) / (z * (far_z - near_z));

    VsOut o;
    o.pos = float4(vx * focal, vy * focal, ndc_z * z, z);
    o.color = inp.color;
    o.eye_idx = iid;
    return o;
}
"#;

const STEREO_GS_HLSL: &str = r#"
struct GsIn {
    float4 pos     : SV_Position;
    float4 color   : COLOR0;
    uint   eye_idx : TEXCOORD0;
};

struct GsOut {
    float4 pos    : SV_Position;
    float4 color  : COLOR0;
    uint   rt_idx : SV_RenderTargetArrayIndex;
};

[maxvertexcount(3)]
void main(triangle GsIn inp[3], inout TriangleStream<GsOut> stream) {
    [unroll]
    for (uint i = 0u; i < 3u; ++i) {
        GsOut o;
        o.pos = inp[i].pos;
        o.color = inp[i].color;
        o.rt_idx = inp[i].eye_idx;
        stream.Append(o);
    }
    stream.RestartStrip();
}
"#;

const STEREO_PS_HLSL: &str = r#"
struct PsIn {
    float4 pos   : SV_Position;
    float4 color : COLOR0;
};

float4 main(PsIn inp) : SV_Target {
    return inp.color;
}
"#;

#[test]
fn entry946_stereo_2slice_rtv_dsv_array_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "stereo_2slice_rtv_dsv_array";
    let Some((mut exec, _caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const SLICES: u32 = 2;
    const PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: usize = (PITCH * H) as usize;

    const TEX_COLOR_ARR: u64 = 946301;
    const TEX_DEPTH_ARR: u64 = 946302;
    const BUF_VB: u64 = 946303;
    const BUF_CB: u64 = 946304;
    const BUF_RB_LEFT: u64 = 946305;
    const BUF_RB_RIGHT: u64 = 946306;
    const PSO_STEREO: u64 = 946310;

    let (vs_spv, vs_b) = compile_hlsl_stage(
        "entry946_stereo_vs.hlsl",
        STEREO_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (gs_spv, gs_b) = compile_hlsl_stage(
        "entry946_stereo_gs.hlsl",
        STEREO_GS_HLSL,
        "main",
        "gs_6_0",
        ShaderStage::Geometry,
        0,
    );
    let (ps_spv, ps_b) = compile_hlsl_stage(
        "entry946_stereo_ps.hlsl",
        STEREO_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_vs_cb0 = find_binding(&vs_b, &[0], 0);

    // Near RED quad drawn FIRST (z=2.0), Far BLUE backdrop drawn SECOND (z=4.0).
    // Per-slice D32_FLOAT DSV MUST reject the far blue quad behind each eye's shifted red quad!
    let mut verts = Vec::<f32>::new();
    let push_world_quad =
        |out: &mut Vec<f32>, x0: f32, x1: f32, y0: f32, y1: f32, z: f32, col: [f32; 4]| {
            let tl = [x0, y1, z, 1.0];
            let tr = [x1, y1, z, 1.0];
            let br = [x1, y0, z, 1.0];
            let bl = [x0, y0, z, 1.0];
            for p in [tl, tr, br, tl, br, bl] {
                out.extend_from_slice(&p);
                out.extend_from_slice(&col);
            }
        };
    let red_col = [235.0 / 255.0, 45.0 / 255.0, 45.0 / 255.0, 1.0];
    let blue_col = [40.0 / 255.0, 110.0 / 255.0, 240.0 / 255.0, 1.0];
    // Near quad first:
    push_world_quad(&mut verts, -0.35, 0.35, -0.45, 0.45, 2.0, red_col);
    // Far backdrop second:
    push_world_quad(&mut verts, -2.0, 2.0, -1.6, 1.6, 4.0, blue_col);
    let vb_bytes = f32s_to_bytes(&verts);

    let left_eye_x = -0.45f32;
    let right_eye_x = 0.45f32;
    let focal = 1.5f32;
    let near_z = 0.5f32;
    let far_z = 10.0f32;
    let mut cb_bytes =
        f32s_to_bytes(&[left_eye_x, right_eye_x, focal, 0.0, near_z, far_z, 0.0, 0.0]);
    cb_bytes.resize(256, 0);

    let resources = [
        make_tex2d_array_spec(
            TEX_COLOR_ARR,
            W,
            H,
            SLICES,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_tex2d_array_spec(
            TEX_DEPTH_ARR,
            W,
            H,
            SLICES,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_buffer_spec(BUF_VB, vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_CB, cb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_RB_LEFT, RB_BYTES as u64, false, true),
        make_buffer_spec(BUF_RB_RIGHT, RB_BYTES as u64, false, true),
    ];

    let mut pso_stereo = base_gfx_pso(
        PSO_STEREO,
        vs_spv,
        Some(ps_spv),
        merge_bindings(&[&vs_b, &gs_b, &ps_b]),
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
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_stereo.gs_spirv = Some(gs_spv);
    pso_stereo.depth_enable = true;
    pso_stereo.depth_write = true;
    pso_stereo.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: TEX_COLOR_ARR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: SLICES,
            color: [15.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: TEX_DEPTH_ARR,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: SLICES,
            clear_flags: 1, // depth
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: TEX_COLOR_ARR,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: SLICES,
            }],
            dsv: Some(D3d12ExecRenderTarget {
                resource_id: TEX_DEPTH_ARR,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: SLICES,
            }),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(BUF_VB, 0, 32)],
        },
        // Single instanced draw (2 instances = Left Eye + Right Eye) draws near red quad FIRST,
        // then far blue quad SECOND into both slices simultaneously via SV_RenderTargetArrayIndex.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_STEREO,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_vs_cb0.spirv_binding,
                kind: b_vs_cb0.kind,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: BUF_CB,
                    offset: 0,
                    size: 256,
                },
            }],
            vertex_count: 12,
            instance_count: 2,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            TEX_COLOR_ARR,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_LEFT,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_COLOR_ARR,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: BUF_RB_RIGHT,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: TEX_COLOR_ARR,
            src_mip: 0,
            src_array_slice: 1,
        },
    ];

    let outcome = exec
        .execute_batch(
            &resources,
            &[(BUF_VB, &vb_bytes), (BUF_CB, &cb_bytes)],
            &[(BUF_RB_LEFT, RB_BYTES), (BUF_RB_RIGHT, RB_BYTES)],
            &[pso_stereo],
            &[],
            &cmds,
            None,
        )
        .expect("execute stereo 2-slice RTV + DSV array batch");

    let rb_left = find_rb(&outcome.readback_buffers, BUF_RB_LEFT);
    let rb_right = find_rb(&outcome.readback_buffers, BUF_RB_RIGHT);

    let project_bounds = |eye_x: f32, x0: f32, x1: f32, y0: f32, y1: f32, z: f32| -> [f32; 4] {
        let nx0 = ((x0 - eye_x) * focal) / z;
        let nx1 = ((x1 - eye_x) * focal) / z;
        let ny0 = (y1 * focal) / z; // top in NDC
        let ny1 = (y0 * focal) / z; // bottom in NDC
        let px0 = (nx0 * 0.5 + 0.5) * W as f32;
        let px1 = (nx1 * 0.5 + 0.5) * W as f32;
        let py0 = (0.5 - ny0 * 0.5) * H as f32;
        let py1 = (0.5 - ny1 * 0.5) * H as f32;
        [px0, py0, px1, py1]
    };

    let analyze_slice = |rb: &[u8], eye_x: f32, slice_name: &str| -> (usize, usize, f32) {
        let near_b = project_bounds(eye_x, -0.35, 0.35, -0.45, 0.45, 2.0);
        let far_b = project_bounds(eye_x, -2.0, 2.0, -1.6, 1.6, 4.0);

        let mut red_count = 0usize;
        let mut blue_count = 0usize;
        let mut red_sum_x = 0.0f32;
        let mut interior_mismatches = 0usize;

        for y in 0..H {
            for x in 0..W {
                let p = read_rgba8(rb, PITCH, x, y);
                let is_red = p[0] > 200 && p[1] < 80 && p[2] < 80;
                let is_blue = p[2] > 200 && p[0] < 80;
                if is_red {
                    red_count += 1;
                    red_sum_x += x as f32 + 0.5;
                } else if is_blue {
                    blue_count += 1;
                }

                // Strictly inside (1 px margin from edges) verify exact occlusion!
                let fx = x as f32 + 0.5;
                let fy = y as f32 + 0.5;
                let in_near = fx > near_b[0] + 1.0
                    && fx < near_b[2] - 1.0
                    && fy > near_b[1] + 1.0
                    && fy < near_b[3] - 1.0;
                let out_near = fx < near_b[0] - 1.0
                    || fx > near_b[2] + 1.0
                    || fy < near_b[1] - 1.0
                    || fy > near_b[3] + 1.0;
                let in_far = fx > far_b[0] + 1.0
                    && fx < far_b[2] - 1.0
                    && fy > far_b[1] + 1.0
                    && fy < far_b[3] - 1.0;

                if (in_near && !is_red) || (out_near && in_far && !is_blue) {
                    interior_mismatches += 1;
                }
            }
        }
        assert_eq!(
            interior_mismatches, 0,
            "{label} ({slice_name}): {interior_mismatches} interior pixels failed depth occlusion / stereo projection"
        );
        assert!(
            red_count >= 250 && blue_count >= 1000,
            "{label} ({slice_name}): unexpected pixel counts red={red_count} blue={blue_count}"
        );
        let centroid_x = red_sum_x / red_count as f32;
        (red_count, blue_count, centroid_x)
    };

    let (l_red, l_blue, l_cx) = analyze_slice(rb_left, left_eye_x, "left_eye");
    let (r_red, r_blue, r_cx) = analyze_slice(rb_right, right_eye_x, "right_eye");
    let parallax_px = l_cx - r_cx;
    // Expected parallax: ((0 - (-0.45))*1.5/2 - (0 - 0.45)*1.5/2) * 32 = 0.675 * 32 = 21.6 px!
    let expected_parallax_px = ((right_eye_x - left_eye_x) * focal / 2.0) * (W as f32 * 0.5);

    eprintln!(
        "[entry946] {label}: left(red={l_red}, blue={l_blue}, cx={l_cx:.2}) right(red={r_red}, blue={r_blue}, cx={r_cx:.2}) parallax_dx={parallax_px:.2}px (expected={expected_parallax_px:.2}px)"
    );
    assert!(
        (parallax_px - expected_parallax_px).abs() <= 1.5,
        "{label}: stereo parallax shift mismatch: got {parallax_px:.2}px expected {expected_parallax_px:.2}px"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            TEX_COLOR_ARR,
            TEX_DEPTH_ARR,
            BUF_VB,
            BUF_CB,
            BUF_RB_LEFT,
            BUF_RB_RIGHT,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 4: Anisotropic Filtering (max_anisotropy=16) + MipLODBias + Depth
//         Comparison Sampler (SampleCmpLevelZero) Grazing-Angle Verification
// ============================================================================

const GRAZING_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos_uv : POSITION; // (ndc_x, ndc_y, u, v)
};

struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VsOut main(VsIn inp) {
    VsOut o;
    o.pos = float4(inp.pos_uv.xy, 0.5, 1.0);
    o.uv = inp.pos_uv.zw;
    return o;
}
"#;

const GRAZING_PS_HLSL: &str = r#"
Texture2D<float4> gMipTex : register(t0);
SamplerState gSamp        : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target {
    return gMipTex.Sample(gSamp, inp.uv);
}
"#;

const SHADOW_DEPTH_VS_HLSL: &str = r#"
struct VsIn {
    float4 pos : POSITION;
};

float4 main(VsIn inp) : SV_Position {
    return inp.pos;
}
"#;

const SHADOW_CMP_PS_HLSL: &str = r#"
Texture2D<float> gShadowMap          : register(t0);
SamplerComparisonState gShadowCmp    : register(s0);

struct PsIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn inp) : SV_Target {
    float lit = gShadowMap.SampleCmpLevelZero(gShadowCmp, inp.uv, 0.50);
    return float4(lit, lit, lit, 1.0);
}
"#;

#[test]
fn entry946_aniso_miplodbias_shadowcmp_dual_adapter() {
    let _guard = gpu_test_lock();
    let label = "aniso_miplodbias_shadowcmp";
    let Some((mut exec, _caps, cache_dir)) = open_executor(label) else {
        return;
    };

    const OUT_W: u32 = 128;
    const OUT_H: u32 = 64;
    const OUT_PITCH: u32 = aligned_pitch(OUT_W * 4);
    const OUT_RB_BYTES: usize = (OUT_PITCH * OUT_H) as usize;

    const TEX_W: u32 = 64;
    const TEX_H: u32 = 64;
    const MIP_LEVELS: u32 = 5; // 64, 32, 16, 8, 4
    const SHADOW_DIM: u32 = 32;

    const TEX_MIP: u64 = 946401;
    const BUF_MIP_UPLOAD: u64 = 946402;
    const TEX_SHADOW: u64 = 946403;
    const BUF_SHADOW_VB: u64 = 946404;
    const BUF_STRIP_VB: u64 = 946405;
    const TEX_OUT: u64 = 946406;
    const BUF_RB: u64 = 946407;

    const PSO_GRAZING: u64 = 946410;
    const PSO_SHADOW_DEPTH: u64 = 946411;
    const PSO_SHADOW_CMP: u64 = 946412;

    let (graz_vs_spv, graz_vs_b) = compile_hlsl_stage(
        "entry946_grazing_vs.hlsl",
        GRAZING_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (graz_ps_spv, graz_ps_b) = compile_hlsl_stage(
        "entry946_grazing_ps.hlsl",
        GRAZING_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );
    let (sh_vs_spv, sh_vs_b) = compile_hlsl_stage(
        "entry946_shadow_depth_vs.hlsl",
        SHADOW_DEPTH_VS_HLSL,
        "main",
        "vs_6_0",
        ShaderStage::Vertex,
        0,
    );
    let (sh_ps_spv, sh_ps_b) = compile_hlsl_stage(
        "entry946_shadow_cmp_ps.hlsl",
        SHADOW_CMP_PS_HLSL,
        "main",
        "ps_6_0",
        ShaderStage::Fragment,
        PS_SPIRV_BINDING_OFFSET,
    );

    let b_graz_t0 = find_binding(&graz_ps_b, &[1], 0);
    let b_graz_s0 = find_binding(&graz_ps_b, &[3], 0);
    let b_sh_t0 = find_binding(&sh_ps_b, &[1], 0);
    let b_sh_s0 = find_binding(&sh_ps_b, &[3], 0);

    // Build 5-mip diagnostic texture upload buffer:
    // Mip 0 (64x64): crisp 4-texel wide vertical RED/BLUE stripes (high U contrast, zero V variation).
    // Mip 1 (32x32): solid YELLOW [230, 220, 20, 255]
    // Mip 2 (16x16): solid GREEN  [20, 220, 40, 255]
    // Mip 3 ( 8x 8): solid GREEN  [20, 220, 40, 255]
    // Mip 4 ( 4x 4): solid MAGENTA [220, 30, 220, 255]
    let mut mip_upload = Vec::<u8>::new();
    let mut mip_layouts = Vec::<(u32, u64, u32, u32, u32)>::new(); // (mip, offset, pitch, w, h)
    for m in 0..MIP_LEVELS {
        // Align each mip start offset to 512 bytes (D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT).
        let aligned_off = (mip_upload.len()).div_ceil(512) * 512;
        mip_upload.resize(aligned_off, 0);
        let mw = (TEX_W >> m).max(1);
        let mh = (TEX_H >> m).max(1);
        let mpitch = aligned_pitch(mw * 4);
        mip_layouts.push((m, aligned_off as u64, mpitch, mw, mh));

        let mut mip_bytes = vec![0u8; (mpitch * mh) as usize];
        for y in 0..mh {
            for x in 0..mw {
                let px: [u8; 4] = match m {
                    0 => {
                        if (x / 4) % 2 == 0 {
                            [240, 20, 20, 255]
                        } else {
                            [20, 20, 240, 255]
                        }
                    }
                    1 => [230, 220, 20, 255],
                    2 | 3 => [20, 220, 40, 255],
                    _ => [220, 30, 220, 255],
                };
                let off = (y * mpitch + x * 4) as usize;
                mip_bytes[off..off + 4].copy_from_slice(&px);
            }
        }
        mip_upload.extend_from_slice(&mip_bytes);
    }

    // Build strip quads in one vertex buffer (4 strips x 6 vertices):
    // Strips 0..2 span 32x64 px with u in [0.0..0.5] (du/dx * 64 = 1.0 -> lod_min = 0.0)
    // and v in [0.0..8.0] (dv/dy * 64 = 8.0 -> lod_max = 3.0, anisotropy ratio = 8:1).
    // Strip 3 spans 32x64 px with uv in [0..1] for SampleCmpLevelZero shadow comparison.
    let mut strip_verts = Vec::<f32>::new();
    let push_strip = |out: &mut Vec<f32>, strip_idx: u32, u1: f32, v1: f32| {
        let x0 = (strip_idx * 32) as f32;
        let x1 = ((strip_idx + 1) * 32) as f32;
        let nx0 = (x0 / OUT_W as f32) * 2.0 - 1.0;
        let nx1 = (x1 / OUT_W as f32) * 2.0 - 1.0;
        let tl = [nx0, 1.0, 0.0, 0.0];
        let tr = [nx1, 1.0, u1, 0.0];
        let br = [nx1, -1.0, u1, v1];
        let bl = [nx0, -1.0, 0.0, v1];
        for v in [tl, tr, br, tl, br, bl] {
            out.extend_from_slice(&v);
        }
    };
    push_strip(&mut strip_verts, 0, 0.5, 8.0); // Strip 0: Isotropic linear
    push_strip(&mut strip_verts, 1, 0.5, 8.0); // Strip 1: Anisotropic 16x, bias=0
    push_strip(&mut strip_verts, 2, 0.5, 8.0); // Strip 2: Anisotropic 16x, bias=+4.0
    push_strip(&mut strip_verts, 3, 1.0, 1.0); // Strip 3: Shadow SampleCmpLevelZero
    let strip_vb_bytes = f32s_to_bytes(&strip_verts);

    // Shadow depth scene: top half (y in [0..16]) at depth 0.25 (occluder), bottom half at 0.75.
    let mut sh_verts = Vec::<f32>::new();
    let push_depth_quad = |out: &mut Vec<f32>, ny_top: f32, ny_bot: f32, z: f32| {
        let tl = [-1.0, ny_top, z, 1.0];
        let tr = [1.0, ny_top, z, 1.0];
        let br = [1.0, ny_bot, z, 1.0];
        let bl = [-1.0, ny_bot, z, 1.0];
        for p in [tl, tr, br, tl, br, bl] {
            out.extend_from_slice(&p);
        }
    };
    push_depth_quad(&mut sh_verts, 1.0, 0.0, 0.25); // Top half of shadow map: z=0.25
    push_depth_quad(&mut sh_verts, 0.0, -1.0, 0.75); // Bottom half of shadow map: z=0.75
    let shadow_vb_bytes = f32s_to_bytes(&sh_verts);

    let resources = [
        make_tex2d_spec(
            TEX_MIP,
            TEX_W,
            TEX_H,
            MIP_LEVELS,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            false,
        ),
        make_buffer_spec(BUF_MIP_UPLOAD, mip_upload.len() as u64, true, false),
        make_tex2d_spec(
            TEX_SHADOW,
            SHADOW_DIM,
            SHADOW_DIM,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_buffer_spec(BUF_SHADOW_VB, shadow_vb_bytes.len() as u64, true, false),
        make_buffer_spec(BUF_STRIP_VB, strip_vb_bytes.len() as u64, true, false),
        make_tex2d_spec(
            TEX_OUT,
            OUT_W,
            OUT_H,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(BUF_RB, OUT_RB_BYTES as u64, false, true),
    ];

    let pos_uv_input = (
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
    );

    let pso_grazing = base_gfx_pso(
        PSO_GRAZING,
        graz_vs_spv.clone(),
        Some(graz_ps_spv),
        merge_bindings(&[&graz_vs_b, &graz_ps_b]),
        pos_uv_input.0.clone(),
        pos_uv_input.1.clone(),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let mut pso_shadow_depth = base_gfx_pso(
        PSO_SHADOW_DEPTH,
        sh_vs_spv,
        None,
        sh_vs_b,
        pos_uv_input.0.clone(),
        pos_uv_input.1.clone(),
        &[],
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_shadow_depth.depth_enable = true;
    pso_shadow_depth.depth_write = true;
    pso_shadow_depth.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let pso_shadow_cmp = base_gfx_pso(
        PSO_SHADOW_CMP,
        graz_vs_spv,
        Some(sh_ps_spv),
        merge_bindings(&[&graz_vs_b, &sh_ps_b]),
        pos_uv_input.0,
        pos_uv_input.1,
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    );

    let mut cmds = Vec::new();

    // 1) Upload all 5 mip levels of TEX_MIP.
    cmds.push(barrier_cmd(
        TEX_MIP,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    ));
    for &(mip, offset, pitch, mw, mh) in &mip_layouts {
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_MIP,
            dst_mip: mip,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: BUF_MIP_UPLOAD,
            src_offset: offset,
            row_pitch: pitch,
            width: mw,
            height: mh,
            depth: 1,
        });
    }
    cmds.push(barrier_cmd(
        TEX_MIP,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));

    // 2) Render D32_FLOAT shadow depth map (top=0.25, bottom=0.75).
    cmds.push(D3d12ExecCommand::ClearDsv {
        resource_id: TEX_SHADOW,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        clear_flags: 1,
        depth: 1.0,
        stencil: 0,
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: Vec::new(),
        dsv: Some(D3d12ExecRenderTarget::mip(TEX_SHADOW, 0)),
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        SHADOW_DIM as f32,
        SHADOW_DIM as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        SHADOW_DIM as i32,
        SHADOW_DIM as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(BUF_SHADOW_VB, 0, 16)],
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_SHADOW_DEPTH,
        bindings: Vec::new(),
        vertex_count: 12,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(barrier_cmd(
        TEX_SHADOW,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));

    // 3) Render 4 diagnostic strips into 128x64 RGBA8 output.
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: TEX_OUT,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(TEX_OUT, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        OUT_W as f32,
        OUT_H as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        OUT_W as i32,
        OUT_H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(BUF_STRIP_VB, 0, 16)],
    });

    let make_mip_bindings =
        |filter: u32, max_anisotropy: u32, mip_lod_bias: f32| -> Vec<D3d12ExecBoundSlot> {
            vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_graz_t0.spirv_binding,
                    kind: b_graz_t0.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: TEX_MIP,
                        most_detailed_mip: 0,
                        mip_levels: MIP_LEVELS,
                        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        view_dimension: 4,
                        shader_4_component_mapping: 0x1688,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_graz_s0.spirv_binding,
                    kind: b_graz_s0.kind,
                    stages: SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter,
                        address_u: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        address_v: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        address_w: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        mip_lod_bias,
                        max_anisotropy,
                        comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 1000.0,
                    },
                },
            ]
        };

    // Strip 0: Isotropic linear (max_anisotropy=1, bias=0.0) -> Mip 3 GREEN
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_GRAZING,
        bindings: make_mip_bindings(D3D12_FILTER_MIN_MAG_MIP_LINEAR, 1, 0.0),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    // Strip 1: Anisotropic 16x (bias=0.0) -> Mip 0 crisp RED/BLUE stripes
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_GRAZING,
        bindings: make_mip_bindings(D3D12_FILTER_ANISOTROPIC, 16, 0.0),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 6,
        first_instance: 0,
    });
    // Strip 2: Anisotropic 16x with positive MipLODBias=+4.0 -> Mip 4 MAGENTA
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_GRAZING,
        bindings: make_mip_bindings(D3D12_FILTER_ANISOTROPIC, 16, 4.0),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 12,
        first_instance: 0,
    });
    // Strip 3: Depth Comparison Sampler (SampleCmpLevelZero)
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_SHADOW_CMP,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: b_sh_t0.spirv_binding,
                kind: b_sh_t0.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: TEX_SHADOW,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    dxgi_format: DXGI_FORMAT_R32_FLOAT,
                    view_dimension: 4,
                    shader_4_component_mapping: 0x1688,
                    first_array_slice: 0,
                    array_size: 1,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: b_sh_s0.spirv_binding,
                kind: b_sh_s0.kind,
                stages: SHADER_STAGE_FRAGMENT_BIT,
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
                    max_lod: 1000.0,
                },
            },
        ],
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 18,
        first_instance: 0,
    });

    cmds.push(barrier_cmd(
        TEX_OUT,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: BUF_RB,
        dst_offset: 0,
        row_pitch: OUT_PITCH,
        width: OUT_W,
        height: OUT_H,
        src_tex_id: TEX_OUT,
        src_mip: 0,
        src_array_slice: 0,
    });

    let outcome = exec
        .execute_batch(
            &resources,
            &[
                (BUF_MIP_UPLOAD, &mip_upload),
                (BUF_SHADOW_VB, &shadow_vb_bytes),
                (BUF_STRIP_VB, &strip_vb_bytes),
            ],
            &[(BUF_RB, OUT_RB_BYTES)],
            &[pso_grazing, pso_shadow_depth, pso_shadow_cmp],
            &[],
            &cmds,
            None,
        )
        .expect("execute aniso + MipLODBias + SampleCmpLevelZero batch");

    let rb = find_rb(&outcome.readback_buffers, BUF_RB);

    // Strip 0 (Isotropic linear): interior pixels must select Mip 3 GREEN [20, 220, 40].
    let mut s0_green_px = 0usize;
    let mut s0_g_sum = 0u64;
    for y in 4..(OUT_H - 4) {
        for x in 2..30 {
            let p = read_rgba8(rb, OUT_PITCH, x, y);
            s0_g_sum += u64::from(p[1]);
            if p[1] > 180 && p[0] < 60 && p[2] < 80 {
                s0_green_px += 1;
            }
        }
    }

    // Strip 1 (Anisotropic 16x, bias=0.0): interior pixels must select Mip 0 RED/BLUE stripes!
    let mut s1_red_px = 0usize;
    let mut s1_blue_px = 0usize;
    let mut s1_g_sum = 0u64;
    for y in 4..(OUT_H - 4) {
        for x in 34..62 {
            let p = read_rgba8(rb, OUT_PITCH, x, y);
            s1_g_sum += u64::from(p[1]);
            if p[0] > 170 && p[2] < 90 && p[1] < 80 {
                s1_red_px += 1;
            } else if p[2] > 170 && p[0] < 90 && p[1] < 80 {
                s1_blue_px += 1;
            }
        }
    }

    // Strip 2 (Anisotropic 16x, MipLODBias=+4.0): interior pixels must select Mip 4 MAGENTA [220, 30, 220].
    let mut s2_magenta_px = 0usize;
    for y in 4..(OUT_H - 4) {
        for x in 66..94 {
            let p = read_rgba8(rb, OUT_PITCH, x, y);
            if p[0] > 180 && p[2] > 180 && p[1] < 80 {
                s2_magenta_px += 1;
            }
        }
    }

    // Strip 3 (Shadow depth comparison SampleCmpLevelZero, ref_z=0.50):
    // Top region (y in 4..28) -> shadowed (0), bottom region (y in 36..60) -> lit (255),
    // boundary (y in 30..34) -> intermediate PCF blend or sharp transition.
    let mut s3_dark_top = 0usize;
    let mut s3_lit_bot = 0usize;
    let mut s3_pcf_mid = 0usize;
    for y in 4..28 {
        for x in 98..126 {
            let p = read_rgba8(rb, OUT_PITCH, x, y);
            if p[0] <= 2 && p[1] <= 2 && p[2] <= 2 {
                s3_dark_top += 1;
            }
        }
    }
    for y in 36..60 {
        for x in 98..126 {
            let p = read_rgba8(rb, OUT_PITCH, x, y);
            if p[0] >= 253 && p[1] >= 253 && p[2] >= 253 {
                s3_lit_bot += 1;
            }
        }
    }
    for y in 30..34 {
        for x in 98..126 {
            let p = read_rgba8(rb, OUT_PITCH, x, y);
            if p[0] > 10 && p[0] < 245 {
                s3_pcf_mid += 1;
            }
        }
    }

    let interior_total = (56 * 28) as usize; // 1568 pixels per strip
    let s0_avg_g = s0_g_sum as f32 / interior_total as f32;
    let s1_avg_g = s1_g_sum as f32 / interior_total as f32;
    let shadow_half_total = (24 * 28) as usize; // 672 pixels

    eprintln!(
        "[entry946] {label}: s0_iso_green={s0_green_px}/{interior_total} (avg_g={s0_avg_g:.1}) s1_aniso16(red={s1_red_px}, blue={s1_blue_px}, avg_g={s1_avg_g:.1}) s2_bias4_magenta={s2_magenta_px}/{interior_total} s3_shadow(dark={s3_dark_top}/{shadow_half_total}, lit={s3_lit_bot}/{shadow_half_total}, pcf_edge={s3_pcf_mid})"
    );
    assert_eq!(
        s0_green_px, interior_total,
        "{label}: Strip 0 (isotropic) expected all Mip 3 GREEN pixels"
    );
    assert!(
        s1_red_px >= 400 && s1_blue_px >= 400 && s1_avg_g < 40.0,
        "{label}: Strip 1 (aniso 16x) failed to preserve Mip 0 red/blue stripes (red={s1_red_px}, blue={s1_blue_px}, avg_g={s1_avg_g:.1})"
    );
    assert_eq!(
        s2_magenta_px, interior_total,
        "{label}: Strip 2 (MipLODBias=+4.0) expected all Mip 4 MAGENTA pixels"
    );
    assert_eq!(
        s3_dark_top, shadow_half_total,
        "{label}: Strip 3 shadow top expected fully shadowed"
    );
    assert_eq!(
        s3_lit_bot, shadow_half_total,
        "{label}: Strip 3 shadow bottom expected fully lit"
    );
    assert!(
        s3_pcf_mid > 0,
        "{label}: Strip 3 shadow comparison expected PCF-filtered intermediate pixels along depth step"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            TEX_MIP,
            BUF_MIP_UPLOAD,
            TEX_SHADOW,
            BUF_SHADOW_VB,
            BUF_STRIP_VB,
            TEX_OUT,
            BUF_RB,
        ],
        label,
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
