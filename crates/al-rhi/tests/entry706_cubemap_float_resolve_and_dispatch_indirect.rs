//! Entry #706: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. `TextureCube` (6 faces) and `TextureCubeArray` (2 cubes = 12 faces) `SampleLevel` readback:
//!    uploads 6 distinct solid colors to a 6-layer cube texture and 12 distinct solid colors to
//!    a 12-layer cube array texture, samples all 6 face directions across row 0 (`TextureCube`),
//!    row 1 (`TextureCubeArray` slice 0), row 2 (`TextureCubeArray` slice 1), and row 3
//!    (`TextureCube` view offset to `first_array_slice = 6`), using both exact axis vectors and
//!    tilted off-axis vectors via `SampleLevel`. Asserts exact color readback on every pixel.
//! 2. `R16G16B16A16_FLOAT` 4x MSAA `ResolveSubresource` + sub-box `CopyTextureToTextureRegion`:
//!    clears a 4x MSAA `R16G16B16A16_FLOAT` target to HDR `(0.5, 1.5, 0.0, 1.0)`, draws a
//!    diagonal half-covered triangle with HDR color `(2.5, 0.5, 4.0, 1.0)`, resolves into a
//!    single-sample `R16G16B16A16_FLOAT` texture, copies an interior sub-box into a third
//!    texture pre-cleared to HDR sentinel `(3.0, 7.0, 5.0, 0.5)`, and verifies bit-exact HDR
//!    values (> 1.0 unclamped), exact 4x MSAA partial-coverage edge blends, and exact sub-box
//!    offsets and exterior sentinels.
//! 3. GPU-driven `ExecuteIndirect` (`D3d12ExecIndirectArg::Dispatch`) + `RWStructuredBuffer`
//!    atomics: runs a setup compute pass that writes indirect dispatch dimensions `(4, 2, 1)`
//!    into a device-local GPU argument buffer at non-zero byte offset 16, transitions it from
//!    `UNORDERED_ACCESS` to `INDIRECT_ARGUMENT`, invokes `ExecuteIndirect` to dispatch the
//!    `[numthreads(8, 4, 1)]` worker shader, accumulates thread/workgroup/id sums and per-lane
//!    unique signatures via `InterlockedAdd` + `InterlockedCompareExchange`, and verifies exact
//!    readback plus untouched sentinel slots.
//! 4. Zero-leak teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecIndirectArg, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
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
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
const D3D_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;
const D3D12_RESOURCE_STATE_RESOLVE_DEST: u32 = 0x0000_1000;
const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: u32 = 0x0000_2000;

struct AdapterCaps {
    name: String,
    color_sample_counts: u32,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry706")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry706_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry706 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        color_sample_counts: info.framebuffer_color_sample_counts,
    };
    eprintln!(
        "[entry706] {label}: adapter={} vendor=0x{:04x} device=0x{:04x} color_samples=0x{:x}",
        caps.name, info.vendor_id, info.device_id, caps.color_sample_counts,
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

fn find_binding(
    bindings: &[D3d12ExecShaderBindingSpec],
    kind: u32,
    register: u32,
) -> D3d12ExecShaderBindingSpec {
    *bindings
        .iter()
        .find(|b| b.kind == kind && b.register == register && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={register} in {bindings:?}"))
}

fn compile_hlsl_opt(
    source_name: &str,
    src: &str,
    entry_point: &str,
    target: &str,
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
    .unwrap_or_else(|e| panic!("HLSL compile failed for {source_name} ({target}): {e:?}"));
    let mut words = compiled.spirv.words;
    if binding_offset != 0 {
        shift_spirv_bindings(&mut words, binding_offset);
    }
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    (opt, convert_bindings(&compiled.bindings, binding_offset))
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
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn make_tex2d_msaa_spec(
    id: u64,
    width: u32,
    height: u32,
    sample_count: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels: 1,
            sample_count,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    sample_count: u32,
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
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_COMPARISON_FUNC_ALWAYS,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count,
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
        num_rts: u32::from(rtv_format != 0),
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn srv_cube_slot(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
    view_dimension: u32,
    first_array_slice: u32,
    array_size: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id,
            most_detailed_mip: 0,
            mip_levels: 1,
            dxgi_format,
            view_dimension,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice,
            array_size,
        },
    }
}

fn point_sampler_slot(spirv_binding: u32, stages: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: D3D12_COMPARISON_FUNC_NEVER,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
        },
    }
}

fn uav_buf_slot(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 4,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn barrier_cmd(id: u64, before: u32, after: u32) -> D3d12ExecCommand {
    D3d12ExecCommand::ResourceBarrier {
        resource_id: id,
        before,
        after,
    }
}

fn find_readback(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn sample_rgba8(buf: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn sample_rgba16f(buf: &[u8], pitch: u32, x: u32, y: u32) -> [f32; 4] {
    let off = (y * pitch + x * 8) as usize;
    [
        f16_to_f32(read_u16(buf, off)),
        f16_to_f32(read_u16(buf, off + 2)),
        f16_to_f32(read_u16(buf, off + 4)),
        f16_to_f32(read_u16(buf, off + 6)),
    ]
}

fn sample_rgba16f_bits(buf: &[u8], pitch: u32, x: u32, y: u32) -> [u16; 4] {
    let off = (y * pitch + x * 8) as usize;
    [
        read_u16(buf, off),
        read_u16(buf, off + 2),
        read_u16(buf, off + 4),
        read_u16(buf, off + 6),
    ]
}

fn make_solid_rgba8_upload(width: u32, height: u32, rgba: [u8; 4]) -> (Vec<u8>, u32) {
    let pitch = aligned_pitch(width * 4);
    let mut bytes = vec![0u8; (pitch * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let off = (y * pitch + x * 4) as usize;
            bytes[off..off + 4].copy_from_slice(&rgba);
        }
    }
    (bytes, pitch)
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    let _ = exec.evict_resources(ids);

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
    let _ = exec.evict_resources(ids);

    let recycled = exec.recycled_slab_stats();
    let tracked = exec.tracked_allocated_bytes();
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry706 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
        recycled,
    );
    assert_eq!(
        ring.active_slab_count, 0,
        "{label}: active slab leak remains"
    );
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident slab byte leak remains"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending resource destroys remain"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires remain"
    );
    assert_eq!(tracked, 0, "{label}: tracked allocated bytes leak remains");
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak remains");
}

// ============================================================================
// Test 1: TextureCube (6 faces) and TextureCubeArray (2 cubes = 12 faces)
//         upload and SampleLevel readback across exact and tilted directions
// ============================================================================

#[test]
fn entry706_cubemap_and_cubearray_sample_level_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("cubemap_and_cubearray") else {
        return;
    };

    const FACE_SZ: u32 = 8;
    const TILE_SZ: u32 = 8;
    const RT_W: u32 = 6 * TILE_SZ; // 48
    const RT_H: u32 = 4 * TILE_SZ; // 32

    const ID_CUBE: u64 = 706_101;
    const ID_CUBE_ARR: u64 = 706_102;
    const ID_RT: u64 = 706_103;
    const ID_RB: u64 = 706_104;
    const ID_UPLOAD_BASE: u64 = 706_200;
    const PSO_GFX: u64 = 706_301;

    // 6 solid face colors for TextureCube (+X, -X, +Y, -Y, +Z, -Z).
    let cube_colors: [[u8; 4]; 6] = [
        [240, 32, 32, 255],  // +X
        [32, 220, 48, 255],  // -X
        [40, 80, 245, 255],  // +Y
        [245, 210, 30, 255], // -Y
        [230, 40, 220, 255], // +Z
        [28, 225, 235, 255], // -Z
    ];
    // 12 solid face colors for TextureCubeArray (2 cubes x 6 faces).
    let cube_arr_colors: [[u8; 4]; 12] = [
        // Cube 0
        [180, 64, 24, 255],  // +X
        [24, 172, 92, 255],  // -X
        [68, 112, 212, 255], // +Y
        [204, 168, 72, 255], // -Y
        [192, 76, 176, 255], // +Z
        [64, 188, 196, 255], // -Z
        // Cube 1
        [120, 244, 148, 255], // +X
        [252, 128, 88, 255],  // -X
        [144, 96, 248, 255],  // +Y
        [96, 236, 200, 255],  // -Y
        [248, 192, 112, 255], // +Z
        [116, 164, 252, 255], // -Z
    ];

    let vs_hlsl = r#"
struct VsOut {
    float4 pos : SV_Position;
};
VsOut main(uint vid : SV_VertexID) {
    float2 p = float2((vid == 2) ? 3.0 : -1.0, (vid == 1) ? 3.0 : -1.0);
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    return o;
}
"#;
    let ps_hlsl = r#"
TextureCube<float4> gCube : register(t0);
TextureCubeArray<float4> gCubeArr : register(t1);
TextureCube<float4> gCubeSlice1 : register(t2);
SamplerState gSamp : register(s0);

struct PsIn {
    float4 pos : SV_Position;
};

float4 main(PsIn input) : SV_Target {
    uint px = (uint)input.pos.x;
    uint py = (uint)input.pos.y;
    uint face = min(px / 8u, 5u);
    uint row = min(py / 8u, 3u);
    uint ly = py % 8u;
    float tilt = (ly < 4u) ? 0.0 : 0.2;
    float tilt2 = (ly < 4u) ? 0.0 : -0.15;

    float3 dir;
    if (face == 0u)      dir = float3( 1.0,  tilt,  tilt2); // +X
    else if (face == 1u) dir = float3(-1.0,  tilt2, tilt);  // -X
    else if (face == 2u) dir = float3( tilt,  1.0,  tilt2); // +Y
    else if (face == 3u) dir = float3( tilt2, -1.0, tilt);  // -Y
    else if (face == 4u) dir = float3( tilt,  tilt2,  1.0); // +Z
    else                 dir = float3( tilt2, tilt,  -1.0); // -Z

    if (row == 0u) {
        return gCube.SampleLevel(gSamp, dir, 0.0);
    } else if (row == 1u) {
        return gCubeArr.SampleLevel(gSamp, float4(dir, 0.0), 0.0);
    } else if (row == 2u) {
        return gCubeArr.SampleLevel(gSamp, float4(dir, 1.0), 0.0);
    } else {
        return gCubeSlice1.SampleLevel(gSamp, dir, 0.0);
    }
}
"#;
    let (vs_spv, _) = compile_hlsl_opt("entry706_cube.vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "entry706_cube.ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let t0 = find_binding(&ps_b, 1, 0);
    let t1 = find_binding(&ps_b, 1, 1);
    let t2 = find_binding(&ps_b, 1, 2);
    let s0 = find_binding(&ps_b, 3, 0);

    let pso = base_gfx_pso(PSO_GFX, vs_spv, ps_spv, ps_b, DXGI_FORMAT_R8G8B8A8_UNORM, 1);
    let rt_pitch = aligned_pitch(RT_W * 4);
    let rb_bytes = (rt_pitch * RT_H) as u64;

    let mut resources = vec![
        make_tex2d_array_spec(ID_CUBE, FACE_SZ, FACE_SZ, 6, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_tex2d_array_spec(
            ID_CUBE_ARR,
            FACE_SZ,
            FACE_SZ,
            12,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_tex2d_spec(ID_RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
        make_buffer_spec(ID_RB, rb_bytes, false, true),
    ];
    let mut upload_data = Vec::new();
    let mut cmds = Vec::new();
    let mut all_ids = vec![ID_CUBE, ID_CUBE_ARR, ID_RT, ID_RB];

    // Upload 6 faces for TextureCube.
    for (face, &color) in cube_colors.iter().enumerate() {
        let up_id = ID_UPLOAD_BASE + face as u64;
        let (bytes, pitch) = make_solid_rgba8_upload(FACE_SZ, FACE_SZ, color);
        resources.push(make_buffer_spec(up_id, bytes.len() as u64, true, false));
        all_ids.push(up_id);
        upload_data.push((up_id, bytes));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_CUBE,
            dst_mip: 0,
            dst_array_slice: face as u32,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: pitch,
            width: FACE_SZ,
            height: FACE_SZ,
            depth: 1,
        });
    }
    // Upload 12 faces for TextureCubeArray.
    for (layer, &color) in cube_arr_colors.iter().enumerate() {
        let up_id = ID_UPLOAD_BASE + 16 + layer as u64;
        let (bytes, pitch) = make_solid_rgba8_upload(FACE_SZ, FACE_SZ, color);
        resources.push(make_buffer_spec(up_id, bytes.len() as u64, true, false));
        all_ids.push(up_id);
        upload_data.push((up_id, bytes));
        cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_CUBE_ARR,
            dst_mip: 0,
            dst_array_slice: layer as u32,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: pitch,
            width: FACE_SZ,
            height: FACE_SZ,
            depth: 1,
        });
    }

    cmds.push(barrier_cmd(
        ID_CUBE,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(barrier_cmd(
        ID_CUBE_ARR,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    ));
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        }],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_RT,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        RT_W as f32,
        RT_H as f32,
        0.0,
        1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0,
        0,
        RT_W as i32,
        RT_H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_GFX,
        bindings: vec![
            srv_cube_slot(
                t0.spirv_binding,
                SHADER_STAGE_PIXEL_BIT,
                ID_CUBE,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D_SRV_DIMENSION_TEXTURECUBE,
                0,
                6,
            ),
            srv_cube_slot(
                t1.spirv_binding,
                SHADER_STAGE_PIXEL_BIT,
                ID_CUBE_ARR,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D_SRV_DIMENSION_TEXTURECUBEARRAY,
                0,
                12,
            ),
            srv_cube_slot(
                t2.spirv_binding,
                SHADER_STAGE_PIXEL_BIT,
                ID_CUBE_ARR,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D_SRV_DIMENSION_TEXTURECUBE,
                6,
                6,
            ),
            point_sampler_slot(s0.spirv_binding, SHADER_STAGE_PIXEL_BIT),
        ],
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(barrier_cmd(
        ID_RT,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    ));
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB,
        dst_offset: 0,
        row_pitch: rt_pitch,
        width: RT_W,
        height: RT_H,
        src_tex_id: ID_RT,
        src_mip: 0,
        src_array_slice: 0,
    });

    let uploads: Vec<(u64, &[u8])> = upload_data
        .iter()
        .map(|(id, b)| (*id, b.as_slice()))
        .collect();
    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(ID_RB, rb_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch(cubemap_and_cubearray)");
    let rb = find_readback(&res.readback_buffers, ID_RB);

    let mut checked = 0usize;
    for y in 0..RT_H {
        let row = y / TILE_SZ;
        let mode = if (y % TILE_SZ) < 4 { "axis" } else { "tilt" };
        for x in 0..RT_W {
            let face = (x / TILE_SZ) as usize;
            let expected = match row {
                0 => cube_colors[face],
                1 => cube_arr_colors[face],
                2 => cube_arr_colors[6 + face],
                3 => cube_arr_colors[6 + face],
                _ => unreachable!(),
            };
            let got = sample_rgba8(rb, rt_pitch, x, y);
            assert_eq!(
                got, expected,
                "cubemap mismatch row={row} face={face} mode={mode} px=({x},{y}) on {}",
                caps.name
            );
            checked += 1;
        }
    }

    cleanup_and_check_leaks(&mut exec, &all_ids, "cubemap_and_cubearray");
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry706] PASS cubemap_and_cubearray: {checked} px exact (TextureCube + TextureCubeArray x2 + offset Cube view) on {}",
        caps.name
    );
}

// ============================================================================
// Test 2: R16G16B16A16_FLOAT 4x MSAA ResolveSubresource + Sub-Box Copy Parity
// ============================================================================

#[test]
fn entry706_fp16_msaa4x_resolve_and_subbox_copy_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("fp16_msaa4x_resolve_subbox") else {
        return;
    };
    assert_ne!(
        caps.color_sample_counts & 4,
        0,
        "adapter {} does not support 4x MSAA color attachments",
        caps.name
    );

    const W: u32 = 32;
    const H: u32 = 32;
    const SUB_SRC_X: u32 = 8;
    const SUB_SRC_Y: u32 = 6;
    const SUB_W: u32 = 16;
    const SUB_H: u32 = 20;
    const SUB_DST_X: u32 = 5;
    const SUB_DST_Y: u32 = 3;

    const ID_MSAA: u64 = 706_401;
    const ID_RESOLVED: u64 = 706_402;
    const ID_SUBBOX: u64 = 706_403;
    const ID_RB_RESOLVED: u64 = 706_404;
    const ID_RB_SUBBOX: u64 = 706_405;
    const PSO_GFX: u64 = 706_451;

    // Exact IEEE-754 half-float values so every k/4 blend (k in 0..=4) is exact.
    let bg = [0.5f32, 1.5, 0.0, 1.0];
    let fg = [2.5f32, 0.5, 4.0, 1.0];
    let sentinel = [3.0f32, 7.0, 5.0, 0.5];
    let expected_blends: [[f32; 4]; 5] = [
        [0.5, 1.5, 0.0, 1.0],  // 0/4 covered
        [1.0, 1.25, 1.0, 1.0], // 1/4 covered
        [1.5, 1.0, 2.0, 1.0],  // 2/4 covered
        [2.0, 0.75, 3.0, 1.0], // 3/4 covered
        [2.5, 0.5, 4.0, 1.0],  // 4/4 covered
    ];

    // Half-covered quad with vertical left edge off-screen at x=-1 and slanted right edge
    // crossing from (22, -1) to (10, 33). Every pixel with x <= 8 is 100% covered across all rows.
    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 px;
    if (vid == 0u)      px = float2(-1.0, -1.0);
    else if (vid == 1u) px = float2(22.0, -1.0);
    else if (vid == 2u) px = float2(-1.0, 33.0);
    else if (vid == 3u) px = float2(22.0, -1.0);
    else if (vid == 4u) px = float2(10.0, 33.0);
    else                px = float2(-1.0, 33.0);
    float2 ndc = float2((px.x / 32.0) * 2.0 - 1.0, 1.0 - (px.y / 32.0) * 2.0);
    return float4(ndc, 0.0, 1.0);
}
"#;
    let ps_hlsl = r#"
float4 main() : SV_Target {
    return float4(2.5, 0.5, 4.0, 1.0);
}
"#;
    let (vs_spv, _) = compile_hlsl_opt("entry706_msaa.vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "entry706_msaa.ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    let pso = base_gfx_pso(
        PSO_GFX,
        vs_spv,
        ps_spv,
        ps_b,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        4,
    );

    let pitch = aligned_pitch(W * 8);
    let rb_bytes = (pitch * H) as u64;
    let resources = [
        make_tex2d_msaa_spec(ID_MSAA, W, H, 4, DXGI_FORMAT_R16G16B16A16_FLOAT),
        make_tex2d_spec(ID_RESOLVED, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, true),
        make_tex2d_spec(ID_SUBBOX, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, true),
        make_buffer_spec(ID_RB_RESOLVED, rb_bytes, false, true),
        make_buffer_spec(ID_RB_SUBBOX, rb_bytes, false, true),
    ];
    let all_ids = [
        ID_MSAA,
        ID_RESOLVED,
        ID_SUBBOX,
        ID_RB_RESOLVED,
        ID_RB_SUBBOX,
    ];

    let cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: ID_SUBBOX,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_SUBBOX,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: sentinel,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: ID_MSAA,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            }],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_MSAA,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GFX,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_MSAA,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        ),
        barrier_cmd(
            ID_RESOLVED,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
        ),
        D3d12ExecCommand::ResolveSubresource {
            dst_id: ID_RESOLVED,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: ID_MSAA,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        barrier_cmd(
            ID_RESOLVED,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_SUBBOX,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ),
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ID_SUBBOX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [SUB_DST_X, SUB_DST_Y, 0],
            src_id: ID_RESOLVED,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [SUB_SRC_X, SUB_SRC_Y, 0],
            extent: [SUB_W, SUB_H, 1],
        },
        barrier_cmd(
            ID_SUBBOX,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_RESOLVED,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: ID_RESOLVED,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SUBBOX,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: ID_SUBBOX,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (ID_RB_RESOLVED, rb_bytes as usize),
                (ID_RB_SUBBOX, rb_bytes as usize),
            ],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch(fp16_msaa4x_resolve_subbox)");
    let rb_res = find_readback(&res.readback_buffers, ID_RB_RESOLVED);
    let rb_sub = find_readback(&res.readback_buffers, ID_RB_SUBBOX);

    let mut full_hdr_count = 0usize;
    let mut bg_count = 0usize;
    let mut partial_count = 0usize;
    let mut partial_in_subbox = 0usize;
    let mut seen_coverage = [0usize; 5];

    for y in 0..H {
        for x in 0..W {
            let px = sample_rgba16f(rb_res, pitch, x, y);
            let cov = expected_blends.iter().position(|e| *e == px).unwrap_or_else(|| {
                panic!(
                    "resolved HDR pixel ({x},{y}) = {px:?} did not match any exact 4x MSAA blend {expected_blends:?} on {}",
                    caps.name
                )
            });
            seen_coverage[cov] += 1;
            if x <= 8 {
                assert_eq!(
                    px, fg,
                    "full-coverage HDR pixel ({x},{y}) expected {fg:?}, got {px:?} on {}",
                    caps.name
                );
                full_hdr_count += 1;
            } else if x >= 24 {
                assert_eq!(
                    px, bg,
                    "uncovered HDR bg pixel ({x},{y}) expected {bg:?}, got {px:?} on {}",
                    caps.name
                );
                bg_count += 1;
            }
            if (1..=3).contains(&cov) {
                partial_count += 1;
                if (SUB_SRC_X..SUB_SRC_X + SUB_W).contains(&x)
                    && (SUB_SRC_Y..SUB_SRC_Y + SUB_H).contains(&y)
                {
                    partial_in_subbox += 1;
                }
            }
        }
    }
    assert!(
        full_hdr_count > 0 && bg_count > 0 && partial_count > 0 && partial_in_subbox > 0,
        "expected full HDR, bg, and partial-coverage pixels inside sub-box on {}: seen={seen_coverage:?} partial_in_subbox={partial_in_subbox}",
        caps.name
    );

    // Verify sub-box CopyTextureToTextureRegion bit-for-bit parity and exterior sentinels.
    let mut inside_checked = 0usize;
    let mut outside_checked = 0usize;
    for y in 0..H {
        for x in 0..W {
            let in_dst = (SUB_DST_X..SUB_DST_X + SUB_W).contains(&x)
                && (SUB_DST_Y..SUB_DST_Y + SUB_H).contains(&y);
            if in_dst {
                let sx = x - SUB_DST_X + SUB_SRC_X;
                let sy = y - SUB_DST_Y + SUB_SRC_Y;
                let got_bits = sample_rgba16f_bits(rb_sub, pitch, x, y);
                let exp_bits = sample_rgba16f_bits(rb_res, pitch, sx, sy);
                assert_eq!(
                    got_bits, exp_bits,
                    "sub-box copy mismatch dst=({x},{y}) src=({sx},{sy}) on {}",
                    caps.name
                );
                inside_checked += 1;
            } else {
                let got = sample_rgba16f(rb_sub, pitch, x, y);
                assert_eq!(
                    got, sentinel,
                    "exterior sentinel overwritten at ({x},{y}) on {}: got={got:?}",
                    caps.name
                );
                outside_checked += 1;
            }
        }
    }
    assert_eq!(inside_checked, (SUB_W * SUB_H) as usize);
    assert_eq!(outside_checked, (W * H - SUB_W * SUB_H) as usize);

    cleanup_and_check_leaks(&mut exec, &all_ids, "fp16_msaa4x_resolve_subbox");
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry706] PASS fp16_msaa4x_resolve_subbox: coverage={seen_coverage:?} partial_in_subbox={partial_in_subbox} inside={inside_checked} outside={outside_checked} on {}",
        caps.name
    );
}

// ============================================================================
// Test 3: Compute ExecuteIndirect (D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)
//         from GPU-written device-local buffer + RWStructuredBuffer atomics
// ============================================================================

#[test]
fn entry706_dispatch_indirect_and_uav_atomics_dual_adapter() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dispatch_indirect_atomics") else {
        return;
    };

    const DISPATCH_X: u32 = 4;
    const DISPATCH_Y: u32 = 2;
    const DISPATCH_Z: u32 = 1;
    const GROUP_X: u32 = 8;
    const GROUP_Y: u32 = 4;
    const TOTAL_X: u32 = DISPATCH_X * GROUP_X; // 32
    const TOTAL_Y: u32 = DISPATCH_Y * GROUP_Y; // 8
    const TOTAL_GROUPS: u32 = DISPATCH_X * DISPATCH_Y * DISPATCH_Z; // 8
    const TOTAL_THREADS: u32 = TOTAL_X * TOTAL_Y; // 256

    const ARGS_WORDS: usize = 16;
    const ARGS_BYTES: u64 = (ARGS_WORDS * 4) as u64;
    const ARG_OFFSET_BYTES: u64 = 16; // uint index 4 (non-zero offset!)

    const COUNTERS_WORDS: usize = 16;
    const COUNTERS_BYTES: u64 = (COUNTERS_WORDS * 4) as u64;

    const SIGS_WORDS: usize = 320; // 256 live + 64 sentinel
    const SIGS_BYTES: u64 = (SIGS_WORDS * 4) as u64;

    const ID_ARGS: u64 = 706_601;
    const ID_COUNTERS: u64 = 706_602;
    const ID_SIGS: u64 = 706_603;
    const ID_RB_ARGS: u64 = 706_604;
    const ID_RB_COUNTERS: u64 = 706_605;
    const ID_RB_SIGS: u64 = 706_606;
    const PSO_SETUP: u64 = 706_651;
    const PSO_WORKER: u64 = 706_652;

    let setup_hlsl = r#"
RWStructuredBuffer<uint> gArgs : register(u0);
RWStructuredBuffer<uint> gCounters : register(u1);
RWStructuredBuffer<uint> gSigs : register(u2);

[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i;
    for (i = 0u; i < 16u; ++i) {
        gArgs[i] = 0xBAD00000u + i;
    }
    // Write D3D12_DISPATCH_ARGUMENTS (4, 2, 1) at byte offset 16 (uint index 4).
    gArgs[4] = 4u;
    gArgs[5] = 2u;
    gArgs[6] = 1u;

    gCounters[0] = 0u;
    gCounters[1] = 0u;
    gCounters[2] = 0u;
    gCounters[3] = 0xFFFFFFFFu;
    gCounters[4] = 0u;
    gCounters[5] = 0u;
    gCounters[6] = 0u;
    for (i = 7u; i < 16u; ++i) {
        gCounters[i] = 0xC0DE0000u + i;
    }

    for (i = 0u; i < 256u; ++i) {
        gSigs[i] = 0u;
    }
    for (i = 256u; i < 320u; ++i) {
        gSigs[i] = 0x55AA0000u + i;
    }
}
"#;

    let worker_hlsl = r#"
RWStructuredBuffer<uint> gCounters : register(u0);
RWStructuredBuffer<uint> gSigs : register(u1);

[numthreads(8, 4, 1)]
void main(
    uint3 dtid : SV_DispatchThreadID,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID
) {
    uint dummy;
    InterlockedAdd(gCounters[0], 1u, dummy);
    if (gtid.x == 0u && gtid.y == 0u) {
        InterlockedAdd(gCounters[1], 1u, dummy);
    }
    uint coord_weight = dtid.x + dtid.y * 100u + 1u;
    InterlockedAdd(gCounters[2], coord_weight, dummy);

    uint sig = 0x80000000u | (gid.x << 16) | (gid.y << 8) | (gtid.y << 4) | gtid.x;
    uint prev_win = 0u;
    InterlockedCompareExchange(gCounters[3], 0xFFFFFFFFu, sig, prev_win);
    if (prev_win == 0xFFFFFFFFu) {
        InterlockedAdd(gCounters[4], 1u, dummy);
    }

    uint idx = dtid.y * 32u + dtid.x;
    uint prev_lane = 0u;
    InterlockedCompareExchange(gSigs[idx], 0u, sig, prev_lane);
    if (prev_lane == 0u) {
        InterlockedAdd(gCounters[5], 1u, dummy);
    }
}
"#;

    let (setup_spv, setup_b) =
        compile_hlsl_opt("entry706_setup.cs", setup_hlsl, "main", "cs_5_0", 0);
    let (worker_spv, worker_b) =
        compile_hlsl_opt("entry706_worker.cs", worker_hlsl, "main", "cs_5_0", 0);

    let su0 = find_binding(&setup_b, 4, 0);
    let su1 = find_binding(&setup_b, 4, 1);
    let su2 = find_binding(&setup_b, 4, 2);

    let wu0 = find_binding(&worker_b, 4, 0);
    let wu1 = find_binding(&worker_b, 4, 1);

    let pso_setup = D3d12ExecComputePsoSpec {
        id: PSO_SETUP,
        cs_spirv: setup_spv,
        bindings: setup_b,
    };
    let pso_worker = D3d12ExecComputePsoSpec {
        id: PSO_WORKER,
        cs_spirv: worker_spv,
        bindings: worker_b,
    };

    let resources = [
        make_buffer_spec(ID_ARGS, ARGS_BYTES, false, false),
        make_buffer_spec(ID_COUNTERS, COUNTERS_BYTES, false, false),
        make_buffer_spec(ID_SIGS, SIGS_BYTES, false, false),
        make_buffer_spec(ID_RB_ARGS, ARGS_BYTES, false, true),
        make_buffer_spec(ID_RB_COUNTERS, COUNTERS_BYTES, false, true),
        make_buffer_spec(ID_RB_SIGS, SIGS_BYTES, false, true),
    ];
    let all_ids = [
        ID_ARGS,
        ID_COUNTERS,
        ID_SIGS,
        ID_RB_ARGS,
        ID_RB_COUNTERS,
        ID_RB_SIGS,
    ];

    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_SETUP,
            bindings: vec![
                uav_buf_slot(
                    su0.spirv_binding,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_ARGS,
                    ARGS_BYTES,
                ),
                uav_buf_slot(
                    su1.spirv_binding,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_COUNTERS,
                    COUNTERS_BYTES,
                ),
                uav_buf_slot(
                    su2.spirv_binding,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_SIGS,
                    SIGS_BYTES,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        barrier_cmd(
            ID_ARGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        barrier_cmd(
            ID_COUNTERS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        barrier_cmd(
            ID_SIGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
        D3d12ExecCommand::ExecuteIndirect {
            pso_id: PSO_WORKER,
            bindings: vec![
                uav_buf_slot(
                    wu0.spirv_binding,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_COUNTERS,
                    COUNTERS_BYTES,
                ),
                uav_buf_slot(
                    wu1.spirv_binding,
                    SHADER_STAGE_COMPUTE_BIT,
                    ID_SIGS,
                    SIGS_BYTES,
                ),
            ],
            args: vec![D3d12ExecIndirectArg::Dispatch],
            arg_buf_id: ID_ARGS,
            arg_offset: ARG_OFFSET_BYTES,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 12,
        },
        barrier_cmd(
            ID_ARGS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_COUNTERS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        barrier_cmd(
            ID_SIGS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_ARGS,
            dst_offset: 0,
            src_id: ID_ARGS,
            src_offset: 0,
            num_bytes: ARGS_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_COUNTERS,
            dst_offset: 0,
            src_id: ID_COUNTERS,
            src_offset: 0,
            num_bytes: COUNTERS_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_SIGS,
            dst_offset: 0,
            src_id: ID_SIGS,
            src_offset: 0,
            num_bytes: SIGS_BYTES,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (ID_RB_ARGS, ARGS_BYTES as usize),
                (ID_RB_COUNTERS, COUNTERS_BYTES as usize),
                (ID_RB_SIGS, SIGS_BYTES as usize),
            ],
            &[],
            &[pso_setup, pso_worker],
            &cmds,
            None,
        )
        .expect("execute_batch(dispatch_indirect_atomics)");

    let rb_args = find_readback(&res.readback_buffers, ID_RB_ARGS);
    let rb_cnt = find_readback(&res.readback_buffers, ID_RB_COUNTERS);
    let rb_sigs = find_readback(&res.readback_buffers, ID_RB_SIGS);

    for i in 0..ARGS_WORDS {
        let got = read_u32(rb_args, i * 4);
        let exp = match i {
            4 => DISPATCH_X,
            5 => DISPATCH_Y,
            6 => DISPATCH_Z,
            _ => 0xBAD0_0000 + i as u32,
        };
        assert_eq!(got, exp, "args[{i}] mismatch on {}", caps.name);
    }

    let expected_sum: u32 = (0..TOTAL_Y)
        .flat_map(|y| (0..TOTAL_X).map(move |x| x + y * 100 + 1))
        .sum();
    assert_eq!(
        read_u32(rb_cnt, 0),
        TOTAL_THREADS,
        "total threads mismatch on {}",
        caps.name
    );
    assert_eq!(
        read_u32(rb_cnt, 4),
        TOTAL_GROUPS,
        "total workgroups mismatch on {}",
        caps.name
    );
    assert_eq!(
        read_u32(rb_cnt, 8),
        expected_sum,
        "weighted coord sum mismatch on {}",
        caps.name
    );
    let winner = read_u32(rb_cnt, 12);
    assert_eq!(
        read_u32(rb_cnt, 16),
        1,
        "CAS winner count must be 1 on {}",
        caps.name
    );
    assert_eq!(
        read_u32(rb_cnt, 20),
        TOTAL_THREADS,
        "per-lane CAS swap count mismatch on {}",
        caps.name
    );
    for i in 7..COUNTERS_WORDS {
        assert_eq!(
            read_u32(rb_cnt, i * 4),
            0xC0DE_0000 + i as u32,
            "counter sentinel[{i}] corrupted on {}",
            caps.name
        );
    }

    let mut valid_sigs = BTreeSet::new();
    for y in 0..TOTAL_Y {
        for x in 0..TOTAL_X {
            let gid_x = x / GROUP_X;
            let gid_y = y / GROUP_Y;
            let gtid_x = x % GROUP_X;
            let gtid_y = y % GROUP_Y;
            let exp_sig = 0x8000_0000u32 | (gid_x << 16) | (gid_y << 8) | (gtid_y << 4) | gtid_x;
            valid_sigs.insert(exp_sig);
            let idx = (y * TOTAL_X + x) as usize;
            let got = read_u32(rb_sigs, idx * 4);
            assert_eq!(
                got, exp_sig,
                "sig[{idx}] ({x},{y}) mismatch on {}",
                caps.name
            );
        }
    }
    assert!(
        valid_sigs.contains(&winner),
        "CAS winner 0x{winner:08x} is not a valid lane signature on {}",
        caps.name
    );
    for i in 256..SIGS_WORDS {
        assert_eq!(
            read_u32(rb_sigs, i * 4),
            0x55AA_0000 + i as u32,
            "sig sentinel[{i}] corrupted on {}",
            caps.name
        );
    }

    cleanup_and_check_leaks(&mut exec, &all_ids, "dispatch_indirect_atomics");
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry706] PASS dispatch_indirect_atomics: groups={TOTAL_GROUPS} threads={TOTAL_THREADS} sum={expected_sum} winner=0x{winner:08x} on {}",
        caps.name
    );
}
