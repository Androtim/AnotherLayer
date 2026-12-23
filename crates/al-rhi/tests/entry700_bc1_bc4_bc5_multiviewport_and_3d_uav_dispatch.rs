//! Entry #700: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Block-Compressed `BC1_UNORM` + `BC4_UNORM` + `BC5_UNORM` Upload (`CopyBufferToTexture`) and
//!    Pixel-Shader Sampling: encodes deterministic `16x16` (`4x4` blocks) `BC1_UNORM` (8 B/block
//!    RGB565 endpoints), `BC4_UNORM` (8 B/block 1-channel unsigned red), and `BC5_UNORM`
//!    (16 B/block 2-channel unsigned RG) textures with distinct quadrant values, uploads all three
//!    with 256-byte row-pitch alignment, samples them onto 3 horizontal bands of a `64x64`
//!    `R8G8B8A8_UNORM` render target, and verifies exact decoded RGB/R/RG channels (`max_diff <= 2`)
//!    across all 12 quadrant regions.
//! 2. Geometry Shader Multi-Viewport and Multi-Scissor Routing (`SV_ViewportArrayIndex` across 4
//!    Viewports + 4 Inset Scissors): clears a `64x64` `R8G8B8A8_UNORM` render target to
//!    `[12, 24, 36, 255]`, binds 4 quadrant viewports and 4 `4px`-inset scissor rects, draws 4
//!    `POINTLIST` vertices through a `gs_5_0` geometry shader expanding each point `i` (`0..4`)
//!    into a fullscreen quad routed to `SV_ViewportArrayIndex = i` with a unique color, reads back
//!    all 4,096 pixels, and asserts exact quadrant colors inside every scissor rect and untouched
//!    background in every `4px` clipped border (`max_diff = 0`).
//! 3. 3D Compute Dispatch (`Dispatch(4, 3, 2)`) -> `RWTexture3D<uint>` (`8x6x4` Volume UAV)
//!    Readback: dispatches `4 x 3 x 2` threadgroups of `[numthreads(2, 2, 2)]` threads covering all
//!    `192` voxels in `8x6x4`, packs deterministic checksum bits combining `SV_GroupID`,
//!    `SV_GroupThreadID`, `SV_DispatchThreadID`, and `SV_GroupIndex` into each `R32_UINT` voxel,
//!    copies all 4 depth slices (`z = 0..4`) to a readback buffer, and asserts bit-exact equality
//!    across all `192/192` voxels against the CPU reference.
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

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
    HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC4_UNORM: u32 = 80;
const DXGI_FORMAT_BC5_UNORM: u32 = 83;

const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    name: String,
    geometry_shader: bool,
    multi_viewport: bool,
    max_viewports: u32,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry700")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry700_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry700 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        geometry_shader: vk_dev.supports_geometry_shader(),
        multi_viewport: vk_dev.supports_multi_viewport(),
        max_viewports: vk_dev.max_viewports(),
    };
    eprintln!(
        "[entry700] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} gs={} multi_vp={} max_vp={}",
        caps.name,
        info.vendor_id,
        info.device_id,
        caps.geometry_shader,
        caps.multi_viewport,
        caps.max_viewports,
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

fn make_tex3d_spec(
    id: u64,
    width: u32,
    height: u32,
    depth: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 4,
            width,
            height,
            depth_or_array_size: depth,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn base_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    gs_spirv: Option<Vec<u32>>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv,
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
        num_rts: u32::from(rtv_format != 0),
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn srv_slot(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    dxgi_format: u32,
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
            view_dimension: D3D_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn point_clamp_sampler_slot(spirv_binding: u32, stages: u32) -> D3d12ExecBoundSlot {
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
            comparison_func: D3D12_COMPARISON_FUNC_ALWAYS,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
        },
    }
}

fn uav_tex3d_slot(
    spirv_binding: u32,
    stages: u32,
    resource_id: u64,
    depth: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 10,
        stages,
        payload: D3d12ExecResolvedBinding::StorageImage {
            resource_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: depth,
            view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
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

fn max_channel_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    let mut max_d = 0u8;
    for c in 0..4 {
        max_d = max_d.max(a[c].abs_diff(b[c]));
    }
    max_d
}

fn pack_rgb565(r5: u16, g6: u16, b5: u16) -> u16 {
    (r5 << 11) | (g6 << 5) | b5
}

fn rgb565_to_u8(c: u16) -> [u8; 3] {
    let r5 = ((c >> 11) & 0x1F) as u32;
    let g6 = ((c >> 5) & 0x3F) as u32;
    let b5 = (c & 0x1F) as u32;
    [
        ((r5 << 3) | (r5 >> 2)) as u8,
        ((g6 << 2) | (g6 >> 4)) as u8,
        ((b5 << 3) | (b5 >> 2)) as u8,
    ]
}

fn encode_bc1_solid(r5: u16, g6: u16, b5: u16) -> ([u8; 8], [u8; 4]) {
    let c0 = pack_rgb565(r5, g6, b5);
    assert!(c0 > 0, "BC1 solid helper requires c0 > 0");
    let mut block = [0u8; 8];
    // c0 > c1 (0) selects 4-color opaque mode; all 2-bit indices = 0 select exact c0.
    block[0..2].copy_from_slice(&c0.to_le_bytes());
    block[2..4].copy_from_slice(&0u16.to_le_bytes());
    let rgb = rgb565_to_u8(c0);
    (block, [rgb[0], rgb[1], rgb[2], 255])
}

fn encode_bc4_solid(r0: u8) -> ([u8; 8], [u8; 4]) {
    assert!(r0 > 0, "BC4 solid helper requires r0 > 0");
    let mut block = [0u8; 8];
    // r0 > r1 (0) selects 8-value ramp; all 3-bit indices = 0 select exact r0.
    block[0] = r0;
    block[1] = 0;
    (block, [r0, 0, 0, 255])
}

fn encode_bc5_solid(r0: u8, g0: u8) -> ([u8; 16], [u8; 4]) {
    assert!(r0 > 0 && g0 > 0, "BC5 solid helper requires r0 > 0, g0 > 0");
    let mut block = [0u8; 16];
    block[0] = r0;
    block[1] = 0;
    block[8] = g0;
    block[9] = 0;
    (block, [r0, g0, 0, 255])
}

fn build_4x4_bc_quadrants<const BLOCK_BYTES: usize>(
    quads: &[[u8; BLOCK_BYTES]; 4],
) -> (Vec<u8>, u32) {
    const BLOCKS_W: u32 = 4;
    const BLOCKS_H: u32 = 4;
    let raw_row_bytes = BLOCKS_W * BLOCK_BYTES as u32;
    let row_pitch = aligned_pitch(raw_row_bytes);
    let mut data = vec![0u8; (row_pitch * BLOCKS_H) as usize];
    for by in 0..BLOCKS_H {
        for bx in 0..BLOCKS_W {
            let qy = usize::from(by >= 2);
            let qx = usize::from(bx >= 2);
            let block = &quads[qy * 2 + qx];
            let off = (by * row_pitch + bx * BLOCK_BYTES as u32) as usize;
            data[off..off + BLOCK_BYTES].copy_from_slice(block);
        }
    }
    (data, row_pitch)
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
        "[entry700 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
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
    assert_eq!(tracked, 0, "{label}: tracked byte leak");
    assert_eq!(recycled, (0, 0), "{label}: recycled slab leak");
}

// ============================================================================
// Test 1: BC1_UNORM + BC4_UNORM + BC5_UNORM Upload & Sampling
// ============================================================================

#[test]
fn test_entry700_bc1_bc4_bc5_upload_and_sampling() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("bc1_bc4_bc5") else {
        return;
    };

    const TEX_W: u32 = 16;
    const TEX_H: u32 = 16;
    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    const RT_PITCH: u32 = aligned_pitch(RT_W * 4);
    const RB_BYTES: u64 = (RT_PITCH * RT_H) as u64;

    let bg: [u8; 4] = [10, 20, 30, 255];
    let bg_f = [
        f32::from(bg[0]) / 255.0,
        f32::from(bg[1]) / 255.0,
        f32::from(bg[2]) / 255.0,
        1.0,
    ];

    let (bc1_q0, exp_bc1_0) = encode_bc1_solid(29, 10, 4);
    let (bc1_q1, exp_bc1_1) = encode_bc1_solid(4, 54, 12);
    let (bc1_q2, exp_bc1_2) = encode_bc1_solid(6, 20, 28);
    let (bc1_q3, exp_bc1_3) = encode_bc1_solid(28, 52, 6);
    let (bc1_bytes, bc1_pitch) = build_4x4_bc_quadrants(&[bc1_q0, bc1_q1, bc1_q2, bc1_q3]);
    let exp_bc1 = [exp_bc1_0, exp_bc1_1, exp_bc1_2, exp_bc1_3];

    let (bc4_q0, exp_bc4_0) = encode_bc4_solid(40);
    let (bc4_q1, exp_bc4_1) = encode_bc4_solid(110);
    let (bc4_q2, exp_bc4_2) = encode_bc4_solid(180);
    let (bc4_q3, exp_bc4_3) = encode_bc4_solid(240);
    let (bc4_bytes, bc4_pitch) = build_4x4_bc_quadrants(&[bc4_q0, bc4_q1, bc4_q2, bc4_q3]);
    let exp_bc4 = [exp_bc4_0, exp_bc4_1, exp_bc4_2, exp_bc4_3];

    let (bc5_q0, exp_bc5_0) = encode_bc5_solid(32, 224);
    let (bc5_q1, exp_bc5_1) = encode_bc5_solid(96, 160);
    let (bc5_q2, exp_bc5_2) = encode_bc5_solid(160, 96);
    let (bc5_q3, exp_bc5_3) = encode_bc5_solid(224, 32);
    let (bc5_bytes, bc5_pitch) = build_4x4_bc_quadrants(&[bc5_q0, bc5_q1, bc5_q2, bc5_q3]);
    let exp_bc5 = [exp_bc5_0, exp_bc5_1, exp_bc5_2, exp_bc5_3];

    assert_eq!(bc1_pitch, 256);
    assert_eq!(bc4_pitch, 256);
    assert_eq!(bc5_pitch, 256);

    const VS_HLSL: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 p = (vid == 0u) ? float2(-1.0, -1.0)
             : (vid == 1u) ? float2( 3.0, -1.0)
                           : float2(-1.0,  3.0);
    return float4(p, 0.0, 1.0);
}
"#;

    const PS_HLSL: &str = r#"
Texture2D<float4> TexBc1 : register(t0);
Texture2D<float4> TexBc4 : register(t1);
Texture2D<float4> TexBc5 : register(t2);
SamplerState Samp : register(s0);

float4 main(float4 pos : SV_Position) : SV_Target0 {
    float u = pos.x / 64.0;
    float y = pos.y;
    if (y < 20.0) {
        return TexBc1.SampleLevel(Samp, float2(u, y / 20.0), 0.0);
    } else if (y >= 22.0 && y < 42.0) {
        float4 s = TexBc4.SampleLevel(Samp, float2(u, (y - 22.0) / 20.0), 0.0);
        return float4(s.r, 0.0, 0.0, 1.0);
    } else if (y >= 44.0 && y < 64.0) {
        float4 s = TexBc5.SampleLevel(Samp, float2(u, (y - 44.0) / 20.0), 0.0);
        return float4(s.r, s.g, 0.0, 1.0);
    }
    return float4(10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0);
}
"#;

    let (vs_spv, _vs_b) = compile_hlsl_opt("e700_bc_vs", VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e700_bc_ps",
        PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_bc1 = find_binding(&ps_b, 1, 0).spirv_binding;
    let b_bc4 = find_binding(&ps_b, 1, 1).spirv_binding;
    let b_bc5 = find_binding(&ps_b, 1, 2).spirv_binding;
    let b_smp = find_binding(&ps_b, 3, 0).spirv_binding;

    const ID_UP_BC1: u64 = 700_101;
    const ID_UP_BC4: u64 = 700_102;
    const ID_UP_BC5: u64 = 700_103;
    const ID_TEX_BC1: u64 = 700_104;
    const ID_TEX_BC4: u64 = 700_105;
    const ID_TEX_BC5: u64 = 700_106;
    const ID_RT: u64 = 700_107;
    const ID_RB: u64 = 700_108;
    const ID_PSO: u64 = 700_110;

    let resources = vec![
        make_buffer_spec(ID_UP_BC1, bc1_bytes.len() as u64, true, false),
        make_buffer_spec(ID_UP_BC4, bc4_bytes.len() as u64, true, false),
        make_buffer_spec(ID_UP_BC5, bc5_bytes.len() as u64, true, false),
        make_tex2d_spec(
            ID_TEX_BC1,
            TEX_W,
            TEX_H,
            DXGI_FORMAT_BC1_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_TEX_BC4,
            TEX_W,
            TEX_H,
            DXGI_FORMAT_BC4_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_TEX_BC5,
            TEX_W,
            TEX_H,
            DXGI_FORMAT_BC5_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(ID_RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB, RB_BYTES, false, true),
    ];

    let pso = base_gfx_pso(
        ID_PSO,
        vs_spv,
        None,
        ps_spv,
        ps_b,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let cmds = vec![
        barrier_cmd(ID_TEX_BC1, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(ID_TEX_BC4, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        barrier_cmd(ID_TEX_BC5, 0, D3D12_RESOURCE_STATE_COPY_DEST),
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_BC1,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_BC1,
            src_offset: 0,
            row_pitch: bc1_pitch,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_BC4,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_BC4,
            src_offset: 0,
            row_pitch: bc4_pitch,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_BC5,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_BC5,
            src_offset: 0,
            row_pitch: bc5_pitch,
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        barrier_cmd(
            ID_TEX_BC1,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_TEX_BC4,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(
            ID_TEX_BC5,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ),
        barrier_cmd(ID_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, RT_W as f32, RT_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, RT_W as i32, RT_H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO,
            bindings: vec![
                srv_slot(
                    b_bc1,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_TEX_BC1,
                    DXGI_FORMAT_BC1_UNORM,
                ),
                srv_slot(
                    b_bc4,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_TEX_BC4,
                    DXGI_FORMAT_BC4_UNORM,
                ),
                srv_slot(
                    b_bc5,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_TEX_BC5,
                    DXGI_FORMAT_BC5_UNORM,
                ),
                point_clamp_sampler_slot(b_smp, SHADER_STAGE_PIXEL_BIT),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: RT_PITCH,
            width: RT_W,
            height: RT_H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let uploads = vec![
        (ID_UP_BC1, bc1_bytes.as_slice()),
        (ID_UP_BC4, bc4_bytes.as_slice()),
        (ID_UP_BC5, bc5_bytes.as_slice()),
    ];
    let batch = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(ID_RB, RB_BYTES as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute bc1_bc4_bc5");
    assert_eq!(batch.draw_calls, 1);

    let pixels = find_readback(&batch.readback_buffers, ID_RB);
    let bands = [
        ("BC1", 0u32, exp_bc1),
        ("BC4", 22u32, exp_bc4),
        ("BC5", 44u32, exp_bc5),
    ];
    let mut band_max_diff = [0u8; 3];
    let mut region_counts = [0u32; 12];

    for (bi, (bname, y0, expected_quads)) in bands.iter().enumerate() {
        for qy in 0..2u32 {
            for qx in 0..2u32 {
                let qi = (qy * 2 + qx) as usize;
                let exp = expected_quads[qi];
                // Sample strictly inside each quadrant away from midpoint seams.
                let x_start = qx * 32 + 2;
                let x_end = qx * 32 + 30;
                let y_start = y0 + qy * 10 + 1;
                let y_end = y0 + qy * 10 + 9;
                for y in y_start..y_end {
                    for x in x_start..x_end {
                        let px = sample_rgba8(pixels, RT_PITCH, x, y);
                        let diff = max_channel_diff(px, exp);
                        band_max_diff[bi] = band_max_diff[bi].max(diff);
                        assert!(
                            diff <= 2,
                            "{bname} Q{qi} ({x},{y}) mismatch: actual={px:?} expected={exp:?} diff={diff}"
                        );
                        region_counts[bi * 4 + qi] += 1;
                    }
                }
            }
        }
    }

    // Check untouched gap rows between bands.
    let mut gap_max_diff = 0u8;
    for y in [20u32, 21, 42, 43] {
        for x in 0..RT_W {
            let px = sample_rgba8(pixels, RT_PITCH, x, y);
            let diff = max_channel_diff(px, bg);
            gap_max_diff = gap_max_diff.max(diff);
            assert_eq!(
                diff, 0,
                "gap pixel ({x},{y}) modified: actual={px:?} expected={bg:?}"
            );
        }
    }

    eprintln!(
        "[entry700 PASS] bc1_bc4_bc5 on `{}`: bc1_max_diff={} bc4_max_diff={} bc5_max_diff={} gap_max_diff={} regions={region_counts:?}",
        caps.name, band_max_diff[0], band_max_diff[1], band_max_diff[2], gap_max_diff
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_UP_BC1, ID_UP_BC4, ID_UP_BC5, ID_TEX_BC1, ID_TEX_BC4, ID_TEX_BC5, ID_RT, ID_RB,
        ],
        "bc1_bc4_bc5",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: GS Multi-Viewport & Multi-Scissor Routing via POINTLIST + SV_ViewportArrayIndex
// ============================================================================

#[test]
fn test_entry700_gs_multiviewport_and_inset_scissors() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("gs_multivp_scissors") else {
        return;
    };

    if !caps.geometry_shader || !caps.multi_viewport || caps.max_viewports < 4 {
        eprintln!(
            "[entry700 skip] gs_multivp_scissors: gs={} multi_vp={} max_vp={}",
            caps.geometry_shader, caps.multi_viewport, caps.max_viewports
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = aligned_pitch(W * 4);
    const RB_BYTES: u64 = (ROW_PITCH * H) as u64;

    let bg: [u8; 4] = [12, 24, 36, 255];
    let bg_f = [
        f32::from(bg[0]) / 255.0,
        f32::from(bg[1]) / 255.0,
        f32::from(bg[2]) / 255.0,
        1.0,
    ];
    let quad_colors: [[u8; 4]; 4] = [
        [255, 48, 32, 255],
        [32, 232, 64, 255],
        [40, 96, 255, 255],
        [248, 216, 32, 255],
    ];

    const VS_HLSL: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    nointerpolation uint vp_idx : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4(0.0, 0.0, 0.0, 1.0);
    o.vp_idx = vid;
    return o;
}
"#;

    const GS_HLSL: &str = r#"
struct GSIn {
    float4 pos : SV_Position;
    nointerpolation uint vp_idx : TEXCOORD0;
};
struct GSOut {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
    uint vp_idx : SV_ViewportArrayIndex;
};
[maxvertexcount(4)]
void main(point GSIn inp[1], inout TriangleStream<GSOut> stream) {
    uint vp = inp[0].vp_idx;
    float4 colors[4] = {
        float4(255.0 / 255.0,  48.0 / 255.0,  32.0 / 255.0, 1.0),
        float4( 32.0 / 255.0, 232.0 / 255.0,  64.0 / 255.0, 1.0),
        float4( 40.0 / 255.0,  96.0 / 255.0, 255.0 / 255.0, 1.0),
        float4(248.0 / 255.0, 216.0 / 255.0,  32.0 / 255.0, 1.0),
    };
    float2 corners[4] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0),
    };
    GSOut o;
    for (int i = 0; i < 4; i = i + 1) {
        o.pos = float4(corners[i], 0.0, 1.0);
        o.col = colors[vp];
        o.vp_idx = vp;
        stream.Append(o);
    }
    stream.RestartStrip();
}
"#;

    const PS_HLSL: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
};
float4 main(PSIn inp) : SV_Target0 {
    return inp.col;
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e700_mv_vs", VS_HLSL, "main", "vs_5_0", 0);
    let (gs_spv, _) = compile_hlsl_opt("e700_mv_gs", GS_HLSL, "main", "gs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e700_mv_ps",
        PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    const ID_RT: u64 = 700_201;
    const ID_RB: u64 = 700_202;
    const ID_PSO: u64 = 700_210;

    let resources = vec![
        make_tex2d_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB, RB_BYTES, false, true),
    ];

    let pso = base_gfx_pso(
        ID_PSO,
        vs_spv,
        Some(gs_spv),
        ps_spv,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let cmds = vec![
        barrier_cmd(ID_RT, 0, D3D12_RESOURCE_STATE_RENDER_TARGET),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![
            [0.0, 0.0, 32.0, 32.0, 0.0, 1.0],
            [32.0, 0.0, 32.0, 32.0, 0.0, 1.0],
            [0.0, 32.0, 32.0, 32.0, 0.0, 1.0],
            [32.0, 32.0, 32.0, 32.0, 0.0, 1.0],
        ]),
        D3d12ExecCommand::SetScissors(vec![
            [4, 4, 28, 28],
            [36, 4, 60, 28],
            [4, 36, 28, 60],
            [36, 36, 60, 60],
        ]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO,
            bindings: Vec::new(),
            vertex_count: 4,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        barrier_cmd(
            ID_RT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(ID_RB, RB_BYTES as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute gs_multivp_scissors");
    assert_eq!(batch.draw_calls, 1);

    let pixels = find_readback(&batch.readback_buffers, ID_RB);
    let mut inside_px = [0u32; 4];
    let mut border_px = 0u32;
    let mut max_diff = 0u8;

    for y in 0..H {
        for x in 0..W {
            let qx = usize::from(x >= 32);
            let qy = usize::from(y >= 32);
            let qi = qy * 2 + qx;
            let lx = x % 32;
            let ly = y % 32;
            let in_scissor = (4..28).contains(&lx) && (4..28).contains(&ly);
            let px = sample_rgba8(pixels, ROW_PITCH, x, y);
            let exp = if in_scissor { quad_colors[qi] } else { bg };
            let diff = max_channel_diff(px, exp);
            max_diff = max_diff.max(diff);
            assert_eq!(
                diff, 0,
                "pixel ({x},{y}) q={qi} in_scissor={in_scissor}: actual={px:?} expected={exp:?}"
            );
            if in_scissor {
                inside_px[qi] += 1;
            } else {
                border_px += 1;
            }
        }
    }

    assert_eq!(inside_px, [576, 576, 576, 576]);
    assert_eq!(border_px, 1792);

    eprintln!(
        "[entry700 PASS] gs_multivp_scissors on `{}`: inside={inside_px:?} border={border_px} max_diff={max_diff}",
        caps.name
    );

    cleanup_and_check_leaks(&mut exec, &[ID_RT, ID_RB], "gs_multivp_scissors");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: 3D Compute Dispatch(4, 3, 2) -> RWTexture3D<uint> (8x6x4) Readback
// ============================================================================

fn expected_voxel_checksum(x: u32, y: u32, z: u32) -> u32 {
    let gx = x / 2;
    let gy = y / 2;
    let gz = z / 2;
    let tx = x % 2;
    let ty = y % 2;
    let tz = z % 2;
    let gidx = tz * 4 + ty * 2 + tx;
    let hash = (x * 13 + y * 29 + z * 53 + gidx * 7) & 0x1FF;
    (x & 0x7)
        | ((y & 0x7) << 3)
        | ((z & 0x3) << 6)
        | ((gx & 0x3) << 8)
        | ((gy & 0x3) << 10)
        | ((gz & 0x1) << 12)
        | ((tx & 0x1) << 13)
        | ((ty & 0x1) << 14)
        | ((tz & 0x1) << 15)
        | ((gidx & 0x7) << 16)
        | (hash << 19)
        | (0xCu32 << 28)
}

#[test]
fn test_entry700_compute_dispatch_3d_uav_volume_readback() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("dispatch_3d_uav") else {
        return;
    };

    const VOL_W: u32 = 8;
    const VOL_H: u32 = 6;
    const VOL_D: u32 = 4;
    const ROW_PITCH: u32 = aligned_pitch(VOL_W * 4);
    const SLICE_BYTES: u64 = (ROW_PITCH * VOL_H) as u64;
    const RB_BYTES: u64 = SLICE_BYTES * VOL_D as u64;

    const CS_HLSL: &str = r#"
RWTexture3D<uint> VolOut : register(u0);

[numthreads(2, 2, 2)]
void main(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uint3 dtid : SV_DispatchThreadID,
    uint gidx : SV_GroupIndex
) {
    uint hash = (dtid.x * 13u + dtid.y * 29u + dtid.z * 53u + gidx * 7u) & 0x1FFu;
    uint packed = (dtid.x & 0x7u)
        | ((dtid.y & 0x7u) << 3)
        | ((dtid.z & 0x3u) << 6)
        | ((gid.x & 0x3u) << 8)
        | ((gid.y & 0x3u) << 10)
        | ((gid.z & 0x1u) << 12)
        | ((gtid.x & 0x1u) << 13)
        | ((gtid.y & 0x1u) << 14)
        | ((gtid.z & 0x1u) << 15)
        | ((gidx & 0x7u) << 16)
        | (hash << 19)
        | (0xCu << 28);
    VolOut[dtid] = packed;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e700_vol3d_cs", CS_HLSL, "main", "cs_5_0", 0);
    let b_uav = find_binding(&cs_b, 10, 0).spirv_binding;

    const ID_VOL: u64 = 700_301;
    const ID_RB: u64 = 700_302;
    const ID_CS_PSO: u64 = 700_310;

    let resources = vec![
        make_tex3d_spec(ID_VOL, VOL_W, VOL_H, VOL_D, DXGI_FORMAT_R32_UINT),
        make_buffer_spec(ID_RB, RB_BYTES, false, true),
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: ID_CS_PSO,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let mut cmds = vec![
        barrier_cmd(ID_VOL, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        D3d12ExecCommand::Dispatch {
            pso_id: ID_CS_PSO,
            bindings: vec![uav_tex3d_slot(
                b_uav,
                SHADER_STAGE_COMPUTE_BIT,
                ID_VOL,
                VOL_D,
            )],
            x: 4,
            y: 3,
            z: 2,
        },
        barrier_cmd(
            ID_VOL,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
    ];
    for z in 0..VOL_D {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: z as u64 * SLICE_BYTES,
            row_pitch: ROW_PITCH,
            width: VOL_W,
            height: VOL_H,
            src_tex_id: ID_VOL,
            src_mip: 0,
            src_array_slice: z,
        });
    }

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(ID_RB, RB_BYTES as usize)],
            &[],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("execute dispatch_3d_uav");
    assert_eq!(batch.compute_dispatches, 1);

    let data = find_readback(&batch.readback_buffers, ID_RB);
    let mut matched = 0u32;
    for z in 0..VOL_D {
        for y in 0..VOL_H {
            for x in 0..VOL_W {
                let off = (z as u64 * SLICE_BYTES + (y * ROW_PITCH + x * 4) as u64) as usize;
                let actual = read_u32(data, off);
                let expected = expected_voxel_checksum(x, y, z);
                assert_eq!(
                    actual, expected,
                    "voxel ({x},{y},{z}) mismatch: actual=0x{actual:08x} expected=0x{expected:08x}"
                );
                matched += 1;
            }
        }
    }
    assert_eq!(matched, VOL_W * VOL_H * VOL_D);

    eprintln!(
        "[entry700 PASS] dispatch_3d_uav on `{}`: matched={matched}/{} bit-exact voxels",
        caps.name,
        VOL_W * VOL_H * VOL_D
    );

    cleanup_and_check_leaks(&mut exec, &[ID_VOL, ID_RB], "dispatch_3d_uav");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
