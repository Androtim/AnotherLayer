//! Entry #535: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Multi-stage GPU-driven indirect compute-to-graphics pipeline:
//!    - Pass 1 (`cs_6_6`): builds an append list via `InterlockedAdd` and writes GPU-computed
//!      dispatch dimensions `(4, 1, 1)` into an indirect dispatch argument buffer.
//!    - Pass 2 (`DispatchIndirect`): dynamically synthesizes vertex positions/colors, both
//!      `R16_UINT` and `R32_UINT` index buffers, and `DrawIndexedIndirect` argument structs
//!      with non-zero `first_index`, signed `base_vertex` (positive `+6` and negative `-6`),
//!      and non-zero `first_instance` (`17` and `29`).
//!    - Pass 3 (`DrawIndexedIndirect` for both 16-bit and 32-bit index buffers): renders into
//!      an `RGBA8_UNORM` target and verifies all 512/512 pixels exactly against CPU references
//!      plus zero leaks on teardown.
//! 2. Block-compressed (`BC1_UNORM`, `BC3_UNORM`, `BC5_UNORM`, `BC7_UNORM`) 5-level mip chains
//!    including small mip tails (`16x16` -> `8x8` -> `4x4` -> `2x2` -> `1x1`) sampled across
//!    every mip level in both `ps_6_6` and `cs_6_6` within `+-2` UNORM, paired with an
//!    `RGBA8_UNORM_SRGB` hardware linear->sRGB encode and sRGB->linear decode round-trip into
//!    `RGBA16_FLOAT` plus zero leaks on teardown.
//! 3. DXR inline `RayQuery` dynamic TLAS 8-frame transform and instance-ID update across a
//!    `16x16` grid on hardware ray-query adapters (cleanly skips on adapters lacking
//!    `VK_KHR_ray_query` + `VK_KHR_acceleration_structure`), verifying moving hit masks,
//!    `CommittedInstanceID()`, `CommittedPrimitiveIndex()`, ray distance `t`, barycentrics,
//!    `0` bytes steady-state VRAM growth across frames 1..7, and zero leaks on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtGeomSpec, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE, D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
    D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R16_UINT: u32 = 57;
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
const DXGI_FORMAT_BC5_UNORM: u32 = 83;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;

const D3D12_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_CMP_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_ADDR_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT: u64 = 512;

const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const SHADER_STAGE_ALL_GFX: u32 = SHADER_STAGE_VERTEX_BIT | SHADER_STAGE_FRAGMENT_BIT;

const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x0000_0002;
const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x0000_0001;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = if cfg!(windows) && std::path::Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry535")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry535_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry535 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry535] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} rq={}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        vk_dev.supports_hardware_ray_query()
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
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
        for b in *list {
            if !out.iter().any(|e: &D3d12ExecShaderBindingSpec| {
                e.spirv_binding == b.spirv_binding && e.kind == b.kind
            }) {
                out.push(*b);
            }
        }
    }
    out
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
    let (opt1, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone()).unwrap_or_else(|e| {
        panic!("second optimize_spirv_with_stats failed for {source_name}: {e:?}")
    });
    assert_eq!(opt1, opt2, "{source_name}: optimizer must be idempotent");
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt1, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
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

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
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
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_CMP_ALWAYS,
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
        dst_blend: [1; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn storage_slot(
    stages: u32,
    spirv_binding: u32,
    kind: u32,
    res_id: u64,
    size: u64,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind,
        stages,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: res_id,
            offset: 0,
            size,
        },
    }
}

fn tex_srv_slot(
    stages: u32,
    spirv_binding: u32,
    res_id: u64,
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 1,
        stages,
        payload: D3d12ExecResolvedBinding::TextureSrv {
            resource_id: res_id,
            most_detailed_mip: 0,
            mip_levels,
            dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first_array_slice: 0,
            array_size: 1,
        },
    }
}

fn point_clamp_sampler_slot(stages: u32, spirv_binding: u32) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 3,
        stages,
        payload: D3d12ExecResolvedBinding::Sampler {
            filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            address_u: D3D12_ADDR_CLAMP,
            address_v: D3D12_ADDR_CLAMP,
            address_w: D3D12_ADDR_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 0,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 10.0,
        },
    }
}

fn copy_buf_cmd(dst_id: u64, src_id: u64, num_bytes: u64) -> D3d12ExecCommand {
    D3d12ExecCommand::CopyBufferRegion {
        dst_id,
        dst_offset: 0,
        src_id,
        src_offset: 0,
        num_bytes,
    }
}

fn assert_zero_leaks(exec: &mut D3d12VkExecutor, ids: &[u64]) {
    for &id in ids {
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
    let _ = exec.evict_resources(ids);

    assert_eq!(exec.recycled_slab_stats(), (0, 0));
    assert_eq!(exec.tracked_allocated_bytes(), 0);
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0);
    assert_eq!(ring.resident_slab_bytes, 0);
    assert_eq!(ring.pending_res_destroys, 0);
    assert_eq!(ring.pending_slab_retires, 0);
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    debug_assert!(align.is_power_of_two());
    (val + (align - 1)) & !(align - 1)
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (val + (align - 1)) & !(align - 1)
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_i32(bytes: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    &readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
        .1
}

// ============================================================================
// BC1 / BC3 / BC5 / BC7 deterministic encoders + FP16 / sRGB helpers
// ============================================================================

fn write_bits_le(dst: &mut [u8], bit_offset: usize, bit_count: usize, value: u32) {
    for i in 0..bit_count {
        let bit = (value >> i) & 1;
        if bit != 0 {
            let pos = bit_offset + i;
            dst[pos / 8] |= 1u8 << (pos % 8);
        }
    }
}

fn pack_rgb565(r5: u16, g6: u16, b5: u16) -> u16 {
    (r5 << 11) | (g6 << 5) | b5
}

fn rgb565_to_unorm8(c: u16) -> [u8; 3] {
    let r5 = ((c >> 11) & 0x1F) as u32;
    let g6 = ((c >> 5) & 0x3F) as u32;
    let b5 = (c & 0x1F) as u32;
    let r8 = ((r5 << 3) | (r5 >> 2)) as u8;
    let g8 = ((g6 << 2) | (g6 >> 4)) as u8;
    let b8 = ((b5 << 3) | (b5 >> 2)) as u8;
    [r8, g8, b8]
}

fn encode_bc1_solid(r5: u16, g6: u16, b5: u16) -> ([u8; 8], [u8; 4]) {
    let c0 = pack_rgb565(r5, g6, b5);
    assert!(c0 > 0);
    let c1 = 0u16;
    let mut block = [0u8; 8];
    block[0..2].copy_from_slice(&c0.to_le_bytes());
    block[2..4].copy_from_slice(&c1.to_le_bytes());
    let rgb = rgb565_to_unorm8(c0);
    (block, [rgb[0], rgb[1], rgb[2], 255])
}

fn encode_bc3_solid(r5: u16, g6: u16, b5: u16, a0: u8) -> ([u8; 16], [u8; 4]) {
    let mut block = [0u8; 16];
    block[0] = a0;
    block[1] = 0;
    let (bc1, rgb) = encode_bc1_solid(r5, g6, b5);
    block[8..16].copy_from_slice(&bc1);
    (block, [rgb[0], rgb[1], rgb[2], a0])
}

fn encode_bc5_solid(r0: u8, g0: u8) -> ([u8; 16], [u8; 4]) {
    let mut block = [0u8; 16];
    block[0] = r0;
    block[1] = 0;
    block[8] = g0;
    block[9] = 0;
    (block, [r0, g0, 0, 255])
}

fn encode_bc7_mode6_solid(r: u8, g: u8, b: u8, a: u8) -> ([u8; 16], [u8; 4]) {
    let p_bit = r & 1;
    assert_eq!(g & 1, p_bit);
    assert_eq!(b & 1, p_bit);
    assert_eq!(a & 1, p_bit);
    let r7 = (r >> 1) as u32;
    let g7 = (g >> 1) as u32;
    let b7 = (b >> 1) as u32;
    let a7 = (a >> 1) as u32;
    let p = p_bit as u32;

    let mut block = [0u8; 16];
    write_bits_le(&mut block, 0, 7, 0b100_0000);
    write_bits_le(&mut block, 7, 7, r7);
    write_bits_le(&mut block, 14, 7, r7);
    write_bits_le(&mut block, 21, 7, g7);
    write_bits_le(&mut block, 28, 7, g7);
    write_bits_le(&mut block, 35, 7, b7);
    write_bits_le(&mut block, 42, 7, b7);
    write_bits_le(&mut block, 49, 7, a7);
    write_bits_le(&mut block, 56, 7, a7);
    write_bits_le(&mut block, 63, 1, p);
    write_bits_le(&mut block, 64, 1, p);
    (block, [r, g, b, a])
}

type BcMipLayout = (u64, u32, u32, u32);

fn pack_bc_mip_chain(
    mip_blocks: &[&[u8]],
    block_bytes: u32,
    use_aligned_pitch: bool,
) -> (Vec<u8>, Vec<BcMipLayout>) {
    assert_eq!(mip_blocks.len(), 5);
    let mut data = Vec::new();
    let mut layouts = Vec::with_capacity(5);
    for (mip, block) in mip_blocks.iter().enumerate() {
        assert_eq!(block.len(), block_bytes as usize);
        let dim = (16u32 >> mip).max(1);
        let bx = dim.div_ceil(4);
        let by = dim.div_ceil(4);
        let tight_pitch = bx * block_bytes;
        let row_pitch = if use_aligned_pitch {
            align_up_u32(tight_pitch, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
        } else {
            tight_pitch
        };
        let off = align_up_u64(data.len() as u64, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        if (off as usize) > data.len() {
            data.resize(off as usize, 0);
        }
        for _y in 0..by {
            let row_start = data.len();
            for _x in 0..bx {
                data.extend_from_slice(block);
            }
            let written = data.len() - row_start;
            if (row_pitch as usize) > written {
                data.resize(row_start + row_pitch as usize, 0);
            }
        }
        layouts.push((off, row_pitch, dim, dim));
    }
    (data, layouts)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x3FF) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (mant << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

fn linear_to_srgb_byte(c: f32) -> u8 {
    let clamped = c.clamp(0.0, 1.0);
    let s = if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
}

// ============================================================================
// Test 1: DispatchIndirect -> Dynamic VB/IB16/IB32 + DrawIndexedIndirect
// ============================================================================

#[test]
fn entry535_dispatch_indirect_to_draw_indexed_indirect_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("indirect_dispatch_draw") else {
        return;
    };

    // Pass 1: 4 threads atomically append entries via InterlockedAdd and thread 0 writes
    // GPU-computed dispatch dimensions (4, 1, 1) into gDispatchArgs.
    let pass1_hlsl = r#"
RWStructuredBuffer<uint> gCounter : register(u0);
RWStructuredBuffer<uint> gAppend : register(u1);
RWStructuredBuffer<uint> gDispatchArgs : register(u2);

[numthreads(4, 1, 1)]
void CS_Pass1(uint3 dtid : SV_DispatchThreadID) {
    uint old_idx = 0u;
    InterlockedAdd(gCounter[0], 1u, old_idx);
    gAppend[old_idx] = 0x53500000u | (dtid.x * 17u);
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x == 0u) {
        uint total = gCounter[0];
        gDispatchArgs[0] = total;
        gDispatchArgs[1] = 1u;
        gDispatchArgs[2] = 1u;
    }
}
"#;

    // Pass 2: Launched via DispatchIndirect using gDispatchArgs = (4, 1, 1).
    // Synthesizes 12 vertices (0..5 for 32-bit Draw B with negative base_vertex=-6,
    // 6..11 for 16-bit Draw A with positive base_vertex=+6), R16_UINT and R32_UINT
    // index buffers with leading sentinel entries, and two 20-byte DrawIndexedIndirect
    // arg structs with non-zero first_index, signed base_vertex, and non-zero first_instance.
    let pass2_hlsl = r#"
struct Vertex {
    float4 pos;
    float4 col;
};

StructuredBuffer<uint> gCounter : register(t0);
StructuredBuffer<uint> gAppend : register(t1);
RWStructuredBuffer<Vertex> gVerts : register(u0);
RWStructuredBuffer<uint> gIb16Words : register(u1);
RWStructuredBuffer<uint> gIb32 : register(u2);
RWStructuredBuffer<uint> gDrawArgs : register(u3);
RWStructuredBuffer<uint> gCheck : register(u4);

Vertex make_vert(float x, float y, float r, float g, float b) {
    Vertex v;
    v.pos = float4(x, y, 0.25, 1.0);
    v.col = float4(r, g, b, 1.0);
    return v;
}

[numthreads(1, 1, 1)]
void CS_Pass2(uint3 gid : SV_GroupID) {
    uint lane = gid.x;
    uint entry = gAppend[lane];
    gCheck[lane] = entry ^ gCounter[0];

    // Left half NDC x in [-1, 0], right half NDC x in [0, 1], y in [-1, 1].
    if (lane == 0u) {
        // Vertices 0..5: Draw B (32-bit IB, right half, selected via base_vertex = -6).
        // Tri 0 (bottom-right / lower triangle in screen coords): cyan-green.
        gVerts[0] = make_vert(0.0, -1.0, 0.0, 200.0 / 255.0, 0.0);
        gVerts[1] = make_vert(1.0, -1.0, 0.0, 200.0 / 255.0, 0.0);
        gVerts[2] = make_vert(1.0,  1.0, 0.0, 200.0 / 255.0, 0.0);
        // Tri 1 (upper triangle in NDC): deep teal-blue.
        gVerts[3] = make_vert(0.0, -1.0, 48.0 / 255.0, 128.0 / 255.0, 0.0);
        gVerts[4] = make_vert(1.0,  1.0, 48.0 / 255.0, 128.0 / 255.0, 0.0);
        gVerts[5] = make_vert(0.0,  1.0, 48.0 / 255.0, 128.0 / 255.0, 0.0);
    } else if (lane == 1u) {
        // Vertices 6..11: Draw A (16-bit IB, left half, selected via base_vertex = +6).
        // Tri 0: bright red-orange.
        gVerts[6]  = make_vert(-1.0, -1.0, 240.0 / 255.0, 32.0 / 255.0, 0.0);
        gVerts[7]  = make_vert( 0.0, -1.0, 240.0 / 255.0, 32.0 / 255.0, 0.0);
        gVerts[8]  = make_vert( 0.0,  1.0, 240.0 / 255.0, 32.0 / 255.0, 0.0);
        // Tri 1: warm amber.
        gVerts[9]  = make_vert(-1.0, -1.0, 200.0 / 255.0, 180.0 / 255.0, 0.0);
        gVerts[10] = make_vert( 0.0,  1.0, 200.0 / 255.0, 180.0 / 255.0, 0.0);
        gVerts[11] = make_vert(-1.0,  1.0, 200.0 / 255.0, 180.0 / 255.0, 0.0);
    } else if (lane == 2u) {
        // R16_UINT IB: [0xFFFF, 0xFFFF, 0, 1, 2, 3, 4, 5] packed into 4 uint32 words.
        gIb16Words[0] = 0xFFFFFFFFu;
        gIb16Words[1] = 0u | (1u << 16);
        gIb16Words[2] = 2u | (3u << 16);
        gIb16Words[3] = 4u | (5u << 16);

        // Draw A args at offset 0 (words 0..4):
        // index_count=6, instance_count=1, first_index=2, base_vertex=+6, first_instance=17
        gDrawArgs[0] = 6u;
        gDrawArgs[1] = 1u;
        gDrawArgs[2] = 2u;
        gDrawArgs[3] = asuint((int)6);
        gDrawArgs[4] = 17u;
    } else if (lane == 3u) {
        // R32_UINT IB: [99, 99, 99, 6, 7, 8, 9, 10, 11]
        gIb32[0] = 99u;
        gIb32[1] = 99u;
        gIb32[2] = 99u;
        gIb32[3] = 6u;
        gIb32[4] = 7u;
        gIb32[5] = 8u;
        gIb32[6] = 9u;
        gIb32[7] = 10u;
        gIb32[8] = 11u;

        // Draw B args at offset 20 (words 5..9):
        // index_count=6, instance_count=1, first_index=3, base_vertex=-6, first_instance=29
        gDrawArgs[5] = 6u;
        gDrawArgs[6] = 1u;
        gDrawArgs[7] = 3u;
        gDrawArgs[8] = asuint((int)-6);
        gDrawArgs[9] = 29u;
    }
}
"#;

    let vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION;
    float4 col : COLOR0;
    uint iid : SV_InstanceID;
};
struct VsOut {
    float4 pos : SV_Position;
    nointerpolation float4 col : COLOR0;
};
VsOut VSMain(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = float4(input.col.r, input.col.g, (float)input.iid / 255.0, 1.0);
    return o;
}
"#;

    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    nointerpolation float4 col : COLOR0;
};
float4 PSMain(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let (p1_spv, p1_b) = compile_hlsl_opt("e535_ind_p1", pass1_hlsl, "CS_Pass1", "cs_6_6", 0);
    let (p2_spv, p2_b) = compile_hlsl_opt("e535_ind_p2", pass2_hlsl, "CS_Pass2", "cs_6_6", 0);
    let (vs_spv, vs_b) = compile_hlsl_opt("e535_ind_vs", vs_hlsl, "VSMain", "vs_6_6", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e535_ind_ps",
        ps_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let gfx_b = merge_bindings(&[&vs_b, &ps_b]);

    let w = 32u32;
    let h = 16u32;
    let row_pitch = align_up_u32(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_bytes = (row_pitch * h) as usize;

    const COUNTER: u64 = 535_100;
    const APPEND: u64 = 535_101;
    const DISPATCH_ARGS: u64 = 535_102;
    const VERTS: u64 = 535_103;
    const IB16: u64 = 535_104;
    const IB32: u64 = 535_105;
    const DRAW_ARGS: u64 = 535_106;
    const CHECK: u64 = 535_107;
    const RT: u64 = 535_108;
    const RB_RT: u64 = 535_109;
    const RB_META: u64 = 535_110;
    const RB_COUNTER: u64 = 535_111;
    const RB_APPEND: u64 = 535_112;
    const RB_DRAW_ARGS: u64 = 535_113;
    const RB_CHECK: u64 = 535_114;
    const ALL_IDS: [u64; 15] = [
        COUNTER,
        APPEND,
        DISPATCH_ARGS,
        VERTS,
        IB16,
        IB32,
        DRAW_ARGS,
        CHECK,
        RT,
        RB_RT,
        RB_META,
        RB_COUNTER,
        RB_APPEND,
        RB_DRAW_ARGS,
        RB_CHECK,
    ];

    let resources = vec![
        make_buffer_spec(COUNTER, 16, false, false),
        make_buffer_spec(APPEND, 16, false, false),
        make_buffer_spec(DISPATCH_ARGS, 16, false, false),
        make_buffer_spec(VERTS, 12 * 32, false, false),
        make_buffer_spec(IB16, 16, false, false),
        make_buffer_spec(IB32, 36, false, false),
        make_buffer_spec(DRAW_ARGS, 40, false, false),
        make_buffer_spec(CHECK, 16, false, false),
        make_tex2d_spec(RT, w, h, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(RB_RT, rt_rb_bytes as u64, false, true),
        make_buffer_spec(RB_META, 16, false, true),
        make_buffer_spec(RB_COUNTER, 16, false, true),
        make_buffer_spec(RB_APPEND, 16, false, true),
        make_buffer_spec(RB_DRAW_ARGS, 40, false, true),
        make_buffer_spec(RB_CHECK, 16, false, true),
    ];

    let pso1 = D3d12ExecComputePsoSpec {
        id: 535_101,
        cs_spirv: p1_spv,
        bindings: p1_b.clone(),
    };
    let pso2 = D3d12ExecComputePsoSpec {
        id: 535_102,
        cs_spirv: p2_spv,
        bindings: p2_b.clone(),
    };
    let input_elements = vec![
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
    ];
    let mut gfx_pso = default_gfx_pso(
        535_103,
        vs_spv,
        ps_spv,
        gfx_b,
        input_elements,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    gfx_pso.vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)];

    let cmds = vec![
        // Zero-initialize counter before InterlockedAdd.
        D3d12ExecCommand::FillBuffer {
            dst_id: COUNTER,
            dst_offset: 0,
            num_bytes: 16,
            pattern: vec![0u8; 4],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: DISPATCH_ARGS,
            dst_offset: 0,
            num_bytes: 16,
            pattern: vec![0u8; 4],
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: COUNTER,
            before: 0x400,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: DISPATCH_ARGS,
            before: 0x400,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        // Pass 1: GPU computes dispatch dimensions (4, 1, 1) and appends 4 items.
        D3d12ExecCommand::Dispatch {
            pso_id: pso1.id,
            bindings: vec![
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    find_binding(&p1_b, 4, 0),
                    4,
                    COUNTER,
                    16,
                ),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    find_binding(&p1_b, 4, 1),
                    4,
                    APPEND,
                    16,
                ),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    find_binding(&p1_b, 4, 2),
                    4,
                    DISPATCH_ARGS,
                    16,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        // Transition Pass 1 outputs into Pass 2 inputs / DispatchIndirect argument state.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: COUNTER,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: APPEND,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: DISPATCH_ARGS,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        },
        // Pass 2: DispatchIndirect reads GPU-written (4, 1, 1) and builds VB/IB16/IB32/DrawArgs.
        D3d12ExecCommand::DispatchIndirect {
            pso_id: pso2.id,
            bindings: vec![
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    find_binding(&p2_b, 2, 0),
                    2,
                    COUNTER,
                    16,
                ),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    find_binding(&p2_b, 2, 1),
                    2,
                    APPEND,
                    16,
                ),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    find_binding(&p2_b, 4, 0),
                    4,
                    VERTS,
                    12 * 32,
                ),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    find_binding(&p2_b, 4, 1),
                    4,
                    IB16,
                    16,
                ),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    find_binding(&p2_b, 4, 2),
                    4,
                    IB32,
                    36,
                ),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    find_binding(&p2_b, 4, 3),
                    4,
                    DRAW_ARGS,
                    40,
                ),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    find_binding(&p2_b, 4, 4),
                    4,
                    CHECK,
                    16,
                ),
            ],
            arg_buf_id: DISPATCH_ARGS,
            arg_offset: 0,
        },
        // Transition Pass 2 outputs for graphics consumption.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: VERTS,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: IB16,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_INDEX_BUFFER,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: IB32,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_INDEX_BUFFER,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: DRAW_ARGS,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        },
        // Pass 3: Clear and draw both 16-bit and 32-bit indexed indirect calls.
        D3d12ExecCommand::ClearRtv {
            resource_id: RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [16.0 / 255.0, 24.0 / 255.0, 32.0 / 255.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VERTS, 0, 32)],
        },
        // Draw A: 16-bit index buffer, first_index=2, base_vertex=+6, first_instance=17.
        D3d12ExecCommand::SetIndexBuffer(Some((IB16, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: gfx_pso.id,
            bindings: Vec::new(),
            arg_buf_id: DRAW_ARGS,
            arg_offset: 0,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 20,
        },
        // Draw B: 32-bit index buffer, first_index=3, base_vertex=-6, first_instance=29.
        D3d12ExecCommand::SetIndexBuffer(Some((IB32, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: gfx_pso.id,
            bindings: Vec::new(),
            arg_buf_id: DRAW_ARGS,
            arg_offset: 20,
            count_buf_id: None,
            count_offset: 0,
            max_count: 1,
            stride: 20,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RT,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        copy_buf_cmd(RB_META, DISPATCH_ARGS, 16),
        copy_buf_cmd(RB_COUNTER, COUNTER, 16),
        copy_buf_cmd(RB_APPEND, APPEND, 16),
        copy_buf_cmd(RB_DRAW_ARGS, DRAW_ARGS, 40),
        copy_buf_cmd(RB_CHECK, CHECK, 16),
    ];

    let readback_specs = [
        (RB_RT, rt_rb_bytes),
        (RB_META, 16),
        (RB_COUNTER, 16),
        (RB_APPEND, 16),
        (RB_DRAW_ARGS, 40),
        (RB_CHECK, 16),
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &readback_specs,
            &[gfx_pso],
            &[pso1, pso2],
            &cmds,
            None,
        )
        .expect("execute_batch entry535 indirect dispatch to draw indexed indirect");

    // Verify Pass 1 outputs: counter == 4, dispatch args == (4, 1, 1), append set complete.
    let counter_rb = find_rb(&res.readback_buffers, RB_COUNTER);
    assert_eq!(read_u32(counter_rb, 0), 4, "append counter must equal 4");

    let dargs_rb = find_rb(&res.readback_buffers, RB_META);
    assert_eq!(read_u32(dargs_rb, 0), 4, "dispatch arg x");
    assert_eq!(read_u32(dargs_rb, 4), 1, "dispatch arg y");
    assert_eq!(read_u32(dargs_rb, 8), 1, "dispatch arg z");

    let append_rb = find_rb(&res.readback_buffers, RB_APPEND);
    let mut append_vals = [
        read_u32(append_rb, 0),
        read_u32(append_rb, 4),
        read_u32(append_rb, 8),
        read_u32(append_rb, 12),
    ];
    let check_rb = find_rb(&res.readback_buffers, RB_CHECK);
    for (i, &val) in append_vals.iter().enumerate() {
        assert_eq!(
            read_u32(check_rb, i * 4),
            val ^ 4u32,
            "Pass 2 lane {i} must observe Pass 1 append list and counter"
        );
    }
    append_vals.sort_unstable();
    assert_eq!(
        append_vals,
        [0x5350_0000, 0x5350_0011, 0x5350_0022, 0x5350_0033],
        "append list must contain all 4 distinct thread entries"
    );

    // Verify Pass 2 DrawIndexedIndirect arguments.
    let draw_args_rb = find_rb(&res.readback_buffers, RB_DRAW_ARGS);
    assert_eq!(
        (
            read_u32(draw_args_rb, 0),
            read_u32(draw_args_rb, 4),
            read_u32(draw_args_rb, 8),
            read_i32(draw_args_rb, 12),
            read_u32(draw_args_rb, 16),
        ),
        (6, 1, 2, 6, 17),
        "Draw A (16-bit IB) args mismatch"
    );
    assert_eq!(
        (
            read_u32(draw_args_rb, 20),
            read_u32(draw_args_rb, 24),
            read_u32(draw_args_rb, 28),
            read_i32(draw_args_rb, 32),
            read_u32(draw_args_rb, 36),
        ),
        (6, 1, 3, -6, 29),
        "Draw B (32-bit IB) args mismatch"
    );

    // Verify every pixel on the 32x16 target exactly against the CPU reference.
    // The executor applies D3D12 +Y-up negative viewport height flip, so py=0 is NDC y=+1
    // and py=h-1 is NDC y=-1.
    let rt_rb = find_rb(&res.readback_buffers, RB_RT);
    let mut counts = [0usize; 4];
    for py in 0..h {
        let ny = 1.0 - (py as f32 + 0.5) / (h as f32) * 2.0;
        for px in 0..w {
            let nx = (px as f32 + 0.5) / (w as f32) * 2.0 - 1.0;
            let off = (py * row_pitch + px * 4) as usize;
            let got = [rt_rb[off], rt_rb[off + 1], rt_rb[off + 2], rt_rb[off + 3]];
            let (exp, bucket) = if nx < 0.0 {
                // Draw A (16-bit IB, first_instance=17). Diagonal from (-1,-1) to (0,1):
                // local_x = nx + 1 in [0,1], local_y = (ny + 1) * 0.5 in [0,1].
                let lx = nx + 1.0;
                let ly = (ny + 1.0) * 0.5;
                if lx >= ly {
                    ([240, 32, 17, 255], 0)
                } else {
                    ([200, 180, 17, 255], 1)
                }
            } else {
                // Draw B (32-bit IB, first_instance=29). Diagonal from (0,-1) to (1,1):
                let lx = nx;
                let ly = (ny + 1.0) * 0.5;
                if lx >= ly {
                    ([0, 200, 29, 255], 2)
                } else {
                    ([48, 128, 29, 255], 3)
                }
            };
            assert_eq!(
                got, exp,
                "pixel ({px},{py}) nx={nx:.3} ny={ny:.3} mismatch: got={got:?} exp={exp:?}"
            );
            counts[bucket] += 1;
        }
    }
    assert!(
        counts.iter().all(|&c| c > 0),
        "all 4 triangles must cover pixels, counts={counts:?}"
    );
    eprintln!(
        "[entry535 pass] indirect_dispatch_to_draw_indexed_indirect: 512/512 exact pixels counts={counts:?}"
    );

    assert_zero_leaks(&mut exec, &ALL_IDS);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: BC1/BC3/BC5/BC7 mip tails (CS + PS) + RGBA8_UNORM_SRGB round-trip
// ============================================================================

#[test]
fn entry535_bc1_bc3_bc5_bc7_mip_tails_and_srgb_gamma_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("bc_srgb") else {
        return;
    };

    // Sample all 5 mip levels (16x16 -> 8x8 -> 4x4 -> 2x2 -> 1x1) in cs_6_6.
    let bc_cs_hlsl = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(5, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint mip = dtid.x;
    gOut[mip] = gTex.SampleLevel(gSamp, float2(0.5, 0.5), (float)mip);
}
"#;

    let fs_vs_hlsl = r#"
struct VsOut {
    float4 pos : SV_Position;
};
VsOut VSMain(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
"#;

    // Sample mip level = floor(pos.x) in ps_6_6 into an RGBA8_UNORM render target.
    let bc_ps_hlsl = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint mip = min((uint)pos.x, 4u);
    return gTex.SampleLevel(gSamp, float2(0.5, 0.5), (float)mip);
}
"#;

    let (bc_cs_spv, bc_cs_b) = compile_hlsl_opt("e535_bc_cs", bc_cs_hlsl, "CSMain", "cs_6_6", 0);
    let (fs_vs_spv, fs_vs_b) = compile_hlsl_opt("e535_fs_vs", fs_vs_hlsl, "VSMain", "vs_6_6", 0);
    let (bc_ps_spv, bc_ps_b) = compile_hlsl_opt(
        "e535_bc_ps",
        bc_ps_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let bc_gfx_b = merge_bindings(&[&fs_vs_b, &bc_ps_b]);

    let bc_cs_pso = D3d12ExecComputePsoSpec {
        id: 535_201,
        cs_spirv: bc_cs_spv,
        bindings: bc_cs_b.clone(),
    };
    let bc_ps_pso = default_gfx_pso(
        535_202,
        fs_vs_spv.clone(),
        bc_ps_spv,
        bc_gfx_b,
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let bc1_mips = [
        encode_bc1_solid(31, 0, 0),
        encode_bc1_solid(0, 63, 0),
        encode_bc1_solid(0, 0, 31),
        encode_bc1_solid(16, 32, 16), // 2x2 tail
        encode_bc1_solid(31, 63, 0),  // 1x1 tail
    ];
    let bc3_mips = [
        encode_bc3_solid(31, 0, 0, 255),
        encode_bc3_solid(0, 63, 0, 192),
        encode_bc3_solid(0, 0, 31, 128),
        encode_bc3_solid(16, 32, 31, 64), // 2x2 tail
        encode_bc3_solid(31, 63, 31, 32), // 1x1 tail
    ];
    let bc5_mips = [
        encode_bc5_solid(255, 32),
        encode_bc5_solid(192, 64),
        encode_bc5_solid(128, 128),
        encode_bc5_solid(64, 192), // 2x2 tail
        encode_bc5_solid(32, 255), // 1x1 tail
    ];
    let bc7_mips = [
        encode_bc7_mode6_solid(254, 0, 0, 254),
        encode_bc7_mode6_solid(0, 192, 0, 192),
        encode_bc7_mode6_solid(0, 0, 128, 128),
        encode_bc7_mode6_solid(128, 192, 64, 64), // 2x2 tail
        encode_bc7_mode6_solid(193, 129, 65, 255), // 1x1 tail with P-bit=1
    ];

    struct BcCase<'a> {
        name: &'a str,
        dxgi: u32,
        block_bytes: u32,
        aligned_pitch: bool,
        blocks: Vec<Vec<u8>>,
        expected: Vec<[u8; 4]>,
    }

    let cases = [
        BcCase {
            name: "BC1_UNORM (aligned)",
            dxgi: DXGI_FORMAT_BC1_UNORM,
            block_bytes: 8,
            aligned_pitch: true,
            blocks: bc1_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc1_mips.iter().map(|m| m.1).collect(),
        },
        BcCase {
            name: "BC3_UNORM (aligned)",
            dxgi: DXGI_FORMAT_BC3_UNORM,
            block_bytes: 16,
            aligned_pitch: true,
            blocks: bc3_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc3_mips.iter().map(|m| m.1).collect(),
        },
        BcCase {
            name: "BC5_UNORM (tight)",
            dxgi: DXGI_FORMAT_BC5_UNORM,
            block_bytes: 16,
            aligned_pitch: false,
            blocks: bc5_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc5_mips.iter().map(|m| m.1).collect(),
        },
        BcCase {
            name: "BC7_UNORM (tight)",
            dxgi: DXGI_FORMAT_BC7_UNORM,
            block_bytes: 16,
            aligned_pitch: false,
            blocks: bc7_mips.iter().map(|m| m.0.to_vec()).collect(),
            expected: bc7_mips.iter().map(|m| m.1).collect(),
        },
    ];

    let mut all_ids = Vec::new();
    let cs_tex_b = find_binding(&bc_cs_b, 1, 0);
    let cs_samp_b = find_binding(&bc_cs_b, 3, 0);
    let cs_out_b = find_binding(&bc_cs_b, 4, 0);
    let ps_tex_b = find_binding(&bc_ps_b, 1, 0);
    let ps_samp_b = find_binding(&bc_ps_b, 3, 0);

    let rt_pitch = align_up_u32(5 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    for (idx, case) in cases.iter().enumerate() {
        let base_id = 535_210 + (idx as u64) * 10;
        let tex_id = base_id;
        let up_id = base_id + 1;
        let cs_out_id = base_id + 2;
        let rb_cs_id = base_id + 3;
        let rt_id = base_id + 4;
        let rb_ps_id = base_id + 5;
        let ids = [tex_id, up_id, cs_out_id, rb_cs_id, rt_id, rb_ps_id];
        all_ids.extend_from_slice(&ids);

        let block_refs: Vec<&[u8]> = case.blocks.iter().map(Vec::as_slice).collect();
        let (upload_bytes, layouts) =
            pack_bc_mip_chain(&block_refs, case.block_bytes, case.aligned_pitch);
        let cs_out_bytes = 5u64 * 16;

        let resources = vec![
            make_tex2d_spec(tex_id, 16, 16, 5, case.dxgi, false, false),
            make_buffer_spec(up_id, upload_bytes.len() as u64, true, false),
            make_buffer_spec(cs_out_id, cs_out_bytes, false, false),
            make_buffer_spec(rb_cs_id, cs_out_bytes, false, true),
            make_tex2d_spec(rt_id, 5, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
            make_buffer_spec(rb_ps_id, rt_pitch as u64, false, true),
        ];

        let mut cmds = Vec::new();
        for (mip, &(off, row_pitch, mw, mh)) in layouts.iter().enumerate() {
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: tex_id,
                dst_mip: mip as u32,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: up_id,
                src_offset: off,
                row_pitch,
                width: mw,
                height: mh,
                depth: 1,
            });
        }
        cmds.push(D3d12ExecCommand::ResourceBarrier {
            resource_id: tex_id,
            before: 0x400,
            after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        });
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: bc_cs_pso.id,
            bindings: vec![
                tex_srv_slot(SHADER_STAGE_COMPUTE_BIT, cs_tex_b, tex_id, 5, case.dxgi),
                point_clamp_sampler_slot(SHADER_STAGE_COMPUTE_BIT, cs_samp_b),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    cs_out_b,
                    4,
                    cs_out_id,
                    cs_out_bytes,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        });
        cmds.push(copy_buf_cmd(rb_cs_id, cs_out_id, cs_out_bytes));

        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, 5.0, 1.0, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[0, 0, 5, 1]]));
        cmds.push(D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST));
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: bc_ps_pso.id,
            bindings: vec![
                tex_srv_slot(SHADER_STAGE_ALL_GFX, ps_tex_b, tex_id, 5, case.dxgi),
                point_clamp_sampler_slot(SHADER_STAGE_ALL_GFX, ps_samp_b),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_ps_id,
            dst_offset: 0,
            row_pitch: rt_pitch,
            width: 5,
            height: 1,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        });

        let res = exec
            .execute_batch(
                &resources,
                &[(up_id, &upload_bytes)],
                &[
                    (rb_cs_id, cs_out_bytes as usize),
                    (rb_ps_id, rt_pitch as usize),
                ],
                std::slice::from_ref(&bc_ps_pso),
                std::slice::from_ref(&bc_cs_pso),
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("BC case {} failed: {e:?}", case.name));

        let cs_rb = find_rb(&res.readback_buffers, rb_cs_id);
        let ps_rb = find_rb(&res.readback_buffers, rb_ps_id);
        for (mip, exp) in case.expected.iter().enumerate() {
            for c in 0..4 {
                let f = read_f32(cs_rb, mip * 16 + c * 4);
                let cs_u8 = (f * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8;
                let ps_u8 = ps_rb[mip * 4 + c];
                assert!(
                    cs_u8.abs_diff(exp[c]) <= 2,
                    "{} cs_6_6 mip {mip} ch {c}: got={cs_u8} ({f:.5}) exp={}",
                    case.name,
                    exp[c]
                );
                assert!(
                    ps_u8.abs_diff(exp[c]) <= 2,
                    "{} ps_6_6 mip {mip} ch {c}: got={ps_u8} exp={}",
                    case.name,
                    exp[c]
                );
            }
        }
        eprintln!(
            "[entry535 pass] {} 5-mip tail verified in cs_6_6 and ps_6_6 (+-2 UNORM)",
            case.name
        );
    }

    // Part B: RGBA8_UNORM_SRGB hardware linear->sRGB encode and sRGB->linear decode round-trip.
    let srgb_samples: [[f32; 4]; 8] = [
        [0.0, 0.0, 0.0, 1.0],
        [0.214, 0.214, 0.214, 0.50], // sRGB ~0.50 (127..128), linear alpha 0.50 (127..128)
        [0.50, 0.214, 0.05, 0.25],
        [0.05, 0.50, 0.214, 0.75],
        [0.60, 0.30, 0.10, 0.40],
        [0.80, 0.15, 0.45, 0.60],
        [0.10, 0.85, 0.70, 0.80],
        [1.0, 1.0, 1.0, 1.0],
    ];
    let mut srgb_cb_bytes = Vec::with_capacity(8 * 16);
    for px in &srgb_samples {
        for &v in px {
            srgb_cb_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }

    let srgb_enc_ps_hlsl = r#"
cbuffer LinearVals : register(b0) {
    float4 gVals[8];
};
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint idx = min((uint)pos.x, 7u);
    return gVals[idx];
}
"#;
    let srgb_dec_ps_hlsl = r#"
Texture2D<float4> gSrgb : register(t0);
SamplerState gSamp : register(s0);
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    uint idx = min((uint)pos.x, 7u);
    float u = ((float)idx + 0.5) / 8.0;
    return gSrgb.SampleLevel(gSamp, float2(u, 0.5), 0.0);
}
"#;

    let (enc_ps_spv, enc_ps_b) = compile_hlsl_opt(
        "e535_srgb_enc",
        srgb_enc_ps_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (dec_ps_spv, dec_ps_b) = compile_hlsl_opt(
        "e535_srgb_dec",
        srgb_dec_ps_hlsl,
        "PSMain",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let enc_pso = default_gfx_pso(
        535_250,
        fs_vs_spv.clone(),
        enc_ps_spv,
        merge_bindings(&[&fs_vs_b, &enc_ps_b]),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    );
    let dec_pso = default_gfx_pso(
        535_251,
        fs_vs_spv,
        dec_ps_spv,
        merge_bindings(&[&fs_vs_b, &dec_ps_b]),
        Vec::new(),
        DXGI_FORMAT_R16G16B16A16_FLOAT,
    );

    const SRGB_CB: u64 = 535_260;
    const SRGB_RT: u64 = 535_261;
    const SRGB_RB: u64 = 535_262;
    const LIN_RT: u64 = 535_263;
    const LIN_RB: u64 = 535_264;
    let srgb_ids = [SRGB_CB, SRGB_RT, SRGB_RB, LIN_RT, LIN_RB];
    all_ids.extend_from_slice(&srgb_ids);

    let srgb_pitch = align_up_u32(8 * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let lin_pitch = align_up_u32(8 * 8, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let srgb_resources = vec![
        make_buffer_spec(SRGB_CB, 256, true, false),
        make_tex2d_spec(
            SRGB_RT,
            8,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            false,
            true,
        ),
        make_buffer_spec(SRGB_RB, srgb_pitch as u64, false, true),
        make_tex2d_spec(LIN_RT, 8, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, false, true),
        make_buffer_spec(LIN_RB, lin_pitch as u64, false, true),
    ];

    let mut cb_padded = srgb_cb_bytes;
    cb_padded.resize(256, 0);

    let srgb_cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(SRGB_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 1]]),
        D3d12ExecCommand::SetTopology(D3D12_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: enc_pso.id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: find_binding(&enc_ps_b, 0, 0),
                kind: 0,
                stages: SHADER_STAGE_ALL_GFX,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: SRGB_CB,
                    offset: 0,
                    size: 256,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: SRGB_RB,
            dst_offset: 0,
            row_pitch: srgb_pitch,
            width: 8,
            height: 1,
            src_tex_id: SRGB_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: SRGB_RT,
            before: 0x0000_0800,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(LIN_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: dec_pso.id,
            bindings: vec![
                tex_srv_slot(
                    SHADER_STAGE_ALL_GFX,
                    find_binding(&dec_ps_b, 1, 0),
                    SRGB_RT,
                    1,
                    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                ),
                point_clamp_sampler_slot(SHADER_STAGE_ALL_GFX, find_binding(&dec_ps_b, 3, 0)),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: LIN_RB,
            dst_offset: 0,
            row_pitch: lin_pitch,
            width: 8,
            height: 1,
            src_tex_id: LIN_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let srgb_res = exec
        .execute_batch(
            &srgb_resources,
            &[(SRGB_CB, &cb_padded)],
            &[(SRGB_RB, srgb_pitch as usize), (LIN_RB, lin_pitch as usize)],
            &[enc_pso, dec_pso],
            &[],
            &srgb_cmds,
            None,
        )
        .expect("execute_batch RGBA8_UNORM_SRGB encode/decode round-trip");

    let srgb_raw = find_rb(&srgb_res.readback_buffers, SRGB_RB);
    let lin_raw = find_rb(&srgb_res.readback_buffers, LIN_RB);
    for (i, &src) in srgb_samples.iter().enumerate() {
        let exp_srgb = [
            linear_to_srgb_byte(src[0]),
            linear_to_srgb_byte(src[1]),
            linear_to_srgb_byte(src[2]),
            (src[3] * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8,
        ];
        for c in 0..4 {
            let got_byte = srgb_raw[i * 4 + c];
            assert!(
                got_byte.abs_diff(exp_srgb[c]) <= 1,
                "sRGB encode sample {i} ch {c} (lin={}): got={got_byte} exp={}",
                src[c],
                exp_srgb[c]
            );
            let got_lin = f16_to_f32(read_u16(lin_raw, i * 8 + c * 2));
            let diff = (got_lin - src[c]).abs();
            assert!(
                diff <= 0.01,
                "sRGB decode sample {i} ch {c}: got={got_lin:.5} exp={:.5} diff={diff:.5}",
                src[c]
            );
        }
    }
    assert!(
        (127..=128).contains(&srgb_raw[4]),
        "linear 0.214 must encode to sRGB 127..128, got {}",
        srgb_raw[4]
    );
    assert!(
        (127..=128).contains(&srgb_raw[7]),
        "alpha 0.50 must stay linear (127..128), got {}",
        srgb_raw[7]
    );
    eprintln!(
        "[entry535 pass] RGBA8_UNORM_SRGB round-trip: 0.214 -> {} -> {:.4}, alpha 0.50 -> {}",
        srgb_raw[4],
        f16_to_f32(read_u16(lin_raw, 8)),
        srgb_raw[7]
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: DXR Dynamic TLAS 8-Frame Transform & InstanceID Update (RayQuery)
// ============================================================================

fn scale_translate_xform(sx: f32, sy: f32, tx: f32, ty: f32, tz: f32) -> [f32; 12] {
    [sx, 0.0, 0.0, tx, 0.0, sy, 0.0, ty, 0.0, 0.0, 1.0, tz]
}

fn make_tlas_instance(xform: [f32; 12], instance_id: u32, mask: u8) -> [u8; 64] {
    let mut b = [0u8; 64];
    for (i, &val) in xform.iter().enumerate() {
        b[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let id_and_mask = (instance_id & 0x00FF_FFFF) | ((mask as u32) << 24);
    b[48..52].copy_from_slice(&id_and_mask.to_le_bytes());
    b
}

#[test]
fn entry535_dxr_dynamic_tlas_8frame_transform_update_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = open_executor("dxr_tlas_8frame") else {
        return;
    };
    if !exec.vulkan_device().supports_hardware_ray_query() {
        eprintln!(
            "[entry535 skip] dxr_tlas_8frame: `{}` lacks VK_KHR_ray_query + VK_KHR_acceleration_structure",
            exec.vulkan_device().adapter_info().device_name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    // Inline RayQuery<RAY_FLAG_FORCE_OPAQUE> tracing a 16x16 grid of +Z rays.
    // Ray centers use fractional offset (0.35, 0.27) so no ray ever lands on a quad diagonal.
    let rq_cs_hlsl = r#"
RaytracingAccelerationStructure gScene : register(t0);
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(8, 8, 1)]
void CS_RayQuery(uint3 dtid : SV_DispatchThreadID) {
    uint px = dtid.x;
    uint py = dtid.y;
    uint idx = py * 16u + px;

    RayDesc ray;
    ray.Origin = float3((float)px + 0.35f, (float)py + 0.27f, 0.0f);
    ray.Direction = float3(0.0f, 0.0f, 1.0f);
    ray.TMin = 0.01f;
    ray.TMax = 100.0f;

    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, 0xFFu, ray);
    while (q.Proceed()) {
    }

    uint base = idx * 2u;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float2 bary = q.CommittedTriangleBarycentrics();
        gOut[base] = float4(1.0f, q.CommittedRayT(), bary.x, bary.y);
        gOut[base + 1u] = float4(
            (float)q.CommittedInstanceID(),
            (float)q.CommittedPrimitiveIndex(),
            0.0f,
            1.0f
        );
    } else {
        gOut[base] = float4(0.0f, -1.0f, 0.0f, 0.0f);
        gOut[base + 1u] = float4(-1.0f, -1.0f, 0.0f, 0.0f);
    }
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e535_rq_cs", rq_cs_hlsl, "CS_RayQuery", "cs_6_6", 0);
    let tlas_bind = find_binding(&cs_b, 11, 0);
    let out_bind = find_binding(&cs_b, 4, 0);
    let pso = D3d12ExecComputePsoSpec {
        id: 535_301,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    // Unit quad [0, 1] x [0, 1] at local z = 2.0 (2 triangles):
    //   prim 0: (0,0,2), (1,0,2), (0,1,2) -> bary = (lx, ly)
    //   prim 1: (1,1,2), (0,1,2), (1,0,2) -> bary = (1 - lx, 1 - ly)
    let verts: [f32; 18] = [
        0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 0.0, 1.0, 2.0, // prim 0
        1.0, 1.0, 2.0, 0.0, 1.0, 2.0, 1.0, 0.0, 2.0, // prim 1
    ];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    const VB: u64 = 535_310;
    const BLAS: u64 = 535_311;
    const TLAS: u64 = 535_312;
    const SCRATCH: u64 = 535_313;
    const INST_BUF: u64 = 535_314;
    const OUT_UAV: u64 = 535_315;
    const OUT_RB: u64 = 535_316;
    const ALL_IDS: [u64; 7] = [VB, BLAS, TLAS, SCRATCH, INST_BUF, OUT_UAV, OUT_RB];

    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: VB,
        vertex_offset: 0,
        vertex_count: 6,
        vertex_stride: 12,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let geom_spec = [D3d12ExecRtGeomSpec::Triangles(tri_spec[0].clone())];
    let allow_flags =
        D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE | D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE;
    let update_flags = allow_flags | D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE;

    let blas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(false, &geom_spec, 0, allow_flags)
        .expect("BLAS prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info_geoms_with_flags(true, &[], 2, allow_flags)
        .expect("TLAS prebuild info");
    let scratch_bytes = blas_info
        .scratch_data_size_bytes
        .max(tlas_info.scratch_data_size_bytes)
        .max(tlas_info.update_scratch_data_size_bytes)
        .max(65536);

    let out_bytes = (16 * 16 * 2 * 16) as u64;
    let resources = vec![
        make_buffer_spec(VB, 256, true, false),
        make_buffer_spec(
            BLAS,
            blas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(
            TLAS,
            tlas_info.result_data_max_size_bytes.max(4096),
            false,
            false,
        ),
        make_buffer_spec(SCRATCH, scratch_bytes, false, false),
        make_buffer_spec(INST_BUF, 256, true, false),
        make_buffer_spec(OUT_UAV, out_bytes, false, false),
        make_buffer_spec(OUT_RB, out_bytes, false, true),
    ];

    // 8 frames translating two 4x4 quads and switching their InstanceIDs & Z planes each frame.
    let quad_scale = 4.0f32;
    let frame_cfgs: [[(f32, f32, f32, u32); 2]; 8] = [
        [(1.0, 1.0, 0.0, 100), (10.0, 10.0, 2.0, 200)],
        [(2.0, 2.0, 1.0, 101), (9.0, 9.0, 3.0, 201)],
        [(10.0, 1.0, 2.0, 202), (1.0, 10.0, 4.0, 102)],
        [(5.0, 5.0, 5.0, 103), (7.0, 7.0, 2.0, 203)], // overlapping: inst 1 is closer (z=4 vs z=7)
        [(7.0, 7.0, 1.0, 204), (5.0, 5.0, 4.0, 104)], // overlapping swapped depth
        [(11.0, 6.0, 0.5, 105), (1.0, 6.0, 1.5, 205)],
        [(6.0, 1.0, 2.5, 206), (6.0, 11.0, 0.5, 106)],
        [(0.0, 12.0, 3.5, 107), (12.0, 0.0, 1.0, 207)],
    ];

    let mut steady_vram_bytes = None;
    for (frame_idx, insts) in frame_cfgs.iter().enumerate() {
        let mut inst_bytes = Vec::with_capacity(128);
        for &(tx, ty, tz, inst_id) in insts {
            inst_bytes.extend_from_slice(&make_tlas_instance(
                scale_translate_xform(quad_scale, quad_scale, tx, ty, tz),
                inst_id,
                0xFF,
            ));
        }

        let mut cmds = Vec::new();
        if frame_idx == 0 {
            cmds.push(D3d12ExecCommand::BuildRaytracingAsEx {
                dst_res_id: BLAS,
                dst_offset: 0,
                scratch_res_id: SCRATCH,
                scratch_offset: 0,
                src_res_id: None,
                src_offset: 0,
                build_flags: allow_flags,
                inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
            });
            cmds.push(D3d12ExecCommand::BuildRaytracingAsEx {
                dst_res_id: TLAS,
                dst_offset: 0,
                scratch_res_id: SCRATCH,
                scratch_offset: 0,
                src_res_id: None,
                src_offset: 0,
                build_flags: allow_flags,
                inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                    instance_buf_id: INST_BUF,
                    instance_buf_offset: 0,
                    instance_count: 2,
                    instance_blas_targets: vec![(BLAS, 0); 2],
                },
            });
        } else {
            cmds.push(D3d12ExecCommand::BuildRaytracingAsEx {
                dst_res_id: TLAS,
                dst_offset: 0,
                scratch_res_id: SCRATCH,
                scratch_offset: 0,
                src_res_id: Some(TLAS),
                src_offset: 0,
                build_flags: update_flags,
                inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                    instance_buf_id: INST_BUF,
                    instance_buf_offset: 0,
                    instance_count: 2,
                    instance_blas_targets: vec![(BLAS, 0); 2],
                },
            });
        }
        cmds.push(D3d12ExecCommand::Dispatch {
            pso_id: pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: tlas_bind,
                    kind: 11,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::AccelerationStructure {
                        resource_id: TLAS,
                        offset: 0,
                    },
                },
                storage_slot(SHADER_STAGE_COMPUTE_BIT, out_bind, 4, OUT_UAV, out_bytes),
            ],
            x: 2,
            y: 2,
            z: 1,
        });
        cmds.push(copy_buf_cmd(OUT_RB, OUT_UAV, out_bytes));

        let uploads: Vec<(u64, &[u8])> = if frame_idx == 0 {
            vec![(VB, &vb_bytes), (INST_BUF, &inst_bytes)]
        } else {
            vec![(INST_BUF, &inst_bytes)]
        };

        let res = exec
            .execute_batch(
                if frame_idx == 0 { &resources } else { &[] },
                &uploads,
                &[(OUT_RB, out_bytes as usize)],
                &[],
                if frame_idx == 0 {
                    std::slice::from_ref(&pso)
                } else {
                    &[]
                },
                &cmds,
                None,
            )
            .unwrap_or_else(|e| panic!("DXR TLAS frame {frame_idx} failed: {e:?}"));

        let rb = find_rb(&res.readback_buffers, OUT_RB);
        let mut hit_count = 0usize;
        for py in 0..16u32 {
            let oy = py as f32 + 0.27;
            for px in 0..16u32 {
                let ox = px as f32 + 0.35;
                let mut best: Option<(f32, u32, u32, f32, f32)> = None;
                for &(tx, ty, tz, inst_id) in insts {
                    let lx = (ox - tx) / quad_scale;
                    let ly = (oy - ty) / quad_scale;
                    if (0.0..=1.0).contains(&lx) && (0.0..=1.0).contains(&ly) {
                        let t = 2.0 + tz;
                        let (prim, bu, bv) = if lx + ly <= 1.0 {
                            (0u32, lx, ly)
                        } else {
                            (1u32, 1.0 - lx, 1.0 - ly)
                        };
                        if best.is_none_or(|b| t < b.0) {
                            best = Some((t, inst_id, prim, bu, bv));
                        }
                    }
                }
                let base = ((py * 16 + px) * 2 * 16) as usize;
                let got_hit = read_f32(rb, base);
                let got_t = read_f32(rb, base + 4);
                let got_bu = read_f32(rb, base + 8);
                let got_bv = read_f32(rb, base + 12);
                let got_id = read_f32(rb, base + 16);
                let got_prim = read_f32(rb, base + 20);
                if let Some((exp_t, exp_id, exp_prim, exp_bu, exp_bv)) = best {
                    hit_count += 1;
                    assert_eq!(
                        got_hit, 1.0,
                        "frame {frame_idx} ({px},{py}) expected HIT inst={exp_id}, got miss"
                    );
                    assert_eq!(
                        got_id as u32, exp_id,
                        "frame {frame_idx} ({px},{py}) InstanceID mismatch: got={got_id} exp={exp_id}"
                    );
                    assert_eq!(
                        got_prim as u32, exp_prim,
                        "frame {frame_idx} ({px},{py}) PrimitiveIndex mismatch: got={got_prim} exp={exp_prim}"
                    );
                    assert!(
                        (got_t - exp_t).abs() < 1e-3,
                        "frame {frame_idx} ({px},{py}) ray t mismatch: got={got_t} exp={exp_t}"
                    );
                    assert!(
                        (got_bu - exp_bu).abs() < 1e-3 && (got_bv - exp_bv).abs() < 1e-3,
                        "frame {frame_idx} ({px},{py}) bary mismatch: got=({got_bu},{got_bv}) exp=({exp_bu},{exp_bv})"
                    );
                } else {
                    assert_eq!(
                        got_hit, 0.0,
                        "frame {frame_idx} ({px},{py}) expected MISS, got hit inst={got_id} t={got_t}"
                    );
                }
            }
        }
        assert!(
            hit_count > 0,
            "frame {frame_idx} must record moving quad hits"
        );

        let cur_vram = exec.tracked_allocated_bytes();
        if let Some(prev) = steady_vram_bytes {
            assert_eq!(
                cur_vram, prev,
                "frame {frame_idx} steady-state VRAM must have 0 bytes growth (prev={prev}, cur={cur_vram})"
            );
        } else if frame_idx >= 1 {
            steady_vram_bytes = Some(cur_vram);
        }
        eprintln!(
            "[entry535] dxr_tlas_8frame f{frame_idx}: 256/256 verified hits={hit_count} tracked_bytes={cur_vram}"
        );
    }

    assert_zero_leaks(&mut exec, &ALL_IDS);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
