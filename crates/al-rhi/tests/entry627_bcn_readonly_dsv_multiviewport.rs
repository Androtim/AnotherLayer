//! Entry #627: Live dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. Hardware block-compressed texture sampling (`BC1_UNORM`, `BC3_UNORM`, `BC5_UNORM`,
//!    `BC7_UNORM`): uploads known 2x2 grids of 4x4 compressed blocks (8 bytes/block for BC1,
//!    16 bytes/block for BC3/BC5/BC7) via `CopyBufferToTexture`, samples all 4 textures in a
//!    single shader pass onto the 4 quadrants of a `64x64` `R8G8B8A8_UNORM` target, reads back
//!    RGBA, and verifies hardware-decompressed colors and channels on both adapters.
//! 2. Simultaneous read-only depth DSV + depth SRV (`DEPTH_READ | PIXEL_SHADER_RESOURCE`):
//!    renders an occluder quad on the left half at `z = 0.25` into an `R32_TYPELESS` /
//!    `D32_FLOAT` depth buffer cleared to `1.0`, transitions to `DEPTH_READ | PIXEL_SHADER_RESOURCE`,
//!    binds the depth buffer simultaneously as a read-only DSV and an `R32_FLOAT` SRV, draws a
//!    pass at `z = 0.5` outputting the sampled depth value, and verifies occluded pixels reject
//!    the draw while passing pixels read `1.0` from the SRV.
//! 3. Multi-viewport (`4` viewports + `4` scissor rects via `SV_ViewportArrayIndex` in `gs_5_0`):
//!    in a single draw call, emits 4 distinct colored triangles routed to viewports `0..3` across
//!    the 4 quadrants of a `64x64` render target, reads back RGBA, and verifies exact colors with
//!    zero teardown leaks.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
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
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
const DXGI_FORMAT_BC5_UNORM: u32 = 83;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_DEPTH_READ: u32 = 0x0000_0020;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry627")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry627_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
    geometry_shader: bool,
    multi_viewport: bool,
    max_viewports: u32,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry627 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        geometry_shader: vk_dev.supports_geometry_shader(),
        multi_viewport: vk_dev.supports_multi_viewport(),
        max_viewports: vk_dev.max_viewports(),
    };
    eprintln!(
        "[entry627] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} gs={} multi_vp={} max_vp={}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.geometry_shader,
        caps.multi_viewport,
        caps.max_viewports,
    );
    let cache_dir = temp_cache_dir(label);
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
    let bindings = convert_bindings(&compiled.bindings, binding_offset);
    (opt, bindings)
}

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
}

fn aligned_pitch(row_bytes: u32) -> u32 {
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

#[allow(clippy::too_many_arguments)]
fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    gs_spirv: Option<Vec<u32>>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
    input_elements: Vec<D3d12ExecInputElement>,
    vs_inputs: Vec<(String, u32, u32)>,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv,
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
        dsv_format,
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

fn write_bits_le(buf: &mut [u8], bit_offset: usize, num_bits: usize, val: u32) {
    for i in 0..num_bits {
        let bit = (val >> i) & 1;
        let dst = bit_offset + i;
        let byte_idx = dst / 8;
        let bit_idx = dst % 8;
        buf[byte_idx] &= !(1 << bit_idx);
        buf[byte_idx] |= (bit as u8) << bit_idx;
    }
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
    assert!(c0 > 0, "BC1 helper expects c0 > 0");
    let mut block = [0u8; 8];
    block[0..2].copy_from_slice(&c0.to_le_bytes());
    block[2..4].copy_from_slice(&0u16.to_le_bytes());
    let rgb = rgb565_to_u8(c0);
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
    assert_eq!(g & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    assert_eq!(b & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    assert_eq!(a & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    let mut block = [0u8; 16];
    write_bits_le(&mut block, 0, 7, 0b100_0000);
    write_bits_le(&mut block, 7, 7, u32::from(r >> 1));
    write_bits_le(&mut block, 14, 7, u32::from(r >> 1));
    write_bits_le(&mut block, 21, 7, u32::from(g >> 1));
    write_bits_le(&mut block, 28, 7, u32::from(g >> 1));
    write_bits_le(&mut block, 35, 7, u32::from(b >> 1));
    write_bits_le(&mut block, 42, 7, u32::from(b >> 1));
    write_bits_le(&mut block, 49, 7, u32::from(a >> 1));
    write_bits_le(&mut block, 56, 7, u32::from(a >> 1));
    write_bits_le(&mut block, 63, 1, u32::from(p_bit));
    write_bits_le(&mut block, 64, 1, u32::from(p_bit));
    (block, [r, g, b, a])
}

fn build_2x2_bc_upload(blocks: &[&[u8]; 4], block_bytes: u32) -> (Vec<u8>, u32) {
    let raw_row_bytes = block_bytes * 2;
    let row_pitch = aligned_pitch(raw_row_bytes);
    let mut data = vec![0u8; (row_pitch * 2) as usize];
    for row in 0..2usize {
        for col in 0..2usize {
            let src = blocks[row * 2 + col];
            assert_eq!(src.len(), block_bytes as usize);
            let off = row * row_pitch as usize + col * block_bytes as usize;
            data[off..off + block_bytes as usize].copy_from_slice(src);
        }
    }
    (data, row_pitch)
}

fn read_px(bytes: &[u8], row_pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * row_pitch + x as usize * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn verts_to_bytes(verts: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(verts.len() * 12);
    for v in verts {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

fn quad_verts(x0: f32, y0: f32, x1: f32, y1: f32, z: f32) -> Vec<[f32; 3]> {
    vec![
        [x0, y0, z],
        [x1, y0, z],
        [x1, y1, z],
        [x0, y0, z],
        [x1, y1, z],
        [x0, y1, z],
    ]
}

fn assert_rgba_tol(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} mismatch actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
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

    assert_eq!(
        exec.recycled_slab_stats(),
        (0, 0),
        "{label}: recycled slab leak"
    );
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked byte leak"
    );
    let ring = exec.ring_retirement_stats();
    eprintln!(
        "[entry627 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires
    );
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

#[test]
fn entry627_bcn_compressed_sample_all4_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("bcn_all4") else {
        return;
    };

    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    const RT_PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const RB_BYTES: u64 = (RT_PITCH * RT_H) as u64;

    // Build 2x2 block (8x8 texel) data for BC1, BC3, BC5, and BC7.
    let (bc1_tl, bc1_exp_tl) = encode_bc1_solid(31, 0, 0);
    let (bc1_tr, bc1_exp_tr) = encode_bc1_solid(0, 63, 0);
    let (bc1_bl, bc1_exp_bl) = encode_bc1_solid(0, 0, 31);
    let (bc1_br, bc1_exp_br) = encode_bc1_solid(31, 63, 0);
    let (bc1_upload, bc1_pitch) = build_2x2_bc_upload(&[&bc1_tl, &bc1_tr, &bc1_bl, &bc1_br], 8);
    let bc1_exp = [bc1_exp_tl, bc1_exp_tr, bc1_exp_bl, bc1_exp_br];

    let (bc3_tl, bc3_exp_tl) = encode_bc3_solid(31, 0, 31, 200);
    let (bc3_tr, bc3_exp_tr) = encode_bc3_solid(0, 63, 31, 128);
    let (bc3_bl, bc3_exp_bl) = encode_bc3_solid(31, 32, 0, 64);
    let (bc3_br, bc3_exp_br) = encode_bc3_solid(16, 32, 31, 255);
    let (bc3_upload, bc3_pitch) = build_2x2_bc_upload(&[&bc3_tl, &bc3_tr, &bc3_bl, &bc3_br], 16);
    let bc3_exp = [bc3_exp_tl, bc3_exp_tr, bc3_exp_bl, bc3_exp_br];

    let (bc5_tl, bc5_exp_tl) = encode_bc5_solid(240, 16);
    let (bc5_tr, bc5_exp_tr) = encode_bc5_solid(32, 224);
    let (bc5_bl, bc5_exp_bl) = encode_bc5_solid(128, 128);
    let (bc5_br, bc5_exp_br) = encode_bc5_solid(255, 64);
    let (bc5_upload, bc5_pitch) = build_2x2_bc_upload(&[&bc5_tl, &bc5_tr, &bc5_bl, &bc5_br], 16);
    let bc5_exp = [bc5_exp_tl, bc5_exp_tr, bc5_exp_bl, bc5_exp_br];

    let (bc7_tl, bc7_exp_tl) = encode_bc7_mode6_solid(220, 40, 80, 200);
    let (bc7_tr, bc7_exp_tr) = encode_bc7_mode6_solid(40, 200, 120, 160);
    let (bc7_bl, bc7_exp_bl) = encode_bc7_mode6_solid(61, 101, 241, 121);
    let (bc7_br, bc7_exp_br) = encode_bc7_mode6_solid(255, 255, 191, 255);
    let (bc7_upload, bc7_pitch) = build_2x2_bc_upload(&[&bc7_tl, &bc7_tr, &bc7_bl, &bc7_br], 16);
    let bc7_exp = [bc7_exp_tl, bc7_exp_tr, bc7_exp_bl, bc7_exp_br];

    let vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    float2 p = (vid == 0u) ? float2(-1.0, -1.0)
             : (vid == 1u) ? float2( 3.0, -1.0)
                           : float2(-1.0,  3.0);
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}
"#;

    let ps_hlsl = r#"
Texture2D<float4> gBc1 : register(t0);
Texture2D<float4> gBc3 : register(t1);
Texture2D<float4> gBc5 : register(t2);
Texture2D<float4> gBc7 : register(t3);
SamplerState gSamp : register(s0);

struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PSIn inp) : SV_Target0 {
    float2 q = inp.uv * 2.0;
    float2 localUv = frac(q);
    if (q.y < 1.0) {
        if (q.x < 1.0) {
            return gBc1.Sample(gSamp, localUv);
        } else {
            return gBc3.Sample(gSamp, localUv);
        }
    } else {
        if (q.x < 1.0) {
            return gBc5.Sample(gSamp, localUv);
        } else {
            return gBc7.Sample(gSamp, localUv);
        }
    }
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e627_bcn_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (ps_spv, ps_binds) = compile_hlsl_opt(
        "e627_bcn_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_bc1 = find_binding(&ps_binds, 1, 0);
    let b_bc3 = find_binding(&ps_binds, 1, 1);
    let b_bc5 = find_binding(&ps_binds, 1, 2);
    let b_bc7 = find_binding(&ps_binds, 1, 3);
    let b_samp = find_binding(&ps_binds, 3, 0);

    const ID_BC1_UP: u64 = 627_101;
    const ID_BC3_UP: u64 = 627_102;
    const ID_BC5_UP: u64 = 627_103;
    const ID_BC7_UP: u64 = 627_104;
    const ID_BC1_TEX: u64 = 627_111;
    const ID_BC3_TEX: u64 = 627_112;
    const ID_BC5_TEX: u64 = 627_113;
    const ID_BC7_TEX: u64 = 627_114;
    const ID_RT: u64 = 627_120;
    const ID_RB: u64 = 627_121;
    const ID_PSO: u64 = 627_130;

    let resources = vec![
        make_buffer_spec(ID_BC1_UP, bc1_upload.len() as u64, true, false),
        make_buffer_spec(ID_BC3_UP, bc3_upload.len() as u64, true, false),
        make_buffer_spec(ID_BC5_UP, bc5_upload.len() as u64, true, false),
        make_buffer_spec(ID_BC7_UP, bc7_upload.len() as u64, true, false),
        make_tex2d_spec(ID_BC1_TEX, 8, 8, DXGI_FORMAT_BC1_UNORM, false, false),
        make_tex2d_spec(ID_BC3_TEX, 8, 8, DXGI_FORMAT_BC3_UNORM, false, false),
        make_tex2d_spec(ID_BC5_TEX, 8, 8, DXGI_FORMAT_BC5_UNORM, false, false),
        make_tex2d_spec(ID_BC7_TEX, 8, 8, DXGI_FORMAT_BC7_UNORM, false, false),
        make_tex2d_spec(ID_RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB, RB_BYTES, false, true),
    ];

    let uploads = [
        (ID_BC1_UP, bc1_upload.as_slice()),
        (ID_BC3_UP, bc3_upload.as_slice()),
        (ID_BC5_UP, bc5_upload.as_slice()),
        (ID_BC7_UP, bc7_upload.as_slice()),
    ];

    let pso = default_gfx_pso(
        ID_PSO,
        vs_spv,
        None,
        Some(ps_spv),
        ps_binds,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        Vec::new(),
        Vec::new(),
    );

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_BC1_TEX,
            before: 0,
            after: D3D12_RESOURCE_STATE_COPY_DEST,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_BC3_TEX,
            before: 0,
            after: D3D12_RESOURCE_STATE_COPY_DEST,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_BC5_TEX,
            before: 0,
            after: D3D12_RESOURCE_STATE_COPY_DEST,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_BC7_TEX,
            before: 0,
            after: D3D12_RESOURCE_STATE_COPY_DEST,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_BC1_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_BC1_UP,
            src_offset: 0,
            row_pitch: bc1_pitch,
            width: 8,
            height: 8,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_BC3_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_BC3_UP,
            src_offset: 0,
            row_pitch: bc3_pitch,
            width: 8,
            height: 8,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_BC5_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_BC5_UP,
            src_offset: 0,
            row_pitch: bc5_pitch,
            width: 8,
            height: 8,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_BC7_TEX,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_BC7_UP,
            src_offset: 0,
            row_pitch: bc7_pitch,
            width: 8,
            height: 8,
            depth: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_BC1_TEX,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_BC3_TEX,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_BC5_TEX,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_BC7_TEX,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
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
                    ID_BC1_TEX,
                    DXGI_FORMAT_BC1_UNORM,
                ),
                srv_slot(
                    b_bc3,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_BC3_TEX,
                    DXGI_FORMAT_BC3_UNORM,
                ),
                srv_slot(
                    b_bc5,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_BC5_TEX,
                    DXGI_FORMAT_BC5_UNORM,
                ),
                srv_slot(
                    b_bc7,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_BC7_TEX,
                    DXGI_FORMAT_BC7_UNORM,
                ),
                point_clamp_sampler_slot(b_samp, SHADER_STAGE_PIXEL_BIT),
            ],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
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
        .expect("execute bcn_all4");
    assert_eq!(batch.draw_calls, 1);
    let pixels = find_rb(&batch.readback_buffers, ID_RB);

    let quadrants = [
        ("BC1_UNORM", 0u32, 0u32, &bc1_exp, 2u8),
        ("BC3_UNORM", 32u32, 0u32, &bc3_exp, 2u8),
        ("BC5_UNORM", 0u32, 32u32, &bc5_exp, 2u8),
        ("BC7_UNORM", 32u32, 32u32, &bc7_exp, 2u8),
    ];
    for (name, qx, qy, expected_blocks, tol) in quadrants {
        let block_centers = [
            ("TL", qx + 8, qy + 8, expected_blocks[0]),
            ("TR", qx + 24, qy + 8, expected_blocks[1]),
            ("BL", qx + 8, qy + 24, expected_blocks[2]),
            ("BR", qx + 24, qy + 24, expected_blocks[3]),
        ];
        for (bname, sx, sy, exp) in block_centers {
            let actual = read_px(pixels, RT_PITCH as usize, sx, sy);
            assert_rgba_tol(actual, exp, tol, &format!("{name}_{bname}"));
        }
    }

    eprintln!(
        "[entry627 PASS] bcn_all4 on `{}`: BC1/BC3/BC5/BC7 2x2 compressed block grids matched expected RGBA (tol=2)",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_BC1_UP, ID_BC3_UP, ID_BC5_UP, ID_BC7_UP, ID_BC1_TEX, ID_BC3_TEX, ID_BC5_TEX,
            ID_BC7_TEX, ID_RT, ID_RB,
        ],
        "bcn_all4",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry627_readonly_dsv_and_depth_srv_simultaneous_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("readonly_dsv_srv") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const RB_BYTES: u64 = (ROW_PITCH * H) as u64;

    let vs_occ_hlsl = r#"
float4 main(float3 pos : POSITION) : SV_Position {
    return float4(pos, 1.0);
}
"#;
    let vs_pass_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VSOut main(float3 pos : POSITION) {
    VSOut o;
    o.pos = float4(pos, 1.0);
    o.uv = float2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return o;
}
"#;
    let ps_pass_hlsl = r#"
Texture2D<float> gDepth : register(t0);
SamplerState gSamp : register(s0);

struct PSIn {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(PSIn inp) : SV_Target0 {
    float d = gDepth.Sample(gSamp, inp.uv).r;
    return float4(0.0, d, 0.0, 1.0);
}
"#;

    let (vs_occ_spv, _) = compile_hlsl_opt("e627_dsv_occ_vs", vs_occ_hlsl, "main", "vs_5_0", 0);
    let (vs_pass_spv, _) = compile_hlsl_opt("e627_dsv_pass_vs", vs_pass_hlsl, "main", "vs_5_0", 0);
    let (ps_pass_spv, ps_pass_binds) = compile_hlsl_opt(
        "e627_dsv_pass_ps",
        ps_pass_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let b_depth = find_binding(&ps_pass_binds, 1, 0);
    let b_samp = find_binding(&ps_pass_binds, 3, 0);

    let pos_input = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    // Left half occluder at z = 0.25.
    let occ_bytes = verts_to_bytes(&quad_verts(-1.0, -1.0, 0.0, 1.0, 0.25));
    // Fullscreen quad at z = 0.50.
    let full_bytes = verts_to_bytes(&quad_verts(-1.0, -1.0, 1.0, 1.0, 0.50));

    const ID_DEPTH: u64 = 627_201;
    const ID_RT: u64 = 627_202;
    const ID_RB: u64 = 627_203;
    const ID_VB_OCC: u64 = 627_204;
    const ID_VB_FULL: u64 = 627_205;
    const ID_PSO_OCC: u64 = 627_210;
    const ID_PSO_PASS: u64 = 627_211;

    let resources = vec![
        make_tex2d_spec(ID_DEPTH, W, H, DXGI_FORMAT_R32_TYPELESS, true, false),
        make_tex2d_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB, RB_BYTES, false, true),
        make_buffer_spec(ID_VB_OCC, occ_bytes.len() as u64, true, false),
        make_buffer_spec(ID_VB_FULL, full_bytes.len() as u64, true, false),
    ];
    let uploads = [
        (ID_VB_OCC, occ_bytes.as_slice()),
        (ID_VB_FULL, full_bytes.as_slice()),
    ];

    let mut pso_occ = default_gfx_pso(
        ID_PSO_OCC,
        vs_occ_spv,
        None,
        None,
        Vec::new(),
        0,
        DXGI_FORMAT_D32_FLOAT,
        pos_input.clone(),
        vec![("POSITION".to_string(), 0, 0)],
    );
    pso_occ.depth_enable = true;
    pso_occ.depth_write = true;
    pso_occ.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let mut pso_pass = default_gfx_pso(
        ID_PSO_PASS,
        vs_pass_spv,
        None,
        Some(ps_pass_spv),
        ps_pass_binds,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
        pos_input,
        vec![("POSITION".to_string(), 0, 0)],
    );
    pso_pass.depth_enable = true;
    pso_pass.depth_write = false;
    pso_pass.depth_func = D3D12_COMPARISON_FUNC_LESS;

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_DEPTH,
            before: 0,
            after: D3D12_RESOURCE_STATE_DEPTH_WRITE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        // Pass 1: depth-only occluder quad on the left half (z = 0.25).
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DEPTH, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_OCC, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO_OCC,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Transition depth buffer to simultaneous read-only DSV + SRV.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_DEPTH,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_DEPTH_READ | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        // Pass 2: draw fullscreen quad at z = 0.50 with depth test LESS and depth write OFF,
        // while simultaneously sampling the same depth buffer as an R32_FLOAT SRV.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DEPTH, 0)),
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_FULL, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO_PASS,
            bindings: vec![
                srv_slot(
                    b_depth,
                    SHADER_STAGE_PIXEL_BIT,
                    ID_DEPTH,
                    DXGI_FORMAT_R32_FLOAT,
                ),
                point_clamp_sampler_slot(b_samp, SHADER_STAGE_PIXEL_BIT),
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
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
            &uploads,
            &[(ID_RB, RB_BYTES as usize)],
            &[pso_occ, pso_pass],
            &[],
            &cmds,
            None,
        )
        .expect("execute readonly_dsv_srv");
    assert_eq!(batch.draw_calls, 2);
    let pixels = find_rb(&batch.readback_buffers, ID_RB);

    let mut occluded_ok = 0u32;
    let mut passing_ok = 0u32;
    for y in [8u32, 24, 40, 56] {
        for x in [8u32, 16, 24] {
            let px = read_px(pixels, ROW_PITCH as usize, x, y);
            assert_rgba_tol(
                px,
                [255, 0, 0, 255],
                1,
                &format!("occluded ({x},{y}) should retain red sentinel"),
            );
            occluded_ok += 1;
        }
        for x in [40u32, 48, 56] {
            let px = read_px(pixels, ROW_PITCH as usize, x, y);
            assert_rgba_tol(
                px,
                [0, 255, 0, 255],
                1,
                &format!("passing ({x},{y}) should read depth=1.0 from SRV"),
            );
            passing_ok += 1;
        }
    }

    eprintln!(
        "[entry627 PASS] readonly_dsv_srv on `{}`: occluded_rejected={occluded_ok}, passing_depth_1.0={passing_ok}",
        caps.device_name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_DEPTH, ID_RT, ID_RB, ID_VB_OCC, ID_VB_FULL],
        "readonly_dsv_srv",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry627_multi_viewport_4quadrant_gs_array_index_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("multivp4") else {
        return;
    };

    if !caps.geometry_shader || !caps.multi_viewport || caps.max_viewports < 4 {
        eprintln!(
            "[entry627 skip] multivp4: gs={} multi_vp={} max_vp={}",
            caps.geometry_shader, caps.multi_viewport, caps.max_viewports
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    const RB_BYTES: u64 = (ROW_PITCH * H) as u64;

    let vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    nointerpolation uint vp_idx : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    uint tri = vid / 3u;
    uint corner = vid % 3u;
    float2 p = (corner == 0u) ? float2(-1.0, -1.0)
             : (corner == 1u) ? float2( 3.0, -1.0)
                              : float2(-1.0,  3.0);
    VSOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.vp_idx = tri;
    return o;
}
"#;

    let gs_hlsl = r#"
struct GSIn {
    float4 pos : SV_Position;
    nointerpolation uint vp_idx : TEXCOORD0;
};
struct GSOut {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
    uint vp_idx : SV_ViewportArrayIndex;
};
[maxvertexcount(3)]
void main(triangle GSIn inp[3], inout TriangleStream<GSOut> stream) {
    uint vp = inp[0].vp_idx;
    float4 colors[4] = {
        float4(1.0, 0.0, 0.0, 1.0),
        float4(0.0, 1.0, 0.0, 1.0),
        float4(0.0, 0.0, 1.0, 1.0),
        float4(1.0, 1.0, 0.0, 1.0),
    };
    GSOut o;
    for (int i = 0; i < 3; i = i + 1) {
        o.pos = inp[i].pos;
        o.col = colors[vp];
        o.vp_idx = vp;
        stream.Append(o);
    }
    stream.RestartStrip();
}
"#;

    let ps_hlsl = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
};
float4 main(PSIn inp) : SV_Target0 {
    return inp.col;
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e627_mv_vs", vs_hlsl, "main", "vs_5_0", 0);
    let (gs_spv, _) = compile_hlsl_opt("e627_mv_gs", gs_hlsl, "main", "gs_5_0", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e627_mv_ps",
        ps_hlsl,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );

    const ID_RT: u64 = 627_301;
    const ID_RB: u64 = 627_302;
    const ID_PSO: u64 = 627_310;

    let resources = vec![
        make_tex2d_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB, RB_BYTES, false, true),
    ];

    let pso = default_gfx_pso(
        ID_PSO,
        vs_spv,
        Some(gs_spv),
        Some(ps_spv),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        Vec::new(),
        Vec::new(),
    );

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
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
            [0, 0, 32, 32],
            [32, 0, 64, 32],
            [0, 32, 32, 64],
            [32, 32, 64, 64],
        ]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: ID_PSO,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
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
        .expect("execute multivp4");
    assert_eq!(batch.draw_calls, 1);
    let pixels = find_rb(&batch.readback_buffers, ID_RB);

    let expected_quads = [
        ("VP0_TL_RED", 0u32, 0u32, [255, 0, 0, 255]),
        ("VP1_TR_GREEN", 32u32, 0u32, [0, 255, 0, 255]),
        ("VP2_BL_BLUE", 0u32, 32u32, [0, 0, 255, 255]),
        ("VP3_BR_YELLOW", 32u32, 32u32, [255, 255, 0, 255]),
    ];
    for (qname, ox, oy, exp) in expected_quads {
        for dy in [4u32, 16, 28] {
            for dx in [4u32, 16, 28] {
                let px = read_px(pixels, ROW_PITCH as usize, ox + dx, oy + dy);
                assert_rgba_tol(px, exp, 0, &format!("{qname} ({},{})", ox + dx, oy + dy));
            }
        }
    }

    eprintln!(
        "[entry627 PASS] multivp4 on `{}`: 4 viewports routed via SV_ViewportArrayIndex matched exact RGBA",
        caps.device_name
    );

    cleanup_and_check_leaks(&mut exec, &[ID_RT, ID_RB], "multivp4");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
