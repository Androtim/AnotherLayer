//! Entry #694: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Block-Compressed `BC3_UNORM` + `BC7_UNORM` Texture Upload (`CopyBufferToTexture`) and
//!    Pixel-Shader Sampling: encodes deterministic `16x16` (4x4 blocks) `BC3_UNORM` (DXT5,
//!    16 B/block) and `BC7_UNORM` (Mode 6 7777 endpoints, 16 B/block) textures with 4 distinct
//!    colored quadrants (including distinct alpha values), uploads both respecting 256-byte
//!    row-pitch alignment, samples both onto a `64x64` `R8G8B8A8_UNORM` render target (left
//!    half BC3, right half BC7), and verifies exact decoded RGBA (`max_diff <= 2`) across all
//!    8 sub-regions.
//! 2. Pixel-Shader `SV_Depth` (`oDepth`) Output + `D32_FLOAT` Depth-Texture Readback: clears a
//!    `32x32` `R8G8B8A8_UNORM` color target to `[10, 20, 30, 255]` and a `32x32` `D32_FLOAT`
//!    depth target to `1.0`. Draws three overlapping quads at NDC `z = 0.5` with `LESS` depth
//!    test: first a red quad outputting `SV_Depth = 0.70`, then a green quad outputting
//!    `SV_Depth = 0.30`, and third a blue corner quad outputting `SV_Depth = 0.85` over the
//!    `0.70` red region (must be rejected by `LESS`). Reads back both color and `D32_FLOAT`
//!    depth targets, asserting exact winning colors (`max_diff = 0`) and depth floats (`0.30`,
//!    `0.70`, and `1.0` background within `1e-4`).
//! 3. GPU-Driven `ExecuteIndirect` (`DrawIndirect`) with `pCountBuffer` Count Clamp: uploads a
//!    4-command `D3D12_DRAW_ARGUMENTS` buffer drawing 4 non-overlapping colored quadrants
//!    (`Q0..Q3`) onto a `64x64` `R8G8B8A8_UNORM` target. Dispatches a compute shader to write
//!    `count = 2` into a GPU `count_buffer`, transitions to `INDIRECT_ARGUMENT`, runs
//!    `DrawIndirect(..., max_count = 4, Some(count_buffer), 0)`, and verifies only `Q0` and
//!    `Q1` are drawn (`max_diff = 0`). Updates `count = 3` via compute, re-clears, runs
//!    `DrawIndirect` again, and verifies `Q0`, `Q1`, and `Q2` are drawn while `Q3` stays
//!    untouched background (`max_diff = 0`).
//! 4. Zero-Leak Teardown: asserts `active_slabs=0`, `resident_bytes=0`, `pending_res=0`,
//!    `pending_slabs=0`, `tracked=0`, and `recycled=(0, 0)` on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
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
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0000_0000;
const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x0000_0008;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0080;
const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: u32 = 0x0000_0200;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0000_0400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x0000_0800;

struct AdapterCaps {
    name: String,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry694")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry694_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry694 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        draw_indirect_count: vk_dev.supports_draw_indirect_count(),
    };
    eprintln!(
        "[entry694] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} draw_indirect_count={}",
        caps.name, info.vendor_id, info.device_id, caps.draw_indirect_count,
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

fn merge_bindings(lists: &[&[D3d12ExecShaderBindingSpec]]) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::new();
    for list in lists {
        out.extend_from_slice(list);
    }
    out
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

fn base_gfx_pso(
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

fn encode_bc3_solid(r5: u16, g6: u16, b5: u16, a0: u8) -> ([u8; 16], [u8; 4]) {
    let c0 = pack_rgb565(r5, g6, b5);
    assert!(c0 > 0, "BC3 helper requires c0 > 0");
    assert!(a0 > 0, "BC3 helper requires a0 > 0");
    let mut block = [0u8; 16];
    // Alpha block: a0 > a1 (0), all 3-bit indices = 0 -> exact a0.
    block[0] = a0;
    block[1] = 0;
    // Color block: c0 > c1 (0), all 2-bit indices = 0 -> exact RGB565(c0).
    block[8..10].copy_from_slice(&c0.to_le_bytes());
    block[10..12].copy_from_slice(&0u16.to_le_bytes());
    let rgb = rgb565_to_u8(c0);
    (block, [rgb[0], rgb[1], rgb[2], a0])
}

fn encode_bc7_mode6_solid(r: u8, g: u8, b: u8, a: u8) -> ([u8; 16], [u8; 4]) {
    let p_bit = r & 1;
    assert_eq!(g & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    assert_eq!(b & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    assert_eq!(a & 1, p_bit, "BC7 mode 6 helper requires matching LSB");
    let mut block = [0u8; 16];
    // Mode 6 (7777 RGBA endpoints + 1 p-bit per endpoint + 4-bit indices).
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

fn build_4x4_bc_quadrants(quads: &[[u8; 16]; 4]) -> (Vec<u8>, u32) {
    const BLOCK_BYTES: u32 = 16;
    const BLOCKS_W: u32 = 4;
    const BLOCKS_H: u32 = 4;
    let raw_row_bytes = BLOCKS_W * BLOCK_BYTES;
    let row_pitch = aligned_pitch(raw_row_bytes);
    let mut data = vec![0u8; (row_pitch * BLOCKS_H) as usize];
    for by in 0..BLOCKS_H {
        for bx in 0..BLOCKS_W {
            let qy = usize::from(by >= 2);
            let qx = usize::from(bx >= 2);
            let block = &quads[qy * 2 + qx];
            let off = (by * row_pitch + bx * BLOCK_BYTES) as usize;
            data[off..off + BLOCK_BYTES as usize].copy_from_slice(block);
        }
    }
    (data, row_pitch)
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

fn sample_f32(buf: &[u8], pitch: u32, x: u32, y: u32) -> f32 {
    let off = (y * pitch + x * 4) as usize;
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn max_channel_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    let mut max_d = 0u8;
    for c in 0..4 {
        max_d = max_d.max(a[c].abs_diff(b[c]));
    }
    max_d
}

fn quad_positions(x0: f32, y0: f32, x1: f32, y1: f32, z: f32) -> [[f32; 3]; 6] {
    [
        [x0, y0, z],
        [x1, y0, z],
        [x1, y1, z],
        [x0, y0, z],
        [x1, y1, z],
        [x0, y1, z],
    ]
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
        "[entry694 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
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

// =========================================================================
// Test 1: BC3_UNORM + BC7_UNORM (16x16, 4x4 blocks) Upload & PS Sampling
// =========================================================================

#[test]
fn entry694_bc3_bc7_upload_and_sample() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("bc3_bc7") else {
        return;
    };

    let vs_hlsl = r#"
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float2 pos = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    return float4(pos, 0.0, 1.0);
}
"#;

    let ps_hlsl = r#"
Texture2D<float4> gBc3 : register(t0);
Texture2D<float4> gBc7 : register(t1);
SamplerState gSamp : register(s0);

float4 PSMain(float4 pos : SV_Position) : SV_Target {
    if (pos.x < 32.0) {
        float2 uv = float2(pos.x / 32.0, pos.y / 64.0);
        return gBc3.SampleLevel(gSamp, uv, 0.0);
    } else {
        float2 uv = float2((pos.x - 32.0) / 32.0, pos.y / 64.0);
        return gBc7.SampleLevel(gSamp, uv, 0.0);
    }
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e694_bc_vs.hlsl", vs_hlsl, "VSMain", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e694_bc_ps.hlsl",
        ps_hlsl,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let bindings = merge_bindings(&[&vs_b, &ps_b]);
    let t0_spec = find_binding(&ps_b, 1, 0);
    let t1_spec = find_binding(&ps_b, 1, 1);
    let s0_spec = find_binding(&ps_b, 3, 0);

    // 4 distinct colored quadrants with distinct non-255 alpha values.
    let (bc3_q0, bc3_c0) = encode_bc3_solid(31, 8, 4, 230);
    let (bc3_q1, bc3_c1) = encode_bc3_solid(4, 56, 8, 195);
    let (bc3_q2, bc3_c2) = encode_bc3_solid(4, 16, 31, 160);
    let (bc3_q3, bc3_c3) = encode_bc3_solid(28, 52, 6, 128);
    let (bc3_upload, bc3_pitch) = build_4x4_bc_quadrants(&[bc3_q0, bc3_q1, bc3_q2, bc3_q3]);
    let bc3_expected = [bc3_c0, bc3_c1, bc3_c2, bc3_c3];

    let (bc7_q0, bc7_c0) = encode_bc7_mode6_solid(240, 80, 40, 240);
    let (bc7_q1, bc7_c1) = encode_bc7_mode6_solid(61, 221, 101, 201);
    let (bc7_q2, bc7_c2) = encode_bc7_mode6_solid(50, 140, 250, 170);
    let (bc7_q3, bc7_c3) = encode_bc7_mode6_solid(211, 71, 191, 131);
    let (bc7_upload, bc7_pitch) = build_4x4_bc_quadrants(&[bc7_q0, bc7_q1, bc7_q2, bc7_q3]);
    let bc7_expected = [bc7_c0, bc7_c1, bc7_c2, bc7_c3];

    assert_eq!(bc3_pitch, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    assert_eq!(bc7_pitch, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);

    const TEX_W: u32 = 16;
    const TEX_H: u32 = 16;
    const RT_W: u32 = 64;
    const RT_H: u32 = 64;
    let rb_pitch = aligned_pitch(RT_W * 4);
    let rb_bytes = u64::from(rb_pitch) * u64::from(RT_H);

    const ID_BC3_UP: u64 = 694_100;
    const ID_BC7_UP: u64 = 694_101;
    const ID_BC3_TEX: u64 = 694_102;
    const ID_BC7_TEX: u64 = 694_103;
    const ID_RT: u64 = 694_104;
    const ID_RB: u64 = 694_105;
    const PSO_ID: u64 = 694_150;

    let resources = vec![
        make_buffer_spec(ID_BC3_UP, bc3_upload.len() as u64, true, false),
        make_buffer_spec(ID_BC7_UP, bc7_upload.len() as u64, true, false),
        make_tex2d_spec(
            ID_BC3_TEX,
            TEX_W,
            TEX_H,
            DXGI_FORMAT_BC3_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(
            ID_BC7_TEX,
            TEX_W,
            TEX_H,
            DXGI_FORMAT_BC7_UNORM,
            false,
            false,
        ),
        make_tex2d_spec(ID_RT, RT_W, RT_H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_RB, rb_bytes, false, true),
    ];

    let gfx_pso = base_gfx_pso(
        PSO_ID,
        vs_spv,
        ps_spv,
        bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let draw_bindings = vec![
        srv_slot(
            t0_spec.spirv_binding,
            SHADER_STAGE_PIXEL_BIT,
            ID_BC3_TEX,
            DXGI_FORMAT_BC3_UNORM,
        ),
        srv_slot(
            t1_spec.spirv_binding,
            SHADER_STAGE_PIXEL_BIT,
            ID_BC7_TEX,
            DXGI_FORMAT_BC7_UNORM,
        ),
        point_clamp_sampler_slot(s0_spec.spirv_binding, SHADER_STAGE_PIXEL_BIT),
    ];

    let cmds = vec![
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
            width: TEX_W,
            height: TEX_H,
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
            width: TEX_W,
            height: TEX_H,
            depth: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_BC3_TEX,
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
            before: D3D12_RESOURCE_STATE_COMMON,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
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
            pso_id: PSO_ID,
            bindings: draw_bindings,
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
            row_pitch: rb_pitch,
            width: RT_W,
            height: RT_H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[
                (ID_BC3_UP, bc3_upload.as_slice()),
                (ID_BC7_UP, bc7_upload.as_slice()),
            ],
            &[(ID_RB, rb_bytes as usize)],
            &[gfx_pso],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry694 bc3_bc7 execute_batch_on_queue");

    let img = find_readback(&res.readback_buffers, ID_RB);
    let mut region_counts = [0usize; 8];
    let mut bc3_max_diff = 0u8;
    let mut bc7_max_diff = 0u8;

    for y in 0..RT_H {
        for x in 0..RT_W {
            let got = sample_rgba8(img, rb_pitch, x, y);
            let is_bc7 = x >= 32;
            let lx = if is_bc7 { x - 32 } else { x };
            let qx = usize::from(lx >= 16);
            let qy = usize::from(y >= 32);
            let qi = qy * 2 + qx;
            let (exp, r_idx, fmt_name) = if is_bc7 {
                (bc7_expected[qi], 4 + qi, "BC7")
            } else {
                (bc3_expected[qi], qi, "BC3")
            };
            let diff = max_channel_diff(got, exp);
            if is_bc7 {
                bc7_max_diff = bc7_max_diff.max(diff);
            } else {
                bc3_max_diff = bc3_max_diff.max(diff);
            }
            assert!(
                diff <= 2,
                "adapter=`{}` {fmt_name} Q{qi} pixel ({x},{y}): got={got:?} expected={exp:?} diff={diff}",
                caps.name
            );
            region_counts[r_idx] += 1;
        }
    }

    assert_eq!(
        region_counts, [512; 8],
        "all 8 sub-regions must cover 512 px each"
    );
    eprintln!(
        "[entry694 PASS] bc3_bc7: adapter=`{}` bc3_max_diff={bc3_max_diff} bc7_max_diff={bc7_max_diff} regions={region_counts:?}",
        caps.name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_BC3_UP, ID_BC7_UP, ID_BC3_TEX, ID_BC7_TEX, ID_RT, ID_RB],
        "bc3_bc7",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =========================================================================
// Test 2: Pixel-Shader SV_Depth (oDepth) Output + D32_FLOAT Readback
// =========================================================================

#[test]
fn entry694_ps_svdepth_and_d32_readback() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("ps_svdepth") else {
        return;
    };

    let vs_hlsl = r#"
struct VsIn {
    float3 pos : POSITION;
};
float4 VSMain(VsIn input) : SV_Position {
    return float4(input.pos, 1.0);
}
"#;

    let ps_hlsl = r#"
cbuffer DrawParams : register(b0) {
    float4 gColor;
    float gDepth;
    float3 _pad;
};
struct PsOut {
    float4 color : SV_Target;
    float depth : SV_Depth;
};
PsOut PSMain() {
    PsOut o;
    o.color = gColor;
    o.depth = gDepth;
    return o;
}
"#;

    let (vs_spv, vs_b) = compile_hlsl_opt("e694_depth_vs.hlsl", vs_hlsl, "VSMain", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e694_depth_ps.hlsl",
        ps_hlsl,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let bindings = merge_bindings(&[&vs_b, &ps_b]);
    let cb_spec = find_binding(&ps_b, 0, 0);

    const W: u32 = 32;
    const H: u32 = 32;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    let bg_color: [u8; 4] = [10, 20, 30, 255];
    let bg_f32: [f32; 4] = bg_color.map(|c| f32::from(c) / 255.0);
    let red_color: [u8; 4] = [220, 30, 30, 255];
    let green_color: [u8; 4] = [30, 210, 40, 255];
    let blue_color: [u8; 4] = [30, 60, 230, 255];

    const DEPTH_BG: f32 = 1.0;
    const DEPTH_RED: f32 = 0.70;
    const DEPTH_GREEN: f32 = 0.30;
    const DEPTH_BLUE: f32 = 0.85;

    // Three overlapping quads all submitted at NDC z = 0.5; depth outcomes come solely from SV_Depth.
    let q_red = quad_positions(-0.75, -0.75, 0.75, 0.75, 0.5); // px x:4..28, y:4..28
    let q_green = quad_positions(-0.5, -0.5, 0.5, 0.5, 0.5); // px x:8..24, y:8..24
    let q_blue = quad_positions(0.5, 0.5, 0.75, 0.75, 0.5); // corner px x:24..28, y:4..8 (over red 0.70)

    let mut vb_data = Vec::with_capacity(18 * 12);
    for q in [&q_red, &q_green, &q_blue] {
        for v in q {
            for c in v {
                vb_data.extend_from_slice(&c.to_le_bytes());
            }
        }
    }

    // Three 256-byte-aligned constant-buffer blocks.
    let mut cb_data = vec![0u8; 256 * 3];
    let write_cb = |buf: &mut [u8], slot: usize, rgba: [u8; 4], depth: f32| {
        let base = slot * 256;
        for (i, &c) in rgba.iter().enumerate() {
            let f = f32::from(c) / 255.0;
            buf[base + i * 4..base + i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        buf[base + 16..base + 20].copy_from_slice(&depth.to_le_bytes());
    };
    write_cb(&mut cb_data, 0, red_color, DEPTH_RED);
    write_cb(&mut cb_data, 1, green_color, DEPTH_GREEN);
    write_cb(&mut cb_data, 2, blue_color, DEPTH_BLUE);

    const ID_RT: u64 = 694_200;
    const ID_DSV: u64 = 694_201;
    const ID_VB: u64 = 694_202;
    const ID_CB: u64 = 694_203;
    const ID_RB_COLOR: u64 = 694_204;
    const ID_RB_DEPTH: u64 = 694_205;
    const PSO_ID: u64 = 694_250;

    let mut pso = base_gfx_pso(
        PSO_ID,
        vs_spv,
        ps_spv,
        bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso.depth_enable = true;
    pso.depth_write = true;
    pso.depth_func = D3D12_COMPARISON_FUNC_LESS;
    pso.vs_inputs = vec![("POSITION".to_string(), 0, 0)];
    pso.input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_string(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    let resources = vec![
        make_tex2d_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(ID_DSV, W, H, DXGI_FORMAT_D32_FLOAT, true, false),
        make_buffer_spec(ID_VB, vb_data.len() as u64, true, false),
        make_buffer_spec(ID_CB, cb_data.len() as u64, true, false),
        make_buffer_spec(ID_RB_COLOR, rb_bytes, false, true),
        make_buffer_spec(ID_RB_DEPTH, rb_bytes, false, true),
    ];

    let cb_binding = |slot: u64| {
        vec![D3d12ExecBoundSlot {
            spirv_binding: cb_spec.spirv_binding,
            kind: 0,
            stages: SHADER_STAGE_PIXEL_BIT,
            payload: D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: ID_CB,
                offset: slot * 256,
                size: 256,
            },
        }]
    };

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: D3D12_RESOURCE_STATE_COMMON,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_DSV,
            before: D3D12_RESOURCE_STATE_COMMON,
            after: D3D12_RESOURCE_STATE_DEPTH_WRITE,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: DEPTH_BG,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 12)],
        },
        // Draw 1: Red quad with SV_Depth = 0.70.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: cb_binding(0),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Draw 2: Green quad with SV_Depth = 0.30 (beats 0.70 under LESS).
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: cb_binding(1),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        // Draw 3: Blue corner quad with SV_Depth = 0.85 (rejected by 0.70 under LESS).
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_ID,
            bindings: cb_binding(2),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_DSV,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_COLOR,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_DEPTH,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: ID_DSV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(ID_VB, vb_data.as_slice()), (ID_CB, cb_data.as_slice())],
            &[
                (ID_RB_COLOR, rb_bytes as usize),
                (ID_RB_DEPTH, rb_bytes as usize),
            ],
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry694 ps_svdepth execute_batch_on_queue");

    let color_rb = find_readback(&res.readback_buffers, ID_RB_COLOR);
    let depth_rb = find_readback(&res.readback_buffers, ID_RB_DEPTH);

    let mut green_px = 0usize;
    let mut red_px = 0usize;
    let mut blue_rejected_corner_px = 0usize;
    let mut bg_px = 0usize;
    let mut max_color_diff = 0u8;
    let mut max_depth_err = 0.0f32;

    for y in 0..H {
        for x in 0..W {
            let got_c = sample_rgba8(color_rb, pitch, x, y);
            let got_d = sample_f32(depth_rb, pitch, x, y);
            let in_red = (4..28).contains(&x) && (4..28).contains(&y);
            let in_green = (8..24).contains(&x) && (8..24).contains(&y);
            let in_blue_corner = (24..28).contains(&x) && (4..8).contains(&y);
            let (exp_c, exp_d, region) = if in_green {
                green_px += 1;
                (green_color, DEPTH_GREEN, "green_0.30")
            } else if in_red {
                red_px += 1;
                if in_blue_corner {
                    blue_rejected_corner_px += 1;
                }
                (red_color, DEPTH_RED, "red_0.70")
            } else {
                bg_px += 1;
                (bg_color, DEPTH_BG, "bg_1.0")
            };

            let c_diff = max_channel_diff(got_c, exp_c);
            max_color_diff = max_color_diff.max(c_diff);
            assert_eq!(
                c_diff, 0,
                "adapter=`{}` {region} color ({x},{y}): got={got_c:?} expected={exp_c:?}",
                caps.name
            );
            let d_err = (got_d - exp_d).abs();
            max_depth_err = max_depth_err.max(d_err);
            assert!(
                d_err <= 1e-4,
                "adapter=`{}` {region} depth ({x},{y}): got={got_d:.6} expected={exp_d:.6} err={d_err:.6}",
                caps.name
            );
        }
    }

    assert_eq!(green_px, 256);
    assert_eq!(red_px, 320);
    assert_eq!(blue_rejected_corner_px, 16);
    assert_eq!(bg_px, 448);

    eprintln!(
        "[entry694 PASS] ps_svdepth: adapter=`{}` green_px={green_px} red_px={red_px} blue_rejected_corner_px={blue_rejected_corner_px} bg_px={bg_px} max_color_diff={max_color_diff} max_depth_err={max_depth_err:.6}",
        caps.name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[ID_RT, ID_DSV, ID_VB, ID_CB, ID_RB_COLOR, ID_RB_DEPTH],
        "ps_svdepth",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// =========================================================================
// Test 3: GPU-Driven ExecuteIndirect (DrawIndirect) with pCountBuffer Clamp
// =========================================================================

#[test]
fn entry694_indirect_count_buffer_clamp() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("indirect_count") else {
        return;
    };
    if !caps.draw_indirect_count {
        eprintln!(
            "[entry694 skip] indirect_count: adapter `{}` lacks drawIndirectCount",
            caps.name
        );
        drop(exec);
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    let cs_hlsl = r#"
cbuffer CountParams : register(b0) {
    uint gCountValue;
    uint3 _pad;
};
RWByteAddressBuffer gCountOut : register(u0);

[numthreads(1, 1, 1)]
void CSMain() {
    gCountOut.Store(0, gCountValue);
}
"#;

    let vs_hlsl = r#"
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

    let ps_hlsl = r#"
float4 PSMain(float4 pos : SV_Position, float4 col : COLOR) : SV_Target {
    return col;
}
"#;

    let (cs_spv, cs_b) = compile_hlsl_opt("e694_cnt_cs.hlsl", cs_hlsl, "CSMain", "cs_5_0", 0);
    let (vs_spv, vs_b) = compile_hlsl_opt("e694_ind_vs.hlsl", vs_hlsl, "VSMain", "vs_5_0", 0);
    let (ps_spv, ps_b) = compile_hlsl_opt(
        "e694_ind_ps.hlsl",
        ps_hlsl,
        "PSMain",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let gfx_bindings = merge_bindings(&[&vs_b, &ps_b]);
    let cb_spec = find_binding(&cs_b, 0, 0);
    let uav_spec = find_binding(&cs_b, 4, 0);

    const W: u32 = 64;
    const H: u32 = 64;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    let bg: [u8; 4] = [15, 25, 35, 255];
    let bg_f32: [f32; 4] = bg.map(|c| f32::from(c) / 255.0);
    let q_colors: [[u8; 4]; 4] = [
        [220, 50, 50, 255],  // Q0: top-left (x:4..28, y:4..28)
        [50, 210, 60, 255],  // Q1: top-right (x:36..60, y:4..28)
        [50, 90, 230, 255],  // Q2: bottom-left (x:4..28, y:36..60)
        [235, 200, 40, 255], // Q3: bottom-right (x:36..60, y:36..60)
    ];

    // NDC coordinates corresponding to pixel bounds [4..28], [36..60] on a 64x64 viewport.
    let q_rects_ndc: [[f32; 4]; 4] = [
        [-0.875, 0.125, -0.125, 0.875],   // Q0: top-left
        [0.125, 0.125, 0.875, 0.875],     // Q1: top-right
        [-0.875, -0.875, -0.125, -0.125], // Q2: bottom-left
        [0.125, -0.875, 0.875, -0.125],   // Q3: bottom-right
    ];

    let mut vb_data = Vec::with_capacity(24 * 28);
    for (rect, col) in q_rects_ndc.iter().zip(q_colors.iter()) {
        let col_f = col.map(|c| f32::from(c) / 255.0);
        for v in quad_positions(rect[0], rect[1], rect[2], rect[3], 0.0) {
            for p in v {
                vb_data.extend_from_slice(&p.to_le_bytes());
            }
            for c in col_f {
                vb_data.extend_from_slice(&c.to_le_bytes());
            }
        }
    }

    // 4 D3D12_DRAW_ARGUMENTS commands: [vertex_count, instance_count, start_vertex, start_instance].
    let mut args_data = Vec::with_capacity(4 * 16);
    for i in 0..4u32 {
        for word in [6u32, 1u32, i * 6, 0u32] {
            args_data.extend_from_slice(&word.to_le_bytes());
        }
    }

    // Two 256-byte-aligned CB blocks: count=2 at +0, count=3 at +256.
    let mut cb_data = vec![0u8; 512];
    cb_data[0..4].copy_from_slice(&2u32.to_le_bytes());
    cb_data[256..260].copy_from_slice(&3u32.to_le_bytes());

    const ID_RT: u64 = 694_300;
    const ID_VB: u64 = 694_301;
    const ID_ARG_UP: u64 = 694_302;
    const ID_ARG_DEV: u64 = 694_303;
    const ID_COUNT_BUF: u64 = 694_304;
    const ID_CB: u64 = 694_305;
    const ID_RB_CNT2: u64 = 694_306;
    const ID_RB_CNT3: u64 = 694_307;
    const ID_RB_COUNT: u64 = 694_308;
    const GFX_PSO_ID: u64 = 694_350;
    const CS_PSO_ID: u64 = 694_351;

    let mut gfx_pso = base_gfx_pso(
        GFX_PSO_ID,
        vs_spv,
        ps_spv,
        gfx_bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    gfx_pso.vs_inputs = vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)];
    gfx_pso.input_elements = vec![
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
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: CS_PSO_ID,
        cs_spirv: cs_spv,
        bindings: cs_b,
    };

    let resources = vec![
        make_tex2d_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(ID_VB, vb_data.len() as u64, true, false),
        make_buffer_spec(ID_ARG_UP, args_data.len() as u64, true, false),
        make_buffer_spec(ID_ARG_DEV, args_data.len() as u64, false, false),
        make_buffer_spec(ID_COUNT_BUF, 16, false, false),
        make_buffer_spec(ID_CB, cb_data.len() as u64, true, false),
        make_buffer_spec(ID_RB_CNT2, rb_bytes, false, true),
        make_buffer_spec(ID_RB_CNT3, rb_bytes, false, true),
        make_buffer_spec(ID_RB_COUNT, 4, false, true),
    ];

    let cs_bindings = |cb_offset: u64| {
        vec![
            D3d12ExecBoundSlot {
                spirv_binding: cb_spec.spirv_binding,
                kind: 0,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: ID_CB,
                    offset: cb_offset,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: uav_spec.spirv_binding,
                kind: 4,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: ID_COUNT_BUF,
                    offset: 0,
                    size: 16,
                },
            },
        ]
    };

    let cmds = vec![
        // Upload 4-command indirect argument buffer to device-local memory.
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_ARG_DEV,
            dst_offset: 0,
            src_id: ID_ARG_UP,
            src_offset: 0,
            num_bytes: args_data.len() as u64,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_ARG_DEV,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        },
        // Pass 1: count = 2 via compute -> clamp max_count=4 to Q0, Q1 only.
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_COUNT_BUF,
            dst_offset: 0,
            num_bytes: 16,
            pattern: 4u32.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_COUNT_BUF,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: CS_PSO_ID,
            bindings: cs_bindings(0),
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_COUNT_BUF,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: D3D12_RESOURCE_STATE_COMMON,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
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
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 28)],
        },
        D3d12ExecCommand::DrawIndirect {
            pso_id: GFX_PSO_ID,
            bindings: Vec::new(),
            arg_buf_id: ID_ARG_DEV,
            arg_offset: 0,
            count_buf_id: Some(ID_COUNT_BUF),
            count_offset: 0,
            max_count: 4,
            stride: 16,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_CNT2,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 2: update count = 3 via compute, re-clear, draw Q0, Q1, Q2 only.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_COUNT_BUF,
            before: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: CS_PSO_ID,
            bindings: cs_bindings(256),
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_COUNT_BUF,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: D3D12_RESOURCE_STATE_COPY_SOURCE,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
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
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 28)],
        },
        D3d12ExecCommand::DrawIndirect {
            pso_id: GFX_PSO_ID,
            bindings: Vec::new(),
            arg_buf_id: ID_ARG_DEV,
            arg_offset: 0,
            count_buf_id: Some(ID_COUNT_BUF),
            count_offset: 0,
            max_count: 4,
            stride: 16,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_CNT3,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_COUNT_BUF,
            before: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_RB_COUNT,
            dst_offset: 0,
            src_id: ID_COUNT_BUF,
            src_offset: 0,
            num_bytes: 4,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[
                (ID_VB, vb_data.as_slice()),
                (ID_ARG_UP, args_data.as_slice()),
                (ID_CB, cb_data.as_slice()),
            ],
            &[
                (ID_RB_CNT2, rb_bytes as usize),
                (ID_RB_CNT3, rb_bytes as usize),
                (ID_RB_COUNT, 4),
            ],
            &[gfx_pso],
            &[cs_pso],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry694 indirect_count execute_batch_on_queue");

    let count_raw = find_readback(&res.readback_buffers, ID_RB_COUNT);
    let final_count = u32::from_le_bytes([count_raw[0], count_raw[1], count_raw[2], count_raw[3]]);
    assert_eq!(final_count, 3, "final GPU count buffer must equal 3");

    let verify_pass = |img: &[u8], expected_drawn: usize, pass_label: &str| {
        let mut q_counts = [0usize; 4];
        let mut bg_px = 0usize;
        let mut max_diff = 0u8;
        for y in 0..H {
            for x in 0..W {
                let got = sample_rgba8(img, pitch, x, y);
                let in_q0 = (4..28).contains(&x) && (4..28).contains(&y);
                let in_q1 = (36..60).contains(&x) && (4..28).contains(&y);
                let in_q2 = (4..28).contains(&x) && (36..60).contains(&y);
                let in_q3 = (36..60).contains(&x) && (36..60).contains(&y);
                let exp = if in_q0 {
                    q_counts[0] += 1;
                    if expected_drawn > 0 {
                        q_colors[0]
                    } else {
                        bg
                    }
                } else if in_q1 {
                    q_counts[1] += 1;
                    if expected_drawn > 1 {
                        q_colors[1]
                    } else {
                        bg
                    }
                } else if in_q2 {
                    q_counts[2] += 1;
                    if expected_drawn > 2 {
                        q_colors[2]
                    } else {
                        bg
                    }
                } else if in_q3 {
                    q_counts[3] += 1;
                    if expected_drawn > 3 {
                        q_colors[3]
                    } else {
                        bg
                    }
                } else {
                    bg_px += 1;
                    bg
                };
                let d = max_channel_diff(got, exp);
                max_diff = max_diff.max(d);
                assert_eq!(
                    d, 0,
                    "adapter=`{}` {pass_label} pixel ({x},{y}): got={got:?} expected={exp:?}",
                    caps.name
                );
            }
        }
        assert_eq!(q_counts, [576; 4]);
        assert_eq!(bg_px, 4096 - 4 * 576);
        (q_counts, bg_px, max_diff)
    };

    let (q2, bg2, diff2) = verify_pass(
        find_readback(&res.readback_buffers, ID_RB_CNT2),
        2,
        "count=2",
    );
    let (q3, bg3, diff3) = verify_pass(
        find_readback(&res.readback_buffers, ID_RB_CNT3),
        3,
        "count=3",
    );
    eprintln!(
        "[entry694 PASS] indirect_count: adapter=`{}` final_count={final_count} pass1=(q={q2:?},bg={bg2},diff={diff2}) pass2=(q={q3:?},bg={bg3},diff={diff3})",
        caps.name
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[
            ID_RT,
            ID_VB,
            ID_ARG_UP,
            ID_ARG_DEV,
            ID_COUNT_BUF,
            ID_CB,
            ID_RB_CNT2,
            ID_RB_CNT3,
            ID_RB_COUNT,
        ],
        "indirect_count",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
