//! Entry #651: Live dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. `CopyTextureRegion` (`CopyTextureToTextureRegion` + `CopyBufferToTexture`) sub-box transfers
//!    with non-zero `src_offset` and `dst_offset` across mip levels and `Texture2DArray` slices,
//!    including cross-mip and same-image cross-slice copies, verifying exact texel preservation
//!    both inside and outside every copied sub-box.
//! 2. `RGBA16_FLOAT` (`DXGI_FORMAT_R16G16B16A16_FLOAT`) compute `RWTexture2D<float4>`
//!    read-modify-write across two barrier-synchronized passes plus 64-bit integer buffer atomics
//!    (`InterlockedAdd64`, `InterlockedOr64`, `InterlockedMin64`, `InterlockedMax64`,
//!    `InterlockedXor64`, and `InterlockedCompareExchange64`) across 1,024 threads, verifying
//!    bit-exact IEEE-754 half-float outputs and exact 64-bit atomic totals.
//! 3. Shader and pipeline cache (`ALSC`, `ALSP`, and `ALPC`) cold compile -> atomic persist ->
//!    fresh executor reload -> warm-hit telemetry and byte-exact pixel readback parity across a
//!    combined compute + graphics workload.
//! 4. Zero teardown leaks (`active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0`) on
//!    every test.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE,
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_SOURCE,
    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_PIXEL_SHADING,
    D3D12_TEXTURE_BARRIER_FLAG_NONE,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_dxbc, compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv,
    DxbcBindingKind, DxbcSpirvBinding, HlslCompileOptions, LocalShaderCache,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_NEVER: u32 = 1;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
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
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry651")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry651_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    open_executor_at(label, &cache_dir).map(|(exec, name)| (exec, name, cache_dir))
}

fn open_executor_at(label: &str, cache_dir: &Path) -> Option<(D3d12VkExecutor, String)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry651 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    eprintln!(
        "[entry651] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} discrete={} int64={} buf_atom64={}",
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        vk_dev.supports_shader_int64(),
        vk_dev.supports_shader_buffer_int64_atomics(),
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, name))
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
        .find(|b| b.kind == kind && b.register == reg && b.space == 0)
        .unwrap_or_else(|| panic!("missing binding kind={kind} reg={reg} in {bindings:?}"))
        .spirv_binding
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
    mip_levels: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture {
            dimension: 3,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: false,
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
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, bytes)| bytes.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

/// Converts an exact finite dyadic `f32` (no rounding needed for values representable in binary16)
/// to IEEE-754 binary16 bits.
fn f32_to_f16_exact(val: f32) -> u16 {
    if val == 0.0 {
        return if val.is_sign_negative() {
            0x8000
        } else {
            0x0000
        };
    }
    let bits = val.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp32 = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant32 = bits & 0x007F_FFFF;
    let exp16 = exp32 + 15;
    assert!(
        (1..=30).contains(&exp16) && (mant32 & 0x1FFF) == 0,
        "value {val} is not an exact normal binary16"
    );
    (sign << 15) | ((exp16 as u16) << 10) | ((mant32 >> 13) as u16)
}

fn cleanup_and_check_leaks(exec: &mut D3d12VkExecutor, ids: &[u64], label: &str) {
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

    assert_eq!(
        exec.recycled_slab_stats(),
        (0, 0),
        "{label}: recycled slabs leaked"
    );
    assert_eq!(
        exec.tracked_allocated_bytes(),
        0,
        "{label}: tracked bytes leaked"
    );
    let ring = exec.ring_retirement_stats();
    assert_eq!(ring.active_slab_count, 0, "{label}: active_slabs leaked");
    assert_eq!(
        ring.resident_slab_bytes, 0,
        "{label}: resident_bytes leaked"
    );
    assert_eq!(ring.pending_res_destroys, 0, "{label}: pending_res leaked");
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending_slabs leaked"
    );
    eprintln!(
        "[entry651 leaks] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires
    );
}

// ============================================================================
// Test 1: CopyTextureRegion sub-box + mip levels + Texture2DArray slices
// ============================================================================

#[test]
fn test_entry651_copy_texture_region_subbox_mip_and_array_slices() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("subbox_mip_array") else {
        return;
    };

    const BASE_W: u32 = 16;
    const BASE_H: u32 = 16;
    const MIPS: u32 = 3; // 16x16, 8x8, 4x4
    const SLICES: u32 = 4;

    const SRC_TEX: u64 = 651_101;
    const DST_TEX: u64 = 651_102;
    const UP_SRC: u64 = 651_103;
    const UP_DST: u64 = 651_104;
    const UP_SUBBOX: u64 = 651_105;
    const RB_DST: u64 = 651_106;

    let src_texel = |slice: u32, mip: u32, x: u32, y: u32| -> [u8; 4] {
        [
            (x * 13 + slice * 7 + mip * 3 + 1) as u8,
            (y * 15 + mip * 19 + slice * 5 + 3) as u8,
            (slice * 41 + mip * 17 + 9) as u8,
            (0x80 | ((slice << 2) | mip)) as u8,
        ]
    };
    let dst_texel = |slice: u32, mip: u32, x: u32, y: u32| -> [u8; 4] {
        [
            (255 - x * 11 - slice * 9) as u8,
            (255 - y * 13 - mip * 17) as u8,
            (0x50 + slice * 29 + mip * 11) as u8,
            (0xC0 | ((slice << 2) | mip)) as u8,
        ]
    };
    let subbox_upload_texel = |x: u32, y: u32| -> [u8; 4] {
        [
            (0x11 + x * 37) as u8,
            (0x22 + y * 53) as u8,
            (0x99 + x * 7 + y * 13) as u8,
            0xF5,
        ]
    };

    // Build packed upload/readback buffers for all (slice, mip) subresources (256-byte row pitch).
    let mut subres_offsets = [[0u64; MIPS as usize]; SLICES as usize];
    let mut subres_pitches = [0u32; MIPS as usize];
    let mut subres_dims = [(0u32, 0u32); MIPS as usize];
    let mut cursor = 0u64;
    for mip in 0..MIPS {
        let w = (BASE_W >> mip).max(1);
        let h = (BASE_H >> mip).max(1);
        subres_dims[mip as usize] = (w, h);
        subres_pitches[mip as usize] = aligned_pitch(w * 4);
    }
    for slice in 0..SLICES {
        for mip in 0..MIPS {
            let (_, h) = subres_dims[mip as usize];
            let pitch = subres_pitches[mip as usize];
            subres_offsets[slice as usize][mip as usize] = cursor;
            cursor += u64::from(pitch) * u64::from(h);
        }
    }
    let full_buf_bytes = cursor;

    let mut src_upload = vec![0u8; full_buf_bytes as usize];
    let mut dst_upload = vec![0u8; full_buf_bytes as usize];
    let mut exp_src = vec![vec![vec![[0u8; 4]; 0]; MIPS as usize]; SLICES as usize];
    let mut exp_dst = vec![vec![vec![[0u8; 4]; 0]; MIPS as usize]; SLICES as usize];

    for slice in 0..SLICES {
        for mip in 0..MIPS {
            let (w, h) = subres_dims[mip as usize];
            let pitch = subres_pitches[mip as usize] as usize;
            let base = subres_offsets[slice as usize][mip as usize] as usize;
            exp_src[slice as usize][mip as usize] = vec![[0u8; 4]; (w * h) as usize];
            exp_dst[slice as usize][mip as usize] = vec![[0u8; 4]; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let s = src_texel(slice, mip, x, y);
                    let d = dst_texel(slice, mip, x, y);
                    exp_src[slice as usize][mip as usize][(y * w + x) as usize] = s;
                    exp_dst[slice as usize][mip as usize][(y * w + x) as usize] = d;
                    let off = base + y as usize * pitch + x as usize * 4;
                    src_upload[off..off + 4].copy_from_slice(&s);
                    dst_upload[off..off + 4].copy_from_slice(&d);
                }
            }
        }
    }

    // Sub-box direct buffer->texture upload payload: 3x2 into dst(slice=1, mip=1, dst_x=2, dst_y=3).
    const BUF_UP_W: u32 = 3;
    const BUF_UP_H: u32 = 2;
    let buf_up_pitch = aligned_pitch(BUF_UP_W * 4);
    let mut subbox_upload = vec![0u8; (buf_up_pitch * BUF_UP_H) as usize];
    for y in 0..BUF_UP_H {
        for x in 0..BUF_UP_W {
            let px = subbox_upload_texel(x, y);
            let off = y as usize * buf_up_pitch as usize + x as usize * 4;
            subbox_upload[off..off + 4].copy_from_slice(&px);
        }
    }

    let mut cmds = Vec::new();
    // Upload all 12 subresources of SRC_TEX and DST_TEX.
    for slice in 0..SLICES {
        for mip in 0..MIPS {
            let (w, h) = subres_dims[mip as usize];
            let pitch = subres_pitches[mip as usize];
            let src_offset = subres_offsets[slice as usize][mip as usize];
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: SRC_TEX,
                dst_mip: mip,
                dst_array_slice: slice,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: UP_SRC,
                src_offset,
                row_pitch: pitch,
                width: w,
                height: h,
                depth: 1,
            });
            cmds.push(D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: DST_TEX,
                dst_mip: mip,
                dst_array_slice: slice,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: UP_DST,
                src_offset,
                row_pitch: pitch,
                width: w,
                height: h,
                depth: 1,
            });
        }
    }

    // Track expected CPU mirror of every sub-box copy.
    let mut apply_copy = |dst_is_src: bool,
                          dst_slice: u32,
                          dst_mip: u32,
                          dst_off: [u32; 3],
                          src_slice: u32,
                          src_mip: u32,
                          src_off: [u32; 3],
                          ext: [u32; 3]| {
        cmds.push(D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: DST_TEX,
            dst_mip,
            dst_array_slice: dst_slice,
            dst_offset: dst_off,
            src_id: if dst_is_src { DST_TEX } else { SRC_TEX },
            src_mip,
            src_array_slice: src_slice,
            src_offset: src_off,
            extent: ext,
        });
        let (sw, _) = subres_dims[src_mip as usize];
        let (dw, _) = subres_dims[dst_mip as usize];
        let mut snap = Vec::with_capacity((ext[0] * ext[1]) as usize);
        for dy in 0..ext[1] {
            for dx in 0..ext[0] {
                let sx = src_off[0] + dx;
                let sy = src_off[1] + dy;
                let px = if dst_is_src {
                    exp_dst[src_slice as usize][src_mip as usize][(sy * sw + sx) as usize]
                } else {
                    exp_src[src_slice as usize][src_mip as usize][(sy * sw + sx) as usize]
                };
                snap.push(px);
            }
        }
        for dy in 0..ext[1] {
            for dx in 0..ext[0] {
                let tx = dst_off[0] + dx;
                let ty = dst_off[1] + dy;
                exp_dst[dst_slice as usize][dst_mip as usize][(ty * dw + tx) as usize] =
                    snap[(dy * ext[0] + dx) as usize];
            }
        }
    };

    // 1. Cross-image, cross-slice, mip=0 non-zero sub-box.
    apply_copy(false, 2, 0, [5, 4, 0], 1, 0, [3, 2, 0], [6, 5, 1]);
    // 2. Cross-image, cross-slice, mip=1 non-zero sub-box.
    apply_copy(false, 0, 1, [3, 1, 0], 3, 1, [1, 2, 0], [4, 3, 1]);
    // 3. Cross-image, cross-slice, mip=2 non-zero sub-box.
    apply_copy(false, 3, 2, [2, 1, 0], 0, 2, [1, 1, 0], [2, 2, 1]);
    // 4. Cross-image, cross-mip (mip=1 -> mip=0) non-zero sub-box on slice=2.
    apply_copy(false, 2, 0, [10, 9, 0], 2, 1, [2, 1, 0], [4, 3, 1]);
    // 5. Same-image, cross-slice (slice=1 -> slice=3), mip=0 non-zero sub-box (GENERAL layout).
    apply_copy(true, 3, 0, [7, 6, 0], 1, 0, [2, 3, 0], [5, 4, 1]);
    // 6. Same-image, cross-mip (mip=1 -> mip=0), slice=0 non-zero sub-box (reads copy #2 output!).
    apply_copy(true, 0, 0, [1, 11, 0], 0, 1, [3, 1, 0], [3, 3, 1]);

    // 7. Direct CopyBufferToTexture non-zero offset sub-box into dst(slice=1, mip=1, dst_x=2, dst_y=3).
    cmds.push(D3d12ExecCommand::CopyBufferToTexture {
        dst_tex_id: DST_TEX,
        dst_mip: 1,
        dst_array_slice: 1,
        dst_x: 2,
        dst_y: 3,
        dst_z: 0,
        src_buf_id: UP_SUBBOX,
        src_offset: 0,
        row_pitch: buf_up_pitch,
        width: BUF_UP_W,
        height: BUF_UP_H,
        depth: 1,
    });
    {
        let (dw, _) = subres_dims[1];
        for y in 0..BUF_UP_H {
            for x in 0..BUF_UP_W {
                exp_dst[1][1][((3 + y) * dw + (2 + x)) as usize] = subbox_upload_texel(x, y);
            }
        }
    }

    // Read back all 12 subresources of DST_TEX.
    for slice in 0..SLICES {
        for mip in 0..MIPS {
            let (w, h) = subres_dims[mip as usize];
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_DST,
                dst_offset: subres_offsets[slice as usize][mip as usize],
                row_pitch: subres_pitches[mip as usize],
                width: w,
                height: h,
                src_tex_id: DST_TEX,
                src_mip: mip,
                src_array_slice: slice,
            });
        }
    }

    let resources = [
        make_tex2d_array_spec(
            SRC_TEX,
            BASE_W,
            BASE_H,
            SLICES,
            MIPS,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_tex2d_array_spec(
            DST_TEX,
            BASE_W,
            BASE_H,
            SLICES,
            MIPS,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_buffer_spec(UP_SRC, full_buf_bytes, true, false),
        make_buffer_spec(UP_DST, full_buf_bytes, true, false),
        make_buffer_spec(UP_SUBBOX, (buf_up_pitch * BUF_UP_H) as u64, true, false),
        make_buffer_spec(RB_DST, full_buf_bytes, false, true),
    ];

    let rb = exec
        .execute_batch(
            &resources,
            &[
                (UP_SRC, src_upload.as_slice()),
                (UP_DST, dst_upload.as_slice()),
                (UP_SUBBOX, subbox_upload.as_slice()),
            ],
            &[(RB_DST, full_buf_bytes as usize)],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch subbox mip/array copies");

    let got_buf = find_rb(&rb.readback_buffers, RB_DST);
    let mut modified_texels = 0usize;
    let mut preserved_texels = 0usize;
    for slice in 0..SLICES {
        for mip in 0..MIPS {
            let (w, h) = subres_dims[mip as usize];
            let pitch = subres_pitches[mip as usize] as usize;
            let base = subres_offsets[slice as usize][mip as usize] as usize;
            for y in 0..h {
                for x in 0..w {
                    let off = base + y as usize * pitch + x as usize * 4;
                    let got = [
                        got_buf[off],
                        got_buf[off + 1],
                        got_buf[off + 2],
                        got_buf[off + 3],
                    ];
                    let exp = exp_dst[slice as usize][mip as usize][(y * w + x) as usize];
                    assert_eq!(
                        got, exp,
                        "subbox mismatch at slice={slice} mip={mip} ({x},{y}): got={got:?} exp={exp:?}"
                    );
                    if exp == dst_texel(slice, mip, x, y) {
                        preserved_texels += 1;
                    } else {
                        modified_texels += 1;
                    }
                }
            }
        }
    }
    assert!(
        modified_texels > 0 && preserved_texels > 0,
        "expected both modified ({modified_texels}) and preserved ({preserved_texels}) texels"
    );
    eprintln!(
        "[entry651 PASS] subbox_mip_array on `{adapter_name}`: 12/12 subresources verified (modified={modified_texels}, preserved={preserved_texels})"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[SRC_TEX, DST_TEX, UP_SRC, UP_DST, UP_SUBBOX, RB_DST],
        "subbox_mip_array",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 2: RGBA16_FLOAT compute UAV RMW + 64-bit buffer atomics (1,024 threads)
// ============================================================================

#[test]
fn test_entry651_fp16_uav_rmw_and_atomic64_counters() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir)) = open_executor("fp16_uav_atomic64") else {
        return;
    };

    const W: u32 = 32;
    const H: u32 = 32;
    const THREADS: u64 = (W * H) as u64; // 1,024 threads
    let tex_pitch = aligned_pitch(W * 8); // RGBA16F = 8 bytes/texel
    let tex_buf_bytes = u64::from(tex_pitch) * u64::from(H);
    const ATOM_BYTES: u64 = 64; // 8 x u64

    const CS_PASS1_HLSL: &str = r#"
RWTexture2D<float4> gTex : register(u0);
RWByteAddressBuffer gAtom : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint2 p = dtid.xy;
    uint tid = p.y * 32u + p.x;

    float4 v = gTex[p];
    float4 out_v = float4(v.r + 1.5, v.g * 2.0 - 0.5, -v.b + 4.0, v.a + 0.25);
    gTex[p] = out_v;

    uint64_t oAdd = 0ull, oOr = 0ull, oMax = 0ull, oCe = 0ull, oWin = 0ull, oTmp = 0ull, oXor = 0ull;
    int64_t oMin = 0ll;
    gAtom.InterlockedAdd64(0u, uint64_t(tid + 1u) + 0x0000000100000000ull, oAdd);
    gAtom.InterlockedOr64(8u, 1ull << (tid & 63u), oOr);
    gAtom.InterlockedMin64(16u, int64_t(-1000000000000ll) - int64_t(tid), oMin);
    gAtom.InterlockedMax64(24u, 0xABCD000000000000ull + uint64_t(tid * 17u), oMax);
    gAtom.InterlockedCompareExchange64(
        32u,
        0xDEAD000000000000ull,
        0xBEEF000000000000ull + uint64_t(tid),
        oCe
    );
    if (oCe == 0xDEAD000000000000ull) {
        gAtom.InterlockedExchange64(40u, uint64_t(tid), oTmp);
        gAtom.InterlockedAdd64(48u, 1ull, oWin);
    }
    gAtom.InterlockedXor64(56u, uint64_t(tid) * 0x0000000100000001ull, oXor);
}
"#;

    const CS_PASS2_HLSL: &str = r#"
RWTexture2D<float4> gTex : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint2 p = dtid.xy;
    float4 v = gTex[p];
    gTex[p] = float4(v.r * 2.0, v.g + 0.5, v.b - 1.25, v.a * 4.0);
}
"#;

    let (cs1_spv, cs1_bindings) =
        compile_hlsl_opt("e651_fp16_a64_p1", CS_PASS1_HLSL, "main", "cs_6_6", 0);
    let (cs2_spv, cs2_bindings) =
        compile_hlsl_opt("e651_fp16_a64_p2", CS_PASS2_HLSL, "main", "cs_6_6", 0);

    let cs1_tex_slot = find_binding(&cs1_bindings, 10, 0);
    let cs1_atom_slot = find_binding(&cs1_bindings, 4, 1);
    let cs2_tex_slot = find_binding(&cs2_bindings, 10, 0);

    let cs1_pso = D3d12ExecComputePsoSpec {
        id: 651_201,
        cs_spirv: cs1_spv,
        bindings: cs1_bindings,
    };
    let cs2_pso = D3d12ExecComputePsoSpec {
        id: 651_202,
        cs_spirv: cs2_spv,
        bindings: cs2_bindings,
    };

    const TEX_ID: u64 = 651_210;
    const UP_TEX: u64 = 651_211;
    const ATOM_ID: u64 = 651_212;
    const RB_TEX: u64 = 651_213;

    // Seed exact dyadic IEEE-754 half-float values.
    let mut tex_upload = vec![0u8; tex_buf_bytes as usize];
    let mut exp_half = vec![[0u16; 4]; (W * H) as usize];
    for y in 0..H {
        for x in 0..W {
            let tid = y * W + x;
            let r0 = (x as i32 - 16) as f32 * 0.25;
            let g0 = y as f32 * 0.5 - 4.0;
            let b0 = (tid & 31) as f32 * 0.125 - 2.0;
            let a0 = if (x + y) % 2 == 0 { 1.0f32 } else { -0.5f32 };

            let off = y as usize * tex_pitch as usize + x as usize * 8;
            let h0 = [
                f32_to_f16_exact(r0),
                f32_to_f16_exact(g0),
                f32_to_f16_exact(b0),
                f32_to_f16_exact(a0),
            ];
            for (c, &hv) in h0.iter().enumerate() {
                tex_upload[off + c * 2..off + c * 2 + 2].copy_from_slice(&hv.to_le_bytes());
            }

            // Pass 1 then Pass 2 exact dyadic reference.
            let r1 = r0 + 1.5;
            let g1 = g0 * 2.0 - 0.5;
            let b1 = -b0 + 4.0;
            let a1 = a0 + 0.25;
            exp_half[tid as usize] = [
                f32_to_f16_exact(r1 * 2.0),
                f32_to_f16_exact(g1 + 0.5),
                f32_to_f16_exact(b1 - 1.25),
                f32_to_f16_exact(a1 * 4.0),
            ];
        }
    }

    // Seed 8 x u64 atomic slots.
    const CE_SENTINEL: u64 = 0xDEAD_0000_0000_0000;
    const CE_NEW_BASE: u64 = 0xBEEF_0000_0000_0000;
    let atom_seed_words: [u64; 8] = [
        0,
        0,
        i64::MAX as u64,
        0,
        CE_SENTINEL,
        u64::MAX,
        0,
        0x1234_5678_9ABC_DEF0,
    ];
    let mut atom_seed = Vec::with_capacity(ATOM_BYTES as usize);
    for w in atom_seed_words {
        atom_seed.extend_from_slice(&w.to_le_bytes());
    }

    let resources = [
        make_tex2d_spec(TEX_ID, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, false),
        make_buffer_spec(UP_TEX, tex_buf_bytes, true, false),
        make_buffer_spec(ATOM_ID, ATOM_BYTES, true, true),
        make_buffer_spec(RB_TEX, tex_buf_bytes, false, true),
    ];

    let cmds = [
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: TEX_ID,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: UP_TEX,
            src_offset: 0,
            row_pitch: tex_pitch,
            width: W,
            height: H,
            depth: 1,
        },
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
            D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_COPY.0,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                access_before: D3D12_BARRIER_ACCESS_COPY_DEST.0,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                layout_before: D3D12_BARRIER_LAYOUT_COPY_DEST.0,
                layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                resource_id: TEX_ID,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE.0,
            },
        )]),
        D3d12ExecCommand::Dispatch {
            pso_id: cs1_pso.id,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: cs1_tex_slot,
                    kind: 10,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageImage {
                        resource_id: TEX_ID,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: cs1_atom_slot,
                    kind: 4,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ATOM_ID,
                        offset: 0,
                        size: ATOM_BYTES,
                    },
                },
            ],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        // UAV -> UAV barrier before Pass 2 reads back Pass 1's half-float output.
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
            D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                resource_id: TEX_ID,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE.0,
            },
        )]),
        D3d12ExecCommand::Dispatch {
            pso_id: cs2_pso.id,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: cs2_tex_slot,
                kind: 10,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: TEX_ID,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                },
            }],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
            D3d12ExecEnhancedTextureBarrier {
                sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                sync_after: D3D12_BARRIER_SYNC_COPY.0,
                access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
                layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
                resource_id: TEX_ID,
                subresources: [0, 1, 0, 1, 0, 1],
                flags: D3D12_TEXTURE_BARRIER_FLAG_NONE.0,
            },
        )]),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_TEX,
            dst_offset: 0,
            row_pitch: tex_pitch,
            width: W,
            height: H,
            src_tex_id: TEX_ID,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rb = exec
        .execute_batch(
            &resources,
            &[
                (UP_TEX, tex_upload.as_slice()),
                (ATOM_ID, atom_seed.as_slice()),
            ],
            &[
                (RB_TEX, tex_buf_bytes as usize),
                (ATOM_ID, ATOM_BYTES as usize),
            ],
            &[],
            &[cs1_pso, cs2_pso],
            &cmds,
            None,
        )
        .expect("execute_batch fp16 uav rmw + atomic64");

    // Verify all 1,024 RGBA16F texels bit-for-bit.
    let rb_tex = find_rb(&rb.readback_buffers, RB_TEX);
    for y in 0..H {
        for x in 0..W {
            let tid = (y * W + x) as usize;
            let off = y as usize * tex_pitch as usize + x as usize * 8;
            let got = [
                u16::from_le_bytes([rb_tex[off], rb_tex[off + 1]]),
                u16::from_le_bytes([rb_tex[off + 2], rb_tex[off + 3]]),
                u16::from_le_bytes([rb_tex[off + 4], rb_tex[off + 5]]),
                u16::from_le_bytes([rb_tex[off + 6], rb_tex[off + 7]]),
            ];
            let exp = exp_half[tid];
            assert_eq!(
                got, exp,
                "RGBA16F RMW mismatch at ({x},{y}): got={got:#06x?} exp={exp:#06x?}"
            );
        }
    }

    // Verify all 8 x u64 atomic results.
    let rb_atom = find_rb(&rb.readback_buffers, ATOM_ID);
    let got_add = read_u64(rb_atom, 0);
    let got_or = read_u64(rb_atom, 8);
    let got_min = read_u64(rb_atom, 16) as i64;
    let got_max = read_u64(rb_atom, 24);
    let got_ce = read_u64(rb_atom, 32);
    let got_winner = read_u64(rb_atom, 40);
    let got_win_cnt = read_u64(rb_atom, 48);
    let got_xor = read_u64(rb_atom, 56);

    let exp_add = (THREADS * (THREADS + 1) / 2) + (THREADS << 32);
    let exp_or = u64::MAX;
    let exp_min = -1_000_000_000_000i64 - (THREADS as i64 - 1);
    let exp_max = 0xABCD_0000_0000_0000u64 + (THREADS - 1) * 17;
    let mut exp_xor = atom_seed_words[7];
    for t in 0..THREADS {
        exp_xor ^= t * 0x0000_0001_0000_0001u64;
    }

    assert_eq!(got_add, exp_add, "InterlockedAdd64 mismatch");
    assert_eq!(got_or, exp_or, "InterlockedOr64 mismatch");
    assert_eq!(got_min, exp_min, "InterlockedMin64 mismatch");
    assert_eq!(got_max, exp_max, "InterlockedMax64 mismatch");
    assert_eq!(
        got_win_cnt, 1,
        "InterlockedCompareExchange64 must have exactly 1 winner"
    );
    assert!(
        got_winner < THREADS,
        "winning tid out of range: {got_winner}"
    );
    assert_eq!(
        got_ce,
        CE_NEW_BASE + got_winner,
        "InterlockedCompareExchange64 final value must match winner tid"
    );
    assert_eq!(got_xor, exp_xor, "InterlockedXor64 mismatch");

    eprintln!(
        "[entry651 PASS] fp16_uav_atomic64 on `{adapter_name}`: 1024/1024 RGBA16F exact, add64=0x{got_add:016x} ce_winner={got_winner}"
    );

    cleanup_and_check_leaks(
        &mut exec,
        &[TEX_ID, UP_TEX, ATOM_ID, RB_TEX],
        "fp16_uav_atomic64",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

// ============================================================================
// Test 3: ALSC / ALSP / ALPC cold compile -> persist -> reload warm-hit parity
// ============================================================================

#[test]
fn test_entry651_cache_cold_persist_reload_warm_parity() {
    let _guard = gpu_test_lock();
    let root_dir = temp_cache_dir("cache_reload");
    let alsc_dir = root_dir.join("alsc");
    let exec_dir = root_dir.join("exec");

    const CS_HLSL: &str = r#"
RWTexture2D<float4> gOut : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint2 p = dtid.xy;
    float r = float((p.x * 8u) & 255u) / 255.0;
    float g = float((p.y * 8u) & 255u) / 255.0;
    float b = float(((p.x ^ p.y) * 8u) & 255u) / 255.0;
    gOut[p] = float4(r, g, b, 1.0);
}
"#;

    const VS_HLSL: &str = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
"#;

    const PS_HLSL: &str = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);
float4 main(float4 pos : SV_Position) : SV_Target0 {
    float2 uv = pos.xy / 32.0;
    float4 c = gTex.SampleLevel(gSamp, uv, 0.0);
    float checker = (((uint)pos.x / 4u + (uint)pos.y / 4u) & 1u) != 0u ? 1.0 : 0.5;
    return float4(c.rgb * checker, 1.0);
}
"#;

    let cs_dxbc = compile_hlsl_to_dxbc(
        CS_HLSL,
        &HlslCompileOptions {
            source_name: "e651_cache_cs",
            entry_point: "main",
            target: "cs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile cs_5_0 DXBC");
    let vs_dxbc = compile_hlsl_to_dxbc(
        VS_HLSL,
        &HlslCompileOptions {
            source_name: "e651_cache_vs",
            entry_point: "main",
            target: "vs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile vs_5_0 DXBC");
    let ps_dxbc = compile_hlsl_to_dxbc(
        PS_HLSL,
        &HlslCompileOptions {
            source_name: "e651_cache_ps",
            entry_point: "main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile ps_5_0 DXBC");

    const W: u32 = 32;
    const H: u32 = 32;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    const UAV_TEX: u64 = 651_310;
    const RT_TEX: u64 = 651_311;
    const RB_UAV: u64 = 651_312;
    const RB_RT: u64 = 651_313;

    struct CacheRunOutput {
        cs_spv: Vec<u32>,
        vs_spv: Vec<u32>,
        ps_spv: Vec<u32>,
        uav_bytes: Vec<u8>,
        rt_bytes: Vec<u8>,
    }

    let run_workload =
        |exec: &mut D3d12VkExecutor, alsc: &LocalShaderCache, tag: &str| -> CacheRunOutput {
            // 1. Compile through ALSC (LocalShaderCache).
            let (_, cs_alsc) = exec
                .compile_shader_bytecode_to_spirv(&cs_dxbc, "e651_cs", Some(alsc), None)
                .expect("compile CS via ALSC");
            let (_, vs_alsc) = exec
                .compile_shader_bytecode_to_spirv(&vs_dxbc, "e651_vs", Some(alsc), None)
                .expect("compile VS via ALSC");
            let (_, ps_alsc) = exec
                .compile_shader_bytecode_to_spirv(&ps_dxbc, "e651_ps", Some(alsc), None)
                .expect("compile PS via ALSC");

            // 2. Compile through ExecDiskCache ALSP (.alspv).
            let (_, cs_alsp) = exec
                .compile_shader_bytecode_to_spirv(&cs_dxbc, "e651_cs", None, None)
                .expect("compile CS via ALSP");
            let (_, vs_alsp) = exec
                .compile_shader_bytecode_to_spirv(&vs_dxbc, "e651_vs", None, None)
                .expect("compile VS via ALSP");
            let (_, ps_alsp) = exec
                .compile_shader_bytecode_to_spirv(&ps_dxbc, "e651_ps", None, None)
                .expect("compile PS via ALSP");

            assert_eq!(
                cs_alsc.spirv.words, cs_alsp.spirv.words,
                "{tag}: CS ALSC vs ALSP mismatch"
            );
            assert_eq!(
                vs_alsc.spirv.words, vs_alsp.spirv.words,
                "{tag}: VS ALSC vs ALSP mismatch"
            );
            assert_eq!(
                ps_alsc.spirv.words, ps_alsp.spirv.words,
                "{tag}: PS ALSC vs ALSP mismatch"
            );

            let cs_bindings = convert_bindings(&cs_alsp.bindings, 0);
            let vs_bindings = convert_bindings(&vs_alsp.bindings, 0);
            let ps_bindings = convert_bindings(&ps_alsp.bindings, PS_SPIRV_BINDING_OFFSET);
            let mut ps_words = ps_alsp.spirv.words.clone();
            shift_spirv_bindings(&mut ps_words, PS_SPIRV_BINDING_OFFSET);

            let cs_uav_slot = find_binding(&cs_bindings, 10, 0);
            let ps_srv_slot = find_binding(&ps_bindings, 1, 0);
            let ps_smp_slot = find_binding(&ps_bindings, 3, 0);

            let cs_pso = D3d12ExecComputePsoSpec {
                id: 651_301,
                cs_spirv: cs_alsp.spirv.words.clone(),
                bindings: cs_bindings,
            };
            let gfx_pso = make_gfx_pso(
                651_302,
                vs_alsp.spirv.words.clone(),
                ps_words,
                merge_bindings(&[&vs_bindings, &ps_bindings]),
                DXGI_FORMAT_R8G8B8A8_UNORM,
            );

            let resources = [
                make_tex2d_spec(UAV_TEX, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, false),
                make_tex2d_spec(RT_TEX, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, true),
                make_buffer_spec(RB_UAV, rb_bytes, false, true),
                make_buffer_spec(RB_RT, rb_bytes, false, true),
            ];

            let cmds = [
                D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
                    D3d12ExecEnhancedTextureBarrier {
                        sync_before: D3D12_BARRIER_SYNC_COPY.0,
                        sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                        access_before: 0,
                        access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                        layout_before: D3D12_BARRIER_LAYOUT_COMMON.0,
                        layout_after: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                        resource_id: UAV_TEX,
                        subresources: [0, 1, 0, 1, 0, 1],
                        flags: D3D12_TEXTURE_BARRIER_FLAG_NONE.0,
                    },
                )]),
                D3d12ExecCommand::Dispatch {
                    pso_id: cs_pso.id,
                    bindings: vec![D3d12ExecBoundSlot {
                        spirv_binding: cs_uav_slot,
                        kind: 10,
                        stages: SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageImage {
                            resource_id: UAV_TEX,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                        },
                    }],
                    x: W / 8,
                    y: H / 8,
                    z: 1,
                },
                D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
                    D3d12ExecEnhancedTextureBarrier {
                        sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0,
                        sync_after: D3D12_BARRIER_SYNC_PIXEL_SHADING.0,
                        access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
                        access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
                        layout_before: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0,
                        layout_after: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0,
                        resource_id: UAV_TEX,
                        subresources: [0, 1, 0, 1, 0, 1],
                        flags: D3D12_TEXTURE_BARRIER_FLAG_NONE.0,
                    },
                )]),
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: RB_UAV,
                    dst_offset: 0,
                    row_pitch: pitch,
                    width: W,
                    height: H,
                    src_tex_id: UAV_TEX,
                    src_mip: 0,
                    src_array_slice: 0,
                },
                D3d12ExecCommand::ClearRtv {
                    resource_id: RT_TEX,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(RT_TEX, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
                D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: gfx_pso.id,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: ps_srv_slot,
                            kind: 1,
                            stages: SHADER_STAGE_PIXEL_BIT,
                            payload: D3d12ExecResolvedBinding::TextureSrv {
                                resource_id: UAV_TEX,
                                most_detailed_mip: 0,
                                mip_levels: 1,
                                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                                shader_4_component_mapping:
                                    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                first_array_slice: 0,
                                array_size: 1,
                            },
                        },
                        D3d12ExecBoundSlot {
                            spirv_binding: ps_smp_slot,
                            kind: 3,
                            stages: SHADER_STAGE_PIXEL_BIT,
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
                                max_lod: 1000.0,
                            },
                        },
                    ],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::ResourceBarrier {
                    resource_id: RT_TEX,
                    before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                    after: D3D12_RESOURCE_STATE_COPY_SOURCE,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: RB_RT,
                    dst_offset: 0,
                    row_pitch: pitch,
                    width: W,
                    height: H,
                    src_tex_id: RT_TEX,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ];

            let rb = exec
                .execute_batch(
                    &resources,
                    &[],
                    &[(RB_UAV, rb_bytes as usize), (RB_RT, rb_bytes as usize)],
                    &[gfx_pso],
                    &[cs_pso],
                    &cmds,
                    None,
                )
                .unwrap_or_else(|e| panic!("{tag}: execute_batch failed: {e:?}"));

            let uav_bytes = find_rb(&rb.readback_buffers, RB_UAV).to_vec();
            let rt_bytes = find_rb(&rb.readback_buffers, RB_RT).to_vec();
            cleanup_and_check_leaks(exec, &[UAV_TEX, RT_TEX, RB_UAV, RB_RT], tag);
            CacheRunOutput {
                cs_spv: cs_alsp.spirv.words,
                vs_spv: vs_alsp.spirv.words,
                ps_spv: ps_alsp.spirv.words,
                uav_bytes,
                rt_bytes,
            }
        };

    // Phase 1: Cold compile + persist ALSC / ALSP / ALPC.
    let Some((mut exec1, adapter_name)) = open_executor_at("cache_cold", &exec_dir) else {
        let _ = std::fs::remove_dir_all(&root_dir);
        return;
    };
    let alsc1 = LocalShaderCache::new(&alsc_dir).expect("LocalShaderCache cold");
    assert!(!exec1.cache_stats().pipeline_cache_loaded_from_disk);

    let cold = run_workload(&mut exec1, &alsc1, "cache_cold");
    let flushed_bytes = exec1.flush_pipeline_cache().expect("flush ALPC");
    assert!(flushed_bytes > 0, "expected non-empty ALPC flush");
    let stats1 = exec1.cache_stats();
    assert_eq!(
        stats1.spirv_cache_misses, 6,
        "expected 3 ALSC + 3 ALSP cold misses"
    );
    assert_eq!(stats1.spirv_cache_hits, 0, "expected 0 cold hits");
    assert_eq!(
        stats1.pipelines_compiled, 2,
        "expected 1 CS + 1 GFX compile"
    );

    let alsc_files = std::fs::read_dir(&alsc_dir)
        .expect("read alsc_dir")
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("alsc"))
        .count();
    assert!(
        alsc_files >= 3,
        "expected >= 3 .alsc files, got {alsc_files}"
    );

    let alpc_files = std::fs::read_dir(exec_dir.join("pipelines"))
        .expect("read pipelines dir")
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("alpc"))
        .count();
    assert_eq!(alpc_files, 1, "expected 1 .alpc file, got {alpc_files}");

    drop(alsc1);
    drop(exec1);

    // Phase 2: Fresh executor + fresh LocalShaderCache warm reload.
    let (mut exec2, _) = open_executor_at("cache_warm", &exec_dir).expect("exec2 warm");
    let alsc2 = LocalShaderCache::new(&alsc_dir).expect("LocalShaderCache warm");
    let stats2_init = exec2.cache_stats();
    assert!(
        stats2_init.pipeline_cache_loaded_from_disk,
        "warm executor must load ALPC pipeline cache from disk"
    );
    assert_eq!(
        stats2_init.pipeline_cache_loaded_bytes, flushed_bytes as u64,
        "warm-loaded ALPC byte count mismatch"
    );

    let warm = run_workload(&mut exec2, &alsc2, "cache_warm");
    let stats2 = exec2.cache_stats();
    assert_eq!(
        stats2.spirv_cache_hits, 6,
        "expected 3 ALSC + 3 ALSP warm hits"
    );
    assert_eq!(stats2.spirv_cache_misses, 0, "expected 0 warm misses");
    assert_eq!(
        stats2.pipelines_compiled, 2,
        "expected 1 CS + 1 GFX warm build"
    );

    assert_eq!(warm.cs_spv, cold.cs_spv, "warm CS SPIR-V mismatch");
    assert_eq!(warm.vs_spv, cold.vs_spv, "warm VS SPIR-V mismatch");
    assert_eq!(warm.ps_spv, cold.ps_spv, "warm PS SPIR-V mismatch");
    assert_eq!(
        warm.uav_bytes, cold.uav_bytes,
        "warm compute UAV readback mismatch"
    );
    assert_eq!(
        warm.rt_bytes, cold.rt_bytes,
        "warm graphics RT pixel readback mismatch"
    );

    // Confirm rendered pixels contain non-trivial varied content (not blank clear).
    let mut non_black = 0usize;
    for y in 0..H {
        for x in 0..W {
            let off = y as usize * pitch as usize + x as usize * 4;
            if warm.rt_bytes[off] > 0 || warm.rt_bytes[off + 1] > 0 || warm.rt_bytes[off + 2] > 0 {
                non_black += 1;
            }
        }
    }
    assert!(
        non_black > 500,
        "expected varied rendered pixels, got non_black={non_black}"
    );

    eprintln!(
        "[entry651 PASS] cache_reload on `{adapter_name}`: alsc_files={alsc_files} alpc_bytes={flushed_bytes} warm_hits={}/6 byte_exact=true non_black={non_black}",
        stats2.spirv_cache_hits
    );

    drop(alsc2);
    drop(exec2);
    let _ = std::fs::remove_dir_all(&root_dir);
}
