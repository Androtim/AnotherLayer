//! Entry #544: Live RTX 4060 Ti + WSL Mesa Lavapipe GPU E2E verification for:
//! 1. Multi-slot vertex buffer instancing (`InputRate::PerVertex` on slot 0,
//!    `InputRate::PerInstance` on slot 1) with `instance_count = 8`, `SV_InstanceID` indexing,
//!    `instance_data_step_rate` divisors (`step_rate = 1`, `step_rate = 2`, and `step_rate = 0`
//!    when supported), plus `TRIANGLESTRIP` primitive restart (`0xFFFF` on `R16_UINT` and
//!    `0xFFFF_FFFF` on `R32_UINT`) separating disjoint quads in a single draw without bridging
//!    triangles.
//! 2. `D32_FLOAT` `CopyTextureToTextureRegion` (sub-region copy preserving untouched destination
//!    sentinel rows) transitioned to `SHADER_RESOURCE` and read in both `cs_6_6` and `ps_6_6`,
//!    plus `depth_clip_enable = false` (`depth_clamp_enable = true`) vs `depth_clip_enable = true`
//!    (`depth_clamp_enable = false`) verifying `z = -0.5` clamps to `0.0`, `z = 1.5` clamps to
//!    `1.0`, and clipping discards both out-of-range quads.
//! 3. Entry #540 audited `ByteAddressBuffer` / `RWByteAddressBuffer`
//!    (`Load`/`Load2`/`Load3`/`Load4`/`Store`/`Store2`/`Store3`/`Store4`) together with
//!    `asfloat`/`asint`/`asuint`/`f16tof32`/`f32tof16`/`mad`/`rcp`/`rsqrt` across `cs_6_6` and
//!    `ps_6_6`, checking bit-exact readbacks and zero resource/slab leaks on teardown.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecInputElement, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ExecStripCutValue, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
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
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP: u32 = 5;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;

const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;
const D3D12_CLEAR_FLAG_DEPTH: u8 = 1;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x00;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK: u32 = 0;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;

const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x0000_0040;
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry544")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry544_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct AdapterCaps {
    device_name: String,
    depth_clamp: bool,
    depth_clip_enable: bool,
    vertex_divisor: bool,
    vertex_zero_divisor: bool,
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry544 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        device_name: info.device_name.clone(),
        depth_clamp: vk_dev.supports_depth_clamp(),
        depth_clip_enable: vk_dev.supports_depth_clip_enable(),
        vertex_divisor: vk_dev.supports_vertex_attribute_divisor(),
        vertex_zero_divisor: vk_dev.supports_vertex_attribute_zero_divisor(),
    };
    eprintln!(
        "[entry544] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} discrete={} depth_clamp={} depth_clip_ext={} vb_divisor={} vb_zero_divisor={}",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.is_discrete,
        caps.depth_clamp,
        caps.depth_clip_enable,
        caps.vertex_divisor,
        caps.vertex_zero_divisor,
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

fn find_binding(bindings: &[D3d12ExecShaderBindingSpec], kind: u32, reg: u32, space: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == kind && b.register == reg && b.space == space)
        .unwrap_or_else(|| {
            panic!("missing binding kind={kind} reg={reg} space={space} in {bindings:?}")
        })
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

#[allow(clippy::too_many_arguments)]
fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
    dsv_format: u32,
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
        dst_blend: [1; 8],
        blend_op: [D3D12_BLEND_OP_ADD; 8],
        src_blend_alpha: [D3D12_BLEND_ONE; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [D3D12_BLEND_OP_ADD; 8],
        write_mask: [D3D12_COLOR_WRITE_ENABLE_ALL; 8],
        num_rts: u32::from(rtv_format != 0),
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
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
    dxgi_format: u32,
    mip_levels: u32,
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
            address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 0.0,
        },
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

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    &readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn read_rgba8_px(bytes: &[u8], row_pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * row_pitch + x * 4) as usize;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn read_f32_px(bytes: &[u8], row_pitch: u32, x: u32, y: u32) -> f32 {
    let off = (y * row_pitch + x * 4) as usize;
    f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_vec4_f32(bytes: &[u8], idx: usize) -> [f32; 4] {
    let base = idx * 16;
    [
        f32::from_le_bytes(bytes[base..base + 4].try_into().unwrap()),
        f32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap()),
        f32::from_le_bytes(bytes[base + 8..base + 12].try_into().unwrap()),
        f32::from_le_bytes(bytes[base + 12..base + 16].try_into().unwrap()),
    ]
}

fn push_f32s(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_u32s(out: &mut Vec<u8>, vals: &[u32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_u16s(out: &mut Vec<u8>, vals: &[u16]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Maps pixel coordinates `(px, py)` in a `w x h` target to Vulkan/D3D12 clip-space NDC.
/// Note: in this executor viewport, NDC `y = -1` maps to row `0` and `y = +1` maps to row `h`.
fn px_to_ndc(px: f32, py: f32, w: f32, h: f32) -> (f32, f32) {
    let x = (px / w) * 2.0 - 1.0;
    let y = 1.0 - (py / h) * 2.0;
    (x, y)
}

#[test]
fn entry544_instanced_multislot_step_rate_and_strip_restart_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("instancing_stripcut") else {
        return;
    };

    let w = 64u32;
    let h = 32u32;
    let row_pitch = align_up_u32(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_size = (row_pitch * h) as usize;

    // Resource IDs.
    const RT_OUT: u64 = 1001;
    const VB_QUAD_LIST: u64 = 1002;
    const VB_QUAD_IDX: u64 = 1003;
    const IB_QUAD: u64 = 1004;
    const VB_INST_SR1: u64 = 1005;
    const VB_INST_SR2: u64 = 1006;
    const VB_INST_SR0: u64 = 1007;
    const VB_STRIP: u64 = 1008;
    const IB_STRIP_U16: u64 = 1009;
    const IB_STRIP_U32: u64 = 1010;
    const RB_SR1: u64 = 1011;
    const RB_SR2: u64 = 1012;
    const RB_SR0: u64 = 1013;
    const RB_STRIP_U16: u64 = 1014;
    const RB_STRIP_U32: u64 = 1015;

    const PSO_INST_SR1: u64 = 2001;
    const PSO_INST_SR2: u64 = 2002;
    const PSO_INST_SR0: u64 = 2003;
    const PSO_STRIP_U16: u64 = 2004;
    const PSO_STRIP_U32: u64 = 2005;

    // Unit-quad corners in [0, 1] x [0, 1] (non-indexed 6 vertices).
    let mut vb_quad_list = Vec::new();
    push_f32s(
        &mut vb_quad_list,
        &[
            0.0, 0.0, // v0
            1.0, 0.0, // v1
            0.0, 1.0, // v2
            0.0, 1.0, // v2
            1.0, 0.0, // v1
            1.0, 1.0, // v3
        ],
    );

    // Unit-quad corners (indexed 4 vertices + 6 R16_UINT indices).
    let mut vb_quad_idx = Vec::new();
    push_f32s(&mut vb_quad_idx, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let mut ib_quad = Vec::new();
    push_u16s(&mut ib_quad, &[0, 1, 2, 2, 1, 3]);

    // Slot 1 per-instance transforms + colors (step_rate = 1, 8 instances).
    // Each instance places a 6x12 quad at x=[i*8+1, i*8+7), y=[2, 14), leaving 2px empty gaps.
    let mut vb_inst_sr1 = Vec::new();
    let mut expected_sr1_rg = [[0u8; 2]; 8];
    for i in 0..8u32 {
        let (x0, y0) = px_to_ndc((i * 8 + 1) as f32, 2.0, w as f32, h as f32);
        let (x1, y1) = px_to_ndc((i * 8 + 7) as f32, 14.0, w as f32, h as f32);
        let r_u8 = (30 + i * 30) as u8;
        let g_u8 = (240 - i * 25) as u8;
        expected_sr1_rg[i as usize] = [r_u8, g_u8];
        push_f32s(
            &mut vb_inst_sr1,
            &[
                x0,
                y1,
                x1,
                y0,
                r_u8 as f32 / 255.0,
                g_u8 as f32 / 255.0,
                0.0,
                1.0,
            ],
        );
    }

    // Slot 1 per-instance colors for step_rate = 2 (4 entries shared across 8 instances).
    let sr2_palette: [[u8; 4]; 4] = [
        [255, 40, 40, 255],
        [40, 255, 40, 255],
        [40, 80, 255, 255],
        [255, 220, 40, 255],
    ];
    let mut vb_inst_sr2 = Vec::new();
    for c in &sr2_palette {
        push_f32s(
            &mut vb_inst_sr2,
            &[
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0,
                c[3] as f32 / 255.0,
            ],
        );
    }

    // Slot 1 single color for step_rate = 0 (all 8 instances share entry 0).
    let sr0_color: [u8; 4] = [180, 60, 230, 255];
    let mut vb_inst_sr0 = Vec::new();
    push_f32s(
        &mut vb_inst_sr0,
        &[
            sr0_color[0] as f32 / 255.0,
            sr0_color[1] as f32 / 255.0,
            sr0_color[2] as f32 / 255.0,
            sr0_color[3] as f32 / 255.0,
        ],
    );
    // Pad with a distinct decoy entry 1 so a broken step_rate=0 would immediately fail!
    push_f32s(&mut vb_inst_sr0, &[0.0, 1.0, 0.0, 1.0]);

    // Triangle-strip geometry: two disjoint quads separated by a strip-cut index.
    // Quad A: x in [4, 20), y in [8, 24), green.
    // Quad B: x in [44, 60), y in [8, 24), blue.
    // Without primitive restart, vertices 2,3,4,5 would bridge directly across x in [20, 44).
    let (ax0, ay0) = px_to_ndc(4.0, 8.0, w as f32, h as f32);
    let (ax1, ay1) = px_to_ndc(20.0, 24.0, w as f32, h as f32);
    let (bx0, by0) = px_to_ndc(44.0, 8.0, w as f32, h as f32);
    let (bx1, by1) = px_to_ndc(60.0, 24.0, w as f32, h as f32);
    let mut vb_strip = Vec::new();
    // Each vertex: float2 POS, float4 COLOR.
    for &(x, y, r, g, b, a) in &[
        (ax0, ay0, 0.0, 1.0, 0.0, 1.0),
        (ax0, ay1, 0.0, 1.0, 0.0, 1.0),
        (ax1, ay0, 0.0, 1.0, 0.0, 1.0),
        (ax1, ay1, 0.0, 1.0, 0.0, 1.0),
        (bx0, by0, 0.0, 0.0, 1.0, 1.0),
        (bx0, by1, 0.0, 0.0, 1.0, 1.0),
        (bx1, by0, 0.0, 0.0, 1.0, 1.0),
        (bx1, by1, 0.0, 0.0, 1.0, 1.0),
    ] {
        push_f32s(&mut vb_strip, &[x, y, r, g, b, a]);
    }
    let mut ib_strip_u16 = Vec::new();
    push_u16s(&mut ib_strip_u16, &[0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7]);
    let mut ib_strip_u32 = Vec::new();
    push_u32s(&mut ib_strip_u32, &[0, 1, 2, 3, 0xFFFF_FFFF, 4, 5, 6, 7]);

    // Shaders.
    let vs_inst_sr1_src = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 rect : TEXCOORD0;
    float4 col : COLOR0;
    uint iid : SV_InstanceID;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(VSIn i) {
    VSOut o;
    float2 p = lerp(i.rect.xy, i.rect.zw, i.pos);
    o.pos = float4(p, 0.5, 1.0);
    // Blue channel encodes SV_InstanceID directly so both per-instance slot fetch
    // and SV_InstanceID indexing are verified in one draw.
    o.col = float4(i.col.r, i.col.g, float(i.iid + 1u) / 16.0, 1.0);
    return o;
}
"#;
    let vs_inst_div_src = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
    uint iid : SV_InstanceID;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(VSIn i) {
    VSOut o;
    float x_px0 = float(i.iid * 8u + 1u);
    float x_px1 = float(i.iid * 8u + 7u);
    float x0 = (x_px0 / 64.0) * 2.0 - 1.0;
    float x1 = (x_px1 / 64.0) * 2.0 - 1.0;
    float y0 = 1.0 - (14.0 / 32.0) * 2.0;
    float y1 = 1.0 - (2.0 / 32.0) * 2.0;
    o.pos = float4(lerp(x0, x1, i.pos.x), lerp(y0, y1, i.pos.y), 0.5, 1.0);
    o.col = i.col;
    return o;
}
"#;
    let vs_strip_src = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(VSIn i) {
    VSOut o;
    o.pos = float4(i.pos, 0.5, 1.0);
    o.col = i.col;
    return o;
}
"#;
    let ps_col_src = r#"
float4 main(float4 pos : SV_Position, float4 col : COLOR0) : SV_Target {
    return col;
}
"#;

    let (vs_sr1_spv, _) = compile_hlsl_opt("e544_vs_sr1", vs_inst_sr1_src, "main", "vs_6_6", 0);
    let (vs_div_spv, _) = compile_hlsl_opt("e544_vs_div", vs_inst_div_src, "main", "vs_6_6", 0);
    let (vs_strip_spv, _) = compile_hlsl_opt("e544_vs_strip", vs_strip_src, "main", "vs_6_6", 0);
    let (ps_spv, _) = compile_hlsl_opt(
        "e544_ps_col",
        ps_col_src,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let pso_sr1 = default_gfx_pso(
        PSO_INST_SR1,
        vs_sr1_spv,
        Some(ps_spv.clone()),
        Vec::new(),
        vec![
            ("POSITION".to_string(), 0, 0),
            ("TEXCOORD".to_string(), 0, 1),
            ("COLOR".to_string(), 0, 2),
        ],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 1,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 1,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 1,
                aligned_byte_offset: 16,
                input_slot_class: 1,
                instance_data_step_rate: 1,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let pso_sr2 = default_gfx_pso(
        PSO_INST_SR2,
        vs_div_spv.clone(),
        Some(ps_spv.clone()),
        Vec::new(),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 1,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 2,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let pso_sr0 = default_gfx_pso(
        PSO_INST_SR0,
        vs_div_spv,
        Some(ps_spv.clone()),
        Vec::new(),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 1,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    let strip_elems = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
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
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let pso_strip_u16 = default_gfx_pso(
        PSO_STRIP_U16,
        vs_strip_spv.clone(),
        Some(ps_spv.clone()),
        Vec::new(),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        strip_elems.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );
    let pso_strip_u32 = default_gfx_pso(
        PSO_STRIP_U32,
        vs_strip_spv,
        Some(ps_spv),
        Vec::new(),
        vec![("POSITION".to_string(), 0, 0), ("COLOR".to_string(), 0, 1)],
        strip_elems,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
    );

    // Attach strip-cut primitive restart modes before execution.
    exec.set_graphics_pso_strip_cut_value(PSO_STRIP_U16, D3d12ExecStripCutValue::Cut0xFFFF);
    exec.set_graphics_pso_strip_cut_value(PSO_STRIP_U32, D3d12ExecStripCutValue::Cut0xFFFFFFFF);

    let mut resources = vec![
        make_tex2d_spec(RT_OUT, w, h, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_buffer_spec(VB_QUAD_LIST, vb_quad_list.len() as u64, true, false),
        make_buffer_spec(VB_QUAD_IDX, vb_quad_idx.len() as u64, true, false),
        make_buffer_spec(IB_QUAD, ib_quad.len() as u64, true, false),
        make_buffer_spec(VB_INST_SR1, vb_inst_sr1.len() as u64, true, false),
        make_buffer_spec(VB_INST_SR2, vb_inst_sr2.len() as u64, true, false),
        make_buffer_spec(VB_INST_SR0, vb_inst_sr0.len() as u64, true, false),
        make_buffer_spec(VB_STRIP, vb_strip.len() as u64, true, false),
        make_buffer_spec(IB_STRIP_U16, ib_strip_u16.len() as u64, true, false),
        make_buffer_spec(IB_STRIP_U32, ib_strip_u32.len() as u64, true, false),
        make_buffer_spec(RB_SR1, rb_size as u64, false, true),
        make_buffer_spec(RB_STRIP_U16, rb_size as u64, false, true),
        make_buffer_spec(RB_STRIP_U32, rb_size as u64, false, true),
    ];
    let mut readback_targets = vec![
        (RB_SR1, rb_size),
        (RB_STRIP_U16, rb_size),
        (RB_STRIP_U32, rb_size),
    ];
    let uploads: Vec<(u64, &[u8])> = vec![
        (VB_QUAD_LIST, &vb_quad_list),
        (VB_QUAD_IDX, &vb_quad_idx),
        (IB_QUAD, &ib_quad),
        (VB_INST_SR1, &vb_inst_sr1),
        (VB_INST_SR2, &vb_inst_sr2),
        (VB_INST_SR0, &vb_inst_sr0),
        (VB_STRIP, &vb_strip),
        (IB_STRIP_U16, &ib_strip_u16),
        (IB_STRIP_U32, &ib_strip_u32),
    ];

    let mut all_ids = vec![
        RT_OUT,
        VB_QUAD_LIST,
        VB_QUAD_IDX,
        IB_QUAD,
        VB_INST_SR1,
        VB_INST_SR2,
        VB_INST_SR0,
        VB_STRIP,
        IB_STRIP_U16,
        IB_STRIP_U32,
        RB_SR1,
        RB_STRIP_U16,
        RB_STRIP_U32,
    ];
    let mut gfx_psos = vec![pso_sr1, pso_strip_u16, pso_strip_u32];

    let mut cmds = vec![
        // Pass 1: 2-slot DrawInstanced (step_rate = 1, instance_count = 8).
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_QUAD_LIST, 0, 8), (VB_INST_SR1, 0, 32)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_INST_SR1,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 8,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_SR1,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    if caps.vertex_divisor {
        resources.push(make_buffer_spec(RB_SR2, rb_size as u64, false, true));
        readback_targets.push((RB_SR2, rb_size));
        all_ids.push(RB_SR2);
        gfx_psos.push(pso_sr2);
        cmds.extend([
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_OUT, 0)],
                dsv: None,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_OUT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(VB_QUAD_IDX, 0, 8), (VB_INST_SR2, 0, 16)],
            },
            D3d12ExecCommand::SetIndexBuffer(Some((IB_QUAD, 0, DXGI_FORMAT_R16_UINT))),
            D3d12ExecCommand::DrawIndexedInstanced {
                pso_id: PSO_INST_SR2,
                bindings: Vec::new(),
                index_count: 6,
                instance_count: 8,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_SR2,
                dst_offset: 0,
                row_pitch,
                width: w,
                height: h,
                src_tex_id: RT_OUT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    if caps.vertex_divisor && caps.vertex_zero_divisor {
        resources.push(make_buffer_spec(RB_SR0, rb_size as u64, false, true));
        readback_targets.push((RB_SR0, rb_size));
        all_ids.push(RB_SR0);
        gfx_psos.push(pso_sr0);
        cmds.extend([
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_OUT, 0)],
                dsv: None,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_OUT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(VB_QUAD_IDX, 0, 8), (VB_INST_SR0, 0, 16)],
            },
            D3d12ExecCommand::SetIndexBuffer(Some((IB_QUAD, 0, DXGI_FORMAT_R16_UINT))),
            D3d12ExecCommand::DrawIndexedInstanced {
                pso_id: PSO_INST_SR0,
                bindings: Vec::new(),
                index_count: 6,
                instance_count: 8,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_SR0,
                dst_offset: 0,
                row_pitch,
                width: w,
                height: h,
                src_tex_id: RT_OUT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    // Pass 4: TRIANGLESTRIP primitive restart with 0xFFFF on R16_UINT.
    cmds.extend([
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_STRIP, 0, 24)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_STRIP_U16, 0, DXGI_FORMAT_R16_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_STRIP_U16,
            bindings: Vec::new(),
            index_count: 9,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_STRIP_U16,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 5: TRIANGLESTRIP primitive restart with 0xFFFF_FFFF on R32_UINT.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_STRIP, 0, 24)],
        },
        D3d12ExecCommand::SetIndexBuffer(Some((IB_STRIP_U32, 0, DXGI_FORMAT_R32_UINT))),
        D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: PSO_STRIP_U32,
            bindings: Vec::new(),
            index_count: 9,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_STRIP_U32,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: RT_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let result = exec
        .execute_batch(
            &resources,
            &uploads,
            &readback_targets,
            &gfx_psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute_batch instancing/stripcut");

    // Verify Pass 1: step_rate = 1 (all 8 instances + SV_InstanceID + empty gaps).
    let sr1 = find_rb(&result.readback_buffers, RB_SR1);
    for i in 0..8u32 {
        let cx = i * 8 + 4;
        let cy = 8;
        let px = read_rgba8_px(sr1, row_pitch, cx, cy);
        let exp_r = expected_sr1_rg[i as usize][0];
        let exp_g = expected_sr1_rg[i as usize][1];
        let exp_b = (((i + 1) as f32 / 16.0) * 255.0).round() as u8;
        assert!(
            px[0].abs_diff(exp_r) <= 1
                && px[1].abs_diff(exp_g) <= 1
                && px[2].abs_diff(exp_b) <= 1
                && px[3] == 255,
            "sr1 inst {i} at ({cx},{cy}): got={px:?} exp=[{exp_r}, {exp_g}, {exp_b}, 255]"
        );
        // Empty column gap between instances.
        let gx = i * 8;
        let gpx = read_rgba8_px(sr1, row_pitch, gx, cy);
        assert_eq!(gpx, [0, 0, 0, 0], "sr1 gap at ({gx},{cy}) must be empty");
    }

    // Verify Pass 2: step_rate = 2 (pairs share colors).
    if caps.vertex_divisor {
        let sr2 = find_rb(&result.readback_buffers, RB_SR2);
        for i in 0..8u32 {
            let cx = i * 8 + 4;
            let cy = 8;
            let px = read_rgba8_px(sr2, row_pitch, cx, cy);
            let exp = sr2_palette[(i / 2) as usize];
            assert!(
                (0..4).all(|c| px[c].abs_diff(exp[c]) <= 1),
                "sr2 inst {i} at ({cx},{cy}): got={px:?} exp={exp:?}"
            );
            let gx = i * 8;
            assert_eq!(
                read_rgba8_px(sr2, row_pitch, gx, cy),
                [0, 0, 0, 0],
                "sr2 gap at ({gx},{cy}) must be empty"
            );
        }
    }

    // Verify Pass 3: step_rate = 0 (all 8 instances share entry 0).
    if caps.vertex_divisor && caps.vertex_zero_divisor {
        let sr0 = find_rb(&result.readback_buffers, RB_SR0);
        for i in 0..8u32 {
            let cx = i * 8 + 4;
            let cy = 8;
            let px = read_rgba8_px(sr0, row_pitch, cx, cy);
            assert!(
                (0..4).all(|c| px[c].abs_diff(sr0_color[c]) <= 1),
                "sr0 inst {i} at ({cx},{cy}): got={px:?} exp={sr0_color:?}"
            );
        }
    }

    // Verify Pass 4 & 5: TRIANGLESTRIP primitive restart on R16_UINT and R32_UINT.
    for (label, rb_id) in [
        ("strip_u16_0xFFFF", RB_STRIP_U16),
        ("strip_u32_0xFFFFFFFF", RB_STRIP_U32),
    ] {
        let buf = find_rb(&result.readback_buffers, rb_id);
        let left = read_rgba8_px(buf, row_pitch, 12, 16);
        let right = read_rgba8_px(buf, row_pitch, 52, 16);
        assert_eq!(left, [0, 255, 0, 255], "{label}: left quad must be green");
        assert_eq!(right, [0, 0, 255, 255], "{label}: right quad must be blue");
        // Strictly empty background across the ENTIRE separating gap.
        for y in 0..h {
            for x in 21..43 {
                let p = read_rgba8_px(buf, row_pitch, x, y);
                assert_eq!(
                    p,
                    [0, 0, 0, 0],
                    "{label}: bridging pixel detected in gap at ({x},{y}): {p:?}"
                );
            }
        }
    }

    eprintln!(
        "[entry544] instancing_stripcut OK on `{}`: sr1=8 inst, sr2={}, sr0={}, strip_u16=OK, strip_u32=OK",
        caps.device_name, caps.vertex_divisor, caps.vertex_divisor && caps.vertex_zero_divisor
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry544_depth_texture_copy_srv_read_and_depth_clamp_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("depthcopy_clamp") else {
        return;
    };

    let w = 32u32;
    let h = 32u32;
    let row_pitch = align_up_u32(w * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rb_tex_size = (row_pitch * h) as usize;

    const DEPTH_A: u64 = 3001;
    const DEPTH_B: u64 = 3002;
    const DEPTH_CLIP: u64 = 3003;
    const DEPTH_CLAMP: u64 = 3004;
    const DEPTH_CLAMP_LESS: u64 = 3005;
    const RT_PS_DEPTH: u64 = 3006;
    const RT_CLIP: u64 = 3007;
    const RT_CLAMP: u64 = 3008;
    const RT_CLAMP_LESS: u64 = 3009;
    const VB_DEPTH_STRIPS: u64 = 3010;
    const VB_CLAMP_QUADS: u64 = 3011;
    const VB_FULLSCREEN: u64 = 3012;
    const UAV_CS_SAMPLES: u64 = 3013;
    const RB_CS_SAMPLES: u64 = 3014;
    const RB_PS_DEPTH: u64 = 3015;
    const RB_RT_CLIP: u64 = 3016;
    const RB_RT_CLAMP: u64 = 3017;
    const RB_RT_CLAMP_LESS: u64 = 3018;
    const UAV_CS_CLIP_DEPTH: u64 = 3019;
    const RB_CS_CLIP_DEPTH: u64 = 3020;
    const UAV_CS_CLAMP_DEPTH: u64 = 3021;
    const RB_CS_CLAMP_DEPTH: u64 = 3022;

    const PSO_DEPTH_ONLY: u64 = 4001;
    const PSO_CS_SAMPLE_DEPTH: u64 = 4002;
    const PSO_PS_SAMPLE_DEPTH: u64 = 4003;
    const PSO_CLIP_ON: u64 = 4004;
    const PSO_CLAMP_ON_ALWAYS: u64 = 4005;
    const PSO_CLAMP_ON_LESS: u64 = 4006;

    // Two strips for DEPTH_A: left [0, 12) at z = 0.25, middle [12, 24) at z = 0.75.
    // Right [24, 32) stays at cleared 1.0.
    let mut vb_depth = Vec::new();
    let emit_quad_z =
        |out: &mut Vec<u8>, x0_px: f32, y0_px: f32, x1_px: f32, y1_px: f32, z: f32| {
            let (x0, y0) = px_to_ndc(x0_px, y0_px, w as f32, h as f32);
            let (x1, y1) = px_to_ndc(x1_px, y1_px, w as f32, h as f32);
            push_f32s(
                out,
                &[
                    x0, y1, z, x1, y1, z, x0, y0, z, // tri 0
                    x0, y0, z, x1, y1, z, x1, y0, z, // tri 1
                ],
            );
        };
    emit_quad_z(&mut vb_depth, 0.0, 0.0, 12.0, 32.0, 0.25);
    emit_quad_z(&mut vb_depth, 12.0, 0.0, 24.0, 32.0, 0.75);

    // Two out-of-range-Z quads for depth clip/clamp tests:
    // Left [2, 14) y=[4, 28) at z = -0.5 (red).
    // Right [18, 30) y=[4, 28) at z = 1.5 (blue).
    let mut vb_clamp = Vec::new();
    let emit_quad_zc =
        |out: &mut Vec<u8>, x0_px: f32, y0_px: f32, x1_px: f32, y1_px: f32, z: f32, c: [f32; 4]| {
            let (x0, y0) = px_to_ndc(x0_px, y0_px, w as f32, h as f32);
            let (x1, y1) = px_to_ndc(x1_px, y1_px, w as f32, h as f32);
            for &(x, y) in &[(x0, y1), (x1, y1), (x0, y0), (x0, y0), (x1, y1), (x1, y0)] {
                push_f32s(out, &[x, y, z, c[0], c[1], c[2], c[3]]);
            }
        };
    emit_quad_zc(
        &mut vb_clamp,
        2.0,
        4.0,
        14.0,
        28.0,
        -0.5,
        [1.0, 0.0, 0.0, 1.0],
    );
    emit_quad_zc(
        &mut vb_clamp,
        18.0,
        4.0,
        30.0,
        28.0,
        1.5,
        [0.0, 0.0, 1.0, 1.0],
    );

    // Fullscreen quad with UV.
    let mut vb_fs = Vec::new();
    push_f32s(
        &mut vb_fs,
        &[
            -1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 0.0, 0.0, //
            -1.0, 1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, //
        ],
    );

    let vs_depth_src = r#"
float4 main(float3 pos : POSITION) : SV_Position {
    return float4(pos, 1.0);
}
"#;
    let vs_clamp_src = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut main(float3 pos : POSITION, float4 col : COLOR0) {
    VSOut o;
    o.pos = float4(pos, 1.0);
    o.col = col;
    return o;
}
"#;
    let ps_col_src = r#"
float4 main(float4 pos : SV_Position, float4 col : COLOR0) : SV_Target {
    return col;
}
"#;
    let vs_fs_src = r#"
struct VSOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
VSOut main(float2 pos : POSITION, float2 uv : TEXCOORD0) {
    VSOut o;
    o.pos = float4(pos, 0.5, 1.0);
    o.uv = uv;
    return o;
}
"#;
    let cs_sample_src = r#"
Texture2D<float> g_depth : register(t0);
SamplerState g_samp : register(s0);
RWStructuredBuffer<float> g_out : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    // 4 Load probes + 4 SampleLevel probes.
    g_out[0] = g_depth.Load(int3(6, 10, 0));
    g_out[1] = g_depth.Load(int3(18, 10, 0));
    g_out[2] = g_depth.Load(int3(28, 10, 0));
    g_out[3] = g_depth.Load(int3(6, 28, 0)); // untouched sentinel row
    g_out[4] = g_depth.SampleLevel(g_samp, float2(6.5 / 32.0, 10.5 / 32.0), 0.0);
    g_out[5] = g_depth.SampleLevel(g_samp, float2(18.5 / 32.0, 10.5 / 32.0), 0.0);
    g_out[6] = g_depth.SampleLevel(g_samp, float2(28.5 / 32.0, 10.5 / 32.0), 0.0);
    g_out[7] = g_depth.SampleLevel(g_samp, float2(6.5 / 32.0, 28.5 / 32.0), 0.0);
}
"#;
    let ps_sample_src = r#"
Texture2D<float> g_depth : register(t0);
SamplerState g_samp : register(s0);

float main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
    int2 xy = int2(pos.xy);
    return g_depth.Load(int3(xy, 0));
}
"#;

    let (vs_depth_spv, _) = compile_hlsl_opt("e544_vs_depth", vs_depth_src, "main", "vs_6_6", 0);
    let (vs_clamp_spv, _) = compile_hlsl_opt("e544_vs_clamp", vs_clamp_src, "main", "vs_6_6", 0);
    let (ps_col_spv, _) = compile_hlsl_opt(
        "e544_ps_clamp",
        ps_col_src,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );
    let (vs_fs_spv, _) = compile_hlsl_opt("e544_vs_fs", vs_fs_src, "main", "vs_6_6", 0);
    let (cs_sample_spv, cs_sample_bindings) =
        compile_hlsl_opt("e544_cs_depth", cs_sample_src, "main", "cs_6_6", 0);
    let (ps_sample_spv, ps_sample_bindings) = compile_hlsl_opt(
        "e544_ps_depth",
        ps_sample_src,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_tex_b = find_binding(&cs_sample_bindings, 1, 0, 0);
    let cs_samp_b = find_binding(&cs_sample_bindings, 3, 0, 0);
    let cs_uav_b = find_binding(&cs_sample_bindings, 4, 0, 0);
    let ps_tex_b = find_binding(&ps_sample_bindings, 1, 0, 0);

    let mut pso_depth_only = default_gfx_pso(
        PSO_DEPTH_ONLY,
        vs_depth_spv,
        None,
        Vec::new(),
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
        0,
        DXGI_FORMAT_D32_FLOAT,
    );
    pso_depth_only.depth_enable = true;
    pso_depth_only.depth_write = true;
    pso_depth_only.depth_func = D3D12_COMPARISON_FUNC_ALWAYS;

    let pso_ps_sample = default_gfx_pso(
        PSO_PS_SAMPLE_DEPTH,
        vs_fs_spv,
        Some(ps_sample_spv),
        ps_sample_bindings,
        vec![
            ("POSITION".to_string(), 0, 0),
            ("TEXCOORD".to_string(), 0, 1),
        ],
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_string(),
                semantic_index: 0,
                dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 8,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ],
        DXGI_FORMAT_R32_FLOAT,
        0,
    );

    let make_clip_clamp_pso = |id: u64, depth_clamp: bool, depth_func: u32| {
        let mut p = default_gfx_pso(
            id,
            vs_clamp_spv.clone(),
            Some(ps_col_spv.clone()),
            Vec::new(),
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
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
        );
        p.depth_enable = true;
        p.depth_write = true;
        p.depth_func = depth_func;
        p.depth_clamp_enable = depth_clamp;
        p
    };

    let pso_clip_on = make_clip_clamp_pso(PSO_CLIP_ON, false, D3D12_COMPARISON_FUNC_ALWAYS);
    let pso_clamp_always =
        make_clip_clamp_pso(PSO_CLAMP_ON_ALWAYS, true, D3D12_COMPARISON_FUNC_ALWAYS);
    let pso_clamp_less = make_clip_clamp_pso(PSO_CLAMP_ON_LESS, true, D3D12_COMPARISON_FUNC_LESS);

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_CS_SAMPLE_DEPTH,
        cs_spirv: cs_sample_spv,
        bindings: cs_sample_bindings,
    }];

    let uav_bytes = 8 * 4u64;
    let resources = vec![
        make_tex2d_spec(DEPTH_A, w, h, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_tex2d_spec(DEPTH_B, w, h, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_tex2d_spec(DEPTH_CLIP, w, h, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_tex2d_spec(DEPTH_CLAMP, w, h, 1, DXGI_FORMAT_D32_FLOAT, true, false),
        make_tex2d_spec(
            DEPTH_CLAMP_LESS,
            w,
            h,
            1,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
        ),
        make_tex2d_spec(RT_PS_DEPTH, w, h, 1, DXGI_FORMAT_R32_FLOAT, false, true),
        make_tex2d_spec(RT_CLIP, w, h, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(RT_CLAMP, w, h, 1, DXGI_FORMAT_R8G8B8A8_UNORM, false, true),
        make_tex2d_spec(
            RT_CLAMP_LESS,
            w,
            h,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
        ),
        make_buffer_spec(VB_DEPTH_STRIPS, vb_depth.len() as u64, true, false),
        make_buffer_spec(VB_CLAMP_QUADS, vb_clamp.len() as u64, true, false),
        make_buffer_spec(VB_FULLSCREEN, vb_fs.len() as u64, true, false),
        make_buffer_spec(UAV_CS_SAMPLES, uav_bytes, false, false),
        make_buffer_spec(RB_CS_SAMPLES, uav_bytes, false, true),
        make_buffer_spec(RB_PS_DEPTH, rb_tex_size as u64, false, true),
        make_buffer_spec(RB_RT_CLIP, rb_tex_size as u64, false, true),
        make_buffer_spec(RB_RT_CLAMP, rb_tex_size as u64, false, true),
        make_buffer_spec(RB_RT_CLAMP_LESS, rb_tex_size as u64, false, true),
        make_buffer_spec(UAV_CS_CLIP_DEPTH, uav_bytes, false, false),
        make_buffer_spec(RB_CS_CLIP_DEPTH, uav_bytes, false, true),
        make_buffer_spec(UAV_CS_CLAMP_DEPTH, uav_bytes, false, false),
        make_buffer_spec(RB_CS_CLAMP_DEPTH, uav_bytes, false, true),
    ];
    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    let uploads: Vec<(u64, &[u8])> = vec![
        (VB_DEPTH_STRIPS, &vb_depth),
        (VB_CLAMP_QUADS, &vb_clamp),
        (VB_FULLSCREEN, &vb_fs),
    ];
    let readback_targets = vec![
        (RB_CS_SAMPLES, uav_bytes as usize),
        (RB_PS_DEPTH, rb_tex_size),
        (RB_RT_CLIP, rb_tex_size),
        (RB_RT_CLAMP, rb_tex_size),
        (RB_RT_CLAMP_LESS, rb_tex_size),
        (RB_CS_CLIP_DEPTH, uav_bytes as usize),
        (RB_CS_CLAMP_DEPTH, uav_bytes as usize),
    ];

    let mut gfx_psos = vec![pso_depth_only, pso_ps_sample, pso_clip_on];
    if caps.depth_clamp {
        gfx_psos.push(pso_clamp_always);
        gfx_psos.push(pso_clamp_less);
    }

    let mut cmds = vec![
        // Part A: render z=0.25 and z=0.75 into DEPTH_A (cleared to 1.0).
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(DEPTH_A, 0)),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DEPTH_A,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_DEPTH_STRIPS, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DEPTH_ONLY,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Initialize DEPTH_B to sentinel 0.125 so untouched rows verify sub-region copy.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: Vec::new(),
            dsv: Some(D3d12ExecRenderTarget::mip(DEPTH_B, 0)),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DEPTH_B,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 0.125,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: DEPTH_A,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: DEPTH_B,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_COPY_DEST,
        },
        // Copy top 24 rows from DEPTH_A into DEPTH_B.
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: DEPTH_B,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0, 0],
            src_id: DEPTH_A,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0, 0],
            extent: [w, 24, 1],
        },
        // Sample DEPTH_B in cs_6_6.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: DEPTH_B,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_SAMPLE_DEPTH,
            bindings: vec![
                tex_srv_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    cs_tex_b,
                    DEPTH_B,
                    DXGI_FORMAT_R32_FLOAT,
                    1,
                ),
                point_clamp_sampler_slot(SHADER_STAGE_COMPUTE_BIT, cs_samp_b),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    cs_uav_b,
                    4,
                    UAV_CS_SAMPLES,
                    uav_bytes,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_CS_SAMPLES,
            dst_offset: 0,
            src_id: UAV_CS_SAMPLES,
            src_offset: 0,
            num_bytes: uav_bytes,
        },
        // Sample DEPTH_B in ps_6_6.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: DEPTH_B,
            before: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_PS_DEPTH, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_PS_DEPTH,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_FULLSCREEN, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_PS_SAMPLE_DEPTH,
            bindings: vec![tex_srv_slot(
                SHADER_STAGE_PIXEL_BIT,
                ps_tex_b,
                DEPTH_B,
                DXGI_FORMAT_R32_FLOAT,
                1,
            )],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_PS_DEPTH,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: RT_PS_DEPTH,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Part B1: depth_clip_enable = true (depth_clamp_enable = false) clips z=-0.5 and z=1.5.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_CLIP, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(DEPTH_CLIP, 0)),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_CLIP,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: DEPTH_CLIP,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH,
            depth: 0.5,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_CLAMP_QUADS, 0, 28)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_CLIP_ON,
            bindings: Vec::new(),
            vertex_count: 12,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_RT_CLIP,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: RT_CLIP,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: DEPTH_CLIP,
            before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_SAMPLE_DEPTH,
            bindings: vec![
                tex_srv_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    cs_tex_b,
                    DEPTH_CLIP,
                    DXGI_FORMAT_R32_FLOAT,
                    1,
                ),
                point_clamp_sampler_slot(SHADER_STAGE_COMPUTE_BIT, cs_samp_b),
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    cs_uav_b,
                    4,
                    UAV_CS_CLIP_DEPTH,
                    uav_bytes,
                ),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_CS_CLIP_DEPTH,
            dst_offset: 0,
            src_id: UAV_CS_CLIP_DEPTH,
            src_offset: 0,
            num_bytes: uav_bytes,
        },
    ];

    if caps.depth_clamp {
        cmds.extend([
            // Part B2: depth_clip_enable = false (depth_clamp_enable = true), ALWAYS.
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_CLAMP, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(DEPTH_CLAMP, 0)),
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_CLAMP,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: DEPTH_CLAMP,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: D3D12_CLEAR_FLAG_DEPTH,
                depth: 0.5,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(VB_CLAMP_QUADS, 0, 28)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLAMP_ON_ALWAYS,
                bindings: Vec::new(),
                vertex_count: 12,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_RT_CLAMP,
                dst_offset: 0,
                row_pitch,
                width: w,
                height: h,
                src_tex_id: RT_CLAMP,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: DEPTH_CLAMP,
                before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
                after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            },
            D3d12ExecCommand::Dispatch {
                pso_id: PSO_CS_SAMPLE_DEPTH,
                bindings: vec![
                    tex_srv_slot(
                        SHADER_STAGE_COMPUTE_BIT,
                        cs_tex_b,
                        DEPTH_CLAMP,
                        DXGI_FORMAT_R32_FLOAT,
                        1,
                    ),
                    point_clamp_sampler_slot(SHADER_STAGE_COMPUTE_BIT, cs_samp_b),
                    storage_slot(
                        SHADER_STAGE_COMPUTE_BIT,
                        cs_uav_b,
                        4,
                        UAV_CS_CLAMP_DEPTH,
                        uav_bytes,
                    ),
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: RB_CS_CLAMP_DEPTH,
                dst_offset: 0,
                src_id: UAV_CS_CLAMP_DEPTH,
                src_offset: 0,
                num_bytes: uav_bytes,
            },
            // Part B3: depth_clamp_enable = true with LESS vs initial depth 0.5.
            // z=-0.5 clamped to 0.0 passes (< 0.5); z=1.5 clamped to 1.0 fails.
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(RT_CLAMP_LESS, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(DEPTH_CLAMP_LESS, 0)),
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: RT_CLAMP_LESS,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 0.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: DEPTH_CLAMP_LESS,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: D3D12_CLEAR_FLAG_DEPTH,
                depth: 0.5,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_CLAMP_ON_LESS,
                bindings: Vec::new(),
                vertex_count: 12,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_RT_CLAMP_LESS,
                dst_offset: 0,
                row_pitch,
                width: w,
                height: h,
                src_tex_id: RT_CLAMP_LESS,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
    }

    let result = exec
        .execute_batch(
            &resources,
            &uploads,
            &readback_targets,
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute_batch depthcopy/clamp");

    // Verify Part A: cs_6_6 readback of copied D32_FLOAT texture.
    let cs_buf = find_rb(&result.readback_buffers, RB_CS_SAMPLES);
    let cs_vals: Vec<f32> = (0..8)
        .map(|i| f32::from_le_bytes(cs_buf[i * 4..i * 4 + 4].try_into().unwrap()))
        .collect();
    let expected_a = [0.25f32, 0.75, 1.0, 0.125];
    for (i, &exp) in expected_a.iter().enumerate() {
        assert!(
            (cs_vals[i] - exp).abs() <= 1e-4,
            "cs_6_6 Load[{i}] got={} exp={exp}",
            cs_vals[i]
        );
        assert!(
            (cs_vals[i + 4] - exp).abs() <= 1e-4,
            "cs_6_6 SampleLevel[{i}] got={} exp={exp}",
            cs_vals[i + 4]
        );
    }

    // Verify Part A: ps_6_6 readback of copied D32_FLOAT texture.
    let ps_buf = find_rb(&result.readback_buffers, RB_PS_DEPTH);
    for &(x, y, exp) in &[
        (6u32, 10u32, 0.25f32),
        (18, 10, 0.75),
        (28, 10, 1.0),
        (6, 28, 0.125),
    ] {
        let got = read_f32_px(ps_buf, row_pitch, x, y);
        assert!(
            (got - exp).abs() <= 1e-4,
            "ps_6_6 depth copy at ({x},{y}): got={got} exp={exp}"
        );
    }

    // Verify Part B1: depth_clip_enable = true clips both z=-0.5 and z=1.5.
    let clip_rt = find_rb(&result.readback_buffers, RB_RT_CLIP);
    assert_eq!(
        read_rgba8_px(clip_rt, row_pitch, 8, 16),
        [0, 0, 0, 0],
        "clip ON: z=-0.5 quad must be clipped"
    );
    assert_eq!(
        read_rgba8_px(clip_rt, row_pitch, 24, 16),
        [0, 0, 0, 0],
        "clip ON: z=1.5 quad must be clipped"
    );
    let clip_d = find_rb(&result.readback_buffers, RB_CS_CLIP_DEPTH);
    let clip_d0 = f32::from_le_bytes(clip_d[0..4].try_into().unwrap());
    let clip_d1 = f32::from_le_bytes(clip_d[4..8].try_into().unwrap());
    assert!(
        (clip_d0 - 0.5).abs() <= 1e-4,
        "clip ON depth left={clip_d0}"
    );
    assert!(
        (clip_d1 - 0.5).abs() <= 1e-4,
        "clip ON depth right={clip_d1}"
    );

    // Verify Part B2 & B3: depth_clip_enable = false (depth clamp enabled).
    if caps.depth_clamp {
        let clamp_rt = find_rb(&result.readback_buffers, RB_RT_CLAMP);
        assert_eq!(
            read_rgba8_px(clamp_rt, row_pitch, 8, 16),
            [255, 0, 0, 255],
            "clamp ON (ALWAYS): z=-0.5 quad must survive"
        );
        assert_eq!(
            read_rgba8_px(clamp_rt, row_pitch, 24, 16),
            [0, 0, 255, 255],
            "clamp ON (ALWAYS): z=1.5 quad must survive"
        );
        assert_eq!(
            read_rgba8_px(clamp_rt, row_pitch, 16, 16),
            [0, 0, 0, 0],
            "clamp ON (ALWAYS): center gap must remain empty"
        );

        let clamp_d = find_rb(&result.readback_buffers, RB_CS_CLAMP_DEPTH);
        let d_left = f32::from_le_bytes(clamp_d[0..4].try_into().unwrap());
        let d_right = f32::from_le_bytes(clamp_d[4..8].try_into().unwrap());
        assert!(
            (d_left - 0.0).abs() <= 1e-4,
            "clamp ON: z=-0.5 must clamp to 0.0, got={d_left}"
        );
        assert!(
            (d_right - 1.0).abs() <= 1e-4,
            "clamp ON: z=1.5 must clamp to 1.0, got={d_right}"
        );

        let clamp_less_rt = find_rb(&result.readback_buffers, RB_RT_CLAMP_LESS);
        assert_eq!(
            read_rgba8_px(clamp_less_rt, row_pitch, 8, 16),
            [255, 0, 0, 255],
            "clamp ON (LESS vs 0.5): z=-0.5 clamped to 0.0 must pass"
        );
        assert_eq!(
            read_rgba8_px(clamp_less_rt, row_pitch, 24, 16),
            [0, 0, 0, 0],
            "clamp ON (LESS vs 0.5): z=1.5 clamped to 1.0 must fail depth test"
        );
    }

    eprintln!(
        "[entry544] depthcopy_clamp OK on `{}`: cs_vals={cs_vals:?} depth_clamp={}",
        caps.device_name, caps.depth_clamp
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry544_byteaddress_and_f16_bitcast_math_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("bab_math") else {
        return;
    };

    const SRV_SRC: u64 = 5001;
    const UAV_CS_DST: u64 = 5002;
    const UAV_PS_DST: u64 = 5003;
    const RB_CS_DST: u64 = 5004;
    const RB_PS_DST: u64 = 5005;
    const RT_PS_OUT: u64 = 5006;
    const RB_PS_RT: u64 = 5007;
    const VB_FS: u64 = 5008;

    const PSO_CS_BAB: u64 = 6001;
    const PSO_PS_BAB: u64 = 6002;

    // 16 deterministic 32-bit words (64 bytes) covering raw bit patterns, exact floats,
    // exact binary16 values, exact powers of two for rcp/rsqrt, and mad operands.
    let src_words: [u32; 16] = [
        0xDEAD_BEEF,
        1.5f32.to_bits(),
        (-2.25f32).to_bits(),
        0.5f32.to_bits(),
        4.0f32.to_bits(),
        16.0f32.to_bits(),
        0.25f32.to_bits(),
        (-2.5f32).to_bits(),
        1.0f32.to_bits(),
        65504.0f32.to_bits(),
        2.0f32.to_bits(),
        3.0f32.to_bits(),
        8.0f32.to_bits(),
        0.0f32.to_bits(),
        (-0.0f32).to_bits(),
        0x1234_5678,
    ];
    let mut src_bytes = Vec::with_capacity(src_words.len() * 4);
    push_u32s(&mut src_bytes, &src_words);

    // Output layout: 24 x u32 = 96 bytes written with Store/Store2/Store3/Store4.
    let dst_bytes = 24 * 4u64;

    let bab_body = r#"
    uint w1 = g_src.Load(0u);
    uint2 w2 = g_src.Load2(4u);
    uint3 w3 = g_src.Load3(12u);
    uint4 w4 = g_src.Load4(24u);

    float4 fv = asfloat(w4);
    int4 iv = asint(fv);
    uint4 uv = asuint(fv);

    uint h0 = f32tof16(asfloat(g_src.Load(32u)));      // 1.0  -> 0x3C00
    uint h1 = f32tof16(asfloat(g_src.Load(28u)));      // -2.5 -> 0xC100
    uint h2 = f32tof16(asfloat(g_src.Load(12u)));      // 0.5  -> 0x3800
    uint h3 = f32tof16(asfloat(g_src.Load(36u)));      // 65504.0 -> 0x7BFF

    float f_h0 = f16tof32(h0);
    float f_h1 = f16tof32(h1);
    float f_h2 = f16tof32(h2);
    float f_h3 = f16tof32(h3);

    float3 m = mad(asfloat(g_src.Load3(40u)), float3(2.0, 3.0, 0.5), float3(1.0, -1.0, 0.25));
    float2 rcp_v = rcp(float2(asfloat(g_src.Load(16u)), asfloat(g_src.Load(48u))));
    float2 rsq_v = rsqrt(float2(asfloat(g_src.Load(16u)), asfloat(g_src.Load(20u))));

    g_dst.Store(0u, w1 ^ asuint(iv.x));
    g_dst.Store2(4u, w2);
    g_dst.Store3(12u, w3);
    g_dst.Store4(24u, uv);
    g_dst.Store4(40u, uint4(h0, h1, h2, h3));
    g_dst.Store4(56u, asuint(float4(f_h0, f_h1, f_h2, f_h3)));
    g_dst.Store3(72u, asuint(m));
    g_dst.Store2(84u, asuint(rcp_v));
    g_dst.Store(92u, asuint(rsq_v.x + rsq_v.y));
"#;

    let cs_src = format!(
        r#"
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
{bab_body}
}}
"#
    );
    let vs_src = r#"
float4 main(float2 pos : POSITION) : SV_Position {
    return float4(pos, 0.5, 1.0);
}
"#;
    let ps_src = format!(
        r#"
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

float4 main(float4 pos : SV_Position) : SV_Target {{
{bab_body}
    return float4(f_h0, f_h1, rcp_v.x, rsq_v.x + rsq_v.y);
}}
"#
    );

    let (cs_spv, cs_bindings) = compile_hlsl_opt("e544_cs_bab", &cs_src, "main", "cs_6_6", 0);
    let (vs_spv, _) = compile_hlsl_opt("e544_vs_bab", vs_src, "main", "vs_6_6", 0);
    let (ps_spv, ps_bindings) = compile_hlsl_opt(
        "e544_ps_bab",
        &ps_src,
        "main",
        "ps_6_6",
        PS_SPIRV_BINDING_OFFSET,
    );

    let cs_srv_b = find_binding(&cs_bindings, 2, 0, 0);
    let cs_uav_b = find_binding(&cs_bindings, 4, 0, 0);
    let ps_srv_b = find_binding(&ps_bindings, 2, 0, 0);
    let ps_uav_b = find_binding(&ps_bindings, 4, 0, 0);

    // 1x1 fullscreen quad covering exactly pixel (0, 0).
    let mut vb_fs = Vec::new();
    push_f32s(
        &mut vb_fs,
        &[
            -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0,
        ],
    );

    let row_pitch = align_up_u32(16, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let rt_rb_size = row_pitch as usize;

    let resources = vec![
        make_buffer_spec(SRV_SRC, src_bytes.len() as u64, true, false),
        make_buffer_spec(UAV_CS_DST, dst_bytes, false, false),
        make_buffer_spec(UAV_PS_DST, dst_bytes, false, false),
        make_buffer_spec(RB_CS_DST, dst_bytes, false, true),
        make_buffer_spec(RB_PS_DST, dst_bytes, false, true),
        make_tex2d_spec(
            RT_PS_OUT,
            1,
            1,
            1,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            false,
            true,
        ),
        make_buffer_spec(RB_PS_RT, rt_rb_size as u64, false, true),
        make_buffer_spec(VB_FS, vb_fs.len() as u64, true, false),
    ];
    let all_ids: Vec<u64> = resources.iter().map(|r| r.id).collect();
    let uploads: Vec<(u64, &[u8])> = vec![(SRV_SRC, &src_bytes), (VB_FS, &vb_fs)];
    let readback_targets = vec![
        (RB_CS_DST, dst_bytes as usize),
        (RB_PS_DST, dst_bytes as usize),
        (RB_PS_RT, rt_rb_size),
    ];

    let cmp_psos = vec![D3d12ExecComputePsoSpec {
        id: PSO_CS_BAB,
        cs_spirv: cs_spv,
        bindings: cs_bindings,
    }];
    let gfx_psos = vec![default_gfx_pso(
        PSO_PS_BAB,
        vs_spv,
        Some(ps_spv),
        ps_bindings,
        vec![("POSITION".to_string(), 0, 0)],
        vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        0,
    )];

    let cmds = vec![
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_BAB,
            bindings: vec![
                storage_slot(
                    SHADER_STAGE_COMPUTE_BIT,
                    cs_srv_b,
                    2,
                    SRV_SRC,
                    src_bytes.len() as u64,
                ),
                storage_slot(SHADER_STAGE_COMPUTE_BIT, cs_uav_b, 4, UAV_CS_DST, dst_bytes),
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_CS_DST,
            dst_offset: 0,
            src_id: UAV_CS_DST,
            src_offset: 0,
            num_bytes: dst_bytes,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(RT_PS_OUT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_PS_OUT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 0.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 1, 1]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(VB_FS, 0, 8)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_PS_BAB,
            bindings: vec![
                storage_slot(
                    SHADER_STAGE_PIXEL_BIT,
                    ps_srv_b,
                    2,
                    SRV_SRC,
                    src_bytes.len() as u64,
                ),
                storage_slot(SHADER_STAGE_PIXEL_BIT, ps_uav_b, 4, UAV_PS_DST, dst_bytes),
            ],
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: RB_PS_DST,
            dst_offset: 0,
            src_id: UAV_PS_DST,
            src_offset: 0,
            num_bytes: dst_bytes,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_PS_RT,
            dst_offset: 0,
            row_pitch,
            width: 1,
            height: 1,
            src_tex_id: RT_PS_OUT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let result = exec
        .execute_batch(
            &resources,
            &uploads,
            &readback_targets,
            &gfx_psos,
            &cmp_psos,
            &cmds,
            None,
        )
        .expect("execute_batch bab_math");

    let expected_words: [u32; 24] = [
        // Store(0): w1 ^ asuint(asint(0.25))
        src_words[0] ^ src_words[6],
        // Store2(4): w2
        src_words[1],
        src_words[2],
        // Store3(12): w3
        src_words[3],
        src_words[4],
        src_words[5],
        // Store4(24): w4
        src_words[6],
        src_words[7],
        src_words[8],
        src_words[9],
        // Store4(40): f32tof16(1.0, -2.5, 0.5, 65504.0)
        0x3C00,
        0xC100,
        0x3800,
        0x7BFF,
        // Store4(56): f16tof32 back to f32
        1.0f32.to_bits(),
        (-2.5f32).to_bits(),
        0.5f32.to_bits(),
        65504.0f32.to_bits(),
        // Store3(72): mad((2.0, 3.0, 8.0), (2.0, 3.0, 0.5), (1.0, -1.0, 0.25)) = (5.0, 8.0, 4.25)
        5.0f32.to_bits(),
        8.0f32.to_bits(),
        4.25f32.to_bits(),
        // Store2(84): rcp(4.0, 8.0) = (0.25, 0.125)
        0.25f32.to_bits(),
        0.125f32.to_bits(),
        // Store(92): rsqrt(4.0) + rsqrt(16.0) = 0.5 + 0.25 = 0.75
        0.75f32.to_bits(),
    ];

    for (stage, rb_id) in [("cs_6_6", RB_CS_DST), ("ps_6_6", RB_PS_DST)] {
        let bytes = find_rb(&result.readback_buffers, rb_id);
        for (i, &exp) in expected_words.iter().enumerate() {
            let got = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(
                got,
                exp,
                "{stage} BAB word[{i}]: got=0x{got:08x} ({}) exp=0x{exp:08x} ({})",
                f32::from_bits(got),
                f32::from_bits(exp)
            );
        }
    }

    let rt_px = read_vec4_f32(find_rb(&result.readback_buffers, RB_PS_RT), 0);
    assert_eq!(rt_px, [1.0, -2.5, 0.25, 0.75], "ps_6_6 RTV bit-exact check");

    eprintln!(
        "[entry544] bab_math OK on `{}`: 24/24 bit-exact words on cs_6_6 and ps_6_6, rt={rt_px:?}",
        caps.device_name
    );

    assert_zero_leaks(&mut exec, &all_ids);
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
