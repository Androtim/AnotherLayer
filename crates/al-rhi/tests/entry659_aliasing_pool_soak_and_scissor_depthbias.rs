//! Entry #659: Live dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe):
//! 1. Placed-resource heap aliasing with explicit `AliasingBarrier`s: creates one GPU heap
//!    (`CreateHeap`), places three overlapping `Texture2D` targets A (`128x128 RGBA8_UNORM`),
//!    B (`256x64 RGBA8_UNORM`), and C (`64x64 RGBA16_FLOAT`) at offset 0, renders + reads back
//!    exact pixels from A, emits an aliasing barrier to B, clears + renders + reads back exact
//!    pixels from B, emits an aliasing barrier to C, clears + renders + reads back exact FP16
//!    pixels from C, repeats across 4 cycles verifying zero hardware VRAM growth, and verifies
//!    zero leaked bytes/slabs/resources on teardown.
//! 2. 64-iteration mixed-size slab-pool recycle and eviction soak: runs 16 waves x 4 iterations
//!    (64 total) allocating, uploading, copying, sampling into a checkpoint RT, verifying exact
//!    per-iteration quadrant samples, and destroying mixed-size textures (`64x64`, `256x256`,
//!    `512x512`) and aligned upload buffers, with standby recycle/reuse telemetry checks, a
//!    mid-soak pressure trim eviction check, and strict zero-leak teardown
//!    (`active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0 tracked=0 recycled=(0, 0)`).
//! 3. 4-quadrant multi-scissor clipping and hardware depth-bias coplanar Z-resolution:
//!    verifies exact clipped vs background borders across all 4096 pixels for both sequential
//!    4-scissor fullscreen-quad draws and single-draw 4-viewport / 4-scissor GS routing, plus
//!    coplanar Z-resolution comparing positive vs negative vs zero `DepthBias` (both dynamic
//!    `SetDepthBias` and static PSO `depth_bias`) across all 1024 pixels with zero leaks.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ExecUploadSlice, D3d12VkExecutor, PS_SPIRV_BINDING_OFFSET,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, GraphicsDevice, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, shift_spirv_bindings, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_FILTER_MIN_MAG_MIP_POINT: u32 = 0x0;
const D3D12_TEXTURE_ADDRESS_MODE_CLAMP: u32 = 3;
const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;
const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

const SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
const SHADER_STAGE_PIXEL_BIT: u32 = 0x10;

const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x0000_0004;
const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x0000_0010;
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
    let base = if cfg!(windows) && Path::new(r"D:\AnotherLayer-cache\tmp").exists() {
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry659")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry659_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, bool, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry659 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    let is_software = !info.is_discrete
        && (name.to_ascii_lowercase().contains("llvmpipe")
            || name.to_ascii_lowercase().contains("lavapipe")
            || name.to_ascii_lowercase().contains("swiftshader"));
    eprintln!(
        "[entry659] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} discrete={} is_software={is_software}",
        info.vendor_id, info.device_id, info.is_discrete,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, name, is_software, cache_dir))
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

const fn align_up(val: u64, align: u64) -> u64 {
    let a = if align == 0 { 1 } else { align };
    val.div_ceil(a) * a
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
    placed_heap: Option<(u64, u64)>,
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
        placed_heap,
    }
}

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    gs_spirv: Option<Vec<u32>>,
    ps_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    rtv_format: u32,
    dsv_format: u32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
    depth_bias: i32,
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
        depth_bias,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write,
        depth_func,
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
        num_rts: 1,
        rtv_formats: [rtv_format, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    &readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
        .1
}

fn read_rgba8(buf: &[u8], row_pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * row_pitch + x as usize * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut e = -14i32;
        let mut f = frac;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f_exp = (e + 127) as u32;
        f32::from_bits((sign << 31) | (f_exp << 23) | (f << 13))
    } else if exp == 31 {
        f32::from_bits((sign << 31) | (0xFF << 23) | (frac << 13))
    } else {
        let f_exp = (exp - 15 + 127) as u32;
        f32::from_bits((sign << 31) | (f_exp << 23) | (frac << 13))
    }
}

fn read_rgba16f(buf: &[u8], row_pitch: usize, x: u32, y: u32) -> [f32; 4] {
    let off = y as usize * row_pitch + x as usize * 8;
    [
        f16_to_f32(u16::from_le_bytes([buf[off], buf[off + 1]])),
        f16_to_f32(u16::from_le_bytes([buf[off + 2], buf[off + 3]])),
        f16_to_f32(u16::from_le_bytes([buf[off + 4], buf[off + 5]])),
        f16_to_f32(u16::from_le_bytes([buf[off + 6], buf[off + 7]])),
    ]
}

fn float_words(vals: &[f32]) -> Vec<u32> {
    vals.iter().map(|f| f.to_bits()).collect()
}

fn tight_pressure_pair() -> (BudgetActuators, MemoryBudgetSnapshot) {
    let snap = MemoryBudgetSnapshot {
        used_bytes: 600 * 1024 * 1024,
        budget_bytes: 512 * 1024 * 1024,
        external_process_bytes: 0,
        timestamp_ns: 0,
    };
    let act = BudgetActuators {
        pressure_level: PressureLevel::Critical,
        smoothed_utilization: 1.17,
        throttle_factor: 1.0,
        transient_aliasing_bias: 1.0,
        idle_pool_retire_aggressiveness: 1.0,
        reported_budget_clamp_ratio: 0.75,
    };
    (act, snap)
}

fn cleanup_and_assert_zero_leaks(
    exec: &mut D3d12VkExecutor,
    heap_ids: &[u64],
    res_ids: &[u64],
    label: &str,
) {
    for &hid in heap_ids {
        exec.destroy_heap(hid);
    }
    for &rid in res_ids {
        exec.destroy_resource(rid);
    }
    exec.wait_all_pending_submissions()
        .expect("wait_all_pending_submissions");
    exec.retire_completed();

    let (standby_before_trim, _) = exec.recycled_slab_stats();
    if standby_before_trim > 0 {
        let (act, snap) = tight_pressure_pair();
        let _ = exec.trim_pools_under_pressure(&act, &snap);
    }
    if !res_ids.is_empty() {
        let _ = exec.evict_resources(res_ids);
    }

    let (mat_res, mat_heaps) = exec.materialized_ids();
    assert!(
        mat_res.is_empty() && mat_heaps.is_empty(),
        "{label}: expected empty materialized IDs, got res={mat_res:?} heaps={mat_heaps:?}"
    );
    let ring = exec.ring_retirement_stats();
    let tracked = exec.tracked_allocated_bytes();
    let recycled = exec.recycled_slab_stats();
    eprintln!(
        "[entry659 leaks] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
        ring.active_slab_count,
        ring.resident_slab_bytes,
        ring.pending_res_destroys,
        ring.pending_slab_retires,
        tracked,
    );
    assert_eq!(ring.active_slab_count, 0, "{label}: leaked active slabs");
    assert_eq!(ring.resident_slab_bytes, 0, "{label}: leaked slab bytes");
    assert_eq!(
        ring.pending_res_destroys, 0,
        "{label}: pending res destroys"
    );
    assert_eq!(
        ring.pending_slab_retires, 0,
        "{label}: pending slab retires"
    );
    assert_eq!(tracked, 0, "{label}: leaked tracked allocated bytes");
    assert_eq!(recycled, (0, 0), "{label}: leaked standby recycled slabs");
}

const RECT_COLOR_VS_HLSL: &str = r#"
cbuffer DrawRC : register(b0) {
    float4 gRect;   // (min_x, min_y, max_x, max_y) in NDC
    float4 gParams; // (z, 0, 0, 0)
    float4 gColor;
};
struct VsOut {
    float4 pos : SV_Position;
};
VsOut main(uint vid : SV_VertexID) {
    float2 uvs[6] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(0.0, 1.0),
        float2(1.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 1.0),
    };
    float2 uv = uvs[vid];
    float2 ndc = lerp(gRect.xy, gRect.zw, uv);
    VsOut o;
    o.pos = float4(ndc, gParams.x, 1.0);
    return o;
}
"#;

const SOLID_COLOR_PS_HLSL: &str = r#"
cbuffer DrawRC : register(b0) {
    float4 gRect;
    float4 gParams;
    float4 gColor;
};
float4 main() : SV_Target0 {
    return gColor;
}
"#;

fn draw_rect_cmd(
    pso_id: u64,
    vs_cb_bind: u32,
    ps_cb_bind: u32,
    rect_ndc: [f32; 4],
    z: f32,
    color: [f32; 4],
) -> D3d12ExecCommand {
    let words = float_words(&[
        rect_ndc[0],
        rect_ndc[1],
        rect_ndc[2],
        rect_ndc[3],
        z,
        0.0,
        0.0,
        0.0,
        color[0],
        color[1],
        color[2],
        color[3],
    ]);
    D3d12ExecCommand::DrawInstanced {
        pso_id,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: vs_cb_bind,
                kind: 0,
                stages: SHADER_STAGE_VERTEX_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants {
                    words: words.clone(),
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: ps_cb_bind,
                kind: 0,
                stages: SHADER_STAGE_PIXEL_BIT,
                payload: D3d12ExecResolvedBinding::InlineConstants { words },
            },
        ],
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    }
}

#[test]
fn test_entry659_placed_heap_aliasing_abc_and_zero_leak() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter, is_software, cache_dir)) = open_executor("aliasing_abc") else {
        return;
    };

    const HEAP_ID: u64 = 659_001;
    const TEX_A_ID: u64 = 659_101;
    const TEX_B_ID: u64 = 659_102;
    const TEX_C_ID: u64 = 659_103;
    const RB_A_ID: u64 = 659_201;
    const RB_B_ID: u64 = 659_202;
    const RB_C_ID: u64 = 659_203;
    const PSO_RGBA8_ID: u64 = 659_301;
    const PSO_RGBA16F_ID: u64 = 659_302;

    const A_W: u32 = 128;
    const A_H: u32 = 128;
    const B_W: u32 = 256;
    const B_H: u32 = 64;
    const C_W: u32 = 64;
    const C_H: u32 = 64;

    let a_kind = D3d12ExecResourceKind::Texture2D {
        width: A_W,
        height: A_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };
    let b_kind = D3d12ExecResourceKind::Texture2D {
        width: B_W,
        height: B_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };
    let c_kind = D3d12ExecResourceKind::Texture2D {
        width: C_W,
        height: C_H,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        is_depth: false,
        is_rtv: true,
    };

    let (a_sz, a_al) = exec
        .query_resource_allocation_info(&a_kind)
        .expect("alloc info A");
    let (b_sz, b_al) = exec
        .query_resource_allocation_info(&b_kind)
        .expect("alloc info B");
    let (c_sz, c_al) = exec
        .query_resource_allocation_info(&c_kind)
        .expect("alloc info C");

    let max_sz = a_sz.max(b_sz).max(c_sz);
    let max_al = a_al.max(b_al).max(c_al).max(65_536);
    let heap_size = align_up(max_sz, max_al);

    exec.create_heap(D3d12ExecHeapSpec {
        id: HEAP_ID,
        size_bytes: heap_size,
        host_visible: false,
    })
    .expect("create aliasing heap");

    let a_pitch = aligned_pitch(A_W * 4);
    let b_pitch = aligned_pitch(B_W * 4);
    let c_pitch = aligned_pitch(C_W * 8);
    let rb_a_bytes = (a_pitch * A_H) as usize;
    let rb_b_bytes = (b_pitch * B_H) as usize;
    let rb_c_bytes = (c_pitch * C_H) as usize;

    let resources = vec![
        make_tex2d_spec(
            TEX_A_ID,
            A_W,
            A_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            Some((HEAP_ID, 0)),
        ),
        make_tex2d_spec(
            TEX_B_ID,
            B_W,
            B_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            Some((HEAP_ID, 0)),
        ),
        make_tex2d_spec(
            TEX_C_ID,
            C_W,
            C_H,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            false,
            true,
            Some((HEAP_ID, 0)),
        ),
        make_buffer_spec(RB_A_ID, rb_a_bytes as u64, false, true),
        make_buffer_spec(RB_B_ID, rb_b_bytes as u64, false, true),
        make_buffer_spec(RB_C_ID, rb_c_bytes as u64, false, true),
    ];

    let (vs_spv, vs_binds) =
        compile_hlsl_opt("e659_alias_vs", RECT_COLOR_VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_binds) = compile_hlsl_opt(
        "e659_alias_ps",
        SOLID_COLOR_PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let vs_cb_bind = find_binding(&vs_binds, 0, 0);
    let ps_cb_bind = find_binding(&ps_binds, 0, 0);
    let merged_binds = merge_bindings(&[&vs_binds, &ps_binds]);

    let pso_rgba8 = make_gfx_pso(
        PSO_RGBA8_ID,
        vs_spv.clone(),
        None,
        ps_spv.clone(),
        merged_binds.clone(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
        0,
    );
    let pso_rgba16f = make_gfx_pso(
        PSO_RGBA16F_ID,
        vs_spv,
        None,
        ps_spv,
        merged_binds,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
        0,
    );

    const CYCLES: u32 = 4;
    let mut vram_after_cycle1: Option<u64> = None;
    let mut vram_after_last: Option<u64> = None;

    for cycle in 0..CYCLES {
        // Exact UNORM8 colors (multiples of 1/255 via exact u8 / 255.0 floats).
        let col_a_u8: [u8; 4] = [200u8.wrapping_add((cycle * 11) as u8), 40, 80, 255];
        let col_a_f = col_a_u8.map(|v| v as f32 / 255.0);
        let clear_b_u8: [u8; 4] = [16, 24, 32, 255];
        let clear_b_f = clear_b_u8.map(|v| v as f32 / 255.0);
        let col_b_u8: [u8; 4] = [32, 200u8.wrapping_add((cycle * 7) as u8), 96, 255];
        let col_b_f = col_b_u8.map(|v| v as f32 / 255.0);

        // Exact dyadic FP16 colors (zero rounding error in RGBA16_FLOAT).
        let clear_c_f: [f32; 4] = [0.0, 0.25, 0.5, 1.0];
        let col_c_f: [f32; 4] = [1.0, 0.5, (cycle as f32) * 0.25, 1.0];

        // Phase A: alias into A (from C on cycles > 0), render fullscreen color A, read back.
        let mut cmds_a = Vec::new();
        if cycle > 0 {
            cmds_a.push(D3d12ExecCommand::AliasingBarrier {
                before_id: TEX_C_ID,
                after_id: TEX_A_ID,
            });
        }
        cmds_a.extend([
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_A_ID,
                before: 0,
                after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: TEX_A_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(TEX_A_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, A_W as f32, A_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, A_W as i32, A_H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            draw_rect_cmd(
                PSO_RGBA8_ID,
                vs_cb_bind,
                ps_cb_bind,
                [-1.0, -1.0, 1.0, 1.0],
                0.5,
                col_a_f,
            ),
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_A_ID,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_A_ID,
                dst_offset: 0,
                row_pitch: a_pitch,
                width: A_W,
                height: A_H,
                src_tex_id: TEX_A_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);

        let out_a = exec
            .execute_batch(
                if cycle == 0 { &resources } else { &[] },
                &[],
                &[(RB_A_ID, rb_a_bytes)],
                if cycle == 0 {
                    std::slice::from_ref(&pso_rgba8)
                } else {
                    &[]
                },
                &[],
                &cmds_a,
                None,
            )
            .unwrap_or_else(|e| panic!("cycle {cycle} phase A failed: {e:?}"));
        let rb_a = find_rb(&out_a.readback_buffers, RB_A_ID);
        for y in 0..A_H {
            for x in 0..A_W {
                let got = read_rgba8(rb_a, a_pitch as usize, x, y);
                assert_eq!(got, col_a_u8, "cycle {cycle} A ({x},{y}) mismatch");
            }
        }

        // Phase B: explicit aliasing barrier A -> B at offset 0, clear B + render center quad B.
        let cmds_b = vec![
            D3d12ExecCommand::AliasingBarrier {
                before_id: TEX_A_ID,
                after_id: TEX_B_ID,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_B_ID,
                before: 0,
                after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: TEX_B_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: clear_b_f,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(TEX_B_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, B_W as f32, B_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, B_W as i32, B_H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            draw_rect_cmd(
                PSO_RGBA8_ID,
                vs_cb_bind,
                ps_cb_bind,
                [-0.5, -0.5, 0.5, 0.5],
                0.5,
                col_b_f,
            ),
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_B_ID,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_B_ID,
                dst_offset: 0,
                row_pitch: b_pitch,
                width: B_W,
                height: B_H,
                src_tex_id: TEX_B_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let out_b = exec
            .execute_batch(&[], &[], &[(RB_B_ID, rb_b_bytes)], &[], &[], &cmds_b, None)
            .unwrap_or_else(|e| panic!("cycle {cycle} phase B failed: {e:?}"));
        let rb_b = find_rb(&out_b.readback_buffers, RB_B_ID);
        for y in 0..B_H {
            for x in 0..B_W {
                let inside =
                    (B_W / 4..B_W * 3 / 4).contains(&x) && (B_H / 4..B_H * 3 / 4).contains(&y);
                let exp = if inside { col_b_u8 } else { clear_b_u8 };
                let got = read_rgba8(rb_b, b_pitch as usize, x, y);
                assert_eq!(
                    got, exp,
                    "cycle {cycle} B ({x},{y}) inside={inside} mismatch"
                );
            }
        }

        // Phase C: explicit aliasing barrier B -> C (different format RGBA16_FLOAT) at offset 0.
        let cmds_c = vec![
            D3d12ExecCommand::AliasingBarrier {
                before_id: TEX_B_ID,
                after_id: TEX_C_ID,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_C_ID,
                before: 0,
                after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: TEX_C_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: clear_c_f,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(TEX_C_ID, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, C_W as f32, C_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, C_W as i32, C_H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            draw_rect_cmd(
                PSO_RGBA16F_ID,
                vs_cb_bind,
                ps_cb_bind,
                [-0.5, -0.5, 0.5, 0.5],
                0.5,
                col_c_f,
            ),
            D3d12ExecCommand::ResourceBarrier {
                resource_id: TEX_C_ID,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: RB_C_ID,
                dst_offset: 0,
                row_pitch: c_pitch,
                width: C_W,
                height: C_H,
                src_tex_id: TEX_C_ID,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let out_c = exec
            .execute_batch(
                &[],
                &[],
                &[(RB_C_ID, rb_c_bytes)],
                if cycle == 0 {
                    std::slice::from_ref(&pso_rgba16f)
                } else {
                    &[]
                },
                &[],
                &cmds_c,
                None,
            )
            .unwrap_or_else(|e| panic!("cycle {cycle} phase C failed: {e:?}"));
        let rb_c = find_rb(&out_c.readback_buffers, RB_C_ID);
        for y in 0..C_H {
            for x in 0..C_W {
                let inside =
                    (C_W / 4..C_W * 3 / 4).contains(&x) && (C_H / 4..C_H * 3 / 4).contains(&y);
                let exp = if inside { col_c_f } else { clear_c_f };
                let got = read_rgba16f(rb_c, c_pitch as usize, x, y);
                assert_eq!(
                    got, exp,
                    "cycle {cycle} C ({x},{y}) inside={inside} mismatch"
                );
            }
        }

        if let Ok(snap) = exec.vulkan_device().query_memory_budget() {
            if cycle == 1 {
                vram_after_cycle1 = Some(snap.used_bytes);
            } else if cycle == CYCLES - 1 {
                vram_after_last = Some(snap.used_bytes);
            }
        }
    }

    let (bound, fallback) = exec.placed_stats();
    assert_eq!(
        bound, 3,
        "all 3 placed textures A/B/C must bind to the heap"
    );
    assert_eq!(fallback, 0, "zero placed fallbacks allowed");

    if let (Some(w), Some(l)) = (vram_after_cycle1, vram_after_last) {
        let growth = l.saturating_sub(w);
        eprintln!(
            "[entry659] {adapter} A->B->C aliasing VRAM: heap={heap_size} cycle1={w} cycle3={l} growth={growth} is_software={is_software}"
        );
        if !is_software {
            assert_eq!(
                growth, 0,
                "expected 0 bytes VRAM growth across aliasing cycles on hardware GPU"
            );
        }
    }

    cleanup_and_assert_zero_leaks(
        &mut exec,
        &[HEAP_ID],
        &[TEX_A_ID, TEX_B_ID, TEX_C_ID, RB_A_ID, RB_B_ID, RB_C_ID],
        "aliasing_abc",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!("[entry659] PASS placed heap aliasing A->B->C on {adapter}");
}

const SAMPLE_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    float2 uvs[6] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(0.0, 1.0),
        float2(1.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 1.0),
    };
    float2 uv = uvs[vid];
    VsOut o;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0);
    o.uv = uv;
    return o;
}
"#;

const SAMPLE_PS_HLSL: &str = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);
struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};
float4 main(VsOut inp) : SV_Target0 {
    return gTex.Sample(gSamp, inp.uv);
}
"#;

fn quadrant_color_for_iter(iter: u32, qx: u32, qy: u32) -> [u8; 4] {
    let q = qy * 2 + qx;
    let r = (iter.wrapping_mul(29).wrapping_add(q * 53).wrapping_add(17) & 0xFF) as u8;
    let g = (iter.wrapping_mul(41).wrapping_add(q * 71).wrapping_add(89) & 0xFF) as u8;
    let b = (iter.wrapping_mul(67).wrapping_add(q * 37).wrapping_add(149) & 0xFF) as u8;
    [r, g, b, 255]
}

fn build_quadrant_tex_bytes(dim: u32, pitch: u32, iter: u32) -> Vec<u8> {
    let mut bytes = vec![0u8; (pitch * dim) as usize];
    let half = dim / 2;
    for y in 0..dim {
        let qy = u32::from(y >= half);
        let row_off = (y * pitch) as usize;
        for x in 0..dim {
            let qx = u32::from(x >= half);
            let px = quadrant_color_for_iter(iter, qx, qy);
            let off = row_off + (x * 4) as usize;
            bytes[off..off + 4].copy_from_slice(&px);
        }
    }
    bytes
}

#[test]
fn test_entry659_64_iter_mixed_size_slab_pool_recycle_soak() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter, _is_software, cache_dir)) = open_executor("slab_soak_64") else {
        return;
    };

    const TOTAL_ITERS: u32 = 64;
    const WAVE_SIZE: u32 = 4;
    const NUM_WAVES: u32 = TOTAL_ITERS / WAVE_SIZE;
    const CKPT_DIM: u32 = 64;
    const CKPT_PITCH: u32 = aligned_pitch(CKPT_DIM * 4);
    const CKPT_BYTES: usize = (CKPT_PITCH * CKPT_DIM) as usize;
    const READBACK_ID: u64 = 659_900;
    const PSO_SAMPLE_ID: u64 = 659_910;

    let (vs_spv, _) = compile_hlsl_opt("e659_samp_vs", SAMPLE_VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_binds) = compile_hlsl_opt(
        "e659_samp_ps",
        SAMPLE_PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let tex_bind = find_binding(&ps_binds, 1, 0);
    let samp_bind = find_binding(&ps_binds, 3, 0);
    let pso = make_gfx_pso(
        PSO_SAMPLE_ID,
        vs_spv,
        None,
        ps_spv,
        ps_binds,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        0,
        false,
        false,
        D3D12_COMPARISON_FUNC_ALWAYS,
        0,
    );

    let readback_spec = make_buffer_spec(READBACK_ID, CKPT_BYTES as u64, false, true);
    let dims: [u32; 3] = [64, 256, 512];

    let mut observed_recycled_standby = false;
    let mut observed_recycled_reuse = false;
    let mut peak_active_slabs = 0usize;
    let mut mid_soak_reclaimed_slabs = 0usize;
    let mut live_wave_ids: Vec<u64> = Vec::new();
    let mut pso_registered = false;

    for wave in 0..NUM_WAVES {
        // Drain previous wave so emptied 4 MiB slabs park in standby for the next wave.
        for old_id in live_wave_ids.drain(..) {
            exec.destroy_resource(old_id);
        }
        if wave > 0 {
            exec.wait_all_pending_submissions()
                .expect("wait previous wave");
            exec.retire_completed();
        }

        // Mid-soak pressure eviction check right after wave 8 (32 iterations completed).
        if wave == NUM_WAVES / 2 {
            let (standby_mid, standby_mid_bytes) = exec.recycled_slab_stats();
            assert!(
                standby_mid > 0 && standby_mid_bytes > 0,
                "expected standby slabs before mid-soak eviction trim"
            );
            let (act, snap) = tight_pressure_pair();
            let trim = exec.trim_pools_under_pressure(&act, &snap);
            mid_soak_reclaimed_slabs = trim.reclaimed_slab_count;
            assert!(
                mid_soak_reclaimed_slabs >= standby_mid,
                "expected mid-soak trim to reclaim standby slabs: reclaimed={} standby={standby_mid}",
                mid_soak_reclaimed_slabs
            );
            assert_eq!(exec.recycled_slab_stats(), (0, 0));
            eprintln!(
                "[entry659] mid-soak trim after iter {}: reclaimed_slabs={} reclaimed_bytes={}",
                wave * WAVE_SIZE,
                trim.reclaimed_slab_count,
                trim.reclaimed_slab_bytes
            );
        }

        let (rec_before_wave, rec_bytes_before) = exec.recycled_slab_stats();
        if rec_before_wave > 0 {
            assert!(rec_bytes_before > 0);
            observed_recycled_standby = true;
        }

        for slot in 0..WAVE_SIZE {
            let iter = wave * WAVE_SIZE + slot;
            // Ensure every wave holds mixed 64x64, 256x256, and 512x512 resources simultaneously.
            let dim = dims[(iter as usize + slot as usize) % dims.len()];
            let pitch = aligned_pitch(dim * 4);
            let upload_bytes = build_quadrant_tex_bytes(dim, pitch, iter);
            let base_id = 660_000 + u64::from(iter) * 10;
            let upl_id = base_id;
            let tex_id = base_id + 1;
            let rt_id = base_id + 2;

            let mut resources = vec![
                make_buffer_spec(upl_id, upload_bytes.len() as u64, true, false),
                make_tex2d_spec(
                    tex_id,
                    dim,
                    dim,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    false,
                    false,
                    None,
                ),
                make_tex2d_spec(
                    rt_id,
                    CKPT_DIM,
                    CKPT_DIM,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    false,
                    true,
                    None,
                ),
            ];
            if !pso_registered {
                resources.push(readback_spec.clone());
            }

            let cmds = vec![
                D3d12ExecCommand::ResourceBarrier {
                    resource_id: tex_id,
                    before: 0,
                    after: D3D12_RESOURCE_STATE_COPY_DEST,
                },
                D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id: tex_id,
                    dst_mip: 0,
                    dst_array_slice: 0,
                    dst_x: 0,
                    dst_y: 0,
                    dst_z: 0,
                    src_buf_id: upl_id,
                    src_offset: 0,
                    row_pitch: pitch,
                    width: dim,
                    height: dim,
                    depth: 1,
                },
                D3d12ExecCommand::ResourceBarrier {
                    resource_id: tex_id,
                    before: D3D12_RESOURCE_STATE_COPY_DEST,
                    after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                },
                D3d12ExecCommand::ResourceBarrier {
                    resource_id: rt_id,
                    before: 0,
                    after: D3D12_RESOURCE_STATE_RENDER_TARGET,
                },
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[
                    0.0,
                    0.0,
                    CKPT_DIM as f32,
                    CKPT_DIM as f32,
                    0.0,
                    1.0,
                ]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, CKPT_DIM as i32, CKPT_DIM as i32]]),
                D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: PSO_SAMPLE_ID,
                    bindings: vec![
                        D3d12ExecBoundSlot {
                            spirv_binding: tex_bind,
                            kind: 1,
                            stages: SHADER_STAGE_PIXEL_BIT,
                            payload: D3d12ExecResolvedBinding::TextureSrv {
                                resource_id: tex_id,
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
                            spirv_binding: samp_bind,
                            kind: 3,
                            stages: SHADER_STAGE_PIXEL_BIT,
                            payload: D3d12ExecResolvedBinding::Sampler {
                                filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                                address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                                address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                                address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                                mip_lod_bias: 0.0,
                                max_anisotropy: 1,
                                comparison_func: 1,
                                border_color: 0,
                                custom_border_rgba: None,
                                min_lod: 0.0,
                                max_lod: 0.0,
                            },
                        },
                    ],
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::ResourceBarrier {
                    resource_id: rt_id,
                    before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                    after: D3D12_RESOURCE_STATE_COPY_SOURCE,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: READBACK_ID,
                    dst_offset: 0,
                    row_pitch: CKPT_PITCH,
                    width: CKPT_DIM,
                    height: CKPT_DIM,
                    src_tex_id: rt_id,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ];

            let psos = if pso_registered {
                &[][..]
            } else {
                pso_registered = true;
                std::slice::from_ref(&pso)
            };
            let res = exec
                .execute_batch_on_queue_slices(
                    D3d12ExecQueueKind::Direct,
                    &resources,
                    &[D3d12ExecUploadSlice {
                        res_id: upl_id,
                        offset: 0,
                        bytes: &upload_bytes,
                    }],
                    &[],
                    psos,
                    &[],
                    &cmds,
                    &[],
                    &[],
                    false,
                    None,
                )
                .unwrap_or_else(|e| panic!("iter {iter} (dim={dim}) failed: {e:?}"));

            if let Some(tv) = res.submitted_timeline_val {
                exec.wait_queue_timeline(res.submitted_queue_slot, tv)
                    .expect("wait iter timeline");
            }
            let rb = exec
                .readback_buffer_slice_nowait(READBACK_ID, 0, CKPT_BYTES)
                .expect("readback checkpoint RT");

            for (qx, qy, sx, sy) in [
                (0u32, 0u32, 16u32, 16u32),
                (1, 0, 48, 16),
                (0, 1, 16, 48),
                (1, 1, 48, 48),
            ] {
                let got = read_rgba8(&rb, CKPT_PITCH as usize, sx, sy);
                let exp = quadrant_color_for_iter(iter, qx, qy);
                assert_eq!(
                    got, exp,
                    "iter {iter} (wave {wave}, dim={dim}) quadrant ({qx},{qy}) checkpoint mismatch"
                );
            }

            live_wave_ids.extend_from_slice(&[upl_id, tex_id, rt_id]);
            peak_active_slabs =
                peak_active_slabs.max(exec.ring_retirement_stats().active_slab_count);
        }

        let (rec_after_wave, _) = exec.recycled_slab_stats();
        if rec_before_wave > 0 && rec_after_wave < rec_before_wave {
            observed_recycled_reuse = true;
        }
    }

    assert!(
        observed_recycled_standby,
        "expected emptied slabs to enter standby recycle pool during 64-iter soak"
    );
    assert!(
        observed_recycled_reuse,
        "expected subsequent waves to reuse standby recycled slabs during 64-iter soak"
    );
    assert!(
        mid_soak_reclaimed_slabs > 0,
        "expected mid-soak pressure trim to evict standby slabs"
    );
    assert!(
        peak_active_slabs <= 16,
        "expected bounded active slabs across 64 iterations, got peak={peak_active_slabs}"
    );

    live_wave_ids.push(READBACK_ID);
    cleanup_and_assert_zero_leaks(&mut exec, &[], &live_wave_ids, "slab_soak_64");
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry659] PASS 64-iter mixed-size slab-pool soak on {adapter}: peak_active_slabs={peak_active_slabs} mid_reclaimed={mid_soak_reclaimed_slabs}"
    );
}

const MV_VS_HLSL: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    nointerpolation uint vp_idx : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    uint tri = vid / 3;
    uint corner = vid % 3;
    float2 p = (corner == 0) ? float2(-1.0, -1.0)
             : (corner == 1) ? float2(3.0, -1.0)
                             : float2(-1.0, 3.0);
    VsOut o;
    o.pos = float4(p, 0.5, 1.0);
    o.vp_idx = tri;
    return o;
}
"#;

const MV_GS_HLSL: &str = r#"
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

const MV_PS_HLSL: &str = r#"
struct PSIn {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
};
float4 main(PSIn inp) : SV_Target0 {
    return inp.col;
}
"#;

fn expected_quadrant_scissor_px(
    x: u32,
    y: u32,
    scissors: &[[i32; 4]; 4],
    colors: &[[u8; 4]; 4],
    bg: [u8; 4],
) -> [u8; 4] {
    let xi = x as i32;
    let yi = y as i32;
    for (sc, col) in scissors.iter().zip(colors.iter()) {
        if xi >= sc[0] && xi < sc[2] && yi >= sc[1] && yi < sc[3] {
            return *col;
        }
    }
    bg
}

#[test]
fn test_entry659_4quadrant_multi_scissor_and_depth_bias_z_resolution() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter, _is_software, cache_dir)) = open_executor("scissor_depthbias")
    else {
        return;
    };

    let supports_mv_gs = exec.vulkan_device().supports_multi_viewport()
        && exec.vulkan_device().supports_geometry_shader();

    const SC_W: u32 = 64;
    const SC_H: u32 = 64;
    const SC_PITCH: u32 = aligned_pitch(SC_W * 4);
    const SC_BYTES: usize = (SC_PITCH * SC_H) as usize;

    const DB_W: u32 = 32;
    const DB_H: u32 = 32;
    const DB_PITCH: u32 = aligned_pitch(DB_W * 4);
    const DB_BYTES: usize = (DB_PITCH * DB_H) as usize;

    const ID_SC_RT: u64 = 659_501;
    const ID_SC_RB: u64 = 659_502;
    const ID_DB_RT: u64 = 659_503;
    const ID_DB_DSV: u64 = 659_504;
    const ID_DB_RB: u64 = 659_505;

    const PSO_SC_SEQ: u64 = 659_601;
    const PSO_SC_MV: u64 = 659_602;
    const PSO_DB_ZERO: u64 = 659_610;
    const PSO_DB_NEG: u64 = 659_611;
    const PSO_DB_POS: u64 = 659_612;

    let (vs_spv, vs_binds) =
        compile_hlsl_opt("e659_sc_vs", RECT_COLOR_VS_HLSL, "main", "vs_5_0", 0);
    let (ps_spv, ps_binds) = compile_hlsl_opt(
        "e659_sc_ps",
        SOLID_COLOR_PS_HLSL,
        "main",
        "ps_5_0",
        PS_SPIRV_BINDING_OFFSET,
    );
    let vs_cb_bind = find_binding(&vs_binds, 0, 0);
    let ps_cb_bind = find_binding(&ps_binds, 0, 0);
    let merged_binds = merge_bindings(&[&vs_binds, &ps_binds]);

    let resources = vec![
        make_tex2d_spec(
            ID_SC_RT,
            SC_W,
            SC_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            None,
        ),
        make_buffer_spec(ID_SC_RB, SC_BYTES as u64, false, true),
        make_tex2d_spec(
            ID_DB_RT,
            DB_W,
            DB_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            None,
        ),
        make_tex2d_spec(
            ID_DB_DSV,
            DB_W,
            DB_H,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
            None,
        ),
        make_buffer_spec(ID_DB_RB, DB_BYTES as u64, false, true),
    ];

    let mut psos = vec![
        make_gfx_pso(
            PSO_SC_SEQ,
            vs_spv.clone(),
            None,
            ps_spv.clone(),
            merged_binds.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
            0,
        ),
        make_gfx_pso(
            PSO_DB_ZERO,
            vs_spv.clone(),
            None,
            ps_spv.clone(),
            merged_binds.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
            true,
            true,
            D3D12_COMPARISON_FUNC_LESS,
            0,
        ),
        make_gfx_pso(
            PSO_DB_NEG,
            vs_spv.clone(),
            None,
            ps_spv.clone(),
            merged_binds.clone(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
            true,
            true,
            D3D12_COMPARISON_FUNC_LESS,
            -32,
        ),
        make_gfx_pso(
            PSO_DB_POS,
            vs_spv,
            None,
            ps_spv,
            merged_binds,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_D32_FLOAT,
            true,
            true,
            D3D12_COMPARISON_FUNC_LESS,
            32,
        ),
    ];

    if supports_mv_gs {
        let (mv_vs, _) = compile_hlsl_opt("e659_mv_vs", MV_VS_HLSL, "main", "vs_5_0", 0);
        let (mv_gs, _) = compile_hlsl_opt("e659_mv_gs", MV_GS_HLSL, "main", "gs_5_0", 0);
        let (mv_ps, _) = compile_hlsl_opt(
            "e659_mv_ps",
            MV_PS_HLSL,
            "main",
            "ps_5_0",
            PS_SPIRV_BINDING_OFFSET,
        );
        psos.push(make_gfx_pso(
            PSO_SC_MV,
            mv_vs,
            Some(mv_gs),
            mv_ps,
            Vec::new(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            0,
            false,
            false,
            D3D12_COMPARISON_FUNC_ALWAYS,
            0,
        ));
    }

    let bg_u8: [u8; 4] = [20, 30, 40, 255];
    let bg_f = bg_u8.map(|v| v as f32 / 255.0);
    let q_scissors: [[i32; 4]; 4] = [
        [4, 4, 28, 28],
        [36, 4, 60, 28],
        [4, 36, 28, 60],
        [36, 36, 60, 60],
    ];
    let q_colors_u8: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let q_colors_f: [[f32; 4]; 4] = q_colors_u8.map(|c| c.map(|v| v as f32 / 255.0));

    // Part A1: Sequential 4-quadrant scissor clipping on fullscreen quads.
    let mut cmds_sc_seq = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_SC_RT,
            before: 0,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_SC_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg_f,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_SC_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, SC_W as f32, SC_H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
    ];
    for i in 0..4 {
        cmds_sc_seq.push(D3d12ExecCommand::SetScissors(vec![q_scissors[i]]));
        cmds_sc_seq.push(draw_rect_cmd(
            PSO_SC_SEQ,
            vs_cb_bind,
            ps_cb_bind,
            [-1.0, -1.0, 1.0, 1.0],
            0.5,
            q_colors_f[i],
        ));
    }
    cmds_sc_seq.extend([
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_SC_RT,
            before: D3D12_RESOURCE_STATE_RENDER_TARGET,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_SC_RB,
            dst_offset: 0,
            row_pitch: SC_PITCH,
            width: SC_W,
            height: SC_H,
            src_tex_id: ID_SC_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ]);

    let out_sc_seq = exec
        .execute_batch(
            &resources,
            &[],
            &[(ID_SC_RB, SC_BYTES)],
            &psos,
            &[],
            &cmds_sc_seq,
            None,
        )
        .expect("sequential 4-scissor batch failed");
    let rb_sc_seq = find_rb(&out_sc_seq.readback_buffers, ID_SC_RB);
    for y in 0..SC_H {
        for x in 0..SC_W {
            let got = read_rgba8(rb_sc_seq, SC_PITCH as usize, x, y);
            let exp = expected_quadrant_scissor_px(x, y, &q_scissors, &q_colors_u8, bg_u8);
            assert_eq!(got, exp, "seq scissor ({x},{y}) mismatch");
        }
    }

    // Part A2: Single-draw 4-viewport + 4-scissor array via GS SV_ViewportArrayIndex.
    if supports_mv_gs {
        let cmds_sc_mv = vec![
            D3d12ExecCommand::ResourceBarrier {
                resource_id: ID_SC_RT,
                before: D3D12_RESOURCE_STATE_COPY_SOURCE,
                after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: ID_SC_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: bg_f,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(ID_SC_RT, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![
                [0.0, 0.0, 32.0, 32.0, 0.0, 1.0],
                [32.0, 0.0, 32.0, 32.0, 0.0, 1.0],
                [0.0, 32.0, 32.0, 32.0, 0.0, 1.0],
                [32.0, 32.0, 32.0, 32.0, 0.0, 1.0],
            ]),
            D3d12ExecCommand::SetScissors(q_scissors.to_vec()),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::DrawInstanced {
                pso_id: PSO_SC_MV,
                bindings: Vec::new(),
                vertex_count: 12,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: ID_SC_RT,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: ID_SC_RB,
                dst_offset: 0,
                row_pitch: SC_PITCH,
                width: SC_W,
                height: SC_H,
                src_tex_id: ID_SC_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let out_sc_mv = exec
            .execute_batch(
                &[],
                &[],
                &[(ID_SC_RB, SC_BYTES)],
                &[],
                &[],
                &cmds_sc_mv,
                None,
            )
            .expect("single-draw 4-viewport/4-scissor batch failed");
        let rb_sc_mv = find_rb(&out_sc_mv.readback_buffers, ID_SC_RB);
        for y in 0..SC_H {
            for x in 0..SC_W {
                let got = read_rgba8(rb_sc_mv, SC_PITCH as usize, x, y);
                let exp = expected_quadrant_scissor_px(x, y, &q_scissors, &q_colors_u8, bg_u8);
                assert_eq!(got, exp, "multi-vp/scissor ({x},{y}) mismatch");
            }
        }
    }

    // Part B: Coplanar depth-bias Z-resolution (both dynamic SetDepthBias and static PSO depth_bias).
    let green_u8: [u8; 4] = [0, 255, 0, 255];
    let blue_u8: [u8; 4] = [0, 0, 255, 255];
    let cyan_u8: [u8; 4] = [0, 255, 255, 255];
    let green_f = [0.0, 1.0, 0.0, 1.0];
    let red_f = [1.0, 0.0, 0.0, 1.0];
    let blue_f = [0.0, 0.0, 1.0, 1.0];
    let cyan_f = [0.0, 1.0, 1.0, 1.0];

    let run_db_case = |exec: &mut D3d12VkExecutor,
                       label: &str,
                       pso_first: u64,
                       dyn_first: Option<f32>,
                       col_first: [f32; 4],
                       pso_second: u64,
                       dyn_second: Option<f32>,
                       col_second: [f32; 4],
                       exp_u8: [u8; 4]| {
        let mut cmds = vec![
            D3d12ExecCommand::ResourceBarrier {
                resource_id: ID_DB_RT,
                before: 0,
                after: D3D12_RESOURCE_STATE_RENDER_TARGET,
            },
            D3d12ExecCommand::ResourceBarrier {
                resource_id: ID_DB_DSV,
                before: 0,
                after: D3D12_RESOURCE_STATE_DEPTH_WRITE,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: ID_DB_RT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: ID_DB_DSV,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(ID_DB_RT, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(ID_DB_DSV, 0)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, DB_W as f32, DB_H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, DB_W as i32, DB_H as i32]]),
            D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        ];
        if let Some(cf) = dyn_first {
            cmds.push(D3d12ExecCommand::SetDepthBias {
                constant_factor: cf,
                clamp: 0.0,
                slope_factor: 0.0,
            });
        }
        cmds.push(draw_rect_cmd(
            pso_first,
            vs_cb_bind,
            ps_cb_bind,
            [-1.0, -1.0, 1.0, 1.0],
            0.5,
            col_first,
        ));
        if let Some(cf) = dyn_second {
            cmds.push(D3d12ExecCommand::SetDepthBias {
                constant_factor: cf,
                clamp: 0.0,
                slope_factor: 0.0,
            });
        }
        cmds.push(draw_rect_cmd(
            pso_second,
            vs_cb_bind,
            ps_cb_bind,
            [-1.0, -1.0, 1.0, 1.0],
            0.5,
            col_second,
        ));
        cmds.extend([
            D3d12ExecCommand::ResourceBarrier {
                resource_id: ID_DB_RT,
                before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: ID_DB_RB,
                dst_offset: 0,
                row_pitch: DB_PITCH,
                width: DB_W,
                height: DB_H,
                src_tex_id: ID_DB_RT,
                src_mip: 0,
                src_array_slice: 0,
            },
        ]);
        let out = exec
            .execute_batch(&[], &[], &[(ID_DB_RB, DB_BYTES)], &[], &[], &cmds, None)
            .unwrap_or_else(|e| panic!("depth bias case `{label}` failed: {e:?}"));
        let rb = find_rb(&out.readback_buffers, ID_DB_RB);
        for y in 0..DB_H {
            for x in 0..DB_W {
                let got = read_rgba8(rb, DB_PITCH as usize, x, y);
                assert_eq!(got, exp_u8, "depth bias `{label}` ({x},{y}) mismatch");
            }
        }
    };

    // Dynamic SetDepthBias cases (all on PSO_DB_ZERO with static depth_bias = 0).
    run_db_case(
        &mut exec,
        "dyn_zero_vs_zero",
        PSO_DB_ZERO,
        Some(0.0),
        green_f,
        PSO_DB_ZERO,
        Some(0.0),
        red_f,
        green_u8,
    );
    run_db_case(
        &mut exec,
        "dyn_zero_vs_neg",
        PSO_DB_ZERO,
        Some(0.0),
        green_f,
        PSO_DB_ZERO,
        Some(-32.0),
        blue_f,
        blue_u8,
    );
    run_db_case(
        &mut exec,
        "dyn_zero_vs_pos",
        PSO_DB_ZERO,
        Some(0.0),
        green_f,
        PSO_DB_ZERO,
        Some(32.0),
        red_f,
        green_u8,
    );
    run_db_case(
        &mut exec,
        "dyn_pos_vs_zero",
        PSO_DB_ZERO,
        Some(32.0),
        red_f,
        PSO_DB_ZERO,
        Some(0.0),
        cyan_f,
        cyan_u8,
    );

    // Static PSO depth_bias cases (fresh executor state check: no SetDepthBias override).
    let mut static_exec = D3d12VkExecutor::new_with_cache_dir(
        VulkanDevice::new_best_hardware(None).expect("open static depth bias device"),
        &cache_dir,
    )
    .expect("create static depth bias executor");
    let static_res = vec![
        make_tex2d_spec(
            ID_DB_RT,
            DB_W,
            DB_H,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
            true,
            None,
        ),
        make_tex2d_spec(
            ID_DB_DSV,
            DB_W,
            DB_H,
            DXGI_FORMAT_D32_FLOAT,
            true,
            false,
            None,
        ),
        make_buffer_spec(ID_DB_RB, DB_BYTES as u64, false, true),
    ];
    let static_psos = vec![psos[1].clone(), psos[2].clone(), psos[3].clone()];
    static_exec
        .execute_batch(&static_res, &[], &[], &static_psos, &[], &[], None)
        .expect("register static depth bias PSOs");

    run_db_case(
        &mut static_exec,
        "static_zero_vs_neg",
        PSO_DB_ZERO,
        None,
        green_f,
        PSO_DB_NEG,
        None,
        blue_f,
        blue_u8,
    );
    run_db_case(
        &mut static_exec,
        "static_zero_vs_pos",
        PSO_DB_ZERO,
        None,
        green_f,
        PSO_DB_POS,
        None,
        red_f,
        green_u8,
    );
    run_db_case(
        &mut static_exec,
        "static_pos_vs_zero",
        PSO_DB_POS,
        None,
        red_f,
        PSO_DB_ZERO,
        None,
        cyan_f,
        cyan_u8,
    );

    cleanup_and_assert_zero_leaks(
        &mut static_exec,
        &[],
        &[ID_DB_RT, ID_DB_DSV, ID_DB_RB],
        "depth_bias_static",
    );
    drop(static_exec);

    cleanup_and_assert_zero_leaks(
        &mut exec,
        &[],
        &[ID_SC_RT, ID_SC_RB, ID_DB_RT, ID_DB_DSV, ID_DB_RB],
        "scissor_depthbias",
    );
    drop(exec);
    let _ = std::fs::remove_dir_all(&cache_dir);
    eprintln!(
        "[entry659] PASS 4-quadrant multi-scissor (mv_gs={supports_mv_gs}) and depth-bias Z-resolution on {adapter}"
    );
}
