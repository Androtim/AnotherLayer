//! Entry #687: Dual-adapter GPU verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. Geometry Shader layered rendering (`SV_RenderTargetArrayIndex` from `POINTLIST` expanding
//!    4 points into centered quads routed to slices `0..4` of a `32x32` `R8G8B8A8_UNORM`
//!    `Texture2DArray` RTV), verifying exact per-slice quad color and cleared background
//!    (`max_diff = 0`).
//! 2. Per-RT independent blending (`IndependentBlendEnable = true` across 4 `32x32`
//!    `R8G8B8A8_UNORM` MRTs plus partial `ColorWriteEnable = R | B` on RT3): disabled overwrite,
//!    additive `ONE + ONE`, `REV_SUBTRACT`, and `MAX` with `R | B` mask, verifying exact interior
//!    and untouched border RGBA across all 4 targets (`max_diff <= 1`).
//! 3. `ClearUnorderedAccessViewUint` (4-component pattern on `RWBuffer<uint>` plus sentinel
//!    `0xDEAD_BEEF` on `RWStructuredBuffer<uint>`) and `ClearUnorderedAccessViewFloat` on a
//!    `32x32` `R32G32B32A32_FLOAT` `RWTexture2D`, followed by compute filtering (`val % 3 == 0`)
//!    with atomic append counter (`InterlockedAdd`), `CopyBufferRegion` counter readback, and
//!    exact CPU-reference verification of the filtered list, count, cleared sentinel tail,
//!    4-component pattern tail, and all 1024 `RWTexture2D` pixels.
//! 4. Asserts zero-leak teardown (`active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0
//!    tracked=0 recycled=(0, 0)`) on all 3 tests on both adapters.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_spirv, validate_spirv, DxbcBindingKind, DxbcSpirvBinding, HlslCompileOptions,
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_BLEND_OP_REV_SUBTRACT: u32 = 3;
const D3D12_BLEND_OP_MAX: u32 = 5;

const D3D12_COLOR_WRITE_ENABLE_RED: u8 = 0x1;
const D3D12_COLOR_WRITE_ENABLE_BLUE: u8 = 0x4;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_RESOURCE_STATE_COMMON: u32 = 0x0;
const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

struct AdapterCaps {
    name: String,
    geometry_shader: bool,
    independent_blend: bool,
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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry687")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry687_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, AdapterCaps, PathBuf)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry687 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let caps = AdapterCaps {
        name: info.device_name.clone(),
        geometry_shader: vk_dev.supports_geometry_shader(),
        independent_blend: vk_dev.supports_independent_blend(),
    };
    eprintln!(
        "[entry687] {label}: adapter=`{}` vendor=0x{:04x} device=0x{:04x} gs={} indep_blend={}",
        caps.name, info.vendor_id, info.device_id, caps.geometry_shader, caps.independent_blend,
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

fn convert_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding,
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
    let words = compiled.spirv.words;
    validate_spirv(&words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {source_name}: {e:?}"));
    let (opt, _stats) = optimize_spirv_with_stats(words)
        .unwrap_or_else(|e| panic!("optimize_spirv_with_stats failed for {source_name}: {e:?}"));
    validate_spirv(&opt)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {source_name}: {e:?}"));
    (opt, convert_bindings(&compiled.bindings))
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

fn make_rtv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn make_rtv_array_spec(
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
            is_rtv: true,
        },
        placed_heap: None,
    }
}

fn make_uav_tex2d_spec(
    id: u64,
    width: u32,
    height: u32,
    dxgi_format: u32,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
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
    num_rts: u32,
    rtv_formats: [u32; 8],
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings: Vec::new(),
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
        num_rts,
        rtv_formats,
        dsv_format: 0,
    }
}

fn find_readback(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
}

fn sample_rgba(buf: &[u8], pitch: u32, x: u32, y: u32) -> [u8; 4] {
    let off = (y * pitch + x * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn sample_rgba32f_bits(buf: &[u8], pitch: u32, x: u32, y: u32) -> [u32; 4] {
    let off = (y * pitch + x * 16) as usize;
    let mut out = [0u32; 4];
    for (c, item) in out.iter_mut().enumerate() {
        let base = off + c * 4;
        *item = u32::from_le_bytes([buf[base], buf[base + 1], buf[base + 2], buf[base + 3]]);
    }
    out
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(
        bytes.len() % 4,
        0,
        "u32 buffer length must be multiple of 4"
    );
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_slice_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn max_channel_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    let mut max_d = 0u8;
    for c in 0..4 {
        max_d = max_d.max(a[c].abs_diff(b[c]));
    }
    max_d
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
        "[entry687 teardown] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={:?}",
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

#[test]
fn entry687_gs_layered_rendering_rt_array_4slices() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("gs_rtarray") else {
        return;
    };
    if !caps.geometry_shader {
        eprintln!(
            "[entry687 skip] gs_rtarray: adapter `{}` lacks geometryShader",
            caps.name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 32;
    const H: u32 = 32;
    const SLICES: u32 = 4;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    let bg: [u8; 4] = [10, 20, 30, 255];
    let bg_f32: [f32; 4] = bg.map(|c| f32::from(c) / 255.0);
    let slice_colors: [[u8; 4]; SLICES as usize] = [
        [220, 40, 40, 255],
        [40, 220, 60, 255],
        [50, 90, 240, 255],
        [240, 200, 30, 255],
    ];

    let vs_hlsl = r#"
struct VSOut {
    float4 pos : SV_Position;
    uint slice : TEXCOORD0;
};
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4(0.0, 0.0, 0.0, 1.0);
    o.slice = vid;
    return o;
}
"#;

    let gs_hlsl = r#"
struct GSIn {
    float4 pos : SV_Position;
    uint slice : TEXCOORD0;
};
struct GSOut {
    float4 pos : SV_Position;
    float4 col : TEXCOORD0;
    uint rt_idx : SV_RenderTargetArrayIndex;
};
[maxvertexcount(4)]
void main(point GSIn inp[1], inout TriangleStream<GSOut> stream) {
    uint s = inp[0].slice;
    float4 col;
    if (s == 0u) {
        col = float4(220.0 / 255.0, 40.0 / 255.0, 40.0 / 255.0, 1.0);
    } else if (s == 1u) {
        col = float4(40.0 / 255.0, 220.0 / 255.0, 60.0 / 255.0, 1.0);
    } else if (s == 2u) {
        col = float4(50.0 / 255.0, 90.0 / 255.0, 240.0 / 255.0, 1.0);
    } else {
        col = float4(240.0 / 255.0, 200.0 / 255.0, 30.0 / 255.0, 1.0);
    }

    GSOut o;
    o.col = col;
    o.rt_idx = s;

    o.pos = float4(-0.5, -0.5, 0.0, 1.0);
    stream.Append(o);
    o.pos = float4(0.5, -0.5, 0.0, 1.0);
    stream.Append(o);
    o.pos = float4(-0.5, 0.5, 0.0, 1.0);
    stream.Append(o);
    o.pos = float4(0.5, 0.5, 0.0, 1.0);
    stream.Append(o);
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

    let (vs_spv, _) = compile_hlsl_opt("e687_gs_vs.hlsl", vs_hlsl, "main", "vs_5_0");
    let (gs_spv, _) = compile_hlsl_opt("e687_gs_gs.hlsl", gs_hlsl, "main", "gs_5_0");
    let (ps_spv, _) = compile_hlsl_opt("e687_gs_ps.hlsl", ps_hlsl, "main", "ps_5_0");

    let mut rtv_formats = [0u32; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let pso = base_gfx_pso(687_100, vs_spv, Some(gs_spv), ps_spv, 1, rtv_formats);

    const RT_ARR_ID: u64 = 687_101;
    const RB_IDS: [u64; 4] = [687_110, 687_111, 687_112, 687_113];

    let mut resources = vec![make_rtv_array_spec(
        RT_ARR_ID,
        W,
        H,
        SLICES,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    )];
    let mut readback_reqs = Vec::with_capacity(SLICES as usize);
    for &rb_id in &RB_IDS {
        resources.push(make_buffer_spec(rb_id, rb_bytes, false, true));
        readback_reqs.push((rb_id, rb_bytes as usize));
    }

    let mut cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: RT_ARR_ID,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: SLICES,
            color: bg_f32,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget {
                resource_id: RT_ARR_ID,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: SLICES,
            }],
            dsv: None,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: pso.id,
            bindings: Vec::new(),
            vertex_count: SLICES,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    ];
    for (slice, &rb_id) in RB_IDS.iter().enumerate() {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_ARR_ID,
            src_mip: 0,
            src_array_slice: slice as u32,
        });
    }

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &readback_reqs,
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry687 gs_rtarray execute_batch_on_queue");

    let mut global_max_diff = 0u8;
    let mut interior_counts = [0usize; SLICES as usize];
    let mut bg_counts = [0usize; SLICES as usize];

    for (slice, &rb_id) in RB_IDS.iter().enumerate() {
        let data = find_readback(&res.readback_buffers, rb_id);
        let expected_quad = slice_colors[slice];
        for y in 0..H {
            for x in 0..W {
                let got = sample_rgba(data, pitch, x, y);
                let in_quad = (8..24).contains(&x) && (8..24).contains(&y);
                let expected = if in_quad {
                    interior_counts[slice] += 1;
                    expected_quad
                } else {
                    bg_counts[slice] += 1;
                    bg
                };
                let d = max_channel_diff(got, expected);
                global_max_diff = global_max_diff.max(d);
                assert_eq!(
                    got, expected,
                    "gs_rtarray slice {slice} ({x},{y}) mismatch: got={got:?} expected={expected:?}"
                );
            }
        }
    }

    assert_eq!(global_max_diff, 0, "gs_rtarray max_diff must be 0");
    assert_eq!(interior_counts, [256, 256, 256, 256]);
    assert_eq!(bg_counts, [768, 768, 768, 768]);

    eprintln!(
        "[entry687 pass] gs_rtarray on `{}`: slices={SLICES} interior_px={interior_counts:?} bg_px={bg_counts:?} max_diff={global_max_diff}",
        caps.name
    );

    let all_ids = [RT_ARR_ID, RB_IDS[0], RB_IDS[1], RB_IDS[2], RB_IDS[3]];
    cleanup_and_check_leaks(&mut exec, &all_ids, "gs_rtarray");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry687_mrt4_independent_blend_and_partial_write_mask() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("indep_blend") else {
        return;
    };
    if !caps.independent_blend {
        eprintln!(
            "[entry687 skip] indep_blend: adapter `{}` lacks independentBlend",
            caps.name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 32;
    const H: u32 = 32;
    let pitch = aligned_pitch(W * 4);
    let rb_bytes = u64::from(pitch) * u64::from(H);

    let clear_rgba: [u8; 4] = [100, 120, 140, 255];
    let clear_f32: [f32; 4] = clear_rgba.map(|c| f32::from(c) / 255.0);

    // Expected interior RGBA per RT:
    // RT0: blend disabled -> overwrite [40, 80, 100, 255]
    // RT1: ONE + ONE ADD -> [100+40, 120+80, 140+100, min(255, 255+255)] = [140, 200, 240, 255]
    // RT2: ONE + ONE REV_SUBTRACT (dst - src) -> [100-40, 120-80, 140-100, 255-255] = [60, 40, 40, 0]
    // RT3: ONE + ONE MAX with write_mask = R | B (0x5), src = [200, 10, 220, 10]
    //      -> R=max(100,200)=200, G=120(masked), B=max(140,220)=220, A=255(masked)
    let expected_interior: [[u8; 4]; 4] = [
        [40, 80, 100, 255],
        [140, 200, 240, 255],
        [60, 40, 40, 0],
        [200, 120, 220, 255],
    ];

    let vs_hlsl = r#"
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 corners[6] = {
        float2(-0.5, -0.5),
        float2( 0.5, -0.5),
        float2( 0.5,  0.5),
        float2(-0.5, -0.5),
        float2( 0.5,  0.5),
        float2(-0.5,  0.5),
    };
    return float4(corners[vid], 0.0, 1.0);
}
"#;

    let ps_hlsl = r#"
struct MRTOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};
MRTOut main(float4 pos : SV_Position) {
    MRTOut o;
    float4 src012 = float4(40.0 / 255.0, 80.0 / 255.0, 100.0 / 255.0, 1.0);
    o.rt0 = src012;
    o.rt1 = src012;
    o.rt2 = src012;
    o.rt3 = float4(200.0 / 255.0, 10.0 / 255.0, 220.0 / 255.0, 10.0 / 255.0);
    return o;
}
"#;

    let (vs_spv, _) = compile_hlsl_opt("e687_blend_vs.hlsl", vs_hlsl, "main", "vs_5_0");
    let (ps_spv, _) = compile_hlsl_opt("e687_blend_ps.hlsl", ps_hlsl, "main", "ps_5_0");

    let mut rtv_formats = [0u32; 8];
    for fmt in rtv_formats.iter_mut().take(4) {
        *fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
    }
    let mut pso = base_gfx_pso(687_200, vs_spv, None, ps_spv, 4, rtv_formats);

    // RT0: blend disabled, write all channels.
    pso.blend_enable[0] = false;
    pso.write_mask[0] = D3D12_COLOR_WRITE_ENABLE_ALL;

    // RT1: additive ONE + ONE.
    pso.blend_enable[1] = true;
    pso.src_blend[1] = D3D12_BLEND_ONE;
    pso.dst_blend[1] = D3D12_BLEND_ONE;
    pso.blend_op[1] = D3D12_BLEND_OP_ADD;
    pso.src_blend_alpha[1] = D3D12_BLEND_ONE;
    pso.dst_blend_alpha[1] = D3D12_BLEND_ONE;
    pso.blend_op_alpha[1] = D3D12_BLEND_OP_ADD;
    pso.write_mask[1] = D3D12_COLOR_WRITE_ENABLE_ALL;

    // RT2: REV_SUBTRACT (dst - src).
    pso.blend_enable[2] = true;
    pso.src_blend[2] = D3D12_BLEND_ONE;
    pso.dst_blend[2] = D3D12_BLEND_ONE;
    pso.blend_op[2] = D3D12_BLEND_OP_REV_SUBTRACT;
    pso.src_blend_alpha[2] = D3D12_BLEND_ONE;
    pso.dst_blend_alpha[2] = D3D12_BLEND_ONE;
    pso.blend_op_alpha[2] = D3D12_BLEND_OP_REV_SUBTRACT;
    pso.write_mask[2] = D3D12_COLOR_WRITE_ENABLE_ALL;

    // RT3: MAX with partial write mask R | B only.
    pso.blend_enable[3] = true;
    pso.src_blend[3] = D3D12_BLEND_ONE;
    pso.dst_blend[3] = D3D12_BLEND_ONE;
    pso.blend_op[3] = D3D12_BLEND_OP_MAX;
    pso.src_blend_alpha[3] = D3D12_BLEND_ONE;
    pso.dst_blend_alpha[3] = D3D12_BLEND_ONE;
    pso.blend_op_alpha[3] = D3D12_BLEND_OP_MAX;
    pso.write_mask[3] = D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_BLUE;

    const RT_IDS: [u64; 4] = [687_201, 687_202, 687_203, 687_204];
    const RB_IDS: [u64; 4] = [687_210, 687_211, 687_212, 687_213];

    let mut resources = Vec::with_capacity(8);
    let mut readback_reqs = Vec::with_capacity(4);
    for i in 0..4 {
        resources.push(make_rtv_spec(RT_IDS[i], W, H, DXGI_FORMAT_R8G8B8A8_UNORM));
        resources.push(make_buffer_spec(RB_IDS[i], rb_bytes, false, true));
        readback_reqs.push((RB_IDS[i], rb_bytes as usize));
    }

    let mut cmds = Vec::new();
    for &rt_id in &RT_IDS {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_f32,
            rects: Vec::new(),
        });
    }
    cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
    ]]));
    cmds.push(D3d12ExecCommand::SetScissors(vec![[
        0, 0, W as i32, H as i32,
    ]]));
    cmds.push(D3d12ExecCommand::SetTopology(
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    ));
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: RT_IDS
            .iter()
            .map(|&id| D3d12ExecRenderTarget::mip(id, 0))
            .collect(),
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: pso.id,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    for i in 0..4 {
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: RB_IDS[i],
            dst_offset: 0,
            row_pitch: pitch,
            width: W,
            height: H,
            src_tex_id: RT_IDS[i],
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &readback_reqs,
            &[pso],
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry687 indep_blend execute_batch_on_queue");

    let mut global_max_diff = 0u8;
    let mut interior_counts = [0usize; 4];
    let mut border_counts = [0usize; 4];

    for i in 0..4 {
        let data = find_readback(&res.readback_buffers, RB_IDS[i]);
        let exp_in = expected_interior[i];
        for y in 0..H {
            for x in 0..W {
                let got = sample_rgba(data, pitch, x, y);
                let in_quad = (8..24).contains(&x) && (8..24).contains(&y);
                let expected = if in_quad {
                    interior_counts[i] += 1;
                    exp_in
                } else {
                    border_counts[i] += 1;
                    clear_rgba
                };
                let d = max_channel_diff(got, expected);
                global_max_diff = global_max_diff.max(d);
                assert!(
                    d <= 1,
                    "indep_blend RT{i} ({x},{y}) mismatch: got={got:?} expected={expected:?} diff={d}"
                );
            }
        }
    }

    assert_eq!(interior_counts, [256, 256, 256, 256]);
    assert_eq!(border_counts, [768, 768, 768, 768]);

    eprintln!(
        "[entry687 pass] indep_blend on `{}`: rt0={:?} rt1={:?} rt2={:?} rt3={:?} border={:?} interior_px={interior_counts:?} border_px={border_counts:?} max_diff={global_max_diff}",
        caps.name,
        expected_interior[0],
        expected_interior[1],
        expected_interior[2],
        expected_interior[3],
        clear_rgba,
    );

    let all_ids = [
        RT_IDS[0], RT_IDS[1], RT_IDS[2], RT_IDS[3], RB_IDS[0], RB_IDS[1], RB_IDS[2], RB_IDS[3],
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, "indep_blend");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry687_clear_uav_uint_float_append_counter_and_copy_buffer_region() {
    let _guard = gpu_test_lock();
    let Some((mut exec, caps, cache_dir)) = open_executor("uav_clear_append") else {
        return;
    };

    const ITEM_COUNT: u32 = 256;
    const ITEM_BYTES: u64 = (ITEM_COUNT * 4) as u64;
    const COUNTER_BYTES: u64 = 16;
    const SENTINEL_U32: u32 = 0xDEAD_BEEF;
    const PAT_VEC4: [u32; 4] = [0xDEAD_BEEF, 0xCAFE_BABE, 0x1122_3344, 0x5566_7788];

    const W: u32 = 32;
    const H: u32 = 32;
    let tex_pitch = aligned_pitch(W * 16);
    let tex_rb_bytes = u64::from(tex_pitch) * u64::from(H);

    let clear_f32: [f32; 4] = [0.25, 0.50, 0.75, 1.0];
    let clear_f32_bits: [u32; 4] = clear_f32.map(f32::to_bits);

    let input_vals: Vec<u32> = (0..ITEM_COUNT).map(|i| i * 7 + 5).collect();
    let mut expected_filtered: Vec<u32> =
        input_vals.iter().copied().filter(|&v| v % 3 == 0).collect();
    expected_filtered.sort_unstable();
    let expected_count = expected_filtered.len() as u32;
    assert!(expected_count > 0 && expected_count < ITEM_COUNT);

    let cs_filter_hlsl = r#"
StructuredBuffer<uint> g_in : register(t0);
RWBuffer<uint> g_pat : register(u0);
RWStructuredBuffer<uint> g_filtered : register(u1);
RWStructuredBuffer<uint> g_counter : register(u2);

[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= 256u) {
        return;
    }
    uint val = g_in[idx];
    if (idx < 32u) {
        g_pat[idx] = val;
    }
    if ((val % 3u) == 0u) {
        uint out_idx;
        InterlockedAdd(g_counter[0], 1u, out_idx);
        g_filtered[out_idx] = val;
    }
}
"#;

    let cs_tex_hlsl = r#"
RWTexture2D<float4> g_tex : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint x = dtid.x;
    uint y = dtid.y;
    if (x >= 8u && x < 24u && y >= 8u && y < 24u) {
        g_tex[uint2(x, y)] = float4(float(x) * 0.03125, float(y) * 0.03125, 1.0, 0.5);
    }
}
"#;

    let (cs_filter_spv, cs_filter_b) =
        compile_hlsl_opt("e687_cs_filter.hlsl", cs_filter_hlsl, "main", "cs_5_0");
    let (cs_tex_spv, cs_tex_b) =
        compile_hlsl_opt("e687_cs_tex.hlsl", cs_tex_hlsl, "main", "cs_5_0");

    let b_in = find_binding(&cs_filter_b, 2, 0);
    let b_pat = find_binding(&cs_filter_b, 13, 0);
    let b_filt = find_binding(&cs_filter_b, 4, 1);
    let b_ctr = find_binding(&cs_filter_b, 4, 2);
    let b_tex = find_binding(&cs_tex_b, 10, 0);

    const ID_IN: u64 = 687_301;
    const ID_PAT: u64 = 687_302;
    const ID_FILT: u64 = 687_303;
    const ID_CTR: u64 = 687_304;
    const ID_TEX: u64 = 687_305;
    const ID_PAT_RB: u64 = 687_310;
    const ID_FILT_RB: u64 = 687_311;
    const ID_CTR_RB: u64 = 687_312;
    const ID_TEX_RB: u64 = 687_313;

    const PSO_FILTER: u64 = 687_350;
    const PSO_TEX: u64 = 687_351;

    let input_bytes = u32_slice_to_bytes(&input_vals);
    let pat_bytes = u32_slice_to_bytes(&PAT_VEC4);

    let resources = vec![
        make_buffer_spec(ID_IN, ITEM_BYTES, true, false),
        make_buffer_spec(ID_PAT, ITEM_BYTES, false, false),
        make_buffer_spec(ID_FILT, ITEM_BYTES, false, false),
        make_buffer_spec(ID_CTR, COUNTER_BYTES, false, false),
        make_uav_tex2d_spec(ID_TEX, W, H, DXGI_FORMAT_R32G32B32A32_FLOAT),
        make_buffer_spec(ID_PAT_RB, ITEM_BYTES, false, true),
        make_buffer_spec(ID_FILT_RB, ITEM_BYTES, false, true),
        make_buffer_spec(ID_CTR_RB, 4, false, true),
        make_buffer_spec(ID_TEX_RB, tex_rb_bytes, false, true),
    ];

    let cmp_psos = vec![
        D3d12ExecComputePsoSpec {
            id: PSO_FILTER,
            cs_spirv: cs_filter_spv,
            bindings: cs_filter_b,
        },
        D3d12ExecComputePsoSpec {
            id: PSO_TEX,
            cs_spirv: cs_tex_spv,
            bindings: cs_tex_b,
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_IN,
            before: D3D12_RESOURCE_STATE_COMMON,
            after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        },
        // 4-component ClearUnorderedAccessViewUint pattern on RWBuffer<uint>.
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_PAT,
            dst_offset: 0,
            num_bytes: ITEM_BYTES,
            pattern: pat_bytes,
        },
        // Uniform sentinel ClearUnorderedAccessViewUint on append output buffer.
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_FILT,
            dst_offset: 0,
            num_bytes: ITEM_BYTES,
            pattern: SENTINEL_U32.to_le_bytes().to_vec(),
        },
        // Zero counter buffer.
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_CTR,
            dst_offset: 0,
            num_bytes: COUNTER_BYTES,
            pattern: 0u32.to_le_bytes().to_vec(),
        },
        // ClearUnorderedAccessViewFloat on 32x32 R32G32B32A32_FLOAT RWTexture2D.
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX,
            mip_slice: 0,
            array_slice: 0,
            color_bits: clear_f32_bits,
            dst_box: None,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_PAT,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_FILT,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_CTR,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_TEX,
            before: D3D12_RESOURCE_STATE_COPY_DEST,
            after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_FILTER,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: b_in.spirv_binding,
                    kind: b_in.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_IN,
                        offset: 0,
                        size: ITEM_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_pat.spirv_binding,
                    kind: b_pat.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::TexelBuffer {
                        resource_id: ID_PAT,
                        dxgi_format: DXGI_FORMAT_R32_UINT,
                        offset: 0,
                        size: ITEM_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_filt.spirv_binding,
                    kind: b_filt.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_FILT,
                        offset: 0,
                        size: ITEM_BYTES,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: b_ctr.spirv_binding,
                    kind: b_ctr.kind,
                    stages: SHADER_STAGE_COMPUTE_BIT,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: ID_CTR,
                        offset: 0,
                        size: COUNTER_BYTES,
                    },
                },
            ],
            x: ITEM_COUNT / 32,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_TEX,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: b_tex.spirv_binding,
                kind: b_tex.kind,
                stages: SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageImage {
                    resource_id: ID_TEX,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: 4,
                },
            }],
            x: W / 8,
            y: H / 8,
            z: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_PAT,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_FILT,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_CTR,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_TEX,
            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_PAT_RB,
            dst_offset: 0,
            src_id: ID_PAT,
            src_offset: 0,
            num_bytes: ITEM_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_FILT_RB,
            dst_offset: 0,
            src_id: ID_FILT,
            src_offset: 0,
            num_bytes: ITEM_BYTES,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_CTR_RB,
            dst_offset: 0,
            src_id: ID_CTR,
            src_offset: 0,
            num_bytes: 4,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_TEX_RB,
            dst_offset: 0,
            row_pitch: tex_pitch,
            width: W,
            height: H,
            src_tex_id: ID_TEX,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let readback_reqs = vec![
        (ID_PAT_RB, ITEM_BYTES as usize),
        (ID_FILT_RB, ITEM_BYTES as usize),
        (ID_CTR_RB, 4usize),
        (ID_TEX_RB, tex_rb_bytes as usize),
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(ID_IN, input_bytes.as_slice())],
            &readback_reqs,
            &[],
            &cmp_psos,
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("entry687 uav_clear_append execute_batch_on_queue");

    let got_ctr = bytes_to_u32_vec(find_readback(&res.readback_buffers, ID_CTR_RB));
    assert_eq!(got_ctr.len(), 1);
    assert_eq!(
        got_ctr[0], expected_count,
        "append counter mismatch: got={} expected={}",
        got_ctr[0], expected_count
    );

    let got_filt = bytes_to_u32_vec(find_readback(&res.readback_buffers, ID_FILT_RB));
    assert_eq!(got_filt.len(), ITEM_COUNT as usize);
    let mut got_head = got_filt[..expected_count as usize].to_vec();
    got_head.sort_unstable();
    assert_eq!(
        got_head, expected_filtered,
        "filtered append values mismatch"
    );
    for (i, &tail_word) in got_filt[expected_count as usize..].iter().enumerate() {
        assert_eq!(
            tail_word,
            SENTINEL_U32,
            "sentinel tail mismatch at index {}: got=0x{tail_word:08x} expected=0x{SENTINEL_U32:08x}",
            expected_count as usize + i
        );
    }

    let got_pat = bytes_to_u32_vec(find_readback(&res.readback_buffers, ID_PAT_RB));
    assert_eq!(got_pat.len(), ITEM_COUNT as usize);
    for i in 0..ITEM_COUNT as usize {
        let expected_word = if i < 32 {
            input_vals[i]
        } else {
            PAT_VEC4[i % 4]
        };
        assert_eq!(
            got_pat[i], expected_word,
            "RWBuffer<uint> 4-component pattern/write mismatch at index {i}: got=0x{:08x} expected=0x{expected_word:08x}",
            got_pat[i]
        );
    }

    let got_tex = find_readback(&res.readback_buffers, ID_TEX_RB);
    let mut tex_written = 0usize;
    let mut tex_cleared = 0usize;
    for y in 0..H {
        for x in 0..W {
            let got_bits = sample_rgba32f_bits(got_tex, tex_pitch, x, y);
            let expected_bits = if (8..24).contains(&x) && (8..24).contains(&y) {
                tex_written += 1;
                [
                    ((x as f32) * 0.03125).to_bits(),
                    ((y as f32) * 0.03125).to_bits(),
                    1.0f32.to_bits(),
                    0.5f32.to_bits(),
                ]
            } else {
                tex_cleared += 1;
                clear_f32_bits
            };
            assert_eq!(
                got_bits, expected_bits,
                "RWTexture2D float4 mismatch at ({x},{y}): got={got_bits:?} expected={expected_bits:?}"
            );
        }
    }
    assert_eq!(tex_written, 256);
    assert_eq!(tex_cleared, 768);

    eprintln!(
        "[entry687 pass] uav_clear_append on `{}`: count={expected_count}/{ITEM_COUNT} sentinel_tail={} pat_tail=224 tex_written={tex_written} tex_cleared={tex_cleared}",
        caps.name,
        ITEM_COUNT - expected_count,
    );

    let all_ids = [
        ID_IN, ID_PAT, ID_FILT, ID_CTR, ID_TEX, ID_PAT_RB, ID_FILT_RB, ID_CTR_RB, ID_TEX_RB,
    ];
    cleanup_and_check_leaks(&mut exec, &all_ids, "uav_clear_append");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
