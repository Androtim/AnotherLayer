//! Entry #675: Dual-adapter GPU hardware verification (RTX 4060 Ti + WSL Lavapipe, advances #84):
//! 1. `D3D12_LOGIC_OP` bitwise blend (`XOR`, `AND`, `OR`, `INVERT`) on both `R8G8B8A8_UINT` and
//!    `R8G8B8A8_UNORM` targets cleared to `[0xAA, 0x55, 0xF0, 0xFF]`, verifying exact bit-level
//!    RGBA outputs across all four quadrant interiors and untouched cleared background pixels.
//! 2. `D3D12_FILL_MODE_WIREFRAME` plus all 6 `(CullMode, FrontCounterClockwise)` combinations
//!    (`NONE`/`FRONT`/`BACK` x `false`/`true`): draws CW and CCW triangles in screen space across
//!    12 cells verifying exact culled vs visible results, plus draws a wireframe rectangle
//!    verifying bright edge pixels on all four sides and untouched interior background pixels.
//! 3. Packed vertex input formats (`R16G16_SNORM`, `R16G16_FLOAT`, `R10G10B10A2_UNORM`,
//!    `R8G8B8A8_UNORM`): supplies quad positions and colors across both interleaved (single VB
//!    slot 0, stride 8) and multi-stream (slot 0 position + slot 1 color, stride 4 each) layouts
//!    and verifies exact decoded RGBA pixels on readback.
//! 4. Asserts `active_slabs=0 resident_bytes=0 pending_res=0 pending_slabs=0` (and zero tracked
//!    bytes / standby recycled slabs) on teardown for every test.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecLogicOp,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_rhi::{BudgetActuators, MemoryBudgetSnapshot, PressureLevel};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{compile_hlsl_to_spirv, validate_spirv, HlslCompileOptions};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UINT: u32 = 30;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_R16G16_SNORM: u32 = 37;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;

const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

const D3D12_FILL_MODE_WIREFRAME: u32 = 2;
const D3D12_FILL_MODE_SOLID: u32 = 3;

const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_CULL_MODE_FRONT: u32 = 2;
const D3D12_CULL_MODE_BACK: u32 = 3;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_OP_ADD: u32 = 1;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xF;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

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
        PathBuf::from(r"D:\AnotherLayer-cache\tmp\entry675")
    } else {
        std::env::temp_dir()
    };
    let dir = base.join(format!("al_entry675_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn open_executor(label: &str) -> Option<(D3d12VkExecutor, String, PathBuf, bool, bool)> {
    let cache_dir = temp_cache_dir(label);
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry675 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    let name = info.device_name.clone();
    let logic_op = vk_dev.supports_logic_op();
    let fill_non_solid = vk_dev.supports_fill_mode_non_solid();
    eprintln!(
        "[entry675] {label}: adapter=`{name}` vendor=0x{:04x} device=0x{:04x} logic_op={logic_op} fill_non_solid={fill_non_solid}",
        info.vendor_id,
        info.device_id,
    );
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, name, cache_dir, logic_op, fill_non_solid))
}

fn compile_hlsl_opt(source_name: &str, src: &str, entry_point: &str, target: &str) -> Vec<u32> {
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
    opt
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

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

#[derive(Clone, Copy)]
struct RasterState {
    fill_mode: u32,
    cull_mode: u32,
    front_ccw: bool,
}

type RectCheck<'a> = (u32, u32, u32, u32, &'a str, [u8; 4]);

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    raster: RasterState,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings: Vec::new(),
        vs_inputs,
        input_elements,
        fill_mode: raster.fill_mode,
        cull_mode: raster.cull_mode,
        front_ccw: raster.front_ccw,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_COMPARISON_FUNC_ALWAYS,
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
        dsv_format: 0,
    }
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

fn cleanup_and_assert_zero_leaks(exec: &mut D3d12VkExecutor, res_ids: &[u64], label: &str) {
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
        "[entry675 leaks] {label}: active_slabs={} resident_bytes={} pending_res={} pending_slabs={} tracked={} recycled={recycled:?}",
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

fn find_rb(readbacks: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    readbacks
        .iter()
        .find(|(rid, _)| *rid == id)
        .unwrap_or_else(|| panic!("missing readback buffer id={id}"))
        .1
        .as_slice()
}

fn read_rgba(buf: &[u8], row_pitch: usize, x: u32, y: u32) -> [u8; 4] {
    let off = y as usize * row_pitch + x as usize * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_px_quad_f32(out: &mut Vec<u8>, x0: f32, y0: f32, x1: f32, y1: f32, w: f32, h: f32) {
    let nx0 = (x0 / w) * 2.0 - 1.0;
    let nx1 = (x1 / w) * 2.0 - 1.0;
    let ny0 = 1.0 - (y0 / h) * 2.0;
    let ny1 = 1.0 - (y1 / h) * 2.0;
    // Two CW triangles in D3D12 screen space (+Y down).
    let verts = [
        [nx0, ny0],
        [nx1, ny0],
        [nx0, ny1],
        [nx1, ny0],
        [nx1, ny1],
        [nx0, ny1],
    ];
    for [x, y] in verts {
        push_f32(out, x);
        push_f32(out, y);
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -14 {
        return sign;
    }
    let f16_exp = ((unbiased + 15) as u16) << 10;
    let f16_mant = (mant >> 13) as u16;
    sign | f16_exp | f16_mant
}

fn ndc_to_snorm16(v: f32) -> i16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

fn pack_r10g10b10a2_unorm(r10: u32, g10: u32, b10: u32, a2: u32) -> u32 {
    (r10 & 0x3FF) | ((g10 & 0x3FF) << 10) | ((b10 & 0x3FF) << 20) | ((a2 & 0x3) << 30)
}

#[test]
fn entry675_logic_op_xor_and_or_invert() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir, supports_logic_op, _)) = open_executor("logic_op")
    else {
        return;
    };
    if !supports_logic_op {
        eprintln!("[entry675 skip] logic_op: adapter `{adapter_name}` lacks logicOp");
        cleanup_and_assert_zero_leaks(&mut exec, &[], "logic_op_skip");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const CLEAR: [u8; 4] = [0xAA, 0x55, 0xF0, 0xFF];
    const SRC: [u8; 4] = [0x66, 0xCC, 0x0F, 0x33];
    const EXP_XOR: [u8; 4] = [
        CLEAR[0] ^ SRC[0],
        CLEAR[1] ^ SRC[1],
        CLEAR[2] ^ SRC[2],
        CLEAR[3] ^ SRC[3],
    ];
    const EXP_AND: [u8; 4] = [
        CLEAR[0] & SRC[0],
        CLEAR[1] & SRC[1],
        CLEAR[2] & SRC[2],
        CLEAR[3] & SRC[3],
    ];
    const EXP_OR: [u8; 4] = [
        CLEAR[0] | SRC[0],
        CLEAR[1] | SRC[1],
        CLEAR[2] | SRC[2],
        CLEAR[3] | SRC[3],
    ];
    const EXP_INVERT: [u8; 4] = [!CLEAR[0], !CLEAR[1], !CLEAR[2], !CLEAR[3]];

    let row_pitch = aligned_pitch(W * 4);
    let rb_bytes = (row_pitch * H) as u64;

    let vs_hlsl = r#"
        struct VsIn {
            float2 pos : POSITION;
        };
        float4 main(VsIn input) : SV_Position {
            return float4(input.pos, 0.0, 1.0);
        }
    "#;
    let ps_uint_hlsl = format!(
        r#"
        uint4 main() : SV_Target0 {{
            return uint4({}u, {}u, {}u, {}u);
        }}
        "#,
        SRC[0], SRC[1], SRC[2], SRC[3]
    );
    let ps_unorm_hlsl = format!(
        r#"
        float4 main() : SV_Target0 {{
            return float4({:.9}, {:.9}, {:.9}, {:.9});
        }}
        "#,
        f32::from(SRC[0]) / 255.0,
        f32::from(SRC[1]) / 255.0,
        f32::from(SRC[2]) / 255.0,
        f32::from(SRC[3]) / 255.0
    );

    let vs_spv = compile_hlsl_opt("e675_lo_vs.hlsl", vs_hlsl, "main", "vs_5_0");
    let ps_uint_spv = compile_hlsl_opt("e675_lo_ps_u.hlsl", &ps_uint_hlsl, "main", "ps_5_0");
    let ps_unorm_spv = compile_hlsl_opt("e675_lo_ps_n.hlsl", &ps_unorm_hlsl, "main", "ps_5_0");

    let vb_rects: [(f32, f32, f32, f32); 4] = [
        (4.0, 4.0, 28.0, 28.0),
        (36.0, 4.0, 60.0, 28.0),
        (4.0, 36.0, 28.0, 60.0),
        (36.0, 36.0, 60.0, 60.0),
    ];
    let mut vb_data = Vec::with_capacity(4 * 6 * 8);
    for &(x0, y0, x1, y1) in &vb_rects {
        push_px_quad_f32(&mut vb_data, x0, y0, x1, y1, W as f32, H as f32);
    }

    let pos_elem = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    let vs_inputs = vec![("POSITION".to_owned(), 0, 0)];

    let ops = [
        (D3d12ExecLogicOp::Xor, "XOR", EXP_XOR, 0u32),
        (D3d12ExecLogicOp::And, "AND", EXP_AND, 6u32),
        (D3d12ExecLogicOp::Or, "OR", EXP_OR, 12u32),
        (D3d12ExecLogicOp::Invert, "INVERT", EXP_INVERT, 18u32),
    ];

    let solid_none = RasterState {
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
    };
    let mut gfx_psos = Vec::with_capacity(8);
    for (i, &(op, _, _, _)) in ops.iter().enumerate() {
        let pso_u = 675_100 + i as u64;
        let pso_n = 675_200 + i as u64;
        gfx_psos.push(make_gfx_pso(
            pso_u,
            vs_spv.clone(),
            ps_uint_spv.clone(),
            vs_inputs.clone(),
            pos_elem.clone(),
            solid_none,
            DXGI_FORMAT_R8G8B8A8_UINT,
        ));
        gfx_psos.push(make_gfx_pso(
            pso_n,
            vs_spv.clone(),
            ps_unorm_spv.clone(),
            vs_inputs.clone(),
            pos_elem.clone(),
            solid_none,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        exec.set_graphics_pso_logic_op(pso_u, true, op);
        exec.set_graphics_pso_logic_op(pso_n, true, op);
    }

    const ID_VB: u64 = 675_1001;
    const ID_RT_UINT: u64 = 675_1002;
    const ID_RT_UNORM: u64 = 675_1003;
    const ID_RB_UINT: u64 = 675_1004;
    const ID_RB_UNORM: u64 = 675_1005;

    let resources = vec![
        make_buffer_spec(ID_VB, vb_data.len() as u64, true, false),
        make_rtv_spec(ID_RT_UINT, W, H, DXGI_FORMAT_R8G8B8A8_UINT),
        make_rtv_spec(ID_RT_UNORM, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(ID_RB_UINT, rb_bytes, false, true),
        make_buffer_spec(ID_RB_UNORM, rb_bytes, false, true),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB, 0, 8)],
        },
    ];

    let targets = [
        (
            ID_RT_UINT,
            ID_RB_UINT,
            [
                f32::from(CLEAR[0]),
                f32::from(CLEAR[1]),
                f32::from(CLEAR[2]),
                f32::from(CLEAR[3]),
            ],
            675_100u64,
        ),
        (
            ID_RT_UNORM,
            ID_RB_UNORM,
            [
                f32::from(CLEAR[0]) / 255.0,
                f32::from(CLEAR[1]) / 255.0,
                f32::from(CLEAR[2]) / 255.0,
                f32::from(CLEAR[3]) / 255.0,
            ],
            675_200u64,
        ),
    ];

    for (rt_id, rb_id, clear_color, pso_base) in targets {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_color,
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        });
        for (i, &(_, _, _, first_vertex)) in ops.iter().enumerate() {
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id: pso_base + i as u64,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex,
                first_instance: 0,
            });
        }
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(ID_VB, &vb_data)],
            &[
                (ID_RB_UINT, rb_bytes as usize),
                (ID_RB_UNORM, rb_bytes as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute logic_op batch");

    let mut checked_op = 0usize;
    let mut checked_bg = 0usize;
    for (fmt_label, rb_id) in [
        ("R8G8B8A8_UINT", ID_RB_UINT),
        ("R8G8B8A8_UNORM", ID_RB_UNORM),
    ] {
        let data = find_rb(&out.readback_buffers, rb_id);
        let check_boxes: [RectCheck<'_>; 4] = [
            (6, 6, 26, 26, "XOR", EXP_XOR),
            (38, 6, 58, 26, "AND", EXP_AND),
            (6, 38, 26, 58, "OR", EXP_OR),
            (38, 38, 58, 58, "INVERT", EXP_INVERT),
        ];
        for (x0, y0, x1, y1, op_name, expected) in check_boxes {
            for y in y0..y1 {
                for x in x0..x1 {
                    let got = read_rgba(data, row_pitch as usize, x, y);
                    assert_eq!(
                        got, expected,
                        "{fmt_label} {op_name} pixel ({x},{y}) mismatch: got {got:02X?}, expected {expected:02X?}"
                    );
                    checked_op += 1;
                }
            }
        }
        // Check untouched outer border and center divider strips retain 0xAA_55_F0_FF.
        for x in 0..W {
            for y in [0u32, 1, 31, 32, 62, 63] {
                let got = read_rgba(data, row_pitch as usize, x, y);
                assert_eq!(
                    got, CLEAR,
                    "{fmt_label} bg pixel ({x},{y}) mismatch: got {got:02X?}, expected {CLEAR:02X?}"
                );
                checked_bg += 1;
            }
        }
        for y in 0..H {
            for x in [0u32, 1, 31, 32, 62, 63] {
                let got = read_rgba(data, row_pitch as usize, x, y);
                assert_eq!(
                    got, CLEAR,
                    "{fmt_label} bg pixel ({x},{y}) mismatch: got {got:02X?}, expected {CLEAR:02X?}"
                );
                checked_bg += 1;
            }
        }
    }

    eprintln!(
        "[entry675] logic_op PASS on `{adapter_name}`: clear=0xAA_55_F0_FF src=0x66_CC_0F_33 xor={EXP_XOR:02X?} and={EXP_AND:02X?} or={EXP_OR:02X?} invert={EXP_INVERT:02X?} checked_op={checked_op} checked_bg={checked_bg}"
    );

    cleanup_and_assert_zero_leaks(
        &mut exec,
        &[ID_VB, ID_RT_UINT, ID_RT_UNORM, ID_RB_UINT, ID_RB_UNORM],
        "logic_op",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry675_wireframe_and_cull_winding_matrix() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir, _, supports_fill_non_solid)) =
        open_executor("wireframe_cull")
    else {
        return;
    };
    if !supports_fill_non_solid {
        eprintln!(
            "[entry675 skip] wireframe_cull: adapter `{adapter_name}` lacks fillModeNonSolid"
        );
        cleanup_and_assert_zero_leaks(&mut exec, &[], "wireframe_cull_skip");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 64;
    const H: u32 = 64;
    const BG_CULL: [u8; 4] = [16, 24, 32, 255];
    const BG_WIRE: [u8; 4] = [10, 20, 30, 255];
    const COL_CW: [u8; 4] = [0, 255, 0, 255];
    const COL_CCW: [u8; 4] = [255, 0, 0, 255];
    const COL_WIRE: [u8; 4] = [255, 220, 0, 255];

    let row_pitch = aligned_pitch(W * 4);
    let rb_bytes = (row_pitch * H) as u64;

    let vs_hlsl = r#"
        struct VsIn {
            float2 pos : POSITION;
            float4 col : COLOR;
        };
        struct VsOut {
            float4 pos : SV_Position;
            float4 col : COLOR;
        };
        VsOut main(VsIn input) {
            VsOut o;
            o.pos = float4(input.pos, 0.0, 1.0);
            o.col = input.col;
            return o;
        }
    "#;
    let ps_hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            float4 col : COLOR;
        };
        float4 main(PsIn input) : SV_Target0 {
            return input.col;
        }
    "#;
    let vs_spv = compile_hlsl_opt("e675_wf_vs.hlsl", vs_hlsl, "main", "vs_5_0");
    let ps_spv = compile_hlsl_opt("e675_wf_ps.hlsl", ps_hlsl, "main", "ps_5_0");

    let vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)];
    let input_elements = vec![
        D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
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
            aligned_byte_offset: 8,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];

    let push_vert = |out: &mut Vec<u8>, px: f32, py: f32, rgba: [u8; 4]| {
        let nx = (px / W as f32) * 2.0 - 1.0;
        let ny = 1.0 - (py / H as f32) * 2.0;
        push_f32(out, nx);
        push_f32(out, ny);
        for c in rgba {
            push_f32(out, f32::from(c) / 255.0);
        }
    };

    // 6 (CullMode, FrontCounterClockwise) combinations x 2 windings (CW, CCW) = 12 cells.
    // Arranged in 3 rows (NONE, FRONT, BACK) x 4 cols:
    //   col 0: front_ccw=false, CW
    //   col 1: front_ccw=false, CCW
    //   col 2: front_ccw=true,  CW
    //   col 3: front_ccw=true,  CCW
    let combos: [(u32, bool, &str, bool, bool); 6] = [
        (D3D12_CULL_MODE_NONE, false, "NONE/fccw=false", true, true),
        (D3D12_CULL_MODE_NONE, true, "NONE/fccw=true", true, true),
        (
            D3D12_CULL_MODE_FRONT,
            false,
            "FRONT/fccw=false",
            false,
            true,
        ),
        (D3D12_CULL_MODE_FRONT, true, "FRONT/fccw=true", true, false),
        (D3D12_CULL_MODE_BACK, false, "BACK/fccw=false", true, false),
        (D3D12_CULL_MODE_BACK, true, "BACK/fccw=true", false, true),
    ];

    let mut cull_vb = Vec::with_capacity(12 * 3 * 24);
    let mut gfx_psos = Vec::with_capacity(7);
    let mut cell_expectations = Vec::with_capacity(12);

    for (idx, &(cull_mode, front_ccw, name, cw_vis, ccw_vis)) in combos.iter().enumerate() {
        let pso_id = 675_300 + idx as u64;
        gfx_psos.push(make_gfx_pso(
            pso_id,
            vs_spv.clone(),
            ps_spv.clone(),
            vs_inputs.clone(),
            input_elements.clone(),
            RasterState {
                fill_mode: D3D12_FILL_MODE_SOLID,
                cull_mode,
                front_ccw,
            },
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ));
        let row = (idx / 2) as u32;
        let pair_col = (idx % 2) as u32;
        let y0 = (row * 16) as f32;

        // CW triangle in screen space (+Y down): top-left -> top-right -> bottom-left.
        let cw_x0 = (pair_col * 32) as f32;
        let first_cw = (idx * 6) as u32;
        push_vert(&mut cull_vb, cw_x0 + 2.0, y0 + 2.0, COL_CW);
        push_vert(&mut cull_vb, cw_x0 + 14.0, y0 + 2.0, COL_CW);
        push_vert(&mut cull_vb, cw_x0 + 2.0, y0 + 14.0, COL_CW);
        cell_expectations.push((
            format!("{name} CW"),
            pso_id,
            first_cw,
            pair_col * 32,
            row * 16,
            if cw_vis { COL_CW } else { BG_CULL },
            cw_vis,
        ));

        // CCW triangle in screen space (+Y down): top-left -> bottom-left -> top-right.
        let ccw_x0 = (pair_col * 32 + 16) as f32;
        let first_ccw = (idx * 6 + 3) as u32;
        push_vert(&mut cull_vb, ccw_x0 + 2.0, y0 + 2.0, COL_CCW);
        push_vert(&mut cull_vb, ccw_x0 + 2.0, y0 + 14.0, COL_CCW);
        push_vert(&mut cull_vb, ccw_x0 + 14.0, y0 + 2.0, COL_CCW);
        cell_expectations.push((
            format!("{name} CCW"),
            pso_id,
            first_ccw,
            pair_col * 32 + 16,
            row * 16,
            if ccw_vis { COL_CCW } else { BG_CULL },
            ccw_vis,
        ));
    }

    // Wireframe rectangle spanning pixel centers [8.5, 55.5] x [8.5, 55.5].
    let mut wire_vb = Vec::with_capacity(6 * 24);
    let x0 = 8.5f32;
    let y0 = 8.5f32;
    let x1 = 55.5f32;
    let y1 = 55.5f32;
    for &(px, py) in &[(x0, y0), (x1, y0), (x0, y1), (x1, y0), (x1, y1), (x0, y1)] {
        push_vert(&mut wire_vb, px, py, COL_WIRE);
    }

    const PSO_WIRE: u64 = 675_310;
    gfx_psos.push(make_gfx_pso(
        PSO_WIRE,
        vs_spv,
        ps_spv,
        vs_inputs,
        input_elements,
        RasterState {
            fill_mode: D3D12_FILL_MODE_WIREFRAME,
            cull_mode: D3D12_CULL_MODE_NONE,
            front_ccw: false,
        },
        DXGI_FORMAT_R8G8B8A8_UNORM,
    ));

    const ID_VB_CULL: u64 = 675_2001;
    const ID_VB_WIRE: u64 = 675_2002;
    const ID_RT_CULL: u64 = 675_2003;
    const ID_RT_WIRE: u64 = 675_2004;
    const ID_RB_CULL: u64 = 675_2005;
    const ID_RB_WIRE: u64 = 675_2006;

    let resources = vec![
        make_buffer_spec(ID_VB_CULL, cull_vb.len() as u64, true, false),
        make_buffer_spec(ID_VB_WIRE, wire_vb.len() as u64, true, false),
        make_rtv_spec(ID_RT_CULL, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_rtv_spec(ID_RT_WIRE, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(ID_RB_CULL, rb_bytes, false, true),
        make_buffer_spec(ID_RB_WIRE, rb_bytes, false, true),
    ];

    let mut cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT_CULL,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(BG_CULL[0]) / 255.0,
                f32::from(BG_CULL[1]) / 255.0,
                f32::from(BG_CULL[2]) / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_CULL, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_CULL, 0, 24)],
        },
    ];

    for &(_, pso_id, first_vertex, _, _, _, _) in &cell_expectations {
        cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex,
            first_instance: 0,
        });
    }
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_CULL,
        dst_offset: 0,
        row_pitch,
        width: W,
        height: H,
        src_tex_id: ID_RT_CULL,
        src_mip: 0,
        src_array_slice: 0,
    });

    // Wireframe rectangle pass.
    cmds.push(D3d12ExecCommand::ClearRtv {
        resource_id: ID_RT_WIRE,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [
            f32::from(BG_WIRE[0]) / 255.0,
            f32::from(BG_WIRE[1]) / 255.0,
            f32::from(BG_WIRE[2]) / 255.0,
            1.0,
        ],
        rects: Vec::new(),
    });
    cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT_WIRE, 0)],
        dsv: None,
    });
    cmds.push(D3d12ExecCommand::SetVertexBuffers {
        start_slot: 0,
        views: vec![(ID_VB_WIRE, 0, 24)],
    });
    cmds.push(D3d12ExecCommand::DrawInstanced {
        pso_id: PSO_WIRE,
        bindings: Vec::new(),
        vertex_count: 6,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
        dst_buf_id: ID_RB_WIRE,
        dst_offset: 0,
        row_pitch,
        width: W,
        height: H,
        src_tex_id: ID_RT_WIRE,
        src_mip: 0,
        src_array_slice: 0,
    });

    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[(ID_VB_CULL, &cull_vb), (ID_VB_WIRE, &wire_vb)],
            &[
                (ID_RB_CULL, rb_bytes as usize),
                (ID_RB_WIRE, rb_bytes as usize),
            ],
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute wireframe_cull batch");

    let cull_data = find_rb(&out.readback_buffers, ID_RB_CULL);
    let mut visible_cells = 0usize;
    let mut culled_cells = 0usize;
    for (label, _, _, cell_x, cell_y, expected, is_vis) in &cell_expectations {
        // Safe interior pixels inside right triangle (x0+2, y0+2)-(x0+14, y0+2)-(x0+2, y0+14).
        for &(dx, dy) in &[(4u32, 4u32), (5, 4), (4, 5), (6, 4), (4, 6)] {
            let x = cell_x + dx;
            let y = cell_y + dy;
            let got = read_rgba(cull_data, row_pitch as usize, x, y);
            assert_eq!(
                got, *expected,
                "{label} pixel ({x},{y}) mismatch: got {got:?}, expected {expected:?}"
            );
        }
        if *is_vis {
            visible_cells += 1;
        } else {
            culled_cells += 1;
        }
    }
    assert_eq!(visible_cells, 8);
    assert_eq!(culled_cells, 4);

    // Verify wireframe edges are bright and both triangle interiors are untouched background.
    let wire_data = find_rb(&out.readback_buffers, ID_RB_WIRE);
    let is_bright_wire = |p: [u8; 4]| p[0] >= 250 && p[1] >= 210 && p[2] <= 5 && p[3] == 255;

    let mut top_hits = 0usize;
    let mut bottom_hits = 0usize;
    let mut left_hits = 0usize;
    let mut right_hits = 0usize;
    for x in 14..50 {
        if (7..=9).any(|y| is_bright_wire(read_rgba(wire_data, row_pitch as usize, x, y))) {
            top_hits += 1;
        }
        if (54..=56).any(|y| is_bright_wire(read_rgba(wire_data, row_pitch as usize, x, y))) {
            bottom_hits += 1;
        }
    }
    for y in 14..50 {
        if (7..=9).any(|x| is_bright_wire(read_rgba(wire_data, row_pitch as usize, x, y))) {
            left_hits += 1;
        }
        if (54..=56).any(|x| is_bright_wire(read_rgba(wire_data, row_pitch as usize, x, y))) {
            right_hits += 1;
        }
    }
    assert!(
        top_hits >= 30 && bottom_hits >= 30 && left_hits >= 30 && right_hits >= 30,
        "wireframe edges missing bright pixels: top={top_hits} bottom={bottom_hits} left={left_hits} right={right_hits}"
    );

    // Shared diagonal runs from (55.5, 8.5) to (8.5, 55.5) (x + y = 64).
    // Check two large interior patches far from both outer edges and the diagonal.
    let mut interior_bg_checked = 0usize;
    for y in 15..25 {
        for x in 15..25 {
            let got = read_rgba(wire_data, row_pitch as usize, x, y);
            assert_eq!(
                got, BG_WIRE,
                "wireframe upper interior ({x},{y}) should be untouched background: got {got:?}"
            );
            interior_bg_checked += 1;
        }
    }
    for y in 39..49 {
        for x in 39..49 {
            let got = read_rgba(wire_data, row_pitch as usize, x, y);
            assert_eq!(
                got, BG_WIRE,
                "wireframe lower interior ({x},{y}) should be untouched background: got {got:?}"
            );
            interior_bg_checked += 1;
        }
    }

    // Outside the rectangle must also be untouched background.
    for x in 0..W {
        for y in [0u32, 1, 2, 61, 62, 63] {
            let got = read_rgba(wire_data, row_pitch as usize, x, y);
            assert_eq!(
                got, BG_WIRE,
                "wireframe exterior ({x},{y}) mismatch: got {got:?}"
            );
        }
    }

    eprintln!(
        "[entry675] wireframe_cull PASS on `{adapter_name}`: cull_visible={visible_cells}/12 cull_culled={culled_cells}/12 wire_edges=(T:{top_hits},B:{bottom_hits},L:{left_hits},R:{right_hits}) interior_bg_checked={interior_bg_checked}"
    );

    cleanup_and_assert_zero_leaks(
        &mut exec,
        &[
            ID_VB_CULL, ID_VB_WIRE, ID_RT_CULL, ID_RT_WIRE, ID_RB_CULL, ID_RB_WIRE,
        ],
        "wireframe_cull",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry675_packed_vertex_input_formats() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter_name, cache_dir, _, _)) = open_executor("packed_verts") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const BG: [u8; 4] = [8, 8, 8, 255];

    let row_pitch = aligned_pitch(W * 4);
    let rb_bytes = (row_pitch * H) as u64;

    let vs_hlsl = r#"
        struct VsIn {
            float2 pos : POSITION;
            float4 col : COLOR;
        };
        struct VsOut {
            float4 pos : SV_Position;
            float4 col : COLOR;
        };
        VsOut main(VsIn input) {
            VsOut o;
            o.pos = float4(input.pos, 0.0, 1.0);
            o.col = input.col;
            return o;
        }
    "#;
    let ps_hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            float4 col : COLOR;
        };
        float4 main(PsIn input) : SV_Target0 {
            return input.col;
        }
    "#;
    let vs_spv = compile_hlsl_opt("e675_pv_vs.hlsl", vs_hlsl, "main", "vs_5_0");
    let ps_spv = compile_hlsl_opt("e675_pv_ps.hlsl", ps_hlsl, "main", "ps_5_0");
    let vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("COLOR".to_owned(), 0, 1)];

    let quad_verts = |x0: f32, y0: f32, x1: f32, y1: f32| -> [(f32, f32); 6] {
        let nx0 = (x0 / W as f32) * 2.0 - 1.0;
        let nx1 = (x1 / W as f32) * 2.0 - 1.0;
        let ny0 = 1.0 - (y0 / H as f32) * 2.0;
        let ny1 = 1.0 - (y1 / H as f32) * 2.0;
        [
            (nx0, ny0),
            (nx1, ny0),
            (nx0, ny1),
            (nx1, ny0),
            (nx1, ny1),
            (nx0, ny1),
        ]
    };

    // Q0 (top-left): interleaved slot 0 (stride 8) = R16G16_SNORM pos + R8G8B8A8_UNORM color.
    let q0_col: [u8; 4] = [0x24, 0x91, 0xDB, 0xFF];
    let mut vb_q0 = Vec::with_capacity(6 * 8);
    for (nx, ny) in quad_verts(4.0, 4.0, 28.0, 28.0) {
        vb_q0.extend_from_slice(&ndc_to_snorm16(nx).to_le_bytes());
        vb_q0.extend_from_slice(&ndc_to_snorm16(ny).to_le_bytes());
        vb_q0.extend_from_slice(&q0_col);
    }

    // Q1 (top-right): interleaved slot 0 (stride 8) = R16G16_FLOAT pos + R10G10B10A2_UNORM color.
    let q1_packed = pack_r10g10b10a2_unorm(1023, 512, 256, 2);
    let q1_exp: [u8; 4] = [
        ((1023.0_f32 / 1023.0) * 255.0).round() as u8, // 255
        ((512.0_f32 / 1023.0) * 255.0).round() as u8,  // 128
        ((256.0_f32 / 1023.0) * 255.0).round() as u8,  // 64
        ((2.0_f32 / 3.0) * 255.0).round() as u8,       // 170
    ];
    let mut vb_q1 = Vec::with_capacity(6 * 8);
    for (nx, ny) in quad_verts(36.0, 4.0, 60.0, 28.0) {
        vb_q1.extend_from_slice(&f32_to_f16_bits(nx).to_le_bytes());
        vb_q1.extend_from_slice(&f32_to_f16_bits(ny).to_le_bytes());
        vb_q1.extend_from_slice(&q1_packed.to_le_bytes());
    }

    // Q2 (bottom-left): multi-stream = slot 0 R16G16_SNORM pos + slot 1 R10G10B10A2_UNORM color.
    let q2_packed = pack_r10g10b10a2_unorm(204, 819, 1023, 1);
    let q2_exp: [u8; 4] = [
        ((204.0_f32 / 1023.0) * 255.0).round() as u8,  // 51
        ((819.0_f32 / 1023.0) * 255.0).round() as u8,  // 204
        ((1023.0_f32 / 1023.0) * 255.0).round() as u8, // 255
        ((1.0_f32 / 3.0) * 255.0).round() as u8,       // 85
    ];
    let mut vb_q2_pos = Vec::with_capacity(6 * 4);
    let mut vb_q2_col = Vec::with_capacity(6 * 4);
    for (nx, ny) in quad_verts(4.0, 36.0, 28.0, 60.0) {
        vb_q2_pos.extend_from_slice(&ndc_to_snorm16(nx).to_le_bytes());
        vb_q2_pos.extend_from_slice(&ndc_to_snorm16(ny).to_le_bytes());
        vb_q2_col.extend_from_slice(&q2_packed.to_le_bytes());
    }

    // Q3 (bottom-right): multi-stream = slot 0 R16G16_FLOAT pos + slot 1 R8G8B8A8_UNORM color.
    let q3_col: [u8; 4] = [0xEE, 0x44, 0x77, 0x80];
    let mut vb_q3_pos = Vec::with_capacity(6 * 4);
    let mut vb_q3_col = Vec::with_capacity(6 * 4);
    for (nx, ny) in quad_verts(36.0, 36.0, 60.0, 60.0) {
        vb_q3_pos.extend_from_slice(&f32_to_f16_bits(nx).to_le_bytes());
        vb_q3_pos.extend_from_slice(&f32_to_f16_bits(ny).to_le_bytes());
        vb_q3_col.extend_from_slice(&q3_col);
    }

    let make_elems = |pos_fmt: u32, col_fmt: u32, multi_stream: bool| {
        vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: pos_fmt,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_owned(),
                semantic_index: 0,
                dxgi_format: col_fmt,
                input_slot: if multi_stream { 1 } else { 0 },
                aligned_byte_offset: if multi_stream { 0 } else { 4 },
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ]
    };

    const PSO_Q0: u64 = 675_400;
    const PSO_Q1: u64 = 675_401;
    const PSO_Q2: u64 = 675_402;
    const PSO_Q3: u64 = 675_403;

    let solid_none = RasterState {
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: false,
    };
    let gfx_psos = vec![
        make_gfx_pso(
            PSO_Q0,
            vs_spv.clone(),
            ps_spv.clone(),
            vs_inputs.clone(),
            make_elems(DXGI_FORMAT_R16G16_SNORM, DXGI_FORMAT_R8G8B8A8_UNORM, false),
            solid_none,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_gfx_pso(
            PSO_Q1,
            vs_spv.clone(),
            ps_spv.clone(),
            vs_inputs.clone(),
            make_elems(
                DXGI_FORMAT_R16G16_FLOAT,
                DXGI_FORMAT_R10G10B10A2_UNORM,
                false,
            ),
            solid_none,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_gfx_pso(
            PSO_Q2,
            vs_spv.clone(),
            ps_spv.clone(),
            vs_inputs.clone(),
            make_elems(
                DXGI_FORMAT_R16G16_SNORM,
                DXGI_FORMAT_R10G10B10A2_UNORM,
                true,
            ),
            solid_none,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
        make_gfx_pso(
            PSO_Q3,
            vs_spv,
            ps_spv,
            vs_inputs,
            make_elems(DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, true),
            solid_none,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ),
    ];

    const ID_VB_Q0: u64 = 675_3001;
    const ID_VB_Q1: u64 = 675_3002;
    const ID_VB_Q2_POS: u64 = 675_3003;
    const ID_VB_Q2_COL: u64 = 675_3004;
    const ID_VB_Q3_POS: u64 = 675_3005;
    const ID_VB_Q3_COL: u64 = 675_3006;
    const ID_RT: u64 = 675_3007;
    const ID_RB: u64 = 675_3008;

    let resources = vec![
        make_buffer_spec(ID_VB_Q0, vb_q0.len() as u64, true, false),
        make_buffer_spec(ID_VB_Q1, vb_q1.len() as u64, true, false),
        make_buffer_spec(ID_VB_Q2_POS, vb_q2_pos.len() as u64, true, false),
        make_buffer_spec(ID_VB_Q2_COL, vb_q2_col.len() as u64, true, false),
        make_buffer_spec(ID_VB_Q3_POS, vb_q3_pos.len() as u64, true, false),
        make_buffer_spec(ID_VB_Q3_COL, vb_q3_col.len() as u64, true, false),
        make_rtv_spec(ID_RT, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        make_buffer_spec(ID_RB, rb_bytes, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [
                f32::from(BG[0]) / 255.0,
                f32::from(BG[1]) / 255.0,
                f32::from(BG[2]) / 255.0,
                1.0,
            ],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        // Q0 interleaved: slot 0 stride 8.
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_Q0, 0, 8)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_Q0,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Q1 interleaved: slot 0 stride 8.
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_Q1, 0, 8)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_Q1,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Q2 multi-stream: slot 0 stride 4 + slot 1 stride 4.
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_Q2_POS, 0, 4), (ID_VB_Q2_COL, 0, 4)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_Q2,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Q3 multi-stream: slot 0 stride 4 + slot 1 stride 4.
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(ID_VB_Q3_POS, 0, 4), (ID_VB_Q3_COL, 0, 4)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_Q3,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB,
            dst_offset: 0,
            row_pitch,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[
                (ID_VB_Q0, &vb_q0),
                (ID_VB_Q1, &vb_q1),
                (ID_VB_Q2_POS, &vb_q2_pos),
                (ID_VB_Q2_COL, &vb_q2_col),
                (ID_VB_Q3_POS, &vb_q3_pos),
                (ID_VB_Q3_COL, &vb_q3_col),
            ],
            &[(ID_RB, rb_bytes as usize)],
            &gfx_psos,
            &[],
            &cmds,
            &[],
            &[],
            false,
            None,
        )
        .expect("execute packed_verts batch");

    let data = find_rb(&out.readback_buffers, ID_RB);
    let checks: [RectCheck<'_>; 4] = [
        (
            6,
            6,
            26,
            26,
            "Q0 interleaved R16G16_SNORM+R8G8B8A8_UNORM",
            q0_col,
        ),
        (
            38,
            6,
            58,
            26,
            "Q1 interleaved R16G16_FLOAT+R10G10B10A2_UNORM",
            q1_exp,
        ),
        (
            6,
            38,
            26,
            58,
            "Q2 multistream R16G16_SNORM+R10G10B10A2_UNORM",
            q2_exp,
        ),
        (
            38,
            38,
            58,
            58,
            "Q3 multistream R16G16_FLOAT+R8G8B8A8_UNORM",
            q3_col,
        ),
    ];
    let mut checked_px = 0usize;
    let mut max_diff = 0u8;
    for (x0, y0, x1, y1, name, expected) in checks {
        for y in y0..y1 {
            for x in x0..x1 {
                let got = read_rgba(data, row_pitch as usize, x, y);
                for c in 0..4 {
                    max_diff = max_diff.max(got[c].abs_diff(expected[c]));
                }
                assert_eq!(
                    got, expected,
                    "{name} pixel ({x},{y}) mismatch: got {got:?}, expected {expected:?}"
                );
                checked_px += 1;
            }
        }
    }

    // Verify untouched background borders and center divider.
    let mut checked_bg = 0usize;
    for x in 0..W {
        for y in [0u32, 1, 31, 32, 62, 63] {
            let got = read_rgba(data, row_pitch as usize, x, y);
            assert_eq!(got, BG, "bg pixel ({x},{y}) mismatch: got {got:?}");
            checked_bg += 1;
        }
    }

    eprintln!(
        "[entry675] packed_verts PASS on `{adapter_name}`: checked_px={checked_px} checked_bg={checked_bg} max_diff={max_diff}"
    );

    cleanup_and_assert_zero_leaks(
        &mut exec,
        &[
            ID_VB_Q0,
            ID_VB_Q1,
            ID_VB_Q2_POS,
            ID_VB_Q2_COL,
            ID_VB_Q3_POS,
            ID_VB_Q3_COL,
            ID_RT,
            ID_RB,
        ],
        "packed_verts",
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
