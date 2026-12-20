//! Entry #367: Live Vulkan GPU E2E verification for desktop UI, ClearType text,
//! Dear ImGui, and 3D engine primitives through `D3d12VkExecutor`:
//! 1. Dual-source color blending (`SRC1_COLOR`, `INV_SRC1_COLOR`, `SRC1_ALPHA`,
//!    `INV_SRC1_ALPHA`) compiled from real HLSL (`ps_5_1` and `ps_6_0`) with
//!    `SV_Target0` + `SV_Target1` in a single pixel shader, verifying automatic
//!    `(Location 0, Index 0)` / `(Location 0, Index 1)` patching in `al-rhi`.
//! 2. Indexed drawing with both `R16_UINT` (16-bit) and `R32_UINT` (32-bit) index
//!    buffers, positive and negative `BaseVertexLocation` offsets, non-zero
//!    `StartIndexLocation`, and `IBStripCutValue` primitive restart (`0xFFFF` and
//!    `0xFFFFFFFF`) on `TRIANGLESTRIP` and `LINESTRIP`.
//! 3. Dynamic topology and output-merger/rasterizer state changes mid-command-list:
//!    `TRIANGLELIST`, `TRIANGLESTRIP`, `LINELIST`, `LINESTRIP`, `POINTLIST`,
//!    dynamic `OMSetBlendFactor` (`BLEND_FACTOR` / `INV_BLEND_FACTOR`), dynamic
//!    `OMSetStencilRef`, and `RSSetScissorRects` clipping across multiple viewports.
//!
//! All live GPU tests skip gracefully when no Vulkan adapter is available.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecGraphicsPsoExt, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ExecStripCutValue, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, DxbcBindingKind, DxbcSpirvBinding,
    HlslCompileOptions, WaveTarget,
};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R16_UINT: u32 = 57;

const D3D12_FILL_MODE_SOLID: u32 = 3;
const D3D12_CULL_MODE_NONE: u32 = 1;
const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const D3D12_COMPARISON_FUNC_LESS: u32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: u32 = 8;

const D3D12_STENCIL_OP_KEEP: u32 = 1;
const D3D12_STENCIL_OP_REPLACE: u32 = 3;

const D3D12_BLEND_ZERO: u32 = 1;
const D3D12_BLEND_ONE: u32 = 2;
const D3D12_BLEND_BLEND_FACTOR: u32 = 14;
const D3D12_BLEND_INV_BLEND_FACTOR: u32 = 15;
const D3D12_BLEND_SRC1_COLOR: u32 = 16;
const D3D12_BLEND_INV_SRC1_COLOR: u32 = 17;
const D3D12_BLEND_SRC1_ALPHA: u32 = 18;
const D3D12_BLEND_INV_SRC1_ALPHA: u32 = 19;
const D3D12_BLEND_ALPHA_FACTOR: u32 = 20;
const D3D12_BLEND_INV_ALPHA_FACTOR: u32 = 21;
const D3D12_BLEND_OP_ADD: u32 = 1;

const D3D_TOPOLOGY_POINTLIST: u32 = 1;
const D3D_TOPOLOGY_LINELIST: u32 = 2;
const D3D_TOPOLOGY_LINESTRIP: u32 = 3;
const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D_TOPOLOGY_TRIANGLESTRIP: u32 = 5;

const D3D12_CLEAR_FLAG_DEPTH: u8 = 0x1;
const D3D12_CLEAR_FLAG_STENCIL: u8 = 0x2;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry367_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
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

fn to_exec_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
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

fn try_create_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry367 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry367] {label}: adapter=`{}` vendor=0x{:04x} dual_src={} gs={} multi_vp={}",
        info.device_name,
        info.vendor_id,
        vk_dev.supports_dual_src_blend(),
        vk_dev.supports_geometry_shader(),
        vk_dev.supports_multi_viewport(),
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
}

struct CompiledStage {
    spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
}

fn compile_hlsl_stage_opt(label: &str, hlsl: &str, entry: &str, target: &str) -> CompiledStage {
    let dxbc = compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: &format!("{label}.hlsl"),
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed ({label} {entry} {target}): {e}\n---\n{hlsl}"));
    let (compiled, _) =
        compile_dxbc_to_spirv(&dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
            .unwrap_or_else(|e| panic!("DXBC->SPIR-V failed ({label}): {e:?}\n---\n{hlsl}"));
    let raw = compiled.spirv.words;
    validate_spirv(&raw).unwrap_or_else(|e| panic!("validate_spirv(raw) failed ({label}): {e:?}"));
    let (opt, _) = optimize_spirv_with_stats(raw)
        .unwrap_or_else(|e| panic!("spv_opt failed ({label}): {e:?}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("validate_spirv(opt) failed ({label}): {e:?}"));
    let vs_inputs = compiled
        .input_signature
        .iter()
        .map(|s| (s.semantic_name.clone(), s.semantic_index, s.register))
        .collect();
    CompiledStage {
        spirv: opt,
        bindings: to_exec_bindings(&compiled.bindings),
        vs_inputs,
    }
}

fn pos_col_input_elements() -> Vec<D3d12ExecInputElement> {
    vec![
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
    ]
}

fn default_gfx_pso(
    id: u64,
    vs: CompiledStage,
    ps: CompiledStage,
    input_elements: Vec<D3d12ExecInputElement>,
    rtv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let mut bindings = vs.bindings;
    for b in ps.bindings {
        if !bindings.iter().any(|e| e.spirv_binding == b.spirv_binding) {
            bindings.push(b);
        }
    }
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv: vs.spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps.spirv),
        bindings,
        vs_inputs: vs.vs_inputs,
        input_elements,
        fill_mode: D3D12_FILL_MODE_SOLID,
        cull_mode: D3D12_CULL_MODE_NONE,
        front_ccw: true,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: D3D12_COMPARISON_FUNC_LESS,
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
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [rtv_format; 8],
        dsv_format: 0,
    }
}

fn buffer_spec(
    id: u64,
    size_bytes: usize,
    is_upload: bool,
    is_readback: bool,
) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: size_bytes as u64,
            is_upload,
            is_readback,
        },
        placed_heap: None,
    }
}

fn rtv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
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

fn dsv_spec(id: u64, width: u32, height: u32, dxgi_format: u32) -> D3d12ExecResourceSpec {
    D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels: 1,
            dxgi_format,
            is_depth: true,
            is_rtv: false,
        },
        placed_heap: None,
    }
}

fn bytes_of_f32s(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_of_u16s(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_of_u32s(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn push_vertex(dst: &mut Vec<f32>, pos: [f32; 4], col: [f32; 4]) {
    dst.extend_from_slice(&pos);
    dst.extend_from_slice(&col);
}

fn push_quad_tri_list(dst: &mut Vec<f32>, x0: f32, y0: f32, x1: f32, y1: f32, col: [f32; 4]) {
    push_vertex(dst, [x0, y0, 0.0, 1.0], col);
    push_vertex(dst, [x1, y0, 0.0, 1.0], col);
    push_vertex(dst, [x1, y1, 0.0, 1.0], col);
    push_vertex(dst, [x0, y0, 0.0, 1.0], col);
    push_vertex(dst, [x1, y1, 0.0, 1.0], col);
    push_vertex(dst, [x0, y1, 0.0, 1.0], col);
}

fn run_batch(
    exec: &mut D3d12VkExecutor,
    resources: &[D3d12ExecResourceSpec],
    uploads: &[(u64, &[u8])],
    readback_targets: &[(u64, usize)],
    gfx_psos: &[D3d12ExecGraphicsPsoSpec],
    cmds: &[D3d12ExecCommand],
    label: &str,
) -> Vec<(u64, Vec<u8>)> {
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Direct,
        resources,
        uploads,
        readback_targets,
        gfx_psos,
        &[],
        cmds,
        &[],
        &[],
        true,
        None,
    )
    .unwrap_or_else(|e| panic!("{label} failed: {e:?}"))
    .readback_buffers
}

fn pixel_at(rgba: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * w + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn assert_rgba_near(label: &str, got: [u8; 4], expected: [u8; 4], tol: u8) {
    for ch in 0..4 {
        let diff = got[ch].abs_diff(expected[ch]);
        assert!(
            diff <= tol,
            "{label}: channel {ch} got={got:?} expected={expected:?} (diff={diff} > tol={tol})"
        );
    }
}

fn to_u8_unorm(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[test]
fn entry367_strip_cut_ext_helpers_cpu() {
    assert_eq!(
        D3d12ExecStripCutValue::from_raw(0),
        D3d12ExecStripCutValue::Disabled
    );
    assert_eq!(
        D3d12ExecStripCutValue::from_raw(1),
        D3d12ExecStripCutValue::Cut0xFFFF
    );
    assert_eq!(
        D3d12ExecStripCutValue::from_raw(2),
        D3d12ExecStripCutValue::Cut0xFFFFFFFF
    );
    assert_eq!(
        D3d12ExecStripCutValue::from_raw(99),
        D3d12ExecStripCutValue::Disabled
    );
    let ext =
        D3d12ExecGraphicsPsoExt::default().with_strip_cut_value(D3d12ExecStripCutValue::Cut0xFFFF);
    assert_eq!(ext.ib_strip_cut_value, D3d12ExecStripCutValue::Cut0xFFFF);
}

#[test]
fn entry367_dualsrc_cleartype_hlsl_sm5_and_sm6_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("dualsrc_hlsl") else {
        return;
    };
    if !exec.vk_device().supports_dual_src_blend() {
        eprintln!("[entry367 skip] dualsrc_hlsl: dualSrcBlend unavailable");
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const W: u32 = 32;
    const H: u32 = 32;
    const ROW_PITCH: u32 = 256;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION0;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;
    // Notice: standard D3D12 HLSL dual-source ClearType pixel shader outputting SV_Target0 + SV_Target1.
    // Compiled WITHOUT dual_source_blending option in al-shader so D3d12VkExecutor must automatically
    // rewrite (Location 0) -> (Location 0, Index 0) and (Location 1) -> (Location 0, Index 1).
    let ps_cleartype_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
struct PsOut {
    float4 color : SV_Target0;
    float4 mask  : SV_Target1;
};
PsOut main(PsIn input) {
    PsOut o;
    o.color = float4(0.80, 0.40, 0.20, 0.60);
    o.mask  = float4(0.25, 0.50, 0.75, 0.40);
    return o;
}
"#;
    let ps_mul_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
struct PsOut {
    float4 color : SV_Target0;
    float4 mask  : SV_Target1;
};
PsOut main(PsIn input) {
    PsOut o;
    o.color = float4(1.00, 0.80, 0.40, 0.80);
    o.mask  = float4(0.50, 0.25, 0.75, 0.50);
    return o;
}
"#;

    let bg = [0.40f32, 0.60, 0.80, 0.50];
    let bg_u8 = bg.map(to_u8_unorm);
    let bg_f = bg_u8.map(|c| c as f32 / 255.0);

    // Fullscreen quad in NDC.
    let mut verts = Vec::new();
    push_quad_tri_list(&mut verts, -1.0, -1.0, 1.0, 1.0, [1.0, 1.0, 1.0, 1.0]);
    let vb_bytes = bytes_of_f32s(&verts);

    // Test both SM 5.1 (DXBC) and SM 6.0 (DXIL) targets.
    for (idx, (vs_target, ps_target)) in [("vs_5_1", "ps_5_1"), ("vs_6_0", "ps_6_0")]
        .iter()
        .enumerate()
    {
        let base_id = 367_100 + (idx as u64) * 10;

        // Mode A: ClearType subpixel blend: ONE / INV_SRC1_COLOR (color), ONE / INV_SRC1_ALPHA (alpha).
        let vs_a =
            compile_hlsl_stage_opt(&format!("e367_ds_vs_a_{idx}"), vs_hlsl, "main", vs_target);
        let ps_a = compile_hlsl_stage_opt(
            &format!("e367_ds_ps_a_{idx}"),
            ps_cleartype_hlsl,
            "main",
            ps_target,
        );
        let mut pso_a = default_gfx_pso(
            base_id,
            vs_a,
            ps_a,
            pos_col_input_elements(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        pso_a.blend_enable[0] = true;
        pso_a.src_blend[0] = D3D12_BLEND_ONE;
        pso_a.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
        pso_a.src_blend_alpha[0] = D3D12_BLEND_ONE;
        pso_a.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;

        // Mode B: SRC1_COLOR / INV_SRC1_COLOR (color), SRC1_ALPHA / INV_SRC1_ALPHA (alpha).
        let vs_b =
            compile_hlsl_stage_opt(&format!("e367_ds_vs_b_{idx}"), vs_hlsl, "main", vs_target);
        let ps_b = compile_hlsl_stage_opt(
            &format!("e367_ds_ps_b_{idx}"),
            ps_mul_hlsl,
            "main",
            ps_target,
        );
        let mut pso_b = default_gfx_pso(
            base_id + 1,
            vs_b,
            ps_b,
            pos_col_input_elements(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        pso_b.blend_enable[0] = true;
        pso_b.src_blend[0] = D3D12_BLEND_SRC1_COLOR;
        pso_b.dst_blend[0] = D3D12_BLEND_INV_SRC1_COLOR;
        pso_b.src_blend_alpha[0] = D3D12_BLEND_SRC1_ALPHA;
        pso_b.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;

        // Mode C: SRC1_ALPHA / INV_SRC1_ALPHA on both RGB and Alpha channels.
        let vs_c =
            compile_hlsl_stage_opt(&format!("e367_ds_vs_c_{idx}"), vs_hlsl, "main", vs_target);
        let ps_c = compile_hlsl_stage_opt(
            &format!("e367_ds_ps_c_{idx}"),
            ps_cleartype_hlsl,
            "main",
            ps_target,
        );
        let mut pso_c = default_gfx_pso(
            base_id + 2,
            vs_c,
            ps_c,
            pos_col_input_elements(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        pso_c.blend_enable[0] = true;
        pso_c.src_blend[0] = D3D12_BLEND_SRC1_ALPHA;
        pso_c.dst_blend[0] = D3D12_BLEND_INV_SRC1_ALPHA;
        pso_c.src_blend_alpha[0] = D3D12_BLEND_SRC1_ALPHA;
        pso_c.dst_blend_alpha[0] = D3D12_BLEND_INV_SRC1_ALPHA;

        let resources = vec![
            rtv_spec(1001, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
            rtv_spec(1002, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
            rtv_spec(1003, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
            buffer_spec(1004, vb_bytes.len(), true, false),
            buffer_spec(1005, RB_BYTES, false, true),
            buffer_spec(1006, RB_BYTES, false, true),
            buffer_spec(1007, RB_BYTES, false, true),
        ];

        let mut cmds = Vec::new();
        for (rt_id, pso_id, rb_id) in [
            (1001, base_id, 1005),
            (1002, base_id + 1, 1006),
            (1003, base_id + 2, 1007),
        ] {
            cmds.push(D3d12ExecCommand::ClearRtv {
                resource_id: rt_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: bg,
                rects: Vec::new(),
            });
            cmds.push(D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                dsv: None,
            });
            cmds.push(D3d12ExecCommand::SetViewports(vec![[
                0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
            ]]));
            cmds.push(D3d12ExecCommand::SetScissors(vec![[
                0, 0, W as i32, H as i32,
            ]]));
            cmds.push(D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST));
            cmds.push(D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(1004, 0, 32)],
            });
            cmds.push(D3d12ExecCommand::DrawInstanced {
                pso_id,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            });
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: rt_id,
                src_mip: 0,
                src_array_slice: 0,
            });
        }

        let rbs = run_batch(
            &mut exec,
            &resources,
            &[(1004, &vb_bytes)],
            &[(1005, RB_BYTES), (1006, RB_BYTES), (1007, RB_BYTES)],
            &[pso_a, pso_b, pso_c],
            &cmds,
            &format!("dualsrc_{ps_target}"),
        );

        let src0_a = [0.80f32, 0.40, 0.20, 0.60];
        let src1_a = [0.25f32, 0.50, 0.75, 0.40];
        let exp_a = [
            to_u8_unorm(src0_a[0] + bg_f[0] * (1.0 - src1_a[0])),
            to_u8_unorm(src0_a[1] + bg_f[1] * (1.0 - src1_a[1])),
            to_u8_unorm(src0_a[2] + bg_f[2] * (1.0 - src1_a[2])),
            to_u8_unorm(src0_a[3] + bg_f[3] * (1.0 - src1_a[3])),
        ];
        let src0_b = [1.00f32, 0.80, 0.40, 0.80];
        let src1_b = [0.50f32, 0.25, 0.75, 0.50];
        let exp_b = [
            to_u8_unorm(src0_b[0] * src1_b[0] + bg_f[0] * (1.0 - src1_b[0])),
            to_u8_unorm(src0_b[1] * src1_b[1] + bg_f[1] * (1.0 - src1_b[1])),
            to_u8_unorm(src0_b[2] * src1_b[2] + bg_f[2] * (1.0 - src1_b[2])),
            to_u8_unorm(src0_b[3] * src1_b[3] + bg_f[3] * (1.0 - src1_b[3])),
        ];
        let exp_c = [
            to_u8_unorm(src0_a[0] * src1_a[3] + bg_f[0] * (1.0 - src1_a[3])),
            to_u8_unorm(src0_a[1] * src1_a[3] + bg_f[1] * (1.0 - src1_a[3])),
            to_u8_unorm(src0_a[2] * src1_a[3] + bg_f[2] * (1.0 - src1_a[3])),
            to_u8_unorm(src0_a[3] * src1_a[3] + bg_f[3] * (1.0 - src1_a[3])),
        ];

        for (name, rb_id, expected) in [
            ("cleartype_inv_src1_color", 1005, exp_a),
            ("mul_src1_color_inv_src1_color", 1006, exp_b),
            ("src1_alpha_inv_src1_alpha", 1007, exp_c),
        ] {
            let bytes = &rbs.iter().find(|(id, _)| *id == rb_id).unwrap().1;
            let got = pixel_at(bytes, ROW_PITCH / 4, 16, 16);
            assert_rgba_near(&format!("{ps_target}:{name}"), got, expected, 2);
        }
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry367_indexed_r16_r32_basevertex_startindex_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("indexed_offsets") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = 256;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION0;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let vs = compile_hlsl_stage_opt("e367_idx_vs", vs_hlsl, "main", "vs_5_1");
    let ps = compile_hlsl_stage_opt("e367_idx_ps", ps_hlsl, "main", "ps_5_1");
    let pso = default_gfx_pso(
        367_200,
        vs,
        ps,
        pos_col_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    // Vertex buffer has 16 vertices laid out as 4 quads:
    // - [0..4]:  top-left quad (red)
    // - [4..8]:  top-right quad (green)
    // - [8..12]: bottom-left quad (blue)
    // - [12..16]: bottom-right quad (yellow)
    let mut verts = Vec::new();
    let red = [1.0f32, 0.0, 0.0, 1.0];
    let green = [0.0f32, 1.0, 0.0, 1.0];
    let blue = [0.0f32, 0.0, 1.0, 1.0];
    let yellow = [1.0f32, 1.0, 0.0, 1.0];
    for (x0, y0, x1, y1, col) in [
        (-0.9, 0.1, -0.1, 0.9, red),
        (0.1, 0.1, 0.9, 0.9, green),
        (-0.9, -0.9, -0.1, -0.1, blue),
        (0.1, -0.9, 0.9, -0.1, yellow),
    ] {
        push_vertex(&mut verts, [x0, y0, 0.0, 1.0], col);
        push_vertex(&mut verts, [x1, y0, 0.0, 1.0], col);
        push_vertex(&mut verts, [x1, y1, 0.0, 1.0], col);
        push_vertex(&mut verts, [x0, y1, 0.0, 1.0], col);
    }
    let vb_bytes = bytes_of_f32s(&verts);

    // Index buffer layout:
    // - indices [0..6]:  [0, 1, 2, 0, 2, 3]  -> base 0 draws Q0 (red), base +4 draws Q1 (green)
    // - indices [6..12]: [10, 11, 12, 10, 12, 13] -> StartIndex=6, base -2 draws Q2 (blue)
    // - indices [12..18]: [14, 15, 16, 14, 16, 17] -> StartIndex=12, base -2 draws Q3 (yellow)
    let ib_u16: Vec<u16> = vec![
        0, 1, 2, 0, 2, 3, 10, 11, 12, 10, 12, 13, 14, 15, 16, 14, 16, 17,
    ];
    let ib_u32: Vec<u32> = ib_u16.iter().map(|&v| u32::from(v)).collect();
    let ib16_bytes = bytes_of_u16s(&ib_u16);
    let ib32_bytes = bytes_of_u32s(&ib_u32);

    let clear = [0.05f32, 0.05, 0.05, 1.0];
    let clear_u8 = clear.map(to_u8_unorm);

    let resources = vec![
        rtv_spec(2001, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        rtv_spec(2002, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        buffer_spec(2003, vb_bytes.len(), true, false),
        buffer_spec(2004, ib16_bytes.len(), true, false),
        buffer_spec(2005, ib32_bytes.len(), true, false),
        buffer_spec(2006, RB_BYTES, false, true),
        buffer_spec(2007, RB_BYTES, false, true),
    ];

    let mut cmds = Vec::new();
    for (rt_id, ib_id, ib_fmt, rb_id) in [
        (2001, 2004, DXGI_FORMAT_R16_UINT, 2006),
        (2002, 2005, DXGI_FORMAT_R32_UINT, 2007),
    ] {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear,
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0, 0, W as i32, H as i32,
        ]]));
        cmds.push(D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST));
        cmds.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(2003, 0, 32)],
        });
        cmds.push(D3d12ExecCommand::SetIndexBuffer(Some((ib_id, 0, ib_fmt))));
        // Q0 (top-left, red): StartIndex=0, BaseVertex=0
        cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: 367_200,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        });
        // Q1 (top-right, green): StartIndex=0, BaseVertex=+4
        cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: 367_200,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 4,
            first_instance: 0,
        });
        // Q2 (bottom-left, blue): StartIndex=6, BaseVertex=-2
        cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: 367_200,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 6,
            vertex_offset: -2,
            first_instance: 0,
        });
        // Q3 (bottom-right, yellow): StartIndex=12, BaseVertex=-2
        cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
            pso_id: 367_200,
            bindings: Vec::new(),
            index_count: 6,
            instance_count: 1,
            first_index: 12,
            vertex_offset: -2,
            first_instance: 0,
        });
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let rbs = run_batch(
        &mut exec,
        &resources,
        &[(2003, &vb_bytes), (2004, &ib16_bytes), (2005, &ib32_bytes)],
        &[(2006, RB_BYTES), (2007, RB_BYTES)],
        &[pso],
        &cmds,
        "indexed_r16_r32_offsets",
    );

    for (label, rb_id) in [("R16_UINT", 2006), ("R32_UINT", 2007)] {
        let bytes = &rbs.iter().find(|(id, _)| *id == rb_id).unwrap().1;
        let stride_px = ROW_PITCH / 4;
        // D3D12 clip-space +Y is up -> screen Y=0 is top.
        assert_rgba_near(
            &format!("{label}:TL_red"),
            pixel_at(bytes, stride_px, 16, 16),
            [255, 0, 0, 255],
            1,
        );
        assert_rgba_near(
            &format!("{label}:TR_green"),
            pixel_at(bytes, stride_px, 48, 16),
            [0, 255, 0, 255],
            1,
        );
        assert_rgba_near(
            &format!("{label}:BL_blue"),
            pixel_at(bytes, stride_px, 16, 48),
            [0, 0, 255, 255],
            1,
        );
        assert_rgba_near(
            &format!("{label}:BR_yellow"),
            pixel_at(bytes, stride_px, 48, 48),
            [255, 255, 0, 255],
            1,
        );
        // Center cross must remain untouched clear color.
        assert_rgba_near(
            &format!("{label}:center_bg"),
            pixel_at(bytes, stride_px, 32, 32),
            clear_u8,
            1,
        );
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry367_ib_strip_cut_primitive_restart_r16_r32_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("strip_cut_restart") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 32;
    const ROW_PITCH: u32 = 256;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION0;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let vs16 = compile_hlsl_stage_opt("e367_sc16_vs", vs_hlsl, "main", "vs_5_1");
    let ps16 = compile_hlsl_stage_opt("e367_sc16_ps", ps_hlsl, "main", "ps_5_1");
    let pso_cut16 = default_gfx_pso(
        367_300,
        vs16,
        ps16,
        pos_col_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    exec.set_graphics_pso_strip_cut_value(367_300, D3d12ExecStripCutValue::Cut0xFFFF);

    let vs32 = compile_hlsl_stage_opt("e367_sc32_vs", vs_hlsl, "main", "vs_5_1");
    let ps32 = compile_hlsl_stage_opt("e367_sc32_ps", ps_hlsl, "main", "ps_5_1");
    let pso_cut32 = default_gfx_pso(
        367_301,
        vs32,
        ps32,
        pos_col_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    exec.set_graphics_pso_strip_cut_value(367_301, D3d12ExecStripCutValue::Cut0xFFFFFFFF);

    // Quad strip vertices:
    // [0..4]: left quad x in [-0.90, -0.35], y in [-0.6, 0.6], cyan
    // [4..8]: right quad x in [0.35, 0.90], y in [-0.6, 0.6], magenta
    // Line strip vertices:
    // [8..10]: left line x in [-0.90, -0.35], y = 0.0, lime
    // [10..12]: right line x in [0.35, 0.90], y = 0.0, lime
    let mut verts = Vec::new();
    let cyan = [0.0f32, 1.0, 1.0, 1.0];
    let magenta = [1.0f32, 0.0, 1.0, 1.0];
    let lime = [0.0f32, 1.0, 0.0, 1.0];
    push_vertex(&mut verts, [-0.90, -0.60, 0.0, 1.0], cyan);
    push_vertex(&mut verts, [-0.90, 0.60, 0.0, 1.0], cyan);
    push_vertex(&mut verts, [-0.35, -0.60, 0.0, 1.0], cyan);
    push_vertex(&mut verts, [-0.35, 0.60, 0.0, 1.0], cyan);

    push_vertex(&mut verts, [0.35, -0.60, 0.0, 1.0], magenta);
    push_vertex(&mut verts, [0.35, 0.60, 0.0, 1.0], magenta);
    push_vertex(&mut verts, [0.90, -0.60, 0.0, 1.0], magenta);
    push_vertex(&mut verts, [0.90, 0.60, 0.0, 1.0], magenta);

    push_vertex(&mut verts, [-0.90, 0.0, 0.0, 1.0], lime);
    push_vertex(&mut verts, [-0.35, 0.0, 0.0, 1.0], lime);
    push_vertex(&mut verts, [0.35, 0.0, 0.0, 1.0], lime);
    push_vertex(&mut verts, [0.90, 0.0, 0.0, 1.0], lime);

    // Extra triangle list vertices [12..15] to prove switching back to TRIANGLELIST on the same
    // strip-cut PSO cleanly sets primitiveRestartEnable = 0 (required by Vulkan core).
    let orange = [1.0f32, 0.5, 0.0, 1.0];
    push_vertex(&mut verts, [-0.12, -0.85, 0.0, 1.0], orange);
    push_vertex(&mut verts, [0.12, -0.85, 0.0, 1.0], orange);
    push_vertex(&mut verts, [0.00, -0.55, 0.0, 1.0], orange);

    let vb_bytes = bytes_of_f32s(&verts);
    let ib16_tri = bytes_of_u16s(&[0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7]);
    let ib32_tri = bytes_of_u32s(&[0, 1, 2, 3, 0xFFFF_FFFF, 4, 5, 6, 7]);
    let ib16_line = bytes_of_u16s(&[8, 9, 0xFFFF, 10, 11]);
    let ib32_line = bytes_of_u32s(&[8, 9, 0xFFFF_FFFF, 10, 11]);
    let ib16_list = bytes_of_u16s(&[12, 13, 14]);
    let clear = [0.0f32, 0.0, 0.0, 1.0];

    let resources = vec![
        rtv_spec(3001, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        rtv_spec(3002, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        rtv_spec(3003, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        rtv_spec(3004, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        buffer_spec(3010, vb_bytes.len(), true, false),
        buffer_spec(3011, ib16_tri.len(), true, false),
        buffer_spec(3012, ib32_tri.len(), true, false),
        buffer_spec(3013, ib16_line.len(), true, false),
        buffer_spec(3014, ib32_line.len(), true, false),
        buffer_spec(3015, ib16_list.len(), true, false),
        buffer_spec(3021, RB_BYTES, false, true),
        buffer_spec(3022, RB_BYTES, false, true),
        buffer_spec(3023, RB_BYTES, false, true),
        buffer_spec(3024, RB_BYTES, false, true),
    ];

    let mut cmds = Vec::new();
    for (rt_id, pso_id, topo, ib_id, ib_fmt, idx_cnt, rb_id, draw_list_after) in [
        (
            3001,
            367_300,
            D3D_TOPOLOGY_TRIANGLESTRIP,
            3011,
            DXGI_FORMAT_R16_UINT,
            9,
            3021,
            true,
        ),
        (
            3002,
            367_301,
            D3D_TOPOLOGY_TRIANGLESTRIP,
            3012,
            DXGI_FORMAT_R32_UINT,
            9,
            3022,
            false,
        ),
        (
            3003,
            367_300,
            D3D_TOPOLOGY_LINESTRIP,
            3013,
            DXGI_FORMAT_R16_UINT,
            5,
            3023,
            false,
        ),
        (
            3004,
            367_301,
            D3D_TOPOLOGY_LINESTRIP,
            3014,
            DXGI_FORMAT_R32_UINT,
            5,
            3024,
            false,
        ),
    ] {
        cmds.push(D3d12ExecCommand::ClearRtv {
            resource_id: rt_id,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear,
            rects: Vec::new(),
        });
        cmds.push(D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
            dsv: None,
        });
        cmds.push(D3d12ExecCommand::SetViewports(vec![[
            0.0, 0.0, W as f32, H as f32, 0.0, 1.0,
        ]]));
        cmds.push(D3d12ExecCommand::SetScissors(vec![[
            0, 0, W as i32, H as i32,
        ]]));
        cmds.push(D3d12ExecCommand::SetTopology(topo));
        cmds.push(D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(3010, 0, 32)],
        });
        cmds.push(D3d12ExecCommand::SetIndexBuffer(Some((ib_id, 0, ib_fmt))));
        cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
            pso_id,
            bindings: Vec::new(),
            index_count: idx_cnt,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        });
        if draw_list_after {
            // Switch same strip-cut PSO to TRIANGLELIST mid-command-list (must disable restart).
            cmds.push(D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST));
            cmds.push(D3d12ExecCommand::SetIndexBuffer(Some((
                3015,
                0,
                DXGI_FORMAT_R16_UINT,
            ))));
            cmds.push(D3d12ExecCommand::DrawIndexedInstanced {
                pso_id,
                bindings: Vec::new(),
                index_count: 3,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            });
        }
        cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: rt_id,
            src_mip: 0,
            src_array_slice: 0,
        });
    }

    let rbs = run_batch(
        &mut exec,
        &resources,
        &[
            (3010, &vb_bytes),
            (3011, &ib16_tri),
            (3012, &ib32_tri),
            (3013, &ib16_line),
            (3014, &ib32_line),
            (3015, &ib16_list),
        ],
        &[
            (3021, RB_BYTES),
            (3022, RB_BYTES),
            (3023, RB_BYTES),
            (3024, RB_BYTES),
        ],
        &[pso_cut16, pso_cut32],
        &cmds,
        "ib_strip_cut_restart",
    );

    let stride_px = ROW_PITCH / 4;
    // Verify TRIANGLESTRIP restarts (both R16_UINT 0xFFFF and R32_UINT 0xFFFFFFFF).
    for (label, rb_id, check_orange) in [
        ("TRIANGLESTRIP_R16_0xFFFF", 3021, true),
        ("TRIANGLESTRIP_R32_0xFFFFFFFF", 3022, false),
    ] {
        let bytes = &rbs.iter().find(|(id, _)| *id == rb_id).unwrap().1;
        assert_rgba_near(
            &format!("{label}:left_cyan"),
            pixel_at(bytes, stride_px, 12, 16),
            [0, 255, 255, 255],
            1,
        );
        assert_rgba_near(
            &format!("{label}:right_magenta"),
            pixel_at(bytes, stride_px, 52, 16),
            [255, 0, 255, 255],
            1,
        );
        // Entire middle band x in [24..40], y in [8..22] MUST stay pure clear black (no bridge!).
        for y in 8..22u32 {
            for x in 24..40u32 {
                assert_rgba_near(
                    &format!("{label}:gap_{x}_{y}"),
                    pixel_at(bytes, stride_px, x, y),
                    [0, 0, 0, 255],
                    0,
                );
            }
        }
        if check_orange {
            assert_rgba_near(
                &format!("{label}:mid_bottom_orange_trilist"),
                pixel_at(bytes, stride_px, 32, 27),
                [255, 128, 0, 255],
                2,
            );
        }
    }

    // Verify LINESTRIP restarts (both R16_UINT 0xFFFF and R32_UINT 0xFFFFFFFF).
    for (label, rb_id) in [
        ("LINESTRIP_R16_0xFFFF", 3023),
        ("LINESTRIP_R32_0xFFFFFFFF", 3024),
    ] {
        let bytes = &rbs.iter().find(|(id, _)| *id == rb_id).unwrap().1;
        let mut left_hits = 0usize;
        let mut right_hits = 0usize;
        let mut gap_hits = 0usize;
        for y in 0..H {
            for x in 4..20u32 {
                if pixel_at(bytes, stride_px, x, y)[1] > 200 {
                    left_hits += 1;
                }
            }
            for x in 44..60u32 {
                if pixel_at(bytes, stride_px, x, y)[1] > 200 {
                    right_hits += 1;
                }
            }
            for x in 24..40u32 {
                if pixel_at(bytes, stride_px, x, y)[1] > 0 {
                    gap_hits += 1;
                }
            }
        }
        assert!(
            left_hits >= 10,
            "{label}: expected left line segment hits >= 10, got {left_hits}"
        );
        assert!(
            right_hits >= 10,
            "{label}: expected right line segment hits >= 10, got {right_hits}"
        );
        assert_eq!(
            gap_hits, 0,
            "{label}: line strip bridged across restart cut gap ({gap_hits} lit pixels)"
        );
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry367_dynamic_topology_mid_cmdlist_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("dynamic_topology") else {
        return;
    };

    const W: u32 = 128;
    const H: u32 = 160;
    const ROW_PITCH: u32 = 512;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION0;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let vs = compile_hlsl_stage_opt("e367_topo_vs", vs_hlsl, "main", "vs_5_1");
    let ps = compile_hlsl_stage_opt("e367_topo_ps", ps_hlsl, "main", "ps_5_1");
    let pso = default_gfx_pso(
        367_400,
        vs,
        ps,
        pos_col_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    // Divide vertical NDC [-1, +1] into 5 non-overlapping bands (top to bottom):
    // Band 0 (y in [0.68, 0.92]):  TRIANGLELIST (red)
    // Band 1 (y in [0.28, 0.52]):  TRIANGLESTRIP (green)
    // Band 2 (y = 0.00):           LINELIST (blue, 2 disconnected segments)
    // Band 3 (y = -0.40):          LINESTRIP (cyan, continuous zig-zag)
    // Band 4 (y = -0.80):          POINTLIST (yellow, 4 isolated points)
    let mut verts = Vec::new();

    let red = [1.0f32, 0.0, 0.0, 1.0];
    let green = [0.0f32, 1.0, 0.0, 1.0];
    let blue = [0.0f32, 0.0, 1.0, 1.0];
    let cyan = [0.0f32, 1.0, 1.0, 1.0];
    let yellow = [1.0f32, 1.0, 0.0, 1.0];

    // [0..6]: TRIANGLELIST
    push_quad_tri_list(&mut verts, -0.75, 0.68, 0.75, 0.92, red);
    // [6..10]: TRIANGLESTRIP
    push_vertex(&mut verts, [-0.75, 0.28, 0.0, 1.0], green);
    push_vertex(&mut verts, [-0.75, 0.52, 0.0, 1.0], green);
    push_vertex(&mut verts, [0.75, 0.28, 0.0, 1.0], green);
    push_vertex(&mut verts, [0.75, 0.52, 0.0, 1.0], green);
    // [10..14]: LINELIST (two disconnected horizontal segments with gap x in [-0.2, 0.2])
    push_vertex(&mut verts, [-0.75, 0.0, 0.0, 1.0], blue);
    push_vertex(&mut verts, [-0.25, 0.0, 0.0, 1.0], blue);
    push_vertex(&mut verts, [0.25, 0.0, 0.0, 1.0], blue);
    push_vertex(&mut verts, [0.75, 0.0, 0.0, 1.0], blue);
    // [14..17]: LINESTRIP (3 connected vertices from left to right)
    push_vertex(&mut verts, [-0.75, -0.40, 0.0, 1.0], cyan);
    push_vertex(&mut verts, [0.00, -0.40, 0.0, 1.0], cyan);
    push_vertex(&mut verts, [0.75, -0.40, 0.0, 1.0], cyan);
    // [17..21]: POINTLIST (4 points)
    for px in [-0.60f32, -0.20, 0.20, 0.60] {
        push_vertex(&mut verts, [px, -0.80, 0.0, 1.0], yellow);
    }

    let vb_bytes = bytes_of_f32s(&verts);
    let resources = vec![
        rtv_spec(4001, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        buffer_spec(4002, vb_bytes.len(), true, false),
        buffer_spec(4003, RB_BYTES, false, true),
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 4001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(4001, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(4002, 0, 32)],
        },
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_400,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLESTRIP),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_400,
            bindings: Vec::new(),
            vertex_count: 4,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_LINELIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_400,
            bindings: Vec::new(),
            vertex_count: 4,
            instance_count: 1,
            first_vertex: 10,
            first_instance: 0,
        },
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_LINESTRIP),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_400,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 14,
            first_instance: 0,
        },
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_POINTLIST),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_400,
            bindings: Vec::new(),
            vertex_count: 4,
            instance_count: 1,
            first_vertex: 17,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 4003,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 4001,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rbs = run_batch(
        &mut exec,
        &resources,
        &[(4002, &vb_bytes)],
        &[(4003, RB_BYTES)],
        &[pso],
        &cmds,
        "dynamic_topology_mid_cmdlist",
    );
    let bytes = &rbs[0].1;
    let stride_px = ROW_PITCH / 4;

    // Band 0: TRIANGLELIST red (NDC y=0.80 -> screen y=16).
    assert_rgba_near(
        "TRIANGLELIST",
        pixel_at(bytes, stride_px, 64, 16),
        [255, 0, 0, 255],
        1,
    );
    // Band 1: TRIANGLESTRIP green (NDC y=0.40 -> screen y=48).
    assert_rgba_near(
        "TRIANGLESTRIP",
        pixel_at(bytes, stride_px, 64, 48),
        [0, 255, 0, 255],
        1,
    );

    // Band 2: LINELIST blue (NDC y=0.0 -> screen y=80), left & right hit, center gap empty.
    let mut ll_left = 0usize;
    let mut ll_right = 0usize;
    let mut ll_gap = 0usize;
    for y in 74..86u32 {
        for x in 18..46u32 {
            if pixel_at(bytes, stride_px, x, y)[2] > 200 {
                ll_left += 1;
            }
        }
        for x in 82..110u32 {
            if pixel_at(bytes, stride_px, x, y)[2] > 200 {
                ll_right += 1;
            }
        }
        for x in 56..72u32 {
            if pixel_at(bytes, stride_px, x, y)[2] > 0 {
                ll_gap += 1;
            }
        }
    }
    assert!(
        ll_left >= 20 && ll_right >= 20,
        "LINELIST missing segments: left={ll_left} right={ll_right}"
    );
    assert_eq!(ll_gap, 0, "LINELIST unexpectedly drew in gap");

    // Band 3: LINESTRIP cyan (NDC y=-0.40 -> screen y=112), continuous including center.
    let mut ls_center = 0usize;
    for y in 106..118u32 {
        for x in 56..72u32 {
            let p = pixel_at(bytes, stride_px, x, y);
            if p[1] > 200 && p[2] > 200 {
                ls_center += 1;
            }
        }
    }
    assert!(
        ls_center >= 10,
        "LINESTRIP missing continuous center segment: {ls_center}"
    );

    // Band 4: POINTLIST yellow (NDC y=-0.80 -> screen y=144), exactly 4 isolated points.
    let mut pt_hits = 0usize;
    let mut pt_gap = 0usize;
    for y in 138..150u32 {
        for x in 0..W {
            let p = pixel_at(bytes, stride_px, x, y);
            if p[0] > 200 && p[1] > 200 {
                pt_hits += 1;
            }
        }
        // Center x=64 is midway between -0.20 and +0.20 points -> must be empty!
        if pixel_at(bytes, stride_px, 64, y)[0] > 0 {
            pt_gap += 1;
        }
    }
    assert!(
        pt_hits >= 4,
        "POINTLIST expected >= 4 lit pixels, got {pt_hits}"
    );
    assert_eq!(pt_gap, 0, "POINTLIST drew unexpected pixel between points");

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry367_dynamic_blend_factor_and_stencil_ref_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("blend_factor_stencil_ref") else {
        return;
    };

    const W: u32 = 96;
    const H: u32 = 32;
    const ROW_PITCH: u32 = 512;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION0;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let vs_bf = compile_hlsl_stage_opt("e367_bf_vs", vs_hlsl, "main", "vs_5_1");
    let ps_bf = compile_hlsl_stage_opt("e367_bf_ps", ps_hlsl, "main", "ps_5_1");
    let mut pso_bf = default_gfx_pso(
        367_500,
        vs_bf,
        ps_bf,
        pos_col_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_bf.blend_enable[0] = true;
    pso_bf.src_blend[0] = D3D12_BLEND_BLEND_FACTOR;
    pso_bf.dst_blend[0] = D3D12_BLEND_INV_BLEND_FACTOR;
    pso_bf.src_blend_alpha[0] = D3D12_BLEND_ALPHA_FACTOR;
    pso_bf.dst_blend_alpha[0] = D3D12_BLEND_INV_ALPHA_FACTOR;

    // Stencil write PSO (REPLACE stencil with dynamic SetStencilRef, color write mask 0).
    let vs_sw = compile_hlsl_stage_opt("e367_sw_vs", vs_hlsl, "main", "vs_5_1");
    let ps_sw = compile_hlsl_stage_opt("e367_sw_ps", ps_hlsl, "main", "ps_5_1");
    let mut pso_stencil_write = default_gfx_pso(
        367_501,
        vs_sw,
        ps_sw,
        pos_col_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_stencil_write.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    pso_stencil_write.stencil_enable = true;
    pso_stencil_write.write_mask[0] = 0;
    let stencil_write_op = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_REPLACE,
        depth_fail_op: D3D12_STENCIL_OP_REPLACE,
        pass_op: D3D12_STENCIL_OP_REPLACE,
        func: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    pso_stencil_write.front_stencil = stencil_write_op;
    pso_stencil_write.back_stencil = stencil_write_op;

    // Stencil test PSO (EQUAL dynamic SetStencilRef, no stencil write).
    let vs_st = compile_hlsl_stage_opt("e367_st_vs", vs_hlsl, "main", "vs_5_1");
    let ps_st = compile_hlsl_stage_opt("e367_st_ps", ps_hlsl, "main", "ps_5_1");
    let mut pso_stencil_test = default_gfx_pso(
        367_502,
        vs_st,
        ps_st,
        pos_col_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    pso_stencil_test.dsv_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    pso_stencil_test.stencil_enable = true;
    pso_stencil_test.stencil_write_mask = 0;
    let stencil_test_op = D3d12ExecStencilOpDesc {
        fail_op: D3D12_STENCIL_OP_KEEP,
        depth_fail_op: D3D12_STENCIL_OP_KEEP,
        pass_op: D3D12_STENCIL_OP_KEEP,
        func: D3D12_COMPARISON_FUNC_EQUAL,
    };
    pso_stencil_test.front_stencil = stencil_test_op;
    pso_stencil_test.back_stencil = stencil_test_op;

    let mut verts = Vec::new();
    // 3 vertical bands for both tests:
    // [0..6]: left x in [-1.0, -0.333]
    // [6..12]: middle x in [-0.333, 0.333]
    // [12..18]: right x in [0.333, 1.0]
    push_quad_tri_list(
        &mut verts,
        -1.0,
        -1.0,
        -1.0 / 3.0,
        1.0,
        [1.0, 1.0, 1.0, 1.0],
    );
    push_quad_tri_list(
        &mut verts,
        -1.0 / 3.0,
        -1.0,
        1.0 / 3.0,
        1.0,
        [1.0, 1.0, 1.0, 1.0],
    );
    push_quad_tri_list(&mut verts, 1.0 / 3.0, -1.0, 1.0, 1.0, [1.0, 1.0, 1.0, 1.0]);
    // Fullscreen colored quads for stencil test passes:
    // [18..24]: red, [24..30]: green, [30..36]: blue, [36..42]: yellow (unmatched ref!)
    push_quad_tri_list(&mut verts, -1.0, -1.0, 1.0, 1.0, [1.0, 0.0, 0.0, 1.0]);
    push_quad_tri_list(&mut verts, -1.0, -1.0, 1.0, 1.0, [0.0, 1.0, 0.0, 1.0]);
    push_quad_tri_list(&mut verts, -1.0, -1.0, 1.0, 1.0, [0.0, 0.0, 1.0, 1.0]);
    push_quad_tri_list(&mut verts, -1.0, -1.0, 1.0, 1.0, [1.0, 1.0, 0.0, 1.0]);

    let vb_bytes = bytes_of_f32s(&verts);
    let bg = [0.20f32, 0.40, 0.60, 0.50];
    let bg_f = bg.map(to_u8_unorm).map(|c| c as f32 / 255.0);

    let bf0 = [0.25f32, 0.50, 0.75, 1.00];
    let bf1 = [0.80f32, 0.20, 0.40, 0.50];
    let bf2 = [1.00f32, 1.00, 0.00, 0.25];

    let resources = vec![
        rtv_spec(5001, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        rtv_spec(5002, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        dsv_spec(5003, W, H, DXGI_FORMAT_D24_UNORM_S8_UINT),
        buffer_spec(5004, vb_bytes.len(), true, false),
        buffer_spec(5005, RB_BYTES, false, true),
        buffer_spec(5006, RB_BYTES, false, true),
    ];

    let cmds = vec![
        // Part 1: Dynamic OMSetBlendFactor mid-render-pass.
        D3d12ExecCommand::ClearRtv {
            resource_id: 5001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: bg,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(5001, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(5004, 0, 32)],
        },
        D3d12ExecCommand::SetBlendFactor(bf0),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_500,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetBlendFactor(bf1),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_500,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::SetBlendFactor(bf2),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_500,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 5005,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 5001,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Part 2: Dynamic OMSetStencilRef mid-render-pass.
        D3d12ExecCommand::ClearRtv {
            resource_id: 5002,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 5003,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(5002, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(5003, 0)),
        },
        D3d12ExecCommand::SetStencilRef(0x12),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_501,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(0x34),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_501,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(0x56),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_501,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 12,
            first_instance: 0,
        },
        // Now test with dynamic stencil refs in the same render pass!
        D3d12ExecCommand::SetStencilRef(0x12),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_502,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 18,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(0x34),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_502,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 24,
            first_instance: 0,
        },
        D3d12ExecCommand::SetStencilRef(0x56),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_502,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 30,
            first_instance: 0,
        },
        // Unmatched ref 0x99 must draw nothing (no yellow anywhere).
        D3d12ExecCommand::SetStencilRef(0x99),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_502,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 36,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 5006,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 5002,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rbs = run_batch(
        &mut exec,
        &resources,
        &[(5004, &vb_bytes)],
        &[(5005, RB_BYTES), (5006, RB_BYTES)],
        &[pso_bf, pso_stencil_write, pso_stencil_test],
        &cmds,
        "blend_factor_stencil_ref",
    );
    let stride_px = ROW_PITCH / 4;

    let bf_bytes = &rbs.iter().find(|(id, _)| *id == 5005).unwrap().1;
    for (name, x, bf) in [("left", 16, bf0), ("mid", 48, bf1), ("right", 80, bf2)] {
        let exp = [
            to_u8_unorm(1.0 * bf[0] + bg_f[0] * (1.0 - bf[0])),
            to_u8_unorm(1.0 * bf[1] + bg_f[1] * (1.0 - bf[1])),
            to_u8_unorm(1.0 * bf[2] + bg_f[2] * (1.0 - bf[2])),
            to_u8_unorm(1.0 * bf[3] + bg_f[3] * (1.0 - bf[3])),
        ];
        assert_rgba_near(
            &format!("blend_factor:{name}"),
            pixel_at(bf_bytes, stride_px, x, 16),
            exp,
            2,
        );
    }

    let st_bytes = &rbs.iter().find(|(id, _)| *id == 5006).unwrap().1;
    assert_rgba_near(
        "stencil:left_red",
        pixel_at(st_bytes, stride_px, 16, 16),
        [255, 0, 0, 255],
        1,
    );
    assert_rgba_near(
        "stencil:mid_green",
        pixel_at(st_bytes, stride_px, 48, 16),
        [0, 255, 0, 255],
        1,
    );
    assert_rgba_near(
        "stencil:right_blue",
        pixel_at(st_bytes, stride_px, 80, 16),
        [0, 0, 255, 255],
        1,
    );
    for y in 0..H {
        for x in 0..W {
            let p = pixel_at(st_bytes, stride_px, x, y);
            assert!(
                !(p[0] > 200 && p[1] > 200),
                "unexpected yellow pixel from unmatched stencil ref at ({x},{y}): {p:?}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry367_multi_viewport_scissor_clipping_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("multi_vp_scissor") else {
        return;
    };

    const W: u32 = 64;
    const H: u32 = 32;
    const ROW_PITCH: u32 = 256;
    const RB_BYTES: usize = (ROW_PITCH * H) as usize;

    let vs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION0;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;
    let ps_hlsl = r#"
struct PsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
float4 main(PsIn input) : SV_Target0 {
    return input.col;
}
"#;

    let vs = compile_hlsl_stage_opt("e367_vp_vs", vs_hlsl, "main", "vs_5_1");
    let ps = compile_hlsl_stage_opt("e367_vp_ps", ps_hlsl, "main", "ps_5_1");
    let pso_seq = default_gfx_pso(
        367_600,
        vs,
        ps,
        pos_col_input_elements(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let mut verts = Vec::new();
    push_quad_tri_list(&mut verts, -1.0, -1.0, 1.0, 1.0, [1.0, 0.25, 0.0, 1.0]);
    push_quad_tri_list(&mut verts, -1.0, -1.0, 1.0, 1.0, [0.0, 0.75, 1.0, 1.0]);
    let vb_bytes = bytes_of_f32s(&verts);
    let clear = [0.0f32, 0.0, 0.0, 1.0];

    let resources = vec![
        rtv_spec(6001, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        rtv_spec(6002, W, H, DXGI_FORMAT_R8G8B8A8_UNORM),
        buffer_spec(6003, vb_bytes.len(), true, false),
        buffer_spec(6004, RB_BYTES, false, true),
        buffer_spec(6005, RB_BYTES, false, true),
    ];

    // Part A: Sequential viewport + scissor switching mid-command-list (all Vulkan adapters).
    let cmds_seq = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 6001,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(6001, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(6003, 0, 32)],
        },
        // Viewport 0 (left half), clipped to tighter scissor [6, 6, 26, 24]
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 32.0, 32.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[6, 6, 26, 24]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_600,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Viewport 1 (right half), clipped to tighter scissor [38, 10, 58, 28]
        D3d12ExecCommand::SetViewports(vec![[32.0, 0.0, 32.0, 32.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[38, 10, 58, 28]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 367_600,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 6,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 6004,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 6001,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rbs_seq = run_batch(
        &mut exec,
        &resources,
        &[(6003, &vb_bytes)],
        &[(6004, RB_BYTES)],
        &[pso_seq],
        &cmds_seq,
        "seq_viewport_scissor",
    );
    let stride_px = ROW_PITCH / 4;
    let verify_two_clipped_viewports = |label: &str, bytes: &[u8]| {
        for y in 0..H {
            for x in 0..W {
                let p = pixel_at(bytes, stride_px, x, y);
                let in_left = (6..26).contains(&x) && (6..24).contains(&y);
                let in_right = (38..58).contains(&x) && (10..28).contains(&y);
                if in_left {
                    assert_rgba_near(&format!("{label}:left_{x}_{y}"), p, [255, 64, 0, 255], 2);
                } else if in_right {
                    assert_rgba_near(&format!("{label}:right_{x}_{y}"), p, [0, 191, 255, 255], 2);
                } else {
                    assert_rgba_near(&format!("{label}:clip_{x}_{y}"), p, [0, 0, 0, 255], 0);
                }
            }
        }
    };
    verify_two_clipped_viewports("seq", &rbs_seq[0].1);

    // Part B: Simultaneous multi-viewport array + per-viewport scissor array via GS SV_ViewportArrayIndex.
    if exec.vk_device().supports_geometry_shader() && exec.vk_device().supports_multi_viewport() {
        let vs_gs_hlsl = r#"
struct VsIn {
    float4 pos : POSITION0;
    float4 col : COLOR0;
};
struct VsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VsOut main(VsIn input) {
    VsOut o;
    o.pos = input.pos;
    o.col = input.col;
    return o;
}
"#;
        let gs_hlsl = r#"
struct GsIn {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
struct GsOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint vp_idx : SV_ViewportArrayIndex;
};
[maxvertexcount(6)]
void main(triangle GsIn input[3], inout TriangleStream<GsOut> stream) {
    GsOut o;
    [unroll]
    for (int i = 0; i < 3; i++) {
        o.pos = input[i].pos;
        o.col = float4(1.0, 0.25, 0.0, 1.0);
        o.vp_idx = 0;
        stream.Append(o);
    }
    stream.RestartStrip();
    [unroll]
    for (int j = 0; j < 3; j++) {
        o.pos = input[j].pos;
        o.col = float4(0.0, 0.75, 1.0, 1.0);
        o.vp_idx = 1;
        stream.Append(o);
    }
    stream.RestartStrip();
}
"#;
        let vs_g = compile_hlsl_stage_opt("e367_mvp_vs", vs_gs_hlsl, "main", "vs_5_0");
        let gs_g = compile_hlsl_stage_opt("e367_mvp_gs", gs_hlsl, "main", "gs_5_0");
        let ps_g = compile_hlsl_stage_opt("e367_mvp_ps", ps_hlsl, "main", "ps_5_0");
        let mut pso_mvp = default_gfx_pso(
            367_601,
            vs_g,
            ps_g,
            pos_col_input_elements(),
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
        pso_mvp.gs_spirv = Some(gs_g.spirv);

        let cmds_mvp = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 6002,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: clear,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(6002, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetTopology(D3D_TOPOLOGY_TRIANGLELIST),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(6003, 0, 32)],
            },
            // Both viewports and both scissor rects bound simultaneously in a single draw!
            D3d12ExecCommand::SetViewports(vec![
                [0.0, 0.0, 32.0, 32.0, 0.0, 1.0],
                [32.0, 0.0, 32.0, 32.0, 0.0, 1.0],
            ]),
            D3d12ExecCommand::SetScissors(vec![[6, 6, 26, 24], [38, 10, 58, 28]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 367_601,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 6005,
                dst_offset: 0,
                row_pitch: ROW_PITCH,
                width: W,
                height: H,
                src_tex_id: 6002,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let rbs_mvp = run_batch(
            &mut exec,
            &resources,
            &[(6003, &vb_bytes)],
            &[(6005, RB_BYTES)],
            &[pso_mvp],
            &cmds_mvp,
            "simultaneous_multi_viewport_scissor",
        );
        verify_two_clipped_viewports("mvp", &rbs_mvp[0].1);
    } else {
        eprintln!("[entry367 note] simultaneous multi-viewport GS sub-check skipped (feature unavailable)");
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}
