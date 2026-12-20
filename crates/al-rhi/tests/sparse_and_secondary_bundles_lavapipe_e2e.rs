//! Live Mesa Lavapipe E2E verification for Entry #307:
//! 1. Dynamic rendering secondary command buffers (`VK_COMMAND_BUFFER_LEVEL_SECONDARY` +
//!    `VkCommandBufferInheritanceRenderingInfo` +
//!    `VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT` + `vkCmdExecuteCommands`) invoked via
//!    `D3d12ExecCommand::ExecuteBundle` with color, depth, depth-stencil, and MSAA inheritance,
//!    nested bundles, and dynamic state invalidation across primary/secondary boundaries.
//! 2. Sparse / reserved tiled resources (`sparseBinding`, `sparseResidencyBuffer`,
//!    `sparseResidencyImage2D`, `vkGetImageSparseMemoryRequirements2` / legacy fallback,
//!    `vkQueueBindSparse`) across buffers, color 2D images, and depth 2D images, including
//!    `ReuseSingleTile`, `Skip`, `Null` unbind, out-of-bounds rejection without state drift, and
//!    live GPU readback of mapped sparse tiles when advertised by the adapter.
//!
//! Every live Vulkan test gracefully skips when no Vulkan ICD is present (so headless CI stays
//! green).

use al_rhi::d3d12_vk_exec::{
    D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecInputElement,
    D3d12ExecRenderTarget, D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecStencilOpDesc,
    D3d12ExecTileCoordinate, D3d12ExecTileRange, D3d12ExecTileRangeFlag, D3d12ExecTileRegion,
    D3d12VkExecutor, D3D12_STANDARD_TILE_SIZE_BYTES,
};
use al_rhi::vulkan::VulkanDevice;

const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;
const OP_CAPABILITY: u16 = 17;
const CAP_SHADER: u32 = 1;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const BUILTIN_POSITION: u32 = 0;
const VK_IMAGE_ASPECT_COLOR_BIT: u32 = 0x1;
const VK_IMAGE_ASPECT_DEPTH_BIT: u32 = 0x2;

struct SpvBuilder {
    next_id: u32,
    caps: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    decorations: Vec<u32>,
    types: Vec<u32>,
    globals: Vec<u32>,
    body: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types: Vec::new(),
            globals: Vec::new(),
            body: Vec::new(),
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(buf: &mut Vec<u32>, op: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        buf.push((wc << 16) | u32::from(op));
        buf.extend_from_slice(operands);
    }

    fn finish(self) -> Vec<u32> {
        let mut out = vec![SPV_MAGIC, SPV_VERSION_1_5, 0, self.next_id, 0];
        out.extend_from_slice(&self.caps);
        Self::emit(&mut out, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.exec_modes);
        out.extend_from_slice(&self.decorations);
        out.extend_from_slice(&self.types);
        out.extend_from_slice(&self.globals);
        out.extend_from_slice(&self.body);
        out
    }
}

fn build_fullscreen_pos_vs_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
    let t_void = b.alloc();
    let t_fn = b.alloc();
    let t_f32 = b.alloc();
    let t_v3f = b.alloc();
    let t_v4f = b.alloc();
    let t_p_in_v3f = b.alloc();
    let t_p_out_v4f = b.alloc();
    let c_one = b.alloc();
    let v_in = b.alloc();
    let v_out = b.alloc();
    let fn_main = b.alloc();
    let lbl = b.alloc();
    let loaded = b.alloc();
    let x = b.alloc();
    let y = b.alloc();
    let z = b.alloc();
    let pos4 = b.alloc();
    let c_main = 0x6E69_616D_u32;

    SpvBuilder::emit(
        &mut b.entry_points,
        15,
        &[EXEC_MODEL_VERTEX, fn_main, c_main, 0, v_in, v_out],
    );
    SpvBuilder::emit(&mut b.decorations, 71, &[v_in, DEC_LOCATION, 0]);
    SpvBuilder::emit(
        &mut b.decorations,
        71,
        &[v_out, DEC_BUILTIN, BUILTIN_POSITION],
    );
    SpvBuilder::emit(&mut b.types, 19, &[t_void]);
    SpvBuilder::emit(&mut b.types, 33, &[t_fn, t_void]);
    SpvBuilder::emit(&mut b.types, 22, &[t_f32, 32]);
    SpvBuilder::emit(&mut b.types, 23, &[t_v3f, t_f32, 3]);
    SpvBuilder::emit(&mut b.types, 23, &[t_v4f, t_f32, 4]);
    SpvBuilder::emit(&mut b.types, 32, &[t_p_in_v3f, SC_INPUT, t_v3f]);
    SpvBuilder::emit(&mut b.types, 32, &[t_p_out_v4f, SC_OUTPUT, t_v4f]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_one, 1.0f32.to_bits()]);
    SpvBuilder::emit(&mut b.globals, 59, &[t_p_in_v3f, v_in, SC_INPUT]);
    SpvBuilder::emit(&mut b.globals, 59, &[t_p_out_v4f, v_out, SC_OUTPUT]);
    SpvBuilder::emit(&mut b.body, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::emit(&mut b.body, 248, &[lbl]);
    SpvBuilder::emit(&mut b.body, 61, &[t_v3f, loaded, v_in]);
    SpvBuilder::emit(&mut b.body, 81, &[t_f32, x, loaded, 0]);
    SpvBuilder::emit(&mut b.body, 81, &[t_f32, y, loaded, 1]);
    SpvBuilder::emit(&mut b.body, 81, &[t_f32, z, loaded, 2]);
    SpvBuilder::emit(&mut b.body, 80, &[t_v4f, pos4, x, y, z, c_one]);
    SpvBuilder::emit(&mut b.body, 62, &[v_out, pos4]);
    SpvBuilder::emit(&mut b.body, 253, &[]);
    SpvBuilder::emit(&mut b.body, 56, &[]);
    b.finish()
}

fn build_solid_color_ps_spirv(rgba: [f32; 4]) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
    let t_void = b.alloc();
    let t_fn = b.alloc();
    let t_f32 = b.alloc();
    let t_v4f = b.alloc();
    let t_p_out_v4f = b.alloc();
    let c_r = b.alloc();
    let c_g = b.alloc();
    let c_b = b.alloc();
    let c_a = b.alloc();
    let c_col = b.alloc();
    let v_out = b.alloc();
    let fn_main = b.alloc();
    let lbl = b.alloc();
    let c_main = 0x6E69_616D_u32;

    SpvBuilder::emit(
        &mut b.entry_points,
        15,
        &[EXEC_MODEL_FRAGMENT, fn_main, c_main, 0, v_out],
    );
    SpvBuilder::emit(
        &mut b.exec_modes,
        16,
        &[fn_main, EXEC_MODE_ORIGIN_UPPER_LEFT],
    );
    SpvBuilder::emit(&mut b.decorations, 71, &[v_out, DEC_LOCATION, 0]);
    SpvBuilder::emit(&mut b.types, 19, &[t_void]);
    SpvBuilder::emit(&mut b.types, 33, &[t_fn, t_void]);
    SpvBuilder::emit(&mut b.types, 22, &[t_f32, 32]);
    SpvBuilder::emit(&mut b.types, 23, &[t_v4f, t_f32, 4]);
    SpvBuilder::emit(&mut b.types, 32, &[t_p_out_v4f, SC_OUTPUT, t_v4f]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_r, rgba[0].to_bits()]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_g, rgba[1].to_bits()]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_b, rgba[2].to_bits()]);
    SpvBuilder::emit(&mut b.types, 43, &[t_f32, c_a, rgba[3].to_bits()]);
    SpvBuilder::emit(&mut b.types, 44, &[t_v4f, c_col, c_r, c_g, c_b, c_a]);
    SpvBuilder::emit(&mut b.globals, 59, &[t_p_out_v4f, v_out, SC_OUTPUT]);
    SpvBuilder::emit(&mut b.body, 54, &[t_void, fn_main, 0, t_fn]);
    SpvBuilder::emit(&mut b.body, 248, &[lbl]);
    SpvBuilder::emit(&mut b.body, 62, &[v_out, c_col]);
    SpvBuilder::emit(&mut b.body, 253, &[]);
    SpvBuilder::emit(&mut b.body, 56, &[]);
    b.finish()
}

fn fullscreen_quad_pos_bytes(z: f32) -> Vec<u8> {
    let verts: [[f32; 3]; 6] = [
        [-1.0, -1.0, z],
        [1.0, -1.0, z],
        [1.0, 1.0, z],
        [-1.0, -1.0, z],
        [1.0, 1.0, z],
        [-1.0, 1.0, z],
    ];
    let mut out = Vec::with_capacity(verts.len() * 12);
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn basic_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    sample_count: u32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
    dsv_format: u32,
) -> D3d12ExecGraphicsPsoSpec {
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings: Vec::new(),
        vs_inputs: vec![("POSITION".to_owned(), 0, 0)],
        input_elements: vec![D3d12ExecInputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            dxgi_format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }],
        fill_mode: 3, // SOLID
        cull_mode: 1, // NONE
        front_ccw: true,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write,
        depth_func,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format,
    }
}

fn open_exec_or_skip() -> Option<D3d12VkExecutor> {
    let dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("SKIP: VulkanDevice unavailable ({e})");
            return None;
        }
    };
    let tmp_dir = std::env::temp_dir().join(format!(
        "al-rhi-entry307-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    match D3d12VkExecutor::new_with_cache_dir(dev, &tmp_dir) {
        Ok(exec) => Some(exec),
        Err(e) => {
            eprintln!("SKIP: D3d12VkExecutor unavailable ({e})");
            None
        }
    }
}

fn pixel_rgba(buf: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let off = (y * width + x) * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

#[test]
fn live_lavapipe_secondary_bundle_draws_exact_pixels_and_preserves_inline() {
    let Some(mut exec) = open_exec_or_skip() else {
        return;
    };
    const W: usize = 64;
    const H: usize = 64;

    let vs = build_fullscreen_pos_vs_spirv();
    let quad = fullscreen_quad_pos_bytes(0.5);
    let res_specs = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: quad.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W as u32,
                height: H as u32,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W as u32,
                height: H as u32,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_D32_FLOAT,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: (W * H * 4) as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let psos = vec![
        basic_gfx_pso(
            1,
            vs.clone(),
            build_solid_color_ps_spirv([1.0, 0.0, 0.0, 1.0]), // red (inline before bundle)
            1,
            true,
            true,
            4, // LESS_EQUAL
            DXGI_FORMAT_D32_FLOAT,
        ),
        basic_gfx_pso(
            2,
            vs.clone(),
            build_solid_color_ps_spirv([0.0, 1.0, 0.0, 1.0]), // green (secondary bundle)
            1,
            true,
            true,
            4,
            DXGI_FORMAT_D32_FLOAT,
        ),
        basic_gfx_pso(
            3,
            vs.clone(),
            build_solid_color_ps_spirv([1.0, 1.0, 0.0, 1.0]), // yellow (nested bundle)
            1,
            true,
            true,
            4,
            DXGI_FORMAT_D32_FLOAT,
        ),
        basic_gfx_pso(
            4,
            vs,
            build_solid_color_ps_spirv([0.0, 1.0, 1.0, 1.0]), // cyan (inline after bundle)
            1,
            true,
            true,
            4,
            DXGI_FORMAT_D32_FLOAT,
        ),
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 1.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 3,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(2, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(3, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 32, H as i32]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(1, 0, 12)],
        },
        // 1. Inline red draw on left half [0..32, 0..64].
        D3d12ExecCommand::DrawInstanced {
            pso_id: 1,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // 2. Secondary command buffer bundle: green right half + nested yellow corner.
        D3d12ExecCommand::ExecuteBundle(vec![
            D3d12ExecCommand::SetScissors(vec![[32, 0, 64, 64]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 2,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ExecuteBundle(vec![
                D3d12ExecCommand::SetScissors(vec![[48, 48, 64, 64]]),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 3,
                    bindings: Vec::new(),
                    vertex_count: 6,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            ]),
        ]),
        // 3. Inline cyan draw after bundle (proves primary dynamic state cache reset).
        D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 4,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 4,
            dst_offset: 0,
            row_pitch: (W * 4) as u32,
            width: W as u32,
            height: H as u32,
            src_tex_id: 2,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &res_specs,
            &[(1, quad.as_slice())],
            &[(4, W * H * 4)],
            &psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute secondary bundle batch");
    assert_eq!(out.draw_calls, 4, "expected 2 inline + 2 bundle draw calls");
    let data = &out
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 4)
        .expect("readback")
        .1;
    let p_red = pixel_rgba(data, W, 16, 32);
    let p_green = pixel_rgba(data, W, 40, 16);
    let p_yellow = pixel_rgba(data, W, 56, 56);
    let p_cyan = pixel_rgba(data, W, 8, 8);
    assert_eq!(p_red, [255, 0, 0, 255], "inline red preserved");
    assert_eq!(p_green, [0, 255, 0, 255], "secondary bundle green");
    assert_eq!(p_yellow, [255, 255, 0, 255], "nested secondary yellow");
    assert_eq!(p_cyan, [0, 255, 255, 255], "post-bundle inline cyan");
    eprintln!(
        "[entry307] secondary bundle E2E PASS: red={p_red:?} green={p_green:?} yellow={p_yellow:?} cyan={p_cyan:?} draws={}",
        out.draw_calls
    );
}

#[test]
fn live_lavapipe_secondary_bundle_depth_stencil_and_msaa_inheritance() {
    let Some(mut exec) = open_exec_or_skip() else {
        return;
    };
    const W: usize = 32;
    const H: usize = 32;

    let vs = build_fullscreen_pos_vs_spirv();
    let quad = fullscreen_quad_pos_bytes(0.5);
    let res_specs = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: quad.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W as u32,
                height: H as u32,
                mip_levels: 1,
                sample_count: 4,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W as u32,
                height: H as u32,
                mip_levels: 1,
                sample_count: 4,
                dxgi_format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W as u32,
                height: H as u32,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 5,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: (W * H * 4) as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let pso = basic_gfx_pso(
        1,
        vs,
        build_solid_color_ps_spirv([0.0, 0.0, 1.0, 1.0]), // blue
        4,
        true,
        true,
        4, // LESS_EQUAL
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    );
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 3,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(2, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(3, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(1, 0, 12)],
        },
        // Secondary bundle inheriting 4x MSAA + D32_SFLOAT_S8_UINT clears to red and draws blue right half.
        D3d12ExecCommand::ExecuteBundle(vec![
            D3d12ExecCommand::SetScissors(vec![[16, 0, 32, 32]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 1,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ]),
        D3d12ExecCommand::ResolveSubresource {
            dst_id: 4,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: 2,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W as u32, H as u32],
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 5,
            dst_offset: 0,
            row_pitch: (W * 4) as u32,
            width: W as u32,
            height: H as u32,
            src_tex_id: 4,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let out = exec
        .execute_batch(
            &res_specs,
            &[(1, quad.as_slice())],
            &[(5, W * H * 4)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute msaa+ds secondary bundle");
    let data = &out
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 5)
        .expect("readback")
        .1;
    let p_left = pixel_rgba(data, W, 8, 16);
    let p_right = pixel_rgba(data, W, 24, 16);
    assert_eq!(p_left, [255, 0, 0, 255], "cleared MSAA red");
    assert_eq!(p_right, [0, 0, 255, 255], "secondary MSAA+DS blue");
    eprintln!(
        "[entry307] MSAA4x + D32S8 secondary inheritance PASS: left={p_left:?} right={p_right:?}"
    );
}

#[test]
fn live_lavapipe_secondary_bundle_dynamic_depth_bias_override() {
    let Some(mut exec) = open_exec_or_skip() else {
        return;
    };
    const W: usize = 8;
    const H: usize = 8;
    let vs = build_fullscreen_pos_vs_spirv();
    let quad = fullscreen_quad_pos_bytes(0.5);
    let res_specs = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: quad.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W as u32,
                height: H as u32,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W as u32,
                height: H as u32,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_D32_FLOAT,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: (W * H * 4) as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let psos = vec![
        basic_gfx_pso(
            1,
            vs.clone(),
            build_solid_color_ps_spirv([0.0, 1.0, 0.0, 1.0]), // green base
            1,
            true,
            true,
            2, // LESS
            DXGI_FORMAT_D32_FLOAT,
        ),
        basic_gfx_pso(
            2,
            vs,
            build_solid_color_ps_spirv([1.0, 0.0, 1.0, 1.0]), // magenta biased inside bundle
            1,
            true,
            true,
            2, // LESS
            DXGI_FORMAT_D32_FLOAT,
        ),
    ];
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 2,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 3,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1,
            depth: 1.0,
            stencil: 0,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(2, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(3, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(1, 0, 12)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 1,
            bindings: Vec::new(),
            vertex_count: 6,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::ExecuteBundle(vec![
            D3d12ExecCommand::SetDepthBias {
                constant_factor: -1024.0,
                clamp: 0.0,
                slope_factor: 0.0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 2,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ]),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 4,
            dst_offset: 0,
            row_pitch: (W * 4) as u32,
            width: W as u32,
            height: H as u32,
            src_tex_id: 2,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let out = exec
        .execute_batch(
            &res_specs,
            &[(1, quad.as_slice())],
            &[(4, W * H * 4)],
            &psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute secondary depth bias bundle");
    let data = &out
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 4)
        .expect("readback")
        .1;
    let px = pixel_rgba(data, W, 4, 4);
    assert_eq!(
        px,
        [255, 0, 255, 255],
        "secondary depth bias lifted magenta"
    );
    eprintln!("[entry307] secondary bundle dynamic depth bias PASS: rgba={px:?}");
}

#[test]
fn live_lavapipe_sparse_caps_and_reserved_buffer_and_image_2d_bind_unbind() {
    let Some(mut exec) = open_exec_or_skip() else {
        return;
    };
    let dev = exec.vulkan_device();
    let info = dev.adapter_info();
    let sparse_binding = dev.supports_sparse_binding();
    let sparse_buf = dev.supports_sparse_residency_buffer();
    let sparse_img = dev.supports_sparse_residency_image_2d();

    eprintln!(
        "[entry307] adapter=`{}` api={} sparseBinding={} sparseResidencyBuffer={} sparseResidencyImage2D={}",
        info.device_name,
        info.api_version_string(),
        sparse_binding,
        sparse_buf,
        sparse_img
    );
    if sparse_buf || sparse_img {
        assert!(
            sparse_binding,
            "sparseBinding must be enabled whenever sparse residency flags are enabled"
        );
    }

    // Create a 1 MiB device-local heap (16 x 64 KiB tiles).
    exec.create_heap(D3d12ExecHeapSpec {
        id: 7000,
        size_bytes: 16 * D3D12_STANDARD_TILE_SIZE_BYTES,
        host_visible: false,
    })
    .expect("create_heap");

    // 1. Reserved buffer (256 KiB = 4 tiles).
    let buf_kind = D3d12ExecResourceKind::Buffer {
        size_bytes: 4 * D3D12_STANDARD_TILE_SIZE_BYTES,
        is_upload: false,
        is_readback: false,
    };
    let buf_tiling = exec
        .create_reserved_resource(7001, &buf_kind)
        .expect("create reserved buffer");
    assert_eq!(buf_tiling.num_tiles_for_entire_resource, 4);
    assert_eq!(exec.reserved_resource_is_gpu_backed(7001), sparse_binding);
    let buf_align = exec
        .reserved_resource_mem_alignment(7001)
        .expect("buf align");
    assert!(buf_align >= 1);

    let buf_region = D3d12ExecTileRegion {
        num_tiles: 2,
        use_box: false,
        width: 2,
        height: 1,
        depth: 1,
    };
    let origin = D3d12ExecTileCoordinate::default();
    exec.update_tile_mappings(
        7001,
        &[(origin, buf_region)],
        Some(7000),
        &[D3d12ExecTileRange {
            flag: D3d12ExecTileRangeFlag::None,
            heap_tile_offset: 0,
            tile_count: 2,
        }],
    )
    .expect("bind sparse buffer tiles");
    assert_eq!(
        exec.reserved_resource_tile_mapping(7001, 0),
        Some(Some((7000, 0)))
    );
    assert_eq!(
        exec.reserved_resource_tile_mapping(7001, 1),
        Some(Some((7000, 1)))
    );

    // Out-of-bounds heap tile MUST NOT corrupt existing GPU-backed mapping.
    if sparse_binding {
        exec.update_tile_mappings(
            7001,
            &[(
                origin,
                D3d12ExecTileRegion {
                    num_tiles: 1,
                    use_box: false,
                    width: 1,
                    height: 1,
                    depth: 1,
                },
            )],
            Some(7000),
            &[D3d12ExecTileRange {
                flag: D3d12ExecTileRangeFlag::None,
                heap_tile_offset: 999,
                tile_count: 1,
            }],
        )
        .expect("oob bind safely skipped");
        assert_eq!(
            exec.reserved_resource_tile_mapping(7001, 0),
            Some(Some((7000, 0))),
            "OOB heap tile must not drift CPU mapping"
        );
    }

    // If live GPU sparse buffer binding succeeded, prove FillBuffer + CopyBufferRegion readback works on mapped tile 0.
    if sparse_binding {
        let rb_specs = vec![D3d12ExecResourceSpec {
            id: 7010,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        }];
        let pattern = 0x1357_2468u32.to_le_bytes().to_vec();
        let cmds = vec![
            D3d12ExecCommand::FillBuffer {
                dst_id: 7001,
                dst_offset: 0,
                num_bytes: 256,
                pattern: pattern.clone(),
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 7010,
                dst_offset: 0,
                src_id: 7001,
                src_offset: 0,
                num_bytes: 256,
            },
        ];
        let out = exec
            .execute_batch(&rb_specs, &[], &[(7010, 256)], &[], &[], &cmds, None)
            .expect("fill+readback sparse buffer");
        let rb = &out
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 7010)
            .expect("sparse buffer readback")
            .1;
        assert_eq!(
            &rb[0..4],
            pattern.as_slice(),
            "sparse buffer GPU round-trip"
        );
        assert_eq!(&rb[252..256], pattern.as_slice(), "sparse buffer tail word");
    }

    // Unbind tile 0 via Null, keep tile 1 via Skip.
    exec.update_tile_mappings(
        7001,
        &[(origin, buf_region)],
        Some(7000),
        &[
            D3d12ExecTileRange {
                flag: D3d12ExecTileRangeFlag::Null,
                heap_tile_offset: 0,
                tile_count: 1,
            },
            D3d12ExecTileRange {
                flag: D3d12ExecTileRangeFlag::Skip,
                heap_tile_offset: 0,
                tile_count: 1,
            },
        ],
    )
    .expect("unbind sparse buffer tile 0");
    assert_eq!(exec.reserved_resource_tile_mapping(7001, 0), Some(None));
    assert_eq!(
        exec.reserved_resource_tile_mapping(7001, 1),
        Some(Some((7000, 1)))
    );

    // 2. Reserved 2D color image (512x512, 4 mips).
    let color_kind = D3d12ExecResourceKind::Texture2D {
        width: 512,
        height: 512,
        mip_levels: 4,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };
    let color_tiling = exec
        .create_reserved_resource(7002, &color_kind)
        .expect("create reserved color 2D image");
    assert!(color_tiling.num_tiles_for_entire_resource > 0);
    assert_eq!(exec.reserved_resource_is_gpu_backed(7002), sparse_img);
    assert_eq!(
        exec.reserved_resource_aspect_mask(7002),
        Some(VK_IMAGE_ASPECT_COLOR_BIT)
    );
    let tail_info = exec
        .reserved_resource_mip_tail_info(7002)
        .expect("color mip tail info");
    eprintln!(
        "[entry307] sparse color 2D: tiles={} shape={}x{} gpu_backed={} align={} tail={tail_info:?}",
        color_tiling.num_tiles_for_entire_resource,
        color_tiling.tile_shape.width_in_texels,
        color_tiling.tile_shape.height_in_texels,
        exec.reserved_resource_is_gpu_backed(7002),
        exec.reserved_resource_mem_alignment(7002).unwrap_or(0),
    );

    let img_region = D3d12ExecTileRegion {
        num_tiles: 2,
        use_box: true,
        width: 2,
        height: 1,
        depth: 1,
    };
    exec.update_tile_mappings(
        7002,
        &[(origin, img_region)],
        Some(7000),
        &[D3d12ExecTileRange {
            flag: D3d12ExecTileRangeFlag::ReuseSingleTile,
            heap_tile_offset: 4,
            tile_count: 2,
        }],
    )
    .expect("bind sparse color image tiles");
    assert_eq!(
        exec.reserved_resource_tile_mapping(7002, 0),
        Some(Some((7000, 4)))
    );
    assert_eq!(
        exec.reserved_resource_tile_mapping(7002, 1),
        Some(Some((7000, 4)))
    );
    exec.update_tile_mappings(
        7002,
        &[(origin, img_region)],
        None,
        &[D3d12ExecTileRange {
            flag: D3d12ExecTileRangeFlag::Null,
            heap_tile_offset: 0,
            tile_count: 2,
        }],
    )
    .expect("unbind sparse color image tiles");
    assert_eq!(exec.reserved_resource_tile_mapping(7002, 0), Some(None));
    assert_eq!(exec.reserved_resource_tile_mapping(7002, 1), Some(None));

    // 3. Reserved 2D depth image (256x256, D32_FLOAT) preserves VK_IMAGE_ASPECT_DEPTH_BIT.
    let depth_kind = D3d12ExecResourceKind::Texture2D {
        width: 256,
        height: 256,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_D32_FLOAT,
        is_depth: true,
        is_rtv: false,
    };
    let _depth_tiling = exec
        .create_reserved_resource(7003, &depth_kind)
        .expect("create reserved depth 2D image");
    assert_eq!(exec.reserved_resource_is_gpu_backed(7003), sparse_img);
    assert_eq!(
        exec.reserved_resource_aspect_mask(7003),
        Some(VK_IMAGE_ASPECT_DEPTH_BIT)
    );
    exec.update_tile_mappings(
        7003,
        &[(
            origin,
            D3d12ExecTileRegion {
                num_tiles: 1,
                use_box: true,
                width: 1,
                height: 1,
                depth: 1,
            },
        )],
        Some(7000),
        &[D3d12ExecTileRange {
            flag: D3d12ExecTileRangeFlag::None,
            heap_tile_offset: 6,
            tile_count: 1,
        }],
    )
    .expect("bind sparse depth image tile");
    assert_eq!(
        exec.reserved_resource_tile_mapping(7003, 0),
        Some(Some((7000, 6)))
    );
    exec.update_tile_mappings(
        7003,
        &[(
            origin,
            D3d12ExecTileRegion {
                num_tiles: 1,
                use_box: true,
                width: 1,
                height: 1,
                depth: 1,
            },
        )],
        None,
        &[D3d12ExecTileRange {
            flag: D3d12ExecTileRangeFlag::Null,
            heap_tile_offset: 0,
            tile_count: 1,
        }],
    )
    .expect("unbind sparse depth image tile");
    assert_eq!(exec.reserved_resource_tile_mapping(7003, 0), Some(None));

    exec.destroy_resource(7001);
    exec.destroy_resource(7002);
    exec.destroy_resource(7003);
    exec.destroy_heap(7000);
    eprintln!("[entry307] sparse buffer + color 2D + depth 2D bind/unbind PASS");
}
