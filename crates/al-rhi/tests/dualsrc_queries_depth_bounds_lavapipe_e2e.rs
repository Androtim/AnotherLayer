//! Live Mesa Lavapipe E2E verification for Entry #297:
//! 1. Dual-source blending (`SRC1_COLOR`, `INV_SRC1_COLOR`, `SRC1_ALPHA`, `INV_SRC1_ALPHA`)
//! 2. Exact & binary occlusion queries + pipeline statistics queries
//! 3. Dynamic depth bounds testing (`depthBoundsTestEnable` + `SetDepthBounds`)
//!
//! Every live Vulkan test skips gracefully when no Vulkan ICD is available or when
//! the active adapter does not advertise the required physical device feature.

use al_rhi::{
    D3d12ExecCommand, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
    VulkanDevice, D3D12_PIPELINE_STATISTICS_STRIDE_BYTES, D3D12_QUERY_HEAP_TYPE_OCCLUSION,
    D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_BINARY_OCCLUSION,
    D3D12_QUERY_TYPE_OCCLUSION, D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
};

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;

const CAP_SHADER: u32 = 1;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_INDEX: u32 = 32;

const BUILTIN_POSITION: u32 = 0;

struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![SPV_MAGIC, SPV_VERSION_1_5, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let out = self.next_id;
        self.next_id += 1;
        out
    }

    fn op(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn op_str(&mut self, opcode: u16, prefix: &[u32], text: &str, suffix: &[u32]) {
        let bytes = text.as_bytes();
        let str_words = (bytes.len() + 4) / 4;
        let wc = (1 + prefix.len() + str_words + suffix.len()) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(prefix);
        for chunk in 0..str_words {
            let mut word = 0u32;
            for b in 0..4 {
                let idx = chunk * 4 + b;
                if idx < bytes.len() {
                    word |= u32::from(bytes[idx]) << (b * 8);
                }
            }
            self.words.push(word);
        }
        self.words.extend_from_slice(suffix);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Vertex shader: reads `vec4 pos` at location 0 and writes `gl_Position`.
fn build_vs_pos() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let ptr_in_v4f = b.id();
    let ptr_out_v4f = b.id();
    let in_pos = b.id();
    let out_pos = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let loaded = b.id();

    b.op(17, &[CAP_SHADER]); // OpCapability Shader
    b.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    b.op_str(
        15,
        &[EXEC_MODEL_VERTEX, main_fn],
        "main",
        &[in_pos, out_pos],
    );
    b.op(71, &[in_pos, DEC_LOCATION, 0]);
    b.op(71, &[out_pos, DEC_BUILTIN, BUILTIN_POSITION]);

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(32, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(32, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(59, &[ptr_in_v4f, in_pos, SC_INPUT]);
    b.op(59, &[ptr_out_v4f, out_pos, SC_OUTPUT]);

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_lbl]);
    b.op(61, &[v4f_ty, loaded, in_pos]);
    b.op(62, &[out_pos, loaded]);
    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

/// Fragment shader outputting a single constant `vec4` at location 0.
fn build_fs_solid(color: [f32; 4]) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let ptr_out_v4f = b.id();
    let out_col = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let c_comps = [b.id(), b.id(), b.id(), b.id()];
    let c_vec = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(14, &[0, 1]);
    b.op_str(15, &[EXEC_MODEL_FRAGMENT, main_fn], "main", &[out_col]);
    b.op(16, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.op(71, &[out_col, DEC_LOCATION, 0]);

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(32, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(59, &[ptr_out_v4f, out_col, SC_OUTPUT]);
    for i in 0..4 {
        b.op(43, &[f32_ty, c_comps[i], color[i].to_bits()]);
    }
    b.op(
        44,
        &[
            v4f_ty, c_vec, c_comps[0], c_comps[1], c_comps[2], c_comps[3],
        ],
    );

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_lbl]);
    b.op(62, &[out_col, c_vec]);
    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

/// Dual-source fragment shader outputting `src0` at `(location=0, index=0)` and
/// `src1` at `(location=0, index=1)`.
fn build_fs_dual_source(src0: [f32; 4], src1: [f32; 4]) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let ptr_out_v4f = b.id();
    let out_0 = b.id();
    let out_1 = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let c0 = [b.id(), b.id(), b.id(), b.id()];
    let c0_vec = b.id();
    let c1 = [b.id(), b.id(), b.id(), b.id()];
    let c1_vec = b.id();

    b.op(17, &[CAP_SHADER]);
    b.op(14, &[0, 1]);
    b.op_str(15, &[EXEC_MODEL_FRAGMENT, main_fn], "main", &[out_0, out_1]);
    b.op(16, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.op(71, &[out_0, DEC_LOCATION, 0]);
    b.op(71, &[out_0, DEC_INDEX, 0]);
    b.op(71, &[out_1, DEC_LOCATION, 0]);
    b.op(71, &[out_1, DEC_INDEX, 1]);

    b.op(19, &[void_ty]);
    b.op(33, &[fn_ty, void_ty]);
    b.op(22, &[f32_ty, 32]);
    b.op(23, &[v4f_ty, f32_ty, 4]);
    b.op(32, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(59, &[ptr_out_v4f, out_0, SC_OUTPUT]);
    b.op(59, &[ptr_out_v4f, out_1, SC_OUTPUT]);
    for i in 0..4 {
        b.op(43, &[f32_ty, c0[i], src0[i].to_bits()]);
    }
    b.op(44, &[v4f_ty, c0_vec, c0[0], c0[1], c0[2], c0[3]]);
    for i in 0..4 {
        b.op(43, &[f32_ty, c1[i], src1[i].to_bits()]);
    }
    b.op(44, &[v4f_ty, c1_vec, c1[0], c1[1], c1[2], c1[3]]);

    b.op(54, &[void_ty, main_fn, 0, fn_ty]);
    b.op(248, &[entry_lbl]);
    b.op(62, &[out_0, c0_vec]);
    b.op(62, &[out_1, c1_vec]);
    b.op(253, &[]);
    b.op(56, &[]);
    b.finish()
}

fn make_gfx_spec(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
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
            dxgi_format: 2, // DXGI_FORMAT_R32G32B32A32_FLOAT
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
        depth_enable: false,
        depth_write: false,
        depth_func: 2, // D3D12_COMPARISON_FUNC_LESS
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
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0], // R8G8B8A8_UNORM
        dsv_format,
    }
}

fn pack_verts(verts: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(verts.len() * 16);
    for v in verts {
        for &c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

fn px(bytes: &[u8], w: usize, x: usize, y: usize) -> [u8; 4] {
    let off = (y * w + x) * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

#[test]
fn dual_source_blending_exact_rgb_on_lavapipe() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("skipping dual-source blend E2E: no Vulkan ICD available");
        return;
    };
    if !vk_dev.supports_dual_src_blend() {
        eprintln!("skipping dual-source blend E2E: adapter lacks dualSrcBlend");
        return;
    }

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
    let vs = build_vs_pos();
    // src0 = (0.8, 0.4, 0.2, 0.6), src1 = (0.25, 0.5, 0.75, 0.5)
    let fs = build_fs_dual_source([0.8, 0.4, 0.2, 0.6], [0.25, 0.5, 0.75, 0.5]);

    // PSO 1: SRC1_COLOR (16) / INV_SRC1_COLOR (17) + SRC1_ALPHA (18) / INV_SRC1_ALPHA (19)
    let mut pso_color = make_gfx_spec(1001, vs.clone(), fs.clone(), 0);
    pso_color.blend_enable[0] = true;
    pso_color.src_blend[0] = 16; // SRC1_COLOR
    pso_color.dst_blend[0] = 17; // INV_SRC1_COLOR
    pso_color.blend_op[0] = 1; // ADD
    pso_color.src_blend_alpha[0] = 18; // SRC1_ALPHA
    pso_color.dst_blend_alpha[0] = 19; // INV_SRC1_ALPHA
    pso_color.blend_op_alpha[0] = 1; // ADD

    // PSO 2: SRC1_ALPHA (18) / INV_SRC1_ALPHA (19) on RGB too
    let mut pso_alpha = make_gfx_spec(1002, vs, fs, 0);
    pso_alpha.blend_enable[0] = true;
    pso_alpha.src_blend[0] = 18; // SRC1_ALPHA
    pso_alpha.dst_blend[0] = 19; // INV_SRC1_ALPHA
    pso_alpha.blend_op[0] = 1; // ADD
    pso_alpha.src_blend_alpha[0] = 18; // SRC1_ALPHA
    pso_alpha.dst_blend_alpha[0] = 19; // INV_SRC1_ALPHA
    pso_alpha.blend_op_alpha[0] = 1; // ADD

    let w = 16u32;
    let h = 16u32;
    let vb = pack_verts(&[
        [-1.0, -1.0, 0.0, 1.0],
        [3.0, -1.0, 0.0, 1.0],
        [-1.0, 3.0, 0.0, 1.0],
    ]);

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 10,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 11,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 12,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: (w * h * 4) as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(10, 0)],
            dsv: None,
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 10,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.5, 0.25, 1.0, 0.2],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetTopology(4), // TRIANGLELIST
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(11, 0, 16)],
        },
        // Left half: SRC1_COLOR / INV_SRC1_COLOR on RGB, SRC1_ALPHA / INV_SRC1_ALPHA on A
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 8, h as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 1001,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Right half: SRC1_ALPHA / INV_SRC1_ALPHA on RGBA
        D3d12ExecCommand::SetScissors(vec![[8, 0, w as i32, h as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 1002,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            src_tex_id: 10,
            src_mip: 0,
            src_array_slice: 0,
            dst_buf_id: 12,
            dst_offset: 0,
            row_pitch: w * 4,
            width: w,
            height: h,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(11, &vb)],
            &[(12, (w * h * 4) as usize)],
            &[pso_color, pso_alpha],
            &[],
            &cmds,
            None,
        )
        .expect("dual-source blend batch");
    let fb = &out.readback_buffers[0].1;

    // Left half expected:
    // R = 0.8*0.25 + 0.5*0.75 = 0.575 -> 147
    // G = 0.4*0.50 + 0.25*0.50 = 0.325 -> 83
    // B = 0.2*0.75 + 1.0*0.25 = 0.400 -> 102
    // A = 0.6*0.50 + 0.2*0.50 = 0.400 -> 102
    let p_left = px(fb, w as usize, 4, 8);
    let exp_left = [147u8, 83, 102, 102];
    for c in 0..4 {
        assert!(
            p_left[c].abs_diff(exp_left[c]) <= 2,
            "left pixel channel {c} mismatch: got {p_left:?}, expected ~{exp_left:?}"
        );
    }

    // Right half expected:
    // R = 0.8*0.5 + 0.5*0.5 = 0.65 -> 166
    // G = 0.4*0.5 + 0.25*0.5 = 0.325 -> 83
    // B = 0.2*0.5 + 1.0*0.5 = 0.60 -> 153
    // A = 0.6*0.5 + 0.2*0.5 = 0.40 -> 102
    let p_right = px(fb, w as usize, 12, 8);
    let exp_right = [166u8, 83, 153, 102];
    for c in 0..4 {
        assert!(
            p_right[c].abs_diff(exp_right[c]) <= 2,
            "right pixel channel {c} mismatch: got {p_right:?}, expected ~{exp_right:?}"
        );
    }
}

#[test]
fn occlusion_and_pipeline_statistics_queries_exact_on_lavapipe() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("skipping occlusion/pipeline-stats E2E: no Vulkan ICD available");
        return;
    };
    if !vk_dev.supports_pipeline_statistics_query() {
        eprintln!("skipping pipeline-stats E2E: adapter lacks pipelineStatisticsQuery");
        return;
    }

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
    let vs = build_vs_pos();
    let fs = build_fs_solid([0.2, 0.9, 0.3, 1.0]);

    let mut pso = make_gfx_spec(2001, vs, fs, 40); // DXGI_FORMAT_D32_FLOAT = 40
    pso.depth_enable = true;
    pso.depth_write = true;
    pso.depth_func = 2; // LESS

    let w = 16u32;
    let h = 16u32;
    // Two oversized triangles at different depths: near z=0.25 (visible), far z=0.75 (occluded)
    let vb = pack_verts(&[
        [-1.0, -1.0, 0.25, 1.0],
        [3.0, -1.0, 0.25, 1.0],
        [-1.0, 3.0, 0.25, 1.0],
        [-1.0, -1.0, 0.75, 1.0],
        [3.0, -1.0, 0.75, 1.0],
        [-1.0, 3.0, 0.75, 1.0],
    ]);

    exec.create_query_heap(8001, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 4)
        .expect("create occlusion heap");
    exec.create_query_heap(8002, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 2)
        .expect("create pipeline stats heap");

    let stats_bytes = D3D12_PIPELINE_STATISTICS_STRIDE_BYTES;
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 20,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 21,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: 40,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 22,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 23,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 64, // 4 * u64 occlusion results
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 24,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: stats_bytes, // 1 * 88 bytes
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(20, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(21, 0)),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 20,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: 21,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            depth: 0.5,
            stencil: 0,
            clear_flags: 1,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetTopology(4), // TRIANGLELIST
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(22, 0, 16)],
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        // Exact occlusion query 0 + pipeline stats query 0 around visible draw (z=0.25 < 0.5)
        D3d12ExecCommand::BeginQuery {
            query_heap_id: 8001,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: 8002,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 2001,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: 8002,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            index: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: 8001,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 0,
        },
        // Exact occlusion query 1 around occluded draw (z=0.75 > 0.25)
        D3d12ExecCommand::BeginQuery {
            query_heap_id: 8001,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 2001,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 3,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: 8001,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            index: 1,
        },
        // Binary occlusion query 2 (visible: reset depth to 0.5 and draw z=0.25)
        D3d12ExecCommand::ClearDsv {
            resource_id: 21,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            depth: 0.5,
            stencil: 0,
            clear_flags: 1,
            rects: Vec::new(),
        },
        D3d12ExecCommand::BeginQuery {
            query_heap_id: 8001,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 2,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 2001,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: 8001,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 2,
        },
        // Binary occlusion query 3 (occluded: z=0.75 > 0.25)
        D3d12ExecCommand::BeginQuery {
            query_heap_id: 8001,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 3,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 2001,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 3,
            first_instance: 0,
        },
        D3d12ExecCommand::EndQuery {
            query_heap_id: 8001,
            query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
            index: 3,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: 8001,
            query_type: D3D12_QUERY_TYPE_OCCLUSION,
            start_index: 0,
            num_queries: 4,
            dst_res_id: 23,
            aligned_dst_offset: 0,
        },
        D3d12ExecCommand::ResolveQueryData {
            query_heap_id: 8002,
            query_type: D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            start_index: 0,
            num_queries: 1,
            dst_res_id: 24,
            aligned_dst_offset: 0,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(22, &vb)],
            &[(23, 32), (24, stats_bytes as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("occlusion + pipeline stats batch");

    let occ_buf = &out
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 23)
        .expect("occ readback")
        .1;
    let occ_visible = u64::from_le_bytes(occ_buf[0..8].try_into().unwrap());
    let occ_occluded = u64::from_le_bytes(occ_buf[8..16].try_into().unwrap());
    let bin_visible = u64::from_le_bytes(occ_buf[16..24].try_into().unwrap());
    let bin_occluded = u64::from_le_bytes(occ_buf[24..32].try_into().unwrap());

    assert_eq!(
        occ_visible,
        u64::from(w * h),
        "expected exact 16x16=256 passed samples, got {occ_visible}"
    );
    assert_eq!(
        occ_occluded, 0,
        "expected occluded draw to pass 0 samples, got {occ_occluded}"
    );
    assert!(
        bin_visible > 0,
        "expected binary occlusion visible > 0, got {bin_visible}"
    );
    assert_eq!(
        bin_occluded, 0,
        "expected binary occlusion occluded == 0, got {bin_occluded}"
    );

    let stats_buf = &out
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 24)
        .expect("stats readback")
        .1;
    let mut stats = [0u64; 11];
    for (i, slot) in stats.iter_mut().enumerate() {
        *slot = u64::from_le_bytes(stats_buf[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    let ia_vertices = stats[0];
    let ia_primitives = stats[1];
    let vs_invocations = stats[2];
    let ps_invocations = stats[7];

    assert_eq!(ia_vertices, 3, "expected 3 IA vertices, got {stats:?}");
    assert_eq!(ia_primitives, 1, "expected 1 IA primitive, got {stats:?}");
    assert_eq!(
        vs_invocations, 3,
        "expected 3 VS invocations, got {stats:?}"
    );
    // Some architectures (e.g. AMD RDNA 2 / Mesa RADV) report
    // VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT at 2x2 quad
    // granularity ((w/2)*(h/2) = 64 for 16x16), while others report per-pixel (256).
    let min_ps_invocations = u64::from((w / 2) * (h / 2));
    assert!(
        ps_invocations >= min_ps_invocations,
        "expected PS invocations >= {min_ps_invocations}, got {stats:?}"
    );

    exec.destroy_query_heap(8001);
    exec.destroy_query_heap(8002);
}

#[test]
fn depth_bounds_testing_discards_outside_range_on_lavapipe() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("skipping depth bounds E2E: no Vulkan ICD available");
        return;
    };
    if !vk_dev.supports_depth_bounds() {
        eprintln!("skipping depth bounds E2E: adapter lacks depthBounds");
        return;
    }

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
    let vs = build_vs_pos();

    // Red PSO with depth bounds test enabled
    let mut pso_red_db = make_gfx_spec(3001, vs.clone(), build_fs_solid([1.0, 0.0, 0.0, 1.0]), 40);
    pso_red_db.depth_bounds_test_enable = true;

    // Green PSO with depth bounds test enabled
    let mut pso_green_db =
        make_gfx_spec(3002, vs.clone(), build_fs_solid([0.0, 1.0, 0.0, 1.0]), 40);
    pso_green_db.depth_bounds_test_enable = true;

    // Blue PSO without depth bounds test (used to confirm dynamic state invalidation fix)
    let pso_blue_nodb = make_gfx_spec(3003, vs, build_fs_solid([0.0, 0.0, 1.0, 1.0]), 40);

    let w = 16u32;
    let h = 16u32;
    let vb = pack_verts(&[
        [-1.0, -1.0, 0.0, 1.0],
        [3.0, -1.0, 0.0, 1.0],
        [-1.0, 3.0, 0.0, 1.0],
    ]);

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 30,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 31,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: 40,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 32,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 33,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: (w * h * 4) as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(30, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(31, 0)),
        },
        D3d12ExecCommand::ClearRtv {
            resource_id: 30,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        // Stored depth is 0.5 across the entire attachment.
        D3d12ExecCommand::ClearDsv {
            resource_id: 31,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            depth: 0.5,
            stencil: 0,
            clear_flags: 1,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetTopology(4), // TRIANGLELIST
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(32, 0, 16)],
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        // Region 1 [0..5]: stored depth 0.5 is OUTSIDE [0.6, 0.9] -> RED must be discarded (black).
        D3d12ExecCommand::SetScissors(vec![[0, 0, 5, h as i32]]),
        D3d12ExecCommand::SetDepthBounds { min: 0.6, max: 0.9 },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 3001,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Region 2 [5..10]: switch to non-DB PSO -> BLUE must draw cleanly.
        D3d12ExecCommand::SetScissors(vec![[5, 0, 10, h as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 3003,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Region 3 [10..13]: switch back to DB PSO with same [0.6, 0.9] -> still discarded (black).
        D3d12ExecCommand::SetScissors(vec![[10, 0, 13, h as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 3001,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Region 4 [13..16]: stored depth 0.5 is INSIDE [0.4, 0.6] -> GREEN must pass.
        D3d12ExecCommand::SetScissors(vec![[13, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetDepthBounds { min: 0.4, max: 0.6 },
        D3d12ExecCommand::DrawInstanced {
            pso_id: 3002,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            src_tex_id: 30,
            src_mip: 0,
            src_array_slice: 0,
            dst_buf_id: 33,
            dst_offset: 0,
            row_pitch: w * 4,
            width: w,
            height: h,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[(32, &vb)],
            &[(33, (w * h * 4) as usize)],
            &[pso_red_db, pso_green_db, pso_blue_nodb],
            &[],
            &cmds,
            None,
        )
        .expect("depth bounds batch");
    let fb = &out.readback_buffers[0].1;

    assert_eq!(
        px(fb, w as usize, 2, 8),
        [0, 0, 0, 255],
        "expected outside-bounds draw in region 1 to be discarded"
    );
    assert_eq!(
        px(fb, w as usize, 7, 8),
        [0, 0, 255, 255],
        "expected non-depth-bounds draw in region 2 to render blue"
    );
    assert_eq!(
        px(fb, w as usize, 11, 8),
        [0, 0, 0, 255],
        "expected re-bound depth-bounds draw in region 3 to stay discarded"
    );
    assert_eq!(
        px(fb, w as usize, 14, 8),
        [0, 255, 0, 255],
        "expected inside-bounds draw in region 4 to render green"
    );
}
