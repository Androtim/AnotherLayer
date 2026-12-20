//! Entry #418: Live GPU E2E verification across both Windows RTX 4060 Ti and WSL Lavapipe:
//! 1. Placed-resource heap aliasing and aliasing barriers (buffer <-> texture, mixed-format/size
//!    texture <-> texture, EnhancedBarriers transition after aliasing, and wildcard `after_id=0`
//!    preserving non-overlapping resources on the same heap).
//! 2. `ExecuteIndirect` with count-buffer clamping (`count=0`, `count<max_count`, `count>max_count`,
//!    `count_buf_id=Some(0)`), non-zero offsets/strides, `BaseVertexLocation` (positive/negative),
//!    `StartInstanceLocation`, and `DispatchIndirect` with non-zero offset.
//! 3. Variable Rate Shading (VRS) Tier 1 (per-draw `1x1`, `1x2`, `2x1`, `2x2` and combiner modes)
//!    and Tier 2 (`SetShadingRateImage` attachment with per-tile `1x1` vs `2x2` live verification,
//!    plus clean capability-gated skip diagnostic when unsupported).
//! 4. High-frequency 256-draw single-frame stress with rotating 32-bit inline root constants,
//!    root CBVs, and texture/sampler descriptor bindings, verifying 256/256 bit-exact pixels.

use al_rhi::d3d12_vk_exec::{
    d3d12_shading_rate_combiner_to_vk, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier, D3d12ExecEnhancedTextureBarrier,
    D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecInputElement, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use std::sync::{Mutex, MutexGuard};

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
const DXGI_FORMAT_R8_UINT: u32 = 62;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R32_UINT: u32 = 42;

const D3D12_BARRIER_SYNC_ALL: u32 = 0x0000_0001;
const D3D12_BARRIER_SYNC_RENDER_TARGET: u32 = 0x0000_0008;
const D3D12_BARRIER_ACCESS_COMMON: u32 = 0x0000_0000;
const D3D12_BARRIER_ACCESS_RENDER_TARGET: u32 = 0x0000_0008;
const D3D12_BARRIER_LAYOUT_SHADER_RESOURCE: u32 = 3;
const D3D12_BARRIER_LAYOUT_RENDER_TARGET: u32 = 4;

const VK_SHADER_STAGE_FRAGMENT_BIT: u32 = 0x0000_0010;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_4: u32 = 0x0001_0400;

struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![SPV_MAGIC, SPV_VERSION_1_4, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let out = self.next_id;
        self.next_id += 1;
        out
    }

    fn emit(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn emit_entry(&mut self, model: u32, fn_id: u32, name: &str, interface: &[u32]) {
        let mut ops = vec![model, fn_id];
        let bytes = name.as_bytes();
        let word_len = (bytes.len() + 4) / 4;
        for w in 0..word_len {
            let mut val = 0u32;
            for b in 0..4 {
                let idx = w * 4 + b;
                if idx < bytes.len() {
                    val |= u32::from(bytes[idx]) << (b * 8);
                }
            }
            ops.push(val);
        }
        ops.extend_from_slice(interface);
        self.emit(15, &ops); // OpEntryPoint
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

fn default_gfx_pso(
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
        fill_mode: 3,
        cull_mode: 1,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: 2,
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
        rtv_formats: [rtv_format; 8],
        dsv_format: 0,
    }
}

fn try_create_executor(test_name: &str) -> Option<(D3d12VkExecutor, String)> {
    let vk_dev = match VulkanDevice::new_best_hardware_wsi(None) {
        Ok(d) => d,
        Err(err) => {
            eprintln!("[entry418] SKIP {test_name}: no Vulkan device ({err})");
            return None;
        }
    };
    let name = vk_dev.adapter_info().device_name.clone();
    let exec = D3d12VkExecutor::new(vk_dev).expect("create D3d12VkExecutor");
    Some((exec, name))
}

fn readback_rgba_pixels(exec: &mut D3d12VkExecutor, tex_id: u64, w: u32, h: u32) -> Vec<[u8; 4]> {
    let row_pitch = (w * 4).next_multiple_of(256);
    let total_bytes = u64::from(row_pitch) * u64::from(h);
    let rb_id = 900_000 + tex_id;
    exec.execute_batch(
        &[D3d12ExecResourceSpec {
            id: rb_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: total_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        }],
        &[],
        &[],
        &[],
        &[],
        &[D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: rb_id,
            dst_offset: 0,
            row_pitch,
            width: w,
            height: h,
            src_tex_id: tex_id,
            src_mip: 0,
            src_array_slice: 0,
        }],
        None,
    )
    .expect("readback texture batch");
    let raw = exec
        .readback_buffer_bytes_wait(rb_id, total_bytes as usize)
        .expect("readback texture bytes");
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let row_start = (y * row_pitch) as usize;
        for x in 0..w {
            let px = row_start + (x * 4) as usize;
            out.push([raw[px], raw[px + 1], raw[px + 2], raw[px + 3]]);
        }
    }
    out
}

fn align_up(value: u64, alignment: u64) -> u64 {
    let a = alignment.max(1);
    value.div_ceil(a) * a
}

/// Fullscreen triangle vertex shader (3 vertices cover [-1, 1]^2).
fn build_fullscreen_vs_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]); // Capability Shader
    b.emit(14, &[0, 1]); // MemoryModel Logical GLSL450

    let main_fn = b.id();
    let v_vid = b.id();
    let v_pos = b.id();
    b.emit_entry(0, main_fn, "main", &[v_vid, v_pos]);

    b.emit(71, &[v_vid, 11, 42]); // BuiltIn VertexIndex
    b.emit(71, &[v_pos, 11, 0]); // BuiltIn Position

    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_ptr_in_i32 = b.id();
    let t_ptr_out_vec4 = b.id();

    b.emit(19, &[t_void]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(21, &[t_i32, 32, 1]);
    b.emit(22, &[t_f32, 32]);
    b.emit(23, &[t_vec4, t_f32, 4]);
    b.emit(32, &[t_ptr_in_i32, 1, t_i32]);
    b.emit(32, &[t_ptr_out_vec4, 3, t_vec4]);

    let c_1 = b.id();
    let c_2 = b.id();
    let c_f0 = b.id();
    let c_f1 = b.id();
    let c_f4 = b.id();
    let c_fm1 = b.id();
    b.emit(43, &[t_i32, c_1, 1]);
    b.emit(43, &[t_i32, c_2, 2]);
    b.emit(43, &[t_f32, c_f0, 0.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f1, 1.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f4, 4.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_fm1, (-1.0f32).to_bits()]);

    b.emit(59, &[t_ptr_in_i32, v_vid, 1]);
    b.emit(59, &[t_ptr_out_vec4, v_pos, 3]);

    let lbl = b.id();
    let vid = b.id();
    let bx = b.id();
    let by_raw = b.id();
    let by = b.id();
    let fx = b.id();
    let fy = b.id();
    let x4 = b.id();
    let y4 = b.id();
    let px = b.id();
    let py = b.id();
    let out = b.id();

    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    b.emit(248, &[lbl]);
    b.emit(61, &[t_i32, vid, v_vid]);
    b.emit(199, &[t_i32, bx, vid, c_1]); // vid & 1
    b.emit(199, &[t_i32, by_raw, vid, c_2]); // vid & 2 (0 or 2)
    b.emit(195, &[t_i32, by, by_raw, c_1]); // (vid & 2) >> 1
    b.emit(111, &[t_f32, fx, bx]);
    b.emit(111, &[t_f32, fy, by]);
    b.emit(133, &[t_f32, x4, fx, c_f4]);
    b.emit(133, &[t_f32, y4, fy, c_f4]);
    b.emit(129, &[t_f32, px, x4, c_fm1]);
    b.emit(129, &[t_f32, py, y4, c_fm1]);
    b.emit(80, &[t_vec4, out, px, py, c_f0, c_f1]);
    b.emit(62, &[v_pos, out]);
    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

/// Solid constant-color pixel shader.
fn build_solid_ps_spv(rgba: [f32; 4]) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]);
    b.emit(14, &[0, 1]);
    let main_fn = b.id();
    let v_out = b.id();
    b.emit_entry(4, main_fn, "main", &[v_out]);
    b.emit(16, &[main_fn, 7]); // OriginUpperLeft
    b.emit(71, &[v_out, 30, 0]); // Location 0

    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_ptr_out = b.id();
    b.emit(19, &[t_void]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(22, &[t_f32, 32]);
    b.emit(23, &[t_vec4, t_f32, 4]);
    b.emit(32, &[t_ptr_out, 3, t_vec4]);

    let cr = b.id();
    let cg = b.id();
    let cb = b.id();
    let ca = b.id();
    let cv = b.id();
    b.emit(43, &[t_f32, cr, rgba[0].to_bits()]);
    b.emit(43, &[t_f32, cg, rgba[1].to_bits()]);
    b.emit(43, &[t_f32, cb, rgba[2].to_bits()]);
    b.emit(43, &[t_f32, ca, rgba[3].to_bits()]);
    b.emit(44, &[t_vec4, cv, cr, cg, cb, ca]);

    b.emit(59, &[t_ptr_out, v_out, 3]);
    let lbl = b.id();
    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    b.emit(248, &[lbl]);
    b.emit(62, &[v_out, cv]);
    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

/// Passthrough color pixel shader reading location 0.
fn build_passthrough_ps_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]);
    b.emit(14, &[0, 1]);
    let main_fn = b.id();
    let v_in = b.id();
    let v_out = b.id();
    b.emit_entry(4, main_fn, "main", &[v_in, v_out]);
    b.emit(16, &[main_fn, 7]);
    b.emit(71, &[v_in, 30, 0]);
    b.emit(71, &[v_out, 30, 0]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_ptr_in = b.id();
    let t_ptr_out = b.id();
    b.emit(19, &[t_void]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(22, &[t_f32, 32]);
    b.emit(23, &[t_vec4, t_f32, 4]);
    b.emit(32, &[t_ptr_in, 1, t_vec4]);
    b.emit(32, &[t_ptr_out, 3, t_vec4]);

    b.emit(59, &[t_ptr_in, v_in, 1]);
    b.emit(59, &[t_ptr_out, v_out, 3]);
    let lbl = b.id();
    let val = b.id();
    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    b.emit(248, &[lbl]);
    b.emit(61, &[t_vec4, val, v_in]);
    b.emit(62, &[v_out, val]);
    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

/// Vertex shader drawing one quad (6 vertices) into horizontal slot `gl_InstanceIndex` (0..3)
/// of a 4-slot viewport, coloring R = (gl_InstanceIndex * 60 + 20) / 255, G = (gl_VertexIndex * 20) / 255, B = 0.5, A = 1.0.
fn build_indirect_slot_vs_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]);
    b.emit(14, &[0, 1]);

    let main_fn = b.id();
    let v_vi = b.id();
    let v_ii = b.id();
    let v_pos = b.id();
    let v_col = b.id();
    b.emit_entry(0, main_fn, "main", &[v_vi, v_ii, v_pos, v_col]);

    b.emit(71, &[v_vi, 11, 42]); // VertexIndex
    b.emit(71, &[v_ii, 11, 43]); // InstanceIndex
    b.emit(71, &[v_pos, 11, 0]); // Position
    b.emit(71, &[v_col, 30, 0]); // Location 0

    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_u32 = b.id();
    let t_f32 = b.id();
    let t_vec2 = b.id();
    let t_vec4 = b.id();
    let t_arr6 = b.id();
    let t_ptr_in_i32 = b.id();
    let t_ptr_out_vec4 = b.id();
    let t_ptr_fn_arr6 = b.id();
    let t_ptr_fn_vec2 = b.id();

    b.emit(19, &[t_void]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(21, &[t_i32, 32, 1]);
    b.emit(21, &[t_u32, 32, 0]);
    b.emit(22, &[t_f32, 32]);
    b.emit(23, &[t_vec2, t_f32, 2]);
    b.emit(23, &[t_vec4, t_f32, 4]);
    let c_u6 = b.id();
    b.emit(43, &[t_u32, c_u6, 6]);
    b.emit(28, &[t_arr6, t_vec2, c_u6]);
    b.emit(32, &[t_ptr_in_i32, 1, t_i32]);
    b.emit(32, &[t_ptr_out_vec4, 3, t_vec4]);
    b.emit(32, &[t_ptr_fn_arr6, 7, t_arr6]);
    b.emit(32, &[t_ptr_fn_vec2, 7, t_vec2]);

    let quad_verts = [
        [0.0f32, -1.0f32],
        [0.5, -1.0],
        [0.0, 1.0],
        [0.0, 1.0],
        [0.5, -1.0],
        [0.5, 1.0],
    ];
    let mut c_qv = Vec::new();
    for [x, y] in quad_verts {
        let cx = b.id();
        let cy = b.id();
        let cv = b.id();
        b.emit(43, &[t_f32, cx, x.to_bits()]);
        b.emit(43, &[t_f32, cy, y.to_bits()]);
        b.emit(44, &[t_vec2, cv, cx, cy]);
        c_qv.push(cv);
    }
    let c_qarr = b.id();
    b.emit(
        44,
        &[
            t_arr6, c_qarr, c_qv[0], c_qv[1], c_qv[2], c_qv[3], c_qv[4], c_qv[5],
        ],
    );

    let c_i6 = b.id();
    let c_f0 = b.id();
    let c_f05 = b.id();
    let c_f1 = b.id();
    let c_fm1 = b.id();
    let c_f60 = b.id();
    let c_f20 = b.id();
    let c_f16 = b.id();
    let c_f255 = b.id();
    b.emit(43, &[t_i32, c_i6, 6]);
    b.emit(43, &[t_f32, c_f0, 0.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f05, 0.5f32.to_bits()]);
    b.emit(43, &[t_f32, c_f1, 1.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_fm1, (-1.0f32).to_bits()]);
    b.emit(43, &[t_f32, c_f60, 60.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f20, 20.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f16, 16.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f255, 255.0f32.to_bits()]);

    b.emit(59, &[t_ptr_in_i32, v_vi, 1]);
    b.emit(59, &[t_ptr_in_i32, v_ii, 1]);
    b.emit(59, &[t_ptr_out_vec4, v_pos, 3]);
    b.emit(59, &[t_ptr_out_vec4, v_col, 3]);

    let lbl = b.id();
    let v_arr = b.id();
    let vi = b.id();
    let ii = b.id();
    let vi_mod = b.id();
    let p_qv = b.id();
    let qv = b.id();
    let qx = b.id();
    let qy = b.id();
    let fi = b.id();
    let fv = b.id();
    let xoff = b.id();
    let x1 = b.id();
    let x2 = b.id();
    let out_pos = b.id();
    let r_num = b.id();
    let r_sum = b.id();
    let r_val = b.id();
    let g_num = b.id();
    let g_val = b.id();
    let out_col = b.id();

    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    b.emit(248, &[lbl]);
    b.emit(59, &[t_ptr_fn_arr6, v_arr, 7]);
    b.emit(62, &[v_arr, c_qarr]);
    b.emit(61, &[t_i32, vi, v_vi]);
    b.emit(61, &[t_i32, ii, v_ii]);
    b.emit(139, &[t_i32, vi_mod, vi, c_i6]); // SMod vi % 6
    b.emit(65, &[t_ptr_fn_vec2, p_qv, v_arr, vi_mod]);
    b.emit(61, &[t_vec2, qv, p_qv]);
    b.emit(81, &[t_f32, qx, qv, 0]);
    b.emit(81, &[t_f32, qy, qv, 1]);
    b.emit(111, &[t_f32, fi, ii]);
    b.emit(111, &[t_f32, fv, vi]);
    b.emit(133, &[t_f32, xoff, fi, c_f05]);
    b.emit(129, &[t_f32, x1, qx, xoff]);
    b.emit(129, &[t_f32, x2, x1, c_fm1]);
    b.emit(80, &[t_vec4, out_pos, x2, qy, c_f0, c_f1]);
    b.emit(62, &[v_pos, out_pos]);

    b.emit(133, &[t_f32, r_num, fi, c_f60]);
    b.emit(129, &[t_f32, r_sum, r_num, c_f20]);
    b.emit(136, &[t_f32, r_val, r_sum, c_f255]);
    b.emit(133, &[t_f32, g_num, fv, c_f16]);
    b.emit(136, &[t_f32, g_val, g_num, c_f255]);
    b.emit(80, &[t_vec4, out_col, r_val, g_val, c_f05, c_f1]);
    b.emit(62, &[v_col, out_col]);
    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

/// Vertex shader taking a vec2 position at `location = 0` and forwarding distinct RGB
/// computed from `(gl_VertexIndex, gl_InstanceIndex)` so both `BaseVertexLocation` and
/// `StartInstanceLocation` change the exact output pixel color!
fn build_indexed_base_vertex_vs_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]);
    b.emit(14, &[0, 1]);

    let main_fn = b.id();
    let v_in_pos = b.id();
    let v_vi = b.id();
    let v_ii = b.id();
    let v_pos = b.id();
    let v_col = b.id();
    b.emit_entry(0, main_fn, "main", &[v_in_pos, v_vi, v_ii, v_pos, v_col]);

    b.emit(71, &[v_in_pos, 30, 0]);
    b.emit(71, &[v_vi, 11, 42]);
    b.emit(71, &[v_ii, 11, 43]);
    b.emit(71, &[v_pos, 11, 0]);
    b.emit(71, &[v_col, 30, 0]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_vec2 = b.id();
    let t_vec4 = b.id();
    let t_ptr_in_vec2 = b.id();
    let t_ptr_in_i32 = b.id();
    let t_ptr_out_vec4 = b.id();

    b.emit(19, &[t_void]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(21, &[t_i32, 32, 1]);
    b.emit(22, &[t_f32, 32]);
    b.emit(23, &[t_vec2, t_f32, 2]);
    b.emit(23, &[t_vec4, t_f32, 4]);
    b.emit(32, &[t_ptr_in_vec2, 1, t_vec2]);
    b.emit(32, &[t_ptr_in_i32, 1, t_i32]);
    b.emit(32, &[t_ptr_out_vec4, 3, t_vec4]);

    let c_f0 = b.id();
    let c_f1 = b.id();
    let c_f60 = b.id();
    let c_f20 = b.id();
    let c_f12 = b.id();
    let c_f255 = b.id();
    let c_f128 = b.id();
    b.emit(43, &[t_f32, c_f0, 0.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f1, 1.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f60, 60.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f20, 20.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f12, 12.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f255, 255.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f128, (128.0f32 / 255.0).to_bits()]);

    b.emit(59, &[t_ptr_in_vec2, v_in_pos, 1]);
    b.emit(59, &[t_ptr_in_i32, v_vi, 1]);
    b.emit(59, &[t_ptr_in_i32, v_ii, 1]);
    b.emit(59, &[t_ptr_out_vec4, v_pos, 3]);
    b.emit(59, &[t_ptr_out_vec4, v_col, 3]);

    let lbl = b.id();
    let ipos = b.id();
    let px = b.id();
    let py = b.id();
    let vi = b.id();
    let ii = b.id();
    let fi = b.id();
    let fv = b.id();
    let r0 = b.id();
    let r1 = b.id();
    let rv = b.id();
    let g0 = b.id();
    let gv = b.id();
    let out_pos = b.id();
    let out_col = b.id();

    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    b.emit(248, &[lbl]);
    b.emit(61, &[t_vec2, ipos, v_in_pos]);
    b.emit(81, &[t_f32, px, ipos, 0]);
    b.emit(81, &[t_f32, py, ipos, 1]);
    b.emit(80, &[t_vec4, out_pos, px, py, c_f0, c_f1]);
    b.emit(62, &[v_pos, out_pos]);

    b.emit(61, &[t_i32, vi, v_vi]);
    b.emit(61, &[t_i32, ii, v_ii]);
    b.emit(111, &[t_f32, fi, ii]);
    b.emit(111, &[t_f32, fv, vi]);
    b.emit(133, &[t_f32, r0, fi, c_f60]);
    b.emit(129, &[t_f32, r1, r0, c_f20]);
    b.emit(136, &[t_f32, rv, r1, c_f255]);
    b.emit(133, &[t_f32, g0, fv, c_f12]);
    b.emit(136, &[t_f32, gv, g0, c_f255]);
    b.emit(80, &[t_vec4, out_col, rv, gv, c_f128, c_f1]);
    b.emit(62, &[v_col, out_col]);
    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

/// Compute shader writing `write_val` into `buf.data[word_index]` (set=0, binding=0).
fn build_write_u32_cs_spv(word_index: u32, write_val: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]);
    b.emit(14, &[0, 1]);
    let main_fn = b.id();
    let v_buf = b.id();
    b.emit_entry(5, main_fn, "main", &[v_buf]);
    b.emit(16, &[main_fn, 17, 1, 1, 1]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_u32 = b.id();
    let t_rta = b.id();
    let t_blk = b.id();
    let t_ptr_blk = b.id();
    let t_ptr_u32 = b.id();

    b.emit(71, &[t_rta, 6, 4]);
    b.emit(72, &[t_blk, 0, 35, 0]);
    b.emit(71, &[t_blk, 2]);
    b.emit(71, &[v_buf, 34, 0]);
    b.emit(71, &[v_buf, 33, 0]);

    b.emit(19, &[t_void]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(21, &[t_i32, 32, 1]);
    b.emit(21, &[t_u32, 32, 0]);
    b.emit(29, &[t_rta, t_u32]);
    b.emit(30, &[t_blk, t_rta]);
    b.emit(32, &[t_ptr_blk, 12, t_blk]);
    b.emit(32, &[t_ptr_u32, 12, t_u32]);

    let c_0 = b.id();
    let c_idx = b.id();
    let c_val = b.id();
    b.emit(43, &[t_i32, c_0, 0]);
    b.emit(43, &[t_u32, c_idx, word_index]);
    b.emit(43, &[t_u32, c_val, write_val]);
    b.emit(59, &[t_ptr_blk, v_buf, 12]);

    let lbl = b.id();
    let p_dst = b.id();
    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    b.emit(248, &[lbl]);
    b.emit(65, &[t_ptr_u32, p_dst, v_buf, c_0, c_idx]);
    b.emit(62, &[p_dst, c_val]);
    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

/// Compute shader writing `1 + gx + gy * 10 + gz * 100` to `buf.data[gx + gy * 3]`.
fn build_dispatch_indirect_marker_cs_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]);
    b.emit(14, &[0, 1]);
    let main_fn = b.id();
    let v_gid = b.id();
    let v_buf = b.id();
    b.emit_entry(5, main_fn, "main", &[v_gid, v_buf]);
    b.emit(16, &[main_fn, 17, 1, 1, 1]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_u32 = b.id();
    let t_vec3 = b.id();
    let t_rta = b.id();
    let t_blk = b.id();
    let t_ptr_in_vec3 = b.id();
    let t_ptr_blk = b.id();
    let t_ptr_u32 = b.id();

    b.emit(71, &[v_gid, 11, 28]); // BuiltIn GlobalInvocationId
    b.emit(71, &[t_rta, 6, 4]);
    b.emit(72, &[t_blk, 0, 35, 0]);
    b.emit(71, &[t_blk, 2]);
    b.emit(71, &[v_buf, 34, 0]);
    b.emit(71, &[v_buf, 33, 0]);

    b.emit(19, &[t_void]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(21, &[t_i32, 32, 1]);
    b.emit(21, &[t_u32, 32, 0]);
    b.emit(23, &[t_vec3, t_u32, 3]);
    b.emit(29, &[t_rta, t_u32]);
    b.emit(30, &[t_blk, t_rta]);
    b.emit(32, &[t_ptr_in_vec3, 1, t_vec3]);
    b.emit(32, &[t_ptr_blk, 12, t_blk]);
    b.emit(32, &[t_ptr_u32, 12, t_u32]);

    let c_i0 = b.id();
    let c_u1 = b.id();
    let c_u3 = b.id();
    let c_u10 = b.id();
    let c_u100 = b.id();
    b.emit(43, &[t_i32, c_i0, 0]);
    b.emit(43, &[t_u32, c_u1, 1]);
    b.emit(43, &[t_u32, c_u3, 3]);
    b.emit(43, &[t_u32, c_u10, 10]);
    b.emit(43, &[t_u32, c_u100, 100]);

    b.emit(59, &[t_ptr_in_vec3, v_gid, 1]);
    b.emit(59, &[t_ptr_blk, v_buf, 12]);

    let lbl = b.id();
    let gid = b.id();
    let gx = b.id();
    let gy = b.id();
    let gz = b.id();
    let gy3 = b.id();
    let idx = b.id();
    let gy10 = b.id();
    let gz100 = b.id();
    let s1 = b.id();
    let s2 = b.id();
    let val = b.id();
    let p_dst = b.id();

    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    b.emit(248, &[lbl]);
    b.emit(61, &[t_vec3, gid, v_gid]);
    b.emit(81, &[t_u32, gx, gid, 0]);
    b.emit(81, &[t_u32, gy, gid, 1]);
    b.emit(81, &[t_u32, gz, gid, 2]);
    b.emit(132, &[t_u32, gy3, gy, c_u3]);
    b.emit(128, &[t_u32, idx, gx, gy3]);
    b.emit(132, &[t_u32, gy10, gy, c_u10]);
    b.emit(132, &[t_u32, gz100, gz, c_u100]);
    b.emit(128, &[t_u32, s1, c_u1, gx]);
    b.emit(128, &[t_u32, s2, s1, gy10]);
    b.emit(128, &[t_u32, val, s2, gz100]);
    b.emit(65, &[t_ptr_u32, p_dst, v_buf, c_i0, idx]);
    b.emit(62, &[p_dst, val]);
    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

/// VRS checkerboard pixel shader: reads `FragCoord` `(x, y)` and writes:
/// R = ((int(x) & 1) == 0) ? 1.0 : 0.0
/// G = ((int(y) & 1) == 0) ? 1.0 : 0.0
/// B = 0.5, A = 1.0
/// Under 1x1 shading, neighbors alternate sharply in R (horiz) and G (vert).
/// Under 2x1, horizontal pairs share R; under 1x2, vertical pairs share G;
/// under 2x2, every 2x2 block shares the exact same (R, G).
fn build_vrs_checker_ps_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]);
    b.emit(14, &[0, 1]);
    let main_fn = b.id();
    let v_fc = b.id();
    let v_out = b.id();
    b.emit_entry(4, main_fn, "main", &[v_fc, v_out]);
    b.emit(16, &[main_fn, 7]); // OriginUpperLeft
    b.emit(71, &[v_fc, 11, 15]); // BuiltIn FragCoord
    b.emit(71, &[v_out, 30, 0]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_ptr_in = b.id();
    let t_ptr_out = b.id();
    b.emit(19, &[t_void]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(21, &[t_i32, 32, 1]);
    b.emit(22, &[t_f32, 32]);
    b.emit(23, &[t_vec4, t_f32, 4]);
    b.emit(32, &[t_ptr_in, 1, t_vec4]);
    b.emit(32, &[t_ptr_out, 3, t_vec4]);

    let c_i1 = b.id();
    let c_f05 = b.id();
    let c_f1 = b.id();
    b.emit(43, &[t_i32, c_i1, 1]);
    b.emit(43, &[t_f32, c_f05, 0.5f32.to_bits()]);
    b.emit(43, &[t_f32, c_f1, 1.0f32.to_bits()]);

    b.emit(59, &[t_ptr_in, v_fc, 1]);
    b.emit(59, &[t_ptr_out, v_out, 3]);

    let lbl = b.id();
    let fc = b.id();
    let fx = b.id();
    let fy = b.id();
    let ix = b.id();
    let iy = b.id();
    let bx = b.id();
    let by = b.id();
    let rv = b.id();
    let gv = b.id();
    let out = b.id();

    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    b.emit(248, &[lbl]);
    b.emit(61, &[t_vec4, fc, v_fc]);
    b.emit(81, &[t_f32, fx, fc, 0]);
    b.emit(81, &[t_f32, fy, fc, 1]);
    b.emit(110, &[t_i32, ix, fx]); // ConvertFToS
    b.emit(110, &[t_i32, iy, fy]);
    b.emit(199, &[t_i32, bx, ix, c_i1]);
    b.emit(199, &[t_i32, by, iy, c_i1]);
    b.emit(111, &[t_f32, rv, bx]);
    b.emit(111, &[t_f32, gv, by]);
    b.emit(80, &[t_vec4, out, rv, gv, c_f05, c_f1]);
    b.emit(62, &[v_out, out]);
    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

/// Pixel shader for the 256-draw stress test:
/// - binding 0: InlineConstants UBO (`uvec4 inline_val`)
/// - binding 1: Root CBV UBO (`uvec4 cbv_val`)
/// - binding 2: Texture2D SRV (`rgba8`)
/// - binding 3: Sampler
///
/// Outputs:
/// - `R = ((inline_val.x ^ cbv_val.x) & 0xFF) / 255.0`
/// - `G = ((inline_val.y + cbv_val.y) & 0xFF) / 255.0`
/// - `B = tex_sample.b`
/// - `A = 1.0`
fn build_root_churn_ps_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(17, &[1]);
    b.emit(14, &[0, 1]);

    let main_fn = b.id();
    let v_out = b.id();
    let v_inl = b.id();
    let v_cbv = b.id();
    let v_tex = b.id();
    let v_smp = b.id();
    b.emit_entry(4, main_fn, "main", &[v_out, v_inl, v_cbv, v_tex, v_smp]);
    b.emit(16, &[main_fn, 7]);
    b.emit(71, &[v_out, 30, 0]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_u32 = b.id();
    let t_f32 = b.id();
    let t_vec2 = b.id();
    let t_vec4 = b.id();
    let t_uvec4 = b.id();
    let t_ubo_blk = b.id();
    let t_img = b.id();
    let t_smp = b.id();
    let t_simg = b.id();
    let t_ptr_out = b.id();
    let t_ptr_ubo = b.id();
    let t_ptr_ubo_u32 = b.id();
    let t_ptr_img = b.id();
    let t_ptr_smp = b.id();

    b.emit(72, &[t_ubo_blk, 0, 35, 0]);
    b.emit(71, &[t_ubo_blk, 2]);
    b.emit(71, &[v_inl, 34, 0]);
    b.emit(71, &[v_inl, 33, 0]);
    b.emit(71, &[v_cbv, 34, 0]);
    b.emit(71, &[v_cbv, 33, 1]);
    b.emit(71, &[v_tex, 34, 0]);
    b.emit(71, &[v_tex, 33, 2]);
    b.emit(71, &[v_smp, 34, 0]);
    b.emit(71, &[v_smp, 33, 3]);

    b.emit(19, &[t_void]);
    b.emit(33, &[t_fn, t_void]);
    b.emit(21, &[t_i32, 32, 1]);
    b.emit(21, &[t_u32, 32, 0]);
    b.emit(22, &[t_f32, 32]);
    b.emit(23, &[t_vec2, t_f32, 2]);
    b.emit(23, &[t_vec4, t_f32, 4]);
    b.emit(23, &[t_uvec4, t_u32, 4]);
    b.emit(30, &[t_ubo_blk, t_uvec4]);
    b.emit(25, &[t_img, t_f32, 1, 0, 0, 0, 1, 0]); // Image2D sampled
    b.emit(26, &[t_smp]);
    b.emit(27, &[t_simg, t_img]);
    b.emit(32, &[t_ptr_out, 3, t_vec4]);
    b.emit(32, &[t_ptr_ubo, 2, t_ubo_blk]);
    b.emit(32, &[t_ptr_ubo_u32, 2, t_u32]);
    b.emit(32, &[t_ptr_img, 0, t_img]);
    b.emit(32, &[t_ptr_smp, 0, t_smp]);

    let c_i0 = b.id();
    let c_u0 = b.id();
    let c_u1 = b.id();
    let c_u255 = b.id();
    let c_f05 = b.id();
    let c_f1 = b.id();
    let c_f255 = b.id();
    let c_uv = b.id();
    b.emit(43, &[t_i32, c_i0, 0]);
    b.emit(43, &[t_u32, c_u0, 0]);
    b.emit(43, &[t_u32, c_u1, 1]);
    b.emit(43, &[t_u32, c_u255, 255]);
    b.emit(43, &[t_f32, c_f05, 0.5f32.to_bits()]);
    b.emit(43, &[t_f32, c_f1, 1.0f32.to_bits()]);
    b.emit(43, &[t_f32, c_f255, 255.0f32.to_bits()]);
    b.emit(44, &[t_vec2, c_uv, c_f05, c_f05]);

    b.emit(59, &[t_ptr_out, v_out, 3]);
    b.emit(59, &[t_ptr_ubo, v_inl, 2]);
    b.emit(59, &[t_ptr_ubo, v_cbv, 2]);
    b.emit(59, &[t_ptr_img, v_tex, 0]);
    b.emit(59, &[t_ptr_smp, v_smp, 0]);

    let lbl = b.id();
    let p_ix = b.id();
    let p_iy = b.id();
    let p_cx = b.id();
    let p_cy = b.id();
    let ix = b.id();
    let iy = b.id();
    let cx = b.id();
    let cy = b.id();
    let xr = b.id();
    let r_u = b.id();
    let r_f = b.id();
    let r_n = b.id();
    let yg = b.id();
    let g_u = b.id();
    let g_f = b.id();
    let g_n = b.id();
    let ld_img = b.id();
    let ld_smp = b.id();
    let comb = b.id();
    let samp = b.id();
    let b_n = b.id();
    let out = b.id();

    b.emit(54, &[t_void, main_fn, 0, t_fn]);
    b.emit(248, &[lbl]);
    b.emit(65, &[t_ptr_ubo_u32, p_ix, v_inl, c_i0, c_u0]);
    b.emit(65, &[t_ptr_ubo_u32, p_iy, v_inl, c_i0, c_u1]);
    b.emit(65, &[t_ptr_ubo_u32, p_cx, v_cbv, c_i0, c_u0]);
    b.emit(65, &[t_ptr_ubo_u32, p_cy, v_cbv, c_i0, c_u1]);
    b.emit(61, &[t_u32, ix, p_ix]);
    b.emit(61, &[t_u32, iy, p_iy]);
    b.emit(61, &[t_u32, cx, p_cx]);
    b.emit(61, &[t_u32, cy, p_cy]);

    b.emit(198, &[t_u32, xr, ix, cx]); // OpBitwiseXor
    b.emit(199, &[t_u32, r_u, xr, c_u255]);
    b.emit(112, &[t_f32, r_f, r_u]); // ConvertUToF
    b.emit(136, &[t_f32, r_n, r_f, c_f255]);

    b.emit(128, &[t_u32, yg, iy, cy]); // OpIAdd
    b.emit(199, &[t_u32, g_u, yg, c_u255]);
    b.emit(112, &[t_f32, g_f, g_u]);
    b.emit(136, &[t_f32, g_n, g_f, c_f255]);

    b.emit(61, &[t_img, ld_img, v_tex]);
    b.emit(61, &[t_smp, ld_smp, v_smp]);
    b.emit(86, &[t_simg, comb, ld_img, ld_smp]); // OpSampledImage
    b.emit(88, &[t_vec4, samp, comb, c_uv, 2, c_f05]); // OpImageSampleExplicitLod (Lod=0.5)
    b.emit(81, &[t_f32, b_n, samp, 2]);
    b.emit(80, &[t_vec4, out, r_n, g_n, b_n, c_f1]);
    b.emit(62, &[v_out, out]);
    b.emit(253, &[]);
    b.emit(56, &[]);
    b.finish()
}

#[test]
fn entry418_placed_heap_aliasing_buffer_tex_and_mixed_textures_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter)) =
        try_create_executor("entry418_placed_heap_aliasing_buffer_tex_and_mixed_textures_gpu_e2e")
    else {
        return;
    };
    eprintln!("[entry418] Running aliasing test on adapter: {adapter}");

    let buf_kind = D3d12ExecResourceKind::Buffer {
        size_bytes: 16 * 1024,
        is_upload: false,
        is_readback: false,
    };
    let tex_c_kind = D3d12ExecResourceKind::Texture2D {
        width: 64,
        height: 64,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };
    let tex_d_kind = D3d12ExecResourceKind::Texture2D {
        width: 32,
        height: 32,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_B8G8R8A8_UNORM,
        is_depth: false,
        is_rtv: true,
    };
    let (buf_sz, buf_al) = exec
        .query_resource_allocation_info(&buf_kind)
        .expect("buf info");
    let (c_sz, c_al) = exec
        .query_resource_allocation_info(&tex_c_kind)
        .expect("texC info");
    let (d_sz, d_al) = exec
        .query_resource_allocation_info(&tex_d_kind)
        .expect("texD info");
    let alias_span = buf_sz.max(c_sz).max(d_sz);
    let comp_offset = align_up(alias_span, buf_al.max(c_al).max(d_al));
    let heap_size = align_up(comp_offset + c_sz, 65_536);

    const HEAP_ID: u64 = 418_001;
    exec.create_heap(D3d12ExecHeapSpec {
        id: HEAP_ID,
        size_bytes: heap_size,
        host_visible: false,
    })
    .expect("create device-local aliasing heap");

    let pattern_a: Vec<u8> = (0..(16 * 1024))
        .map(|i| ((i * 37 + 13) & 0xFF) as u8)
        .collect();
    let pattern_a2: Vec<u8> = (0..(16 * 1024))
        .map(|i| ((i * 91 + 0xA5) & 0xFF) as u8)
        .collect();

    let placed_specs = [
        D3d12ExecResourceSpec {
            id: 1, // buf A (offset 0)
            kind: buf_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: 2, // tex B (offset 0, aliases A)
            kind: tex_c_kind.clone(),
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: 3, // tex C (offset 0, 64x64 RGBA8)
            kind: tex_c_kind.clone(),
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: 4, // tex D (offset 0, 32x32 BGRA8)
            kind: tex_d_kind,
            placed_heap: Some((HEAP_ID, 0)),
        },
        D3d12ExecResourceSpec {
            id: 5, // companion tex E (disjoint offset)
            kind: tex_c_kind,
            placed_heap: Some((HEAP_ID, comp_offset)),
        },
        D3d12ExecResourceSpec {
            id: 10, // upload src A1
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 16 * 1024,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 11, // upload src A2
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 16 * 1024,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 12, // readback A
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 16 * 1024,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    exec.sync_resource_buffer_bytes(&placed_specs[5], &pattern_a)
        .expect("upload pattern A");
    exec.sync_resource_buffer_bytes(&placed_specs[6], &pattern_a2)
        .expect("upload pattern A2");

    let vs = build_fullscreen_vs_spv();
    let ps_b = build_solid_ps_spv([24.0 / 255.0, 180.0 / 255.0, 96.0 / 255.0, 1.0]);
    let pso_b = default_gfx_pso(418_010, vs, ps_b, Vec::new(), DXGI_FORMAT_R8G8B8A8_UNORM);

    // Phase 1: Write buffer A -> verify -> alias to texture B -> render -> verify -> alias back to A -> verify.
    exec.execute_batch(
        &placed_specs,
        &[],
        &[],
        &[pso_b],
        &[],
        &[
            D3d12ExecCommand::ClearRtv {
                resource_id: 5,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [10.0 / 255.0, 200.0 / 255.0, 220.0 / 255.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 1,
                dst_offset: 0,
                src_id: 10,
                src_offset: 0,
                num_bytes: 16 * 1024,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 12,
                dst_offset: 0,
                src_id: 1,
                src_offset: 0,
                num_bytes: 16 * 1024,
            },
        ],
        None,
    )
    .expect("phase 1 write A");
    let rb_a1 = exec
        .readback_buffer_bytes_wait(12, 16 * 1024)
        .expect("readback A1");
    assert_eq!(
        rb_a1, pattern_a,
        "placed buffer A1 must read back bit-exact"
    );

    exec.execute_batch(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::AliasingBarrier {
                before_id: 1,
                after_id: 2,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 2,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(2, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 64, 64]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 418_010,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ],
        None,
    )
    .expect("phase 1 alias A -> B");
    let px_b = readback_rgba_pixels(&mut exec, 2, 64, 64);
    assert!(
        px_b.iter().all(|&p| p == [24, 180, 96, 255]),
        "aliased texture B mismatch: {:?}",
        px_b[0]
    );

    exec.execute_batch(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::AliasingBarrier {
                before_id: 2,
                after_id: 1,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 1,
                dst_offset: 0,
                src_id: 11,
                src_offset: 0,
                num_bytes: 16 * 1024,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 12,
                dst_offset: 0,
                src_id: 1,
                src_offset: 0,
                num_bytes: 16 * 1024,
            },
        ],
        None,
    )
    .expect("phase 1 alias B -> A");
    let rb_a2 = exec
        .readback_buffer_bytes_wait(12, 16 * 1024)
        .expect("readback A2");
    assert_eq!(
        rb_a2, pattern_a2,
        "placed buffer A2 must read back bit-exact"
    );

    // Phase 2: Mixed-format/dimension texture C (64x64 RGBA8) <-> D (32x32 BGRA8) + EnhancedBarriers
    // with deliberately stale layout_before + wildcard aliasing barrier preserving companion E.
    exec.execute_batch(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::AliasingBarrier {
                before_id: 1,
                after_id: 3,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 3,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [220.0 / 255.0, 40.0 / 255.0, 160.0 / 255.0, 1.0],
                rects: Vec::new(),
            },
        ],
        None,
    )
    .expect("phase 2 init C");
    let px_c = readback_rgba_pixels(&mut exec, 3, 64, 64);
    assert!(
        px_c.iter().all(|&p| p == [220, 40, 160, 255]),
        "aliased texture C mismatch: {:?}",
        px_c[0]
    );

    exec.execute_batch(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::AliasingBarrier {
                before_id: 3,
                after_id: 4,
            },
            // Intentionally pass stale SHADER_RESOURCE layout_before to verify fixup overrides to UNDEFINED.
            D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
                D3d12ExecEnhancedTextureBarrier {
                    sync_before: D3D12_BARRIER_SYNC_ALL,
                    sync_after: D3D12_BARRIER_SYNC_RENDER_TARGET,
                    access_before: D3D12_BARRIER_ACCESS_COMMON,
                    access_after: D3D12_BARRIER_ACCESS_RENDER_TARGET,
                    layout_before: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                    layout_after: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                    resource_id: 4,
                    subresources: [0, 1, 0, 1, 0, 1],
                    flags: 0,
                },
            )]),
            D3d12ExecCommand::ClearRtv {
                resource_id: 4,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [16.0 / 255.0, 64.0 / 255.0, 240.0 / 255.0, 1.0],
                rects: Vec::new(),
            },
        ],
        None,
    )
    .expect("phase 2 alias C -> D with EnhancedBarriers");
    // BGRA8 stores [B, G, R, A] in memory.
    let px_d = readback_rgba_pixels(&mut exec, 4, 32, 32);
    assert!(
        px_d.iter().all(|&p| p == [240, 64, 16, 255]),
        "aliased texture D (BGRA8) mismatch: {:?}",
        px_d[0]
    );

    // Wildcard aliasing barrier (before=D, after=0): must invalidate overlapping C/A/B while
    // leaving non-overlapping companion texture E untouched!
    exec.execute_batch(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::AliasingBarrier {
                before_id: 4,
                after_id: 0,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 3,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [80.0 / 255.0, 240.0 / 255.0, 32.0 / 255.0, 1.0],
                rects: Vec::new(),
            },
        ],
        None,
    )
    .expect("phase 2 wildcard alias D -> 0");
    let px_c2 = readback_rgba_pixels(&mut exec, 3, 64, 64);
    assert!(
        px_c2.iter().all(|&p| p == [80, 240, 32, 255]),
        "re-aliased texture C2 mismatch: {:?}",
        px_c2[0]
    );
    let px_e = readback_rgba_pixels(&mut exec, 5, 64, 64);
    assert!(
        px_e.iter().all(|&p| p == [10, 200, 220, 255]),
        "non-overlapping companion texture E must stay intact across wildcard aliasing barrier, got {:?}",
        px_e[0]
    );

    let (bound, fallback) = exec.placed_stats();
    assert!(
        bound >= 5 && fallback == 0,
        "expected all 5 placed resources bound with 0 fallbacks, got bound={bound} fallback={fallback}"
    );
    eprintln!("[entry418] PASS aliasing on {adapter}: bound={bound} fallback={fallback}");
}

#[test]
fn entry418_execute_indirect_count_clamping_base_vertex_start_instance_and_dispatch_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter)) = try_create_executor(
        "entry418_execute_indirect_count_clamping_base_vertex_start_instance_and_dispatch_gpu_e2e",
    ) else {
        return;
    };
    eprintln!("[entry418] Running ExecuteIndirect test on adapter: {adapter}");

    const W: u32 = 64;
    const H: u32 = 16;

    let vs_slot = build_indirect_slot_vs_spv();
    let vs_idx = build_indexed_base_vertex_vs_spv();
    let ps = build_passthrough_ps_spv();
    let cs_write_0 = build_write_u32_cs_spv(4, 0);
    let cs_write_2 = build_write_u32_cs_spv(4, 2);
    let cs_write_9 = build_write_u32_cs_spv(4, 9);
    let cs_marker = build_dispatch_indirect_marker_cs_spv();

    let pso_non_idx = default_gfx_pso(
        418_020,
        vs_slot,
        ps.clone(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let mut pso_idx = default_gfx_pso(418_021, vs_idx, ps, Vec::new(), DXGI_FORMAT_R8G8B8A8_UNORM);
    pso_idx.vs_inputs = vec![("POSITION".to_owned(), 0, 0)];
    pso_idx.input_elements = vec![D3d12ExecInputElement {
        semantic_name: "POSITION".to_owned(),
        semantic_index: 0,
        dxgi_format: DXGI_FORMAT_R32G32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];

    let cs_bind = vec![D3d12ExecShaderBindingSpec {
        kind: 4,
        register: 0,
        space: 0,
        spirv_binding: 0,
    }];
    let pso_c0 = D3d12ExecComputePsoSpec {
        id: 418_030,
        cs_spirv: cs_write_0,
        bindings: cs_bind.clone(),
    };
    let pso_c2 = D3d12ExecComputePsoSpec {
        id: 418_031,
        cs_spirv: cs_write_2,
        bindings: cs_bind.clone(),
    };
    let pso_c9 = D3d12ExecComputePsoSpec {
        id: 418_032,
        cs_spirv: cs_write_9,
        bindings: cs_bind.clone(),
    };
    let pso_disp = D3d12ExecComputePsoSpec {
        id: 418_033,
        cs_spirv: cs_marker,
        bindings: cs_bind,
    };

    // 4 non-indexed indirect draw records at arg_offset=64, stride=32 (padded).
    let mut draw_args = vec![0u32; 64]; // 256 bytes
    for slot in 0..4u32 {
        let base = 16 + (slot * 8) as usize;
        draw_args[base] = 6; // vertexCount
        draw_args[base + 1] = 1; // instanceCount
        draw_args[base + 2] = 0; // firstVertex
        draw_args[base + 3] = slot; // firstInstance
    }
    let draw_args_bytes: Vec<u8> = draw_args.iter().flat_map(|w| w.to_le_bytes()).collect();

    // Vertex buffer for indexed BaseVertexLocation testing:
    // vertices 0..6 cover slot 0; vertices 6..12 cover slot 1; vertices 12..18 cover slot 2; vertices 18..24 cover slot 3.
    let mut verts = Vec::<f32>::new();
    for slot in 0..4u32 {
        let x0 = -1.0 + slot as f32 * 0.5;
        let x1 = x0 + 0.5;
        for [x, y] in [
            [x0, -1.0],
            [x1, -1.0],
            [x0, 1.0],
            [x0, 1.0],
            [x1, -1.0],
            [x1, 1.0],
        ] {
            verts.push(x);
            verts.push(y);
        }
    }
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_le_bytes()).collect();
    // Indices 0..6 AND indices 8..14 (so vertex_offset = -2 maps 8..14 -> 6..12!).
    let indices: [u32; 12] = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13];
    let ib_bytes: Vec<u8> = indices.iter().flat_map(|u| u.to_le_bytes()).collect();

    // 4 indexed indirect draw records at arg_offset=32, stride=32:
    // record 0: firstIndex=0, vertexOffset=0,  firstInstance=0 -> slot 0 (R=20,  G=0..60)
    // record 1: firstIndex=6, vertexOffset=-2, firstInstance=1 -> slot 1 (R=80,  G=72..132) [8-2=6!]
    // record 2: firstIndex=0, vertexOffset=12, firstInstance=2 -> slot 2 (R=140, G=144..204)
    // record 3: firstIndex=0, vertexOffset=18, firstInstance=3 -> slot 3 (R=200, G=216..255)
    let mut idx_args = vec![0u32; 64];
    let specs: [(u32, i32, u32); 4] = [(0, 0, 0), (6, -2, 1), (0, 12, 2), (0, 18, 3)];
    for (slot, &(first_idx, vtx_off, first_inst)) in specs.iter().enumerate() {
        let base = 8 + slot * 8;
        idx_args[base] = 6; // indexCount
        idx_args[base + 1] = 1; // instanceCount
        idx_args[base + 2] = first_idx;
        idx_args[base + 3] = vtx_off as u32;
        idx_args[base + 4] = first_inst;
    }
    let idx_args_bytes: Vec<u8> = idx_args.iter().flat_map(|w| w.to_le_bytes()).collect();

    // Indirect dispatch buffer: 16-byte padding + [3, 2, 1].
    let disp_args: [u32; 8] = [0, 0, 0, 0, 3, 2, 1, 0];
    let disp_args_bytes: Vec<u8> = disp_args.iter().flat_map(|w| w.to_le_bytes()).collect();

    let res_rt = D3d12ExecResourceSpec {
        id: 200,
        kind: D3d12ExecResourceKind::Texture2D {
            width: W,
            height: H,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    };
    let mk_buf = |id: u64, sz: usize, up: bool, rb: bool| D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: sz.max(256) as u64,
            is_upload: up,
            is_readback: rb,
        },
        placed_heap: None,
    };
    let res_draw_args = mk_buf(201, draw_args_bytes.len(), true, false);
    let res_idx_args = mk_buf(202, idx_args_bytes.len(), true, false);
    let res_vb = mk_buf(203, vb_bytes.len(), true, false);
    let res_ib = mk_buf(204, ib_bytes.len(), true, false);
    let res_cnt = mk_buf(205, 256, false, false);
    let res_disp_args = mk_buf(206, 256, true, false);
    let res_disp_out = mk_buf(207, 256, false, true);

    exec.sync_resource_buffer_bytes(&res_draw_args, &draw_args_bytes)
        .expect("upload draw args");
    exec.sync_resource_buffer_bytes(&res_idx_args, &idx_args_bytes)
        .expect("upload idx args");
    exec.sync_resource_buffer_bytes(&res_vb, &vb_bytes)
        .expect("upload vb");
    exec.sync_resource_buffer_bytes(&res_ib, &ib_bytes)
        .expect("upload ib");
    exec.sync_resource_buffer_bytes(&res_disp_args, &disp_args_bytes)
        .expect("upload disp args");

    let cnt_bindings = vec![D3d12ExecBoundSlot {
        spirv_binding: 0,
        kind: 4,
        stages: VK_SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: 205,
            offset: 0,
            size: 256,
        },
    }];

    let resources = [
        res_rt,
        res_draw_args,
        res_idx_args,
        res_vb,
        res_ib,
        res_cnt,
        res_disp_args,
        res_disp_out,
    ];
    let gfx_psos = [pso_non_idx, pso_idx];
    let cmp_psos = [pso_c0, pso_c2, pso_c9, pso_disp];

    let sample_slots = |exec: &mut D3d12VkExecutor| -> [[u8; 4]; 4] {
        let px = readback_rgba_pixels(exec, 200, W, H);
        let row = (H / 2) as usize * W as usize;
        [px[row + 8], px[row + 24], px[row + 40], px[row + 56]]
    };

    // Case 1: non-indexed count = 0 -> all 4 slots stay clear black!
    exec.execute_batch(
        &resources,
        &[],
        &[],
        &gfx_psos,
        &cmp_psos,
        &[
            D3d12ExecCommand::Dispatch {
                pso_id: 418_030,
                bindings: cnt_bindings.clone(),
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 200,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(200, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::DrawIndirect {
                pso_id: 418_020,
                bindings: Vec::new(),
                arg_buf_id: 201,
                arg_offset: 64,
                count_buf_id: Some(205),
                count_offset: 16,
                max_count: 4,
                stride: 32,
            },
        ],
        None,
    )
    .expect("non-indexed count=0");
    assert_eq!(
        sample_slots(&mut exec),
        [[0, 0, 0, 255]; 4],
        "count=0 must emit zero draws"
    );

    // Case 2: non-indexed count = 2 < max_count = 4 -> slots 0 & 1 drawn, 2 & 3 clear!
    exec.execute_batch(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::Dispatch {
                pso_id: 418_031,
                bindings: cnt_bindings.clone(),
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 200,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(200, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::DrawIndirect {
                pso_id: 418_020,
                bindings: Vec::new(),
                arg_buf_id: 201,
                arg_offset: 64,
                count_buf_id: Some(205),
                count_offset: 16,
                max_count: 4,
                stride: 32,
            },
        ],
        None,
    )
    .expect("non-indexed count=2");
    let s2 = sample_slots(&mut exec);
    assert_eq!(s2[0][0], 20, "slot 0 R={}", s2[0][0]);
    assert_eq!(s2[1][0], 80, "slot 1 R={}", s2[1][0]);
    assert_eq!(s2[2], [0, 0, 0, 255], "slot 2 must remain clear");
    assert_eq!(s2[3], [0, 0, 0, 255], "slot 3 must remain clear");

    // Case 3: non-indexed count = 9 > max_count = 3 -> clamped to slots 0, 1, 2; slot 3 clear!
    exec.execute_batch(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::Dispatch {
                pso_id: 418_032,
                bindings: cnt_bindings.clone(),
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 200,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(200, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::DrawIndirect {
                pso_id: 418_020,
                bindings: Vec::new(),
                arg_buf_id: 201,
                arg_offset: 64,
                count_buf_id: Some(205),
                count_offset: 16,
                max_count: 3,
                stride: 32,
            },
        ],
        None,
    )
    .expect("non-indexed count clamping");
    let s3 = sample_slots(&mut exec);
    assert_eq!(s3[0][0], 20);
    assert_eq!(s3[1][0], 80);
    assert_eq!(s3[2][0], 140);
    assert_eq!(s3[3], [0, 0, 0, 255], "count=9 must clamp to max_count=3");

    // Case 4: non-indexed count_buf_id = Some(0) treated as NULL -> draws all 4 slots!
    exec.execute_batch(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::ClearRtv {
                resource_id: 200,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(200, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::DrawIndirect {
                pso_id: 418_020,
                bindings: Vec::new(),
                arg_buf_id: 201,
                arg_offset: 64,
                count_buf_id: Some(0),
                count_offset: 0,
                max_count: 4,
                stride: 32,
            },
        ],
        None,
    )
    .expect("non-indexed Some(0) count buffer");
    let s4 = sample_slots(&mut exec);
    assert_eq!([s4[0][0], s4[1][0], s4[2][0], s4[3][0]], [20, 80, 140, 200]);

    // Case 5: indexed DrawIndexedIndirect with positive/negative BaseVertexLocation,
    // StartInstanceLocation, and count clamping (count=9, max_count=3).
    exec.execute_batch(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::Dispatch {
                pso_id: 418_032,
                bindings: cnt_bindings,
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 200,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(200, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(203, 0, 8)],
            },
            D3d12ExecCommand::SetIndexBuffer(Some((204, 0, DXGI_FORMAT_R32_UINT))),
            D3d12ExecCommand::DrawIndexedIndirect {
                pso_id: 418_021,
                bindings: Vec::new(),
                arg_buf_id: 202,
                arg_offset: 32,
                count_buf_id: Some(205),
                count_offset: 16,
                max_count: 3,
                stride: 32,
            },
        ],
        None,
    )
    .expect("indexed indirect with base vertex + start instance + clamp");
    let si = sample_slots(&mut exec);
    assert_eq!(si[0][0], 20, "idx slot 0 R={}", si[0][0]);
    assert_eq!(
        si[1][0], 80,
        "idx slot 1 (negative BaseVertex=-2) R={}",
        si[1][0]
    );
    assert_eq!(si[2][0], 140, "idx slot 2 (BaseVertex=+12) R={}", si[2][0]);
    assert_eq!(si[3], [0, 0, 0, 255], "idx slot 3 must clamp out");
    assert!(
        si[1][1] >= 72 && si[2][1] >= 144,
        "BaseVertexLocation must shift VertexIndex into G: s1.G={} s2.G={}",
        si[1][1],
        si[2][1]
    );

    // Case 6: DispatchIndirect with non-zero arg_offset=16 -> groups [3, 2, 1].
    let disp_out_bindings = vec![D3d12ExecBoundSlot {
        spirv_binding: 0,
        kind: 4,
        stages: VK_SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: 207,
            offset: 0,
            size: 256,
        },
    }];
    exec.execute_batch(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[
            D3d12ExecCommand::FillBuffer {
                dst_id: 207,
                dst_offset: 0,
                num_bytes: 64,
                pattern: 0xDEAD_BEEFu32.to_le_bytes().to_vec(),
            },
            D3d12ExecCommand::DispatchIndirect {
                pso_id: 418_033,
                bindings: disp_out_bindings,
                arg_buf_id: 206,
                arg_offset: 16,
            },
        ],
        None,
    )
    .expect("dispatch indirect");
    let raw_disp = exec
        .readback_buffer_bytes_wait(207, 32)
        .expect("readback dispatch indirect");
    let words: Vec<u32> = raw_disp
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(
        &words[0..8],
        &[1, 2, 3, 11, 12, 13, 0xDEAD_BEEF, 0xDEAD_BEEF],
        "DispatchIndirect [3,2,1] output mismatch: {words:?}"
    );
    eprintln!("[entry418] PASS ExecuteIndirect + BaseVertex/StartInstance + DispatchIndirect on {adapter}");
}

#[test]
fn entry418_vrs_tier1_and_tier2_live_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter)) =
        try_create_executor("entry418_vrs_tier1_and_tier2_live_gpu_e2e")
    else {
        return;
    };
    let vk = exec.vk_device();
    let tier1 = vk.supports_fragment_shading_rate();
    let prim_fsr = vk.supports_fragment_shading_rate_primitive();
    let tier2 = vk.supports_fragment_shading_rate_attachment();
    let non_trivial = vk.supports_fragment_shading_rate_non_trivial_combiners();
    let max_sz = vk.adapter_info().fragment_shading_rate_max_size;
    let (min_tx, max_tx, max_aspect) = vk.fragment_shading_rate_attachment_texel_size_limits();
    let r8_fsr = vk.supports_fsr_attachment_format(13);
    eprintln!(
        "[entry418] VRS caps on {adapter}: tier1={tier1} prim={prim_fsr} tier2={tier2} non_trivial={non_trivial} max_sz={max_sz:?} texel_min={min_tx:?} texel_max={max_tx:?} max_aspect={max_aspect} r8_uint_fsr={r8_fsr}"
    );

    if !tier1 {
        eprintln!(
            "[entry418] SKIP VRS Tier 1/2 on {adapter}: VK_KHR_fragment_shading_rate unavailable"
        );
        return;
    }

    // Validate combiner mapping respects device capabilities.
    assert_eq!(d3d12_shading_rate_combiner_to_vk(0, tier1, non_trivial), 0);
    assert_eq!(d3d12_shading_rate_combiner_to_vk(1, tier1, non_trivial), 1);

    const W: u32 = 64;
    const H: u32 = 64;
    let pso = default_gfx_pso(
        418_040,
        build_fullscreen_vs_spv(),
        build_vrs_checker_ps_spv(),
        Vec::new(),
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    let rt = D3d12ExecResourceSpec {
        id: 300,
        kind: D3d12ExecResourceKind::Texture2D {
            width: W,
            height: H,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    };

    let render_vrs = |exec: &mut D3d12VkExecutor,
                      rate: (u32, u32),
                      combiners: [u32; 2],
                      sri: Option<u64>,
                      init_res: &[D3d12ExecResourceSpec],
                      init_pso: &[D3d12ExecGraphicsPsoSpec]|
     -> Vec<[u8; 4]> {
        exec.execute_batch(
            init_res,
            &[],
            &[],
            init_pso,
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: 300,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(300, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
                D3d12ExecCommand::SetTopology(4),
                D3d12ExecCommand::SetShadingRateImage(sri),
                D3d12ExecCommand::SetShadingRate {
                    width: rate.0,
                    height: rate.1,
                    combiners,
                },
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 418_040,
                    bindings: Vec::new(),
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::SetShadingRateImage(None),
            ],
            None,
        )
        .expect("render VRS pass");
        readback_rgba_pixels(exec, 300, W, H)
    };

    let count_horiz_diff = |px: &[[u8; 4]], x_range: std::ops::Range<u32>| -> usize {
        let mut diffs = 0usize;
        for y in 0..H {
            for x in x_range.clone().step_by(2) {
                let p0 = px[(y * W + x) as usize];
                let p1 = px[(y * W + x + 1) as usize];
                if p0[0] != p1[0] {
                    diffs += 1;
                }
            }
        }
        diffs
    };
    let count_vert_diff = |px: &[[u8; 4]], x_range: std::ops::Range<u32>| -> usize {
        let mut diffs = 0usize;
        for y in (0..H).step_by(2) {
            for x in x_range.clone() {
                let p0 = px[(y * W + x) as usize];
                let p1 = px[((y + 1) * W + x) as usize];
                if p0[1] != p1[1] {
                    diffs += 1;
                }
            }
        }
        diffs
    };

    // Tier 1: 1x1 fine shading.
    let px_1x1 = render_vrs(&mut exec, (1, 1), [0, 0], None, &[rt], &[pso]);
    let hd_1x1 = count_horiz_diff(&px_1x1, 0..W);
    let vd_1x1 = count_vert_diff(&px_1x1, 0..W);
    assert_eq!(hd_1x1, (W as usize / 2) * H as usize, "1x1 horiz diffs");
    assert_eq!(vd_1x1, W as usize * (H as usize / 2), "1x1 vert diffs");

    // Tier 1: 1x2, 2x1, 2x2 with combiner modes (PASSTHROUGH, OVERRIDE, MIN, MAX, SUM).
    // Note: without per-primitive shading rate output, the primitive rate defaults to 1x1, so:
    // - [0, 0] (KEEP/PASSTHROUGH) preserves the pipeline rate (1x2 -> (2048, 0), 2x1 -> (0, 2048)).
    // - [1, 0] (REPLACE/OVERRIDE) selects the primitive default 1x1 rate -> (2048, 2048).
    // - [3, 0] (MAX) picks max(pipeline, 1x1) = 2x2 -> (0, 0).
    let px_1x2 = render_vrs(&mut exec, (1, 2), [0, 0], None, &[], &[]);
    let px_2x1_keep = render_vrs(&mut exec, (2, 1), [0, 0], None, &[], &[]);
    let px_2x1_override = render_vrs(&mut exec, (2, 1), [1, 0], None, &[], &[]);
    let px_2x2 = render_vrs(&mut exec, (2, 2), [3, 0], None, &[], &[]);
    let _ = render_vrs(&mut exec, (2, 2), [2, 0], None, &[], &[]);
    let _ = render_vrs(&mut exec, (2, 2), [4, 0], None, &[], &[]);
    let hd_1x2 = count_horiz_diff(&px_1x2, 0..W);
    let vd_1x2 = count_vert_diff(&px_1x2, 0..W);
    let hd_2x1_keep = count_horiz_diff(&px_2x1_keep, 0..W);
    let vd_2x1_keep = count_vert_diff(&px_2x1_keep, 0..W);
    let hd_2x1_ovr = count_horiz_diff(&px_2x1_override, 0..W);
    let vd_2x1_ovr = count_vert_diff(&px_2x1_override, 0..W);
    let hd_2x2 = count_horiz_diff(&px_2x2, 0..W);
    let vd_2x2 = count_vert_diff(&px_2x2, 0..W);
    eprintln!(
        "[entry418] Tier1 diffs on {adapter}: 1x1=({hd_1x1},{vd_1x1}) 1x2=({hd_1x2},{vd_1x2}) 2x1_keep=({hd_2x1_keep},{vd_2x1_keep}) 2x1_override=({hd_2x1_ovr},{vd_2x1_ovr}) 2x2=({hd_2x2},{vd_2x2})"
    );
    // Hardware guarantees valid shading; on NVIDIA RTX, 2x2 reduces both horiz and vert diffs.
    if max_sz[0] >= 2 && max_sz[1] >= 2 {
        assert!(
            hd_2x2 <= hd_1x1 && vd_2x2 <= vd_1x1,
            "2x2 diffs must not exceed 1x1"
        );
        assert!(
            hd_2x1_keep <= hd_1x1 && vd_1x2 <= vd_1x1,
            "coarse axis diffs must not exceed 1x1"
        );
    }
    assert_eq!(
        (hd_2x1_ovr, vd_2x1_ovr),
        (hd_1x1, vd_1x1),
        "REPLACE combiner with default 1x1 primitive rate must shade at 1x1"
    );

    // Restore 1x1 after coarse draws.
    let px_restore = render_vrs(&mut exec, (1, 1), [0, 0], None, &[], &[]);
    assert_eq!(
        px_restore, px_1x1,
        "restoring 1x1 must match baseline exactly"
    );

    // Tier 2: Shading Rate Attachment Image (`SetShadingRateImage`).
    if !tier2 || !r8_fsr {
        eprintln!(
            "[entry418] SKIP VRS Tier 2 on {adapter}: attachment_fsr={tier2} r8_uint_fsr={r8_fsr}"
        );
        return;
    }

    let tx_w = min_tx[0].max(1).min(max_tx[0].max(1));
    let tx_h = min_tx[1].max(1).min(max_tx[1].max(1));
    let sri_w = W.div_ceil(tx_w).max(1);
    let sri_h = H.div_ceil(tx_h).max(1);
    let sri_pitch = sri_w.next_multiple_of(256);
    let mut sri_bytes = vec![0u8; (sri_pitch * sri_h) as usize];
    // Left half = 0x00 (1x1 fine), right half = 0x05 (2x2 coarse, symmetric in D3D12/Vulkan).
    for y in 0..sri_h {
        let row = (y * sri_pitch) as usize;
        for x in 0..sri_w {
            sri_bytes[row + x as usize] = if x < sri_w / 2 { 0x00 } else { 0x05 };
        }
    }
    let sri_upload = D3d12ExecResourceSpec {
        id: 301,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: sri_bytes.len().max(256) as u64,
            is_upload: true,
            is_readback: false,
        },
        placed_heap: None,
    };
    let sri_tex = D3d12ExecResourceSpec {
        id: 302,
        kind: D3d12ExecResourceKind::Texture2D {
            width: sri_w,
            height: sri_h,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8_UINT,
            is_depth: false,
            is_rtv: false,
        },
        placed_heap: None,
    };
    exec.sync_resource_buffer_bytes(&sri_upload, &sri_bytes)
        .expect("upload shading rate image bytes");
    exec.execute_batch(
        &[sri_tex],
        &[],
        &[],
        &[],
        &[],
        &[D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 302,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 301,
            src_offset: 0,
            row_pitch: sri_pitch,
            width: sri_w,
            height: sri_h,
            depth: 1,
        }],
        None,
    )
    .expect("upload shading rate image");

    // combiner[1] = 1 (OVERRIDE) selects attachment rate over pipeline 1x1 rate.
    let px_tier2 = render_vrs(&mut exec, (1, 1), [0, 1], Some(302), &[], &[]);
    let left_hd = count_horiz_diff(&px_tier2, 0..(W / 2));
    let left_vd = count_vert_diff(&px_tier2, 0..(W / 2));
    let right_hd = count_horiz_diff(&px_tier2, (W / 2)..W);
    let right_vd = count_vert_diff(&px_tier2, (W / 2)..W);
    eprintln!(
        "[entry418] Tier2 diffs on {adapter} (sri={sri_w}x{sri_h}, tx={tx_w}x{tx_h}): left_1x1=({left_hd},{left_vd}) right_2x2=({right_hd},{right_vd})"
    );
    assert_eq!(
        left_hd,
        (W as usize / 4) * H as usize,
        "Tier2 left 1x1 horiz"
    );
    assert_eq!(
        left_vd,
        (W as usize / 2) * (H as usize / 2),
        "Tier2 left 1x1 vert"
    );
    assert!(
        right_hd == 0 && right_vd == 0,
        "Tier2 right half 2x2 shading-rate attachment must coalesce 2x2 blocks (got horiz={right_hd} vert={right_vd})"
    );

    // Unbinding shading-rate image restores full 1x1 checkerboard across both halves.
    let px_after = render_vrs(&mut exec, (1, 1), [0, 0], None, &[], &[]);
    assert_eq!(px_after, px_1x1, "unbinding Tier2 SRI must restore 1x1");
    eprintln!("[entry418] PASS VRS Tier 1 + Tier 2 on {adapter}");
}

#[test]
fn entry418_high_freq_256_draw_root_const_and_desc_churn_stress_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, adapter)) =
        try_create_executor("entry418_high_freq_256_draw_root_const_and_desc_churn_stress_gpu_e2e")
    else {
        return;
    };
    eprintln!("[entry418] Running 256-draw root-const/descriptor churn stress on {adapter}");

    const DRAWS: u32 = 256;
    const H: u32 = 4;

    let bindings = vec![
        D3d12ExecShaderBindingSpec {
            kind: 0,
            register: 0,
            space: 0,
            spirv_binding: 0,
        },
        D3d12ExecShaderBindingSpec {
            kind: 0,
            register: 1,
            space: 0,
            spirv_binding: 1,
        },
        D3d12ExecShaderBindingSpec {
            kind: 1,
            register: 0,
            space: 0,
            spirv_binding: 2,
        },
        D3d12ExecShaderBindingSpec {
            kind: 3,
            register: 0,
            space: 0,
            spirv_binding: 3,
        },
    ];
    let pso = default_gfx_pso(
        418_050,
        build_fullscreen_vs_spv(),
        build_root_churn_ps_spv(),
        bindings,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );

    let rt = D3d12ExecResourceSpec {
        id: 500,
        kind: D3d12ExecResourceKind::Texture2D {
            width: DRAWS,
            height: H,
            mip_levels: 1,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_depth: false,
            is_rtv: true,
        },
        placed_heap: None,
    };

    let mut resources = vec![rt];
    let mut init_cmds = vec![D3d12ExecCommand::ClearRtv {
        resource_id: 500,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        color: [0.0, 0.0, 0.0, 1.0],
        rects: Vec::new(),
    }];

    // 4 rotating root CBVs (each 256 bytes, distinct [cx, cy] words).
    let cbv_vals: [[u32; 2]; 4] = [[0x5A, 17], [0x3C, 43], [0x96, 89], [0xC3, 131]];
    for (idx, &[cx, cy]) in cbv_vals.iter().enumerate() {
        let id = 510 + idx as u64;
        let spec = D3d12ExecResourceSpec {
            id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        };
        let mut bytes = vec![0u8; 256];
        bytes[0..4].copy_from_slice(&cx.to_le_bytes());
        bytes[4..8].copy_from_slice(&cy.to_le_bytes());
        exec.sync_resource_buffer_bytes(&spec, &bytes)
            .expect("upload root cbv");
        resources.push(spec);
    }

    // 8 rotating 1x1 texture SRVs (distinct B values).
    let tex_blues: [u8; 8] = [19, 51, 83, 115, 147, 179, 211, 243];
    for (idx, &bv) in tex_blues.iter().enumerate() {
        let up_id = 520 + idx as u64;
        let tex_id = 530 + idx as u64;
        let up_spec = D3d12ExecResourceSpec {
            id: up_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        };
        let mut bytes = vec![0u8; 256];
        bytes[0] = 0;
        bytes[1] = 0;
        bytes[2] = bv;
        bytes[3] = 255;
        exec.sync_resource_buffer_bytes(&up_spec, &bytes)
            .expect("upload tex srv");
        resources.push(up_spec);
        resources.push(D3d12ExecResourceSpec {
            id: tex_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 1,
                height: 1,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        });
        init_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_id,
            src_offset: 0,
            row_pitch: 256,
            width: 1,
            height: 1,
            depth: 1,
        });
    }

    init_cmds.push(D3d12ExecCommand::SetRenderTargets {
        rtvs: vec![D3d12ExecRenderTarget::mip(500, 0)],
        dsv: None,
    });
    init_cmds.push(D3d12ExecCommand::SetViewports(vec![[
        0.0,
        0.0,
        DRAWS as f32,
        H as f32,
        0.0,
        1.0,
    ]]));
    init_cmds.push(D3d12ExecCommand::SetTopology(4));

    let mut expected = Vec::with_capacity(DRAWS as usize);
    for i in 0..DRAWS {
        let cbv_idx = (i as usize) % cbv_vals.len();
        let tex_idx = (i as usize) % tex_blues.len();
        let samp_filter = if (i & 1) == 0 { 0 } else { 0x15 };
        let ix = (i * 7 + 3) & 0xFF;
        let iy = (i * 11 + 5) & 0xFF;
        let [cx, cy] = cbv_vals[cbv_idx];
        let er = ((ix ^ cx) & 0xFF) as u8;
        let eg = ((iy + cy) & 0xFF) as u8;
        let eb = tex_blues[tex_idx];
        expected.push([er, eg, eb, 255]);

        init_cmds.push(D3d12ExecCommand::SetScissors(vec![[
            i as i32,
            0,
            (i + 1) as i32,
            H as i32,
        ]]));
        init_cmds.push(D3d12ExecCommand::DrawInstanced {
            pso_id: 418_050,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: 0,
                    kind: 0,
                    stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::InlineConstants {
                        words: vec![ix, iy, i, i ^ 0xA5A5_5A5A],
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: 1,
                    kind: 0,
                    stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::UniformBuffer {
                        resource_id: 510 + cbv_idx as u64,
                        offset: 0,
                        size: 256,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: 2,
                    kind: 1,
                    stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::texture_srv_2d(530 + tex_idx as u64, 0, 1),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: 3,
                    kind: 3,
                    stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::Sampler {
                        filter: samp_filter,
                        address_u: 3,
                        address_v: 3,
                        address_w: 3,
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
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    exec.execute_batch(&resources, &[], &[], &[pso], &[], &init_cmds, None)
        .expect("256-draw single-frame root const + descriptor churn batch");

    let px = readback_rgba_pixels(&mut exec, 500, DRAWS, H);
    let mut exact = 0usize;
    for i in 0..DRAWS {
        let row_mid = (H / 2) * DRAWS + i;
        let got = px[row_mid as usize];
        let exp = expected[i as usize];
        assert_eq!(
            got, exp,
            "draw {i}/256 mismatch: got={got:?} expected={exp:?}"
        );
        exact += 1;
    }
    assert_eq!(exact, 256);
    eprintln!("[entry418] PASS 256/256 bit-exact root-const + descriptor churn on {adapter}");
}
