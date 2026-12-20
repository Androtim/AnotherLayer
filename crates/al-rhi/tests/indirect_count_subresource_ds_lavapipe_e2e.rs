//! Live Mesa Lavapipe E2E verification for three D3D12 -> Vulkan 1.4 execution paths:
//! 1. GPU-driven multi-draw indirect with count buffer (`ExecuteIndirect` ->
//!    `vkCmdDrawIndirectCount` and `vkCmdDrawIndexedIndirectCount`): a compute shader writes
//!    `count = 2` (out of `max_command_count = 4`) into a count buffer pre-seeded with `4`,
//!    and both non-indexed and indexed indirect draws execute with padded 32-byte stride and
//!    non-zero `count_buffer_offset`, relying on automatic `COMPUTE_SHADER -> DRAW_INDIRECT`
//!    (`VK_ACCESS_INDIRECT_COMMAND_READ_BIT`) barriers (plus explicit `ResourceBarrier` path).
//! 2. Subresource mip-level and array-slice `CopyTextureRegion` (`Buffer -> Image`,
//!    cross-image `Image -> Image` full and region, and same-image non-overlapping subresource
//!    copy) with D3D12 256-byte row-pitch alignment and exact per-pixel readback verification.
//! 3. `ClearDsv` depth/stencil plane isolation for both `D24_UNORM_S8_UINT` and
//!    `D32_FLOAT_S8X24_UINT`, verifying stencil-only clear preserves depth, depth-only clear
//!    preserves stencil, sequential pending depth-only + stencil-only clears merge properly,
//!    and sub-rect stencil-only clear leaves depth and outside-rect stencil intact.
//!
//! Every test skips cleanly when no Vulkan ICD is present so headless CI stays green.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_4: u32 = 0x0001_0400;

const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_F_ADD: u16 = 129;
const OP_F_MUL: u16 = 133;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;

const EXEC_VERTEX: u32 = 0;
const EXEC_FRAGMENT: u32 = 4;
const EXEC_GL_COMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_STORAGE_BUFFER: u32 = 12;

const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;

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

    fn emit_str(&mut self, opcode: u16, prefix: &[u32], text: &str, suffix: &[u32]) {
        let bytes = text.as_bytes();
        let str_words = (bytes.len() + 4) / 4;
        let wc = (1 + prefix.len() + str_words + suffix.len()) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(prefix);
        for chunk in 0..str_words {
            let mut w = 0u32;
            for b in 0..4 {
                let idx = chunk * 4 + b;
                if idx < bytes.len() {
                    w |= u32::from(bytes[idx]) << (b * 8);
                }
            }
            self.words.push(w);
        }
        self.words.extend_from_slice(suffix);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Compute shader writing `write_val` into `out_buf.data[word_index]`.
/// Binding `(set=0, binding=0)` is a `StorageBuffer` containing `uint data[]`.
fn build_write_count_cs_spv(word_index: u32, write_val: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_u32 = b.id();
    let t_rta = b.id();
    let t_struct = b.id();
    let t_ptr_ssbo_struct = b.id();
    let t_ptr_ssbo_u32 = b.id();
    let v_buf = b.id();
    let c_i0 = b.id();
    let c_idx = b.id();
    let c_val = b.id();
    let fn_main = b.id();
    let lbl = b.id();
    let p_dst = b.id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_str(
        OP_ENTRY_POINT,
        &[EXEC_GL_COMPUTE, fn_main],
        "main",
        &[v_buf],
    );
    b.emit(OP_EXECUTION_MODE, &[fn_main, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);

    b.emit(OP_DECORATE, &[t_rta, DEC_ARRAY_STRIDE, 4]);
    b.emit(OP_MEMBER_DECORATE, &[t_struct, 0, DEC_OFFSET, 0]);
    b.emit(OP_DECORATE, &[t_struct, DEC_BLOCK]);
    b.emit(OP_DECORATE, &[v_buf, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[v_buf, DEC_BINDING, 0]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[t_rta, t_u32]);
    b.emit(OP_TYPE_STRUCT, &[t_struct, t_rta]);
    b.emit(
        OP_TYPE_POINTER,
        &[t_ptr_ssbo_struct, SC_STORAGE_BUFFER, t_struct],
    );
    b.emit(OP_TYPE_POINTER, &[t_ptr_ssbo_u32, SC_STORAGE_BUFFER, t_u32]);

    b.emit(OP_CONSTANT, &[t_i32, c_i0, 0]);
    b.emit(OP_CONSTANT, &[t_u32, c_idx, word_index]);
    b.emit(OP_CONSTANT, &[t_u32, c_val, write_val]);

    b.emit(OP_VARIABLE, &[t_ptr_ssbo_struct, v_buf, SC_STORAGE_BUFFER]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    b.emit(
        OP_ACCESS_CHAIN,
        &[t_ptr_ssbo_u32, p_dst, v_buf, c_i0, c_idx],
    );
    b.emit(OP_STORE, &[p_dst, c_val]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Vertex shader drawing one quad (6 vertices) in horizontal slot `gl_InstanceIndex` (0..3)
/// of a 4-slot viewport, and passing a distinct per-slot RGBA color to `location = 0`:
/// slot 0 = red, slot 1 = green, slot 2 = blue, slot 3 = yellow.
fn build_slot_quad_vs_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_u32 = b.id();
    let t_f32 = b.id();
    let t_vec2 = b.id();
    let t_vec4 = b.id();
    let t_arr6_vec2 = b.id();
    let t_arr4_vec4 = b.id();
    let t_ptr_in_i32 = b.id();
    let t_ptr_out_vec4 = b.id();
    let t_ptr_fn_arr6 = b.id();
    let t_ptr_fn_vec2 = b.id();
    let t_ptr_fn_arr4 = b.id();
    let t_ptr_fn_vec4 = b.id();

    let v_vi = b.id();
    let v_ii = b.id();
    let v_pos = b.id();
    let v_col = b.id();
    let v_quad = b.id();
    let v_colors = b.id();

    let c_u6 = b.id();
    let c_u4 = b.id();
    let c_f0 = b.id();
    let c_f05 = b.id();
    let c_f1 = b.id();
    let c_fm1 = b.id();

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
        c_qv.push((cx, cy, cv, x, y));
    }
    let c_quad_arr = b.id();

    let slot_colors = [
        [1.0f32, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];
    let c_cols: Vec<u32> = (0..4).map(|_| b.id()).collect();
    let c_cols_arr = b.id();

    let fn_main = b.id();
    let lbl = b.id();
    let ld_vi = b.id();
    let ld_ii = b.id();
    let ii_f = b.id();
    let x_shift = b.id();
    let x_base = b.id();
    let p_qv = b.id();
    let qv = b.id();
    let qx = b.id();
    let qy = b.id();
    let px = b.id();
    let pos_out = b.id();
    let p_col = b.id();
    let col_out = b.id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_str(
        OP_ENTRY_POINT,
        &[EXEC_VERTEX, fn_main],
        "main",
        &[v_vi, v_ii, v_pos, v_col],
    );

    b.emit(OP_DECORATE, &[v_vi, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
    b.emit(OP_DECORATE, &[v_ii, DEC_BUILTIN, BUILTIN_INSTANCE_INDEX]);
    b.emit(OP_DECORATE, &[v_pos, DEC_BUILTIN, BUILTIN_POSITION]);
    b.emit(OP_DECORATE, &[v_col, DEC_LOCATION, 0]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[t_vec2, t_f32, 2]);
    b.emit(OP_TYPE_VECTOR, &[t_vec4, t_f32, 4]);
    b.emit(OP_CONSTANT, &[t_u32, c_u6, 6]);
    b.emit(OP_CONSTANT, &[t_u32, c_u4, 4]);
    b.emit(OP_TYPE_ARRAY, &[t_arr6_vec2, t_vec2, c_u6]);
    b.emit(OP_TYPE_ARRAY, &[t_arr4_vec4, t_vec4, c_u4]);

    b.emit(OP_TYPE_POINTER, &[t_ptr_in_i32, SC_INPUT, t_i32]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_out_vec4, SC_OUTPUT, t_vec4]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_fn_arr6, 7, t_arr6_vec2]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_fn_vec2, 7, t_vec2]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_fn_arr4, 7, t_arr4_vec4]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_fn_vec4, 7, t_vec4]);

    b.emit(OP_CONSTANT, &[t_f32, c_f0, 0.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_f05, 0.5f32.to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_f1, 1.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_fm1, (-1.0f32).to_bits()]);

    let mut qv_ids = Vec::new();
    for &(cx, cy, cv, x, y) in &c_qv {
        b.emit(OP_CONSTANT, &[t_f32, cx, x.to_bits()]);
        b.emit(OP_CONSTANT, &[t_f32, cy, y.to_bits()]);
        b.emit(OP_CONSTANT_COMPOSITE, &[t_vec2, cv, cx, cy]);
        qv_ids.push(cv);
    }
    let mut quad_ops = vec![t_arr6_vec2, c_quad_arr];
    quad_ops.extend_from_slice(&qv_ids);
    b.emit(OP_CONSTANT_COMPOSITE, &quad_ops);

    for (i, &[r, g, bl, a]) in slot_colors.iter().enumerate() {
        let cr = b.id();
        let cg = b.id();
        let cb = b.id();
        let ca = b.id();
        b.emit(OP_CONSTANT, &[t_f32, cr, r.to_bits()]);
        b.emit(OP_CONSTANT, &[t_f32, cg, g.to_bits()]);
        b.emit(OP_CONSTANT, &[t_f32, cb, bl.to_bits()]);
        b.emit(OP_CONSTANT, &[t_f32, ca, a.to_bits()]);
        b.emit(OP_CONSTANT_COMPOSITE, &[t_vec4, c_cols[i], cr, cg, cb, ca]);
    }
    let mut col_ops = vec![t_arr4_vec4, c_cols_arr];
    col_ops.extend_from_slice(&c_cols);
    b.emit(OP_CONSTANT_COMPOSITE, &col_ops);

    b.emit(OP_VARIABLE, &[t_ptr_in_i32, v_vi, SC_INPUT]);
    b.emit(OP_VARIABLE, &[t_ptr_in_i32, v_ii, SC_INPUT]);
    b.emit(OP_VARIABLE, &[t_ptr_out_vec4, v_pos, SC_OUTPUT]);
    b.emit(OP_VARIABLE, &[t_ptr_out_vec4, v_col, SC_OUTPUT]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_VARIABLE, &[t_ptr_fn_arr6, v_quad, 7, c_quad_arr]);
    b.emit(OP_VARIABLE, &[t_ptr_fn_arr4, v_colors, 7, c_cols_arr]);
    b.emit(OP_LOAD, &[t_i32, ld_vi, v_vi]);
    b.emit(OP_LOAD, &[t_i32, ld_ii, v_ii]);
    b.emit(OP_CONVERT_S_TO_F, &[t_f32, ii_f, ld_ii]);
    b.emit(OP_F_MUL, &[t_f32, x_shift, ii_f, c_f05]);
    b.emit(OP_F_ADD, &[t_f32, x_base, c_fm1, x_shift]);
    b.emit(OP_ACCESS_CHAIN, &[t_ptr_fn_vec2, p_qv, v_quad, ld_vi]);
    b.emit(OP_LOAD, &[t_vec2, qv, p_qv]);
    b.emit(81, &[t_f32, qx, qv, 0]); // OpCompositeExtract x
    b.emit(81, &[t_f32, qy, qv, 1]); // OpCompositeExtract y
    b.emit(OP_F_ADD, &[t_f32, px, x_base, qx]);
    b.emit(
        OP_COMPOSITE_CONSTRUCT,
        &[t_vec4, pos_out, px, qy, c_f0, c_f1],
    );
    b.emit(OP_STORE, &[v_pos, pos_out]);
    b.emit(OP_ACCESS_CHAIN, &[t_ptr_fn_vec4, p_col, v_colors, ld_ii]);
    b.emit(OP_LOAD, &[t_vec4, col_out, p_col]);
    b.emit(OP_STORE, &[v_col, col_out]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Passthrough fragment shader reading `location = 0` vec4 and writing `location = 0` vec4.
fn build_passthrough_fs_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_ptr_in = b.id();
    let t_ptr_out = b.id();
    let v_in = b.id();
    let v_out = b.id();
    let fn_main = b.id();
    let lbl = b.id();
    let val = b.id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_str(
        OP_ENTRY_POINT,
        &[EXEC_FRAGMENT, fn_main],
        "main",
        &[v_in, v_out],
    );
    b.emit(OP_EXECUTION_MODE, &[fn_main, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.emit(OP_DECORATE, &[v_in, DEC_LOCATION, 0]);
    b.emit(OP_DECORATE, &[v_out, DEC_LOCATION, 0]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[t_vec4, t_f32, 4]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_in, SC_INPUT, t_vec4]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_out, SC_OUTPUT, t_vec4]);
    b.emit(OP_VARIABLE, &[t_ptr_in, v_in, SC_INPUT]);
    b.emit(OP_VARIABLE, &[t_ptr_out, v_out, SC_OUTPUT]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_LOAD, &[t_vec4, val, v_in]);
    b.emit(OP_STORE, &[v_out, val]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Fullscreen triangle vertex shader at a constant NDC depth `z`.
fn build_fullscreen_vs_at_z_spv(z: f32) -> Vec<u32> {
    let verts = [
        [-1.0f32, -1.0, z, 1.0],
        [3.0, -1.0, z, 1.0],
        [-1.0, 3.0, z, 1.0],
    ];
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_u32 = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_arr3 = b.id();
    let t_ptr_in_i32 = b.id();
    let t_ptr_out_vec4 = b.id();
    let t_ptr_fn_arr3 = b.id();
    let t_ptr_fn_vec4 = b.id();
    let v_vi = b.id();
    let v_pos = b.id();
    let v_arr = b.id();
    let c_u3 = b.id();
    let mut cv_ids = [0u32; 3];
    let c_arr = b.id();
    let fn_main = b.id();
    let lbl = b.id();
    let idx = b.id();
    let ptr = b.id();
    let pos = b.id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_str(
        OP_ENTRY_POINT,
        &[EXEC_VERTEX, fn_main],
        "main",
        &[v_vi, v_pos],
    );
    b.emit(OP_DECORATE, &[v_vi, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
    b.emit(OP_DECORATE, &[v_pos, DEC_BUILTIN, BUILTIN_POSITION]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[t_vec4, t_f32, 4]);
    b.emit(OP_CONSTANT, &[t_u32, c_u3, 3]);
    b.emit(OP_TYPE_ARRAY, &[t_arr3, t_vec4, c_u3]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_in_i32, SC_INPUT, t_i32]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_out_vec4, SC_OUTPUT, t_vec4]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_fn_arr3, 7, t_arr3]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_fn_vec4, 7, t_vec4]);

    for (i, v) in verts.iter().enumerate() {
        let mut comps = [0u32; 4];
        for (c, &val) in v.iter().enumerate() {
            comps[c] = b.id();
            b.emit(OP_CONSTANT, &[t_f32, comps[c], val.to_bits()]);
        }
        cv_ids[i] = b.id();
        b.emit(
            OP_CONSTANT_COMPOSITE,
            &[t_vec4, cv_ids[i], comps[0], comps[1], comps[2], comps[3]],
        );
    }
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[t_arr3, c_arr, cv_ids[0], cv_ids[1], cv_ids[2]],
    );

    b.emit(OP_VARIABLE, &[t_ptr_in_i32, v_vi, SC_INPUT]);
    b.emit(OP_VARIABLE, &[t_ptr_out_vec4, v_pos, SC_OUTPUT]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_VARIABLE, &[t_ptr_fn_arr3, v_arr, 7, c_arr]);
    b.emit(OP_LOAD, &[t_i32, idx, v_vi]);
    b.emit(OP_ACCESS_CHAIN, &[t_ptr_fn_vec4, ptr, v_arr, idx]);
    b.emit(OP_LOAD, &[t_vec4, pos, ptr]);
    b.emit(OP_STORE, &[v_pos, pos]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Solid constant color fragment shader outputting `vec4(r, g, b, a)`.
fn build_solid_fs_spv(rgba: [f32; 4]) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_ptr_out = b.id();
    let v_out = b.id();
    let c_r = b.id();
    let c_g = b.id();
    let c_b = b.id();
    let c_a = b.id();
    let c_rgba = b.id();
    let fn_main = b.id();
    let lbl = b.id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_str(OP_ENTRY_POINT, &[EXEC_FRAGMENT, fn_main], "main", &[v_out]);
    b.emit(OP_EXECUTION_MODE, &[fn_main, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.emit(OP_DECORATE, &[v_out, DEC_LOCATION, 0]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[t_vec4, t_f32, 4]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_out, SC_OUTPUT, t_vec4]);
    b.emit(OP_VARIABLE, &[t_ptr_out, v_out, SC_OUTPUT]);
    b.emit(OP_CONSTANT, &[t_f32, c_r, rgba[0].to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_g, rgba[1].to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_b, rgba[2].to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_a, rgba[3].to_bits()]);
    b.emit(OP_CONSTANT_COMPOSITE, &[t_vec4, c_rgba, c_r, c_g, c_b, c_a]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_STORE, &[v_out, c_rgba]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

fn make_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    dsv_format: u32,
    depth_enable: bool,
    stencil_enable: bool,
    stencil_func: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let stencil_op = D3d12ExecStencilOpDesc {
        fail_op: 1,       // KEEP
        depth_fail_op: 1, // KEEP
        pass_op: 1,       // KEEP
        func: stencil_func,
    };
    D3d12ExecGraphicsPsoSpec {
        id,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_spirv),
        bindings: Vec::new(),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: 3, // Solid
        cull_mode: 1, // None
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable,
        depth_write: false,
        depth_func: 2, // LESS
        depth_bounds_test_enable: false,
        stencil_enable,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0x00,
        front_stencil: stencil_op,
        back_stencil: stencil_op,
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
        rtv_formats: [28; 8], // DXGI_FORMAT_R8G8B8A8_UNORM
        dsv_format,
    }
}

fn read_rgba8(bytes: &[u8], row_pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * row_pitch + x * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

fn find_rb(buffers: &[(u64, Vec<u8>)], id: u64) -> &[u8] {
    buffers
        .iter()
        .find(|(bid, _)| *bid == id)
        .map(|(_, data)| data.as_slice())
        .unwrap_or_else(|| panic!("missing readback buffer {id}"))
}

#[test]
fn gpu_driven_draw_indirect_count_executes_exact_count_on_lavapipe() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[entry298_indirect_count] SKIP: no Vulkan ICD available");
        return;
    };
    if !dev.supports_draw_indirect_count() {
        eprintln!(
            "[entry298_indirect_count] SKIP: drawIndirectCount unavailable on {}",
            dev.adapter_info().device_name
        );
        return;
    }
    let dev_name = dev.adapter_info().device_name.clone();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const W: u32 = 16;
    const H: u32 = 4;
    const PITCH: u32 = 256;

    const ID_RT: u64 = 298_101;
    const ID_ARG_NON_IDX: u64 = 298_102;
    const ID_ARG_IDX: u64 = 298_103;
    const ID_IDX_BUF: u64 = 298_104;
    const ID_COUNT_BUF: u64 = 298_105;
    const ID_RB_NON_IDX: u64 = 298_106;
    const ID_RB_IDX: u64 = 298_107;
    const PSO_CS_WRITE_CNT_A: u64 = 298_201;
    const PSO_CS_WRITE_CNT_B: u64 = 298_202;
    const PSO_GFX_SLOTS: u64 = 298_203;

    // 4 non-indexed indirect commands with padded stride = 32 bytes (VkDrawIndirectCommand is 16B).
    let mut arg_non_idx = vec![0u8; 4 * 32];
    for i in 0..4u32 {
        let base = (i * 32) as usize;
        arg_non_idx[base..base + 4].copy_from_slice(&6u32.to_le_bytes()); // vertexCount
        arg_non_idx[base + 4..base + 8].copy_from_slice(&1u32.to_le_bytes()); // instanceCount
        arg_non_idx[base + 8..base + 12].copy_from_slice(&0u32.to_le_bytes()); // firstVertex
        arg_non_idx[base + 12..base + 16].copy_from_slice(&i.to_le_bytes()); // firstInstance
    }

    // 4 indexed indirect commands with padded stride = 32 bytes (VkDrawIndexedIndirectCommand is 20B).
    let mut arg_idx = vec![0u8; 4 * 32];
    for i in 0..4u32 {
        let base = (i * 32) as usize;
        arg_idx[base..base + 4].copy_from_slice(&6u32.to_le_bytes()); // indexCount
        arg_idx[base + 4..base + 8].copy_from_slice(&1u32.to_le_bytes()); // instanceCount
        arg_idx[base + 8..base + 12].copy_from_slice(&0u32.to_le_bytes()); // firstIndex
        arg_idx[base + 12..base + 16].copy_from_slice(&0i32.to_le_bytes()); // vertexOffset
        arg_idx[base + 16..base + 20].copy_from_slice(&i.to_le_bytes()); // firstInstance
    }

    let indices: [u32; 6] = [0, 1, 2, 3, 4, 5];
    let mut idx_bytes = Vec::with_capacity(24);
    for idx in indices {
        idx_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    // Pre-seed every word in count buffer to 4 so that if compute shader or barrier fails,
    // all 4 slots would render instead of only 2.
    let mut count_init = Vec::with_capacity(64);
    for _ in 0..16u32 {
        count_init.extend_from_slice(&4u32.to_le_bytes());
    }

    let resources = [
        D3d12ExecResourceSpec {
            id: ID_RT,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_ARG_NON_IDX,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: arg_non_idx.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_ARG_IDX,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: arg_idx.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_IDX_BUF,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: idx_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_COUNT_BUF,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: count_init.len() as u64,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_NON_IDX,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_IDX,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let cs_pso_a = D3d12ExecComputePsoSpec {
        id: PSO_CS_WRITE_CNT_A,
        cs_spirv: build_write_count_cs_spv(4, 2), // word 4 = byte offset 16
        bindings: vec![D3d12ExecShaderBindingSpec {
            kind: 4, // StructUAV
            register: 0,
            space: 0,
            spirv_binding: 0,
        }],
    };
    let cs_pso_b = D3d12ExecComputePsoSpec {
        id: PSO_CS_WRITE_CNT_B,
        cs_spirv: build_write_count_cs_spv(8, 2), // word 8 = byte offset 32
        bindings: vec![D3d12ExecShaderBindingSpec {
            kind: 4, // StructUAV
            register: 0,
            space: 0,
            spirv_binding: 0,
        }],
    };
    let gfx_pso = make_gfx_pso(
        PSO_GFX_SLOTS,
        build_slot_quad_vs_spv(),
        build_passthrough_fs_spv(),
        0,
        false,
        false,
        8,
    );

    let count_bindings = vec![D3d12ExecBoundSlot {
        spirv_binding: 0,
        kind: 4,
        stages: 0x0000_0020, // VK_SHADER_STAGE_COMPUTE_BIT
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id: ID_COUNT_BUF,
            offset: 0,
            size: count_init.len() as u64,
        },
    }];

    let cmds = vec![
        // Pass 1: Non-indexed DrawIndirect with automatic COMPUTE -> DRAW_INDIRECT barrier.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_WRITE_CNT_A,
            bindings: count_bindings.clone(),
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawIndirect {
            pso_id: PSO_GFX_SLOTS,
            bindings: Vec::new(),
            arg_buf_id: ID_ARG_NON_IDX,
            arg_offset: 0,
            count_buf_id: Some(ID_COUNT_BUF),
            count_offset: 16,
            max_count: 4,
            stride: 32,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_NON_IDX,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Pass 2: Indexed DrawIndexedIndirect with explicit UAV -> INDIRECT_ARGUMENT barrier.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_WRITE_CNT_B,
            bindings: count_bindings,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: ID_COUNT_BUF,
            before: 0x0000_0008, // D3D12_RESOURCE_STATE_UNORDERED_ACCESS
            after: 0x0000_0200,  // D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        },
        D3d12ExecCommand::SetIndexBuffer(Some((ID_IDX_BUF, 0, 42))), // R32_UINT
        D3d12ExecCommand::DrawIndexedIndirect {
            pso_id: PSO_GFX_SLOTS,
            bindings: Vec::new(),
            arg_buf_id: ID_ARG_IDX,
            arg_offset: 0,
            count_buf_id: Some(ID_COUNT_BUF),
            count_offset: 32,
            max_count: 4,
            stride: 32,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_IDX,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let uploads = [
        (ID_ARG_NON_IDX, arg_non_idx.as_slice()),
        (ID_ARG_IDX, arg_idx.as_slice()),
        (ID_IDX_BUF, idx_bytes.as_slice()),
        (ID_COUNT_BUF, count_init.as_slice()),
    ];
    let readbacks = [
        (ID_RB_NON_IDX, (PITCH * H) as usize),
        (ID_RB_IDX, (PITCH * H) as usize),
    ];

    let res = exec
        .execute_batch(
            &resources,
            &uploads,
            &readbacks,
            &[gfx_pso],
            &[cs_pso_a, cs_pso_b],
            &cmds,
            None,
        )
        .expect("execute indirect count batch");

    for (label, rb_id) in [
        ("DrawIndirectCount", ID_RB_NON_IDX),
        ("DrawIndexedIndirectCount", ID_RB_IDX),
    ] {
        let rb = find_rb(&res.readback_buffers, rb_id);
        let s0 = read_rgba8(rb, PITCH as usize, 2, 2);
        let s1 = read_rgba8(rb, PITCH as usize, 6, 2);
        let s2 = read_rgba8(rb, PITCH as usize, 10, 2);
        let s3 = read_rgba8(rb, PITCH as usize, 14, 2);
        assert_eq!(s0, [255, 0, 0, 255], "{label} slot 0 must be red");
        assert_eq!(s1, [0, 255, 0, 255], "{label} slot 1 must be green");
        assert_eq!(s2, [0, 0, 0, 255], "{label} slot 2 must remain cleared");
        assert_eq!(s3, [0, 0, 0, 255], "{label} slot 3 must remain cleared");
    }

    eprintln!(
        "[entry298_indirect_count] PASS on {dev_name}: non-indexed & indexed count=2/4 exact"
    );
}

#[test]
fn subresource_mip_and_array_copy_texture_region_on_lavapipe() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[entry298_subres_copy] SKIP: no Vulkan ICD available");
        return;
    };
    let dev_name = dev.adapter_info().device_name.clone();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const W: u32 = 16;
    const H: u32 = 16;
    const PITCH: u32 = 256;
    const MIP1_W: u32 = 8;
    const MIP1_H: u32 = 8;
    const MIP2_W: u32 = 4;
    const MIP2_H: u32 = 4;

    const ID_TEX_SRC: u64 = 298_301;
    const ID_TEX_DST: u64 = 298_302;
    const ID_UP_FILL: u64 = 298_303;
    const ID_UP_MIP1_S1: u64 = 298_304;
    const ID_UP_MIP2_S0: u64 = 298_305;
    const ID_RB_DST_M1_S1: u64 = 298_311;
    const ID_RB_DST_M1_S0: u64 = 298_312;
    const ID_RB_SRC_M1_S0: u64 = 298_313;
    const ID_RB_SRC_M2_S1: u64 = 298_314;

    let bg = [10u8, 20, 30, 255];
    let mut fill_bytes = vec![0u8; (PITCH * H) as usize];
    for y in 0..H as usize {
        for x in 0..W as usize {
            let off = y * PITCH as usize + x * 4;
            fill_bytes[off..off + 4].copy_from_slice(&bg);
        }
    }

    // Non-zero src_offset = 512 inside upload buffer for mip 1 / array slice 1.
    let mut mip1_s1_bytes = vec![0u8; 512 + (PITCH * MIP1_H) as usize];
    let expected_mip1 = |x: usize, y: usize| -> [u8; 4] {
        [((x * 31) & 0xFF) as u8, ((y * 29) & 0xFF) as u8, 180, 255]
    };
    for y in 0..MIP1_H as usize {
        for x in 0..MIP1_W as usize {
            let off = 512 + y * PITCH as usize + x * 4;
            mip1_s1_bytes[off..off + 4].copy_from_slice(&expected_mip1(x, y));
        }
    }

    let cyan = [0u8, 220, 240, 255];
    let mut mip2_s0_bytes = vec![0u8; (PITCH * MIP2_H) as usize];
    for y in 0..MIP2_H as usize {
        for x in 0..MIP2_W as usize {
            let off = y * PITCH as usize + x * 4;
            mip2_s0_bytes[off..off + 4].copy_from_slice(&cyan);
        }
    }

    let resources = [
        D3d12ExecResourceSpec {
            id: ID_TEX_SRC,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3, // TEX2D
                width: W,
                height: H,
                depth_or_array_size: 2,
                mip_levels: 3,
                sample_count: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_TEX_DST,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3, // TEX2D
                width: W,
                height: H,
                depth_or_array_size: 2,
                mip_levels: 3,
                sample_count: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_UP_FILL,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: fill_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_UP_MIP1_S1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip1_s1_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_UP_MIP2_S0,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: mip2_s0_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_DST_M1_S1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * MIP1_H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_DST_M1_S0,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * MIP1_H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_SRC_M1_S0,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * MIP1_H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_SRC_M2_S1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * MIP2_H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let cmds = vec![
        // Seed mip 1 slice 0 and mip 2 slice 1 on both textures with sentinel bg.
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_SRC,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_FILL,
            src_offset: 0,
            row_pitch: PITCH,
            width: MIP1_W,
            height: MIP1_H,
            depth: 1,
        },
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_DST,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_FILL,
            src_offset: 0,
            row_pitch: PITCH,
            width: MIP1_W,
            height: MIP1_H,
            depth: 1,
        },
        // Upload unique pattern into src(mip=1, slice=1) from non-zero buffer offset 512.
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_SRC,
            dst_mip: 1,
            dst_array_slice: 1,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_MIP1_S1,
            src_offset: 512,
            row_pitch: PITCH,
            width: MIP1_W,
            height: MIP1_H,
            depth: 1,
        },
        // Upload cyan into src(mip=2, slice=0).
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: ID_TEX_SRC,
            dst_mip: 2,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: ID_UP_MIP2_S0,
            src_offset: 0,
            row_pitch: PITCH,
            width: MIP2_W,
            height: MIP2_H,
            depth: 1,
        },
        // Cross-image full subresource copy: src(m1, s1) -> dst(m1, s1).
        D3d12ExecCommand::CopyTextureToTexture {
            dst_id: ID_TEX_DST,
            src_id: ID_TEX_SRC,
            dst_mip: 1,
            dst_array_slice: 1,
            src_mip: 1,
            src_array_slice: 1,
        },
        // Cross-image region copy: src(m1, s1)[2..6, 2..6] -> dst(m1, s0)[1..5, 3..7].
        D3d12ExecCommand::CopyTextureToTextureRegion {
            dst_id: ID_TEX_DST,
            dst_mip: 1,
            dst_array_slice: 0,
            dst_offset: [1, 3, 0],
            src_id: ID_TEX_SRC,
            src_mip: 1,
            src_array_slice: 1,
            src_offset: [2, 2, 0],
            extent: [4, 4, 1],
        },
        // Same-image subresource copies (VK_IMAGE_LAYOUT_GENERAL path).
        D3d12ExecCommand::CopyTextureToTexture {
            dst_id: ID_TEX_SRC,
            src_id: ID_TEX_SRC,
            dst_mip: 1,
            dst_array_slice: 0,
            src_mip: 1,
            src_array_slice: 1,
        },
        D3d12ExecCommand::CopyTextureToTexture {
            dst_id: ID_TEX_SRC,
            src_id: ID_TEX_SRC,
            dst_mip: 2,
            dst_array_slice: 1,
            src_mip: 2,
            src_array_slice: 0,
        },
        // Readbacks with 256-byte row pitch.
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_DST_M1_S1,
            dst_offset: 0,
            row_pitch: PITCH,
            width: MIP1_W,
            height: MIP1_H,
            src_tex_id: ID_TEX_DST,
            src_mip: 1,
            src_array_slice: 1,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_DST_M1_S0,
            dst_offset: 0,
            row_pitch: PITCH,
            width: MIP1_W,
            height: MIP1_H,
            src_tex_id: ID_TEX_DST,
            src_mip: 1,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SRC_M1_S0,
            dst_offset: 0,
            row_pitch: PITCH,
            width: MIP1_W,
            height: MIP1_H,
            src_tex_id: ID_TEX_SRC,
            src_mip: 1,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SRC_M2_S1,
            dst_offset: 0,
            row_pitch: PITCH,
            width: MIP2_W,
            height: MIP2_H,
            src_tex_id: ID_TEX_SRC,
            src_mip: 2,
            src_array_slice: 1,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[
                (ID_UP_FILL, fill_bytes.as_slice()),
                (ID_UP_MIP1_S1, mip1_s1_bytes.as_slice()),
                (ID_UP_MIP2_S0, mip2_s0_bytes.as_slice()),
            ],
            &[
                (ID_RB_DST_M1_S1, (PITCH * MIP1_H) as usize),
                (ID_RB_DST_M1_S0, (PITCH * MIP1_H) as usize),
                (ID_RB_SRC_M1_S0, (PITCH * MIP1_H) as usize),
                (ID_RB_SRC_M2_S1, (PITCH * MIP2_H) as usize),
            ],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("execute subresource copy batch");

    let rb_dst_m1_s1 = find_rb(&res.readback_buffers, ID_RB_DST_M1_S1);
    let rb_dst_m1_s0 = find_rb(&res.readback_buffers, ID_RB_DST_M1_S0);
    let rb_src_m1_s0 = find_rb(&res.readback_buffers, ID_RB_SRC_M1_S0);
    let rb_src_m2_s1 = find_rb(&res.readback_buffers, ID_RB_SRC_M2_S1);

    for y in 0..MIP1_H as usize {
        for x in 0..MIP1_W as usize {
            assert_eq!(
                read_rgba8(rb_dst_m1_s1, PITCH as usize, x, y),
                expected_mip1(x, y),
                "dst(m1,s1) mismatch at ({x},{y})"
            );
            assert_eq!(
                read_rgba8(rb_src_m1_s0, PITCH as usize, x, y),
                expected_mip1(x, y),
                "same-image src(m1,s0) mismatch at ({x},{y})"
            );
            let exp_reg = if (1..5).contains(&x) && (3..7).contains(&y) {
                expected_mip1(x - 1 + 2, y - 3 + 2)
            } else {
                bg
            };
            assert_eq!(
                read_rgba8(rb_dst_m1_s0, PITCH as usize, x, y),
                exp_reg,
                "dst(m1,s0) region mismatch at ({x},{y})"
            );
        }
    }
    for y in 0..MIP2_H as usize {
        for x in 0..MIP2_W as usize {
            assert_eq!(
                read_rgba8(rb_src_m2_s1, PITCH as usize, x, y),
                cyan,
                "same-image src(m2,s1) mismatch at ({x},{y})"
            );
        }
    }

    eprintln!(
        "[entry298_subres_copy] PASS on {dev_name}: mip-1/mip-2/array-slice-1 buffer+image+same-image copies exact"
    );
}

fn run_dsv_plane_isolation(dxgi_fmt: u32, label: &str) {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[entry298_dsv_{label}] SKIP: no Vulkan ICD available");
        return;
    };
    let dev_name = dev.adapter_info().device_name.clone();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const W: u32 = 8;
    const H: u32 = 8;
    const PITCH: u32 = 256;

    const ID_RT: u64 = 298_501;
    const ID_DSV: u64 = 298_502;
    const ID_RB_STENCIL_ONLY: u64 = 298_511;
    const ID_RB_DEPTH_ONLY: u64 = 298_512;
    const ID_RB_MERGED: u64 = 298_513;
    const ID_RB_RECT_STENCIL: u64 = 298_514;

    // PSO IDs
    const PSO_Z05_RED: u64 = 298_601;
    const PSO_Z01_EQ_GREEN: u64 = 298_602;
    const PSO_Z01_EQ_BLUE: u64 = 298_603;
    const PSO_Z05_EQ_YELLOW: u64 = 298_604;
    const PSO_Z05_EQ_MAGENTA: u64 = 298_605;
    const PSO_Z01_EQ_CYAN: u64 = 298_606;
    const PSO_Z05_WHITE: u64 = 298_607;

    let psos = vec![
        make_gfx_pso(
            PSO_Z05_RED,
            build_fullscreen_vs_at_z_spv(0.5),
            build_solid_fs_spv([1.0, 0.0, 0.0, 1.0]),
            dxgi_fmt,
            true,
            false,
            8,
        ),
        make_gfx_pso(
            PSO_Z01_EQ_GREEN,
            build_fullscreen_vs_at_z_spv(0.1),
            build_solid_fs_spv([0.0, 1.0, 0.0, 1.0]),
            dxgi_fmt,
            true,
            true,
            3, // EQUAL
        ),
        make_gfx_pso(
            PSO_Z01_EQ_BLUE,
            build_fullscreen_vs_at_z_spv(0.1),
            build_solid_fs_spv([0.0, 0.0, 1.0, 1.0]),
            dxgi_fmt,
            true,
            true,
            3, // EQUAL
        ),
        make_gfx_pso(
            PSO_Z05_EQ_YELLOW,
            build_fullscreen_vs_at_z_spv(0.5),
            build_solid_fs_spv([1.0, 1.0, 0.0, 1.0]),
            dxgi_fmt,
            true,
            true,
            3, // EQUAL
        ),
        make_gfx_pso(
            PSO_Z05_EQ_MAGENTA,
            build_fullscreen_vs_at_z_spv(0.5),
            build_solid_fs_spv([1.0, 0.0, 1.0, 1.0]),
            dxgi_fmt,
            true,
            true,
            3, // EQUAL
        ),
        make_gfx_pso(
            PSO_Z01_EQ_CYAN,
            build_fullscreen_vs_at_z_spv(0.1),
            build_solid_fs_spv([0.0, 1.0, 1.0, 1.0]),
            dxgi_fmt,
            true,
            true,
            3, // EQUAL
        ),
        make_gfx_pso(
            PSO_Z05_WHITE,
            build_fullscreen_vs_at_z_spv(0.5),
            build_solid_fs_spv([1.0, 1.0, 1.0, 1.0]),
            dxgi_fmt,
            true,
            false,
            8,
        ),
    ];

    let resources = [
        D3d12ExecResourceSpec {
            id: ID_RT,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_DSV,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: dxgi_fmt,
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_STENCIL_ONLY,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_DEPTH_ONLY,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_MERGED,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_RECT_STENCIL,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let rb_sz = (PITCH * H) as usize;
    let draw_full = |pso_id: u64| D3d12ExecCommand::DrawInstanced {
        pso_id,
        bindings: Vec::new(),
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    };

    let cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: Some(D3d12ExecRenderTarget::mip(ID_DSV, 0)),
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        // Phase A: Full clear (depth=0.25, stencil=0x5A), flush via draw barrier boundary.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3, // DEPTH | STENCIL
            depth: 0.25,
            stencil: 0x5A,
            rects: Vec::new(),
        },
        // Flush the full clear with a harmless failing draw (z=0.5 > 0.25).
        draw_full(PSO_Z05_RED),
        // Phase B: Stencil-only clear (depth=0.99 MUST be ignored, stencil=0xA5).
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 2, // STENCIL only
            depth: 0.99,
            stencil: 0xA5,
            rects: Vec::new(),
        },
        // Must FAIL depth test (depth must remain 0.25, not 0.99).
        draw_full(PSO_Z05_RED),
        // Must PASS (z=0.1 < 0.25 && stencil == 0xA5) -> paints green.
        D3d12ExecCommand::SetStencilRef(0xA5),
        draw_full(PSO_Z01_EQ_GREEN),
        // Must FAIL (old stencil 0x5A must be gone).
        D3d12ExecCommand::SetStencilRef(0x5A),
        draw_full(PSO_Z01_EQ_BLUE),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_STENCIL_ONLY,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase C: Depth-only clear (depth=0.75, stencil=0x11 MUST be ignored).
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1, // DEPTH only
            depth: 0.75,
            stencil: 0x11,
            rects: Vec::new(),
        },
        // Must FAIL (stencil must still be 0xA5, not 0x11).
        D3d12ExecCommand::SetStencilRef(0x11),
        draw_full(PSO_Z05_EQ_YELLOW),
        // Must PASS (z=0.5 < 0.75 && stencil == 0xA5) -> paints magenta.
        D3d12ExecCommand::SetStencilRef(0xA5),
        draw_full(PSO_Z05_EQ_MAGENTA),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_DEPTH_ONLY,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase D: Sequential pending depth-only (0.20) + stencil-only (0x3C) clears must merge.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 1, // DEPTH only
            depth: 0.20,
            stencil: 0x00,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 2, // STENCIL only
            depth: 0.99,
            stencil: 0x3C,
            rects: Vec::new(),
        },
        // Must FAIL (merged depth must be 0.20 < 0.5).
        draw_full(PSO_Z05_RED),
        // Must PASS (z=0.1 < 0.20 && merged stencil == 0x3C) -> paints cyan.
        D3d12ExecCommand::SetStencilRef(0x3C),
        draw_full(PSO_Z01_EQ_CYAN),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_MERGED,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Phase E: Sub-rect stencil-only clear (left half [0..4, 0..8]) preserves depth everywhere
        // and preserves stencil=0x33 on right half [4..8, 0..8].
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3, // DEPTH | STENCIL
            depth: 0.25,
            stencil: 0x33,
            rects: Vec::new(),
        },
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 2, // STENCIL only
            depth: 0.99,
            stencil: 0x77,
            rects: vec![[0, 0, 4, 8]],
        },
        // Must FAIL everywhere (depth remains 0.25 on both halves).
        draw_full(PSO_Z05_WHITE),
        // Left half (stencil == 0x77) -> green.
        D3d12ExecCommand::SetStencilRef(0x77),
        draw_full(PSO_Z01_EQ_GREEN),
        // Right half (stencil == 0x33) -> blue.
        D3d12ExecCommand::SetStencilRef(0x33),
        draw_full(PSO_Z01_EQ_BLUE),
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_RECT_STENCIL,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &[
                (ID_RB_STENCIL_ONLY, rb_sz),
                (ID_RB_DEPTH_ONLY, rb_sz),
                (ID_RB_MERGED, rb_sz),
                (ID_RB_RECT_STENCIL, rb_sz),
            ],
            &psos,
            &[],
            &cmds,
            None,
        )
        .expect("execute DSV plane isolation batch");

    let rb_st = find_rb(&res.readback_buffers, ID_RB_STENCIL_ONLY);
    let rb_dp = find_rb(&res.readback_buffers, ID_RB_DEPTH_ONLY);
    let rb_mg = find_rb(&res.readback_buffers, ID_RB_MERGED);
    let rb_rc = find_rb(&res.readback_buffers, ID_RB_RECT_STENCIL);

    assert_eq!(
        read_rgba8(rb_st, PITCH as usize, 4, 4),
        [0, 255, 0, 255],
        "{label}: stencil-only clear must preserve depth=0.25 and set stencil=0xA5"
    );
    assert_eq!(
        read_rgba8(rb_dp, PITCH as usize, 4, 4),
        [255, 0, 255, 255],
        "{label}: depth-only clear must preserve stencil=0xA5 and set depth=0.75"
    );
    assert_eq!(
        read_rgba8(rb_mg, PITCH as usize, 4, 4),
        [0, 255, 255, 255],
        "{label}: sequential pending depth-only + stencil-only clears must merge"
    );
    assert_eq!(
        read_rgba8(rb_rc, PITCH as usize, 1, 4),
        [0, 255, 0, 255],
        "{label}: sub-rect stencil clear left half must keep depth=0.25 and have stencil=0x77"
    );
    assert_eq!(
        read_rgba8(rb_rc, PITCH as usize, 6, 4),
        [0, 0, 255, 255],
        "{label}: sub-rect stencil clear right half must keep depth=0.25 and stencil=0x33"
    );

    eprintln!("[entry298_dsv_{label}] PASS on {dev_name}: depth/stencil plane isolation exact");
}

#[test]
fn clear_dsv_plane_isolation_d24s8_and_d32s8_on_lavapipe() {
    run_dsv_plane_isolation(45, "d24_unorm_s8_uint"); // DXGI_FORMAT_D24_UNORM_S8_UINT
    run_dsv_plane_isolation(20, "d32_float_s8x24_uint"); // DXGI_FORMAT_D32_FLOAT_S8X24_UINT
}

#[test]
fn copy_d32s8_depth_aspect_and_bounds_check_on_lavapipe() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[entry298_d32s8_copy] SKIP: no Vulkan ICD available");
        return;
    };
    let dev_name = dev.adapter_info().device_name.clone();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const W: u32 = 4;
    const H: u32 = 4;
    const PITCH: u32 = 256;
    const ID_DSV: u64 = 298_701;
    const ID_RB_OK: u64 = 298_702;
    const ID_RB_TOO_SMALL: u64 = 298_703;

    let resources = [
        D3d12ExecResourceSpec {
            id: ID_DSV,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: 20, // DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_OK,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_TOO_SMALL,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 16,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::ClearDsv {
            resource_id: ID_DSV,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            clear_flags: 3,
            depth: 0.375,
            stencil: 0x42,
            rects: Vec::new(),
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_OK,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_DSV,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Undersized destination buffer must be safely skipped instead of overflowing.
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_TOO_SMALL,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_DSV,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &[(ID_RB_OK, (PITCH * H) as usize), (ID_RB_TOO_SMALL, 16)],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("execute D32S8 depth copy batch");

    let rb = find_rb(&res.readback_buffers, ID_RB_OK);
    for y in 0..H as usize {
        for x in 0..W as usize {
            let off = y * PITCH as usize + x * 4;
            let d = f32::from_le_bytes([rb[off], rb[off + 1], rb[off + 2], rb[off + 3]]);
            assert!(
                (d - 0.375).abs() < 1e-6,
                "D32S8 depth aspect readback mismatch at ({x},{y}): got {d}"
            );
        }
    }
    let rb_small = find_rb(&res.readback_buffers, ID_RB_TOO_SMALL);
    assert!(
        rb_small.iter().all(|&b| b == 0),
        "undersized CopyTextureToBuffer target must remain untouched"
    );
    eprintln!("[entry298_d32s8_copy] PASS on {dev_name}: 4-byte depth aspect & bounds check exact");
}
