//! Live Mesa Lavapipe E2E verification for:
//! 1. Hardware Tessellation (`VS + TCS + TES + FS`, `VK_PRIMITIVE_TOPOLOGY_PATCH_LIST`,
//!    `VkPipelineTessellationStateCreateInfo` with 3 control points, tess level 2.0).
//! 2. Variable Rate Shading (`VK_KHR_fragment_shading_rate`, `SetShadingRate` dynamic state).
//! 3. Conservative Rasterization (`VK_EXT_conservative_rasterization`, `OVERESTIMATE` chain).
//!
//! Skips cleanly on headless runners without a Vulkan ICD or the required device feature.

use al_rhi::d3d12_vk_exec::{
    d3d12_shading_rate_combiner_to_vk, d3d12_shading_rate_to_vk_extent,
    resolve_tessellation_patch_control_points, D3d12ExecCommand, D3d12ExecConservativeRasterMode,
    D3d12ExecGraphicsPsoExt, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
    D3d12ExecRenderTarget, D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecStencilOpDesc,
    D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;

const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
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
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_F_ADD: u16 = 129;
const OP_VECTOR_TIMES_SCALAR: u16 = 142;
const OP_I_EQUAL: u16 = 170;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const CAP_TESSELLATION: u32 = 2;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;

const EXEC_VERTEX: u32 = 0;
const EXEC_TESS_CONTROL: u32 = 1;
const EXEC_TESS_EVAL: u32 = 2;
const EXEC_FRAGMENT: u32 = 4;

const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_SPACING_EQUAL: u32 = 1;
const EXEC_MODE_VERTEX_ORDER_CCW: u32 = 5;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_TRIANGLES: u32 = 22;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_PATCH: u32 = 15;
const DEC_LOCATION: u32 = 30;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;
const BUILTIN_INVOCATION_ID: u32 = 8;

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

/// Vertex shader: reads `vec4 pos` at location 0 and writes `gl_PerVertex.gl_Position`.
fn build_vs_passthrough() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let u32_ty = b.id();
    let c0 = b.id();
    let per_vert_ty = b.id();
    let ptr_in_v4f = b.id();
    let ptr_out_pv = b.id();
    let ptr_out_v4f = b.id();
    let in_pos = b.id();
    let gl_out = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let pos_val = b.id();
    let pos_ptr = b.id();

    b.op(OP_CAPABILITY, &[CAP_SHADER]);
    b.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.op_str(
        OP_ENTRY_POINT,
        &[EXEC_VERTEX, main_fn],
        "main",
        &[in_pos, gl_out],
    );

    b.op(OP_DECORATE, &[in_pos, DEC_LOCATION, 0]);
    b.op(
        OP_MEMBER_DECORATE,
        &[per_vert_ty, 0, DEC_BUILTIN, BUILTIN_POSITION],
    );
    b.op(OP_DECORATE, &[per_vert_ty, DEC_BLOCK]);

    b.op(OP_TYPE_VOID, &[void_ty]);
    b.op(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.op(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.op(OP_TYPE_VECTOR, &[v4f_ty, f32_ty, 4]);
    b.op(OP_TYPE_INT, &[u32_ty, 32, 0]);
    b.op(OP_CONSTANT, &[u32_ty, c0, 0]);
    b.op(OP_TYPE_STRUCT, &[per_vert_ty, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_pv, SC_OUTPUT, per_vert_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);

    b.op(OP_VARIABLE, &[ptr_in_v4f, in_pos, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_pv, gl_out, SC_OUTPUT]);

    b.op(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.op(OP_LABEL, &[entry_lbl]);
    b.op(OP_LOAD, &[v4f_ty, pos_val, in_pos]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_v4f, pos_ptr, gl_out, c0]);
    b.op(OP_STORE, &[pos_ptr, pos_val]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Tessellation Control Shader (Hull): `OutputVertices 3`, copies `gl_in[id].gl_Position` to
/// `gl_out[id].gl_Position`, and sets outer/inner tessellation levels to `2.0` on invocation 0.
fn build_tcs_tri_level2() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let bool_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let u32_ty = b.id();
    let c0 = b.id();
    let c1 = b.id();
    let c2 = b.id();
    let c3 = b.id();
    let c4 = b.id();
    let f2 = b.id();
    let per_vert_ty = b.id();
    let pv_arr3_ty = b.id();
    let outer_arr_ty = b.id();
    let inner_arr_ty = b.id();
    let ptr_in_pv_arr = b.id();
    let ptr_out_pv_arr = b.id();
    let ptr_in_v4f = b.id();
    let ptr_out_v4f = b.id();
    let ptr_in_u32 = b.id();
    let ptr_out_outer = b.id();
    let ptr_out_inner = b.id();
    let ptr_out_f32 = b.id();
    let gl_in = b.id();
    let gl_out = b.id();
    let inv_id = b.id();
    let tess_outer = b.id();
    let tess_inner = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let then_lbl = b.id();
    let merge_lbl = b.id();
    let id_val = b.id();
    let in_ptr = b.id();
    let in_pos = b.id();
    let out_ptr = b.id();
    let is_zero = b.id();
    let o0_ptr = b.id();
    let o1_ptr = b.id();
    let o2_ptr = b.id();
    let i0_ptr = b.id();

    b.op(OP_CAPABILITY, &[CAP_SHADER]);
    b.op(OP_CAPABILITY, &[CAP_TESSELLATION]);
    b.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.op_str(
        OP_ENTRY_POINT,
        &[EXEC_TESS_CONTROL, main_fn],
        "main",
        &[gl_in, gl_out, inv_id, tess_outer, tess_inner],
    );
    b.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_OUTPUT_VERTICES, 3]);

    b.op(
        OP_MEMBER_DECORATE,
        &[per_vert_ty, 0, DEC_BUILTIN, BUILTIN_POSITION],
    );
    b.op(OP_DECORATE, &[per_vert_ty, DEC_BLOCK]);
    b.op(OP_DECORATE, &[inv_id, DEC_BUILTIN, BUILTIN_INVOCATION_ID]);
    b.op(OP_DECORATE, &[tess_outer, DEC_PATCH]);
    b.op(
        OP_DECORATE,
        &[tess_outer, DEC_BUILTIN, BUILTIN_TESS_LEVEL_OUTER],
    );
    b.op(OP_DECORATE, &[tess_inner, DEC_PATCH]);
    b.op(
        OP_DECORATE,
        &[tess_inner, DEC_BUILTIN, BUILTIN_TESS_LEVEL_INNER],
    );

    b.op(OP_TYPE_VOID, &[void_ty]);
    b.op(OP_TYPE_BOOL, &[bool_ty]);
    b.op(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.op(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.op(OP_TYPE_VECTOR, &[v4f_ty, f32_ty, 4]);
    b.op(OP_TYPE_INT, &[u32_ty, 32, 0]);
    b.op(OP_CONSTANT, &[u32_ty, c0, 0]);
    b.op(OP_CONSTANT, &[u32_ty, c1, 1]);
    b.op(OP_CONSTANT, &[u32_ty, c2, 2]);
    b.op(OP_CONSTANT, &[u32_ty, c3, 3]);
    b.op(OP_CONSTANT, &[u32_ty, c4, 4]);
    b.op(OP_CONSTANT, &[f32_ty, f2, 2.0f32.to_bits()]);
    b.op(OP_TYPE_STRUCT, &[per_vert_ty, v4f_ty]);
    b.op(OP_TYPE_ARRAY, &[pv_arr3_ty, per_vert_ty, c3]);
    b.op(OP_TYPE_ARRAY, &[outer_arr_ty, f32_ty, c4]);
    b.op(OP_TYPE_ARRAY, &[inner_arr_ty, f32_ty, c2]);
    b.op(OP_TYPE_POINTER, &[ptr_in_pv_arr, SC_INPUT, pv_arr3_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_pv_arr, SC_OUTPUT, pv_arr3_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_u32, SC_INPUT, u32_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_outer, SC_OUTPUT, outer_arr_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_inner, SC_OUTPUT, inner_arr_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_f32, SC_OUTPUT, f32_ty]);

    b.op(OP_VARIABLE, &[ptr_in_pv_arr, gl_in, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_pv_arr, gl_out, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[ptr_in_u32, inv_id, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_outer, tess_outer, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[ptr_out_inner, tess_inner, SC_OUTPUT]);

    b.op(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.op(OP_LABEL, &[entry_lbl]);
    b.op(OP_LOAD, &[u32_ty, id_val, inv_id]);
    b.op(OP_ACCESS_CHAIN, &[ptr_in_v4f, in_ptr, gl_in, id_val, c0]);
    b.op(OP_LOAD, &[v4f_ty, in_pos, in_ptr]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_v4f, out_ptr, gl_out, id_val, c0]);
    b.op(OP_STORE, &[out_ptr, in_pos]);

    b.op(OP_I_EQUAL, &[bool_ty, is_zero, id_val, c0]);
    b.op(OP_SELECTION_MERGE, &[merge_lbl, 0]);
    b.op(OP_BRANCH_CONDITIONAL, &[is_zero, then_lbl, merge_lbl]);

    b.op(OP_LABEL, &[then_lbl]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_f32, o0_ptr, tess_outer, c0]);
    b.op(OP_STORE, &[o0_ptr, f2]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_f32, o1_ptr, tess_outer, c1]);
    b.op(OP_STORE, &[o1_ptr, f2]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_f32, o2_ptr, tess_outer, c2]);
    b.op(OP_STORE, &[o2_ptr, f2]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_f32, i0_ptr, tess_inner, c0]);
    b.op(OP_STORE, &[i0_ptr, f2]);
    b.op(OP_BRANCH, &[merge_lbl]);

    b.op(OP_LABEL, &[merge_lbl]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Tessellation Evaluation Shader (Domain): `Triangles`, `SpacingEqual`, `VertexOrderCcw`.
/// Barycentrically interpolates `gl_in[0..2]` using `gl_TessCoord` and outputs `vec4(u, v, w, 1)`.
fn build_tes_tri_ccw() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v3f_ty = b.id();
    let v4f_ty = b.id();
    let u32_ty = b.id();
    let c0 = b.id();
    let c1 = b.id();
    let c2 = b.id();
    let c3 = b.id();
    let f1 = b.id();
    let per_vert_ty = b.id();
    let pv_arr3_ty = b.id();
    let ptr_in_pv_arr = b.id();
    let ptr_out_pv = b.id();
    let ptr_in_v4f = b.id();
    let ptr_out_v4f = b.id();
    let ptr_in_v3f = b.id();
    let gl_in = b.id();
    let gl_out = b.id();
    let tess_coord = b.id();
    let out_color = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let tc_val = b.id();
    let u = b.id();
    let v = b.id();
    let w = b.id();
    let p0_ptr = b.id();
    let p1_ptr = b.id();
    let p2_ptr = b.id();
    let p0 = b.id();
    let p1 = b.id();
    let p2 = b.id();
    let t0 = b.id();
    let t1 = b.id();
    let t2 = b.id();
    let s01 = b.id();
    let pos = b.id();
    let out_pos_ptr = b.id();
    let col_val = b.id();

    b.op(OP_CAPABILITY, &[CAP_SHADER]);
    b.op(OP_CAPABILITY, &[CAP_TESSELLATION]);
    b.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.op_str(
        OP_ENTRY_POINT,
        &[EXEC_TESS_EVAL, main_fn],
        "main",
        &[gl_in, gl_out, tess_coord, out_color],
    );
    b.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_TRIANGLES]);
    b.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_SPACING_EQUAL]);
    b.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_VERTEX_ORDER_CCW]);

    b.op(
        OP_MEMBER_DECORATE,
        &[per_vert_ty, 0, DEC_BUILTIN, BUILTIN_POSITION],
    );
    b.op(OP_DECORATE, &[per_vert_ty, DEC_BLOCK]);
    b.op(OP_DECORATE, &[tess_coord, DEC_BUILTIN, BUILTIN_TESS_COORD]);
    b.op(OP_DECORATE, &[out_color, DEC_LOCATION, 0]);

    b.op(OP_TYPE_VOID, &[void_ty]);
    b.op(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.op(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.op(OP_TYPE_VECTOR, &[v3f_ty, f32_ty, 3]);
    b.op(OP_TYPE_VECTOR, &[v4f_ty, f32_ty, 4]);
    b.op(OP_TYPE_INT, &[u32_ty, 32, 0]);
    b.op(OP_CONSTANT, &[u32_ty, c0, 0]);
    b.op(OP_CONSTANT, &[u32_ty, c1, 1]);
    b.op(OP_CONSTANT, &[u32_ty, c2, 2]);
    b.op(OP_CONSTANT, &[u32_ty, c3, 3]);
    b.op(OP_CONSTANT, &[f32_ty, f1, 1.0f32.to_bits()]);
    b.op(OP_TYPE_STRUCT, &[per_vert_ty, v4f_ty]);
    b.op(OP_TYPE_ARRAY, &[pv_arr3_ty, per_vert_ty, c3]);
    b.op(OP_TYPE_POINTER, &[ptr_in_pv_arr, SC_INPUT, pv_arr3_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_pv, SC_OUTPUT, per_vert_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v3f, SC_INPUT, v3f_ty]);

    b.op(OP_VARIABLE, &[ptr_in_pv_arr, gl_in, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_pv, gl_out, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[ptr_in_v3f, tess_coord, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_v4f, out_color, SC_OUTPUT]);

    b.op(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.op(OP_LABEL, &[entry_lbl]);
    b.op(OP_LOAD, &[v3f_ty, tc_val, tess_coord]);
    b.op(OP_COMPOSITE_EXTRACT, &[f32_ty, u, tc_val, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[f32_ty, v, tc_val, 1]);
    b.op(OP_COMPOSITE_EXTRACT, &[f32_ty, w, tc_val, 2]);
    b.op(OP_ACCESS_CHAIN, &[ptr_in_v4f, p0_ptr, gl_in, c0, c0]);
    b.op(OP_ACCESS_CHAIN, &[ptr_in_v4f, p1_ptr, gl_in, c1, c0]);
    b.op(OP_ACCESS_CHAIN, &[ptr_in_v4f, p2_ptr, gl_in, c2, c0]);
    b.op(OP_LOAD, &[v4f_ty, p0, p0_ptr]);
    b.op(OP_LOAD, &[v4f_ty, p1, p1_ptr]);
    b.op(OP_LOAD, &[v4f_ty, p2, p2_ptr]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v4f_ty, t0, p0, u]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v4f_ty, t1, p1, v]);
    b.op(OP_VECTOR_TIMES_SCALAR, &[v4f_ty, t2, p2, w]);
    b.op(OP_F_ADD, &[v4f_ty, s01, t0, t1]);
    b.op(OP_F_ADD, &[v4f_ty, pos, s01, t2]);
    b.op(OP_ACCESS_CHAIN, &[ptr_out_v4f, out_pos_ptr, gl_out, c0]);
    b.op(OP_STORE, &[out_pos_ptr, pos]);
    b.op(OP_COMPOSITE_CONSTRUCT, &[v4f_ty, col_val, u, v, w, f1]);
    b.op(OP_STORE, &[out_color, col_val]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Fragment shader: forwards interpolated `vec4` color from location 0 to RT0.
fn build_fs_color() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let ptr_in_v4f = b.id();
    let ptr_out_v4f = b.id();
    let in_col = b.id();
    let out_col = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();
    let val = b.id();

    b.op(OP_CAPABILITY, &[CAP_SHADER]);
    b.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.op_str(
        OP_ENTRY_POINT,
        &[EXEC_FRAGMENT, main_fn],
        "main",
        &[in_col, out_col],
    );
    b.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);

    b.op(OP_DECORATE, &[in_col, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[out_col, DEC_LOCATION, 0]);

    b.op(OP_TYPE_VOID, &[void_ty]);
    b.op(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.op(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.op(OP_TYPE_VECTOR, &[v4f_ty, f32_ty, 4]);
    b.op(OP_TYPE_POINTER, &[ptr_in_v4f, SC_INPUT, v4f_ty]);
    b.op(OP_TYPE_POINTER, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);

    b.op(OP_VARIABLE, &[ptr_in_v4f, in_col, SC_INPUT]);
    b.op(OP_VARIABLE, &[ptr_out_v4f, out_col, SC_OUTPUT]);

    b.op(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.op(OP_LABEL, &[entry_lbl]);
    b.op(OP_LOAD, &[v4f_ty, val, in_col]);
    b.op(OP_STORE, &[out_col, val]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Fragment shader: writes solid green `[0, 1, 0, 1]` to RT0.
fn build_fs_solid_green() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let f32_ty = b.id();
    let v4f_ty = b.id();
    let f0 = b.id();
    let f1 = b.id();
    let green = b.id();
    let ptr_out_v4f = b.id();
    let out_col = b.id();
    let main_fn = b.id();
    let entry_lbl = b.id();

    b.op(OP_CAPABILITY, &[CAP_SHADER]);
    b.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.op_str(
        OP_ENTRY_POINT,
        &[EXEC_FRAGMENT, main_fn],
        "main",
        &[out_col],
    );
    b.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.op(OP_DECORATE, &[out_col, DEC_LOCATION, 0]);

    b.op(OP_TYPE_VOID, &[void_ty]);
    b.op(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.op(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.op(OP_TYPE_VECTOR, &[v4f_ty, f32_ty, 4]);
    b.op(OP_CONSTANT, &[f32_ty, f0, 0.0f32.to_bits()]);
    b.op(OP_CONSTANT, &[f32_ty, f1, 1.0f32.to_bits()]);
    b.op(OP_CONSTANT_COMPOSITE, &[v4f_ty, green, f0, f1, f0, f1]);
    b.op(OP_TYPE_POINTER, &[ptr_out_v4f, SC_OUTPUT, v4f_ty]);
    b.op(OP_VARIABLE, &[ptr_out_v4f, out_col, SC_OUTPUT]);

    b.op(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.op(OP_LABEL, &[entry_lbl]);
    b.op(OP_STORE, &[out_col, green]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    b.finish()
}

fn make_gfx_spec(id: u64, vs_spirv: Vec<u32>, ps_spirv: Vec<u32>) -> D3d12ExecGraphicsPsoSpec {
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
        depth_func: 8,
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
        dsv_format: 0,
    }
}

fn px(bytes: &[u8], w: usize, x: usize, y: usize) -> [u8; 4] {
    let off = (y * w + x) * 4;
    [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
}

#[test]
fn tessellation_patch_list_renders_barycentric_triangle_on_lavapipe() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("skipping tessellation E2E: no Vulkan ICD available");
        return;
    };
    if !vk_dev.supports_tessellation_shader() {
        eprintln!("skipping tessellation E2E: device lacks tessellationShader");
        return;
    }
    let max_cp = vk_dev.max_tessellation_patch_size();
    assert!(
        max_cp >= 3,
        "maxTessellationPatchSize must be >= 3 when tessellationShader is supported (got {max_cp})"
    );
    assert_eq!(resolve_tessellation_patch_control_points(0, 35, max_cp), 3);

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor");
    let w = 64usize;
    let h = 64usize;
    let rt_bytes = (w * h * 4) as u64;

    // 3 control points in clip space covering the middle of the render target.
    let verts: [[f32; 4]; 3] = [
        [-0.8, -0.8, 0.0, 1.0],
        [0.8, -0.8, 0.0, 1.0],
        [0.0, 0.8, 0.0, 1.0],
    ];
    let vb_bytes: Vec<u8> = verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 9101,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9102,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w as u32,
                height: h as u32,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9103,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rt_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pso_id = 91_001u64;
    let spec = make_gfx_spec(pso_id, build_vs_passthrough(), build_fs_color());
    exec.set_graphics_pso_tessellation(pso_id, build_tcs_tri_level2(), build_tes_tri_ccw(), 3);

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 9102,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(9102, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        // D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST = 35.
        D3d12ExecCommand::SetTopology(35),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(9101, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 9103,
            dst_offset: 0,
            row_pitch: (w * 4) as u32,
            width: w as u32,
            height: h as u32,
            src_tex_id: 9102,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(9101, vb_bytes.as_slice())],
            &[(9103, rt_bytes as usize)],
            &[spec],
            &[],
            &cmds,
            None,
        )
        .expect("tessellation patch-list batch must succeed");
    assert_eq!(batch.draw_calls, 1);

    let img = batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 9103)
        .map(|(_, b)| b.as_slice())
        .expect("readback buffer");

    // Corners remain cleared black.
    assert_eq!(px(img, w, 0, 0), [0, 0, 0, 255]);
    assert_eq!(px(img, w, w - 1, 0), [0, 0, 0, 255]);
    assert_eq!(px(img, w, 0, h - 1), [0, 0, 0, 255]);

    let non_bg: Vec<(usize, usize, [u8; 4])> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y, px(img, w, x, y))))
        .filter(|(_, _, c)| c[0] > 0 || c[1] > 0 || c[2] > 0)
        .collect();
    assert!(
        !non_bg.is_empty(),
        "tessellated patch must draw nonzero pixels (checked {w}x{h} RT)"
    );

    // Near patch centroid (clip ~ (0, -0.27)), barycentric (u, v, w) ~ (1/3, 1/3, 1/3).
    // With negative viewport height flip, clip y = -0.27 lands at screen y ~ 40.
    let center = px(img, w, 32, 40);
    assert_eq!(center[3], 255, "centroid alpha must be 255: {center:?}");
    let rgb_sum = u32::from(center[0]) + u32::from(center[1]) + u32::from(center[2]);
    assert!(
        (240..=270).contains(&rgb_sum),
        "barycentric (u+v+w) must sum to ~255 at centroid, got {center:?} (sum={rgb_sum})"
    );
    for (ch, name) in [(center[0], "u/R"), (center[1], "v/G"), (center[2], "w/B")] {
        assert!(
            (55..=125).contains(&ch),
            "expected centroid barycentric {name} near 85, got {center:?}"
        );
    }

    // Near apex (0.0, 0.8), screen y ~ 8 -> dominated by w (blue).
    let apex = px(img, w, 32, 10);
    assert!(
        apex[2] > apex[0] && apex[2] > apex[1] && apex[2] > 180,
        "apex must be blue-dominant (w~1.0), got {apex:?}"
    );
    // Near bottom-left (-0.8, -0.8), screen y ~ 55, x ~ 10 -> dominated by u (red).
    let bl = px(img, w, 10, 55);
    assert!(
        bl[0] > bl[1] && bl[0] > bl[2] && bl[0] > 150,
        "bottom-left must be red-dominant (u~1.0), got {bl:?}"
    );
    // Near bottom-right (0.8, -0.8), screen y ~ 55, x ~ 54 -> dominated by v (green).
    let br = px(img, w, 54, 55);
    assert!(
        br[1] > br[0] && br[1] > br[2] && br[1] > 150,
        "bottom-right must be green-dominant (v~1.0), got {br:?}"
    );
}

#[test]
fn tessellation_validation_rejects_incomplete_stages_and_vrs_plus_conservative_raster_smoke() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("skipping VRS/conservative raster E2E: no Vulkan ICD available");
        return;
    };
    let has_fsr = vk_dev.supports_fragment_shading_rate();
    let has_fsr_prim = vk_dev.supports_fragment_shading_rate_primitive();
    let has_fsr_att = vk_dev.supports_fragment_shading_rate_attachment();
    let has_fsr_nt = vk_dev.supports_fragment_shading_rate_non_trivial_combiners();
    let fsr_max = vk_dev.adapter_info().fragment_shading_rate_max_size;
    let has_cons = vk_dev.supports_conservative_rasterization();

    eprintln!(
        "adapter=`{}` tess={} max_patch={} fsr={} (prim={}, att={}, non_trivial={}, max={:?}) conservative_raster={}",
        vk_dev.adapter_info().device_name,
        vk_dev.supports_tessellation_shader(),
        vk_dev.max_tessellation_patch_size(),
        has_fsr,
        has_fsr_prim,
        has_fsr_att,
        has_fsr_nt,
        fsr_max,
        has_cons
    );

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor");

    // 1. Mismatched hull-only PSO must fail validation cleanly.
    let bad_pso = make_gfx_spec(92_001, build_vs_passthrough(), build_fs_color());
    exec.set_graphics_pso_ext(
        92_001,
        D3d12ExecGraphicsPsoExt {
            hull_spirv: Some(build_tcs_tri_level2()),
            domain_spirv: None,
            patch_control_points: 3,
            conservative_raster: D3d12ExecConservativeRasterMode::Off,
        },
    );
    let err = exec
        .execute_batch(&[], &[], &[], &[bad_pso], &[], &[], None)
        .expect_err("hull-only PSO must be rejected");
    assert_eq!(err.kind(), al_core::ErrorKind::InvalidInput);

    // 2. Verify live VRS + conservative rasterization draw pipeline.
    let w = 16usize;
    let h = 16usize;
    let rt_bytes = (w * h * 4) as u64;
    let verts: [[f32; 4]; 3] = [
        [-1.0, -1.0, 0.0, 1.0],
        [3.0, -1.0, 0.0, 1.0],
        [-1.0, 3.0, 0.0, 1.0],
    ];
    let vb_bytes: Vec<u8> = verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 9201,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9202,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w as u32,
                height: h as u32,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9203,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rt_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    // Confirm pure-Rust VRS helpers agree with live limits.
    if has_fsr {
        assert_eq!(d3d12_shading_rate_to_vk_extent(1, 1, fsr_max), (1, 1));
        assert_eq!(d3d12_shading_rate_combiner_to_vk(4, true, true), 4);
    }

    let pso_id = 92_002u64;
    let spec = make_gfx_spec(pso_id, build_vs_passthrough(), build_fs_solid_green());
    if has_cons {
        exec.set_graphics_pso_conservative_raster(pso_id, D3d12ExecConservativeRasterMode::On);
    }

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 9202,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(9202, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetShadingRate {
            width: 2,
            height: 2,
            combiners: [4, 4], // SUM -> MUL (gated automatically by device capabilities)
        },
        D3d12ExecCommand::SetTopology(4),
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(9201, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 9203,
            dst_offset: 0,
            row_pitch: (w * 4) as u32,
            width: w as u32,
            height: h as u32,
            src_tex_id: 9202,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];
    let batch = exec
        .execute_batch(
            &resources,
            &[(9201, vb_bytes.as_slice())],
            &[(9203, rt_bytes as usize)],
            &[spec],
            &[],
            &cmds,
            None,
        )
        .expect("VRS + conservative raster smoke batch must succeed");
    assert_eq!(batch.draw_calls, 1);
    let img = batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 9203)
        .map(|(_, b)| b.as_slice())
        .expect("readback");
    // Center pixel is covered by the fullscreen triangle and shaded solid green.
    assert_eq!(px(img, w, 8, 8), [0, 255, 0, 255]);
}
