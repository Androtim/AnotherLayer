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
use al_shader::{
    build_dxbc_container, compile_dxbc_to_spirv, compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk,
    BitcodeWriter, DxbcProgramStage, ShaderStage, WaveTarget,
};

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
            ..Default::default()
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

// ============================================================================
// End-to-End SM5 DXBC & DXIL SM 6.0 Live Mesa Lavapipe Tessellation Tests
// ============================================================================

fn encode_dxbc_sig_chunk(elems: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let header_len = 8 + elems.len() * 24;
    let mut strs = Vec::new();
    let mut offsets = Vec::with_capacity(elems.len());
    for &(name, ..) in elems {
        offsets.push((header_len + strs.len()) as u32);
        strs.extend_from_slice(name.as_bytes());
        strs.push(0);
    }
    let mut out = Vec::with_capacity(header_len + strs.len());
    out.extend_from_slice(&(elems.len() as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    for (i, &(_, sem_idx, sys_val, comp_ty, reg, mask)) in elems.iter().enumerate() {
        out.extend_from_slice(&offsets[i].to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sys_val.to_le_bytes());
        out.extend_from_slice(&comp_ty.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.extend_from_slice(&[mask, mask, 0, 0]);
    }
    out.extend_from_slice(&strs);
    out
}

fn pack_shex_words(version_token: u32, body: &[u32]) -> Vec<u8> {
    let total_dwords = (2 + body.len()) as u32;
    let mut out = Vec::with_capacity((total_dwords as usize) * 4);
    out.extend_from_slice(&version_token.to_le_bytes());
    out.extend_from_slice(&total_dwords.to_le_bytes());
    for &w in body {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn build_sm5_vs_pos_passthrough() -> Vec<u8> {
    let isgn = encode_dxbc_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn = encode_dxbc_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let body = [
        0x0300_005F,
        0x0010_10F2,
        0, // dcl_input v0.xyzw
        0x0300_0065,
        0x0010_20F2,
        0, // dcl_output o0.xyzw
        0x0500_0036,
        0x0010_20F2,
        0,
        0x0010_1E46,
        0,           // mov o0.xyzw, v0.xyzw
        0x0100_003E, // ret
    ];
    let shex = pack_shex_words(0x0001_0050, &body);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn build_sm5_hs_tri_level2() -> Vec<u8> {
    let isgn = encode_dxbc_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn = encode_dxbc_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let pcsg = encode_dxbc_sig_chunk(&[
        ("SV_TessFactor", 0, 13, 3, 0, 0x1),
        ("SV_TessFactor", 1, 13, 3, 1, 0x1),
        ("SV_TessFactor", 2, 13, 3, 2, 0x1),
        ("SV_InsideTessFactor", 0, 14, 3, 3, 0x1),
    ]);
    // vOutputControlPointID: reg_type 22 (0x16), 0D scalar (ncomp = 1)
    let op_vcp_id = (22u32 << 12) | 0x0000_0001;
    let body = [
        // hs_decls
        0x0100_0071,             // hs_decls
        0x0100_0093 | (3 << 11), // dcl_input_control_point_count 3
        0x0100_0094 | (3 << 11), // dcl_output_control_point_count 3
        0x0100_0095 | (2 << 11), // dcl_tessellator_domain tri
        0x0100_0096 | (1 << 11), // dcl_tessellator_partitioning integer
        0x0100_0097 | (4 << 11), // dcl_tessellator_output_primitive triangle_ccw
        0x0200_0098,
        16.0f32.to_bits(), // dcl_hs_max_tessfactor 16.0
        // hs_control_point_phase
        0x0100_0072,
        0x0200_0068,
        2, // dcl_temps 2
        0x0200_005F,
        0x0001_6001, // dcl_input vOutputControlPointID
        0x0400_005F,
        0x0021_90F2,
        3,
        0, // dcl_input vicp[3][0].xyzw
        0x0300_0065,
        0x0010_20F2,
        0, // dcl_output o0.xyzw
        // ieq r0.x, vOutputControlPointID, l(1)
        0x0600_0020,
        0x0010_0012,
        0,
        op_vcp_id,
        0x0000_4001,
        1,
        // ieq r0.y, vOutputControlPointID, l(2)
        0x0600_0020,
        0x0010_0022,
        0,
        op_vcp_id,
        0x0000_4001,
        2,
        // movc r1.xyzw, r0.xxxx, vicp[1][0].xyzw, vicp[0][0].xyzw (1+2+2+3+3 = 11 dwords)
        0x0B00_0037,
        0x0010_00F2,
        1,
        0x0010_0006,
        0,
        0x0021_9E46,
        1,
        0,
        0x0021_9E46,
        0,
        0,
        // movc o0.xyzw, r0.yyyy, vicp[2][0].xyzw, r1.xyzw (1+2+2+3+2 = 10 dwords)
        0x0A00_0037,
        0x0010_20F2,
        0,
        0x0010_0556,
        0,
        0x0021_9E46,
        2,
        0,
        0x0010_0E46,
        1,
        0x0100_003E, // ret
        // hs_fork_phase
        0x0100_0073,
        0x0200_0099,
        1, // dcl_hs_fork_phase_instance_count 1
        0x0400_0067,
        0x0010_2012,
        0,
        17, // dcl_output_siv o0.x, finalTriUeq0EdgeTessFactor
        0x0400_0067,
        0x0010_2012,
        1,
        18, // dcl_output_siv o1.x, finalTriVeq0EdgeTessFactor
        0x0400_0067,
        0x0010_2012,
        2,
        19, // dcl_output_siv o2.x, finalTriWeq0EdgeTessFactor
        0x0400_0067,
        0x0010_2012,
        3,
        20, // dcl_output_siv o3.x, finalTriInsideTessFactor
        0x0500_0036,
        0x0010_2012,
        0,
        0x0000_4001,
        2.0f32.to_bits(), // mov o0.x, l(2.0)
        0x0500_0036,
        0x0010_2012,
        1,
        0x0000_4001,
        2.0f32.to_bits(), // mov o1.x, l(2.0)
        0x0500_0036,
        0x0010_2012,
        2,
        0x0000_4001,
        2.0f32.to_bits(), // mov o2.x, l(2.0)
        0x0500_0036,
        0x0010_2012,
        3,
        0x0000_4001,
        2.0f32.to_bits(), // mov o3.x, l(2.0)
        0x0100_003E,      // ret
    ];
    let shex = pack_shex_words(0x0003_0050, &body);
    build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"PCSG", &pcsg),
        (b"SHEX", &shex),
    ])
}

fn build_sm5_ds_tri_barycentric() -> Vec<u8> {
    let isgn = encode_dxbc_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let osgn =
        encode_dxbc_sig_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let vdom_x = (28u32 << 12) | 0x0000_0006; // vDomain.xxxx
    let vdom_y = (28u32 << 12) | 0x0000_0556; // vDomain.yyyy
    let vdom_z = (28u32 << 12) | 0x0000_0AA6; // vDomain.zzzz
    let vdom_xyzx = (28u32 << 12) | 0x0000_0246; // vDomain.xyzx
    let body = [
        0x0100_0095 | (2 << 11), // dcl_tessellator_domain tri
        0x0100_0096 | (1 << 11), // dcl_tessellator_partitioning integer
        0x0100_0097 | (4 << 11), // dcl_tessellator_output_primitive triangle_ccw
        0x0100_0093 | (3 << 11), // dcl_input_control_point_count 3
        0x0200_0068,
        2, // dcl_temps 2
        0x0400_005F,
        0x0021_90F2,
        3,
        0, // dcl_input vicp[3][0].xyzw
        0x0200_005F,
        0x0001_C072, // dcl_input vDomain.xyz
        0x0400_0067,
        0x0010_20F2,
        0,
        1, // dcl_output_siv o0.xyzw, position
        0x0300_0065,
        0x0010_20F2,
        1, // dcl_output o1.xyzw (COLOR)
        // mul r0.xyzw, vicp[0][0].xyzw, vDomain.xxxx
        0x0700_0038,
        0x0010_00F2,
        0,
        0x0021_9E46,
        0,
        0,
        vdom_x,
        // mad r0.xyzw, vicp[1][0].xyzw, vDomain.yyyy, r0.xyzw
        0x0900_0032,
        0x0010_00F2,
        0,
        0x0021_9E46,
        1,
        0,
        vdom_y,
        0x0010_0E46,
        0,
        // mad o0.xyzw, vicp[2][0].xyzw, vDomain.zzzz, r0.xyzw
        0x0900_0032,
        0x0010_20F2,
        0,
        0x0021_9E46,
        2,
        0,
        vdom_z,
        0x0010_0E46,
        0,
        // mov o1.xyz, vDomain.xyzx
        0x0400_0036,
        0x0010_2072,
        1,
        vdom_xyzx,
        // mov o1.w, l(1.0)
        0x0500_0036,
        0x0010_2082,
        1,
        0x0000_4001,
        1.0f32.to_bits(),
        0x0100_003E, // ret
    ];
    let shex = pack_shex_words(0x0004_0050, &body);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn build_sm5_ps_color_loc1() -> Vec<u8> {
    let isgn = encode_dxbc_sig_chunk(&[("COLOR", 0, 0, 3, 1, 0xF)]);
    let osgn = encode_dxbc_sig_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let body = [
        0x0300_0062 | (2 << 11),
        0x0010_10F2,
        1, // dcl_input_ps linear v1.xyzw
        0x0300_0065,
        0x0010_20F2,
        0, // dcl_output o0.xyzw
        0x0500_0036,
        0x0010_20F2,
        0,
        0x0010_1E46,
        1,           // mov o0.xyzw, v1.xyzw
        0x0100_003E, // ret
    ];
    let shex = pack_shex_words(0x0000_0050, &body);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

#[test]
fn sm5_dxbc_tessellation_end_to_end_on_lavapipe() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("skipping SM5 DXBC tessellation E2E: no Vulkan ICD available");
        return;
    };
    if !vk_dev.supports_tessellation_shader() {
        eprintln!("skipping SM5 DXBC tessellation E2E: device lacks tessellationShader");
        return;
    }

    let dev_ids = (
        vk_dev.adapter_info().vendor_id,
        vk_dev.adapter_info().device_id,
        vk_dev.adapter_info().driver_version,
    );
    let (vs_compiled, _) = compile_dxbc_to_spirv(
        &build_sm5_vs_pos_passthrough(),
        "sm5_vs_tess",
        WaveTarget::Wave32,
        None,
        dev_ids,
        None,
    )
    .expect("compile sm5 vs_5_0");
    let (hs_compiled, _) = compile_dxbc_to_spirv(
        &build_sm5_hs_tri_level2(),
        "sm5_hs_tess",
        WaveTarget::Wave32,
        None,
        dev_ids,
        None,
    )
    .expect("compile sm5 hs_5_0");
    let (ds_compiled, _) = compile_dxbc_to_spirv(
        &build_sm5_ds_tri_barycentric(),
        "sm5_ds_tess",
        WaveTarget::Wave32,
        None,
        dev_ids,
        None,
    )
    .expect("compile sm5 ds_5_0");
    let (ps_compiled, _) = compile_dxbc_to_spirv(
        &build_sm5_ps_color_loc1(),
        "sm5_ps_tess",
        WaveTarget::Wave32,
        None,
        dev_ids,
        None,
    )
    .expect("compile sm5 ps_5_0");

    assert_eq!(vs_compiled.stage, ShaderStage::Vertex);
    assert_eq!(hs_compiled.stage, ShaderStage::Hull);
    assert_eq!(ds_compiled.stage, ShaderStage::Domain);
    assert_eq!(ps_compiled.stage, ShaderStage::Fragment);

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor");
    let w = 64usize;
    let h = 64usize;
    let rt_bytes = (w * h * 4) as u64;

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
            id: 9301,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9302,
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
            id: 9303,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rt_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pso_id = 93_001u64;
    let spec = make_gfx_spec(pso_id, vs_compiled.spirv.words, ps_compiled.spirv.words);
    exec.set_graphics_pso_tessellation(pso_id, hs_compiled.spirv.words, ds_compiled.spirv.words, 3);

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 9302,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(9302, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(35), // 3_CONTROL_POINT_PATCHLIST
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(9301, 0, 16)],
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
            dst_buf_id: 9303,
            dst_offset: 0,
            row_pitch: (w * 4) as u32,
            width: w as u32,
            height: h as u32,
            src_tex_id: 9302,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(9301, vb_bytes.as_slice())],
            &[(9303, rt_bytes as usize)],
            &[spec],
            &[],
            &cmds,
            None,
        )
        .expect("SM5 DXBC tessellation batch must succeed");
    assert_eq!(batch.draw_calls, 1);

    let img = batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 9303)
        .map(|(_, b)| b.as_slice())
        .expect("readback buffer");

    assert_eq!(px(img, w, 0, 0), [0, 0, 0, 255]);
    assert_eq!(px(img, w, w - 1, 0), [0, 0, 0, 255]);
    assert_eq!(px(img, w, 0, h - 1), [0, 0, 0, 255]);

    let center = px(img, w, 32, 40);
    assert_eq!(center[3], 255, "centroid alpha must be 255: {center:?}");
    let rgb_sum = u32::from(center[0]) + u32::from(center[1]) + u32::from(center[2]);
    assert!(
        (240..=270).contains(&rgb_sum),
        "SM5 barycentric (u+v+w) must sum to ~255 at centroid, got {center:?} (sum={rgb_sum})"
    );
    for (ch, name) in [(center[0], "u/R"), (center[1], "v/G"), (center[2], "w/B")] {
        assert!(
            (55..=125).contains(&ch),
            "SM5 centroid barycentric {name} expected near 85, got {center:?}"
        );
    }
    let apex = px(img, w, 32, 10);
    assert!(
        apex[2] > apex[0] && apex[2] > apex[1] && apex[2] > 180,
        "SM5 apex must be blue-dominant (w~1.0), got {apex:?}"
    );
    let bl = px(img, w, 10, 55);
    assert!(
        bl[0] > bl[1] && bl[0] > bl[2] && bl[0] > 150,
        "SM5 bottom-left must be red-dominant (u~1.0), got {bl:?}"
    );
    let br = px(img, w, 54, 55);
    assert!(
        br[1] > br[0] && br[1] > br[2] && br[1] > 150,
        "SM5 bottom-right must be green-dominant (v~1.0), got {br:?}"
    );
}

// Minimal LLVM 3.7 bitcode writer helpers matching `sm5_dxil_lavapipe_e2e.rs`.
const BC_BLOCKINFO_ID: u32 = 0;
const BC_MODULE_ID: u32 = 8;
const BC_CONSTANTS_ID: u32 = 11;
const BC_FUNCTION_ID: u32 = 12;
const BC_VST_ID: u32 = 14;
const BC_METADATA_ID: u32 = 15;
const BC_TYPE_ID: u32 = 17;

fn bc_write_str(w: &mut BitcodeWriter, abw: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abw, code, &ops);
}

fn bc_write_md_blockinfo(w: &mut BitcodeWriter) {
    let bi = w.enter_subblock(2, BC_BLOCKINFO_ID, 3);
    w.write_unabbrev(3, 1, &[u64::from(BC_METADATA_ID)]);
    w.write_abbrev_string_def(3, 1); // METADATA_STRING
    w.end_subblock(3, bi);
}

fn bc_write_vst(w: &mut BitcodeWriter, entries: &[(u64, &str)]) {
    let vst = w.enter_subblock(4, BC_VST_ID, 4);
    for &(vid, name) in entries {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);
}

struct BcMd {
    next_id: u64,
}

impl BcMd {
    fn new() -> Self {
        Self { next_id: 1 }
    }
    fn str(&mut self, w: &mut BitcodeWriter, s: &str) -> u64 {
        bc_write_str(w, 4, 1, s); // METADATA_STRING
        let id = self.next_id;
        self.next_id += 1;
        id
    }
    fn val(&mut self, w: &mut BitcodeWriter, ty: u64, vid: u64) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        w.write_unabbrev(4, 2, &[ty, vid]); // METADATA_VALUE
        id
    }
    fn node(&mut self, w: &mut BitcodeWriter, items: &[u64]) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        w.write_unabbrev(4, 3, items); // METADATA_NODE
        id
    }
    fn named(&mut self, w: &mut BitcodeWriter, name: &str, items: &[u64]) {
        bc_write_str(w, 4, 4, name); // METADATA_NAME
        let ops: Vec<u64> = items.iter().map(|&x| x.saturating_sub(1)).collect();
        w.write_unabbrev(4, 10, &ops); // METADATA_NAMED_NODE
    }
}

struct BcFn {
    cur: usize,
}

impl BcFn {
    fn new(start: usize) -> Self {
        Self { cur: start }
    }
    fn rel(&self, target: usize) -> u64 {
        (self.cur - target) as u64
    }
    fn call_ret(&mut self, w: &mut BitcodeWriter, fn_id: usize, args: &[usize]) -> usize {
        let mut ops = vec![0u64, 0, self.rel(fn_id)];
        for &a in args {
            ops.push(self.rel(a));
        }
        w.write_unabbrev(4, 34, &ops); // FUNC_CODE_INST_CALL
        let id = self.cur;
        self.cur += 1;
        id
    }
    fn call_void(&self, w: &mut BitcodeWriter, fn_id: usize, args: &[usize]) {
        let mut ops = vec![0u64, 0, self.rel(fn_id)];
        for &a in args {
            ops.push(self.rel(a));
        }
        w.write_unabbrev(4, 34, &ops);
    }
    fn binop(&mut self, w: &mut BitcodeWriter, lhs: usize, rhs: usize, op: u64) -> usize {
        w.write_unabbrev(4, 2, &[self.rel(lhs), self.rel(rhs), op]);
        let id = self.cur;
        self.cur += 1;
        id
    }
    fn ret_void(w: &mut BitcodeWriter) {
        w.write_unabbrev(4, 10, &[]);
    }
}

struct DxilSigDesc<'a> {
    id: u32,
    semantic: &'a str,
    sys_val_kind: u32,
    comp_type: u32,
    rows: u32,
    cols: u32,
    start_row: u32,
    start_col: u32,
}

fn write_sig_elem_md(
    w: &mut BitcodeWriter,
    md: &mut BcMd,
    ty_i32: u64,
    c_u32_id: impl Fn(u32) -> u64,
    e: &DxilSigDesc<'_>,
) -> u64 {
    let m_id = md.val(w, ty_i32, c_u32_id(e.id));
    let m_sem = md.str(w, e.semantic);
    let m_comp = md.val(w, ty_i32, c_u32_id(e.comp_type));
    let m_sv = md.val(w, ty_i32, c_u32_id(e.sys_val_kind));
    let m_idx_val = md.val(w, ty_i32, c_u32_id(0));
    let m_idx = md.node(w, &[m_idx_val]);
    let m_interp = md.val(w, ty_i32, c_u32_id(2));
    let m_rows = md.val(w, ty_i32, c_u32_id(e.rows));
    let m_cols = md.val(w, ty_i32, c_u32_id(e.cols));
    let m_srow = md.val(w, ty_i32, c_u32_id(e.start_row));
    let m_scol = md.val(w, ty_i32, c_u32_id(e.start_col));
    md.node(
        w,
        &[
            m_id, m_sem, m_comp, m_sv, m_idx, m_interp, m_rows, m_cols, m_srow, m_scol, 0,
        ],
    )
}

fn wrap_dxil_container(bitcode: &[u8], stage: DxbcProgramStage) -> Vec<u8> {
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(stage, 6, 0, bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Builds a `vs_6_0` DXIL container forwarding `POSITION` (`Location 0`) to `POSITION` (`Location 0`).
fn build_dxil_vs_pos_passthrough() -> Vec<u8> {
    // Types: 0=void, 1=i32, 2=f32, 3=void(), 4=f32(i32,i32,i32,i8,i32), 5=void(i32,i32,i32,i8,f32), 6=i8
    let mut w = BitcodeWriter::new();
    bc_write_md_blockinfo(&mut w);
    let m = w.enter_subblock(2, BC_MODULE_ID, 4);
    w.write_unabbrev(4, 1, &[1]); // MODULE_CODE_VERSION

    let tb = w.enter_subblock(4, BC_TYPE_ID, 4);
    w.write_unabbrev(4, 1, &[8]);
    w.write_unabbrev(4, 2, &[]); // 0: void
    w.write_unabbrev(4, 7, &[32]); // 1: i32
    w.write_unabbrev(4, 3, &[]); // 2: float
    w.write_unabbrev(4, 21, &[0, 0]); // 3: void()
    w.write_unabbrev(4, 21, &[0, 2, 1, 1, 1, 6, 1]); // 4: loadInput.f32
    w.write_unabbrev(4, 21, &[0, 0, 1, 1, 1, 6, 2]); // 5: storeOutput.f32
    w.write_unabbrev(4, 7, &[8]); // 6: i8
    w.write_unabbrev(4, 8, &[3, 0]); // 7: void()*
    w.end_subblock(4, tb);

    // Module values: 0=loadInput, 1=storeOutput, 2=main
    w.write_unabbrev(4, 8, &[4, 0, 1, 0]);
    w.write_unabbrev(4, 8, &[5, 0, 1, 0]);
    w.write_unabbrev(4, 8, &[3, 0, 0, 0]);

    // Constants: 3=i32 0, 4=i32 1, 5=i32 2, 6=i32 3, 7=i32 4 (loadInput), 8=i32 5 (storeOutput), 9=i32 6, 10=i8 0
    let cb = w.enter_subblock(4, BC_CONSTANTS_ID, 4);
    w.write_unabbrev(4, 1, &[1]);
    for v in [0u64, 1, 2, 3, 4, 5, 6] {
        w.write_unabbrev(4, 4, &[v << 1]);
    }
    w.write_unabbrev(4, 1, &[6]);
    w.write_unabbrev(4, 4, &[0]);
    w.end_subblock(4, cb);

    bc_write_vst(
        &mut w,
        &[
            (0, "dx.op.loadInput.f32"),
            (1, "dx.op.storeOutput.f32"),
            (2, "main"),
        ],
    );

    let fb = w.enter_subblock(4, BC_FUNCTION_ID, 4);
    w.write_unabbrev(4, 1, &[1]);
    let mut f = BcFn::new(11);
    for col in 0..4usize {
        let v = f.call_ret(&mut w, 0, &[7, 3, 3, 3 + col, 10]);
        f.call_void(&mut w, 1, &[8, 3, 3, 3 + col, v]);
    }
    BcFn::ret_void(&mut w);
    w.end_subblock(4, fb);

    let mb = w.enter_subblock(4, BC_METADATA_ID, 4);
    let mut md = BcMd::new();
    let m_vs = md.str(&mut w, "vs");
    let m_maj = md.val(&mut w, 1, 9);
    let m_min = md.val(&mut w, 1, 3);
    let m_sm = md.node(&mut w, &[m_vs, m_maj, m_min]);
    md.named(&mut w, "dx.shaderModel", &[m_sm]);
    let c_map = |v: u32| 3u64 + u64::from(v);
    let pos_in = write_sig_elem_md(
        &mut w,
        &mut md,
        1,
        c_map,
        &DxilSigDesc {
            id: 0,
            semantic: "POSITION",
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
        },
    );
    let pos_out = write_sig_elem_md(
        &mut w,
        &mut md,
        1,
        c_map,
        &DxilSigDesc {
            id: 0,
            semantic: "POSITION",
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
        },
    );
    let m_ins = md.node(&mut w, &[pos_in]);
    let m_outs = md.node(&mut w, &[pos_out]);
    let m_sigs = md.node(&mut w, &[m_ins, m_outs, 0]);
    let m_fn = md.val(&mut w, 7, 2);
    let m_name = md.str(&mut w, "main");
    let m_ep = md.node(&mut w, &[m_fn, m_name, m_sigs, 0, 0]);
    md.named(&mut w, "dx.entryPoints", &[m_ep]);
    w.end_subblock(4, mb);

    w.end_subblock(4, m);
    let bc = w.finish();
    wrap_dxil_container(&bc, DxbcProgramStage::Vertex)
}

/// Builds a `hs_6_0` DXIL container for a 4-control-point quad patch (outer=2.0, inner=2.0).
fn build_dxil_hs_quad_level2() -> Vec<u8> {
    // Types:
    // 0=void, 1=i32, 2=f32, 3=i8, 4=void(),
    // 5=i32(i32) [outputControlPointID],
    // 6=f32(i32,i32,i32,i8,i32) [loadInput],
    // 7=void(i32,i32,i32,i8,f32) [storeOutput],
    // 8=void(i32,i32,i32,i8,f32) [storePatchConstant]
    let mut w = BitcodeWriter::new();
    bc_write_md_blockinfo(&mut w);
    let m = w.enter_subblock(2, BC_MODULE_ID, 4);
    w.write_unabbrev(4, 1, &[1]);

    let tb = w.enter_subblock(4, BC_TYPE_ID, 4);
    w.write_unabbrev(4, 1, &[10]);
    w.write_unabbrev(4, 2, &[]); // 0: void
    w.write_unabbrev(4, 7, &[32]); // 1: i32
    w.write_unabbrev(4, 3, &[]); // 2: float
    w.write_unabbrev(4, 7, &[8]); // 3: i8
    w.write_unabbrev(4, 21, &[0, 0]); // 4: void()
    w.write_unabbrev(4, 21, &[0, 1, 1]); // 5: i32(i32)
    w.write_unabbrev(4, 21, &[0, 2, 1, 1, 1, 3, 1]); // 6: loadInput.f32
    w.write_unabbrev(4, 21, &[0, 0, 1, 1, 1, 3, 2]); // 7: storeOutput.f32
    w.write_unabbrev(4, 21, &[0, 0, 1, 1, 1, 3, 2]); // 8: storePatchConstant.f32
    w.write_unabbrev(4, 8, &[4, 0]); // 9: void()*
    w.end_subblock(4, tb);

    // Module funcs: 0=cpId, 1=loadIn, 2=storeOut, 3=storePC, 4=hs_main, 5=patch_const
    w.write_unabbrev(4, 8, &[5, 0, 1, 0]);
    w.write_unabbrev(4, 8, &[6, 0, 1, 0]);
    w.write_unabbrev(4, 8, &[7, 0, 1, 0]);
    w.write_unabbrev(4, 8, &[8, 0, 1, 0]);
    w.write_unabbrev(4, 8, &[4, 0, 0, 0]);
    w.write_unabbrev(4, 8, &[4, 0, 0, 0]);

    // Constants:
    // 6=i32 0, 7=i32 1, 8=i32 2, 9=i32 3, 10=i32 4, 11=i32 5, 12=i32 6,
    // 13=i32 107 (cpID), 14=i32 4 (loadIn), 15=i32 5 (storeOut), 16=i32 106 (storePC),
    // 17=i8 0, 18=f32 2.0, 19=f32 16.0
    let cb = w.enter_subblock(4, BC_CONSTANTS_ID, 4);
    w.write_unabbrev(4, 1, &[1]);
    for v in [0u64, 1, 2, 3, 4, 5, 6, 107, 4, 5, 106] {
        w.write_unabbrev(4, 4, &[v << 1]);
    }
    w.write_unabbrev(4, 1, &[3]);
    w.write_unabbrev(4, 4, &[0]);
    w.write_unabbrev(4, 1, &[2]);
    w.write_unabbrev(4, 6, &[u64::from(2.0f32.to_bits())]);
    w.write_unabbrev(4, 6, &[u64::from(16.0f32.to_bits())]);
    w.end_subblock(4, cb);

    bc_write_vst(
        &mut w,
        &[
            (0, "dx.op.outputControlPointID"),
            (1, "dx.op.loadInput.f32"),
            (2, "dx.op.storeOutput.f32"),
            (3, "dx.op.storePatchConstant.f32"),
            (4, "main"),
            (5, "patch_const"),
        ],
    );

    // Function 4: main (control point phase)
    let fb1 = w.enter_subblock(4, BC_FUNCTION_ID, 4);
    w.write_unabbrev(4, 1, &[1]);
    let mut f = BcFn::new(20);
    let cp_id = f.call_ret(&mut w, 0, &[13]);
    for col in 0..4usize {
        let v = f.call_ret(&mut w, 1, &[14, 6, 6, 6 + col, cp_id]);
        f.call_void(&mut w, 2, &[15, 6, 6, 6 + col, v]);
    }
    BcFn::ret_void(&mut w);
    w.end_subblock(4, fb1);

    // Function 5: patch_const
    let fb2 = w.enter_subblock(4, BC_FUNCTION_ID, 4);
    w.write_unabbrev(4, 1, &[1]);
    let f2 = BcFn::new(20);
    for edge in 0..4usize {
        f2.call_void(&mut w, 3, &[16, 6, 6 + edge, 17, 18]); // SV_TessFactor[edge] = 2.0
    }
    for inner in 0..2usize {
        f2.call_void(&mut w, 3, &[16, 7, 6 + inner, 17, 18]); // SV_InsideTessFactor[inner] = 2.0
    }
    BcFn::ret_void(&mut w);
    w.end_subblock(4, fb2);

    let mb = w.enter_subblock(4, BC_METADATA_ID, 4);
    let mut md = BcMd::new();
    let m_hs = md.str(&mut w, "hs");
    let m_maj = md.val(&mut w, 1, 12);
    let m_min = md.val(&mut w, 1, 6);
    let m_sm = md.node(&mut w, &[m_hs, m_maj, m_min]);
    md.named(&mut w, "dx.shaderModel", &[m_sm]);

    let c_map = |v: u32| 6u64 + u64::from(v);
    let pos_in = write_sig_elem_md(
        &mut w,
        &mut md,
        1,
        c_map,
        &DxilSigDesc {
            id: 0,
            semantic: "POSITION",
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
        },
    );
    let pos_out = write_sig_elem_md(
        &mut w,
        &mut md,
        1,
        c_map,
        &DxilSigDesc {
            id: 0,
            semantic: "POSITION",
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
        },
    );
    let tf_out = write_sig_elem_md(
        &mut w,
        &mut md,
        1,
        c_map,
        &DxilSigDesc {
            id: 0,
            semantic: "SV_TessFactor",
            sys_val_kind: 13,
            comp_type: 3,
            rows: 4,
            cols: 1,
            start_row: 0,
            start_col: 0,
        },
    );
    let itf_out = write_sig_elem_md(
        &mut w,
        &mut md,
        1,
        c_map,
        &DxilSigDesc {
            id: 1,
            semantic: "SV_InsideTessFactor",
            sys_val_kind: 14,
            comp_type: 3,
            rows: 2,
            cols: 1,
            start_row: 4,
            start_col: 0,
        },
    );
    let m_ins = md.node(&mut w, &[pos_in]);
    let m_outs = md.node(&mut w, &[pos_out]);
    let m_prims = md.node(&mut w, &[tf_out, itf_out]);
    let m_sigs = md.node(&mut w, &[m_ins, m_outs, m_prims]);

    // kDxilHSStateTag = 3: !{pcfFn, inCP=4, outCP=4, domain=3(quad), part=1(int), outPrim=3(cw), maxTess=16.0}
    let m_tag3 = md.val(&mut w, 1, 9);
    let m_pcf = md.val(&mut w, 9, 5);
    let m_cp4 = md.val(&mut w, 1, 10);
    let m_dom = md.val(&mut w, 1, 9);
    let m_part = md.val(&mut w, 1, 7);
    let m_oprim = md.val(&mut w, 1, 9);
    let m_max = md.val(&mut w, 2, 19);
    let m_hs_state = md.node(
        &mut w,
        &[m_pcf, m_cp4, m_cp4, m_dom, m_part, m_oprim, m_max],
    );
    let m_props = md.node(&mut w, &[m_tag3, m_hs_state]);

    let m_fn = md.val(&mut w, 9, 4);
    let m_name = md.str(&mut w, "main");
    let m_ep = md.node(&mut w, &[m_fn, m_name, m_sigs, 0, m_props]);
    md.named(&mut w, "dx.entryPoints", &[m_ep]);
    w.end_subblock(4, mb);

    w.end_subblock(4, m);
    let bc = w.finish();
    wrap_dxil_container(&bc, DxbcProgramStage::Hull)
}

/// Builds a `ds_6_0` DXIL container for a 4-control-point quad patch with bilinear interpolation.
/// Control point layout: cp0=(-0.8,-0.8), cp1=(0.8,-0.8), cp2=(-0.8,0.8), cp3=(0.8,0.8).
/// Outputs `SV_Position` and `COLOR` (`Location 0`) = `(u, v, 0.5, 1.0)`.
fn build_dxil_ds_quad_bilinear() -> Vec<u8> {
    // Types:
    // 0=void, 1=i32, 2=f32, 3=i8, 4=void(),
    // 5=f32(i32,i8) [domainLocation],
    // 6=f32(i32,i32,i32,i8,i32) [loadOutputControlPoint],
    // 7=void(i32,i32,i32,i8,f32) [storeOutput]
    let mut w = BitcodeWriter::new();
    bc_write_md_blockinfo(&mut w);
    let m = w.enter_subblock(2, BC_MODULE_ID, 4);
    w.write_unabbrev(4, 1, &[1]);

    let tb = w.enter_subblock(4, BC_TYPE_ID, 4);
    w.write_unabbrev(4, 1, &[9]);
    w.write_unabbrev(4, 2, &[]); // 0: void
    w.write_unabbrev(4, 7, &[32]); // 1: i32
    w.write_unabbrev(4, 3, &[]); // 2: float
    w.write_unabbrev(4, 7, &[8]); // 3: i8
    w.write_unabbrev(4, 21, &[0, 0]); // 4: void()
    w.write_unabbrev(4, 21, &[0, 2, 1, 3]); // 5: domainLocation.f32
    w.write_unabbrev(4, 21, &[0, 2, 1, 1, 1, 3, 1]); // 6: loadOutputControlPoint.f32
    w.write_unabbrev(4, 21, &[0, 0, 1, 1, 1, 3, 2]); // 7: storeOutput.f32
    w.write_unabbrev(4, 8, &[4, 0]); // 8: void()*
    w.end_subblock(4, tb);

    // Module funcs: 0=domainLoc, 1=loadOcp, 2=storeOut, 3=main
    w.write_unabbrev(4, 8, &[5, 0, 1, 0]);
    w.write_unabbrev(4, 8, &[6, 0, 1, 0]);
    w.write_unabbrev(4, 8, &[7, 0, 1, 0]);
    w.write_unabbrev(4, 8, &[4, 0, 0, 0]);

    // Constants:
    // 4=i32 0, 5=i32 1, 6=i32 2, 7=i32 3, 8=i32 4, 9=i32 6,
    // 10=i32 105 (domainLoc), 11=i32 103 (loadOcp), 12=i32 5 (storeOut),
    // 13=i8 0, 14=i8 1, 15=i8 2, 16=i8 3,
    // 17=f32 1.0, 18=f32 0.5
    let cb = w.enter_subblock(4, BC_CONSTANTS_ID, 4);
    w.write_unabbrev(4, 1, &[1]);
    for v in [0u64, 1, 2, 3, 4, 6, 105, 103, 5] {
        w.write_unabbrev(4, 4, &[v << 1]);
    }
    w.write_unabbrev(4, 1, &[3]);
    for v in [0u64, 1, 2, 3] {
        w.write_unabbrev(4, 4, &[v << 1]);
    }
    w.write_unabbrev(4, 1, &[2]);
    w.write_unabbrev(4, 6, &[u64::from(1.0f32.to_bits())]);
    w.write_unabbrev(4, 6, &[u64::from(0.5f32.to_bits())]);
    w.end_subblock(4, cb);

    bc_write_vst(
        &mut w,
        &[
            (0, "dx.op.domainLocation.f32"),
            (1, "dx.op.loadOutputControlPoint.f32"),
            (2, "dx.op.storeOutput.f32"),
            (3, "main"),
        ],
    );

    let fb = w.enter_subblock(4, BC_FUNCTION_ID, 4);
    w.write_unabbrev(4, 1, &[1]);
    let mut f = BcFn::new(19);
    let u = f.call_ret(&mut w, 0, &[10, 13]);
    let v = f.call_ret(&mut w, 0, &[10, 14]);
    // LLVM binop opcodes: fadd=0, fsub=1, fmul=2
    let om_u = f.binop(&mut w, 17, u, 1);
    let om_v = f.binop(&mut w, 17, v, 1);
    for col in 0..4usize {
        let p00 = f.call_ret(&mut w, 1, &[11, 4, 4, 13 + col, 4]);
        let p10 = f.call_ret(&mut w, 1, &[11, 4, 4, 13 + col, 5]);
        let p01 = f.call_ret(&mut w, 1, &[11, 4, 4, 13 + col, 6]);
        let p11 = f.call_ret(&mut w, 1, &[11, 4, 4, 13 + col, 7]);
        let b0 = f.binop(&mut w, p00, om_u, 2);
        let b1 = f.binop(&mut w, p10, u, 2);
        let bot = f.binop(&mut w, b0, b1, 0);
        let t0 = f.binop(&mut w, p01, om_u, 2);
        let t1 = f.binop(&mut w, p11, u, 2);
        let top = f.binop(&mut w, t0, t1, 0);
        let r0 = f.binop(&mut w, bot, om_v, 2);
        let r1 = f.binop(&mut w, top, v, 2);
        let pos = f.binop(&mut w, r0, r1, 0);
        f.call_void(&mut w, 2, &[12, 4, 4, 13 + col, pos]);
    }
    // COLOR (sig_id=1, start_row=0 -> Location 0) = (u, v, 0.5, 1.0)
    f.call_void(&mut w, 2, &[12, 5, 4, 13, u]);
    f.call_void(&mut w, 2, &[12, 5, 4, 14, v]);
    f.call_void(&mut w, 2, &[12, 5, 4, 15, 18]);
    f.call_void(&mut w, 2, &[12, 5, 4, 16, 17]);
    BcFn::ret_void(&mut w);
    w.end_subblock(4, fb);

    let mb = w.enter_subblock(4, BC_METADATA_ID, 4);
    let mut md = BcMd::new();
    let m_ds = md.str(&mut w, "ds");
    let m_maj = md.val(&mut w, 1, 9);
    let m_min = md.val(&mut w, 1, 4);
    let m_sm = md.node(&mut w, &[m_ds, m_maj, m_min]);
    md.named(&mut w, "dx.shaderModel", &[m_sm]);

    let c_map = |v: u32| 4u64 + u64::from(v);
    let pos_in = write_sig_elem_md(
        &mut w,
        &mut md,
        1,
        c_map,
        &DxilSigDesc {
            id: 0,
            semantic: "POSITION",
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
        },
    );
    let pos_out = write_sig_elem_md(
        &mut w,
        &mut md,
        1,
        c_map,
        &DxilSigDesc {
            id: 0,
            semantic: "SV_Position",
            sys_val_kind: 1,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
        },
    );
    let col_out = write_sig_elem_md(
        &mut w,
        &mut md,
        1,
        c_map,
        &DxilSigDesc {
            id: 1,
            semantic: "COLOR",
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
        },
    );
    let m_ins = md.node(&mut w, &[pos_in]);
    let m_outs = md.node(&mut w, &[pos_out, col_out]);
    let m_sigs = md.node(&mut w, &[m_ins, m_outs, 0]);

    // kDxilDSStateTag = 2: !{domain=3(quad), inputControlPoints=4}
    let m_tag2 = md.val(&mut w, 1, 6);
    let m_dom = md.val(&mut w, 1, 7);
    let m_cp4 = md.val(&mut w, 1, 8);
    let m_ds_state = md.node(&mut w, &[m_dom, m_cp4]);
    let m_props = md.node(&mut w, &[m_tag2, m_ds_state]);

    let m_fn = md.val(&mut w, 8, 3);
    let m_name = md.str(&mut w, "main");
    let m_ep = md.node(&mut w, &[m_fn, m_name, m_sigs, 0, m_props]);
    md.named(&mut w, "dx.entryPoints", &[m_ep]);
    w.end_subblock(4, mb);

    w.end_subblock(4, m);
    let bc = w.finish();
    wrap_dxil_container(&bc, DxbcProgramStage::Domain)
}

/// Builds a `ps_6_0` DXIL container forwarding `COLOR` (`Location 0`) to `SV_Target0`.
fn build_dxil_ps_color_loc0() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    bc_write_md_blockinfo(&mut w);
    let m = w.enter_subblock(2, BC_MODULE_ID, 4);
    w.write_unabbrev(4, 1, &[1]);

    let tb = w.enter_subblock(4, BC_TYPE_ID, 4);
    w.write_unabbrev(4, 1, &[8]);
    w.write_unabbrev(4, 2, &[]); // 0: void
    w.write_unabbrev(4, 7, &[32]); // 1: i32
    w.write_unabbrev(4, 3, &[]); // 2: float
    w.write_unabbrev(4, 21, &[0, 0]); // 3: void()
    w.write_unabbrev(4, 21, &[0, 2, 1, 1, 1, 6, 1]); // 4: loadInput.f32
    w.write_unabbrev(4, 21, &[0, 0, 1, 1, 1, 6, 2]); // 5: storeOutput.f32
    w.write_unabbrev(4, 7, &[8]); // 6: i8
    w.write_unabbrev(4, 8, &[3, 0]); // 7: void()*
    w.end_subblock(4, tb);

    w.write_unabbrev(4, 8, &[4, 0, 1, 0]);
    w.write_unabbrev(4, 8, &[5, 0, 1, 0]);
    w.write_unabbrev(4, 8, &[3, 0, 0, 0]);

    // Constants: 3=i32 0, 4=i32 1, 5=i32 2, 6=i32 3, 7=i32 4, 8=i32 5, 9=i32 6, 10=i8 0
    let cb = w.enter_subblock(4, BC_CONSTANTS_ID, 4);
    w.write_unabbrev(4, 1, &[1]);
    for v in [0u64, 1, 2, 3, 4, 5, 6] {
        w.write_unabbrev(4, 4, &[v << 1]);
    }
    w.write_unabbrev(4, 1, &[6]);
    w.write_unabbrev(4, 4, &[0]);
    w.end_subblock(4, cb);

    bc_write_vst(
        &mut w,
        &[
            (0, "dx.op.loadInput.f32"),
            (1, "dx.op.storeOutput.f32"),
            (2, "main"),
        ],
    );

    let fb = w.enter_subblock(4, BC_FUNCTION_ID, 4);
    w.write_unabbrev(4, 1, &[1]);
    let mut f = BcFn::new(11);
    for col in 0..4usize {
        let v = f.call_ret(&mut w, 0, &[7, 3, 3, 3 + col, 10]);
        f.call_void(&mut w, 1, &[8, 3, 3, 3 + col, v]);
    }
    BcFn::ret_void(&mut w);
    w.end_subblock(4, fb);

    let mb = w.enter_subblock(4, BC_METADATA_ID, 4);
    let mut md = BcMd::new();
    let m_ps = md.str(&mut w, "ps");
    let m_maj = md.val(&mut w, 1, 9);
    let m_min = md.val(&mut w, 1, 3);
    let m_sm = md.node(&mut w, &[m_ps, m_maj, m_min]);
    md.named(&mut w, "dx.shaderModel", &[m_sm]);

    let c_map = |v: u32| 3u64 + u64::from(v);
    let col_in = write_sig_elem_md(
        &mut w,
        &mut md,
        1,
        c_map,
        &DxilSigDesc {
            id: 0,
            semantic: "COLOR",
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
        },
    );
    let rt_out = write_sig_elem_md(
        &mut w,
        &mut md,
        1,
        c_map,
        &DxilSigDesc {
            id: 0,
            semantic: "SV_Target",
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
        },
    );
    let m_ins = md.node(&mut w, &[col_in]);
    let m_outs = md.node(&mut w, &[rt_out]);
    let m_sigs = md.node(&mut w, &[m_ins, m_outs, 0]);
    let m_fn = md.val(&mut w, 7, 2);
    let m_name = md.str(&mut w, "main");
    let m_ep = md.node(&mut w, &[m_fn, m_name, m_sigs, 0, 0]);
    md.named(&mut w, "dx.entryPoints", &[m_ep]);
    w.end_subblock(4, mb);

    w.end_subblock(4, m);
    let bc = w.finish();
    wrap_dxil_container(&bc, DxbcProgramStage::Pixel)
}

#[test]
fn dxil_sm60_quad_tessellation_end_to_end_on_lavapipe() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("skipping DXIL SM 6.0 tessellation E2E: no Vulkan ICD available");
        return;
    };
    if !vk_dev.supports_tessellation_shader() {
        eprintln!("skipping DXIL SM 6.0 tessellation E2E: device lacks tessellationShader");
        return;
    }

    let dev_ids = (
        vk_dev.adapter_info().vendor_id,
        vk_dev.adapter_info().device_id,
        vk_dev.adapter_info().driver_version,
    );
    let (vs_compiled, _) = compile_dxil_to_spirv(
        &build_dxil_vs_pos_passthrough(),
        "dxil_vs_tess",
        WaveTarget::Wave32,
        None,
        dev_ids,
        None,
    )
    .expect("compile dxil vs_6_0");
    let (hs_compiled, _) = compile_dxil_to_spirv(
        &build_dxil_hs_quad_level2(),
        "dxil_hs_tess",
        WaveTarget::Wave32,
        None,
        dev_ids,
        None,
    )
    .expect("compile dxil hs_6_0");
    let (ds_compiled, _) = compile_dxil_to_spirv(
        &build_dxil_ds_quad_bilinear(),
        "dxil_ds_tess",
        WaveTarget::Wave32,
        None,
        dev_ids,
        None,
    )
    .expect("compile dxil ds_6_0");
    let (ps_compiled, _) = compile_dxil_to_spirv(
        &build_dxil_ps_color_loc0(),
        "dxil_ps_tess",
        WaveTarget::Wave32,
        None,
        dev_ids,
        None,
    )
    .expect("compile dxil ps_6_0");

    assert_eq!(vs_compiled.stage, ShaderStage::Vertex);
    assert_eq!(hs_compiled.stage, ShaderStage::Hull);
    assert_eq!(ds_compiled.stage, ShaderStage::Domain);
    assert_eq!(ps_compiled.stage, ShaderStage::Fragment);

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor");
    let w = 64usize;
    let h = 64usize;
    let rt_bytes = (w * h * 4) as u64;

    // 4 control points forming a centered quad in clip space.
    let verts: [[f32; 4]; 4] = [
        [-0.8, -0.8, 0.0, 1.0],
        [0.8, -0.8, 0.0, 1.0],
        [-0.8, 0.8, 0.0, 1.0],
        [0.8, 0.8, 0.0, 1.0],
    ];
    let vb_bytes: Vec<u8> = verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 9401,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: vb_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 9402,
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
            id: 9403,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: rt_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pso_id = 94_001u64;
    let spec = make_gfx_spec(pso_id, vs_compiled.spirv.words, ps_compiled.spirv.words);
    exec.set_graphics_pso_tessellation(pso_id, hs_compiled.spirv.words, ds_compiled.spirv.words, 4);

    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 9402,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(9402, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
        D3d12ExecCommand::SetTopology(36), // 4_CONTROL_POINT_PATCHLIST
        D3d12ExecCommand::SetVertexBuffers {
            start_slot: 0,
            views: vec![(9401, 0, 16)],
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id,
            bindings: Vec::new(),
            vertex_count: 4,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 9403,
            dst_offset: 0,
            row_pitch: (w * 4) as u32,
            width: w as u32,
            height: h as u32,
            src_tex_id: 9402,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(9401, vb_bytes.as_slice())],
            &[(9403, rt_bytes as usize)],
            &[spec],
            &[],
            &cmds,
            None,
        )
        .expect("DXIL SM 6.0 quad tessellation batch must succeed");
    assert_eq!(batch.draw_calls, 1);

    let img = batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 9403)
        .map(|(_, b)| b.as_slice())
        .expect("readback buffer");

    // Outside quad stays cleared black.
    assert_eq!(px(img, w, 0, 0), [0, 0, 0, 255]);
    assert_eq!(px(img, w, w - 1, 0), [0, 0, 0, 255]);
    assert_eq!(px(img, w, 0, h - 1), [0, 0, 0, 255]);
    assert_eq!(px(img, w, w - 1, h - 1), [0, 0, 0, 255]);

    // Center of quad: (u, v) ~ (0.5, 0.5), B=0.5, A=1.0 -> ~(128, 128, 128, 255).
    let center = px(img, w, 32, 32);
    assert_eq!(center[3], 255, "quad center alpha must be 255: {center:?}");
    for (ch, name) in [(center[0], "u/R"), (center[1], "v/G"), (center[2], "B=0.5")] {
        assert!(
            (105..=150).contains(&ch),
            "DXIL quad center {name} expected near 128, got {center:?}"
        );
    }

    // With negative viewport height flip: clip y=-0.8 -> screen y~57 (v~0), clip y=+0.8 -> screen y~7 (v~1).
    let tl = px(img, w, 10, 10); // u low, v high
    assert!(
        tl[1] > tl[0] + 100 && tl[1] > 180,
        "DXIL quad top-left expected high G / low R, got {tl:?}"
    );
    let br = px(img, w, 54, 54); // u high, v low
    assert!(
        br[0] > br[1] + 100 && br[0] > 180,
        "DXIL quad bottom-right expected high R / low G, got {br:?}"
    );
    let tr = px(img, w, 54, 10); // u high, v high
    assert!(
        tr[0] > 180 && tr[1] > 180,
        "DXIL quad top-right expected high R and G, got {tr:?}"
    );
    let bl = px(img, w, 10, 54); // u low, v low
    assert!(
        bl[0] < 60 && bl[1] < 60 && (110..=145).contains(&bl[2]),
        "DXIL quad bottom-left expected low R/G and B~128, got {bl:?}"
    );
}
