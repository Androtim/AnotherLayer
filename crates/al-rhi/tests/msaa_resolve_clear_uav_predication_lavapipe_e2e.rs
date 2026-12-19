//! Live Mesa Lavapipe E2E verification for three D3D12 -> Vulkan 1.4 execution paths:
//! 1. MSAA 4x -> 1x `ResolveSubresource` / `ResolveSubresourceRegion` (`vkCmdResolveImage`),
//!    drawing a diagonal half-covered triangle into a 4x MSAA RGBA8 render target, resolving
//!    to 1x RGBA8, and verifying interior, background, anti-aliased edge, and sub-region pixels.
//! 2. `ClearUnorderedAccessViewUint` / `ClearUnorderedAccessViewFloat` on both storage buffers
//!    (uniform `vkCmdFillBuffer` and distinct 4-component `uint4`/`float4` staging fallback)
//!    and 2D storage images (`R32G32B32A32_UINT` including sNaN-shaped bits + `R32G32B32A32_FLOAT`
//!    full & sub-box clears + post-clear compute `imageLoad` readback verifying
//!    `TRANSFER_DST_OPTIMAL -> GENERAL` transition and barrier).
//! 3. `SetPredication` (`VK_EXT_conditional_rendering`) for both `EQUAL_ZERO` (op = 0) and
//!    `NOT_EQUAL_ZERO` / `INVERTED` (op = 1) modes, plus in-batch `FillBuffer -> SetPredication`
//!    hazard synchronization. Skips cleanly when `VK_EXT_conditional_rendering` is unavailable.

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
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
const OP_TYPE_IMAGE: u16 = 25;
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
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_IMAGE_READ: u16 = 98;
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

const SC_UNIFORM_CONSTANT: u32 = 0;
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

const DIM_2D: u32 = 1;
const IMAGE_FORMAT_RGBA32UI: u32 = 30;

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

/// Builds a vertex shader emitting one of 3 hardcoded NDC vertices indexed by `gl_VertexIndex`.
fn build_triangle_vs_spv(verts: [[f32; 4]; 3]) -> Vec<u32> {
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
    let t_ptr_fn_arr = b.id();
    let t_ptr_fn_vec4 = b.id();
    let c_3 = b.id();
    let v_vid = b.id();
    let v_pos = b.id();
    let v_arr = b.id();
    let c_verts = [b.id(), b.id(), b.id()];
    let c_arr = b.id();
    let fn_main = b.id();
    let lbl = b.id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_str(
        OP_ENTRY_POINT,
        &[EXEC_VERTEX, fn_main],
        "main",
        &[v_vid, v_pos],
    );
    b.emit(OP_DECORATE, &[v_vid, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
    b.emit(OP_DECORATE, &[v_pos, DEC_BUILTIN, BUILTIN_POSITION]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[t_vec4, t_f32, 4]);
    b.emit(OP_CONSTANT, &[t_u32, c_3, 3]);
    b.emit(OP_TYPE_ARRAY, &[t_arr3, t_vec4, c_3]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_in_i32, SC_INPUT, t_i32]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_out_vec4, SC_OUTPUT, t_vec4]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_fn_arr, SC_FUNCTION, t_arr3]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_fn_vec4, SC_FUNCTION, t_vec4]);

    let mut f_consts = Vec::new();
    for v in &verts {
        let mut comp = [0u32; 4];
        for (i, &val) in v.iter().enumerate() {
            let cid = b.id();
            b.emit(OP_CONSTANT, &[t_f32, cid, val.to_bits()]);
            comp[i] = cid;
        }
        f_consts.push(comp);
    }
    for (i, comp) in f_consts.iter().enumerate() {
        b.emit(
            OP_CONSTANT_COMPOSITE,
            &[t_vec4, c_verts[i], comp[0], comp[1], comp[2], comp[3]],
        );
    }
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[t_arr3, c_arr, c_verts[0], c_verts[1], c_verts[2]],
    );
    b.emit(OP_VARIABLE, &[t_ptr_in_i32, v_vid, SC_INPUT]);
    b.emit(OP_VARIABLE, &[t_ptr_out_vec4, v_pos, SC_OUTPUT]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_VARIABLE, &[t_ptr_fn_arr, v_arr, SC_FUNCTION]);
    b.emit(OP_STORE, &[v_arr, c_arr]);
    let idx = b.id();
    let p_elem = b.id();
    let pos_val = b.id();
    b.emit(OP_LOAD, &[t_i32, idx, v_vid]);
    b.emit(OP_ACCESS_CHAIN, &[t_ptr_fn_vec4, p_elem, v_arr, idx]);
    b.emit(OP_LOAD, &[t_vec4, pos_val, p_elem]);
    b.emit(OP_STORE, &[v_pos, pos_val]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

const OP_TYPE_ARRAY: u16 = 28;
const SC_FUNCTION: u32 = 7;

fn build_fullscreen_vs_spv() -> Vec<u32> {
    build_triangle_vs_spv([
        [-1.0, -1.0, 0.0, 1.0],
        [3.0, -1.0, 0.0, 1.0],
        [-1.0, 3.0, 0.0, 1.0],
    ])
}

/// Diagonal half-covered triangle with hypotenuse from (1, -1) to (-1, 1) running cleanly
/// through the center of every diagonal pixel in an `N x N` viewport.
fn build_diagonal_half_vs_spv() -> Vec<u32> {
    build_triangle_vs_spv([
        [-1.0, -1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
    ])
}

/// Solid constant color fragment shader outputting `vec4(r, g, b, a)` to `location = 0`.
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
    let c_col = b.id();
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
    b.emit(OP_CONSTANT, &[t_f32, c_r, rgba[0].to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_g, rgba[1].to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_b, rgba[2].to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_a, rgba[3].to_bits()]);
    b.emit(OP_CONSTANT_COMPOSITE, &[t_vec4, c_col, c_r, c_g, c_b, c_a]);
    b.emit(OP_VARIABLE, &[t_ptr_out, v_out, SC_OUTPUT]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_STORE, &[v_out, c_col]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Compute shader reading texel `(1, 2)` from `uimage2D` (`rgba32ui`, binding 0) and writing
/// its 4 `u32` lanes into storage buffer `uint out[]` (binding 1).
fn build_uav_img_uint4_read_cs_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_u32 = b.id();
    let t_ivec2 = b.id();
    let t_uvec4 = b.id();
    let t_img = b.id();
    let t_ptr_img = b.id();
    let t_rta = b.id();
    let t_ssbo = b.id();
    let t_ptr_ssbo = b.id();
    let t_ptr_elem = b.id();
    let c_i0 = b.id();
    let c_i1 = b.id();
    let c_i2 = b.id();
    let c_coord = b.id();
    let c_u_idx = [b.id(), b.id(), b.id(), b.id()];
    let v_img = b.id();
    let v_buf = b.id();
    let fn_main = b.id();
    let lbl = b.id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_str(
        OP_ENTRY_POINT,
        &[EXEC_GL_COMPUTE, fn_main],
        "main",
        &[v_img, v_buf],
    );
    b.emit(OP_EXECUTION_MODE, &[fn_main, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);

    b.emit(OP_DECORATE, &[t_rta, DEC_ARRAY_STRIDE, 4]);
    b.emit(OP_MEMBER_DECORATE, &[t_ssbo, 0, DEC_OFFSET, 0]);
    b.emit(OP_DECORATE, &[t_ssbo, DEC_BLOCK]);
    b.emit(OP_DECORATE, &[v_img, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[v_img, DEC_BINDING, 0]);
    b.emit(OP_DECORATE, &[v_buf, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[v_buf, DEC_BINDING, 1]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.emit(OP_TYPE_VECTOR, &[t_ivec2, t_i32, 2]);
    b.emit(OP_TYPE_VECTOR, &[t_uvec4, t_u32, 4]);
    // OpTypeImage: Sampled Type=u32, Dim=2D, Depth=0, Arrayed=0, MS=0, Sampled=2 (storage), Format=Rgba32ui
    b.emit(
        OP_TYPE_IMAGE,
        &[t_img, t_u32, DIM_2D, 0, 0, 0, 2, IMAGE_FORMAT_RGBA32UI],
    );
    b.emit(OP_TYPE_POINTER, &[t_ptr_img, SC_UNIFORM_CONSTANT, t_img]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[t_rta, t_u32]);
    b.emit(OP_TYPE_STRUCT, &[t_ssbo, t_rta]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_ssbo, SC_STORAGE_BUFFER, t_ssbo]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_elem, SC_STORAGE_BUFFER, t_u32]);

    b.emit(OP_CONSTANT, &[t_i32, c_i0, 0]);
    b.emit(OP_CONSTANT, &[t_i32, c_i1, 1]);
    b.emit(OP_CONSTANT, &[t_i32, c_i2, 2]);
    b.emit(OP_CONSTANT_COMPOSITE, &[t_ivec2, c_coord, c_i1, c_i2]);
    for i in 0..4u32 {
        b.emit(OP_CONSTANT, &[t_u32, c_u_idx[i as usize], i]);
    }
    b.emit(OP_VARIABLE, &[t_ptr_img, v_img, SC_UNIFORM_CONSTANT]);
    b.emit(OP_VARIABLE, &[t_ptr_ssbo, v_buf, SC_STORAGE_BUFFER]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    let img_val = b.id();
    let texel = b.id();
    b.emit(OP_LOAD, &[t_img, img_val, v_img]);
    b.emit(OP_IMAGE_READ, &[t_uvec4, texel, img_val, c_coord]);
    for i in 0..4u32 {
        let lane = b.id();
        let ptr_dst = b.id();
        b.emit(OP_COMPOSITE_EXTRACT, &[t_u32, lane, texel, i]);
        b.emit(
            OP_ACCESS_CHAIN,
            &[t_ptr_elem, ptr_dst, v_buf, c_i0, c_u_idx[i as usize]],
        );
        b.emit(OP_STORE, &[ptr_dst, lane]);
    }
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

fn default_gfx_pso(
    id: u64,
    vs_spirv: Vec<u32>,
    ps_spirv: Vec<u32>,
    sample_count: u32,
) -> D3d12ExecGraphicsPsoSpec {
    let default_stencil = D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: 8,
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
        depth_enable: false,
        depth_write: false,
        depth_func: 2,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: default_stencil,
        back_stencil: default_stencil,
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
        rtv_formats: [28; 8], // DXGI_FORMAT_R8G8B8A8_UNORM
        dsv_format: 0,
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
fn lavapipe_msaa4x_resolve_half_triangle_and_subregion() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_msaa_resolve] SKIP: no Vulkan ICD available");
        return;
    };
    let dev_name = dev.adapter_info().device_name.clone();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const W: u32 = 8;
    const H: u32 = 8;
    const PITCH: u32 = 256;

    const ID_MSAA: u64 = 294_101;
    const ID_RESOLVE_FULL: u64 = 294_102;
    const ID_RESOLVE_SUB: u64 = 294_103;
    const ID_RB_FULL: u64 = 294_104;
    const ID_RB_SUB: u64 = 294_105;
    const ID_MISMATCH_FMT: u64 = 294_106;
    const PSO_DIAG_MSAA4: u64 = 294_901;

    let resources = [
        D3d12ExecResourceSpec {
            id: ID_MSAA,
            kind: D3d12ExecResourceKind::Texture2DMsaa {
                width: W,
                height: H,
                mip_levels: 1,
                sample_count: 4,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RESOLVE_FULL,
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
            id: ID_RESOLVE_SUB,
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
            id: ID_RB_FULL,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_SUB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_MISMATCH_FMT,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: 2, // R32G32B32A32_FLOAT (mismatched vs RGBA8_UNORM)
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
    ];

    let gfx_pso = default_gfx_pso(
        PSO_DIAG_MSAA4,
        build_diagonal_half_vs_spv(),
        build_solid_fs_spv([0.0, 0.0, 1.0, 1.0]), // pure blue triangle
        4,
    );

    let cmds = vec![
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_MSAA, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        // Clear MSAA 4x target to pure red.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_MSAA,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        // Pre-clear sub-region resolve target to pure green so untouched borders are verifiable.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RESOLVE_SUB,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0, 1.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        // Draw blue diagonal half-covered triangle into 4x MSAA RTV.
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_DIAG_MSAA4,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // Full 4x -> 1x resolve (must emit COLOR_ATTACHMENT_WRITE -> RESOLVE/TRANSFER_READ barrier).
        D3d12ExecCommand::ResolveSubresource {
            dst_id: ID_RESOLVE_FULL,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: ID_MSAA,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        // Sub-region 4x -> 1x resolve of [2, 2, 4, 4] into dst offset [1, 1].
        D3d12ExecCommand::ResolveSubresource {
            dst_id: ID_RESOLVE_SUB,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [1, 1],
            src_id: ID_MSAA,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [2, 2],
            extent: [4, 4],
        },
        // Safety guards: mismatched format + out-of-bounds offset must be clean no-ops.
        D3d12ExecCommand::ResolveSubresource {
            dst_id: ID_MISMATCH_FMT,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: ID_MSAA,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [0, 0],
            extent: [W, H],
        },
        D3d12ExecCommand::ResolveSubresource {
            dst_id: ID_RESOLVE_FULL,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_offset: [0, 0],
            src_id: ID_MSAA,
            src_mip: 0,
            src_array_slice: 0,
            src_offset: [W + 4, 0],
            extent: [4, 4],
        },
        // Copy both resolved 1x images to staging readback buffers.
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_FULL,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RESOLVE_FULL,
            src_mip: 0,
            src_array_slice: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SUB,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RESOLVE_SUB,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[
                (ID_RB_FULL, usize::try_from(PITCH * H).unwrap()),
                (ID_RB_SUB, usize::try_from(PITCH * H).unwrap()),
            ],
            &[gfx_pso],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("msaa4x resolve batch failed");

    let full = find_rb(&res.readback_buffers, ID_RB_FULL);
    let sub = find_rb(&res.readback_buffers, ID_RB_SUB);

    // Interior covered corner (0, H - 1) must be solid blue; uncovered corner (W - 1, 0) pure red.
    let interior = read_rgba8(full, PITCH as usize, 0, (H - 1) as usize);
    let background = read_rgba8(full, PITCH as usize, (W - 1) as usize, 0);
    assert_eq!(interior, [0, 0, 255, 255], "covered interior on {dev_name}");
    assert_eq!(
        background,
        [255, 0, 0, 255],
        "uncovered background on {dev_name}"
    );

    // Along the diagonal hypotenuse, 4x MSAA must yield anti-aliased blend pixels (r>0, b>0).
    let mut aa_pixels = Vec::new();
    for y in 0..H as usize {
        for x in 0..W as usize {
            let px = read_rgba8(full, PITCH as usize, x, y);
            if px[0] > 0 && px[2] > 0 && px[1] == 0 && px[3] == 255 {
                aa_pixels.push((x, y, px));
            }
        }
    }
    assert!(
        !aa_pixels.is_empty(),
        "expected anti-aliased 4x MSAA edge pixels on {dev_name}, got none"
    );
    eprintln!(
        "[e2e_msaa_resolve] PASS on {dev_name}: interior={interior:?} bg={background:?} aa_count={} sample={:?}",
        aa_pixels.len(),
        aa_pixels[0]
    );

    // Sub-region resolve: border pixel (0, 0) stays green; resolved [1..5, 1..5] matches src [2..6, 2..6].
    assert_eq!(read_rgba8(sub, PITCH as usize, 0, 0), [0, 255, 0, 255]);
    assert_eq!(
        read_rgba8(sub, PITCH as usize, (W - 1) as usize, (H - 1) as usize),
        [0, 255, 0, 255]
    );
    for dy in 0..4usize {
        for dx in 0..4usize {
            assert_eq!(
                read_rgba8(sub, PITCH as usize, 1 + dx, 1 + dy),
                read_rgba8(full, PITCH as usize, 2 + dx, 2 + dy),
                "sub-region pixel mismatch at ({dx}, {dy})"
            );
        }
    }
}

#[test]
fn lavapipe_clear_uav_uint_and_float_buffers_and_rwtexture2d() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_clear_uav] SKIP: no Vulkan ICD available");
        return;
    };
    let dev_name = dev.adapter_info().device_name.clone();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const ID_BUF_UAV: u64 = 294_201;
    const ID_BUF_RB: u64 = 294_202;
    const ID_TEX_UINT: u64 = 294_203;
    const ID_TEX_UINT_RB: u64 = 294_204;
    const ID_TEX_FLOAT: u64 = 294_205;
    const ID_TEX_FLOAT_RB: u64 = 294_206;
    const ID_CS_OUT_BUF: u64 = 294_207;
    const ID_CS_OUT_RB: u64 = 294_208;
    const PSO_CS_READ_U4: u64 = 294_902;

    const TEX_W: u32 = 4;
    const TEX_H: u32 = 4;
    const ROW_PITCH: u32 = 256; // >= 4 * 16 = 64, 256-aligned

    let resources = [
        D3d12ExecResourceSpec {
            id: ID_BUF_UAV,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_BUF_RB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_TEX_UINT,
            kind: D3d12ExecResourceKind::Texture2D {
                width: TEX_W,
                height: TEX_H,
                mip_levels: 1,
                dxgi_format: 3, // R32G32B32A32_UINT
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_TEX_UINT_RB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(ROW_PITCH * TEX_H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_TEX_FLOAT,
            kind: D3d12ExecResourceKind::Texture2D {
                width: TEX_W,
                height: TEX_H,
                mip_levels: 1,
                dxgi_format: 2, // R32G32B32A32_FLOAT
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_TEX_FLOAT_RB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(ROW_PITCH * TEX_H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_CS_OUT_BUF,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_CS_OUT_RB,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: PSO_CS_READ_U4,
        cs_spirv: build_uav_img_uint4_read_cs_spv(),
        bindings: vec![
            D3d12ExecShaderBindingSpec {
                kind: 10, // StorageImage
                register: 0,
                space: 0,
                spirv_binding: 0,
            },
            D3d12ExecShaderBindingSpec {
                kind: 4, // StructUAV
                register: 1,
                space: 0,
                spirv_binding: 1,
            },
        ],
    };

    // Distinct uint4 containing an sNaN-shaped u32 lane (0x7F80_0001) to prove bit-exact clears.
    let distinct_u4: [u32; 4] = [0x7F80_0001, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
    let distinct_u4_bytes: Vec<u8> = distinct_u4.iter().flat_map(|w| w.to_le_bytes()).collect();
    let uniform_u32: u32 = 0xCAFE_BABE;
    let distinct_f4: [f32; 4] = [1.25, -2.5, 3.75, 0.0625];
    let distinct_f4_bits: [u32; 4] = distinct_f4.map(f32::to_bits);
    let distinct_f4_bytes: Vec<u8> = distinct_f4.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sub_f4: [f32; 4] = [0.125, 2.5, -8.0, 1.0];
    let sub_f4_bits: [u32; 4] = sub_f4.map(f32::to_bits);

    let cs_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: 0,
            kind: 10,
            stages: 0x0000_0020, // VK_SHADER_STAGE_COMPUTE_BIT
            payload: D3d12ExecResolvedBinding::StorageImage {
                resource_id: ID_TEX_UINT,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                view_dimension: 4,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: 1,
            kind: 4,
            stages: 0x0000_0020, // VK_SHADER_STAGE_COMPUTE_BIT
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: ID_CS_OUT_BUF,
                offset: 0,
                size: 16,
            },
        },
    ];

    let cmds = vec![
        // Zero-init UAV buffer, then clear three distinct slices:
        // [16..48): distinct uint4 (staging copy fallback)
        // [64..80): uniform uint (vkCmdFillBuffer fast path)
        // [96..128): distinct float4 (staging copy fallback)
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_BUF_UAV,
            dst_offset: 0,
            num_bytes: 256,
            pattern: vec![0, 0, 0, 0],
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_BUF_UAV,
            dst_offset: 16,
            num_bytes: 32,
            pattern: distinct_u4_bytes.clone(),
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_BUF_UAV,
            dst_offset: 64,
            num_bytes: 16,
            pattern: uniform_u32.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_BUF_UAV,
            dst_offset: 96,
            num_bytes: 32,
            pattern: distinct_f4_bytes.clone(),
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_BUF_RB,
            dst_offset: 0,
            src_id: ID_BUF_UAV,
            src_offset: 0,
            num_bytes: 256,
        },
        // Pre-bind RWTexture2D in compute shader to ensure STORAGE_BIT upgrade + GENERAL layout.
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_READ_U4,
            bindings: cs_bindings.clone(),
            x: 1,
            y: 1,
            z: 1,
        },
        // Clear RWTexture2D (R32G32B32A32_UINT) from GENERAL layout with distinct uint4 (incl. sNaN bits).
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX_UINT,
            mip_slice: 0,
            array_slice: 0,
            color_bits: distinct_u4,
            dst_box: None,
        },
        // Dispatch again: forces TRANSFER_DST_OPTIMAL -> GENERAL transition + barrier and reads cleared value!
        D3d12ExecCommand::Dispatch {
            pso_id: PSO_CS_READ_U4,
            bindings: cs_bindings,
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: ID_CS_OUT_RB,
            dst_offset: 0,
            src_id: ID_CS_OUT_BUF,
            src_offset: 0,
            num_bytes: 16,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_TEX_UINT_RB,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: TEX_W,
            height: TEX_H,
            src_tex_id: ID_TEX_UINT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Clear RWTexture2D (R32G32B32A32_FLOAT) full image + sub-box [1,1,0,2,2,1].
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX_FLOAT,
            mip_slice: 0,
            array_slice: 0,
            color_bits: distinct_f4_bits,
            dst_box: None,
        },
        D3d12ExecCommand::ClearTextureRegion {
            dst_id: ID_TEX_FLOAT,
            mip_slice: 0,
            array_slice: 0,
            color_bits: sub_f4_bits,
            dst_box: Some([1, 1, 0, 2, 2, 1]),
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_TEX_FLOAT_RB,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: TEX_W,
            height: TEX_H,
            src_tex_id: ID_TEX_FLOAT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[
                (ID_BUF_RB, 256),
                (ID_TEX_UINT_RB, usize::try_from(ROW_PITCH * TEX_H).unwrap()),
                (ID_TEX_FLOAT_RB, usize::try_from(ROW_PITCH * TEX_H).unwrap()),
                (ID_CS_OUT_RB, 256),
            ],
            &[],
            &[cs_pso],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("clear uav batch failed");

    // 1. Storage buffer exact bytes.
    let buf = find_rb(&res.readback_buffers, ID_BUF_RB);
    assert_eq!(&buf[0..16], &[0u8; 16]);
    assert_eq!(&buf[16..32], distinct_u4_bytes.as_slice());
    assert_eq!(&buf[32..48], distinct_u4_bytes.as_slice());
    assert_eq!(&buf[48..64], &[0u8; 16]);
    for chunk in buf[64..80].chunks_exact(4) {
        assert_eq!(chunk, &uniform_u32.to_le_bytes());
    }
    assert_eq!(&buf[80..96], &[0u8; 16]);
    assert_eq!(&buf[96..112], distinct_f4_bytes.as_slice());
    assert_eq!(&buf[112..128], distinct_f4_bytes.as_slice());
    assert_eq!(&buf[128..144], &[0u8; 16]);

    // 2. R32G32B32A32_UINT RWTexture2D direct copy-back (all 4x4 texels bit-exact).
    let tex_u = find_rb(&res.readback_buffers, ID_TEX_UINT_RB);
    for y in 0..TEX_H as usize {
        for x in 0..TEX_W as usize {
            let off = y * ROW_PITCH as usize + x * 16;
            assert_eq!(
                &tex_u[off..off + 16],
                distinct_u4_bytes.as_slice(),
                "uint4 texel mismatch at ({x}, {y}) on {dev_name}"
            );
        }
    }

    // 3. Post-clear compute imageLoad readback from RWTexture2D -> storage buffer.
    let cs_out = find_rb(&res.readback_buffers, ID_CS_OUT_RB);
    assert_eq!(
        &cs_out[0..16],
        distinct_u4_bytes.as_slice(),
        "compute imageLoad mismatch after ClearTextureRegion on {dev_name}"
    );

    // 4. R32G32B32A32_FLOAT RWTexture2D full + sub-box [1..3, 1..3].
    let tex_f = find_rb(&res.readback_buffers, ID_TEX_FLOAT_RB);
    let sub_f4_bytes: Vec<u8> = sub_f4.iter().flat_map(|v| v.to_le_bytes()).collect();
    for y in 0..TEX_H as usize {
        for x in 0..TEX_W as usize {
            let off = y * ROW_PITCH as usize + x * 16;
            let expected = if (1..3).contains(&x) && (1..3).contains(&y) {
                sub_f4_bytes.as_slice()
            } else {
                distinct_f4_bytes.as_slice()
            };
            assert_eq!(
                &tex_f[off..off + 16],
                expected,
                "float4 texel mismatch at ({x}, {y}) on {dev_name}"
            );
        }
    }
    eprintln!("[e2e_clear_uav] PASS on {dev_name}: buffer + uint4/float4 RWTexture2D + compute round-trip exact");
}

#[test]
fn lavapipe_set_predication_equal_zero_and_inverted_modes() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_predication] SKIP: no Vulkan ICD available");
        return;
    };
    let dev_name = dev.adapter_info().device_name.clone();
    if !dev.supports_conditional_rendering() {
        eprintln!(
            "[e2e_predication] SKIP: {dev_name} does not expose VK_EXT_conditional_rendering"
        );
        return;
    }
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const W: u32 = 4;
    const H: u32 = 4;
    const PITCH: u32 = 256;

    const ID_PRED_BUF: u64 = 294_301;
    const ID_RT: u64 = 294_302;
    const ID_RB_SKIP_EQ0: u64 = 294_303;
    const ID_RB_DRAW_EQ0: u64 = 294_304;
    const ID_RB_SKIP_INV: u64 = 294_305;
    const ID_RB_DRAW_INV: u64 = 294_306;
    const ID_RB_HAZARD: u64 = 294_307;
    const PSO_BLUE: u64 = 294_903;
    const PSO_GREEN: u64 = 294_904;

    let resources = [
        D3d12ExecResourceSpec {
            id: ID_PRED_BUF,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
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
            id: ID_RB_SKIP_EQ0,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_DRAW_EQ0,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_SKIP_INV,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_DRAW_INV,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: ID_RB_HAZARD,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: u64::from(PITCH * H),
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let vs = build_fullscreen_vs_spv();
    let pso_blue = default_gfx_pso(
        PSO_BLUE,
        vs.clone(),
        build_solid_fs_spv([0.0, 0.0, 1.0, 1.0]),
        1,
    );
    let pso_green = default_gfx_pso(PSO_GREEN, vs, build_solid_fs_spv([0.0, 1.0, 0.0, 1.0]), 1);

    let cmds = vec![
        // Write predicate slots: offset 0 = 0, offset 16 = 1.
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_PRED_BUF,
            dst_offset: 0,
            num_bytes: 256,
            pattern: 0u32.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_PRED_BUF,
            dst_offset: 16,
            num_bytes: 16,
            pattern: 1u32.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(ID_RT, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        // Case 1: EQUAL_ZERO (0) with predicate=0 -> draw SKIPPED, stays red.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetPredication {
            buffer_res_id: ID_PRED_BUF,
            offset: 0,
            op: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BLUE,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SKIP_EQ0,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Case 2: EQUAL_ZERO (0) with predicate=1 -> draw EXECUTED, becomes green.
        D3d12ExecCommand::SetPredication {
            buffer_res_id: ID_PRED_BUF,
            offset: 16,
            op: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GREEN,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_DRAW_EQ0,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Case 3: NOT_EQUAL_ZERO / INVERTED (1) with predicate=1 -> draw SKIPPED, stays red.
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetPredication {
            buffer_res_id: ID_PRED_BUF,
            offset: 16,
            op: 1,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BLUE,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_SKIP_INV,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Case 4: NOT_EQUAL_ZERO / INVERTED (1) with predicate=0 -> draw EXECUTED, becomes green.
        D3d12ExecCommand::SetPredication {
            buffer_res_id: ID_PRED_BUF,
            offset: 0,
            op: 1,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_GREEN,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_DRAW_INV,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
        // Case 5: Overwrite offset 16 from 1 -> 0 in-batch, then EQUAL_ZERO draw must synchronize
        // via CONDITIONAL_RENDERING_READ_BIT_EXT barrier and skip the blue draw (stays red).
        D3d12ExecCommand::ClearRtv {
            resource_id: ID_RT,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [1.0, 0.0, 0.0, 1.0],
            rects: Vec::new(),
        },
        D3d12ExecCommand::FillBuffer {
            dst_id: ID_PRED_BUF,
            dst_offset: 16,
            num_bytes: 16,
            pattern: 0u32.to_le_bytes().to_vec(),
        },
        D3d12ExecCommand::SetPredication {
            buffer_res_id: ID_PRED_BUF,
            offset: 16,
            op: 0,
        },
        D3d12ExecCommand::DrawInstanced {
            pso_id: PSO_BLUE,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::SetPredication {
            buffer_res_id: 0,
            offset: 0,
            op: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: ID_RB_HAZARD,
            dst_offset: 0,
            row_pitch: PITCH,
            width: W,
            height: H,
            src_tex_id: ID_RT,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let rb_sz = usize::try_from(PITCH * H).unwrap();
    let res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[
                (ID_RB_SKIP_EQ0, rb_sz),
                (ID_RB_DRAW_EQ0, rb_sz),
                (ID_RB_SKIP_INV, rb_sz),
                (ID_RB_DRAW_INV, rb_sz),
                (ID_RB_HAZARD, rb_sz),
            ],
            &[pso_blue, pso_green],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("predication batch failed");

    let px = |id: u64| read_rgba8(find_rb(&res.readback_buffers, id), PITCH as usize, 1, 1);
    assert_eq!(
        px(ID_RB_SKIP_EQ0),
        [255, 0, 0, 255],
        "EQUAL_ZERO pred=0 must skip"
    );
    assert_eq!(
        px(ID_RB_DRAW_EQ0),
        [0, 255, 0, 255],
        "EQUAL_ZERO pred=1 must draw"
    );
    assert_eq!(
        px(ID_RB_SKIP_INV),
        [255, 0, 0, 255],
        "INVERTED pred=1 must skip"
    );
    assert_eq!(
        px(ID_RB_DRAW_INV),
        [0, 255, 0, 255],
        "INVERTED pred=0 must draw"
    );
    assert_eq!(
        px(ID_RB_HAZARD),
        [255, 0, 0, 255],
        "in-batch FillBuffer(0) -> SetPredication barrier must skip"
    );
    eprintln!(
        "[e2e_predication] PASS on {dev_name}: EQUAL_ZERO + INVERTED + in-batch barrier verified"
    );
}
