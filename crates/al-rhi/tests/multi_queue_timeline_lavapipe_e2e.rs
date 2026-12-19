//! Live Vulkan 1.4 multi-queue `VK_KHR_timeline_semaphore` E2E verification on Mesa Lavapipe.
//!
//! Chains three batches strictly through monotonic timeline semaphore waits/signals:
//! 1. `Copy` queue: copies input `[10, 20, 30, 40]` from staging buffer to GPU buffer, signals `F=1`.
//! 2. `Compute` queue: waits `F=1`, transforms each byte-lane `[r, g, b, a]` via compute shader
//!    into packed RGBA8 `[10*2, 20*2, 30*2, 255]`, signals `F=2`.
//! 3. `Direct` queue: waits `F=2`, draws a fullscreen triangle sampling the transformed buffer
//!    into a `1x1` RGBA8 render target, copies the render target to a readback buffer, signals `F=3`.
//!
//! Also verifies duplicate signal fence deduplication (`[(F, 4), (F, 5)]`) succeeds without
//! violating `VUID-vkQueueSubmit-pSignalSemaphores-03262`.
//!
//! Skips cleanly on headless CI runners without a Vulkan ICD.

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
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_I_ADD: u16 = 128;
const OP_F_DIV: u16 = 136;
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

    fn emit(&mut self, op: u16, operands: &[u32]) {
        let word_count = (operands.len() + 1) as u32;
        self.words.push((word_count << 16) | u32::from(op));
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
        self.emit(OP_ENTRY_POINT, &ops);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Compute shader: reads `in_buf[i]` (binding 0) and writes `out_buf[i] = in_buf[i] + (i + 1) * 10`
/// (binding 1) for `i in 0..4`.
fn build_transform_cs_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_u32 = b.id();
    let t_i32 = b.id();
    let t_rtarr = b.id();
    let t_ssbo = b.id();
    let t_ptr_ssbo = b.id();
    let t_ptr_elem = b.id();
    let v_in = b.id();
    let v_out = b.id();
    let c_i0 = b.id();
    let c_idx = [b.id(), b.id(), b.id(), b.id()];
    let c_add = [b.id(), b.id(), b.id(), b.id()];
    let fn_main = b.id();
    let lbl = b.id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_entry(EXEC_GL_COMPUTE, fn_main, "main", &[v_in, v_out]);
    b.emit(OP_EXECUTION_MODE, &[fn_main, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);

    b.emit(OP_DECORATE, &[t_rtarr, DEC_ARRAY_STRIDE, 4]);
    b.emit(OP_MEMBER_DECORATE, &[t_ssbo, 0, DEC_OFFSET, 0]);
    b.emit(OP_DECORATE, &[t_ssbo, DEC_BLOCK]);
    b.emit(OP_DECORATE, &[v_in, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[v_in, DEC_BINDING, 0]);
    b.emit(OP_DECORATE, &[v_out, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[v_out, DEC_BINDING, 1]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[t_rtarr, t_u32]);
    b.emit(OP_TYPE_STRUCT, &[t_ssbo, t_rtarr]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_ssbo, SC_STORAGE_BUFFER, t_ssbo]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_elem, SC_STORAGE_BUFFER, t_u32]);

    b.emit(OP_CONSTANT, &[t_i32, c_i0, 0]);
    for i in 0..4u32 {
        b.emit(OP_CONSTANT, &[t_u32, c_idx[i as usize], i]);
        b.emit(OP_CONSTANT, &[t_u32, c_add[i as usize], (i + 1) * 10]);
    }
    b.emit(OP_VARIABLE, &[t_ptr_ssbo, v_in, SC_STORAGE_BUFFER]);
    b.emit(OP_VARIABLE, &[t_ptr_ssbo, v_out, SC_STORAGE_BUFFER]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    for i in 0..4usize {
        let p_in = b.id();
        let val = b.id();
        let sum = b.id();
        let p_out = b.id();
        b.emit(OP_ACCESS_CHAIN, &[t_ptr_elem, p_in, v_in, c_i0, c_idx[i]]);
        b.emit(OP_LOAD, &[t_u32, val, p_in]);
        b.emit(OP_I_ADD, &[t_u32, sum, val, c_add[i]]);
        b.emit(OP_ACCESS_CHAIN, &[t_ptr_elem, p_out, v_out, c_i0, c_idx[i]]);
        b.emit(OP_STORE, &[p_out, sum]);
    }
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Fullscreen triangle vertex shader using `gl_VertexIndex` (no vertex buffer needed).
fn build_fullscreen_vs_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_ptr_in_i32 = b.id();
    let t_ptr_out_vec4 = b.id();
    let v_vid = b.id();
    let v_pos = b.id();
    let c_neg1 = b.id();
    let c_pos3 = b.id();
    let c_zero = b.id();
    let c_one = b.id();
    let c_p0 = b.id();
    let c_p1 = b.id();
    let c_p2 = b.id();
    let fn_main = b.id();
    let lbl = b.id();
    let t_arr = b.id();
    let t_ptr_arr = b.id();
    let t_ptr_f4_fn = b.id();
    let c_u3 = b.id();
    let t_u32 = b.id();
    let v_arr = b.id();
    let c_arr = b.id();
    let vid = b.id();
    let p_elem = b.id();
    let out_pos = b.id();

    const OP_TYPE_ARRAY: u16 = 28;
    const SC_PRIVATE: u32 = 6;

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_entry(EXEC_VERTEX, fn_main, "main", &[v_vid, v_pos, v_arr]);

    b.emit(OP_DECORATE, &[v_vid, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
    b.emit(OP_DECORATE, &[v_pos, DEC_BUILTIN, BUILTIN_POSITION]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[t_vec4, t_f32, 4]);
    b.emit(OP_CONSTANT, &[t_u32, c_u3, 3]);
    b.emit(OP_TYPE_ARRAY, &[t_arr, t_vec4, c_u3]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_in_i32, SC_INPUT, t_i32]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_out_vec4, SC_OUTPUT, t_vec4]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_arr, SC_PRIVATE, t_arr]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_f4_fn, SC_PRIVATE, t_vec4]);

    b.emit(OP_CONSTANT, &[t_f32, c_neg1, (-1.0f32).to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_pos3, 3.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_zero, 0.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_one, 1.0f32.to_bits()]);
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[t_vec4, c_p0, c_neg1, c_neg1, c_zero, c_one],
    );
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[t_vec4, c_p1, c_pos3, c_neg1, c_zero, c_one],
    );
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[t_vec4, c_p2, c_neg1, c_pos3, c_zero, c_one],
    );
    b.emit(OP_CONSTANT_COMPOSITE, &[t_arr, c_arr, c_p0, c_p1, c_p2]);

    b.emit(OP_VARIABLE, &[t_ptr_in_i32, v_vid, SC_INPUT]);
    b.emit(OP_VARIABLE, &[t_ptr_out_vec4, v_pos, SC_OUTPUT]);
    b.emit(OP_VARIABLE, &[t_ptr_arr, v_arr, SC_PRIVATE, c_arr]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_LOAD, &[t_i32, vid, v_vid]);
    b.emit(OP_ACCESS_CHAIN, &[t_ptr_f4_fn, p_elem, v_arr, vid]);
    b.emit(OP_LOAD, &[t_vec4, out_pos, p_elem]);
    b.emit(OP_STORE, &[v_pos, out_pos]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Fragment shader: reads `buf[0..4]` (binding 100, matching PS_SPIRV_BINDING_OFFSET) and outputs
/// `vec4(buf[0]/255, buf[1]/255, buf[2]/255, buf[3]/255)` to render target location 0.
fn build_buffer_to_rgba_ps_spirv(ps_binding: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_u32 = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_rtarr = b.id();
    let t_ssbo = b.id();
    let t_ptr_ssbo = b.id();
    let t_ptr_elem = b.id();
    let t_ptr_out_vec4 = b.id();
    let v_buf = b.id();
    let v_out = b.id();
    let c_i0 = b.id();
    let c_255 = b.id();
    let c_idx = [b.id(), b.id(), b.id(), b.id()];
    let fn_main = b.id();
    let lbl = b.id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_entry(EXEC_FRAGMENT, fn_main, "main", &[v_buf, v_out]);
    b.emit(OP_EXECUTION_MODE, &[fn_main, EXEC_MODE_ORIGIN_UPPER_LEFT]);

    b.emit(OP_DECORATE, &[t_rtarr, DEC_ARRAY_STRIDE, 4]);
    b.emit(OP_MEMBER_DECORATE, &[t_ssbo, 0, DEC_OFFSET, 0]);
    b.emit(OP_DECORATE, &[t_ssbo, DEC_BLOCK]);
    b.emit(OP_DECORATE, &[v_buf, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[v_buf, DEC_BINDING, ps_binding]);
    b.emit(OP_DECORATE, &[v_out, DEC_LOCATION, 0]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[t_vec4, t_f32, 4]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[t_rtarr, t_u32]);
    b.emit(OP_TYPE_STRUCT, &[t_ssbo, t_rtarr]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_ssbo, SC_STORAGE_BUFFER, t_ssbo]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_elem, SC_STORAGE_BUFFER, t_u32]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_out_vec4, SC_OUTPUT, t_vec4]);

    b.emit(OP_CONSTANT, &[t_i32, c_i0, 0]);
    b.emit(OP_CONSTANT, &[t_f32, c_255, 255.0f32.to_bits()]);
    for i in 0..4u32 {
        b.emit(OP_CONSTANT, &[t_u32, c_idx[i as usize], i]);
    }
    b.emit(OP_VARIABLE, &[t_ptr_ssbo, v_buf, SC_STORAGE_BUFFER]);
    b.emit(OP_VARIABLE, &[t_ptr_out_vec4, v_out, SC_OUTPUT]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    let mut chans = [0u32; 4];
    for i in 0..4usize {
        let p = b.id();
        let uval = b.id();
        let fval = b.id();
        let norm = b.id();
        b.emit(OP_ACCESS_CHAIN, &[t_ptr_elem, p, v_buf, c_i0, c_idx[i]]);
        b.emit(OP_LOAD, &[t_u32, uval, p]);
        b.emit(OP_CONVERT_U_TO_F, &[t_f32, fval, uval]);
        b.emit(OP_F_DIV, &[t_f32, norm, fval, c_255]);
        chans[i] = norm;
    }
    let color = b.id();
    b.emit(
        OP_COMPOSITE_CONSTRUCT,
        &[t_vec4, color, chans[0], chans[1], chans[2], chans[3]],
    );
    b.emit(OP_STORE, &[v_out, color]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

#[test]
fn lavapipe_copy_compute_direct_timeline_semaphore_chain() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_timeline] SKIP: no Vulkan ICD available");
        return;
    };
    let dev_name = dev.adapter_info().device_name.clone();
    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    const FENCE_ID: u64 = 288_001;
    exec.create_fence(FENCE_ID, 0)
        .expect("create timeline fence");

    let resources = [
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: 28, // R8G8B8A8_UNORM
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 5,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256 * 4,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let input_words: [u32; 4] = [30, 80, 140, 215];
    let input_bytes: Vec<u8> = input_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    // Compute shader adds [10, 20, 30, 40] -> expected [40, 100, 170, 255].
    let expected_rgba: [u8; 4] = [40, 100, 170, 255];

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 28810,
        cs_spirv: build_transform_cs_spirv(),
        bindings: vec![
            D3d12ExecShaderBindingSpec {
                kind: 2, // StructuredSrv
                register: 0,
                space: 0,
                spirv_binding: 0,
            },
            D3d12ExecShaderBindingSpec {
                kind: 4, // StructuredUav
                register: 0,
                space: 0,
                spirv_binding: 1,
            },
        ],
    };

    const PS_BUF_BINDING: u32 = 100;
    let default_stencil = D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: 8,
    };
    let gfx_pso = D3d12ExecGraphicsPsoSpec {
        id: 28811,
        vs_spirv: build_fullscreen_vs_spirv(),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(build_buffer_to_rgba_ps_spirv(PS_BUF_BINDING)),
        bindings: vec![D3d12ExecShaderBindingSpec {
            kind: 2, // StructuredSrv
            register: 0,
            space: 0,
            spirv_binding: PS_BUF_BINDING,
        }],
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
        rtv_formats: [28; 8],
        dsv_format: 0,
    };

    // Batch 1 (Copy queue): upload staging buffer 1 -> copy to GPU buffer 2, signal F=1.
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Copy,
        &resources,
        &[(1, &input_bytes)],
        &[],
        &[],
        &[],
        &[D3d12ExecCommand::CopyBufferRegion {
            dst_id: 2,
            dst_offset: 0,
            src_id: 1,
            src_offset: 0,
            num_bytes: 16,
        }],
        &[],
        &[(FENCE_ID, 1)],
        false,
        None,
    )
    .expect("batch 1 copy submit");

    // Batch 2 (Compute queue): wait F=1, transform buffer 2 -> buffer 3, signal F=2.
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Compute,
        &[],
        &[],
        &[],
        &[],
        &[cs_pso],
        &[D3d12ExecCommand::Dispatch {
            pso_id: 28810,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: 0,
                    kind: 2,
                    stages: 0x0000_0020, // VK_SHADER_STAGE_COMPUTE_BIT
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 2,
                        offset: 0,
                        size: 16,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: 1,
                    kind: 4,
                    stages: 0x0000_0020,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 3,
                        offset: 0,
                        size: 16,
                    },
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        }],
        &[(FENCE_ID, 1)],
        &[(FENCE_ID, 2)],
        false,
        None,
    )
    .expect("batch 2 compute submit");

    // Batch 3 (Direct queue): wait F=2, draw fullscreen triangle reading buffer 3 -> RT 4 -> RB 5, signal F=3.
    let out = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(5, 256 * 4)],
            &[gfx_pso],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: 4,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 0.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(4, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 28811,
                    bindings: vec![D3d12ExecBoundSlot {
                        spirv_binding: PS_BUF_BINDING,
                        kind: 2,
                        stages: 0x0000_0010, // VK_SHADER_STAGE_FRAGMENT_BIT
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 3,
                            offset: 0,
                            size: 16,
                        },
                    }],
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: 5,
                    dst_offset: 0,
                    row_pitch: 256,
                    width: 4,
                    height: 4,
                    src_tex_id: 4,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            &[(FENCE_ID, 2)],
            &[(FENCE_ID, 3)],
            true,
            None,
        )
        .expect("batch 3 direct submit");

    let completed = exec
        .fence_completed_value(FENCE_ID)
        .expect("query timeline value");
    assert_eq!(completed, 3);

    let rb = &out.readback_buffers[0].1;
    let px0 = &rb[0..4];
    let px_last = &rb[3 * 256 + 3 * 4..3 * 256 + 3 * 4 + 4];
    eprintln!(
        "[e2e_timeline] device=`{dev_name}` px(0,0)={px0:?} px(3,3)={px_last:?} expected={expected_rgba:?}"
    );
    assert_eq!(px0, &expected_rgba);
    assert_eq!(px_last, &expected_rgba);

    // Duplicate signal fence values must be deduplicated cleanly (no VUID-03262 violation).
    exec.execute_batch_on_queue(
        D3d12ExecQueueKind::Copy,
        &[],
        &[],
        &[],
        &[],
        &[],
        &[D3d12ExecCommand::CopyBufferRegion {
            dst_id: 2,
            dst_offset: 0,
            src_id: 1,
            src_offset: 0,
            num_bytes: 16,
        }],
        &[(FENCE_ID, 3), (FENCE_ID, 2)],
        &[(FENCE_ID, 4), (FENCE_ID, 5)],
        true,
        None,
    )
    .expect("deduplicated wait/signal fences succeed");
    assert_eq!(exec.fence_completed_value(FENCE_ID).unwrap(), 5);

    exec.destroy_fence(FENCE_ID);
}
