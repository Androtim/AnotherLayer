//! Live Vulkan 1.4 multi-threaded concurrency, queue timeline stress, descriptor pool growth,
//! multi-rect clear, overlapping slice clear ordering, and aliasing barrier E2E verification
//! on Mesa Lavapipe.
//!
//! Skips cleanly on headless CI runners without a Vulkan ICD.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec,
    D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::oracle::CullMode;
use al_rhi::pso_cache::{
    AdaptiveDescriptorPoolManager, BlendMode, DescriptorPoolError, DescriptorPoolManagerConfig,
    PsoCache, PsoKey, VK_ERROR_FRAGMENTED_POOL, VK_ERROR_OUT_OF_POOL_MEMORY,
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
const SC_PRIVATE: u32 = 6;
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

const PS_BUF_BINDING: u32 = 100;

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

fn build_add_cs_spirv() -> Vec<u32> {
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
        b.emit(OP_CONSTANT, &[t_u32, c_add[i as usize], (i + 1) * 5]);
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

fn build_fullscreen_vs_spirv(z_depth: f32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let t_void = b.id();
    let t_fn = b.id();
    let t_i32 = b.id();
    let t_u32 = b.id();
    let t_f32 = b.id();
    let t_vec4 = b.id();
    let t_arr = b.id();
    let t_ptr_in_i32 = b.id();
    let t_ptr_out_vec4 = b.id();
    let t_ptr_arr = b.id();
    let t_ptr_f4_priv = b.id();
    let v_vid = b.id();
    let v_pos = b.id();
    let v_arr = b.id();
    let c_neg1 = b.id();
    let c_pos3 = b.id();
    let c_z = b.id();
    let c_one = b.id();
    let c_u3 = b.id();
    let c_p0 = b.id();
    let c_p1 = b.id();
    let c_p2 = b.id();
    let c_arr = b.id();
    let fn_main = b.id();
    let lbl = b.id();
    let vid = b.id();
    let p_elem = b.id();
    let out_pos = b.id();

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
    b.emit(OP_TYPE_POINTER, &[t_ptr_f4_priv, SC_PRIVATE, t_vec4]);

    b.emit(OP_CONSTANT, &[t_f32, c_neg1, (-1.0f32).to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_pos3, 3.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_z, z_depth.to_bits()]);
    b.emit(OP_CONSTANT, &[t_f32, c_one, 1.0f32.to_bits()]);
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[t_vec4, c_p0, c_neg1, c_neg1, c_z, c_one],
    );
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[t_vec4, c_p1, c_pos3, c_neg1, c_z, c_one],
    );
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[t_vec4, c_p2, c_neg1, c_pos3, c_z, c_one],
    );
    b.emit(OP_CONSTANT_COMPOSITE, &[t_arr, c_arr, c_p0, c_p1, c_p2]);

    b.emit(OP_VARIABLE, &[t_ptr_in_i32, v_vid, SC_INPUT]);
    b.emit(OP_VARIABLE, &[t_ptr_out_vec4, v_pos, SC_OUTPUT]);
    b.emit(OP_VARIABLE, &[t_ptr_arr, v_arr, SC_PRIVATE, c_arr]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[lbl]);
    b.emit(OP_LOAD, &[t_i32, vid, v_vid]);
    b.emit(OP_ACCESS_CHAIN, &[t_ptr_f4_priv, p_elem, v_arr, vid]);
    b.emit(OP_LOAD, &[t_vec4, out_pos, p_elem]);
    b.emit(OP_STORE, &[v_pos, out_pos]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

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

fn build_const_color_ps_spirv(rgba: [f32; 4]) -> Vec<u32> {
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
    b.emit_entry(EXEC_FRAGMENT, fn_main, "main", &[v_out]);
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

fn default_stencil() -> D3d12ExecStencilOpDesc {
    D3d12ExecStencilOpDesc {
        fail_op: 1,
        depth_fail_op: 1,
        pass_op: 1,
        func: 8,
    }
}

fn buf_spec(id: u64, size_bytes: u64, is_upload: bool, is_readback: bool) -> D3d12ExecResourceSpec {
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

#[test]
fn mt_pso_cache_descriptor_growth_and_timeline_stress_lavapipe() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_mt_stress] SKIP: no Vulkan ICD available");
        return;
    };
    let mut exec = D3d12VkExecutor::new(dev).expect("D3d12VkExecutor");
    let fence_id = 318_001u64;
    exec.create_fence(fence_id, 0).expect("create fence");

    let exec_mtx = Arc::new(Mutex::new(exec));
    let pso_cache = Arc::new(Mutex::new(PsoCache::<u64>::new(12).expect("pso cache")));
    let next_pool_h = Arc::new(AtomicU64::new(5000));
    let created_pools = Arc::new(Mutex::new(Vec::<u64>::new()));
    let pool_cfg = DescriptorPoolManagerConfig {
        frames_in_flight: 3,
        initial_sets_per_chunk: 8,
        growth_factor: 2,
        max_chunks_per_frame: 8,
        max_total_sets_per_frame: 256,
    };
    let pool_mgr = Arc::new(Mutex::new({
        let np = Arc::clone(&next_pool_h);
        let cp = Arc::clone(&created_pools);
        AdaptiveDescriptorPoolManager::new(pool_cfg, move |_| {
            let h = np.fetch_add(1, Ordering::Relaxed);
            cp.lock().unwrap_or_else(PoisonError::into_inner).push(h);
            Ok(h)
        })
        .expect("adaptive pool mgr")
    }));
    let fence_seq = Arc::new(AtomicU64::new(0));

    let cs_spirv = Arc::new(build_add_cs_spirv());
    let vs_spirv = Arc::new(build_fullscreen_vs_spirv(0.0));
    let ps_spirv = Arc::new(build_buffer_to_rgba_ps_spirv(PS_BUF_BINDING));

    let workers = 8usize;
    let iters_per_worker = 3usize;
    let mut handles = Vec::with_capacity(workers);

    for tid in 0..workers {
        let exec_mtx = Arc::clone(&exec_mtx);
        let pso_cache = Arc::clone(&pso_cache);
        let pool_mgr = Arc::clone(&pool_mgr);
        let next_pool_h = Arc::clone(&next_pool_h);
        let created_pools = Arc::clone(&created_pools);
        let fence_seq = Arc::clone(&fence_seq);
        let cs_spirv = Arc::clone(&cs_spirv);
        let vs_spirv = Arc::clone(&vs_spirv);
        let ps_spirv = Arc::clone(&ps_spirv);

        handles.push(thread::spawn(move || {
            for iter in 0..iters_per_worker {
                let job_idx = (tid * iters_per_worker + iter) as u64;
                let base_id = 10_000 + job_idx * 16;
                let src_buf = base_id + 1;
                let mid_buf = base_id + 2;
                let dst_buf = base_id + 3;
                let rt_tex = base_id + 4;
                let rb_tex_buf = base_id + 5;
                let rb_cmp_buf = base_id + 6;
                let cmp_pso_id = 80_000 + (tid as u64 % 3);
                let gfx_pso_id = 81_000 + (tid as u64 % 3);

                // Exercise concurrent PSO cache lookup/compile/eviction.
                {
                    let pkey = PsoKey {
                        vs_hash: 0x3180_0000 | (job_idx % 16),
                        fs_hash: 0x0000_0001 | ((tid as u64) % 4),
                        cull_mode: CullMode::None,
                        depth_test: false,
                        depth_write: false,
                        blend_mode: if iter % 2 == 0 {
                            BlendMode::Opaque
                        } else {
                            BlendMode::AlphaBlend
                        },
                        color_format: 37,
                        depth_format: 0,
                    };
                    let mut cache = pso_cache.lock().unwrap_or_else(PoisonError::into_inner);
                    let (&digest, _) = cache
                        .get_or_compile_with(pkey, |k| Ok(k.digest_fnv1a()), |_, _| {})
                        .expect("pso cache get_or_compile");
                    assert_eq!(digest, pkey.digest_fnv1a());
                }

                // Exercise adaptive descriptor pool chunk growth under injected exhaustion/fragmentation.
                {
                    let mut mgr = pool_mgr.lock().unwrap_or_else(PoisonError::into_inner);
                    if iter > 0 {
                        let _ = mgr.reclaim_completed_fences(u64::MAX, |_| {});
                        let _ = mgr.begin_frame(job_idx, u64::MAX);
                    }
                    let inject_frag = job_idx % 5 == 0;
                    let inject_oom = job_idx % 7 == 0;
                    let mut first = true;
                    let (handle, _) = mgr
                        .allocate_with_recovery(
                            2,
                            |h, _| {
                                if first && inject_frag {
                                    first = false;
                                    return Err(DescriptorPoolError::from_vk_result(
                                        VK_ERROR_FRAGMENTED_POOL,
                                        "mt_e2e_frag",
                                    ));
                                }
                                if first && inject_oom {
                                    first = false;
                                    return Err(DescriptorPoolError::from_vk_result(
                                        VK_ERROR_OUT_OF_POOL_MEMORY,
                                        "mt_e2e_oom",
                                    ));
                                }
                                Ok(h)
                            },
                            |_| {
                                let h = next_pool_h.fetch_add(1, Ordering::Relaxed);
                                created_pools
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner)
                                    .push(h);
                                Ok(h)
                            },
                        )
                        .expect("adaptive pool alloc");
                    assert!(handle >= 5000);
                }

                let in_vals = [
                    (tid as u32) * 10 + (iter as u32),
                    (tid as u32) * 10 + (iter as u32) + 1,
                    (tid as u32) * 10 + (iter as u32) + 2,
                    255 - 20, // +20 in compute shader -> 255 alpha
                ];
                let mut input_bytes = Vec::with_capacity(16);
                for v in in_vals {
                    input_bytes.extend_from_slice(&v.to_le_bytes());
                }

                let resources = [
                    buf_spec(src_buf, 16, true, false),
                    buf_spec(mid_buf, 16, false, false),
                    buf_spec(dst_buf, 16, false, false),
                    D3d12ExecResourceSpec {
                        id: rt_tex,
                        kind: D3d12ExecResourceKind::Texture2D {
                            width: 1,
                            height: 1,
                            mip_levels: 1,
                            dxgi_format: 28,
                            is_depth: false,
                            is_rtv: true,
                        },
                        placed_heap: None,
                    },
                    buf_spec(rb_tex_buf, 256, false, true),
                    buf_spec(rb_cmp_buf, 16, false, true),
                ];

                let cmp_pso = D3d12ExecComputePsoSpec {
                    id: cmp_pso_id,
                    cs_spirv: (*cs_spirv).clone(),
                    bindings: vec![
                        D3d12ExecShaderBindingSpec {
                            kind: 2,
                            register: 0,
                            space: 0,
                            spirv_binding: 0,
                        },
                        D3d12ExecShaderBindingSpec {
                            kind: 4,
                            register: 0,
                            space: 0,
                            spirv_binding: 1,
                        },
                    ],
                };
                let gfx_pso = D3d12ExecGraphicsPsoSpec {
                    id: gfx_pso_id,
                    vs_spirv: (*vs_spirv).clone(),
                    gs_spirv: None,
                    as_spirv: None,
                    ms_spirv: None,
                    ps_spirv: Some((*ps_spirv).clone()),
                    bindings: vec![D3d12ExecShaderBindingSpec {
                        kind: 2,
                        register: 0,
                        space: 0,
                        spirv_binding: PS_BUF_BINDING,
                    }],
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
                    front_stencil: default_stencil(),
                    back_stencil: default_stencil(),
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

                // Acquire a strictly monotonic 3-step timeline sequence under executor lock
                // so cross-thread submissions never regress the shared timeline semaphore.
                let (read_cmp, read_px) = {
                    let mut ex = exec_mtx.lock().unwrap_or_else(PoisonError::into_inner);
                    let f1 = fence_seq.fetch_add(1, Ordering::Relaxed) + 1;
                    let f2 = fence_seq.fetch_add(1, Ordering::Relaxed) + 1;
                    let f3 = fence_seq.fetch_add(1, Ordering::Relaxed) + 1;

                    // 1. Copy queue: upload -> mid_buf, signal f1.
                    ex.execute_batch_on_queue(
                        D3d12ExecQueueKind::Copy,
                        &resources,
                        &[(src_buf, &input_bytes)],
                        &[],
                        &[],
                        &[],
                        &[D3d12ExecCommand::CopyBufferRegion {
                            dst_id: mid_buf,
                            dst_offset: 0,
                            src_id: src_buf,
                            src_offset: 0,
                            num_bytes: 16,
                        }],
                        &[],
                        &[(fence_id, f1)],
                        false,
                        None,
                    )
                    .expect("copy submit");

                    // 2. Compute queue: wait f1, add [5,10,15,20], signal f2.
                    ex.execute_batch_on_queue(
                        D3d12ExecQueueKind::Compute,
                        &[],
                        &[],
                        &[],
                        &[],
                        &[cmp_pso],
                        &[
                            D3d12ExecCommand::Dispatch {
                                pso_id: cmp_pso_id,
                                x: 1,
                                y: 1,
                                z: 1,
                                bindings: vec![
                                    D3d12ExecBoundSlot {
                                        kind: 2,
                                        spirv_binding: 0,
                                        stages: 0x0000_0020,
                                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                                            resource_id: mid_buf,
                                            offset: 0,
                                            size: 16,
                                        },
                                    },
                                    D3d12ExecBoundSlot {
                                        kind: 4,
                                        spirv_binding: 1,
                                        stages: 0x0000_0020,
                                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                                            resource_id: dst_buf,
                                            offset: 0,
                                            size: 16,
                                        },
                                    },
                                ],
                            },
                            D3d12ExecCommand::CopyBufferRegion {
                                dst_id: rb_cmp_buf,
                                dst_offset: 0,
                                src_id: dst_buf,
                                src_offset: 0,
                                num_bytes: 16,
                            },
                        ],
                        &[(fence_id, f1)],
                        &[(fence_id, f2)],
                        false,
                        None,
                    )
                    .expect("compute submit");

                    // 3. Direct queue: wait f2, draw via ExecuteBundle secondary command buffer
                    //    (verifies recursive BatchDescriptorPoolBudget sizing!), readback pixel.
                    let bundle_cmds = vec![D3d12ExecCommand::DrawInstanced {
                        pso_id: gfx_pso_id,
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                        bindings: vec![D3d12ExecBoundSlot {
                            kind: 2,
                            spirv_binding: PS_BUF_BINDING,
                            stages: 0x0000_0010,
                            payload: D3d12ExecResolvedBinding::StorageBuffer {
                                resource_id: dst_buf,
                                offset: 0,
                                size: 16,
                            },
                        }],
                    }];
                    let res = ex
                        .execute_batch_on_queue(
                            D3d12ExecQueueKind::Direct,
                            &[],
                            &[],
                            &[(rb_cmp_buf, 16), (rb_tex_buf, 4)],
                            &[gfx_pso],
                            &[],
                            &[
                                D3d12ExecCommand::ClearRtv {
                                    resource_id: rt_tex,
                                    mip_slice: 0,
                                    first_array_slice: 0,
                                    array_size: 1,
                                    color: [0.0, 0.0, 0.0, 1.0],
                                    rects: Vec::new(),
                                },
                                D3d12ExecCommand::SetRenderTargets {
                                    rtvs: vec![D3d12ExecRenderTarget::mip(rt_tex, 0)],
                                    dsv: None,
                                },
                                D3d12ExecCommand::SetViewports(vec![[
                                    0.0, 0.0, 1.0, 1.0, 0.0, 1.0,
                                ]]),
                                D3d12ExecCommand::SetScissors(vec![[0, 0, 1, 1]]),
                                D3d12ExecCommand::ExecuteBundle(bundle_cmds),
                                D3d12ExecCommand::CopyTextureToBuffer {
                                    dst_buf_id: rb_tex_buf,
                                    dst_offset: 0,
                                    row_pitch: 256,
                                    width: 1,
                                    height: 1,
                                    src_tex_id: rt_tex,
                                    src_mip: 0,
                                    src_array_slice: 0,
                                },
                            ],
                            &[(fence_id, f2)],
                            &[(fence_id, f3)],
                            true,
                            None,
                        )
                        .expect("direct bundle submit");
                    let cmp_bytes = res.readback_buffers[0].1.clone();
                    let px_bytes = res.readback_buffers[1].1.clone();
                    (cmp_bytes, px_bytes)
                };

                let expected = [
                    in_vals[0] + 5,
                    in_vals[1] + 10,
                    in_vals[2] + 15,
                    in_vals[3] + 20,
                ];
                for i in 0..4usize {
                    let got = u32::from_le_bytes(read_cmp[i * 4..i * 4 + 4].try_into().unwrap());
                    assert_eq!(
                        got, expected[i],
                        "tid={tid} iter={iter} lane={i} compute mismatch"
                    );
                    assert_eq!(
                        u32::from(read_px[i]),
                        expected[i],
                        "tid={tid} iter={iter} ch={i} pixel mismatch"
                    );
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("worker panicked");
    }

    // Check zero leaked submissions/destroys/slabs after all threads finish.
    let mut ex = exec_mtx.lock().unwrap_or_else(PoisonError::into_inner);
    let last_fence = fence_seq.load(Ordering::Relaxed);
    ex.fence_wait_cpu(fence_id, last_fence)
        .expect("wait last fence");
    let ring = ex.ring_retirement_stats();
    assert_eq!(ring.pending_submits, 0, "pending_submits must drain to 0");
    assert_eq!(
        ring.deferred_shared_submits, 0,
        "deferred_shared_submits must drain to 0"
    );
    assert_eq!(
        ring.pending_res_destroys, 0,
        "pending_res_destroys must be 0"
    );

    let pso_st = pso_cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .stats();
    assert!(pso_st.live_entries <= 12);
    assert!(pso_st.misses > 0);
    assert!(pso_st.evictions > 0);

    let mut mgr = pool_mgr.lock().unwrap_or_else(PoisonError::into_inner);
    let mgr_st = mgr.stats();
    assert!(mgr_st.fragmented_pool_recoveries > 0);
    assert!(mgr_st.out_of_pool_memory_recoveries > 0);
    let mut destroyed = Vec::new();
    mgr.drain_and_destroy_with(|h| destroyed.push(h));
    destroyed.sort_unstable();
    let mut created = created_pools
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    created.sort_unstable();
    assert_eq!(
        destroyed, created,
        "every grown pool chunk must be destroyed"
    );
    eprintln!(
        "[e2e_mt_stress] PASS: workers={workers} iters={iters_per_worker} last_fence={last_fence} frag_recov={} oom_recov={} pools={}",
        mgr_st.fragmented_pool_recoveries,
        mgr_st.out_of_pool_memory_recoveries,
        destroyed.len()
    );
}

#[test]
fn clear_rtv_dsv_multirect_full_mip_overlap_and_aliasing_lavapipe() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_clears] SKIP: no Vulkan ICD available");
        return;
    };
    let mut exec = D3d12VkExecutor::new(dev).expect("D3d12VkExecutor");

    let w = 16u32;
    let h = 16u32;
    let row_pitch = 256u32;
    let rb_size = u64::from(row_pitch * h);

    let rt_main = 1u64;
    let rb_main = 2u64;
    let rt_arr = 3u64;
    let rb_s0 = 4u64;
    let rb_s1 = 5u64;
    let dsv_tex = 6u64;

    let resources = [
        D3d12ExecResourceSpec {
            id: rt_main,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: 28, // R8G8B8A8_UNORM
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        buf_spec(rb_main, rb_size, false, true),
        D3d12ExecResourceSpec {
            id: rt_arr,
            kind: D3d12ExecResourceKind::Texture {
                dimension: 3, // TEX2D array
                width: w,
                height: h,
                depth_or_array_size: 2,
                mip_levels: 1,
                sample_count: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        buf_spec(rb_s0, rb_size, false, true),
        buf_spec(rb_s1, rb_size, false, true),
        D3d12ExecResourceSpec {
            id: dsv_tex,
            kind: D3d12ExecResourceKind::Texture2D {
                width: w,
                height: h,
                mip_levels: 1,
                dxgi_format: 20, // D32_FLOAT_S8X24_UINT
                is_depth: true,
                is_rtv: false,
            },
            placed_heap: None,
        },
    ];

    // 1. Multi-rect ClearRtv with 3 disjoint rects (2 clipped at edges) + 1 zero-area rect.
    let multi_rtv = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[(rb_main, rb_size as usize)],
            &[],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_main,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 1.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_main,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [1.0, 0.0, 0.0, 1.0],
                    rects: vec![
                        [-4, -4, 4, 4],   // clamps to [0, 0, 4, 4]
                        [6, 2, 10, 8],    // exact interior rect
                        [12, 10, 20, 18], // clamps to [12, 10, 16, 16]
                        [5, 5, 5, 10],    // zero-width degenerate rect (ignored)
                    ],
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_main,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: rt_main,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            &[],
            &[],
            true,
            None,
        )
        .expect("multi-rect ClearRtv");
    let px = &multi_rtv.readback_buffers[0].1;
    for y in 0..h {
        for x in 0..w {
            let off = (y * row_pitch + x * 4) as usize;
            let got = [px[off], px[off + 1], px[off + 2], px[off + 3]];
            let in_rect = (x < 4 && y < 4)
                || ((6..10).contains(&x) && (2..8).contains(&y))
                || (x >= 12 && y >= 10);
            let want = if in_rect {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 255]
            };
            assert_eq!(got, want, "multi-rect ClearRtv mismatch at ({x}, {y})");
        }
    }

    // 2. Full-mip rect ClearRtv folding ([[0, 0, w, h]]).
    let full_rect = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(rb_main, rb_size as usize)],
            &[],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_main,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 1.0, 0.0, 1.0],
                    rects: vec![[0, 0, w as i32, h as i32]],
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_main,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: rt_main,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            &[],
            &[],
            true,
            None,
        )
        .expect("full-mip rect ClearRtv");
    let px_full = &full_rect.readback_buffers[0].1;
    for y in 0..h {
        for x in 0..w {
            let off = (y * row_pitch + x * 4) as usize;
            assert_eq!(
                &px_full[off..off + 4],
                &[0, 255, 0, 255],
                "full-mip rect ClearRtv mismatch at ({x}, {y})"
            );
        }
    }

    // 3. Overlapping subresource pending clear ordering:
    //    slice 1 -> RED, then slices 0..2 -> CYAN. Both slices MUST end up CYAN.
    let overlap_res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(rb_s0, rb_size as usize), (rb_s1, rb_size as usize)],
            &[],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_arr,
                    mip_slice: 0,
                    first_array_slice: 1,
                    array_size: 1,
                    color: [1.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_arr,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 2,
                    color: [0.0, 1.0, 1.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_s0,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: rt_arr,
                    src_mip: 0,
                    src_array_slice: 0,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_s1,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: rt_arr,
                    src_mip: 0,
                    src_array_slice: 1,
                },
            ],
            &[],
            &[],
            true,
            None,
        )
        .expect("overlapping ClearRtv array slices");
    for (slice_idx, buf) in overlap_res.readback_buffers.iter().enumerate() {
        for y in 0..h {
            for x in 0..w {
                let off = (y * row_pitch + x * 4) as usize;
                assert_eq!(
                    &buf.1[off..off + 4],
                    &[0, 255, 255, 255],
                    "overlapping ClearRtv slice {slice_idx} stale pixel at ({x}, {y})"
                );
            }
        }
    }

    // 4. Multi-rect ClearDsv (depth + stencil) verified via depth-tested & stencil-tested draws.
    let ds_depth_pso = D3d12ExecGraphicsPsoSpec {
        id: 90_001,
        vs_spirv: build_fullscreen_vs_spirv(0.5),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(build_const_color_ps_spirv([0.0, 1.0, 0.0, 1.0])),
        bindings: Vec::new(),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: 3,
        cull_mode: 1,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: true,
        depth_write: false,
        depth_func: 2, // LESS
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
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [28; 8],
        dsv_format: 20, // D32_FLOAT_S8X24_UINT
    };
    let ds_depth_res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(rb_main, rb_size as usize)],
            &[ds_depth_pso],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_main,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_tex,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 3, // DEPTH | STENCIL
                    depth: 0.9,
                    stencil: 0,
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_tex,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 1, // DEPTH only multi-rect
                    depth: 0.1,
                    stencil: 0,
                    rects: vec![[0, 0, 6, h as i32], [10, 0, w as i32, h as i32]],
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(rt_main, 0)],
                    dsv: Some(D3d12ExecRenderTarget::mip(dsv_tex, 0)),
                },
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 90_001,
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                    bindings: Vec::new(),
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_main,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: rt_main,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            &[],
            &[],
            true,
            None,
        )
        .expect("multi-rect ClearDsv depth");
    let px_d = &ds_depth_res.readback_buffers[0].1;
    for y in 0..h {
        for x in 0..w {
            let off = (y * row_pitch + x * 4) as usize;
            let want = if (6..10).contains(&x) {
                [0, 255, 0, 255]
            } else {
                [0, 0, 0, 255]
            };
            assert_eq!(
                &px_d[off..off + 4],
                &want,
                "multi-rect ClearDsv depth mismatch at ({x}, {y})"
            );
        }
    }

    // 5. Stencil-only multi-rect ClearDsv verified via EQUAL stencil test (ref = 5).
    let ds_stencil_pso = D3d12ExecGraphicsPsoSpec {
        id: 90_002,
        vs_spirv: build_fullscreen_vs_spirv(0.5),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(build_const_color_ps_spirv([0.0, 0.0, 1.0, 1.0])),
        bindings: Vec::new(),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: 3,
        cull_mode: 1,
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: 8,
        depth_bounds_test_enable: false,
        stencil_enable: true,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0x00,
        front_stencil: D3d12ExecStencilOpDesc {
            fail_op: 1,
            depth_fail_op: 1,
            pass_op: 1,
            func: 3, // EQUAL
        },
        back_stencil: D3d12ExecStencilOpDesc {
            fail_op: 1,
            depth_fail_op: 1,
            pass_op: 1,
            func: 3, // EQUAL
        },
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
        dsv_format: 20,
    };
    let ds_stencil_res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(rb_main, rb_size as usize)],
            &[ds_stencil_pso],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_main,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_tex,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 2, // STENCIL only
                    depth: 1.0,
                    stencil: 0,
                    rects: Vec::new(),
                },
                D3d12ExecCommand::ClearDsv {
                    resource_id: dsv_tex,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    clear_flags: 2, // STENCIL only multi-rect
                    depth: 1.0,
                    stencil: 5,
                    rects: vec![[0, 0, w as i32, 4], [0, 12, w as i32, h as i32]],
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(rt_main, 0)],
                    dsv: Some(D3d12ExecRenderTarget::mip(dsv_tex, 0)),
                },
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, w as i32, h as i32]]),
                D3d12ExecCommand::SetStencilRef(5),
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 90_002,
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                    bindings: Vec::new(),
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_main,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: rt_main,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            &[],
            &[],
            true,
            None,
        )
        .expect("multi-rect ClearDsv stencil");
    let px_s = &ds_stencil_res.readback_buffers[0].1;
    for y in 0..h {
        for x in 0..w {
            let off = (y * row_pitch + x * 4) as usize;
            let want = if !(4..12).contains(&y) {
                [0, 0, 255, 255]
            } else {
                [0, 0, 0, 255]
            };
            assert_eq!(
                &px_s[off..off + 4],
                &want,
                "multi-rect ClearDsv stencil mismatch at ({x}, {y})"
            );
        }
    }

    // 6. AliasingBarrier discards obsolete queued clear and re-initializes cleanly.
    let alias_res = exec
        .execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[(rb_main, rb_size as usize)],
            &[],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_main,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [1.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::AliasingBarrier {
                    before_id: 0,
                    after_id: rt_main,
                },
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_main,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [1.0, 1.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_main,
                    dst_offset: 0,
                    row_pitch,
                    width: w,
                    height: h,
                    src_tex_id: rt_main,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ],
            &[],
            &[],
            true,
            None,
        )
        .expect("AliasingBarrier re-init");
    let px_a = &alias_res.readback_buffers[0].1;
    for y in 0..h {
        for x in 0..w {
            let off = (y * row_pitch + x * 4) as usize;
            assert_eq!(
                &px_a[off..off + 4],
                &[255, 255, 0, 255],
                "AliasingBarrier stale pixel at ({x}, {y})"
            );
        }
    }

    eprintln!("[e2e_clears] PASS: multi-rect RTV, full-mip fold, overlapping slice order, multi-rect DSV depth+stencil, aliasing discard");
}
