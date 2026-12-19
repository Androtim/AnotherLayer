//! Live Vulkan 1.4 (`VK_KHR_ray_tracing_pipeline`) E2E verification on Mesa Lavapipe.
//!
//! Builds a 1-triangle BLAS + TLAS, compiles minimal pure-Rust SPIR-V 1.4
//! `RayGenerationKHR`, `MissKHR`, and `ClosestHitKHR` modules (zero dependency on `al-shader`),
//! packs the SBT using the device's live `shaderGroupHandleSize`,
//! `shaderGroupHandleAlignment`, and `shaderGroupBaseAlignment`, dispatches `TraceRays`
//! into an output storage buffer, and verifies exact hit and miss color values.
//!
//! Skips cleanly on headless CI runners without Vulkan or `VK_KHR_ray_tracing_pipeline`.

use al_rhi::d3d12_vk_exec::{
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs, D3d12ExecRtHitGroupSpec,
    D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12VkExecutor, SbtAlignment, SbtRecord,
};
use al_rhi::vulkan::VulkanDevice;

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_4: u32 = 0x0001_0400;

// SPIR-V opcodes (Khronos SPIR-V 1.4 + SPV_KHR_ray_tracing).
const OP_CAPABILITY: u16 = 17;
const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_TYPE_ACCEL_STRUCT_KHR: u16 = 5341;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_VARIABLE: u16 = 59;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_MUL: u16 = 132;
const OP_TRACE_RAY_KHR: u16 = 4445;

// SPIR-V constants.
const CAP_SHADER: u32 = 1;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_RAY_GEN_KHR: u32 = 5313;
const EXEC_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MISS_KHR: u32 = 5317;
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const BUILTIN_LAUNCH_ID_KHR: u32 = 5319;
const BUILTIN_LAUNCH_SIZE_KHR: u32 = 5320;

const HIT_COLOR_RGBA: u32 = 0xFF20_E040;
const MISS_COLOR_RGBA: u32 = 0xFFCC_4411;
const SENTINEL_INIT: u32 = 0xDEAD_BEEF;
const PAYLOAD_INIT: u32 = 0xBAD0_0000;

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

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(&mut self, opcode: u16, operands: &[u32]) {
        let word_count = (operands.len() as u32) + 1;
        self.words.push((word_count << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn emit_extension(&mut self, name: &str) {
        let ops = Self::encode_str(name);
        self.emit(OP_EXTENSION, &ops);
    }

    fn emit_entry_point(&mut self, exec_model: u32, func_id: u32, name: &str, interface: &[u32]) {
        let mut ops = Vec::with_capacity(2 + name.len() / 4 + 2 + interface.len());
        ops.push(exec_model);
        ops.push(func_id);
        ops.extend(Self::encode_str(name));
        ops.extend_from_slice(interface);
        self.emit(OP_ENTRY_POINT, &ops);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Builds a minimal SPIR-V 1.4 `RayGenerationKHR` shader that traces one ray per
/// `(LaunchIdKHR.x, LaunchIdKHR.y)` from `(x + 0.25, y + 0.25, 0.0)` toward `(0, 0, 1)`
/// and stores the resulting `u32` payload color into `out_buf.data[y * width + x]`.
fn build_raygen_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_launch_id = b.alloc_id();
    let var_launch_size = b.alloc_id();
    let var_payload = b.alloc_id();
    let var_tlas = b.alloc_id();
    let var_out_buf = b.alloc_id();

    b.emit_entry_point(
        EXEC_RAY_GEN_KHR,
        main_fn,
        "main",
        &[
            var_launch_id,
            var_launch_size,
            var_payload,
            var_tlas,
            var_out_buf,
        ],
    );

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ty_f32 = b.alloc_id();
    let ty_uvec3 = b.alloc_id();
    let ty_vec3 = b.alloc_id();
    let ty_as = b.alloc_id();
    let ty_rta_u32 = b.alloc_id();
    let ty_ssbo = b.alloc_id();

    let ptr_in_uvec3 = b.alloc_id();
    let ptr_payload = b.alloc_id();
    let ptr_uc_as = b.alloc_id();
    let ptr_ssbo = b.alloc_id();
    let ptr_ssbo_u32 = b.alloc_id();

    // Decorations.
    b.emit(
        OP_DECORATE,
        &[var_launch_id, DEC_BUILTIN, BUILTIN_LAUNCH_ID_KHR],
    );
    b.emit(
        OP_DECORATE,
        &[var_launch_size, DEC_BUILTIN, BUILTIN_LAUNCH_SIZE_KHR],
    );
    b.emit(OP_DECORATE, &[var_tlas, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[var_tlas, DEC_BINDING, 0]);
    b.emit(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    b.emit(OP_DECORATE, &[ty_ssbo, DEC_BLOCK]);
    b.emit(OP_MEMBER_DECORATE, &[ty_ssbo, 0, DEC_OFFSET, 0]);
    b.emit(OP_DECORATE, &[var_out_buf, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[var_out_buf, DEC_BINDING, 1]);

    // Types.
    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[ty_f32, 32]);
    b.emit(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    b.emit(OP_TYPE_VECTOR, &[ty_vec3, ty_f32, 3]);
    b.emit(OP_TYPE_ACCEL_STRUCT_KHR, &[ty_as]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    b.emit(OP_TYPE_STRUCT, &[ty_ssbo, ty_rta_u32]);
    b.emit(OP_TYPE_POINTER, &[ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    b.emit(OP_TYPE_POINTER, &[ptr_payload, SC_RAY_PAYLOAD_KHR, ty_u32]);
    b.emit(OP_TYPE_POINTER, &[ptr_uc_as, SC_UNIFORM_CONSTANT, ty_as]);
    b.emit(OP_TYPE_POINTER, &[ptr_ssbo, SC_STORAGE_BUFFER, ty_ssbo]);
    b.emit(OP_TYPE_POINTER, &[ptr_ssbo_u32, SC_STORAGE_BUFFER, ty_u32]);

    // Constants.
    let c_u32_0 = b.alloc_id();
    let c_u32_1 = b.alloc_id();
    let c_u32_mask = b.alloc_id();
    let c_payload_init = b.alloc_id();
    let c_f32_0 = b.alloc_id();
    let c_f32_025 = b.alloc_id();
    let c_f32_0001 = b.alloc_id();
    let c_f32_1 = b.alloc_id();
    let c_f32_100 = b.alloc_id();
    let c_ray_dir = b.alloc_id();

    b.emit(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
    b.emit(OP_CONSTANT, &[ty_u32, c_u32_mask, 0xFF]);
    b.emit(OP_CONSTANT, &[ty_u32, c_payload_init, PAYLOAD_INIT]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_0, 0.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_025, 0.25f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_0001, 0.001f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_1, 1.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[ty_f32, c_f32_100, 100.0f32.to_bits()]);
    b.emit(
        OP_CONSTANT_COMPOSITE,
        &[ty_vec3, c_ray_dir, c_f32_0, c_f32_0, c_f32_1],
    );

    // Module variables.
    b.emit(OP_VARIABLE, &[ptr_in_uvec3, var_launch_id, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_in_uvec3, var_launch_size, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_payload, var_payload, SC_RAY_PAYLOAD_KHR]);
    b.emit(OP_VARIABLE, &[ptr_uc_as, var_tlas, SC_UNIFORM_CONSTANT]);
    b.emit(OP_VARIABLE, &[ptr_ssbo, var_out_buf, SC_STORAGE_BUFFER]);

    // Entry function body.
    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    let entry_lbl = b.alloc_id();
    b.emit(OP_LABEL, &[entry_lbl]);

    let lid = b.alloc_id();
    let lsz = b.alloc_id();
    let lid_x = b.alloc_id();
    let lid_y = b.alloc_id();
    let lsz_x = b.alloc_id();
    let fx = b.alloc_id();
    let fy = b.alloc_id();
    let ox = b.alloc_id();
    let oy = b.alloc_id();
    let origin = b.alloc_id();
    let accel = b.alloc_id();
    let result_color = b.alloc_id();
    let row_off = b.alloc_id();
    let pix_idx = b.alloc_id();
    let dst_ptr = b.alloc_id();

    b.emit(OP_LOAD, &[ty_uvec3, lid, var_launch_id]);
    b.emit(OP_LOAD, &[ty_uvec3, lsz, var_launch_size]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lid_x, lid, 0]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lid_y, lid, 1]);
    b.emit(OP_COMPOSITE_EXTRACT, &[ty_u32, lsz_x, lsz, 0]);
    b.emit(OP_CONVERT_U_TO_F, &[ty_f32, fx, lid_x]);
    b.emit(OP_CONVERT_U_TO_F, &[ty_f32, fy, lid_y]);
    b.emit(OP_F_ADD, &[ty_f32, ox, fx, c_f32_025]);
    b.emit(OP_F_ADD, &[ty_f32, oy, fy, c_f32_025]);
    b.emit(OP_COMPOSITE_CONSTRUCT, &[ty_vec3, origin, ox, oy, c_f32_0]);

    b.emit(OP_STORE, &[var_payload, c_payload_init]);
    b.emit(OP_LOAD, &[ty_as, accel, var_tlas]);
    b.emit(
        OP_TRACE_RAY_KHR,
        &[
            accel,
            c_u32_0,
            c_u32_mask,
            c_u32_0,
            c_u32_0,
            c_u32_0,
            origin,
            c_f32_0001,
            c_ray_dir,
            c_f32_100,
            var_payload,
        ],
    );
    b.emit(OP_LOAD, &[ty_u32, result_color, var_payload]);
    b.emit(OP_I_MUL, &[ty_u32, row_off, lid_y, lsz_x]);
    b.emit(OP_I_ADD, &[ty_u32, pix_idx, row_off, lid_x]);
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_ssbo_u32, dst_ptr, var_out_buf, c_u32_0, pix_idx],
    );
    b.emit(OP_STORE, &[dst_ptr, result_color]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Builds a minimal SPIR-V 1.4 `ClosestHitKHR` or `MissKHR` shader that writes
/// a constant `u32` RGBA color into `IncomingRayPayloadKHR`.
fn build_payload_writer_spirv(exec_model: u32, color_rgba: u32) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.emit_extension("SPV_KHR_ray_tracing");
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);

    let main_fn = b.alloc_id();
    let var_payload = b.alloc_id();
    b.emit_entry_point(exec_model, main_fn, "main", &[var_payload]);

    let ty_void = b.alloc_id();
    let ty_fn = b.alloc_id();
    let ty_u32 = b.alloc_id();
    let ptr_payload = b.alloc_id();
    let c_color = b.alloc_id();

    b.emit(OP_TYPE_VOID, &[ty_void]);
    b.emit(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    b.emit(OP_TYPE_INT, &[ty_u32, 32, 0]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_payload, SC_INCOMING_RAY_PAYLOAD_KHR, ty_u32],
    );
    b.emit(OP_CONSTANT, &[ty_u32, c_color, color_rgba]);
    b.emit(
        OP_VARIABLE,
        &[ptr_payload, var_payload, SC_INCOMING_RAY_PAYLOAD_KHR],
    );

    b.emit(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    let entry_lbl = b.alloc_id();
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_STORE, &[var_payload, c_color]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

#[test]
fn e2e_vk_ray_tracing_pipeline_blas_tlas_sbt_output_buffer_live() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_rt_pipeline] skipped: no Vulkan device available");
        return;
    };
    let info = dev.adapter_info().clone();
    if !info.capabilities.ray_tracing_pipeline {
        eprintln!(
            "[e2e_rt_pipeline] skipped: device `{}` lacks VK_KHR_ray_tracing_pipeline",
            info.device_name
        );
        return;
    }

    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

    let rg_bindings = vec![
        D3d12ExecShaderBindingSpec {
            kind: 11, // AccelerationStructure
            register: 0,
            space: 0,
            spirv_binding: 0,
        },
        D3d12ExecShaderBindingSpec {
            kind: 4, // StructuredUav (StorageBuffer)
            register: 0,
            space: 0,
            spirv_binding: 1,
        },
    ];
    let pso_spec = D3d12ExecRtPsoSpec {
        id: 28401,
        shaders: vec![
            D3d12ExecRtShaderSpec {
                export_name: "RayGen".to_owned(),
                stage: D3d12ExecRtShaderStage::RayGeneration,
                spirv: build_raygen_spirv(),
                bindings: rg_bindings.clone(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "Miss".to_owned(),
                stage: D3d12ExecRtShaderStage::Miss,
                spirv: build_payload_writer_spirv(EXEC_MISS_KHR, MISS_COLOR_RGBA),
                bindings: Vec::new(),
            },
            D3d12ExecRtShaderSpec {
                export_name: "ClosestHit".to_owned(),
                stage: D3d12ExecRtShaderStage::ClosestHit,
                spirv: build_payload_writer_spirv(EXEC_CLOSEST_HIT_KHR, HIT_COLOR_RGBA),
                bindings: Vec::new(),
            },
        ],
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "TriHitGroup".to_owned(),
            group_type: 0,
            closest_hit_export: Some("ClosestHit".to_owned()),
            any_hit_export: None,
            intersection_export: None,
        }],
        max_recursion_depth: 1,
    };

    let handles = exec
        .ensure_rt_pso(&pso_spec)
        .expect("create VK_KHR_ray_tracing_pipeline PSO");
    let align = SbtAlignment::from_adapter_props(
        info.rt_shader_group_handle_size,
        info.rt_shader_group_handle_alignment,
        info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["RayGen"]),
        &[SbtRecord::handle_only(&handles["Miss"])],
        &[SbtRecord::handle_only(&handles["TriHitGroup"])],
        &[],
    )
    .expect("pack SBT buffer using device alignment props");

    // 1 triangle in z = 1.0 plane: (0,0,1), (2,0,1), (0,2,1).
    let verts: [f32; 9] = [0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 2.0, 1.0];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();

    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 1,
        vertex_offset: 0,
        vertex_count: 3,
        vertex_stride: 12,
        vertex_format: 6, // R32G32B32_FLOAT
        index_res_id: None,
        index_offset: 0,
        index_count: 0,
        index_format: 0,
        opaque: true,
    }];
    let blas_info = exec
        .query_rt_as_prebuild_info(false, &tri_spec, 0)
        .expect("BLAS prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild info");

    // Identity 3x4 row-major transform + mask 0xFF.
    let mut inst_bytes = [0u8; 64];
    for (i, val) in [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ]
    .iter()
    .enumerate()
    {
        inst_bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    inst_bytes[48..52].copy_from_slice(&(0xFFu32 << 24).to_le_bytes());

    let init_out: Vec<u8> = [SENTINEL_INIT; 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let sbt_buf_size = sbt_layout.total_bytes.max(256);

    let resources = vec![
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
                size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: blas_info
                    .scratch_data_size_bytes
                    .max(tlas_info.scratch_data_size_bytes)
                    .max(65536),
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 5,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 6,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: sbt_buf_size,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 7,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: rg_bindings[0].spirv_binding,
            kind: 11,
            stages: 0x0000_3F00,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: 3,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: rg_bindings[1].spirv_binding,
            kind: 4,
            stages: 0x0000_3F00,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 7,
                offset: 0,
                size: 16,
            },
        },
    ];

    let cmds = vec![
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 2,
            dst_offset: 0,
            scratch_res_id: 4,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
        },
        D3d12ExecCommand::BuildRaytracingAs {
            dst_res_id: 3,
            dst_offset: 0,
            scratch_res_id: 4,
            scratch_offset: 0,
            inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id: 5,
                instance_buf_offset: 0,
                instance_count: 1,
                instance_blas_targets: vec![(2, 0)],
            },
        },
        D3d12ExecCommand::TraceRays {
            pso_id: 28401,
            bindings: bindings.clone(),
            raygen: sbt_layout.raygen.to_dispatch_region(6),
            miss: sbt_layout.miss.to_dispatch_region(6),
            hit_group: sbt_layout.hit_group.to_dispatch_region(6),
            callable: sbt_layout.callable.to_dispatch_region(6),
            width: 2,
            height: 2,
            depth: 1,
        },
        // Zero-dimension dispatch must be a safe no-op.
        D3d12ExecCommand::TraceRays {
            pso_id: 28401,
            bindings,
            raygen: sbt_layout.raygen.to_dispatch_region(6),
            miss: sbt_layout.miss.to_dispatch_region(6),
            hit_group: sbt_layout.hit_group.to_dispatch_region(6),
            callable: sbt_layout.callable.to_dispatch_region(6),
            width: 0,
            height: 2,
            depth: 1,
        },
    ];

    let out = exec
        .execute_batch(
            &resources,
            &[
                (1, &vb_bytes),
                (5, &inst_bytes),
                (6, &sbt_bytes),
                (7, &init_out),
            ],
            &[(7, 16)],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("execute live VK_KHR_ray_tracing_pipeline batch");

    let raw = &out.readback_buffers[0].1;
    let px = [
        u32::from_le_bytes(raw[0..4].try_into().unwrap()),
        u32::from_le_bytes(raw[4..8].try_into().unwrap()),
        u32::from_le_bytes(raw[8..12].try_into().unwrap()),
        u32::from_le_bytes(raw[12..16].try_into().unwrap()),
    ];
    eprintln!(
        "[e2e_rt_pipeline] device=`{}` handle={} handle_align={} base_align={} sbt_bytes={} pixels=[{:#x}, {:#x}, {:#x}, {:#x}]",
        info.device_name,
        align.handle_size,
        align.handle_alignment,
        align.base_alignment,
        sbt_layout.total_bytes,
        px[0],
        px[1],
        px[2],
        px[3]
    );
    assert_eq!(px[0], HIT_COLOR_RGBA, "pixel (0,0) at (0.25,0.25) must hit");
    assert_eq!(px[1], HIT_COLOR_RGBA, "pixel (1,0) at (1.25,0.25) must hit");
    assert_eq!(px[2], HIT_COLOR_RGBA, "pixel (0,1) at (0.25,1.25) must hit");
    assert_eq!(
        px[3], MISS_COLOR_RGBA,
        "pixel (1,1) at (1.25,1.25) must miss"
    );
}
