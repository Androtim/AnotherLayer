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
    pack_sbt_buffer, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage,
    D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec, D3d12VkExecutor, SbtAlignment,
    SbtRecord, VkTraceRaysIndirectCommandKHR,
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

fn build_dxil_lib66_all_rt_stages_e2e_dxbc() -> Vec<u8> {
    use al_shader::{
        build_dxbc_container, wrap_bitcode_as_dxil_chunk, BitcodeWriter, DxbcProgramStage,
    };

    const BLOCKINFO_BLOCK_ID: u32 = 0;
    const MODULE_BLOCK_ID: u32 = 8;
    const TYPE_BLOCK_ID_NEW: u32 = 17;
    const CONSTANTS_BLOCK_ID: u32 = 11;
    const FUNCTION_BLOCK_ID: u32 = 12;
    const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
    const METADATA_BLOCK_ID: u32 = 15;

    const BLOCKINFO_CODE_SETBID: u32 = 1;
    const MODULE_CODE_VERSION: u32 = 1;
    const MODULE_CODE_FUNCTION: u32 = 8;

    const TYPE_CODE_NUMENTRY: u32 = 1;
    const TYPE_CODE_VOID: u32 = 2;
    const TYPE_CODE_FLOAT: u32 = 3;
    const TYPE_CODE_INTEGER: u32 = 7;
    const TYPE_CODE_POINTER: u32 = 8;
    const TYPE_CODE_STRUCT_NAME: u32 = 19;
    const TYPE_CODE_STRUCT_NAMED: u32 = 20;
    const TYPE_CODE_FUNCTION: u32 = 21;

    const CST_CODE_SETTYPE: u32 = 1;
    const CST_CODE_INTEGER: u32 = 4;
    const CST_CODE_FLOAT: u32 = 6;

    const VST_CODE_ENTRY: u32 = 1;

    const METADATA_STRING: u32 = 1;
    const METADATA_VALUE: u32 = 2;
    const METADATA_NODE: u32 = 3;
    const METADATA_NAME: u32 = 4;
    const METADATA_NAMED_NODE: u32 = 10;

    const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
    const FUNC_CODE_INST_BINOP: u32 = 2;
    const FUNC_CODE_INST_RET: u32 = 10;
    const FUNC_CODE_INST_BR: u32 = 11;
    const FUNC_CODE_INST_ALLOCA: u32 = 19;
    const FUNC_CODE_INST_LOAD: u32 = 20;
    const FUNC_CODE_INST_CMP2: u32 = 28;
    const FUNC_CODE_INST_VSELECT: u32 = 29;
    const FUNC_CODE_INST_CALL: u32 = 34;
    const FUNC_CODE_INST_GEP: u32 = 43;
    const FUNC_CODE_INST_STORE: u32 = 44;

    const DXOP_CREATE_HANDLE: i64 = 57;
    const DXOP_RAW_BUFFER_STORE: i64 = 140;
    const DXOP_DISPATCH_RAYS_INDEX: i64 = 145;
    const DXOP_WORLD_RAY_ORIGIN: i64 = 147;
    const DXOP_IGNORE_HIT: i64 = 155;
    const DXOP_ACCEPT_HIT_AND_END_SEARCH: i64 = 156;
    const DXOP_TRACE_RAY: i64 = 157;
    const DXOP_CALL_SHADER: i64 = 159;

    let encode_signed_vbr = |v: i64| -> u64 {
        if v >= 0 {
            (v as u64) << 1
        } else {
            ((-v) as u64) << 1 | 1
        }
    };
    let write_str_rec = |w: &mut BitcodeWriter, abw: u32, code: u32, s: &str| {
        let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
        w.write_unabbrev(abw, code, &ops);
    };

    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..=21)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[22]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5: Handle
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 6: Payload { f32 }
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Attrib");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1]); // 7: Attrib { f32, f32 }
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.CallData");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 8: CallData { f32 }
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 9: Payload*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 10: Attrib*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[8, 0]); // 11: CallData*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 12: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 9]); // 13: void (Payload*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 9, 10]); // 14: void (Payload*, Attrib*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 11]); // 15: void (CallData*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 3, 2, 2, 4]); // 16: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 3]); // 17: dispatchRaysIndex
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 3]); // 18: worldRayOrigin
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 5, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 9],
    ); // 19: traceRay
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 11]); // 20: callShader
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 1, 1, 1, 1, 3, 2]); // 21: rawBufferStore.f32
    w.end_subblock(4, tb);

    // Module functions (value IDs 0..=12)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 0, 0]); // 0: MyRayGen
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 0, 0]); // 1: MyMiss
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 0, 0]); // 2: MyClosestHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 0, 0]); // 3: MyAnyHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 0, 0]); // 4: MyCallable
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 5: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 6: dispatchRaysIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 7: worldRayOrigin
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 1, 0]); // 8: traceRay
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[20, 0, 1, 0]); // 9: callShader
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 10: ignoreHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 11: acceptHitAndEndSearch
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[21, 0, 1, 0]); // 12: rawBufferStore.f32

    // Global constants (value IDs 13..=45)
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_0 = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_1 = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_2 = 15usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_4 = 16usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let c_6 = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]);
    let c_7 = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]);
    let c_8 = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]);
    let c_9 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]);
    let c_10 = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]);
    let c_11 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]);
    let c_12 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(12)]);
    let c_16 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]);
    let c_mask_ff = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xFF)]);
    let c_op_create = 26usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE)],
    );
    let c_op_rbstore = 27usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_RAW_BUFFER_STORE)],
    );
    let c_op_dri = 28usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_DISPATCH_RAYS_INDEX)],
    );
    let c_op_wro = 29usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_WORLD_RAY_ORIGIN)],
    );
    let c_op_ign = 30usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_IGNORE_HIT)]);
    let c_op_acc = 31usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_ACCEPT_HIT_AND_END_SEARCH)],
    );
    let c_op_trace = 32usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_TRACE_RAY)]);
    let c_op_call = 33usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_CALL_SHADER)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let c_i8_0 = 34usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i8_1 = 35usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let c_b0 = 36usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let c_f0 = 37usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]);
    let c_f0001 = 38usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.001f32.to_bits())]);
    let c_f025 = 39usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.25f32.to_bits())]);
    let c_f1 = 40usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]);
    let c_f125 = 41usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.25f32.to_bits())]);
    let c_f100 = 42usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(100.0f32.to_bits())]);
    let c_f_hit = 43usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.0f32.to_bits())]);
    let c_f_miss = 44usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(5.0f32.to_bits())]);
    let c_f_call = 45usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(7.0f32.to_bits())]);
    w.end_subblock(4, cb);
    let base_local = 46usize;

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "MyRayGen"),
        (1, "MyMiss"),
        (2, "MyClosestHit"),
        (3, "MyAnyHit"),
        (4, "MyCallable"),
        (5, "dx.op.createHandle"),
        (6, "dx.op.dispatchRaysIndex"),
        (7, "dx.op.worldRayOrigin"),
        (8, "dx.op.traceRay"),
        (9, "dx.op.callShader"),
        (10, "dx.op.ignoreHit"),
        (11, "dx.op.acceptHitAndEndSearch"),
        (12, "dx.op.rawBufferStore.f32"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    // Metadata
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "lib"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_6 as u64]); // md 1: 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // md 2: lib_6_6

    // !dx.resources: SRV t0 = TLAS (shape=16), UAV u0 = RWByteAddressBuffer (shape=11)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_0 as u64]); // md 3: 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_1 as u64]); // md 4: 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_16 as u64]); // md 5: 16 (RTAS)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_11 as u64]); // md 6: 11 (RawBuffer)
    w.write_unabbrev(4, METADATA_NODE, &[4, 0, 0, 4, 4, 5, 6]); // md 7: t0 TLAS
    w.write_unabbrev(4, METADATA_NODE, &[4, 0, 0, 4, 4, 4, 7]); // md 8: u0 RWByteAddressBuffer
    w.write_unabbrev(4, METADATA_NODE, &[8]); // md 9: srvs
    w.write_unabbrev(4, METADATA_NODE, &[9]); // md 10: uavs
    w.write_unabbrev(4, METADATA_NODE, &[10, 11, 0, 0]); // md 11: resources

    // ShaderKind tag = 8
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_8 as u64]); // md 12: tag 8
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_7 as u64]); // md 13: RayGen (7)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_11 as u64]); // md 14: Miss (11)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_10 as u64]); // md 15: ClosestHit (10)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_9 as u64]); // md 16: AnyHit (9)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_12 as u64]); // md 17: Callable (12)

    // Props (md 18..=22)
    w.write_unabbrev(4, METADATA_NODE, &[13, 14]); // md 18: RayGen
    w.write_unabbrev(4, METADATA_NODE, &[13, 15]); // md 19: Miss
    w.write_unabbrev(4, METADATA_NODE, &[13, 16]); // md 20: ClosestHit
    w.write_unabbrev(4, METADATA_NODE, &[13, 17]); // md 21: AnyHit
    w.write_unabbrev(4, METADATA_NODE, &[13, 18]); // md 22: Callable

    // Functions (md 23..=27)
    w.write_unabbrev(4, METADATA_VALUE, &[12, 0]); // md 23
    w.write_unabbrev(4, METADATA_VALUE, &[13, 1]); // md 24
    w.write_unabbrev(4, METADATA_VALUE, &[14, 2]); // md 25
    w.write_unabbrev(4, METADATA_VALUE, &[14, 3]); // md 26
    w.write_unabbrev(4, METADATA_VALUE, &[15, 4]); // md 27

    // Export names (md 28..=32)
    write_str_rec(&mut w, 4, METADATA_STRING, "MyRayGen"); // md 28
    write_str_rec(&mut w, 4, METADATA_STRING, "MyMiss"); // md 29
    write_str_rec(&mut w, 4, METADATA_STRING, "MyClosestHit"); // md 30
    write_str_rec(&mut w, 4, METADATA_STRING, "MyAnyHit"); // md 31
    write_str_rec(&mut w, 4, METADATA_STRING, "MyCallable"); // md 32

    // Entry point tuples (md 33..=37)
    w.write_unabbrev(4, METADATA_NODE, &[24, 29, 0, 12, 19]); // md 33
    w.write_unabbrev(4, METADATA_NODE, &[25, 30, 0, 0, 20]); // md 34
    w.write_unabbrev(4, METADATA_NODE, &[26, 31, 0, 0, 21]); // md 35
    w.write_unabbrev(4, METADATA_NODE, &[27, 32, 0, 0, 22]); // md 36
    w.write_unabbrev(4, METADATA_NODE, &[28, 33, 0, 0, 23]); // md 37

    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[11]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[33, 34, 35, 36, 37]);
    w.end_subblock(4, mdb);

    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };

    // 0: MyRayGen
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut cur = base_local;
        let payload = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[6, 2, c_1 as u64, 0]);
        cur += 1;
        let call_data = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[8, 2, c_1 as u64, 0]);
        cur += 1;
        let pl_gep = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 6, rel(cur, payload), rel(cur, c_0), rel(cur, c_0)],
        );
        cur += 1;
        let cd_gep = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 8, rel(cur, call_data), rel(cur, c_0), rel(cur, c_0)],
        );
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur, pl_gep), rel(cur, c_f0), 0, 0],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur, cd_gep), rel(cur, c_f0), 0, 0],
        );
        let tlas = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 5),
                rel(cur, c_op_create),
                rel(cur, c_i8_0),
                rel(cur, c_0),
                rel(cur, c_0),
                rel(cur, c_b0),
            ],
        );
        cur += 1;
        let uav = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 5),
                rel(cur, c_op_create),
                rel(cur, c_i8_1),
                rel(cur, c_0),
                rel(cur, c_0),
                rel(cur, c_b0),
            ],
        );
        cur += 1;
        let lid_x = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 6), rel(cur, c_op_dri), rel(cur, c_i8_0)],
        );
        cur += 1;
        let lid_y = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 6), rel(cur, c_op_dri), rel(cur, c_i8_1)],
        );
        cur += 1;
        let x_eq_0 = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CMP2,
            &[rel(cur, lid_x), rel(cur, c_0), 32],
        );
        cur += 1;
        let ox = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_VSELECT,
            &[rel(cur, c_f025), rel(cur, c_f125), rel(cur, x_eq_0)],
        );
        cur += 1;
        let y_eq_0 = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CMP2,
            &[rel(cur, lid_y), rel(cur, c_0), 32],
        );
        cur += 1;
        let oy = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_VSELECT,
            &[rel(cur, c_f025), rel(cur, c_f125), rel(cur, y_eq_0)],
        );
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 8),
                rel(cur, c_op_trace),
                rel(cur, tlas),
                rel(cur, c_0),
                rel(cur, c_mask_ff),
                rel(cur, c_0),
                rel(cur, c_0),
                rel(cur, c_0),
                rel(cur, ox),
                rel(cur, oy),
                rel(cur, c_f0),
                rel(cur, c_f0001),
                rel(cur, c_f0),
                rel(cur, c_f0),
                rel(cur, c_f1),
                rel(cur, c_f100),
                rel(cur, payload),
            ],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 9),
                rel(cur, c_op_call),
                rel(cur, c_0),
                rel(cur, call_data),
            ],
        );
        let p_val = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, pl_gep), 1, 0, 0]);
        cur += 1;
        let c_val = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, cd_gep), 1, 0, 0]);
        cur += 1;
        let total = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, p_val), rel(cur, c_val), 0], // FADD
        );
        cur += 1;
        let row_off = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, lid_y), rel(cur, c_2), 2], // MUL
        );
        cur += 1;
        let pix_idx = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, row_off), rel(cur, lid_x), 0], // ADD
        );
        cur += 1;
        let byte_off = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_BINOP,
            &[rel(cur, pix_idx), rel(cur, c_4), 2], // MUL
        );
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur, 12),
                rel(cur, c_op_rbstore),
                rel(cur, uav),
                rel(cur, byte_off),
                rel(cur, c_0),
                rel(cur, total),
                rel(cur, c_f0),
                rel(cur, c_f0),
                rel(cur, c_f0),
                rel(cur, c_i8_1),
                rel(cur, c_4),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 1: MyMiss -> writes 5.0 into IncomingRayPayloadKHR
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let arg0 = base_local;
        let cur = base_local + 1;
        let gep = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 6, rel(cur, arg0), rel(cur, c_0), rel(cur, c_0)],
        );
        let cur = cur + 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur, gep), rel(cur, c_f_miss), 0, 0],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 2: MyClosestHit -> writes 2.0 into IncomingRayPayloadKHR
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let arg0 = base_local;
        let cur = base_local + 2; // arg0=payload, arg1=attrib
        let gep = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 6, rel(cur, arg0), rel(cur, c_0), rel(cur, c_0)],
        );
        let cur = cur + 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur, gep), rel(cur, c_f_hit), 0, 0],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 3: MyAnyHit -> if WorldRayOrigin.y > 1.0 { IgnoreHit(); } else { AcceptHitAndEndSearch(); }
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[4]);
        let mut cur = base_local + 2; // arg0=payload, arg1=attrib
        let ray_y = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 7), rel(cur, c_op_wro), rel(cur, c_i8_1)],
        );
        cur += 1;
        let skip = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CMP2,
            &[rel(cur, ray_y), rel(cur, c_f1), 2], // FCMP_OGT
        );
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(cur, skip)]);
        // bb 1: IgnoreHit
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 10), rel(cur, c_op_ign)],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        // bb 2: AcceptHitAndEndSearch
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 11), rel(cur, c_op_acc)],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        // bb 3: merge
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 4: MyCallable -> writes 7.0 into IncomingCallableDataKHR
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let arg0 = base_local;
        let cur = base_local + 1;
        let gep = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_GEP,
            &[1, 8, rel(cur, arg0), rel(cur, c_0), rel(cur, c_0)],
        );
        let cur = cur + 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[rel(cur, gep), rel(cur, c_f_call), 0, 0],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Library, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn e2e_dxil_lib66_all_stages_to_vk_rt_pipeline_live() {
    use al_shader::{
        compile_dxil_library_entry_to_spirv, inspect_dxil_library_entries, DxbcBindingKind,
        ShaderStage, WaveTarget,
    };
    use std::collections::BTreeMap;

    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_dxil_rt_lib66] skipped: no Vulkan device available");
        return;
    };
    let info = dev.adapter_info().clone();
    if !info.capabilities.ray_tracing_pipeline {
        eprintln!(
            "[e2e_dxil_rt_lib66] skipped: device `{}` lacks VK_KHR_ray_tracing_pipeline",
            info.device_name
        );
        return;
    }

    let dxbc = build_dxil_lib66_all_rt_stages_e2e_dxbc();
    let entries = inspect_dxil_library_entries(&dxbc).expect("inspect DXIL lib_6_6 entries");
    assert_eq!(entries.len(), 5, "expected 5 DXR exports, got {entries:?}");

    let to_exec_kind = |k: DxbcBindingKind| -> u32 {
        match k {
            DxbcBindingKind::ConstantBuffer => 0,
            DxbcBindingKind::TextureSrv => 1,
            DxbcBindingKind::StructuredSrv => 2,
            DxbcBindingKind::Sampler => 3,
            DxbcBindingKind::StructuredUav => 4,
            DxbcBindingKind::BindlessTextureArray => 5,
            DxbcBindingKind::BindlessStorageBufferArray => 6,
            DxbcBindingKind::BindlessSamplerArray => 7,
            DxbcBindingKind::TextureSrvArray => 8,
            DxbcBindingKind::UavCounter => 9,
            DxbcBindingKind::StorageImage => 10,
            DxbcBindingKind::AccelerationStructure => 11,
            DxbcBindingKind::TexelBufferSrv => 12,
            DxbcBindingKind::TexelBufferUav => 13,
        }
    };

    let no_local = BTreeMap::new();
    let mut shaders = Vec::with_capacity(entries.len());
    let mut rg_bindings = Vec::new();
    for entry in &entries {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &dxbc,
            &entry.export_name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (info.vendor_id, info.device_id, info.driver_version),
            None,
        )
        .unwrap_or_else(|e| panic!("compile DXIL lib_6_6 export {}: {e}", entry.export_name));
        let stage = match entry.stage {
            ShaderStage::RayGeneration => D3d12ExecRtShaderStage::RayGeneration,
            ShaderStage::Miss => D3d12ExecRtShaderStage::Miss,
            ShaderStage::ClosestHit => D3d12ExecRtShaderStage::ClosestHit,
            ShaderStage::AnyHit => D3d12ExecRtShaderStage::AnyHit,
            ShaderStage::Intersection => D3d12ExecRtShaderStage::Intersection,
            ShaderStage::Callable => D3d12ExecRtShaderStage::Callable,
            other => panic!("unexpected DXIL RT export stage: {other:?}"),
        };
        let bindings: Vec<D3d12ExecShaderBindingSpec> = compiled
            .bindings
            .iter()
            .map(|b| D3d12ExecShaderBindingSpec {
                kind: to_exec_kind(b.kind),
                register: b.register,
                space: b.space,
                spirv_binding: b.spirv_binding,
            })
            .collect();
        if stage == D3d12ExecRtShaderStage::RayGeneration {
            rg_bindings = bindings.clone();
        }
        shaders.push(D3d12ExecRtShaderSpec {
            export_name: entry.export_name.clone(),
            stage,
            spirv: compiled.spirv.words,
            bindings,
        });
    }

    let pso_spec = D3d12ExecRtPsoSpec {
        id: 28702,
        shaders,
        hit_groups: vec![D3d12ExecRtHitGroupSpec {
            name: "TriHitGroup".to_owned(),
            group_type: 0,
            closest_hit_export: Some("MyClosestHit".to_owned()),
            any_hit_export: Some("MyAnyHit".to_owned()),
            intersection_export: None,
        }],
        max_recursion_depth: 1,
    };

    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");
    let handles = exec
        .ensure_rt_pso(&pso_spec)
        .expect("create VK_KHR_ray_tracing_pipeline PSO from DXIL lib_6_6");
    let align = SbtAlignment::from_adapter_props(
        info.rt_shader_group_handle_size,
        info.rt_shader_group_handle_alignment,
        info.rt_shader_group_base_alignment,
    );
    let (sbt_bytes, sbt_layout) = pack_sbt_buffer(
        align,
        SbtRecord::handle_only(&handles["MyRayGen"]),
        &[SbtRecord::handle_only(&handles["MyMiss"])],
        &[SbtRecord::handle_only(&handles["TriHitGroup"])],
        &[SbtRecord::handle_only(&handles["MyCallable"])],
    )
    .expect("pack SBT buffer with raygen/miss/hit_group/callable");

    // Non-opaque triangle in z = 1.0 plane so AnyHit executes on candidate intersections.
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
        opaque: false,
    }];
    let blas_info = exec
        .query_rt_as_prebuild_info(false, &tri_spec, 0)
        .expect("BLAS prebuild info");
    let tlas_info = exec
        .query_rt_as_prebuild_info(true, &[], 1)
        .expect("TLAS prebuild info");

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

    let init_out: Vec<u8> = [-1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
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

    let as_binding = rg_bindings
        .iter()
        .find(|b| b.kind == 11)
        .expect("RayGen must reflect TLAS binding");
    let uav_binding = rg_bindings
        .iter()
        .find(|b| b.kind == 4)
        .expect("RayGen must reflect u0 output buffer binding");

    let bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: as_binding.spirv_binding,
            kind: 11,
            stages: 0x0000_3F00,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: 3,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: uav_binding.spirv_binding,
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
            pso_id: 28702,
            bindings,
            raygen: sbt_layout.raygen.to_dispatch_region(6),
            miss: sbt_layout.miss.to_dispatch_region(6),
            hit_group: sbt_layout.hit_group.to_dispatch_region(6),
            callable: sbt_layout.callable.to_dispatch_region(6),
            width: 2,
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
        .expect("execute live DXIL lib_6_6 VK_KHR_ray_tracing_pipeline batch");

    let raw = &out.readback_buffers[0].1;
    let px = [
        f32::from_le_bytes(raw[0..4].try_into().unwrap()),
        f32::from_le_bytes(raw[4..8].try_into().unwrap()),
        f32::from_le_bytes(raw[8..12].try_into().unwrap()),
        f32::from_le_bytes(raw[12..16].try_into().unwrap()),
    ];
    eprintln!(
        "[e2e_dxil_rt_lib66] device=`{}` pixels={px:?} (expected [9.0, 9.0, 12.0, 12.0])",
        info.device_name
    );
    // Hit (2.0) + Callable (7.0) = 9.0; AnyHit IgnoreHit / Miss (5.0) + Callable (7.0) = 12.0.
    assert_eq!(px[0], 9.0, "pixel (0,0) hit + AnyHit accept + Callable");
    assert_eq!(px[1], 9.0, "pixel (1,0) hit + AnyHit accept + Callable");
    assert_eq!(px[2], 12.0, "pixel (0,1) AnyHit ignore -> Miss + Callable");
    assert_eq!(px[3], 12.0, "pixel (1,1) Miss + Callable");
}

/// Builds a minimal SPIR-V 1.4 compute shader that writes
/// `VkTraceRaysIndirectCommandKHR { width, height, depth }` into `binding = 0` (`uint[]`).
fn build_write_indirect_rt_args_cs_spirv(width: u32, height: u32, depth: u32) -> Vec<u32> {
    const OP_EXECUTION_MODE: u16 = 16;
    const EXEC_GL_COMPUTE: u32 = 5;
    const EXEC_MODE_LOCAL_SIZE: u32 = 17;

    let mut b = SpvBuilder::new();
    let t_void = b.alloc_id();
    let t_fn = b.alloc_id();
    let t_u32 = b.alloc_id();
    let t_i32 = b.alloc_id();
    let t_rtarr = b.alloc_id();
    let t_ssbo = b.alloc_id();
    let t_ptr_ssbo = b.alloc_id();
    let t_ptr_elem = b.alloc_id();
    let v_ssbo = b.alloc_id();
    let c_i0 = b.alloc_id();
    let c_u0 = b.alloc_id();
    let c_u1 = b.alloc_id();
    let c_u2 = b.alloc_id();
    let c_w = b.alloc_id();
    let c_h = b.alloc_id();
    let c_d = b.alloc_id();
    let fn_main = b.alloc_id();
    let entry_lbl = b.alloc_id();
    let p0 = b.alloc_id();
    let p1 = b.alloc_id();
    let p2 = b.alloc_id();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    b.emit_entry_point(EXEC_GL_COMPUTE, fn_main, "main", &[v_ssbo]);
    b.emit(OP_EXECUTION_MODE, &[fn_main, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);

    b.emit(OP_DECORATE, &[t_rtarr, DEC_ARRAY_STRIDE, 4]);
    b.emit(OP_MEMBER_DECORATE, &[t_ssbo, 0, DEC_OFFSET, 0]);
    b.emit(OP_DECORATE, &[t_ssbo, DEC_BLOCK]);
    b.emit(OP_DECORATE, &[v_ssbo, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[v_ssbo, DEC_BINDING, 0]);

    b.emit(OP_TYPE_VOID, &[t_void]);
    b.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[t_rtarr, t_u32]);
    b.emit(OP_TYPE_STRUCT, &[t_ssbo, t_rtarr]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_ssbo, SC_STORAGE_BUFFER, t_ssbo]);
    b.emit(OP_TYPE_POINTER, &[t_ptr_elem, SC_STORAGE_BUFFER, t_u32]);

    b.emit(OP_CONSTANT, &[t_i32, c_i0, 0]);
    b.emit(OP_CONSTANT, &[t_u32, c_u0, 0]);
    b.emit(OP_CONSTANT, &[t_u32, c_u1, 1]);
    b.emit(OP_CONSTANT, &[t_u32, c_u2, 2]);
    b.emit(OP_CONSTANT, &[t_u32, c_w, width]);
    b.emit(OP_CONSTANT, &[t_u32, c_h, height]);
    b.emit(OP_CONSTANT, &[t_u32, c_d, depth]);

    b.emit(OP_VARIABLE, &[t_ptr_ssbo, v_ssbo, SC_STORAGE_BUFFER]);

    b.emit(OP_FUNCTION, &[t_void, fn_main, 0, t_fn]);
    b.emit(OP_LABEL, &[entry_lbl]);
    b.emit(OP_ACCESS_CHAIN, &[t_ptr_elem, p0, v_ssbo, c_i0, c_u0]);
    b.emit(OP_STORE, &[p0, c_w]);
    b.emit(OP_ACCESS_CHAIN, &[t_ptr_elem, p1, v_ssbo, c_i0, c_u1]);
    b.emit(OP_STORE, &[p1, c_h]);
    b.emit(OP_ACCESS_CHAIN, &[t_ptr_elem, p2, v_ssbo, c_i0, c_u2]);
    b.emit(OP_STORE, &[p2, c_d]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);
    b.finish()
}

#[test]
fn lavapipe_dispatch_rays_indirect_from_compute_matches_hit_miss_pixels() {
    let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[e2e_rt_indirect] SKIP: no Vulkan ICD available");
        return;
    };
    let info = dev.adapter_info().clone();
    if !dev.supports_trace_rays_indirect() {
        eprintln!(
            "[e2e_rt_indirect] SKIP: adapter `{}` lacks rayTracingPipelineTraceRaysIndirect",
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
        id: 28801,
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

    let cs_pso = D3d12ExecComputePsoSpec {
        id: 28802,
        cs_spirv: build_write_indirect_rt_args_cs_spirv(2, 2, 1),
        bindings: vec![D3d12ExecShaderBindingSpec {
            kind: 4, // StructuredUav (StorageBuffer)
            register: 0,
            space: 0,
            spirv_binding: 0,
        }],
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
    .expect("pack SBT buffer");

    let verts: [f32; 9] = [0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 2.0, 1.0];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tri_spec = [D3d12ExecRtTriangleGeomSpec {
        vertex_res_id: 1,
        vertex_offset: 0,
        vertex_count: 3,
        vertex_stride: 12,
        vertex_format: 6,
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
    let zero_args = [0u8; std::mem::size_of::<VkTraceRaysIndirectCommandKHR>()];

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
                size_bytes: sbt_layout.total_bytes.max(256),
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
        D3d12ExecResourceSpec {
            id: 8,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let rt_bindings = vec![
        D3d12ExecBoundSlot {
            spirv_binding: 0,
            kind: 11,
            stages: 0x0000_3F00,
            payload: D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: 3,
                offset: 0,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: 1,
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
        // GPU compute shader writes VkTraceRaysIndirectCommandKHR { 2, 2, 1 } into buffer 8.
        D3d12ExecCommand::Dispatch {
            pso_id: 28802,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: 0,
                kind: 4,
                stages: 0x0000_0020, // VK_SHADER_STAGE_COMPUTE_BIT
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 8,
                    offset: 0,
                    size: 16,
                },
            }],
            x: 1,
            y: 1,
            z: 1,
        },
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
        D3d12ExecCommand::DispatchRaysIndirect {
            pso_id: 28801,
            bindings: rt_bindings.clone(),
            raygen: sbt_layout.raygen.to_dispatch_region(6),
            miss: sbt_layout.miss.to_dispatch_region(6),
            hit_group: sbt_layout.hit_group.to_dispatch_region(6),
            callable: sbt_layout.callable.to_dispatch_region(6),
            arg_buf_id: 8,
            arg_offset: 0,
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
                (8, &zero_args),
            ],
            &[(7, 16), (8, 12)],
            &[],
            &[cs_pso],
            &cmds,
            None,
        )
        .expect("execute live DispatchRaysIndirect batch");

    let args_rb = &out.readback_buffers[1].1;
    assert_eq!(u32::from_le_bytes(args_rb[0..4].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(args_rb[4..8].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(args_rb[8..12].try_into().unwrap()), 1);

    let raw = &out.readback_buffers[0].1;
    let px = [
        u32::from_le_bytes(raw[0..4].try_into().unwrap()),
        u32::from_le_bytes(raw[4..8].try_into().unwrap()),
        u32::from_le_bytes(raw[8..12].try_into().unwrap()),
        u32::from_le_bytes(raw[12..16].try_into().unwrap()),
    ];
    eprintln!(
        "[e2e_rt_indirect] device=`{}` pixels=[{:#x}, {:#x}, {:#x}, {:#x}]",
        info.device_name, px[0], px[1], px[2], px[3]
    );
    assert_eq!(px[0], HIT_COLOR_RGBA, "pixel (0,0) must hit");
    assert_eq!(px[1], HIT_COLOR_RGBA, "pixel (1,0) must hit");
    assert_eq!(px[2], HIT_COLOR_RGBA, "pixel (0,1) must hit");
    assert_eq!(px[3], MISS_COLOR_RGBA, "pixel (1,1) must miss");

    // Verify unaligned arg_offset is rejected safely without crashing.
    let bad_align_err = exec
        .execute_batch(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::DispatchRaysIndirect {
                pso_id: 28801,
                bindings: rt_bindings.clone(),
                raygen: sbt_layout.raygen.to_dispatch_region(6),
                miss: sbt_layout.miss.to_dispatch_region(6),
                hit_group: sbt_layout.hit_group.to_dispatch_region(6),
                callable: sbt_layout.callable.to_dispatch_region(6),
                arg_buf_id: 8,
                arg_offset: 2,
            }],
            None,
        )
        .expect_err("unaligned DispatchRaysIndirect arg_offset must fail");
    assert_eq!(bad_align_err.kind(), al_core::ErrorKind::InvalidInput);

    // Verify out-of-bounds arg_offset is rejected safely (even right after a failed batch).
    let oob_err = exec
        .execute_batch(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::DispatchRaysIndirect {
                pso_id: 28801,
                bindings: rt_bindings.clone(),
                raygen: sbt_layout.raygen.to_dispatch_region(6),
                miss: sbt_layout.miss.to_dispatch_region(6),
                hit_group: sbt_layout.hit_group.to_dispatch_region(6),
                callable: sbt_layout.callable.to_dispatch_region(6),
                arg_buf_id: 8,
                arg_offset: 252,
            }],
            None,
        )
        .expect_err("out-of-bounds DispatchRaysIndirect arg_offset must fail");
    assert_eq!(oob_err.kind(), al_core::ErrorKind::InvalidInput);

    // Verify integer-overflow arg_offset and missing argument buffer also return InvalidInput.
    let overflow_err = exec
        .execute_batch(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::DispatchRaysIndirect {
                pso_id: 28801,
                bindings: rt_bindings.clone(),
                raygen: sbt_layout.raygen.to_dispatch_region(6),
                miss: sbt_layout.miss.to_dispatch_region(6),
                hit_group: sbt_layout.hit_group.to_dispatch_region(6),
                callable: sbt_layout.callable.to_dispatch_region(6),
                arg_buf_id: 8,
                arg_offset: u64::MAX - 3,
            }],
            None,
        )
        .expect_err("overflow DispatchRaysIndirect arg_offset must fail");
    assert_eq!(overflow_err.kind(), al_core::ErrorKind::InvalidInput);

    let missing_buf_err = exec
        .execute_batch(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::DispatchRaysIndirect {
                pso_id: 28801,
                bindings: rt_bindings.clone(),
                raygen: sbt_layout.raygen.to_dispatch_region(6),
                miss: sbt_layout.miss.to_dispatch_region(6),
                hit_group: sbt_layout.hit_group.to_dispatch_region(6),
                callable: sbt_layout.callable.to_dispatch_region(6),
                arg_buf_id: 99_999,
                arg_offset: 0,
            }],
            None,
        )
        .expect_err("missing DispatchRaysIndirect argument buffer must fail");
    assert_eq!(missing_buf_err.kind(), al_core::ErrorKind::InvalidInput);

    // Verify the executor command buffer pool remains healthy after consecutive validation errors.
    let recovery_out = exec
        .execute_batch(
            &[],
            &[(7, &init_out)],
            &[(7, 16)],
            &[],
            &[],
            &[D3d12ExecCommand::DispatchRaysIndirect {
                pso_id: 28801,
                bindings: rt_bindings,
                raygen: sbt_layout.raygen.to_dispatch_region(6),
                miss: sbt_layout.miss.to_dispatch_region(6),
                hit_group: sbt_layout.hit_group.to_dispatch_region(6),
                callable: sbt_layout.callable.to_dispatch_region(6),
                arg_buf_id: 8,
                arg_offset: 0,
            }],
            None,
        )
        .expect("valid DispatchRaysIndirect must succeed after validation errors");
    let rec_raw = &recovery_out.readback_buffers[0].1;
    assert_eq!(
        u32::from_le_bytes(rec_raw[0..4].try_into().unwrap()),
        HIT_COLOR_RGBA
    );
    assert_eq!(
        u32::from_le_bytes(rec_raw[12..16].try_into().unwrap()),
        MISS_COLOR_RGBA
    );
}
