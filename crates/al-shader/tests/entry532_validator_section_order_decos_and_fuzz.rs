//! Entry #532 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (Khronos SPIR-V logical module section ordering
//!    and single `OpMemoryModel`):
//!    - Sections 1..10: `OpCapability`, `OpExtension`, `OpExtInstImport`, `OpMemoryModel`
//!      (exactly once), `OpEntryPoint` (at least one), `OpExecutionMode`/`OpExecutionModeId`,
//!      Debug (`OpString`, `OpSourceExtension`, `OpSource`, `OpSourceContinued`, `OpName`,
//!      `OpMemberName`, `OpModuleProcessed`), Annotations (`OpDecorate`, `OpMemberDecorate`,
//!      `OpDecorationGroup`, `OpGroupDecorate`, `OpGroupMemberDecorate`, `OpDecorateId`,
//!      `OpDecorateString`, `OpMemberDecorateString`), Types/Constants/Global `OpVariable`s
//!      (plus module-scope `OpUndef`), Functions (`OpFunction` .. `OpFunctionEnd`).
//! 2. Strengthened `validate_spirv` Rule B (decoration target and member-index hygiene):
//!    - `OpMemberDecorate` target must be `OpTypeStruct` with `member_index < field_count`.
//!    - `ArrayStride` target must be `OpTypeArray`, `OpTypeRuntimeArray`, or `OpTypePointer`
//!      with `stride > 0`.
//!    - `Block` / `BufferBlock` target must be `OpTypeStruct`.
//!    - `Binding` / `DescriptorSet` target must be a module-scope `OpVariable` (never
//!      `StorageClass::Function`, never a non-variable ID).
//!    - `Location` target must be an `Input`, `Output`, `RayPayloadKHR`,
//!      `IncomingRayPayloadKHR`, `CallableDataKHR`, `IncomingCallableDataKHR`, or
//!      `HitAttributeKHR` module-scope `OpVariable` (never `Function`/`Uniform`/`StorageBuffer`).
//! 3. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5`, and `lib_6_5`) including structs, nested arrays, cbuffers, wave ops,
//!    and atomics, asserting pre-opt valid, post-opt valid, double-opt byte-for-byte idempotent,
//!    and zero panics.

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header and opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_UNDEF: u16 = 1;
const OP_NAME: u16 = 5;
const OP_MEMBER_NAME: u16 = 6;
const OP_STRING: u16 = 7;
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMPORT: u16 = 11;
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
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_DECORATION_GROUP: u16 = 73;
const OP_GROUP_DECORATE: u16 = 74;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_MODULE_PROCESSED: u16 = 330;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_RAY_TRACING_KHR: u32 = 4479;

// Execution models and modes
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Storage classes
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;

// Decorations
const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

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

fn push_inst(buf: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    buf.push((wc << 16) | u32::from(op));
    buf.extend_from_slice(ops);
}

#[derive(Default)]
struct SectionBuilder {
    next_id: u32,
    caps: Vec<u32>,
    exts: Vec<u32>,
    ext_imports: Vec<u32>,
    mem_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    debug: Vec<u32>,
    annots: Vec<u32>,
    types_consts_globals: Vec<u32>,
    functions: Vec<u32>,
}

impl SectionBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            ..Default::default()
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn finish(self) -> Vec<u32> {
        let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, self.next_id, 0];
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.exts);
        out.extend_from_slice(&self.ext_imports);
        out.extend_from_slice(&self.mem_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.exec_modes);
        out.extend_from_slice(&self.debug);
        out.extend_from_slice(&self.annots);
        out.extend_from_slice(&self.types_consts_globals);
        out.extend_from_slice(&self.functions);
        out
    }
}

fn base_compute_module() -> (SectionBuilder, u32, u32, u32, u32) {
    let mut b = SectionBuilder::new();
    let entry_id = b.alloc();
    let t_void = b.alloc();
    let t_fn_void = b.alloc();
    let lbl = b.alloc();
    push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
    push_inst(&mut b.mem_model, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, entry_id];
    ep.extend(encode_str("main"));
    push_inst(&mut b.entry_points, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b.exec_modes,
        OP_EXECUTION_MODE,
        &[entry_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[t_void]);
    push_inst(
        &mut b.types_consts_globals,
        OP_TYPE_FUNCTION,
        &[t_fn_void, t_void],
    );
    (b, entry_id, t_void, t_fn_void, lbl)
}

fn emit_empty_fn(buf: &mut Vec<u32>, t_void: u32, fn_id: u32, t_fn_void: u32, lbl: u32) {
    push_inst(buf, OP_FUNCTION, &[t_void, fn_id, 0, t_fn_void]);
    push_inst(buf, OP_LABEL, &[lbl]);
    push_inst(buf, OP_RETURN, &[]);
    push_inst(buf, OP_FUNCTION_END, &[]);
}

fn assert_err_contains(res: Result<impl std::fmt::Debug, impl std::fmt::Display>, needle: &str) {
    let err = res.expect_err(&format!("expected error containing '{needle}'"));
    let msg = err.to_string();
    assert!(
        msg.contains(needle),
        "expected error containing '{needle}', got: {msg}"
    );
}

#[test]
fn entry532_rule_a_all_sections_ordered_valid() {
    let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
    let ext_id = b.alloc();
    let str_id = b.alloc();
    let t_f32 = b.alloc();
    let t_u32 = b.alloc();
    let c_len = b.alloc();
    let t_arr = b.alloc();
    let t_struct = b.alloc();
    let t_ptr_ubo = b.alloc();
    let var_ubo = b.alloc();
    let grp_id = b.alloc();
    let undef_global = b.alloc();
    let undef_local = b.alloc();

    let mut ext_ops = vec![ext_id];
    ext_ops.extend(encode_str("GLSL.std.450"));
    push_inst(&mut b.ext_imports, OP_EXT_INST_IMPORT, &ext_ops);

    let mut src_str = vec![str_id];
    src_str.extend(encode_str("main.hlsl"));
    push_inst(&mut b.debug, OP_STRING, &src_str);
    let mut name_ops = vec![entry_id];
    name_ops.extend(encode_str("main"));
    push_inst(&mut b.debug, OP_NAME, &name_ops);
    let mut mem_name_ops = vec![t_struct, 0];
    mem_name_ops.extend(encode_str("field0"));
    push_inst(&mut b.debug, OP_MEMBER_NAME, &mem_name_ops);
    let proc_ops = encode_str("al-shader");
    push_inst(&mut b.debug, OP_MODULE_PROCESSED, &proc_ops);

    push_inst(&mut b.annots, OP_DECORATION_GROUP, &[grp_id]);
    push_inst(&mut b.annots, OP_DECORATE, &[grp_id, DEC_DESCRIPTOR_SET, 0]);
    push_inst(&mut b.annots, OP_DECORATE, &[grp_id, DEC_BINDING, 2]);
    push_inst(&mut b.annots, OP_GROUP_DECORATE, &[grp_id, var_ubo]);
    push_inst(&mut b.annots, OP_DECORATE, &[t_arr, DEC_ARRAY_STRIDE, 4]);
    push_inst(&mut b.annots, OP_DECORATE, &[t_struct, DEC_BLOCK]);
    push_inst(
        &mut b.annots,
        OP_MEMBER_DECORATE,
        &[t_struct, 0, DEC_OFFSET, 0],
    );

    push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
    push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
    push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_len, 4]);
    push_inst(
        &mut b.types_consts_globals,
        OP_TYPE_ARRAY,
        &[t_arr, t_f32, c_len],
    );
    push_inst(
        &mut b.types_consts_globals,
        OP_TYPE_STRUCT,
        &[t_struct, t_arr],
    );
    push_inst(
        &mut b.types_consts_globals,
        OP_TYPE_POINTER,
        &[t_ptr_ubo, SC_UNIFORM, t_struct],
    );
    push_inst(
        &mut b.types_consts_globals,
        OP_VARIABLE,
        &[t_ptr_ubo, var_ubo, SC_UNIFORM],
    );
    push_inst(
        &mut b.types_consts_globals,
        OP_UNDEF,
        &[t_f32, undef_global],
    );

    push_inst(
        &mut b.functions,
        OP_FUNCTION,
        &[t_void, entry_id, 0, t_fn_void],
    );
    push_inst(&mut b.functions, OP_LABEL, &[lbl]);
    push_inst(&mut b.functions, OP_UNDEF, &[t_f32, undef_local]);
    push_inst(&mut b.functions, OP_RETURN, &[]);
    push_inst(&mut b.functions, OP_FUNCTION_END, &[]);

    let words = b.finish();
    validate_spirv(&words).expect("fully ordered SPIR-V module with all 10 sections must pass");
}

#[test]
fn entry532_rule_a_section_order_and_memory_model_rejections() {
    // 1. Missing OpMemoryModel
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        b.mem_model.clear();
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "missing required OpMemoryModel",
        );
    }

    // 2. Duplicate OpMemoryModel
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        push_inst(&mut b.mem_model, OP_MEMORY_MODEL, &[0, 1]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "exactly one OpMemoryModel");
    }

    // 3. Missing OpEntryPoint
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        b.entry_points.clear();
        b.exec_modes.clear();
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "at least one OpEntryPoint");
    }

    // 4. OpCapability after OpMemoryModel
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        push_inst(&mut b.mem_model, OP_CAPABILITY, &[CAP_SHADER]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpCapability (opcode 17, section 1) appears after section 4",
        );
    }

    // 5. OpExtension after OpExtInstImport
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let ext_id = b.alloc();
        let mut ext_ops = vec![ext_id];
        ext_ops.extend(encode_str("GLSL.std.450"));
        push_inst(&mut b.ext_imports, OP_EXT_INST_IMPORT, &ext_ops);
        let mut e = Vec::new();
        e.extend(encode_str("SPV_KHR_ray_query"));
        push_inst(&mut b.ext_imports, OP_EXTENSION, &e);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpExtension (opcode 10, section 2) appears after section 3",
        );
    }

    // 6. OpExtInstImport after OpMemoryModel
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let ext_id = b.alloc();
        let mut ext_ops = vec![ext_id];
        ext_ops.extend(encode_str("GLSL.std.450"));
        push_inst(&mut b.mem_model, OP_EXT_INST_IMPORT, &ext_ops);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpExtInstImport (opcode 11, section 3) appears after section 4",
        );
    }

    // 7. OpEntryPoint after OpType*
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let ep_words = std::mem::take(&mut b.entry_points);
        b.types_consts_globals.extend(ep_words);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpEntryPoint (opcode 15, section 5) appears after section 9",
        );
    }

    // 8. OpExecutionMode after Debug
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let mut name_ops = vec![entry_id];
        name_ops.extend(encode_str("main"));
        push_inst(&mut b.debug, OP_NAME, &name_ops);
        let em_words = std::mem::take(&mut b.exec_modes);
        b.debug.extend(em_words);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "OpExecutionMode/Id (opcode 16, section 6) appears after section 7",
        );
    }

    // 9. Debug (OpName) after Annotation (OpDecorate)
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_s = b.alloc();
        push_inst(&mut b.annots, OP_DECORATE, &[t_s, DEC_BLOCK]);
        let mut name_ops = vec![entry_id];
        name_ops.extend(encode_str("main"));
        push_inst(&mut b.annots, OP_NAME, &name_ops);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_STRUCT, &[t_s, t_f32]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "Debug (opcode 5, section 7) appears after section 8",
        );
    }

    // 10. OpDecorate after OpType*
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_s = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_STRUCT, &[t_s, t_f32]);
        push_inst(&mut b.types_consts_globals, OP_DECORATE, &[t_s, DEC_BLOCK]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "Annotation (opcode 71, section 8) appears after section 9",
        );
    }

    // 11. OpTypeInt inside OpFunction
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_i32 = b.alloc();
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(&mut b.functions, OP_TYPE_INT, &[t_i32, 32, 0]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "Type/Constant (opcode 21, section 9) cannot appear inside OpFunction",
        );
    }

    // 12. OpDecorate inside OpFunction
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_s = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_STRUCT, &[t_s, t_f32]);
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(&mut b.functions, OP_DECORATE, &[t_s, DEC_BLOCK]);
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "Annotation (opcode 71, section 8) cannot appear inside OpFunction",
        );
    }

    // 13. OpTypeInt, OpDecorate, global OpVariable, and OpUndef after OpFunctionEnd
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let extra = b.alloc();
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        push_inst(&mut b.functions, OP_TYPE_INT, &[extra, 32, 0]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "Type/Constant (opcode 21, section 9) appears after section 10",
        );
    }
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_s = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_STRUCT, &[t_s, t_f32]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        push_inst(&mut b.functions, OP_DECORATE, &[t_s, DEC_BLOCK]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "Annotation (opcode 71, section 8) appears after section 10",
        );
    }
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_ptr = b.alloc();
        let v = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr, SC_OUTPUT, t_f32],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        push_inst(&mut b.functions, OP_VARIABLE, &[t_ptr, v, SC_OUTPUT]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "Global Variable/Undef (opcode 59, section 9) appears after section 10",
        );
    }
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let u = b.alloc();
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        push_inst(&mut b.functions, OP_UNDEF, &[t_f32, u]);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "Global Variable/Undef (opcode 1, section 9) appears after section 10",
        );
    }
}

#[test]
fn entry532_rule_b_member_decorate_and_array_stride_hygiene() {
    // Positive: valid 2-field struct MemberDecorate + ArrayStride on Array, RuntimeArray, Pointer
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let c_len = b.alloc();
        let t_arr = b.alloc();
        let t_rt_arr = b.alloc();
        let t_ptr_ssbo_f32 = b.alloc();
        let t_struct = b.alloc();

        push_inst(&mut b.annots, OP_DECORATE, &[t_arr, DEC_ARRAY_STRIDE, 4]);
        push_inst(&mut b.annots, OP_DECORATE, &[t_rt_arr, DEC_ARRAY_STRIDE, 4]);
        push_inst(
            &mut b.annots,
            OP_DECORATE,
            &[t_ptr_ssbo_f32, DEC_ARRAY_STRIDE, 4],
        );
        push_inst(&mut b.annots, OP_DECORATE, &[t_struct, DEC_BLOCK]);
        push_inst(
            &mut b.annots,
            OP_MEMBER_DECORATE,
            &[t_struct, 0, DEC_OFFSET, 0],
        );
        push_inst(
            &mut b.annots,
            OP_MEMBER_DECORATE,
            &[t_struct, 1, DEC_OFFSET, 16],
        );

        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_len, 4]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_ARRAY,
            &[t_arr, t_f32, c_len],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[t_rt_arr, t_f32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_ssbo_f32, SC_STORAGE_BUFFER, t_f32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_STRUCT,
            &[t_struct, t_arr, t_rt_arr],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        validate_spirv(&b.finish()).expect("valid MemberDecorate and ArrayStride targets pass");
    }

    // Negative: OpMemberDecorate on non-struct target
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        push_inst(
            &mut b.annots,
            OP_MEMBER_DECORATE,
            &[t_f32, 0, DEC_OFFSET, 0],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "not a declared OpTypeStruct");
    }

    // Negative: OpMemberDecorate member index out of bounds
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_struct = b.alloc();
        push_inst(
            &mut b.annots,
            OP_MEMBER_DECORATE,
            &[t_struct, 0, DEC_OFFSET, 0],
        );
        push_inst(
            &mut b.annots,
            OP_MEMBER_DECORATE,
            &[t_struct, 2, DEC_OFFSET, 8],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_STRUCT,
            &[t_struct, t_f32, t_f32],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "member index 2 out of bounds");
    }

    // Negative: ArrayStride == 0
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let c_len = b.alloc();
        let t_arr = b.alloc();
        push_inst(&mut b.annots, OP_DECORATE, &[t_arr, DEC_ARRAY_STRIDE, 0]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_len, 4]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_ARRAY,
            &[t_arr, t_f32, c_len],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "ArrayStride");
    }

    // Negative: ArrayStride on non-array/non-pointer target
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        push_inst(&mut b.annots, OP_DECORATE, &[t_f32, DEC_ARRAY_STRIDE, 4]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(
            validate_spirv(&b.finish()),
            "must be OpTypeArray, OpTypeRuntimeArray, or OpTypePointer",
        );
    }
}

#[test]
fn entry532_rule_b_block_binding_set_and_location_hygiene() {
    // Negative: Block on non-struct
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        push_inst(&mut b.annots, OP_DECORATE, &[t_f32, DEC_BLOCK]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "Block/BufferBlock target");
    }

    // Negative: BufferBlock on non-struct
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let c_len = b.alloc();
        let t_arr = b.alloc();
        push_inst(&mut b.annots, OP_DECORATE, &[t_arr, DEC_BUFFER_BLOCK]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
        push_inst(&mut b.types_consts_globals, OP_CONSTANT, &[t_u32, c_len, 4]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_ARRAY,
            &[t_arr, t_f32, c_len],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "Block/BufferBlock target");
    }

    // Negative: Binding on Function variable
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_ptr_fn = b.alloc();
        let v_fn = b.alloc();
        push_inst(&mut b.annots, OP_DECORATE, &[v_fn, DEC_BINDING, 0]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_fn, SC_FUNCTION, t_f32],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(
            &mut b.functions,
            OP_VARIABLE,
            &[t_ptr_fn, v_fn, SC_FUNCTION],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "Binding target");
    }

    // Negative: DescriptorSet on Function variable via OpGroupDecorate
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_ptr_fn = b.alloc();
        let v_fn = b.alloc();
        let grp = b.alloc();
        push_inst(&mut b.annots, OP_DECORATION_GROUP, &[grp]);
        push_inst(&mut b.annots, OP_DECORATE, &[grp, DEC_DESCRIPTOR_SET, 0]);
        push_inst(&mut b.annots, OP_GROUP_DECORATE, &[grp, v_fn]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_fn, SC_FUNCTION, t_f32],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(
            &mut b.functions,
            OP_VARIABLE,
            &[t_ptr_fn, v_fn, SC_FUNCTION],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "DescriptorSet target");
    }

    // Negative: Binding and DescriptorSet on non-variable ID
    for (deco, name) in [
        (DEC_BINDING, "Binding"),
        (DEC_DESCRIPTOR_SET, "DescriptorSet"),
    ] {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        push_inst(&mut b.annots, OP_DECORATE, &[t_f32, deco, 0]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), &format!("{name} target"));
    }

    // Positive: Location on Input and Output in Fragment shader
    {
        let mut b = SectionBuilder::new();
        let entry_id = b.alloc();
        let t_void = b.alloc();
        let t_fn_void = b.alloc();
        let t_f32 = b.alloc();
        let t_v4 = b.alloc();
        let t_ptr_in = b.alloc();
        let t_ptr_out = b.alloc();
        let v_in = b.alloc();
        let v_out = b.alloc();
        let lbl = b.alloc();

        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
        push_inst(&mut b.mem_model, OP_MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![EXEC_MODEL_FRAGMENT, entry_id];
        ep.extend(encode_str("main"));
        ep.extend([v_in, v_out]);
        push_inst(&mut b.entry_points, OP_ENTRY_POINT, &ep);
        push_inst(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[entry_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
        );
        push_inst(&mut b.annots, OP_DECORATE, &[v_in, DEC_LOCATION, 0]);
        push_inst(&mut b.annots, OP_DECORATE, &[v_out, DEC_LOCATION, 0]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[t_void]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_fn_void, t_void],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v4, t_f32, 4],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_in, SC_INPUT, t_v4],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_out, SC_OUTPUT, t_v4],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_VARIABLE,
            &[t_ptr_in, v_in, SC_INPUT],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_VARIABLE,
            &[t_ptr_out, v_out, SC_OUTPUT],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        validate_spirv(&b.finish()).expect("Location on Input and Output vars must pass");
    }

    // Positive: Location on RayPayloadKHR
    {
        let mut b = SectionBuilder::new();
        let entry_id = b.alloc();
        let t_void = b.alloc();
        let t_fn_void = b.alloc();
        let t_f32 = b.alloc();
        let t_v4 = b.alloc();
        let t_ptr_payload = b.alloc();
        let v_payload = b.alloc();
        let lbl = b.alloc();

        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
        push_inst(&mut b.caps, OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
        push_inst(
            &mut b.exts,
            OP_EXTENSION,
            &encode_str("SPV_KHR_ray_tracing"),
        );
        push_inst(&mut b.mem_model, OP_MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![EXEC_MODEL_RAY_GENERATION_KHR, entry_id];
        ep.extend(encode_str("main"));
        ep.push(v_payload);
        push_inst(&mut b.entry_points, OP_ENTRY_POINT, &ep);
        push_inst(&mut b.annots, OP_DECORATE, &[v_payload, DEC_LOCATION, 0]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[t_void]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[t_fn_void, t_void],
        );
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[t_v4, t_f32, 4],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_payload, SC_RAY_PAYLOAD_KHR, t_v4],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_VARIABLE,
            &[t_ptr_payload, v_payload, SC_RAY_PAYLOAD_KHR],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        validate_spirv(&b.finish()).expect("Location on RayPayloadKHR var must pass");
    }

    // Negative: Location on Uniform variable
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_struct = b.alloc();
        let t_ptr_ubo = b.alloc();
        let v_ubo = b.alloc();
        push_inst(&mut b.annots, OP_DECORATE, &[t_struct, DEC_BLOCK]);
        push_inst(
            &mut b.annots,
            OP_MEMBER_DECORATE,
            &[t_struct, 0, DEC_OFFSET, 0],
        );
        push_inst(&mut b.annots, OP_DECORATE, &[v_ubo, DEC_DESCRIPTOR_SET, 0]);
        push_inst(&mut b.annots, OP_DECORATE, &[v_ubo, DEC_BINDING, 0]);
        push_inst(&mut b.annots, OP_DECORATE, &[v_ubo, DEC_LOCATION, 0]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_STRUCT,
            &[t_struct, t_f32],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_ubo, SC_UNIFORM, t_struct],
        );
        push_inst(
            &mut b.types_consts_globals,
            OP_VARIABLE,
            &[t_ptr_ubo, v_ubo, SC_UNIFORM],
        );
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "Location target");
    }

    // Negative: Location on Function variable
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        let t_ptr_fn = b.alloc();
        let v_fn = b.alloc();
        push_inst(&mut b.annots, OP_DECORATE, &[v_fn, DEC_LOCATION, 0]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_POINTER,
            &[t_ptr_fn, SC_FUNCTION, t_f32],
        );
        push_inst(
            &mut b.functions,
            OP_FUNCTION,
            &[t_void, entry_id, 0, t_fn_void],
        );
        push_inst(&mut b.functions, OP_LABEL, &[lbl]);
        push_inst(
            &mut b.functions,
            OP_VARIABLE,
            &[t_ptr_fn, v_fn, SC_FUNCTION],
        );
        push_inst(&mut b.functions, OP_RETURN, &[]);
        push_inst(&mut b.functions, OP_FUNCTION_END, &[]);
        assert_err_contains(validate_spirv(&b.finish()), "Location target");
    }

    // Negative: Location on non-variable ID
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = base_compute_module();
        let t_f32 = b.alloc();
        push_inst(&mut b.annots, OP_DECORATE, &[t_f32, DEC_LOCATION, 0]);
        push_inst(&mut b.types_consts_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
        emit_empty_fn(&mut b.functions, t_void, entry_id, t_fn_void, lbl);
        assert_err_contains(validate_spirv(&b.finish()), "Location target");
    }
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }

    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + ((self.next_u64() as u32) % ((hi - lo) as u32)) as i32
    }
}

fn compile_and_check_spv(src: &str, entry: &str, profile: &str, label: &str) {
    let source_name = format!("{label}.hlsl");
    let opts = HlslCompileOptions {
        entry_point: entry,
        target: profile,
        source_name: &source_name,
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("{label} ({profile}) compile failed: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} ({profile}) pre-opt validate_spirv failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({profile}) opt1 failed: {e}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("{label} ({profile}) post-opt validate_spirv failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({profile}) opt2 failed: {e}"));
    assert_eq!(
        opt1, opt2,
        "{label} ({profile}) double-opt was not byte-for-byte idempotent"
    );
}

fn gen_struct_array_cbuffer_wave_body(rng: &mut Rng, seed_expr: &str, with_atomic: bool) -> String {
    let arr_idx = rng.range(0, 3);
    let mat_idx = rng.range(0, 2);
    let shift = rng.range(1, 5);
    let mul = rng.range(2, 9);
    let wave_expr = match rng.pick(4) {
        0 => "WaveActiveSum(acc)",
        1 => "WaveActiveMin(acc)",
        2 => "WaveActiveMax(acc)",
        _ => "WaveReadLaneFirst(acc)",
    };
    let atomic_stmt = if with_atomic {
        format!(
            "uint prev = 0u;\n    InterlockedAdd(gCounter[({seed_expr}) & 3u], (uint)(acc != 0.0) + {shift}u, prev);\n    acc += (float)(prev & 15u);"
        )
    } else {
        "acc += (float)WaveGetLaneIndex() * 0.0625;".to_string()
    };
    format!(
        r#"
    InnerPair pair;
    pair.vals[0] = gScale[{arr_idx}] * (float)(({seed_expr} & 7u) + 1u);
    pair.vals[1] = gBias[{arr_idx}] + (float){mul};
    OuterData od;
    od.lanes[0] = pair;
    od.lanes[1].vals[0] = pair.vals[1] * 0.5;
    od.lanes[1].vals[1] = pair.vals[0] + (float){shift};
    od.weight = float4(gWeights[{mat_idx}][{arr_idx}], gWeights[{mat_idx}][3], 0.0, 1.0);
    float acc = od.lanes[0].vals[0] + od.lanes[1].vals[1] + od.weight.x;
    {atomic_stmt}
    float wv = {wave_expr};
    float4 res = float4(acc, wv, od.lanes[0].vals[1], od.weight.y + (float){shift});
"#
    )
}

#[test]
fn entry532_fuzz_2640_multistage_structs_arrays_cbuffers_wave_atomics() {
    const PER_STAGE: usize = 528;
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let mut rng = Rng(0x0532_DEC0_5EC0_2640);
    let mut total = 0usize;

    let shared_types = r#"
struct InnerPair {
    float vals[2];
};
struct OuterData {
    InnerPair lanes[2];
    float4 weight;
};
cbuffer Params : register(b0) {
    float4 gScale;
    float4 gBias;
    float4 gWeights[2];
};
"#;

    for profile in stages {
        for i in 0..PER_STAGE {
            let src = match profile {
                "cs_6_6" => {
                    let body = gen_struct_array_cbuffer_wave_body(&mut rng, "dtid.x", true);
                    format!(
                        r#"
{shared_types}
RWStructuredBuffer<float4> gOut : register(u0);
RWStructuredBuffer<uint> gCounter : register(u1);
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
{body}
    gOut[dtid.x] = res;
}}
"#
                    )
                }
                "ps_6_6" => {
                    let body =
                        gen_struct_array_cbuffer_wave_body(&mut rng, "(uint)abs(pos.x)", false);
                    format!(
                        r#"
{shared_types}
float4 main(float4 pos : SV_Position) : SV_Target {{
{body}
    return res;
}}
"#
                    )
                }
                "ms_6_5" => {
                    let body = gen_struct_array_cbuffer_wave_body(&mut rng, "gtid", true);
                    format!(
                        r#"
{shared_types}
RWStructuredBuffer<uint> gCounter : register(u1);
struct Vert {{ float4 pos : SV_Position; float4 col : COLOR0; }};
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void main(uint gtid : SV_GroupThreadID, out vertices Vert verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
{body}
    verts[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);
    verts[gtid].col = res;
    if (gtid == 0) tris[0] = uint3(0, 1, 2);
}}
"#
                    )
                }
                "as_6_5" => {
                    let body = gen_struct_array_cbuffer_wave_body(&mut rng, "gtid", true);
                    format!(
                        r#"
{shared_types}
RWStructuredBuffer<uint> gCounter : register(u1);
struct Payload {{ float4 data; }};
groupshared Payload s_payload;
[numthreads(1, 1, 1)]
void main(uint gtid : SV_GroupThreadID) {{
{body}
    s_payload.data = res;
    DispatchMesh(1, 1, 1, s_payload);
}}
"#
                    )
                }
                "lib_6_5" => {
                    let body = gen_struct_array_cbuffer_wave_body(&mut rng, "idx", true);
                    format!(
                        r#"
{shared_types}
RWStructuredBuffer<float4> gOut : register(u0);
RWStructuredBuffer<uint> gCounter : register(u1);
[shader("raygeneration")]
void main() {{
    uint idx = 3u;
{body}
    gOut[idx] = res;
}}
"#
                    )
                }
                _ => unreachable!(),
            };
            compile_and_check_spv(&src, "main", profile, &format!("fuzz_{profile}_{i}"));
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
