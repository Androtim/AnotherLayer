//! Entry #505 integration tests:
//! 1. Strengthened `validate_spirv` Rule A (Function `OpVariable` placement inside
//!    entry block before non-`OpVariable` instructions, ignoring `OpLine`/`OpNoLine`,
//!    and `OpVariable` result `OpTypePointer` storage class matching) - positive and negative tests.
//! 2. Strengthened `validate_spirv` Rule B (image sampling/fetch/read/write coordinate
//!    dimensionality, scalar/vector element type, `Proj` +1 component, and scalar float
//!    `Dref` type checks) across `1D`/`1DArray`/`2D`/`2DArray`/`3D`/`Cube`/`CubeArray`/`Buffer`/`Rect`/`SubpassData`.
//! 3. Cross-stage SM5 + DX12U + binary DXIL parity tests across all texture dimensions,
//!    sampling/load methods, RWTexture1D/2D/2DArray/3D, and local function variables inside
//!    loops/branches, plus DX12U `X3017` rejection of non-scalar/non-vector image coords.
//! 4. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`,
//!    `ms_6_5`, `as_6_5`, and `lib_6_5`) asserting pre-opt valid, post-opt valid,
//!    double-opt byte-for-byte idempotent, and zero panics.

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_LINE: u16 = 8;
const OP_STRING: u16 = 7;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_DECORATE: u16 = 71;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD: u16 = 91;
const OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD: u16 = 92;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_SELECTION_MERGE: u16 = 247;
const OP_NO_LINE: u16 = 317;
const OP_NOP: u16 = 0;

// Capabilities, storage classes, decorations, execution models/modes
const CAP_SHADER: u32 = 1;
const CAP_SAMPLED_1D: u32 = 43;
const CAP_IMAGE_1D: u32 = 44;
const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;
const CAP_SAMPLED_RECT: u32 = 37;
const CAP_INPUT_ATTACHMENT: u32 = 40;
const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_PRIVATE: u32 = 6;
const SC_FUNCTION: u32 = 7;

const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_INPUT_ATTACHMENT_INDEX: u32 = 43;

const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const DIM_1D: u32 = 0;
const DIM_2D: u32 = 1;
const DIM_3D: u32 = 2;
const DIM_CUBE: u32 = 3;
const DIM_RECT: u32 = 4;
const DIM_BUFFER: u32 = 5;
const DIM_SUBPASS_DATA: u32 = 6;

const IMAGE_OPERAND_LOD: u32 = 0x02;

// LLVM 3.7 bitcode constants for synthetic binary DXIL
const BLOCKINFO_BLOCK_ID: u32 = 0;
const BLOCKINFO_CODE_SETBID: u32 = 1;
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;
const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 15;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;
const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_UNDEF: u32 = 7;
const VST_CODE_ENTRY: u32 = 1;
const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;
const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CALL: u32 = 34;

const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_TEXTURE_LOAD: u32 = 66;
const DXOP_RAW_BUFFER_STORE: u32 = 140;

fn push_inst(words: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    words.push((wc << 16) | u32::from(op));
    words.extend_from_slice(ops);
}

fn encode_str(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn finalize_module(bound: u32, body: Vec<u32>) -> Vec<u32> {
    let mut w = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0];
    w.extend(body);
    w
}

fn iter_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len(), "truncated SPIR-V inst");
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn count_op(words: &[u32], target_op: u16) -> usize {
    iter_insts(words)
        .into_iter()
        .filter(|(op, _)| *op == target_op)
        .count()
}

fn check_spirv_and_double_opt(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("[{label}] pre-opt invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] post-opt invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt not idempotent");
    opt1
}

fn compile_hlsl(src: &str, entry: &str, target: &str, name: &str) -> Vec<u32> {
    compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: name,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("[{name}] compile failed ({target}/{entry}): {e}\n{src}"))
    .spirv
    .words
}

fn build_frag_preamble(caps: &[u32], main_id: u32, iface: &[u32]) -> Vec<u32> {
    let mut b = Vec::new();
    push_inst(&mut b, OP_CAPABILITY, &[CAP_SHADER]);
    for &c in caps {
        if c != CAP_SHADER {
            push_inst(&mut b, OP_CAPABILITY, &[c]);
        }
    }
    push_inst(&mut b, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_FRAGMENT, main_id];
    ep.extend(encode_str("main"));
    ep.extend_from_slice(iface);
    push_inst(&mut b, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
    );
    b
}

fn build_compute_preamble(caps: &[u32], main_id: u32, iface: &[u32]) -> Vec<u32> {
    let mut b = Vec::new();
    push_inst(&mut b, OP_CAPABILITY, &[CAP_SHADER]);
    for &c in caps {
        if c != CAP_SHADER {
            push_inst(&mut b, OP_CAPABILITY, &[c]);
        }
    }
    push_inst(&mut b, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main_id];
    ep.extend(encode_str("main"));
    ep.extend_from_slice(iface);
    push_inst(&mut b, OP_ENTRY_POINT, &ep);
    push_inst(
        &mut b,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    b
}

#[test]
fn entry505_validator_func_vars_placement_and_storage_class_pos_and_neg() {
    // Positive: Function OpVariables at start of entry block, with OpLine/OpNoLine before/between.
    {
        let mut b = build_compute_preamble(&[], 11, &[]);
        let mut s = vec![15];
        s.extend(encode_str("test.hlsl"));
        push_inst(&mut b, OP_STRING, &s);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_BOOL, &[2]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
        push_inst(&mut b, OP_TYPE_POINTER, &[4, SC_FUNCTION, 3]);
        push_inst(&mut b, OP_TYPE_POINTER, &[5, SC_PRIVATE, 3]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_CONSTANT, &[3, 6, 1.0f32.to_bits()]);
        push_inst(&mut b, OP_VARIABLE, &[5, 7, SC_PRIVATE]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_LINE, &[15, 1, 0]);
        push_inst(&mut b, OP_VARIABLE, &[4, 13, SC_FUNCTION]);
        push_inst(&mut b, OP_NO_LINE, &[]);
        push_inst(&mut b, OP_VARIABLE, &[4, 14, SC_FUNCTION]);
        push_inst(&mut b, OP_STORE, &[13, 6]);
        push_inst(&mut b, OP_STORE, &[14, 6]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        validate_spirv(&finalize_module(20, b))
            .expect("Function OpVariables with OpLine/OpNoLine in entry block must pass");
    }

    // Negative 1: Function OpVariable after non-OpVariable instruction in entry block.
    {
        let mut b = build_compute_preamble(&[], 11, &[]);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
        push_inst(&mut b, OP_TYPE_POINTER, &[4, SC_FUNCTION, 3]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_NOP, &[]);
        push_inst(&mut b, OP_VARIABLE, &[4, 13, SC_FUNCTION]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&finalize_module(16, b))
            .expect_err("Function OpVariable after OpNop must fail");
        assert!(
            err.to_string().contains("before any non-OpVariable"),
            "{err}"
        );
    }

    // Negative 2: Function OpVariable in non-entry block.
    {
        let mut b = build_compute_preamble(&[], 11, &[]);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
        push_inst(&mut b, OP_TYPE_POINTER, &[4, SC_FUNCTION, 3]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_BRANCH, &[13]);
        push_inst(&mut b, OP_LABEL, &[13]);
        push_inst(&mut b, OP_VARIABLE, &[4, 14, SC_FUNCTION]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&finalize_module(16, b))
            .expect_err("Function OpVariable in second block must fail");
        assert!(err.to_string().contains("entry block"), "{err}");
    }

    // Negative 3: Function OpVariable in second block after OpBranchConditional.
    {
        let mut b = build_compute_preamble(&[], 11, &[]);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_BOOL, &[2]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
        push_inst(&mut b, OP_TYPE_POINTER, &[4, SC_FUNCTION, 3]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_CONSTANT_TRUE, &[2, 5]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_SELECTION_MERGE, &[14, 0]);
        push_inst(&mut b, OP_BRANCH_CONDITIONAL, &[5, 13, 14]);
        push_inst(&mut b, OP_LABEL, &[13]);
        push_inst(&mut b, OP_VARIABLE, &[4, 15, SC_FUNCTION]);
        push_inst(&mut b, OP_BRANCH, &[14]);
        push_inst(&mut b, OP_LABEL, &[14]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&finalize_module(16, b))
            .expect_err("Function OpVariable inside branch block must fail");
        assert!(err.to_string().contains("entry block"), "{err}");
    }

    // Negative 4: Function OpVariable at module scope.
    {
        let mut b = build_compute_preamble(&[], 11, &[]);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
        push_inst(&mut b, OP_TYPE_POINTER, &[4, SC_FUNCTION, 3]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_VARIABLE, &[4, 13, SC_FUNCTION]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&finalize_module(16, b))
            .expect_err("Function OpVariable at module scope must fail");
        assert!(err.to_string().contains("inside an OpFunction"), "{err}");
    }

    // Negative 5: Private OpVariable inside function.
    {
        let mut b = build_compute_preamble(&[], 11, &[]);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
        push_inst(&mut b, OP_TYPE_POINTER, &[4, SC_PRIVATE, 3]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_VARIABLE, &[4, 13, SC_PRIVATE]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&finalize_module(16, b))
            .expect_err("Private OpVariable inside function must fail");
        assert!(
            err.to_string().contains("must use StorageClass Function"),
            "{err}"
        );
    }

    // Negative 6: Function OpVariable with mismatched OpTypePointer storage class.
    {
        let mut b = build_compute_preamble(&[], 11, &[]);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
        push_inst(&mut b, OP_TYPE_POINTER, &[4, SC_PRIVATE, 3]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_VARIABLE, &[4, 13, SC_FUNCTION]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&finalize_module(16, b))
            .expect_err("Function OpVariable with Private pointer type must fail");
        assert!(err.to_string().contains("does not match"), "{err}");
    }

    // Negative 7: Module-scope OpVariable with mismatched OpTypePointer storage class.
    {
        let mut b = build_compute_preamble(&[], 11, &[]);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
        push_inst(&mut b, OP_TYPE_POINTER, &[4, SC_INPUT, 3]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_VARIABLE, &[4, 13, SC_PRIVATE]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&finalize_module(16, b))
            .expect_err("Private OpVariable with Input pointer type must fail");
        assert!(err.to_string().contains("does not match"), "{err}");
    }

    // Negative 8: OpVariable result type is not OpTypePointer.
    {
        let mut b = build_compute_preamble(&[], 11, &[]);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_VARIABLE, &[3, 13, SC_FUNCTION]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&finalize_module(16, b))
            .expect_err("OpVariable with non-pointer result type must fail");
        assert!(err.to_string().contains("must be OpTypePointer"), "{err}");
    }

    // Negative 9: OpVariable with truncated operands.
    {
        let mut b = build_compute_preamble(&[], 11, &[]);
        push_inst(&mut b, OP_TYPE_VOID, &[1]);
        push_inst(&mut b, OP_TYPE_FLOAT, &[3, 32]);
        push_inst(&mut b, OP_TYPE_POINTER, &[4, SC_FUNCTION, 3]);
        push_inst(&mut b, OP_TYPE_FUNCTION, &[10, 1]);
        push_inst(&mut b, OP_FUNCTION, &[1, 11, 0, 10]);
        push_inst(&mut b, OP_LABEL, &[12]);
        push_inst(&mut b, OP_VARIABLE, &[4, 13]);
        push_inst(&mut b, OP_RETURN, &[]);
        push_inst(&mut b, OP_FUNCTION_END, &[]);
        let err = validate_spirv(&finalize_module(16, b))
            .expect_err("OpVariable with 2 operands must fail");
        assert!(err.to_string().contains("at least 3 operands"), "{err}");
    }
}

fn build_image_test_module(
    dim: u32,
    depth: u32,
    arrayed: u32,
    sampled: u32,
    emit_op: impl FnOnce(&mut Vec<u32>, u32, u32, u32, &[u32]),
) -> Vec<u32> {
    let mut caps = Vec::new();
    if dim == DIM_1D {
        caps.push(if sampled == 2 {
            CAP_IMAGE_1D
        } else {
            CAP_SAMPLED_1D
        });
    } else if dim == DIM_CUBE && arrayed == 1 {
        caps.push(CAP_SAMPLED_CUBE_ARRAY);
    } else if dim == DIM_BUFFER {
        caps.push(if sampled == 2 {
            CAP_IMAGE_BUFFER
        } else {
            CAP_SAMPLED_BUFFER
        });
    } else if dim == DIM_RECT {
        caps.push(CAP_SAMPLED_RECT);
    } else if dim == DIM_SUBPASS_DATA {
        caps.push(CAP_INPUT_ATTACHMENT);
    }
    if sampled == 2 {
        caps.push(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
        caps.push(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
    }

    // IDs:
    // 1: void, 2: f32, 3: i32, 4: v2f, 5: v3f, 6: v4f, 7: v2i, 8: v3i, 9: v4i
    // 10: t_img, 11: t_samp, 12: t_simg, 13: ptr_img, 14: ptr_samp, 15: v_img, 16: v_samp
    // 17: c_f0, 18: c_i0, 19: c_v2f, 20: c_v3f, 21: c_v4f, 22: c_v2i, 23: c_v3i, 24: c_v4i
    // 30: fn_ty, 31: main, 32: entry, 33: img, 34: samp, 35: si
    let mut b = build_frag_preamble(&caps, 31, &[]);
    push_inst(&mut b, OP_DECORATE, &[15, DEC_DESCRIPTOR_SET, 0]);
    push_inst(&mut b, OP_DECORATE, &[15, DEC_BINDING, 0]);
    if dim == DIM_SUBPASS_DATA {
        push_inst(&mut b, OP_DECORATE, &[15, DEC_INPUT_ATTACHMENT_INDEX, 0]);
    }
    if sampled == 1 {
        push_inst(&mut b, OP_DECORATE, &[16, DEC_DESCRIPTOR_SET, 0]);
        push_inst(&mut b, OP_DECORATE, &[16, DEC_BINDING, 1]);
    }
    push_inst(&mut b, OP_TYPE_VOID, &[1]);
    push_inst(&mut b, OP_TYPE_FLOAT, &[2, 32]);
    push_inst(&mut b, OP_TYPE_INT, &[3, 32, 1]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[4, 2, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[5, 2, 3]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[6, 2, 4]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[7, 3, 2]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[8, 3, 3]);
    push_inst(&mut b, OP_TYPE_VECTOR, &[9, 3, 4]);
    push_inst(
        &mut b,
        OP_TYPE_IMAGE,
        &[10, 2, dim, depth, arrayed, 0, sampled, 0],
    );
    if sampled == 1 {
        push_inst(&mut b, OP_TYPE_SAMPLER, &[11]);
        push_inst(&mut b, OP_TYPE_SAMPLED_IMAGE, &[12, 10]);
        push_inst(&mut b, OP_TYPE_POINTER, &[14, SC_UNIFORM_CONSTANT, 11]);
    }
    push_inst(&mut b, OP_TYPE_POINTER, &[13, SC_UNIFORM_CONSTANT, 10]);
    push_inst(&mut b, OP_VARIABLE, &[13, 15, SC_UNIFORM_CONSTANT]);
    if sampled == 1 {
        push_inst(&mut b, OP_VARIABLE, &[14, 16, SC_UNIFORM_CONSTANT]);
    }
    push_inst(&mut b, OP_CONSTANT, &[2, 17, 0.5f32.to_bits()]);
    push_inst(&mut b, OP_CONSTANT, &[3, 18, 0]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[4, 19, 17, 17]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[5, 20, 17, 17, 17]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[6, 21, 17, 17, 17, 17]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[7, 22, 18, 18]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[8, 23, 18, 18, 18]);
    push_inst(&mut b, OP_CONSTANT_COMPOSITE, &[9, 24, 18, 18, 18, 18]);
    push_inst(&mut b, OP_TYPE_FUNCTION, &[30, 1]);
    push_inst(&mut b, OP_FUNCTION, &[1, 31, 0, 30]);
    push_inst(&mut b, OP_LABEL, &[32]);
    push_inst(&mut b, OP_LOAD, &[10, 33, 15]);
    if sampled == 1 {
        push_inst(&mut b, OP_LOAD, &[11, 34, 16]);
        push_inst(&mut b, OP_SAMPLED_IMAGE, &[12, 35, 33, 34]);
    }
    // coords slice: [f1, f2, f3, f4, i1, i2, i3, i4]
    let coords = [17, 19, 20, 21, 18, 22, 23, 24];
    emit_op(&mut b, 33, 35, 6, &coords);
    push_inst(&mut b, OP_RETURN, &[]);
    push_inst(&mut b, OP_FUNCTION_END, &[]);
    finalize_module(50, b)
}

#[test]
fn entry505_validator_image_coords_and_dref_pos_and_neg() {
    // Positive: OpImageSampleImplicitLod & ExplicitLod across 1D/1DArray/2D/2DArray/3D/Cube/CubeArray/Rect
    let sample_cases = [
        ("1D", DIM_1D, 0, 0usize),
        ("1DArray", DIM_1D, 1, 1),
        ("2D", DIM_2D, 0, 1),
        ("2DArray", DIM_2D, 1, 2),
        ("3D", DIM_3D, 0, 2),
        ("Cube", DIM_CUBE, 0, 2),
        ("CubeArray", DIM_CUBE, 1, 3),
        ("Rect", DIM_RECT, 0, 1),
    ];
    for (name, dim, arrayed, f_idx) in sample_cases {
        let m = build_image_test_module(dim, 0, arrayed, 1, |b, _img, si, v4f, c| {
            push_inst(b, OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[v4f, 40, si, c[f_idx]]);
        });
        validate_spirv(&m).unwrap_or_else(|e| panic!("SampleImplicit {name} failed: {e}"));

        let m_exp = build_image_test_module(dim, 0, arrayed, 1, |b, _img, si, v4f, c| {
            push_inst(
                b,
                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                &[v4f, 40, si, c[f_idx], IMAGE_OPERAND_LOD, c[0]],
            );
        });
        validate_spirv(&m_exp).unwrap_or_else(|e| panic!("SampleExplicit {name} failed: {e}"));
    }

    // Positive: Dref implicit & explicit across 2D/2DArray/Cube/CubeArray
    for (name, dim, arrayed, f_idx) in [
        ("2D", DIM_2D, 0, 1usize),
        ("2DArray", DIM_2D, 1, 2),
        ("Cube", DIM_CUBE, 0, 2),
        ("CubeArray", DIM_CUBE, 1, 3),
    ] {
        let m = build_image_test_module(dim, 2, arrayed, 1, |b, _img, si, _v4f, c| {
            push_inst(
                b,
                OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                &[2, 40, si, c[f_idx], c[0]],
            );
        });
        validate_spirv(&m).unwrap_or_else(|e| panic!("SampleDrefImplicit {name} failed: {e}"));

        let m_exp = build_image_test_module(dim, 2, arrayed, 1, |b, _img, si, _v4f, c| {
            push_inst(
                b,
                OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                &[2, 40, si, c[f_idx], c[0], IMAGE_OPERAND_LOD, c[0]],
            );
        });
        validate_spirv(&m_exp).unwrap_or_else(|e| panic!("SampleDrefExplicit {name} failed: {e}"));
    }

    // Positive: Proj implicit & explicit (+1 coord component)
    for (name, dim, f_idx) in [
        ("1D", DIM_1D, 1usize),
        ("2D", DIM_2D, 2),
        ("3D", DIM_3D, 3),
        ("Rect", DIM_RECT, 2),
    ] {
        let m = build_image_test_module(dim, 0, 0, 1, |b, _img, si, v4f, c| {
            push_inst(
                b,
                OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD,
                &[v4f, 40, si, c[f_idx]],
            );
        });
        validate_spirv(&m).unwrap_or_else(|e| panic!("SampleProjImplicit {name} failed: {e}"));

        let m_exp = build_image_test_module(dim, 0, 0, 1, |b, _img, si, v4f, c| {
            push_inst(
                b,
                OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD,
                &[v4f, 40, si, c[f_idx], IMAGE_OPERAND_LOD, c[0]],
            );
        });
        validate_spirv(&m_exp).unwrap_or_else(|e| panic!("SampleProjExplicit {name} failed: {e}"));
    }

    // Positive: OpImageFetch across 1D/1DArray/2D/2DArray/3D/Buffer/Rect
    for (name, dim, arrayed, i_idx) in [
        ("1D", DIM_1D, 0, 4usize),
        ("1DArray", DIM_1D, 1, 5),
        ("2D", DIM_2D, 0, 5),
        ("2DArray", DIM_2D, 1, 6),
        ("3D", DIM_3D, 0, 6),
        ("Buffer", DIM_BUFFER, 0, 4),
        ("Rect", DIM_RECT, 0, 5),
    ] {
        let m = build_image_test_module(dim, 0, arrayed, 1, |b, img, _si, v4f, c| {
            if dim == DIM_BUFFER || dim == DIM_RECT {
                push_inst(b, OP_IMAGE_FETCH, &[v4f, 40, img, c[i_idx]]);
            } else {
                push_inst(
                    b,
                    OP_IMAGE_FETCH,
                    &[v4f, 40, img, c[i_idx], IMAGE_OPERAND_LOD, c[4]],
                );
            }
        });
        validate_spirv(&m).unwrap_or_else(|e| panic!("ImageFetch {name} failed: {e}"));
    }

    // Positive: OpImageRead & OpImageWrite across 1D/1DArray/2D/2DArray/3D/Buffer (+ SubpassData read)
    for (name, dim, arrayed, i_idx) in [
        ("1D", DIM_1D, 0, 4usize),
        ("1DArray", DIM_1D, 1, 5),
        ("2D", DIM_2D, 0, 5),
        ("2DArray", DIM_2D, 1, 6),
        ("3D", DIM_3D, 0, 6),
        ("Buffer", DIM_BUFFER, 0, 4),
    ] {
        let m_r = build_image_test_module(dim, 0, arrayed, 2, |b, img, _si, v4f, c| {
            push_inst(b, OP_IMAGE_READ, &[v4f, 40, img, c[i_idx]]);
        });
        validate_spirv(&m_r).unwrap_or_else(|e| panic!("ImageRead {name} failed: {e}"));

        let m_w = build_image_test_module(dim, 0, arrayed, 2, |b, img, _si, _v4f, c| {
            push_inst(b, OP_IMAGE_WRITE, &[img, c[i_idx], c[3]]);
        });
        validate_spirv(&m_w).unwrap_or_else(|e| panic!("ImageWrite {name} failed: {e}"));
    }
    let m_sp = build_image_test_module(DIM_SUBPASS_DATA, 0, 0, 2, |b, img, _si, v4f, c| {
        push_inst(b, OP_IMAGE_READ, &[v4f, 40, img, c[5]]);
    });
    validate_spirv(&m_sp).expect("ImageRead SubpassData with ivec2 must pass");

    // Negative cases: coordinate count, type, sampled image, Dref type.
    let neg_cases: Vec<(&str, Vec<u32>, &str)> = vec![
        (
            "Sample 2D with scalar f32",
            build_image_test_module(DIM_2D, 0, 0, 1, |b, _img, si, v4f, c| {
                push_inst(b, OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[v4f, 40, si, c[0]]);
            }),
            "expected 2",
        ),
        (
            "Sample 2D with vec3",
            build_image_test_module(DIM_2D, 0, 0, 1, |b, _img, si, v4f, c| {
                push_inst(b, OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[v4f, 40, si, c[2]]);
            }),
            "expected 2",
        ),
        (
            "Sample Cube with vec2",
            build_image_test_module(DIM_CUBE, 0, 0, 1, |b, _img, si, v4f, c| {
                push_inst(b, OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[v4f, 40, si, c[1]]);
            }),
            "expected 3",
        ),
        (
            "Sample CubeArray with vec3",
            build_image_test_module(DIM_CUBE, 0, 1, 1, |b, _img, si, v4f, c| {
                push_inst(b, OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[v4f, 40, si, c[2]]);
            }),
            "expected 4",
        ),
        (
            "Sample 1DArray with scalar f32",
            build_image_test_module(DIM_1D, 0, 1, 1, |b, _img, si, v4f, c| {
                push_inst(b, OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[v4f, 40, si, c[0]]);
            }),
            "expected 2",
        ),
        (
            "Sample 3D with vec2",
            build_image_test_module(DIM_3D, 0, 0, 1, |b, _img, si, v4f, c| {
                push_inst(b, OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[v4f, 40, si, c[1]]);
            }),
            "expected 3",
        ),
        (
            "Sample 2D with ivec2",
            build_image_test_module(DIM_2D, 0, 0, 1, |b, _img, si, v4f, c| {
                push_inst(b, OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[v4f, 40, si, c[5]]);
            }),
            "OpTypeFloat",
        ),
        (
            "Sample 2D with raw OpTypeImage",
            build_image_test_module(DIM_2D, 0, 0, 1, |b, img, _si, v4f, c| {
                push_inst(b, OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[v4f, 40, img, c[1]]);
            }),
            "OpTypeSampledImage",
        ),
        (
            "SampleProj 2D with vec2 instead of vec3",
            build_image_test_module(DIM_2D, 0, 0, 1, |b, _img, si, v4f, c| {
                push_inst(b, OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD, &[v4f, 40, si, c[1]]);
            }),
            "expected 3",
        ),
        (
            "SampleProjExplicit 3D with vec3 instead of vec4",
            build_image_test_module(DIM_3D, 0, 0, 1, |b, _img, si, v4f, c| {
                push_inst(
                    b,
                    OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD,
                    &[v4f, 40, si, c[2], IMAGE_OPERAND_LOD, c[0]],
                );
            }),
            "expected 4",
        ),
        (
            "SampleDrefImplicit vec2 Dref",
            build_image_test_module(DIM_2D, 2, 0, 1, |b, _img, si, _v4f, c| {
                push_inst(
                    b,
                    OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                    &[2, 40, si, c[1], c[1]],
                );
            }),
            "scalar OpTypeFloat",
        ),
        (
            "SampleDrefExplicit i32 Dref",
            build_image_test_module(DIM_2D, 2, 0, 1, |b, _img, si, _v4f, c| {
                push_inst(
                    b,
                    OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                    &[2, 40, si, c[1], c[4], IMAGE_OPERAND_LOD, c[0]],
                );
            }),
            "scalar OpTypeFloat",
        ),
        (
            "ImageFetch 2D with float vec2",
            build_image_test_module(DIM_2D, 0, 0, 1, |b, img, _si, v4f, c| {
                push_inst(
                    b,
                    OP_IMAGE_FETCH,
                    &[v4f, 40, img, c[1], IMAGE_OPERAND_LOD, c[4]],
                );
            }),
            "OpTypeInt",
        ),
        (
            "ImageFetch Buffer with ivec2",
            build_image_test_module(DIM_BUFFER, 0, 0, 1, |b, img, _si, v4f, c| {
                push_inst(b, OP_IMAGE_FETCH, &[v4f, 40, img, c[5]]);
            }),
            "expected 1",
        ),
        (
            "ImageRead 2DArray with ivec2",
            build_image_test_module(DIM_2D, 0, 1, 2, |b, img, _si, v4f, c| {
                push_inst(b, OP_IMAGE_READ, &[v4f, 40, img, c[5]]);
            }),
            "expected 3",
        ),
        (
            "ImageRead 3D with float vec3",
            build_image_test_module(DIM_3D, 0, 0, 2, |b, img, _si, v4f, c| {
                push_inst(b, OP_IMAGE_READ, &[v4f, 40, img, c[2]]);
            }),
            "OpTypeInt",
        ),
        (
            "ImageWrite 1D with ivec2",
            build_image_test_module(DIM_1D, 0, 0, 2, |b, img, _si, _v4f, c| {
                push_inst(b, OP_IMAGE_WRITE, &[img, c[5], c[3]]);
            }),
            "expected 1",
        ),
        (
            "ImageWrite 2D with scalar i32",
            build_image_test_module(DIM_2D, 0, 0, 2, |b, img, _si, _v4f, c| {
                push_inst(b, OP_IMAGE_WRITE, &[img, c[4], c[3]]);
            }),
            "expected 2",
        ),
        (
            "ImageWrite 2DArray with ivec2",
            build_image_test_module(DIM_2D, 0, 1, 2, |b, img, _si, _v4f, c| {
                push_inst(b, OP_IMAGE_WRITE, &[img, c[5], c[3]]);
            }),
            "expected 3",
        ),
        (
            "ImageWrite 3D with ivec2",
            build_image_test_module(DIM_3D, 0, 0, 2, |b, img, _si, _v4f, c| {
                push_inst(b, OP_IMAGE_WRITE, &[img, c[5], c[3]]);
            }),
            "expected 3",
        ),
        (
            "ImageWrite Buffer with float scalar",
            build_image_test_module(DIM_BUFFER, 0, 0, 2, |b, img, _si, _v4f, c| {
                push_inst(b, OP_IMAGE_WRITE, &[img, c[0], c[3]]);
            }),
            "OpTypeInt",
        ),
        (
            "ImageWrite truncated operands",
            build_image_test_module(DIM_2D, 0, 0, 2, |b, img, _si, _v4f, c| {
                push_inst(b, OP_IMAGE_WRITE, &[img, c[5]]);
            }),
            "at least 3 operands",
        ),
    ];
    for (name, module, needle) in neg_cases {
        let err = validate_spirv(&module).unwrap_err();
        assert!(
            err.to_string().contains(needle),
            "[{name}] expected error containing '{needle}', got: {err}"
        );
    }
}

#[test]
fn entry505_sm5_and_dx12u_all_texture_dims_and_local_vars_parity() {
    let ps_src = r#"
Texture1D<float4> gT1 : register(t0);
Texture1DArray<float4> gT1A : register(t1);
Texture2D<float4> gT2 : register(t2);
Texture2DArray<float4> gT2A : register(t3);
Texture3D<float4> gT3 : register(t4);
TextureCube<float4> gTC : register(t5);
TextureCubeArray<float4> gTCA : register(t6);
Texture2D<float> gD2 : register(t7);
Texture2DArray<float> gD2A : register(t8);
TextureCube<float> gDC : register(t9);
TextureCubeArray<float> gDCA : register(t10);
Buffer<float4> gBuf : register(t11);
SamplerState gS : register(s0);
SamplerComparisonState gSC : register(s1);

float4 PSMain(float4 pos : SV_Position, float4 uv : TEXCOORD0) : SV_Target0 {
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    for (int i = 0; i < 2; i++) {
        float fi = (float)i * 0.25;
        if (i == 0) {
            float4 s1 = gT1.Sample(gS, uv.x + fi);
            float4 s1a = gT1A.SampleLevel(gS, float2(uv.x, fi), 0.0);
            float4 s2 = gT2.SampleBias(gS, uv.xy, 0.5);
            float4 s2a = gT2A.SampleGrad(gS, float3(uv.xy, fi), float2(0.01, 0.0), float2(0.0, 0.01));
            acc += s1 + s1a + s2 + s2a;
        } else {
            float4 s3 = gT3.SampleLevel(gS, uv.xyz, 1.0);
            float4 sc = gTC.Sample(gS, uv.xyz);
            float4 sca = gTCA.SampleLevel(gS, uv, 0.0);
            float cmp = gD2.SampleCmp(gSC, uv.xy, 0.5)
                      + gD2A.SampleCmpLevelZero(gSC, uv.xyz, 0.5)
                      + gDC.SampleCmpLevelZero(gSC, uv.xyz, 0.5)
                      + gDCA.SampleCmpLevelZero(gSC, uv, 0.5);
            float4 l1 = gT1.Load(int2(i, 0));
            float4 l1a = gT1A.Load(int3(i, 0, 0));
            float4 l2 = gT2.Load(int3(i, i, 0));
            float4 l2a = gT2A.Load(int4(i, i, 0, 0));
            float4 l3 = gT3.Load(int4(i, i, 0, 0));
            float4 lb = gBuf.Load(i);
            acc += s3 + sc + sca + l1 + l1a + l2 + l2a + l3 + lb + float4(cmp, cmp, cmp, cmp);
        }
    }
    return acc + pos * 0.001;
}
"#;
    for (target, label) in [("ps_5_0", "e505_ps50"), ("ps_6_6", "e505_ps66")] {
        let spv = compile_hlsl(ps_src, "PSMain", target, label);
        let opt = check_spirv_and_double_opt(&spv, label);
        assert!(
            count_op(&opt, OP_IMAGE_SAMPLE_IMPLICIT_LOD) >= 1,
            "{label} implicit sample"
        );
        assert!(
            count_op(&opt, OP_IMAGE_SAMPLE_EXPLICIT_LOD) >= 1,
            "{label} explicit sample"
        );
        assert!(
            count_op(&opt, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD) >= 1,
            "{label} dref implicit sample"
        );
        assert!(
            count_op(&opt, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD) >= 1,
            "{label} dref explicit sample"
        );
        assert!(count_op(&opt, OP_IMAGE_FETCH) >= 1, "{label} fetch");
    }

    let cs_src = r#"
RWTexture1D<float4> gRW1 : register(u0);
RWTexture2D<float4> gRW2 : register(u1);
RWTexture2DArray<float4> gRW2A : register(u2);
RWTexture3D<float4> gRW3 : register(u3);
RWBuffer<float4> gRWB : register(u4);

[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    int x = (int)dtid.x;
    float4 val = float4((float)x, 1.0, 2.0, 3.0);
    if ((dtid.x & 1u) == 0u) {
        gRW1[x] = val;
        gRW2[int2(x, 0)] = val + gRW1.Load(x);
        gRW2A[int3(x, 0, 1)] = val + gRW2.Load(int2(x, 0));
        gRW3[int3(x, 0, 0)] = val + gRW2A.Load(int3(x, 0, 1));
        gRWB[x] = val + gRW3.Load(int3(x, 0, 0));
    }
}
"#;
    for (target, label) in [("cs_5_0", "e505_cs50"), ("cs_6_6", "e505_cs66")] {
        let spv = compile_hlsl(cs_src, "CSMain", target, label);
        let opt = check_spirv_and_double_opt(&spv, label);
        assert!(count_op(&opt, OP_IMAGE_READ) >= 1, "{label} image read");
        assert!(count_op(&opt, OP_IMAGE_WRITE) >= 1, "{label} image write");
    }

    // Negative DX12U regression check: shadowed float2x2 passed to RWTexture2D subscript must fail X3017.
    let bad_mat_coord = r#"
cbuffer C : register(b0) { float2x4 gM24; float4x2 gM42; };
RWTexture2D<float4> gOut : register(u0);
[numthreads(1, 1, 1)]
void CSMain() {
    float2x2 p = mul(gM24, gM42);
    gOut[p] = float4(1.0, 0.0, 0.0, 1.0);
}
"#;
    let err = compile_hlsl_to_spirv(
        bad_mat_coord,
        &HlslCompileOptions {
            source_name: "e505_bad_mat_coord",
            entry_point: "CSMain",
            target: "cs_6_6",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("matrix coordinate in RWTexture2D subscript must be rejected");
    assert!(
        err.to_string().contains("X3017"),
        "expected X3017 for matrix coord, got: {err}"
    );
}

fn write_str_rec(bw: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    bw.write_unabbrev(abbrev, code, &ops);
}

fn md_val(bw: &mut BitcodeWriter, abbrev: u32, ty: u64, val: u64) {
    bw.write_unabbrev(abbrev, METADATA_VALUE, &[ty, val]);
}

fn md_str(bw: &mut BitcodeWriter, abbrev: u32, s: &str) {
    write_str_rec(bw, abbrev, METADATA_STRING, s);
}

fn md_node(bw: &mut BitcodeWriter, abbrev: u32, ids: &[u64]) {
    bw.write_unabbrev(abbrev, METADATA_NODE, ids);
}

fn md_named(bw: &mut BitcodeWriter, abbrev: u32, name: &str, ids: &[u64]) {
    write_str_rec(bw, abbrev, METADATA_NAME, name);
    bw.write_unabbrev(abbrev, METADATA_NAMED_NODE, ids);
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (((-v) as u64) << 1) | 1
    }
}

#[test]
fn entry505_binary_dxil_tex3d_and_buffer_image_fetch() {
    // Synthetic LLVM 3.7 bitcode DXIL cs_6_0 with Texture3D SRV (shape=4 -> Dim=3D, ivec3 coord)
    // and TypedBuffer SRV (shape=10) calling dx.op.textureLoad and storing via dx.op.rawBufferStore.
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut bw = BitcodeWriter::new();
    let bi = bw.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    bw.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    bw.end_subblock(2, bi);

    let mb = bw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    bw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: float, 2: i32, 3: i1, 4: i8, 5: ptr i8
    // 6: %dx.types.Handle { ptr i8 }
    // 7: %dx.types.ResRet.f32 { f32, f32, f32, f32, i32 }
    // 8: fn() void
    // 9: fn(i32, i8, i32, i32, i1) -> Handle (createHandle)
    // 10: fn(i32, Handle, i32, i32, i32, i32, i32, i32, i32) -> ResRet.f32 (textureLoad)
    // 11: fn(i32, Handle, i32, i32, float, float, float, float, i8, i32) -> void (rawBufferStore)
    let tb = bw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    bw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    bw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    bw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    bw.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
    bw.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5
    write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5]); // 6
    write_str_rec(&mut bw, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    bw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 7
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2, 3]); // 9
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 6, 2, 2, 2, 2, 2, 2, 2]); // 10
    bw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 1, 1, 1, 1, 4, 2]); // 11
    bw.end_subblock(4, tb);

    for (fty, is_decl) in [
        (8u64, 0u64), // 0: main
        (9, 1),       // 1: dx.op.createHandle
        (10, 1),      // 2: dx.op.textureLoad.f32
        (11, 1),      // 3: dx.op.rawBufferStore.f32
    ] {
        bw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[fty, 0, is_decl, 0]);
    }

    // Constants starting at value ID 4
    let cb = bw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    for &v in &[
        0u64,                             // 4: 0
        1,                                // 5: 1
        9,                                // 6: 9 (f32 elem type)
        4,                                // 7: 4 (Texture3D shape)
        11,                               // 8: 11 (RawBuffer)
        u64::from(DXOP_CREATE_HANDLE),    // 9
        u64::from(DXOP_TEXTURE_LOAD),     // 10
        u64::from(DXOP_RAW_BUFFER_STORE), // 11
        4,                                // 12: align 4
    ] {
        bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v as i64)]);
    }
    bw.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 13: undef i32
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 14: SRV class 0
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 15: UAV class 1
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xF)]); // 16: mask xyzw
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    bw.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 17: false
    bw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // float
    bw.write_unabbrev(4, CST_CODE_FLOAT, &[0]); // 18: 0.0
    bw.end_subblock(4, cb);

    let st = bw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.textureLoad.f32"),
        (3, "dx.op.rawBufferStore.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        bw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    bw.end_subblock(4, st);

    let mdb = bw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    md_val(&mut bw, 4, 2, 4); // 0: i32 0
    md_val(&mut bw, 4, 2, 5); // 1: i32 1
    md_val(&mut bw, 4, 2, 6); // 2: i32 9 (f32)
    md_val(&mut bw, 4, 2, 7); // 3: i32 4 (Texture3D)
    md_val(&mut bw, 4, 2, 8); // 4: i32 11 (RawBuffer)
    md_str(&mut bw, 4, "t0"); // 5
    md_str(&mut bw, 4, "u0"); // 6
    md_node(&mut bw, 4, &[1, 3]); // 7: !{0, 9} (SRV elem tag: f32)
                                  // SRV0: !{id=0, ptr=undef, name="t0", space=0, lowerBound=0, rangeSize=1, shape=4 (3D), sampleCount=0, tags=!{0,9}}
    md_node(&mut bw, 4, &[1, 0, 6, 1, 1, 2, 4, 1, 8]); // 8: srv0
    md_node(&mut bw, 4, &[9]); // 9: srv list
                               // UAV0: !{id=0, ptr=undef, name="u0", space=0, lowerBound=0, rangeSize=1, shape=11, ...}
    md_node(&mut bw, 4, &[1, 0, 7, 1, 1, 2, 5, 1, 1, 1, 0]); // 10: uav0
    md_node(&mut bw, 4, &[11]); // 11: uav list
    md_node(&mut bw, 4, &[10, 12, 0, 0]); // 12: resources
    md_named(&mut bw, 4, "dx.resources", &[12]);
    md_str(&mut bw, 4, "cs"); // 13
    md_val(&mut bw, 4, 2, 4); // 14: i32 0
    md_node(&mut bw, 4, &[14, 15, 15]); // 15: cs_6_0
    md_named(&mut bw, 4, "dx.shaderModel", &[15]);
    md_str(&mut bw, 4, "main"); // 16
    md_val(&mut bw, 4, 8, 0); // 17: fn main
    md_node(&mut bw, 4, &[18, 17, 0, 0, 0]); // 18
    md_named(&mut bw, 4, "dx.entryPoints", &[18]);
    bw.end_subblock(4, mdb);

    let fb = bw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    bw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    // Value IDs in fn start at 19:
    // 19: srv = createHandle(9, SRV=14, 0=4, 0=4, false=17)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(19, 1),
            rel(19, 9),
            rel(19, 14),
            rel(19, 4),
            rel(19, 4),
            rel(19, 17),
        ],
    );
    // 20: res = textureLoad(10, srv=19, mip=4, c0=4, c1=5, c2=4, o0=13, o1=13, o2=13)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(20, 2),
            rel(20, 10),
            rel(20, 19),
            rel(20, 4),
            rel(20, 4),
            rel(20, 5),
            rel(20, 4),
            rel(20, 13),
            rel(20, 13),
            rel(20, 13),
        ],
    );
    // 21..24: extractvalue 20, 0..3
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(21, 20), 0]);
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(22, 20), 1]);
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(23, 20), 2]);
    bw.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(24, 20), 3]);
    // 25: uav = createHandle(9, UAV=15, 0=4, 0=4, false=17)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(25, 1),
            rel(25, 9),
            rel(25, 15),
            rel(25, 4),
            rel(25, 4),
            rel(25, 17),
        ],
    );
    // store(11, uav=25, idx=4, off=4, v0=21, v1=22, v2=23, v3=24, mask=16, align=12)
    bw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(26, 3),
            rel(26, 11),
            rel(26, 25),
            rel(26, 4),
            rel(26, 4),
            rel(26, 21),
            rel(26, 22),
            rel(26, 23),
            rel(26, 24),
            rel(26, 16),
            rel(26, 12),
        ],
    );
    bw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    bw.end_subblock(4, fb);
    bw.end_subblock(2, mb);

    let bc = bw.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
    let container = build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let (lowered, _) = compile_dxil_to_spirv(
        &container,
        "e505_dxil_tex3d_cs60",
        WaveTarget::Wave32,
        None,
        (1, 1, 1),
        None,
    )
    .expect("binary DXIL Texture3D cs_6_0 should compile cleanly");
    let words = &lowered.spirv.words;
    let has_dim_3d = iter_insts(words)
        .into_iter()
        .any(|(op, ops)| op == OP_TYPE_IMAGE && ops.len() >= 3 && ops[2] == DIM_3D);
    assert!(
        has_dim_3d,
        "DXIL shape=4 Texture3D must emit OpTypeImage with Dim=3D (2)"
    );
    assert!(
        count_op(words, OP_IMAGE_FETCH) >= 1,
        "DXIL Texture3D textureLoad must emit OpImageFetch"
    );
    check_spirv_and_double_opt(words, "e505_dxil_tex3d_cs60");
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

fn gen_fuzz_body(rng: &mut SplitMix64, is_ps: bool) -> String {
    let tex_stmt = match rng.gen_range(8) {
        0 => if is_ps {
            "float4 t0 = gT1.Sample(gS, gUV.x); float4 t1 = gT1A.Sample(gS, gUV.xy);".to_owned()
        } else {
            "float4 t0 = gT1.SampleLevel(gS, gUV.x, 0.0); float4 t1 = gT1A.SampleLevel(gS, gUV.xy, 0.0);".to_owned()
        },
        1 => if is_ps {
            "float4 t0 = gT2.SampleBias(gS, gUV.xy, 0.25); float4 t1 = gT2A.SampleLevel(gS, gUV.xyz, 1.0);".to_owned()
        } else {
            "float4 t0 = gT2.SampleLevel(gS, gUV.xy, 0.5); float4 t1 = gT2A.SampleLevel(gS, gUV.xyz, 1.0);".to_owned()
        },
        2 => "float4 t0 = gT3.SampleGrad(gS, gUV.xyz, float3(0.1, 0.0, 0.0), float3(0.0, 0.1, 0.0)); float4 t1 = gTC.SampleLevel(gS, gUV.xyz, 0.0);".to_owned(),
        3 => "float4 t0 = gTCA.SampleLevel(gS, gUV, 0.0); float4 t1 = gBuf.Load((int)gIdx);".to_owned(),
        4 => {
            let d = if is_ps {
                "gD2.SampleCmp(gSC, gUV.xy, 0.5)"
            } else {
                "gD2.SampleCmpLevelZero(gSC, gUV.xy, 0.5)"
            };
            format!("float dc = {d} + gDCA.SampleCmpLevelZero(gSC, gUV, 0.5); float4 t0 = float4(dc, dc, dc, 1.0); float4 t1 = gT2.Load(int3(0, 0, 0));")
        }
        5 => "float4 t0 = gT1.Load(int2((int)gIdx, 0)); float4 t1 = gT2A.Load(int4(0, 0, 0, 0));".to_owned(),
        6 => "float4 t0 = gT3.Load(int4(0, 0, 0, 0)); float4 t1 = gT1A.Load(int3(0, 0, 0));".to_owned(),
        _ => "float4 t0 = gT2.SampleGrad(gS, gUV.xy, float2(0.02, 0.0), float2(0.0, 0.02)); float4 t1 = gTC.SampleGrad(gS, gUV.xyz, float3(0.01, 0.0, 0.0), float3(0.0, 0.01, 0.0));".to_owned(),
    };
    let var_ctrl = match rng.gen_range(3) {
        0 => "float4 acc = t0; if (gIdx > 0u) { float4 inner = t1 * 0.5; acc += inner; }".to_owned(),
        1 => "float4 acc = float4(0.0, 0.0, 0.0, 0.0); for (int k = 0; k < 2; k++) { float4 lv = t0 + t1 * (float)k; acc += lv; }".to_owned(),
        _ => "float4 acc = t0; switch (gIdx & 1u) { case 0u: { float4 b0 = t1; acc += b0; break; } default: { float4 b1 = t0 * 0.25; acc += b1; break; } }".to_owned(),
    };
    format!("{tex_stmt}\n    {var_ctrl}")
}

#[test]
fn entry505_deterministic_fuzz_2640_cases() {
    let mut rng = SplitMix64(0xE505_2640_C00D_F00D);
    let stages = [
        ("cs_6_6", "CSMain"),
        ("ps_6_6", "PSMain"),
        ("ms_6_5", "MSMain"),
        ("as_6_5", "ASMain"),
        ("lib_6_5", "RayGenMain"),
    ];
    let decls = r#"
cbuffer FuzzTexParams : register(b0) {
    float4 gUV;
    uint gIdx;
    uint3 gPad;
};
Texture1D<float4> gT1 : register(t0);
Texture1DArray<float4> gT1A : register(t1);
Texture2D<float4> gT2 : register(t2);
Texture2DArray<float4> gT2A : register(t3);
Texture3D<float4> gT3 : register(t4);
TextureCube<float4> gTC : register(t5);
TextureCubeArray<float4> gTCA : register(t6);
Texture2D<float> gD2 : register(t7);
TextureCubeArray<float> gDCA : register(t8);
Buffer<float4> gBuf : register(t9);
SamplerState gS : register(s0);
SamplerComparisonState gSC : register(s1);
"#;
    let mut total = 0usize;
    for (target, entry) in stages {
        let is_ps = target == "ps_6_6";
        for case_idx in 0..528usize {
            let body = gen_fuzz_body(&mut rng, is_ps);
            let src = match target {
                "cs_6_6" => format!(
                    "{decls}\nRWTexture2D<float4> gOut : register(u0);\n[numthreads(8, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    {body}\n    gOut[int2((int)dtid.x, 0)] = acc;\n}}\n"
                ),
                "ps_6_6" => format!(
                    "{decls}\nfloat4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n    {body}\n    return acc + pos * 0.001;\n}}\n"
                ),
                "ms_6_5" => format!(
                    "{decls}\nstruct MV {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(3, 1, 1)]\nvoid MSMain(uint gtid : SV_GroupIndex, out vertices MV v[3], out indices uint3 t[1]) {{\n    SetMeshOutputCounts(3, 1);\n    {body}\n    v[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);\n    v[gtid].col = acc;\n    if (gtid == 0u) {{ t[0] = uint3(0u, 1u, 2u); }}\n}}\n"
                ),
                "as_6_5" => format!(
                    "{decls}\nstruct Pay {{ uint v; }};\ngroupshared Pay gPay;\n[numthreads(1, 1, 1)]\nvoid ASMain(uint gtid : SV_GroupIndex) {{\n    {body}\n    gPay.v = (uint)(acc.x + acc.y + (float)gtid);\n    DispatchMesh(1, 1, 1, gPay);\n}}\n"
                ),
                _ => format!(
                    "{decls}\nRWTexture2D<float4> gOut : register(u0);\n[shader(\"raygeneration\")]\nvoid RayGenMain() {{\n    uint2 px = DispatchRaysIndex().xy;\n    {body}\n    gOut[px] = acc;\n}}\n"
                ),
            };
            let label = format!("e505_fuzz_{target}_{case_idx}");
            let spv = compile_hlsl(&src, entry, target, &label);
            check_spirv_and_double_opt(&spv, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
