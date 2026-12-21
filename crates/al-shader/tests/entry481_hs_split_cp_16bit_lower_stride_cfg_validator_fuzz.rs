//! Entry #481 verification suite:
//! 1. SM5 `hs_5_0` / `ds_5_0` split control-point output vs input interface
//!    (including `hs_control_point_phase` `dcl_input v[4][0].xyz` and dynamic `v[r0.x + 0][0]`).
//! 2. Non-DX12U HLSL `lower.rs` 16-bit `std430` strides across `cs_6_6`, `ps_6_6`, and `vs_6_6`.
//! 3. `validate_spirv` strict CFG & return checks (`OpBranch`, `OpBranchConditional`,
//!    `OpSwitch` 32-bit/64-bit, `OpReturn`, `OpReturnValue`).
//! 4. 2,640 deterministic fuzz cases (528 per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, `lib_6_5`: pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use al_shader::dxbc::{
    build_dxbc_container, encode_dxbc_signature_chunk, lower_dxbc_to_spirv, parse_dxbc_container,
    Sm5Opcode,
};
use al_shader::hlsl::{compile_hlsl_to_dxbc, compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::{validate_spirv, SPIRV_MAGIC, SPIRV_VERSION_1_5};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::WaveTarget;
use std::collections::{BTreeMap, BTreeSet};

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
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_CALL: u16 = 57;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;
const OP_RETURN_VALUE: u16 = 254;

const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_LOCATION: u32 = 30;

// SM5 bytecode encoding helpers.
const SM5_OP_RET: u32 = 0x3E;
const SM5_OP_MOV: u32 = 0x36;
const SM5_OP_ADD: u32 = 0x00;
const SM5_OP_MUL: u32 = 0x38;
const SM5_OP_UTOF: u32 = 0x56;
const SM5_OP_DCL_INPUT: u32 = 0x5F;
const SM5_OP_DCL_OUTPUT: u32 = 0x65;
const SM5_OP_DCL_OUTPUT_SIV: u32 = 0x67;
const SM5_OP_DCL_TEMPS: u32 = 0x68;
const SM5_OP_HS_DECLS: u32 = 0x71;
const SM5_OP_HS_CONTROL_POINT_PHASE: u32 = 0x72;
const SM5_OP_HS_FORK_PHASE: u32 = 0x73;
const SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT: u32 = 0x93;
const SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT: u32 = 0x94;
const SM5_OP_DCL_TESS_DOMAIN: u32 = 0x95;
const SM5_OP_DCL_TESS_PARTITIONING: u32 = 0x96;
const SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE: u32 = 0x97;

fn sm5_insn(opcode_tok: u32, payload: &[u32]) -> Vec<u32> {
    let total = (1 + payload.len()) as u32;
    let mut out = Vec::with_capacity(1 + payload.len());
    out.push((opcode_tok & 0x00FF_FFFF) | (total << 24));
    out.extend_from_slice(payload);
    out
}

fn sm5_op_tok(num_comps: u32, sel_mode: u32, mask_or_swz: u32, reg_type: u32, idx_dim: u32) -> u32 {
    num_comps | (sel_mode << 2) | (mask_or_swz << 4) | (reg_type << 12) | (idx_dim << 20)
}

fn sm5_wrap_shex(stage_kind: u16, body: &[u32]) -> Vec<u8> {
    let mut words = Vec::with_capacity(2 + body.len());
    words.push((u32::from(stage_kind) << 16) | 0x0050);
    words.push((2 + body.len()) as u32);
    words.extend_from_slice(body);
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn build_split_cp_hs_dxbc() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend(sm5_insn(SM5_OP_HS_DECLS, &[]));
    body.extend(sm5_insn(
        SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT | (4 << 11),
        &[],
    ));
    body.extend(sm5_insn(
        SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT | (4 << 11),
        &[],
    ));
    body.extend(sm5_insn(SM5_OP_DCL_TESS_DOMAIN | (3 << 11), &[])); // quad
    body.extend(sm5_insn(SM5_OP_DCL_TESS_PARTITIONING | (1 << 11), &[])); // integer
    body.extend(sm5_insn(SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE | (3 << 11), &[])); // tri_cw

    body.extend(sm5_insn(SM5_OP_HS_CONTROL_POINT_PHASE, &[]));
    // dcl_input vOutputControlPointID (reg_type 22, 0-D)
    body.extend(sm5_insn(SM5_OP_DCL_INPUT, &[sm5_op_tok(0, 0, 0, 22, 0)]));
    // dcl_input v[4][0].xyz (reg_type 1 = Input, 2-D, indices [4, 0], mask 0x7)
    body.extend(sm5_insn(
        SM5_OP_DCL_INPUT,
        &[sm5_op_tok(2, 0, 0x7, 1, 2), 4, 0],
    ));
    // dcl_output o0.xyz (split mask 0x7)
    body.extend(sm5_insn(
        SM5_OP_DCL_OUTPUT,
        &[sm5_op_tok(2, 0, 0x7, 2, 1), 0],
    ));
    // dcl_output o0.w (split mask 0x8)
    body.extend(sm5_insn(
        SM5_OP_DCL_OUTPUT,
        &[sm5_op_tok(2, 0, 0x8, 2, 1), 0],
    ));
    body.extend(sm5_insn(SM5_OP_DCL_TEMPS, &[1]));
    // utof r0.x, vOutputControlPointID
    body.extend(sm5_insn(
        SM5_OP_UTOF,
        &[sm5_op_tok(2, 0, 0x1, 0, 1), 0, sm5_op_tok(1, 0, 0, 22, 0)],
    ));
    // mul o0.w, r0.x, l(0.25)
    body.extend(sm5_insn(
        SM5_OP_MUL,
        &[
            sm5_op_tok(2, 0, 0x8, 2, 1),
            0,
            sm5_op_tok(2, 2, 0, 0, 1),
            0,
            sm5_op_tok(1, 0, 0, 4, 0),
            0.25f32.to_bits(),
        ],
    ));
    // mov r0.x, vOutputControlPointID
    body.extend(sm5_insn(
        SM5_OP_MOV,
        &[sm5_op_tok(2, 0, 0x1, 0, 1), 0, sm5_op_tok(1, 0, 0, 22, 0)],
    ));
    // mov o0.xyz, v[r0.x + 0][0].xyzx (2-D Input with dim0 relative+imm index)
    let rel_dim0_tok = sm5_op_tok(2, 1, 0xE4, 1, 2) | (3 << 22);
    body.extend(sm5_insn(
        SM5_OP_MOV,
        &[
            sm5_op_tok(2, 0, 0x7, 2, 1),
            0,
            rel_dim0_tok,
            sm5_op_tok(2, 2, 0, 0, 1),
            0,
            0,
            0,
        ],
    ));
    body.extend(sm5_insn(SM5_OP_RET, &[]));

    // Minimal quad tess factor fork phases.
    for (reg, sb_name) in [(0u32, 11u32), (1, 12), (2, 13), (3, 14), (4, 15), (5, 16)] {
        body.extend(sm5_insn(SM5_OP_HS_FORK_PHASE, &[]));
        body.extend(sm5_insn(
            SM5_OP_DCL_OUTPUT_SIV,
            &[sm5_op_tok(2, 0, 0x1, 2, 1), reg, sb_name],
        ));
        body.extend(sm5_insn(
            SM5_OP_MOV,
            &[
                sm5_op_tok(2, 0, 0x1, 2, 1),
                reg,
                sm5_op_tok(1, 0, 0, 4, 0),
                4.0f32.to_bits(),
            ],
        ));
        body.extend(sm5_insn(SM5_OP_RET, &[]));
    }

    let shex = sm5_wrap_shex(3, &body);
    let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0x7)]);
    let osgn = encode_dxbc_signature_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0x7),
        ("TEXCOORD", 0, 0, 3, 0, 0x8),
    ]);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn build_split_cp_outcp_hs_dxbc() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend(sm5_insn(SM5_OP_HS_DECLS, &[]));
    body.extend(sm5_insn(
        SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT | (4 << 11),
        &[],
    ));
    body.extend(sm5_insn(
        SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT | (4 << 11),
        &[],
    ));
    body.extend(sm5_insn(SM5_OP_DCL_TESS_DOMAIN | (3 << 11), &[]));
    body.extend(sm5_insn(SM5_OP_DCL_TESS_PARTITIONING | (1 << 11), &[]));
    body.extend(sm5_insn(SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE | (3 << 11), &[]));
    body.extend(sm5_insn(SM5_OP_HS_CONTROL_POINT_PHASE, &[]));
    body.extend(sm5_insn(SM5_OP_DCL_INPUT, &[sm5_op_tok(0, 0, 0, 22, 0)]));
    body.extend(sm5_insn(
        SM5_OP_DCL_INPUT,
        &[sm5_op_tok(2, 0, 0x7, 1, 2), 4, 0],
    ));
    // Split declarations using OutputControlPoint (reg_type 26) on the same register 0.
    body.extend(sm5_insn(
        SM5_OP_DCL_OUTPUT,
        &[sm5_op_tok(2, 0, 0x7, 26, 2), 4, 0],
    ));
    body.extend(sm5_insn(
        SM5_OP_DCL_OUTPUT,
        &[sm5_op_tok(2, 0, 0x8, 26, 2), 4, 0],
    ));
    body.extend(sm5_insn(
        SM5_OP_MOV,
        &[
            sm5_op_tok(2, 0, 0x7, 2, 1),
            0,
            sm5_op_tok(2, 1, 0xE4, 1, 2),
            0,
            0,
        ],
    ));
    body.extend(sm5_insn(
        SM5_OP_MOV,
        &[
            sm5_op_tok(2, 0, 0x8, 2, 1),
            0,
            sm5_op_tok(1, 0, 0, 4, 0),
            1.0f32.to_bits(),
        ],
    ));
    body.extend(sm5_insn(SM5_OP_RET, &[]));
    for (reg, sb_name) in [(0u32, 11u32), (1, 12), (2, 13), (3, 14), (4, 15), (5, 16)] {
        body.extend(sm5_insn(SM5_OP_HS_FORK_PHASE, &[]));
        body.extend(sm5_insn(
            SM5_OP_DCL_OUTPUT_SIV,
            &[sm5_op_tok(2, 0, 0x1, 2, 1), reg, sb_name],
        ));
        body.extend(sm5_insn(
            SM5_OP_MOV,
            &[
                sm5_op_tok(2, 0, 0x1, 2, 1),
                reg,
                sm5_op_tok(1, 0, 0, 4, 0),
                2.0f32.to_bits(),
            ],
        ));
        body.extend(sm5_insn(SM5_OP_RET, &[]));
    }
    let shex = sm5_wrap_shex(3, &body);
    let isgn = encode_dxbc_signature_chunk(&[("POSITION", 0, 0, 3, 0, 0x7)]);
    let osgn = encode_dxbc_signature_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0x7),
        ("TEXCOORD", 0, 0, 3, 0, 0x8),
    ]);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn build_partial_ds_dxbc() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend(sm5_insn(
        SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT | (4 << 11),
        &[],
    ));
    body.extend(sm5_insn(SM5_OP_DCL_TESS_DOMAIN | (3 << 11), &[]));
    // dcl_input vDomain.xy (reg_type 28)
    body.extend(sm5_insn(SM5_OP_DCL_INPUT, &[sm5_op_tok(2, 0, 0x3, 28, 0)]));
    // dcl_input vicp[4][0].xy (reg_type 25 = InputControlPoint, indices [4, 0], mask 0x3)
    body.extend(sm5_insn(
        SM5_OP_DCL_INPUT,
        &[sm5_op_tok(2, 0, 0x3, 25, 2), 4, 0],
    ));
    // dcl_output_siv o0.xyzw, position
    body.extend(sm5_insn(
        SM5_OP_DCL_OUTPUT_SIV,
        &[sm5_op_tok(2, 0, 0xF, 2, 1), 0, 1],
    ));
    // add o0.xy, vicp[0][0].xyxx, vDomain.xyxx
    body.extend(sm5_insn(
        SM5_OP_ADD,
        &[
            sm5_op_tok(2, 0, 0x3, 2, 1),
            0,
            sm5_op_tok(2, 1, 0x44, 25, 2),
            0,
            0,
            sm5_op_tok(2, 1, 0x44, 28, 0),
        ],
    ));
    // mov o0.zw, l(0, 0, 0.5, 1.0)
    body.extend(sm5_insn(
        SM5_OP_MOV,
        &[
            sm5_op_tok(2, 0, 0xC, 2, 1),
            0,
            sm5_op_tok(2, 0, 0, 4, 0),
            0,
            0,
            0.5f32.to_bits(),
            1.0f32.to_bits(),
        ],
    ));
    body.extend(sm5_insn(SM5_OP_RET, &[]));

    let shex = sm5_wrap_shex(4, &body);
    let isgn = encode_dxbc_signature_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0x7),
        ("TEXCOORD", 0, 0, 3, 0, 0x8),
    ]);
    let osgn = encode_dxbc_signature_chunk(&[("SV_POSITION", 0, 1, 3, 0, 0xF)]);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

struct IoLocations {
    inputs: Vec<(u32, u32)>,
    outputs: Vec<(u32, u32)>,
    by_location: BTreeMap<u32, (u32, u32)>,
}

fn collect_io_locations(words: &[u32]) -> IoLocations {
    let mut locs: BTreeMap<u32, u32> = BTreeMap::new();
    let mut ptrs: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut vars: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    for (op, ops) in iter_spv(words) {
        match op {
            OP_DECORATE if ops.len() == 3 && ops[1] == DEC_LOCATION => {
                locs.insert(ops[0], ops[2]);
            }
            OP_TYPE_POINTER if ops.len() == 3 => {
                ptrs.insert(ops[0], (ops[1], ops[2]));
            }
            OP_VARIABLE if ops.len() >= 3 => {
                vars.insert(ops[1], (ops[0], ops[2]));
            }
            _ => {}
        }
    }
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut by_location = BTreeMap::new();
    for (vid, loc) in locs {
        if let Some(&(ptr_ty, sc)) = vars.get(&vid) {
            if let Some(&(_, pointee)) = ptrs.get(&ptr_ty) {
                by_location.insert(loc, (sc, pointee));
            }
            if sc == SC_INPUT {
                inputs.push((vid, loc));
            } else if sc == SC_OUTPUT {
                outputs.push((vid, loc));
            }
        }
    }
    inputs.sort_by_key(|&(_, l)| l);
    outputs.sort_by_key(|&(_, l)| l);
    IoLocations {
        inputs,
        outputs,
        by_location,
    }
}

fn type_signature(words: &[u32], ty_id: u32) -> String {
    let mut floats = BTreeMap::new();
    let mut vecs = BTreeMap::new();
    let mut arrs = BTreeMap::new();
    let mut consts = BTreeMap::new();
    for (op, ops) in iter_spv(words) {
        match op {
            OP_TYPE_FLOAT if ops.len() >= 2 => {
                floats.insert(ops[0], ops[1]);
            }
            OP_TYPE_VECTOR if ops.len() >= 3 => {
                vecs.insert(ops[0], (ops[1], ops[2]));
            }
            OP_TYPE_ARRAY if ops.len() >= 3 => {
                arrs.insert(ops[0], (ops[1], ops[2]));
            }
            OP_CONSTANT if ops.len() >= 3 => {
                consts.insert(ops[1], ops[2]);
            }
            _ => {}
        }
    }
    if let Some(&(elem, len_id)) = arrs.get(&ty_id) {
        let len = consts.get(&len_id).copied().unwrap_or(0);
        if let Some(&(sc, cnt)) = vecs.get(&elem) {
            let w = floats.get(&sc).copied().unwrap_or(0);
            return format!("f{w}x{cnt}[{len}]");
        }
    }
    format!("ty{ty_id}")
}

fn check_opt_idempotent(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] first spv_opt failed: {e}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] second spv_opt failed: {e}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("[{label}] double-opt validate_spirv failed: {e}"));
    assert_eq!(opt1, opt2, "[{label}] double-opt must be idempotent");
    opt1
}

#[test]
fn entry481_hs_split_cp_output_and_ds_partial_input_interface() {
    for (name, hs_bytes) in [
        ("hs_output_split", build_split_cp_hs_dxbc()),
        ("hs_outcp_split", build_split_cp_outcp_hs_dxbc()),
    ] {
        let hs_c = parse_dxbc_container(&hs_bytes).expect("parse HS DXBC");
        let hs_res = lower_dxbc_to_spirv(&hs_c, "main", WaveTarget::Wave32, None)
            .expect("lower HS to SPIR-V");
        let hs_opt = check_opt_idempotent(&hs_res.spirv.words, name);

        let hs_io = collect_io_locations(&hs_res.spirv.words);
        let in_loc_nums: Vec<u32> = hs_io.inputs.iter().map(|&(_, l)| l).collect();
        let out_loc_nums: Vec<u32> = hs_io.outputs.iter().map(|&(_, l)| l).collect();
        assert_eq!(
            in_loc_nums,
            vec![0],
            "[{name}] expected only Input Location 0 (no bogus Location 4), got {in_loc_nums:?}"
        );
        assert_eq!(
            out_loc_nums,
            vec![0],
            "[{name}] expected single coherent Output Location 0, got {out_loc_nums:?}"
        );

        let hs_in_var = hs_io.inputs[0].0;
        let hs_out_var = hs_io.outputs[0].0;
        let hs_in_sig = type_signature(&hs_res.spirv.words, hs_io.by_location[&0].1);
        let mut ptrs = BTreeMap::new();
        let mut vars = BTreeMap::new();
        let mut access_in_from_dyn = false;
        for (op, ops) in iter_spv(&hs_res.spirv.words) {
            match op {
                OP_TYPE_POINTER if ops.len() == 3 => {
                    ptrs.insert(ops[0], ops[2]);
                }
                OP_VARIABLE if ops.len() >= 3 => {
                    vars.insert(ops[1], ops[0]);
                }
                OP_ACCESS_CHAIN if ops.len() >= 4 && ops[2] == hs_in_var => {
                    access_in_from_dyn = true;
                }
                _ => {}
            }
        }
        let hs_in_pointee = ptrs[&vars[&hs_in_var]];
        let hs_out_pointee = ptrs[&vars[&hs_out_var]];
        assert_eq!(
            type_signature(&hs_res.spirv.words, hs_in_pointee),
            "f32x4[4]",
            "[{name}] HS input Location 0 must be vec4[4] (got {hs_in_sig})"
        );
        assert_eq!(
            type_signature(&hs_res.spirv.words, hs_out_pointee),
            "f32x4[4]",
            "[{name}] HS output Location 0 must be vec4[4]"
        );
        assert!(
            access_in_from_dyn,
            "[{name}] HS must access Input Location 0 array elements"
        );
        let hs_opt_io = collect_io_locations(&hs_opt);
        assert_eq!(hs_opt_io.outputs.len(), 1);
    }

    let ds_bytes = build_partial_ds_dxbc();
    let ds_c = parse_dxbc_container(&ds_bytes).expect("parse DS DXBC");
    let ds_res =
        lower_dxbc_to_spirv(&ds_c, "main", WaveTarget::Wave32, None).expect("lower DS to SPIR-V");
    let _ = check_opt_idempotent(&ds_res.spirv.words, "ds_partial_input");
    let ds_io = collect_io_locations(&ds_res.spirv.words);
    assert_eq!(
        ds_io.inputs.iter().map(|&(_, l)| l).collect::<Vec<_>>(),
        vec![0],
        "DS must declare single Input Location 0"
    );
    let mut ptrs = BTreeMap::new();
    let mut vars = BTreeMap::new();
    for (op, ops) in iter_spv(&ds_res.spirv.words) {
        if op == OP_TYPE_POINTER && ops.len() == 3 {
            ptrs.insert(ops[0], ops[2]);
        } else if op == OP_VARIABLE && ops.len() >= 3 {
            vars.insert(ops[1], ops[0]);
        }
    }
    assert_eq!(
        type_signature(&ds_res.spirv.words, ptrs[&vars[&ds_io.inputs[0].0]]),
        "f32x4[4]",
        "DS Input Location 0 must match HS Output Location 0 (vec4[4])"
    );
}

fn collect_dxbc_struct_strides(bytes: &[u8]) -> BTreeMap<u32, u32> {
    let c = parse_dxbc_container(bytes).expect("parse DXBC container");
    let prog = c.sm5_program.as_ref().expect("SM5 program present");
    let mut out = BTreeMap::new();
    for insn in &prog.instructions {
        if insn.opcode == Sm5Opcode::DclResourceStructured {
            let slot = insn
                .operands
                .first()
                .and_then(|o| {
                    if o.indices.len() >= 2 {
                        Some(o.indices[1])
                    } else {
                        o.indices.first().copied()
                    }
                })
                .unwrap_or(0);
            let stride = insn.scalar_args.first().copied().unwrap_or(0);
            out.insert(slot, stride);
        }
    }
    out
}

fn collect_array_strides(words: &[u32]) -> BTreeSet<u32> {
    iter_spv(words)
        .into_iter()
        .filter(|&(op, ops)| op == OP_DECORATE && ops.len() >= 3 && ops[1] == DEC_ARRAY_STRIDE)
        .map(|(_, ops)| ops[2])
        .collect()
}

fn collect_caps(words: &[u32]) -> BTreeSet<u32> {
    iter_spv(words)
        .into_iter()
        .filter(|&(op, ops)| op == OP_CAPABILITY && !ops.is_empty())
        .map(|(_, ops)| ops[0])
        .collect()
}

fn wrap_hlsl(target: &str, decls: &str, body: &str) -> (&'static str, String) {
    match target {
        "cs_6_6" => (
            "main",
            format!(
                "{decls}\n[numthreads(8, 1, 1)]\nvoid main(uint3 dtid : SV_DispatchThreadID) {{\n    uint idx = dtid.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gSink[idx] = outv;\n}}\n"
            ),
        ),
        "ps_6_6" => (
            "main",
            format!(
                "{decls}\nfloat4 main(float4 pos : SV_Position) : SV_Target0 {{\n    uint idx = (uint)pos.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gSink[idx] = outv;\n    return outv;\n}}\n"
            ),
        ),
        "vs_6_6" => (
            "main",
            format!(
                "{decls}\nfloat4 main(uint vid : SV_VertexID) : SV_Position {{\n    uint idx = vid;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gSink[idx] = outv;\n    return outv;\n}}\n"
            ),
        ),
        "ms_6_5" => (
            "main",
            format!(
                "{decls}\nstruct Vert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint3 gtid : SV_GroupThreadID, out vertices Vert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    uint idx = gtid.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gSink[idx] = outv;\n    if (idx == 0) {{ verts[0].pos = outv; verts[1].pos = float4(1.0, 0.0, 0.0, 1.0); verts[2].pos = float4(0.0, 1.0, 0.0, 1.0); tris[0] = uint3(0, 1, 2); }}\n}}\n"
            ),
        ),
        "as_6_5" => (
            "main",
            format!(
                "{decls}\nstruct Payload {{ float4 v; }};\ngroupshared Payload gPayload;\n[numthreads(8, 1, 1)]\nvoid main(uint3 gtid : SV_GroupThreadID) {{\n    uint idx = gtid.x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gSink[idx] = outv;\n    if (idx == 0) {{ gPayload.v = outv; }}\n    DispatchMesh(1, 1, 1, gPayload);\n}}\n"
            ),
        ),
        "lib_6_5" => (
            "main",
            format!(
                "{decls}\n[shader(\"raygeneration\")]\nvoid main() {{\n    uint idx = DispatchRaysIndex().x;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gSink[idx] = outv;\n}}\n"
            ),
        ),
        other => panic!("unsupported target {other}"),
    }
}

#[test]
fn entry481_non_dx12u_hlsl_16bit_std430_strides() {
    let decls = r#"
struct S16One { float16_t a; };
struct S16Pair { float16_t a; float16_t b; };
struct S16Pad { float16_t a; float16_t4 b; };
struct S16Nested { float16_t4 v[2]; uint16_t2 u[3]; };
struct S16Mix32 { float16_t a; float b; };
struct S32Keep { float3 a; float b; };
struct S64Keep { double a; float b; };
StructuredBuffer<float16_t> gF16 : register(t0);
StructuredBuffer<int16_t> gI16 : register(t1);
StructuredBuffer<uint16_t> gU16 : register(t2);
StructuredBuffer<int16_t2> gI16V2 : register(t3);
StructuredBuffer<uint16_t2> gU16V2 : register(t4);
StructuredBuffer<float16_t3> gF16V3 : register(t5);
StructuredBuffer<float16_t4> gF16V4 : register(t6);
StructuredBuffer<S16One> gOne : register(t7);
StructuredBuffer<S16Pair> gPair : register(t8);
StructuredBuffer<S16Pad> gPad : register(t9);
StructuredBuffer<S16Nested> gNested : register(t10);
StructuredBuffer<S16Mix32> gMix32 : register(t11);
StructuredBuffer<S32Keep> gKeep32 : register(t12);
StructuredBuffer<S64Keep> gKeep64 : register(t13);
RWStructuredBuffer<float4> gSink : register(u0);
"#;
    let body = r#"
    float s = (float)gF16[idx] + (float)gI16[idx] + (float)gU16[idx];
    int16_t2 iv = gI16V2[idx];
    uint16_t2 uv = gU16V2[idx];
    float16_t3 v3 = gF16V3[idx];
    float16_t4 v4 = gF16V4[idx];
    S16One o = gOne[idx];
    S16Pair p = gPair[idx];
    S16Pad pd = gPad[idx];
    S16Nested n = gNested[idx];
    S16Mix32 m32 = gMix32[idx];
    S32Keep k32 = gKeep32[idx];
    S64Keep k64 = gKeep64[idx];
    outv = float4(
        s + (float)iv.x + (float)uv.y + (float)v3.z,
        (float)v4.w + (float)o.a + (float)p.b + (float)pd.b.x,
        (float)n.v[1].w + (float)n.u[2].y + (float)m32.a + m32.b,
        k32.b + (float)k64.a + k64.b
    );
"#;
    let expected: &[(u32, u32)] = &[
        (0, 2),   // float16_t
        (1, 2),   // int16_t
        (2, 2),   // uint16_t
        (3, 4),   // int16_t2
        (4, 4),   // uint16_t2
        (5, 6),   // float16_t3 direct byte size
        (6, 8),   // float16_t4
        (7, 2),   // S16One
        (8, 4),   // S16Pair
        (9, 16),  // S16Pad
        (10, 32), // S16Nested
        (11, 8),  // S16Mix32
        (12, 16), // S32Keep
        (13, 16), // S64Keep
    ];

    for target in ["cs_6_6", "ps_6_6", "vs_6_6"] {
        let (entry, src) = wrap_hlsl(target, decls, body);
        let opts = HlslCompileOptions {
            source_name: "e481_s16.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        };
        let dxbc = compile_hlsl_to_dxbc(&src, &opts)
            .unwrap_or_else(|e| panic!("[{target}] compile_hlsl_to_dxbc failed: {e}"));
        let strides = collect_dxbc_struct_strides(&dxbc);
        for &(slot, exp) in expected {
            assert_eq!(
                strides.get(&slot).copied(),
                Some(exp),
                "[{target}] slot t{slot} expected DXBC stride {exp}, got {:?}",
                strides.get(&slot)
            );
        }

        // Verify float16_t4 alone on SM5 does NOT emit bogus ArrayStride=16 (Entry #476 fix).
        let f16_only_decls = r#"
StructuredBuffer<float16_t4> gF16In : register(t0);
RWStructuredBuffer<float16_t4> gF16Out : register(u0);
RWStructuredBuffer<float4> gSink : register(u1);
"#;
        let f16_only_body = "    float16_t4 v = gF16In[idx];\n    gF16Out[idx] = v;\n    outv = float4((float)v.x, (float)v.y, (float)v.z, (float)v.w);";
        let (e2, s2) = wrap_hlsl(target, f16_only_decls, f16_only_body);
        let opts2 = HlslCompileOptions {
            source_name: "e481_f16_only.hlsl",
            entry_point: e2,
            target,
            defines: &[],
            flags: 0,
        };
        let res2 = compile_hlsl_to_spirv(&s2, &opts2)
            .unwrap_or_else(|e| panic!("[{target}] compile_hlsl_to_spirv failed: {e}"));
        let _ = check_opt_idempotent(&res2.spirv.words, &format!("e481_f16_{target}"));
        let spv_strides = collect_array_strides(&res2.spirv.words);
        assert!(
            !spv_strides.contains(&16),
            "[{target}] float16_t4 must NOT emit bogus ArrayStride=16, got {spv_strides:?}"
        );
        let caps = collect_caps(&res2.spirv.words);
        assert!(
            !caps.contains(&CAP_FLOAT16) && !caps.contains(&CAP_INT16),
            "[{target}] SM5 float16_t4 must stay on 32-bit registers without Float16/Int16 caps"
        );
    }

    // Confirm DX12U stages continue emitting exact 2/4/8 SPIR-V ArrayStrides.
    let dx12u_decls = r#"
StructuredBuffer<float16_t> gF16 : register(t0);
StructuredBuffer<int16_t2> gI16V2 : register(t1);
StructuredBuffer<float16_t4> gF16V4 : register(t2);
RWStructuredBuffer<float4> gSink : register(u0);
"#;
    let dx12u_body = "    float16_t s = gF16[idx];\n    int16_t2 i = gI16V2[idx];\n    float16_t4 v = gF16V4[idx];\n    outv = float4((float)s, (float)i.x, (float)v.z, (float)v.w);";
    for target in ["ms_6_5", "as_6_5", "lib_6_5"] {
        let (entry, src) = wrap_hlsl(target, dx12u_decls, dx12u_body);
        let opts = HlslCompileOptions {
            source_name: "e481_dx12u_s16.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        };
        let res = compile_hlsl_to_spirv(&src, &opts)
            .unwrap_or_else(|e| panic!("[{target}] compile_hlsl_to_spirv failed: {e}"));
        let _ = check_opt_idempotent(&res.spirv.words, &format!("e481_dx12u_{target}"));
        let strides = collect_array_strides(&res.spirv.words);
        let caps = collect_caps(&res.spirv.words);
        assert!(caps.contains(&CAP_STORAGE_BUFFER_16BIT_ACCESS));
        for exp in [2u32, 4, 8] {
            assert!(
                strides.contains(&exp),
                "[{target}] missing ArrayStride={exp} in {strides:?}"
            );
        }
    }
}

struct SpvW {
    words: Vec<u32>,
}

impl SpvW {
    fn new(bound: u32) -> Self {
        Self {
            words: vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0],
        }
    }

    fn emit(&mut self, op: u16, ops: &[u32]) {
        let wc = (1 + ops.len()) as u32;
        self.words.push((wc << 16) | u32::from(op));
        self.words.extend_from_slice(ops);
    }

    fn emit_preamble(&mut self, main_id: u32, extra_caps: &[u32]) {
        self.emit(OP_CAPABILITY, &[CAP_SHADER]);
        for &c in extra_caps {
            self.emit(OP_CAPABILITY, &[c]);
        }
        self.emit(OP_MEMORY_MODEL, &[0, 1]);
        self.emit(
            OP_ENTRY_POINT,
            &[EXEC_MODEL_GL_COMPUTE, main_id, 0x6E69_616D, 0],
        );
        self.emit(OP_EXECUTION_MODE, &[main_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
    }
}

#[test]
fn entry481_validator_cfg_and_return_unit_tests() {
    // 1. Positive: valid OpBranch, OpBranchConditional (bool), OpSwitch (32-bit), OpReturnValue, OpReturn.
    {
        let mut w = SpvW::new(40);
        w.emit_preamble(10, &[]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_BOOL, &[2]);
        w.emit(OP_TYPE_INT, &[3, 32, 0]);
        w.emit(OP_TYPE_FLOAT, &[4, 32]);
        w.emit(OP_TYPE_FUNCTION, &[5, 1]);
        w.emit(OP_TYPE_FUNCTION, &[6, 3]);
        w.emit(OP_CONSTANT_TRUE, &[2, 7]);
        w.emit(OP_CONSTANT, &[3, 8, 1]);
        w.emit(OP_CONSTANT, &[3, 9, 2]);
        // Helper returning u32 with OpBranch, OpBranchConditional, OpSwitch, OpReturnValue.
        w.emit(OP_FUNCTION, &[3, 11, 0, 6]);
        w.emit(OP_LABEL, &[12]);
        w.emit(OP_BRANCH, &[13]);
        w.emit(OP_LABEL, &[13]);
        w.emit(OP_SELECTION_MERGE, &[16, 0]);
        w.emit(OP_BRANCH_CONDITIONAL, &[7, 14, 15]);
        w.emit(OP_LABEL, &[14]);
        w.emit(OP_BRANCH, &[16]);
        w.emit(OP_LABEL, &[15]);
        w.emit(OP_BRANCH, &[16]);
        w.emit(OP_LABEL, &[16]);
        w.emit(OP_SELECTION_MERGE, &[19, 0]);
        w.emit(OP_SWITCH, &[8, 18, 1, 17, 2, 18]);
        w.emit(OP_LABEL, &[17]);
        w.emit(OP_RETURN_VALUE, &[8]);
        w.emit(OP_LABEL, &[18]);
        w.emit(OP_BRANCH, &[19]);
        w.emit(OP_LABEL, &[19]);
        w.emit(OP_RETURN_VALUE, &[9]);
        w.emit(OP_FUNCTION_END, &[]);
        // Main void calling helper.
        w.emit(OP_FUNCTION, &[1, 10, 0, 5]);
        w.emit(OP_LABEL, &[20]);
        w.emit(OP_FUNCTION_CALL, &[3, 21, 11]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        validate_spirv(&w.words).expect("valid CFG and OpReturnValue module must pass");
    }

    // 2. Positive: valid 64-bit OpSwitch (3-word case entries: lo, hi, label).
    {
        let mut w = SpvW::new(30);
        w.emit_preamble(10, &[CAP_INT64]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_INT, &[2, 64, 0]);
        w.emit(OP_TYPE_FUNCTION, &[3, 1]);
        w.emit(OP_CONSTANT, &[2, 4, 1, 0]);
        w.emit(OP_FUNCTION, &[1, 10, 0, 3]);
        w.emit(OP_LABEL, &[11]);
        w.emit(OP_SELECTION_MERGE, &[14, 0]);
        w.emit(OP_SWITCH, &[4, 13, 1, 0, 12, 2, 0, 13]);
        w.emit(OP_LABEL, &[12]);
        w.emit(OP_BRANCH, &[14]);
        w.emit(OP_LABEL, &[13]);
        w.emit(OP_BRANCH, &[14]);
        w.emit(OP_LABEL, &[14]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        validate_spirv(&w.words).expect("valid 64-bit OpSwitch must pass");
    }

    // 3. Negative: OpBranch to label in another function.
    {
        let mut w = SpvW::new(30);
        w.emit_preamble(10, &[]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_FUNCTION, &[2, 1]);
        w.emit(OP_FUNCTION, &[1, 11, 0, 2]);
        w.emit(OP_LABEL, &[12]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        w.emit(OP_FUNCTION, &[1, 10, 0, 2]);
        w.emit(OP_LABEL, &[13]);
        w.emit(OP_BRANCH, &[12]);
        w.emit(OP_FUNCTION_END, &[]);
        assert!(
            validate_spirv(&w.words).is_err(),
            "cross-function OpBranch must fail"
        );
    }

    // 4. Negative: OpBranch with missing target operand.
    {
        let mut w = SpvW::new(20);
        w.emit_preamble(10, &[]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_FUNCTION, &[2, 1]);
        w.emit(OP_FUNCTION, &[1, 10, 0, 2]);
        w.emit(OP_LABEL, &[11]);
        w.emit(OP_BRANCH, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        assert!(
            validate_spirv(&w.words).is_err(),
            "empty OpBranch must fail"
        );
    }

    // 5. Negative: OpBranchConditional with non-bool (i32) condition.
    {
        let mut w = SpvW::new(20);
        w.emit_preamble(10, &[]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_INT, &[2, 32, 0]);
        w.emit(OP_TYPE_FUNCTION, &[3, 1]);
        w.emit(OP_CONSTANT, &[2, 4, 1]);
        w.emit(OP_FUNCTION, &[1, 10, 0, 3]);
        w.emit(OP_LABEL, &[11]);
        w.emit(OP_SELECTION_MERGE, &[13, 0]);
        w.emit(OP_BRANCH_CONDITIONAL, &[4, 12, 13]);
        w.emit(OP_LABEL, &[12]);
        w.emit(OP_BRANCH, &[13]);
        w.emit(OP_LABEL, &[13]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&w.words).expect_err("non-bool OpBranchConditional must fail");
        assert!(
            err.to_string().contains("OpTypeBool"),
            "unexpected error: {err}"
        );
    }

    // 6. Negative: OpBranchConditional with undefined false label.
    {
        let mut w = SpvW::new(30);
        w.emit_preamble(10, &[]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_BOOL, &[2]);
        w.emit(OP_TYPE_FUNCTION, &[3, 1]);
        w.emit(OP_CONSTANT_TRUE, &[2, 4]);
        w.emit(OP_FUNCTION, &[1, 10, 0, 3]);
        w.emit(OP_LABEL, &[11]);
        w.emit(OP_BRANCH_CONDITIONAL, &[4, 12, 25]);
        w.emit(OP_LABEL, &[12]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        assert!(
            validate_spirv(&w.words).is_err(),
            "undefined OpBranchConditional target must fail"
        );
    }

    // 7. Negative: OpSwitch with non-int (f32) selector.
    {
        let mut w = SpvW::new(20);
        w.emit_preamble(10, &[]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_FLOAT, &[2, 32]);
        w.emit(OP_TYPE_FUNCTION, &[3, 1]);
        w.emit(OP_CONSTANT, &[2, 4, 1.0f32.to_bits()]);
        w.emit(OP_FUNCTION, &[1, 10, 0, 3]);
        w.emit(OP_LABEL, &[11]);
        w.emit(OP_SELECTION_MERGE, &[12, 0]);
        w.emit(OP_SWITCH, &[4, 12]);
        w.emit(OP_LABEL, &[12]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&w.words).expect_err("non-int OpSwitch selector must fail");
        assert!(
            err.to_string().contains("OpTypeInt"),
            "unexpected error: {err}"
        );
    }

    // 8. Negative: OpSwitch with cross-function case target.
    {
        let mut w = SpvW::new(30);
        w.emit_preamble(10, &[]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_INT, &[2, 32, 0]);
        w.emit(OP_TYPE_FUNCTION, &[3, 1]);
        w.emit(OP_CONSTANT, &[2, 4, 0]);
        w.emit(OP_FUNCTION, &[1, 11, 0, 3]);
        w.emit(OP_LABEL, &[12]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        w.emit(OP_FUNCTION, &[1, 10, 0, 3]);
        w.emit(OP_LABEL, &[13]);
        w.emit(OP_SELECTION_MERGE, &[14, 0]);
        w.emit(OP_SWITCH, &[4, 14, 0, 12]);
        w.emit(OP_LABEL, &[14]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        assert!(
            validate_spirv(&w.words).is_err(),
            "cross-function OpSwitch case label must fail"
        );
    }

    // 9. Negative: OpSwitch with malformed 64-bit tail length.
    {
        let mut w = SpvW::new(30);
        w.emit_preamble(10, &[CAP_INT64]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_INT, &[2, 64, 0]);
        w.emit(OP_TYPE_FUNCTION, &[3, 1]);
        w.emit(OP_CONSTANT, &[2, 4, 1, 0]);
        w.emit(OP_FUNCTION, &[1, 10, 0, 3]);
        w.emit(OP_LABEL, &[11]);
        w.emit(OP_SELECTION_MERGE, &[12, 0]);
        w.emit(OP_SWITCH, &[4, 12, 1, 12]); // only 2 words instead of 3
        w.emit(OP_LABEL, &[12]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        assert!(
            validate_spirv(&w.words).is_err(),
            "malformed 64-bit OpSwitch tail must fail"
        );
    }

    // 10. Negative: OpReturn inside non-void function.
    {
        let mut w = SpvW::new(20);
        w.emit_preamble(10, &[]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_INT, &[2, 32, 0]);
        w.emit(OP_TYPE_FUNCTION, &[3, 2]);
        w.emit(OP_TYPE_FUNCTION, &[4, 1]);
        w.emit(OP_FUNCTION, &[2, 11, 0, 3]);
        w.emit(OP_LABEL, &[12]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        w.emit(OP_FUNCTION, &[1, 10, 0, 4]);
        w.emit(OP_LABEL, &[13]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&w.words).expect_err("OpReturn in non-void fn must fail");
        assert!(
            err.to_string().contains("OpTypeVoid"),
            "unexpected error: {err}"
        );
    }

    // 11. Negative: OpReturnValue inside void function.
    {
        let mut w = SpvW::new(20);
        w.emit_preamble(10, &[]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_INT, &[2, 32, 0]);
        w.emit(OP_TYPE_FUNCTION, &[3, 1]);
        w.emit(OP_CONSTANT, &[2, 4, 7]);
        w.emit(OP_FUNCTION, &[1, 10, 0, 3]);
        w.emit(OP_LABEL, &[11]);
        w.emit(OP_RETURN_VALUE, &[4]);
        w.emit(OP_FUNCTION_END, &[]);
        assert!(
            validate_spirv(&w.words).is_err(),
            "OpReturnValue in void fn must fail"
        );
    }

    // 12. Negative: OpReturnValue type mismatch (returns f32 from u32 function).
    {
        let mut w = SpvW::new(25);
        w.emit_preamble(10, &[]);
        w.emit(OP_TYPE_VOID, &[1]);
        w.emit(OP_TYPE_INT, &[2, 32, 0]);
        w.emit(OP_TYPE_FLOAT, &[3, 32]);
        w.emit(OP_TYPE_FUNCTION, &[4, 2]);
        w.emit(OP_TYPE_FUNCTION, &[5, 1]);
        w.emit(OP_CONSTANT, &[3, 6, 2.0f32.to_bits()]);
        w.emit(OP_FUNCTION, &[2, 11, 0, 4]);
        w.emit(OP_LABEL, &[12]);
        w.emit(OP_RETURN_VALUE, &[6]);
        w.emit(OP_FUNCTION_END, &[]);
        w.emit(OP_FUNCTION, &[1, 10, 0, 5]);
        w.emit(OP_LABEL, &[13]);
        w.emit(OP_RETURN, &[]);
        w.emit(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&w.words).expect_err("OpReturnValue type mismatch must fail");
        assert!(
            err.to_string().contains("mismatch"),
            "unexpected error: {err}"
        );
    }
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

    fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

#[test]
fn entry481_deterministic_fuzz_2640_cases() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let cases_per_stage = 528usize;
    let mut rng = SplitMix64(0xE481_2026_1221_4810);
    let mut total = 0usize;

    let decls = r#"
struct Pack16 { float16_t a; float16_t b; };
struct Mix16 { float16_t4 v; int16_t2 i; uint16_t2 u; };
cbuffer FuzzParams : register(b0) {
    float4 gA;
    float4 gB;
    uint4 gU;
    int4 gI;
};
StructuredBuffer<float16_t4> gF16V4 : register(t0);
RWStructuredBuffer<float16_t4> gF16V4Out : register(u0);
StructuredBuffer<int16_t2> gI16V2 : register(t1);
RWStructuredBuffer<int16_t2> gI16V2Out : register(u1);
StructuredBuffer<Pack16> gPack : register(t2);
StructuredBuffer<Mix16> gMix : register(t3);
RWStructuredBuffer<float4> gSink : register(u2);

float4 eval_helper(float4 x, uint sel) {
    float4 res = x;
    switch (sel & 3u) {
        case 0u: res = x * 1.25 + float4(0.1, 0.2, 0.3, 0.4); break;
        case 1u: res = clamp(x, float4(-2.0, -2.0, -2.0, -2.0), float4(2.0, 2.0, 2.0, 2.0)); break;
        case 2u: res = abs(x) + float4(0.5, 0.25, 0.125, 0.0); break;
        default: res = x.wzyx; break;
    }
    return res;
}
"#;

    for target in stages {
        for case_i in 0..cases_per_stage {
            let mode = rng.pick(6);
            let k = 1 + rng.pick(7);
            let fk = (k as f32) * 0.25;
            let body = match mode {
                0 => format!(
                    "    float16_t4 a = gF16V4[idx];\n    float16_t4 b = a * float16_t({fk:.2}h) + float16_t4(0.25h, 0.5h, 0.75h, 1.0h);\n    if (idx > {k}u) {{ b = -b; }}\n    gF16V4Out[idx] = b;\n    outv = eval_helper(float4((float)b.x, (float)b.y, (float)b.z, (float)b.w), idx + {k}u);"
                ),
                1 => format!(
                    "    int16_t2 i = gI16V2[idx];\n    int16_t2 r = i + int16_t2({k}, -{k});\n    gI16V2Out[idx] = r;\n    outv = eval_helper(float4((float)r.x, (float)r.y, gA.z, gB.w), (uint)(gU.x + {k}u));"
                ),
                2 => format!(
                    "    Pack16 p = gPack[idx];\n    float acc = (float)p.a + (float)p.b;\n    for (uint j = 0u; j < {k}u; j++) {{ acc = acc * 0.5 + {fk:.2}; }}\n    outv = eval_helper(float4(acc, (float)p.a, (float)p.b, 1.0), idx + {k}u);"
                ),
                3 => format!(
                    "    Mix16 m = gMix[idx];\n    float d = dot(float3((float)m.v.x, (float)m.v.y, (float)m.v.z), float3(1.0, {fk:.2}, 0.5));\n    if ((gU.y & 1u) != 0u) {{ gF16V4Out[idx] = m.v; }} else {{ gI16V2Out[idx] = m.i; }}\n    outv = float4(d, (float)m.v.w, (float)m.i.x, (float)m.u.y);"
                ),
                4 => format!(
                    "    float4 v = lerp(gA, gB, saturate({fk:.2} * 0.25));\n    switch ((gU.x + {k}u) % 4u) {{\n        case 0u: v = v + gA; break;\n        case 1u: v = v - gB; break;\n        case 2u: v = v * {fk:.2}; break;\n        default: v = max(v, float4(0.0, 0.0, 0.0, 0.0)); break;\n    }}\n    outv = eval_helper(v, idx);"
                ),
                _ => format!(
                    "    float4 s = float4(gA.x + {fk:.2}, gB.y, (float)(gI.x + {k}), 1.0);\n    if (s.x > s.y) {{ outv = eval_helper(s, 0u); }} else {{ outv = eval_helper(s.yxzw, 2u); }}"
                ),
            };
            let (entry, src) = wrap_hlsl(target, decls, &body);
            let label = format!("e481_fuzz_{target}_{case_i}");
            let opts = HlslCompileOptions {
                source_name: "e481_fuzz.hlsl",
                entry_point: entry,
                target,
                defines: &[],
                flags: 0,
            };
            let res = compile_hlsl_to_spirv(&src, &opts)
                .unwrap_or_else(|e| panic!("[{label}] compile failed: {e}"));
            let _ = check_opt_idempotent(&res.spirv.words, &label);
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
