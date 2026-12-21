//! Entry #528 integration tests:
//! 1. Vector boolean logical operators (`&&`, `||`, `!`), ternary `boolN ? vecN : vecN`, and
//!    `any(b_nan || b_inf)` (the Entry #526 live RTX 4060 Ti finding) across SM5
//!    (`cs_5_0`/`ps_5_0`), SM6 (`cs_6_6`/`ps_6_6`), and DX12U (`ms_6_5`/`as_6_5`/`lib_6_5`),
//!    verifying all vector lanes are evaluated (no lane-0 collapse) while scalar `&&`/`||`
//!    retains short-circuit `if` lowering.
//! 2. Strengthened `validate_spirv` Rule A (`OpLoad` (61) and `OpStore` (62) type, block
//!    placement, and read-only storage-class checks for `Input`, `UniformConstant`, and
//!    `PushConstant`).
//! 3. Strengthened `validate_spirv` Rule B (basic-block CFG, instruction before first
//!    `OpLabel`, instruction after terminator, unterminated blocks, `OpLabel` arity/bounds,
//!    scalar `OpTypeBool` condition on `OpBranchConditional`, and same-function branch target
//!    checks).
//! 4. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`) covering vector boolean ops, ternary selects, and multi-block
//!    CFG, asserting pre-opt validity, post-opt validity, double-opt byte-for-byte idempotency,
//!    and zero panics.

use al_shader::dxbc::{parse_dxbc_container, Sm5Opcode};
use al_shader::hlsl::{compile_hlsl_to_dxbc, compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use std::collections::BTreeMap;

// SPIR-V header and opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_NOP: u16 = 0;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_I_ADD: u16 = 128;
const OP_ANY: u16 = 154;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_BITWISE_OR: u16 = 196;
const OP_BITWISE_AND: u16 = 197;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// Capabilities
const CAP_SHADER: u32 = 1;

// Execution model and mode
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Storage classes
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;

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

struct SpvBuilder {
    next_id: u32,
    header_caps: Vec<u32>,
    types: Vec<u32>,
    globals: Vec<u32>,
    body: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            header_caps: Vec::new(),
            types: Vec::new(),
            globals: Vec::new(),
            body: Vec::new(),
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit_to(buf: &mut Vec<u32>, op: u16, ops: &[u32]) {
        let wc = (ops.len() + 1) as u32;
        buf.push((wc << 16) | u32::from(op));
        buf.extend_from_slice(ops);
    }

    fn emit_cap(&mut self, op: u16, ops: &[u32]) {
        Self::emit_to(&mut self.header_caps, op, ops);
    }

    fn emit_type(&mut self, op: u16, ops: &[u32]) {
        Self::emit_to(&mut self.types, op, ops);
    }

    fn emit_global(&mut self, op: u16, ops: &[u32]) {
        Self::emit_to(&mut self.globals, op, ops);
    }

    fn emit_body(&mut self, op: u16, ops: &[u32]) {
        Self::emit_to(&mut self.body, op, ops);
    }

    fn finish(self) -> Vec<u32> {
        let mut words = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, self.next_id, 0];
        words.extend_from_slice(&self.header_caps);
        words.extend_from_slice(&self.types);
        words.extend_from_slice(&self.globals);
        words.extend_from_slice(&self.body);
        words
    }
}

fn new_compute_builder() -> (SpvBuilder, u32, u32, u32, u32) {
    let mut b = SpvBuilder::new();
    let entry_id = b.alloc();
    let t_void = b.alloc();
    let t_fn_void = b.alloc();
    let entry_lbl = b.alloc();
    b.emit_cap(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit_cap(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, entry_id];
    ep.extend(encode_str("main"));
    b.emit_cap(OP_ENTRY_POINT, &ep);
    b.emit_cap(
        OP_EXECUTION_MODE,
        &[entry_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );
    b.emit_type(OP_TYPE_VOID, &[t_void]);
    b.emit_type(OP_TYPE_FUNCTION, &[t_fn_void, t_void]);
    (b, entry_id, t_void, t_fn_void, entry_lbl)
}

fn new_fragment_builder_with_iface(iface: &[u32]) -> (SpvBuilder, u32, u32, u32, u32) {
    let mut b = SpvBuilder::new();
    let entry_id = b.alloc();
    let t_void = b.alloc();
    let t_fn_void = b.alloc();
    let entry_lbl = b.alloc();
    b.emit_cap(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit_cap(OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_FRAGMENT, entry_id];
    ep.extend(encode_str("main"));
    ep.extend_from_slice(iface);
    b.emit_cap(OP_ENTRY_POINT, &ep);
    b.emit_cap(OP_EXECUTION_MODE, &[entry_id, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.emit_type(OP_TYPE_VOID, &[t_void]);
    b.emit_type(OP_TYPE_FUNCTION, &[t_fn_void, t_void]);
    (b, entry_id, t_void, t_fn_void, entry_lbl)
}

fn compile_and_check_spv(src: &str, entry: &str, profile: &str, label: &str) -> Vec<u32> {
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
        "{label} ({profile}) optimize_spirv_with_stats is not idempotent"
    );
    compiled.spirv.words
}

fn sm5_opcode_masks(dxbc: &[u8], target: Sm5Opcode) -> Vec<u8> {
    let container = parse_dxbc_container(dxbc).expect("valid DXBC container");
    let prog = container.sm5_program.expect("decoded SM5 program");
    let mut masks = Vec::new();
    for insn in &prog.instructions {
        if insn.opcode == target {
            if let Some(dst) = insn.operands.first() {
                masks.push(dst.write_mask);
            }
        }
    }
    masks
}

fn sm5_count_opcode(dxbc: &[u8], target: Sm5Opcode) -> usize {
    let container = parse_dxbc_container(dxbc).expect("valid DXBC container");
    let prog = container.sm5_program.expect("decoded SM5 program");
    prog.instructions
        .iter()
        .filter(|i| i.opcode == target)
        .count()
}

fn spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut idx = 5usize;
    while idx < words.len() {
        let wc = (words[idx] >> 16) as usize;
        let op = (words[idx] & 0xFFFF) as u16;
        if wc == 0 || idx + wc > words.len() {
            break;
        }
        out.push((op, words[idx + 1..idx + wc].to_vec()));
        idx += wc;
    }
    out
}

fn spv_vector_lens(words: &[u32]) -> (BTreeMap<u32, u32>, u32) {
    let mut bool_ty = 0u32;
    let mut vec_lens = BTreeMap::new();
    for (op, ops) in spv_insts(words) {
        if op == OP_TYPE_BOOL && !ops.is_empty() {
            bool_ty = ops[0];
        } else if op == OP_TYPE_VECTOR && ops.len() == 3 {
            vec_lens.insert(ops[0], ops[2]);
        }
    }
    (vec_lens, bool_ty)
}

fn spv_count_op(words: &[u32], target_op: u16) -> usize {
    spv_insts(words)
        .into_iter()
        .filter(|(op, _)| *op == target_op)
        .count()
}

fn spv_has_vec_op(words: &[u32], target_op: u16, min_lanes: u32) -> bool {
    let (vec_lens, _) = spv_vector_lens(words);
    spv_insts(words).into_iter().any(|(op, ops)| {
        op == target_op
            && ops
                .first()
                .is_some_and(|res_ty| vec_lens.get(res_ty).is_some_and(|&n| n >= min_lanes))
    })
}

fn spv_has_vec_bool_op(words: &[u32], target_op: u16, exact_lanes: u32) -> bool {
    let mut bool_ty = 0u32;
    let mut bool_vecs = BTreeMap::new();
    for (op, ops) in spv_insts(words) {
        if op == OP_TYPE_BOOL && !ops.is_empty() {
            bool_ty = ops[0];
        } else if op == OP_TYPE_VECTOR && ops.len() == 3 && ops[1] == bool_ty {
            bool_vecs.insert(ops[0], ops[2]);
        }
    }
    spv_insts(words).into_iter().any(|(op, ops)| {
        op == target_op
            && ops
                .first()
                .is_some_and(|res_ty| bool_vecs.get(res_ty) == Some(&exact_lanes))
    })
}

// ---------------------------------------------------------------------------
// 1. Vector boolean logical operators across SM5, SM6, and DX12U
// ---------------------------------------------------------------------------

#[test]
fn entry528_sm5_vector_log_and_or_not_ternary_and_entry526_repro() {
    let entry526_src = r#"
StructuredBuffer<float4> gIn : register(t0);
RWStructuredBuffer<uint4> gOut : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    float4 fv = gIn[dtid.x];
    bool4 b_nan = isnan(fv);
    bool4 b_inf = isinf(fv);
    bool4 b_fin = isfinite(fv);
    bool all_fin = all(b_fin);
    bool log_eq = (all_fin == !any(b_nan || b_inf));
    gOut[dtid.x] = uint4(log_eq ? 1u : 0u, any(b_nan) ? 1u : 0u, any(b_inf) ? 1u : 0u, all_fin ? 1u : 0u);
}
"#;
    let opts_cs50 = HlslCompileOptions {
        entry_point: "main",
        target: "cs_5_0",
        source_name: "entry526_repro.hlsl",
        defines: &[],
        flags: 0,
    };
    let dxbc = compile_hlsl_to_dxbc(entry526_src, &opts_cs50).expect("cs_5_0 entry526 repro");
    assert!(
        sm5_opcode_masks(&dxbc, Sm5Opcode::Or).contains(&0xF),
        "b_nan || b_inf must emit 4-lane Or (mask 0xF), got {:?}",
        sm5_opcode_masks(&dxbc, Sm5Opcode::Or)
    );
    assert_eq!(
        sm5_count_opcode(&dxbc, Sm5Opcode::If),
        0,
        "vector b_nan || b_inf must not lower via scalar If"
    );

    // Distinct bool2 / bool3 / bool4 &&, ||, !, float4 && float4, mixed scalar/vec, and ternary.
    let vec_ops_src = r#"
StructuredBuffer<float4> gA : register(t0);
StructuredBuffer<float4> gB : register(t1);
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    float4 a = gA[dtid.x];
    float4 b = gB[dtid.x];
    bool4 ba = a > 0.0;
    bool4 bb = b > 0.0;
    bool4 c_and4 = ba && bb;
    bool4 c_or4  = ba || bb;
    bool4 c_not4 = !c_or4;
    bool3 c_and3 = ba.xyz && bb.xyz;
    bool2 c_or2  = ba.xy || bb.xy;
    bool4 c_f4   = a && b;
    bool  s      = (dtid.x & 1u) != 0u;
    bool4 c_sv   = s && bb;
    bool4 c_vs   = ba || s;
    bool4 comb   = (c_and4 || c_not4) && (c_f4 || (c_sv && c_vs));
    float4 sel4  = comb ? a : b;
    float3 sel3  = c_and3 ? a.xyz : b.xyz;
    float2 sel2  = c_or2 ? a.xy : b.xy;
    gOut[dtid.x] = sel4 + float4(sel3, 0.0) + float4(sel2, 0.0, 0.0);
}
"#;
    let dxbc_ops = compile_hlsl_to_dxbc(
        vec_ops_src,
        &HlslCompileOptions {
            entry_point: "main",
            target: "cs_5_0",
            source_name: "vec_ops.hlsl",
            defines: &[],
            flags: 0,
        },
    )
    .expect("cs_5_0 vec_ops");
    let and_masks = sm5_opcode_masks(&dxbc_ops, Sm5Opcode::And);
    let or_masks = sm5_opcode_masks(&dxbc_ops, Sm5Opcode::Or);
    let ieq_masks = sm5_opcode_masks(&dxbc_ops, Sm5Opcode::Ieq);
    let movc_masks = sm5_opcode_masks(&dxbc_ops, Sm5Opcode::Movc);
    assert!(
        and_masks.contains(&0xF) && and_masks.contains(&0x7),
        "expected bool4 (0xF) and bool3 (0x7) And masks, got {and_masks:?}"
    );
    assert!(
        or_masks.contains(&0xF) && or_masks.contains(&0x3),
        "expected bool4 (0xF) and bool2 (0x3) Or masks, got {or_masks:?}"
    );
    assert!(
        ieq_masks.contains(&0xF),
        "expected bool4 (0xF) Ieq mask for !c_or4, got {ieq_masks:?}"
    );
    assert!(
        movc_masks.contains(&0xF) && movc_masks.contains(&0x7) && movc_masks.contains(&0x3),
        "expected 0xF/0x7/0x3 Movc masks for vector ternary, got {movc_masks:?}"
    );
    assert_eq!(
        sm5_count_opcode(&dxbc_ops, Sm5Opcode::If),
        0,
        "vector logical ops must not emit scalar If"
    );

    // Scalar && and || must still emit short-circuit If.
    let scalar_src = r#"
StructuredBuffer<uint> gData : register(t0);
RWStructuredBuffer<uint> gOut : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    bool ok_and = (i < 4u) && (gData[i] > 10u);
    bool ok_or  = (i == 0u) || (gData[i] == 0u);
    gOut[i] = (ok_and ? 1u : 0u) | (ok_or ? 2u : 0u);
}
"#;
    let dxbc_scalar = compile_hlsl_to_dxbc(
        scalar_src,
        &HlslCompileOptions {
            entry_point: "main",
            target: "cs_5_0",
            source_name: "scalar_short_circuit.hlsl",
            defines: &[],
            flags: 0,
        },
    )
    .expect("cs_5_0 scalar short-circuit");
    assert!(
        sm5_count_opcode(&dxbc_scalar, Sm5Opcode::If) >= 2,
        "scalar && and || must preserve short-circuit If lowering"
    );

    // Pixel shader ps_5_0 vector boolean path.
    let ps_src = r#"
float4 main(float4 pos : SV_Position, float4 a : TEXCOORD0, float4 b : TEXCOORD1) : SV_Target {
    bool4 m = (a > 0.0) && (b > 0.0);
    bool4 n = !(m || (a > 1.0));
    return n ? a : b;
}
"#;
    let dxbc_ps = compile_hlsl_to_dxbc(
        ps_src,
        &HlslCompileOptions {
            entry_point: "main",
            target: "ps_5_0",
            source_name: "vec_bool_ps.hlsl",
            defines: &[],
            flags: 0,
        },
    )
    .expect("ps_5_0 vec bool");
    assert!(sm5_opcode_masks(&dxbc_ps, Sm5Opcode::And).contains(&0xF));
    assert!(sm5_opcode_masks(&dxbc_ps, Sm5Opcode::Or).contains(&0xF));
    assert!(sm5_opcode_masks(&dxbc_ps, Sm5Opcode::Ieq).contains(&0xF));
    assert!(sm5_opcode_masks(&dxbc_ps, Sm5Opcode::Movc).contains(&0xF));

    // Mismatched vector widths must fail with X3017.
    let bad_src = r#"
RWStructuredBuffer<uint> gOut : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    bool2 a = bool2(true, false);
    bool4 b = bool4(true, false, true, false);
    bool2 c = a && b;
    gOut[dtid.x] = c.x ? 1u : 0u;
}
"#;
    let err = compile_hlsl_to_dxbc(
        bad_src,
        &HlslCompileOptions {
            entry_point: "main",
            target: "cs_5_0",
            source_name: "bad_vec_bool.hlsl",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("mismatched vector width in && must fail");
    assert!(
        err.to_string().contains("X3017") || err.to_string().contains("mismatched"),
        "unexpected error for bool2 && bool4: {err}"
    );
}

#[test]
fn entry528_sm6_vector_bool_spirv_pre_post_opt_and_idempotent() {
    let cs_src = r#"
StructuredBuffer<float4> gIn : register(t0);
RWStructuredBuffer<uint4> gOut : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    float4 fv = gIn[dtid.x];
    bool4 b_nan = isnan(fv);
    bool4 b_inf = isinf(fv);
    bool4 b_fin = isfinite(fv);
    bool all_fin = all(b_fin);
    bool log_eq = (all_fin == !any(b_nan || b_inf));
    bool4 neg_fin = !b_fin;
    bool4 both = (fv > 0.0) && b_fin;
    float4 sel = (both || neg_fin) ? fv : float4(0.0, 1.0, 2.0, 3.0);
    bool3 b3 = b_fin.xyz && (fv.xyz < 10.0);
    bool2 b2 = b_nan.xy || b_inf.xy;
    gOut[dtid.x] = uint4(
        log_eq ? 1u : 0u,
        any(b3) ? 1u : 0u,
        any(b2) ? 1u : 0u,
        asuint(sel.y + sel.z + sel.w)
    );
}
"#;
    let cs_spv = compile_and_check_spv(cs_src, "main", "cs_6_6", "entry528_cs66_vec_bool");
    // SM6 lowers through SM5 and scalarizes vector ALU ops into per-lane instructions.
    // Confirm all 4 lanes are represented (either vector op or >=4 scalar ops).
    let cs_or_lanes = spv_count_op(&cs_spv, OP_BITWISE_OR) + spv_count_op(&cs_spv, OP_LOGICAL_OR);
    let cs_and_lanes =
        spv_count_op(&cs_spv, OP_BITWISE_AND) + spv_count_op(&cs_spv, OP_LOGICAL_AND);
    let cs_sel_lanes = spv_count_op(&cs_spv, OP_SELECT);
    assert!(
        spv_has_vec_op(&cs_spv, OP_BITWISE_OR, 4)
            || spv_has_vec_bool_op(&cs_spv, OP_LOGICAL_OR, 4)
            || cs_or_lanes >= 4,
        "cs_6_6 SPIR-V must evaluate all 4 lanes of vector OR (got {cs_or_lanes} scalar ops)"
    );
    assert!(
        spv_has_vec_op(&cs_spv, OP_BITWISE_AND, 3)
            || spv_has_vec_bool_op(&cs_spv, OP_LOGICAL_AND, 4)
            || cs_and_lanes >= 4,
        "cs_6_6 SPIR-V must evaluate vector AND across all lanes (got {cs_and_lanes} scalar ops)"
    );
    assert!(
        spv_has_vec_op(&cs_spv, OP_SELECT, 4) || cs_sel_lanes >= 4,
        "cs_6_6 SPIR-V must emit OpSelect across all 4 lanes for bool4 ternary (got {cs_sel_lanes})"
    );

    let ps_src = r#"
float4 main(float4 pos : SV_Position, float4 a : TEXCOORD0, float4 b : TEXCOORD1) : SV_Target {
    bool4 b_nan = isnan(a);
    bool4 b_inf = isinf(a);
    bool4 mask = !(b_nan || b_inf) && (b > 0.0);
    float4 res = mask ? (a + b) : float4(0.0, 0.0, 0.0, 1.0);
    res.w += any(b_nan || b_inf) ? 0.0 : 1.0;
    return res;
}
"#;
    let ps_spv = compile_and_check_spv(ps_src, "main", "ps_6_6", "entry528_ps66_vec_bool");
    let ps_or_lanes = spv_count_op(&ps_spv, OP_BITWISE_OR) + spv_count_op(&ps_spv, OP_LOGICAL_OR);
    let ps_and_lanes =
        spv_count_op(&ps_spv, OP_BITWISE_AND) + spv_count_op(&ps_spv, OP_LOGICAL_AND);
    let ps_sel_lanes = spv_count_op(&ps_spv, OP_SELECT);
    assert!(
        spv_has_vec_op(&ps_spv, OP_BITWISE_OR, 4)
            || spv_has_vec_bool_op(&ps_spv, OP_LOGICAL_OR, 4)
            || ps_or_lanes >= 4,
        "ps_6_6 SPIR-V must evaluate all 4 lanes of vector OR (got {ps_or_lanes} scalar ops)"
    );
    assert!(
        spv_has_vec_op(&ps_spv, OP_BITWISE_AND, 4)
            || spv_has_vec_bool_op(&ps_spv, OP_LOGICAL_AND, 4)
            || ps_and_lanes >= 4,
        "ps_6_6 SPIR-V must evaluate all 4 lanes of vector AND (got {ps_and_lanes} scalar ops)"
    );
    assert!(
        spv_has_vec_op(&ps_spv, OP_SELECT, 4) || ps_sel_lanes >= 4,
        "ps_6_6 SPIR-V must emit OpSelect across all 4 lanes (got {ps_sel_lanes})"
    );
}

#[test]
fn entry528_dx12u_vector_bool_spirv_ms_as_lib() {
    let ms_src = r#"
struct Vert { float4 pos : SV_Position; float4 col : COLOR0; };
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void main(uint gtid : SV_GroupThreadID, out vertices Vert verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    float4 fv = float4((float)gtid, 1.0, 2.0, -1.0);
    bool4 b_nan = isnan(fv);
    bool4 b_inf = isinf(fv);
    bool4 bad = b_nan || b_inf;
    bool4 ok = !bad && (fv >= 0.0);
    bool3 ok3 = ok.xyz && (fv.xyz < 5.0);
    bool2 ok2 = bad.xy || (fv.xy == 0.0);
    float4 col = ok ? float4(1.0, 0.5, 0.25, 1.0) : float4(0.0, 0.0, 0.0, 1.0);
    col.x += any(bad) ? 0.1 : 0.0;
    col.y += any(ok3) ? 0.1 : 0.0;
    col.z += any(ok2) ? 0.1 : 0.0;
    verts[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);
    verts[gtid].col = col;
    if (gtid == 0) tris[0] = uint3(0, 1, 2);
}
"#;
    let ms_spv = compile_and_check_spv(ms_src, "main", "ms_6_5", "entry528_ms65_vec_bool");
    assert!(
        spv_has_vec_bool_op(&ms_spv, OP_LOGICAL_OR, 4),
        "ms_6_5 must emit OpLogicalOr on bool4"
    );
    assert!(
        spv_has_vec_bool_op(&ms_spv, OP_LOGICAL_AND, 4),
        "ms_6_5 must emit OpLogicalAnd on bool4"
    );
    assert!(
        spv_has_vec_bool_op(&ms_spv, OP_LOGICAL_AND, 3),
        "ms_6_5 must emit OpLogicalAnd on bool3"
    );
    assert!(
        spv_has_vec_bool_op(&ms_spv, OP_LOGICAL_OR, 2),
        "ms_6_5 must emit OpLogicalOr on bool2"
    );
    assert!(
        spv_has_vec_bool_op(&ms_spv, OP_LOGICAL_NOT, 4),
        "ms_6_5 must emit OpLogicalNot on bool4"
    );
    assert!(
        spv_has_vec_op(&ms_spv, OP_SELECT, 4),
        "ms_6_5 must emit OpSelect on float4"
    );
    assert!(
        spv_insts(&ms_spv).iter().any(|(op, _)| *op == OP_ANY),
        "ms_6_5 must emit OpAny"
    );

    let as_src = r#"
struct Payload { uint4 flags; };
groupshared Payload s_payload;
[numthreads(1, 1, 1)]
void main(uint gtid : SV_GroupThreadID) {
    float4 fv = float4((float)gtid, 2.0, -3.0, 4.0);
    bool4 a = (fv > 0.0) && !(isnan(fv) || isinf(fv));
    float4 v = a ? fv : float4(0.0, 0.0, 0.0, 0.0);
    s_payload.flags = uint4(any(a) ? 1u : 0u, (uint)v.x, (uint)v.y, (uint)v.w);
    DispatchMesh(1, 1, 1, s_payload);
}
"#;
    let as_spv = compile_and_check_spv(as_src, "main", "as_6_5", "entry528_as65_vec_bool");
    assert!(spv_has_vec_bool_op(&as_spv, OP_LOGICAL_OR, 4));
    assert!(spv_has_vec_bool_op(&as_spv, OP_LOGICAL_AND, 4));
    assert!(spv_has_vec_bool_op(&as_spv, OP_LOGICAL_NOT, 4));
    assert!(spv_has_vec_op(&as_spv, OP_SELECT, 4));

    let lib_src = r#"
struct RayPayload { float4 color; };
[shader("raygeneration")]
void main() {
    float4 fv = float4(1.0, -2.0, 3.0, 4.0);
    bool4 b = (fv > 0.0) && !(isnan(fv) || isinf(fv));
    bool4 c = b || (fv == 0.0);
    float4 col = c ? fv : float4(0.0, 0.0, 0.0, 1.0);
    uint dummy = any(c) ? 1u : 0u;
    (void)col;
    (void)dummy;
}
"#;
    let lib_spv = compile_and_check_spv(lib_src, "main", "lib_6_5", "entry528_lib65_vec_bool");
    assert!(spv_has_vec_bool_op(&lib_spv, OP_LOGICAL_OR, 4));
    assert!(spv_has_vec_bool_op(&lib_spv, OP_LOGICAL_AND, 4));
    assert!(spv_has_vec_bool_op(&lib_spv, OP_LOGICAL_NOT, 4));
    assert!(spv_has_vec_op(&lib_spv, OP_SELECT, 4));
}

// ---------------------------------------------------------------------------
// 2. Validator Rule A: OpLoad / OpStore type, block, and storage-class hygiene
// ---------------------------------------------------------------------------

#[test]
fn entry528_validator_load_store_positive_and_negative() {
    // Positive: valid Function + Output OpLoad/OpStore with exact pointee match.
    {
        let mut b = SpvBuilder::new();
        let entry_id = b.alloc();
        let t_void = b.alloc();
        let t_fn_void = b.alloc();
        let t_f32 = b.alloc();
        let t_ptr_fn_f32 = b.alloc();
        let t_ptr_out_f32 = b.alloc();
        let out_var = b.alloc();
        let loc_var = b.alloc();
        let c_f32 = b.alloc();
        let loaded = b.alloc();
        let lbl = b.alloc();
        b.emit_cap(OP_CAPABILITY, &[CAP_SHADER]);
        b.emit_cap(OP_MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![EXEC_MODEL_FRAGMENT, entry_id];
        ep.extend(encode_str("main"));
        ep.push(out_var);
        b.emit_cap(OP_ENTRY_POINT, &ep);
        b.emit_cap(OP_EXECUTION_MODE, &[entry_id, EXEC_MODE_ORIGIN_UPPER_LEFT]);
        b.emit_type(OP_TYPE_VOID, &[t_void]);
        b.emit_type(OP_TYPE_FUNCTION, &[t_fn_void, t_void]);
        b.emit_type(OP_TYPE_FLOAT, &[t_f32, 32]);
        b.emit_type(OP_TYPE_POINTER, &[t_ptr_fn_f32, SC_FUNCTION, t_f32]);
        b.emit_type(OP_TYPE_POINTER, &[t_ptr_out_f32, SC_OUTPUT, t_f32]);
        b.emit_global(OP_VARIABLE, &[t_ptr_out_f32, out_var, SC_OUTPUT]);
        b.emit_global(OP_CONSTANT, &[t_f32, c_f32, 1.0f32.to_bits()]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[lbl]);
        b.emit_body(OP_VARIABLE, &[t_ptr_fn_f32, loc_var, SC_FUNCTION]);
        b.emit_body(OP_STORE, &[loc_var, c_f32]);
        b.emit_body(OP_LOAD, &[t_f32, loaded, loc_var]);
        b.emit_body(OP_STORE, &[out_var, loaded]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        validate_spirv(&b.finish()).expect("valid Function/Output OpLoad/OpStore must pass");
    }

    // Negative: OpLoad non-pointer operand.
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = new_compute_builder();
        let t_f32 = b.alloc();
        let c_f32 = b.alloc();
        let bad = b.alloc();
        b.emit_type(OP_TYPE_FLOAT, &[t_f32, 32]);
        b.emit_global(OP_CONSTANT, &[t_f32, c_f32, 1.0f32.to_bits()]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[lbl]);
        b.emit_body(OP_LOAD, &[t_f32, bad, c_f32]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("OpLoad non-pointer must fail")
            .to_string();
        assert!(err.contains("non-pointer"), "unexpected err: {err}");
    }

    // Negative: OpLoad pointee type mismatch.
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = new_compute_builder();
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let t_ptr_fn_f32 = b.alloc();
        let loc_var = b.alloc();
        let bad = b.alloc();
        b.emit_type(OP_TYPE_FLOAT, &[t_f32, 32]);
        b.emit_type(OP_TYPE_INT, &[t_u32, 32, 0]);
        b.emit_type(OP_TYPE_POINTER, &[t_ptr_fn_f32, SC_FUNCTION, t_f32]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[lbl]);
        b.emit_body(OP_VARIABLE, &[t_ptr_fn_f32, loc_var, SC_FUNCTION]);
        b.emit_body(OP_LOAD, &[t_u32, bad, loc_var]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("OpLoad pointee mismatch must fail")
            .to_string();
        assert!(err.contains("OpLoad") && err.contains("mismatch"), "{err}");
    }

    // Negative: OpStore non-pointer operand.
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = new_compute_builder();
        let t_u32 = b.alloc();
        let c_u32 = b.alloc();
        b.emit_type(OP_TYPE_INT, &[t_u32, 32, 0]);
        b.emit_global(OP_CONSTANT, &[t_u32, c_u32, 7]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[lbl]);
        b.emit_body(OP_STORE, &[c_u32, c_u32]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("OpStore non-pointer must fail")
            .to_string();
        assert!(err.contains("non-pointer"), "unexpected err: {err}");
    }

    // Negative: OpStore pointee type mismatch.
    {
        let (mut b, entry_id, t_void, t_fn_void, lbl) = new_compute_builder();
        let t_f32 = b.alloc();
        let t_u32 = b.alloc();
        let t_ptr_fn_f32 = b.alloc();
        let loc_var = b.alloc();
        let c_u32 = b.alloc();
        b.emit_type(OP_TYPE_FLOAT, &[t_f32, 32]);
        b.emit_type(OP_TYPE_INT, &[t_u32, 32, 0]);
        b.emit_type(OP_TYPE_POINTER, &[t_ptr_fn_f32, SC_FUNCTION, t_f32]);
        b.emit_global(OP_CONSTANT, &[t_u32, c_u32, 3]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[lbl]);
        b.emit_body(OP_VARIABLE, &[t_ptr_fn_f32, loc_var, SC_FUNCTION]);
        b.emit_body(OP_STORE, &[loc_var, c_u32]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("OpStore pointee mismatch must fail")
            .to_string();
        assert!(err.contains("OpStore") && err.contains("mismatch"), "{err}");
    }

    // Negative: OpStore into read-only storage classes (Input, UniformConstant, PushConstant).
    for (sc, expected_name) in [
        (SC_INPUT, "Input"),
        (SC_UNIFORM_CONSTANT, "UniformConstant"),
        (SC_PUSH_CONSTANT, "PushConstant"),
    ] {
        let mut b = SpvBuilder::new();
        let entry_id = b.alloc();
        let t_void = b.alloc();
        let t_fn_void = b.alloc();
        let t_f32 = b.alloc();
        let t_ptr = b.alloc();
        let ro_var = b.alloc();
        let c_f32 = b.alloc();
        let lbl = b.alloc();
        b.emit_cap(OP_CAPABILITY, &[CAP_SHADER]);
        b.emit_cap(OP_MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![EXEC_MODEL_FRAGMENT, entry_id];
        ep.extend(encode_str("main"));
        if sc == SC_INPUT {
            ep.push(ro_var);
        }
        b.emit_cap(OP_ENTRY_POINT, &ep);
        b.emit_cap(OP_EXECUTION_MODE, &[entry_id, EXEC_MODE_ORIGIN_UPPER_LEFT]);
        b.emit_type(OP_TYPE_VOID, &[t_void]);
        b.emit_type(OP_TYPE_FUNCTION, &[t_fn_void, t_void]);
        b.emit_type(OP_TYPE_FLOAT, &[t_f32, 32]);
        b.emit_type(OP_TYPE_POINTER, &[t_ptr, sc, t_f32]);
        b.emit_global(OP_VARIABLE, &[t_ptr, ro_var, sc]);
        b.emit_global(OP_CONSTANT, &[t_f32, c_f32, 2.0f32.to_bits()]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[lbl]);
        b.emit_body(OP_STORE, &[ro_var, c_f32]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err(&format!("OpStore into {expected_name} must fail"))
            .to_string();
        assert!(
            err.contains("read-only") && err.contains(expected_name),
            "unexpected err for {expected_name}: {err}"
        );
    }

    // Also test fragment helper usage check compiles cleanly when empty.
    let (mut bf, ef, tv, tfv, lf) = new_fragment_builder_with_iface(&[]);
    bf.emit_body(OP_FUNCTION, &[tv, ef, 0, tfv]);
    bf.emit_body(OP_LABEL, &[lf]);
    bf.emit_body(OP_RETURN, &[]);
    bf.emit_body(OP_FUNCTION_END, &[]);
    validate_spirv(&bf.finish()).expect("empty fragment must pass");
}

// ---------------------------------------------------------------------------
// 3. Validator Rule B: CFG terminators, block placement, and branch hygiene
// ---------------------------------------------------------------------------

#[test]
fn entry528_validator_cfg_terminator_and_branch_positive_and_negative() {
    // Positive: structured multi-block CFG with same-function forward targets and bool cond.
    {
        let (mut b, entry_id, t_void, t_fn_void, l_entry) = new_compute_builder();
        let t_bool = b.alloc();
        let c_true = b.alloc();
        let l_then = b.alloc();
        let l_else = b.alloc();
        let l_merge = b.alloc();
        b.emit_type(OP_TYPE_BOOL, &[t_bool]);
        b.emit_global(OP_CONSTANT_TRUE, &[t_bool, c_true]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[l_entry]);
        b.emit_body(OP_SELECTION_MERGE, &[l_merge, 0]);
        b.emit_body(OP_BRANCH_CONDITIONAL, &[c_true, l_then, l_else]);
        b.emit_body(OP_LABEL, &[l_then]);
        b.emit_body(OP_BRANCH, &[l_merge]);
        b.emit_body(OP_LABEL, &[l_else]);
        b.emit_body(OP_BRANCH, &[l_merge]);
        b.emit_body(OP_LABEL, &[l_merge]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        validate_spirv(&b.finish()).expect("valid structured CFG must pass");
    }

    // Negative: instruction after terminator before next OpLabel.
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = new_compute_builder();
        let l1 = b.alloc();
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[l0]);
        b.emit_body(OP_BRANCH, &[l1]);
        b.emit_body(OP_NOP, &[]);
        b.emit_body(OP_LABEL, &[l1]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("instruction after terminator must fail")
            .to_string();
        assert!(err.contains("after block terminator"), "err: {err}");
    }

    // Negative: unterminated block before next OpLabel.
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = new_compute_builder();
        let l1 = b.alloc();
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[l0]);
        b.emit_body(OP_LABEL, &[l1]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("unterminated block before OpLabel must fail")
            .to_string();
        assert!(err.contains("unterminated block before OpLabel"), "{err}");
    }

    // Negative: unterminated block at OpFunctionEnd.
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = new_compute_builder();
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[l0]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("unterminated block at OpFunctionEnd must fail")
            .to_string();
        assert!(err.contains("unterminated block at OpFunctionEnd"), "{err}");
    }

    // Negative: instruction inside OpFunction before first OpLabel.
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = new_compute_builder();
        let t_u32 = b.alloc();
        let c1 = b.alloc();
        let bad_add = b.alloc();
        b.emit_type(OP_TYPE_INT, &[t_u32, 32, 0]);
        b.emit_global(OP_CONSTANT, &[t_u32, c1, 1]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_I_ADD, &[t_u32, bad_add, c1, c1]);
        b.emit_body(OP_LABEL, &[l0]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("instruction before first OpLabel must fail")
            .to_string();
        assert!(err.contains("before first OpLabel"), "err: {err}");
    }

    // Negative: OpLoad inside OpFunction before first OpLabel.
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = new_compute_builder();
        let t_u32 = b.alloc();
        let t_ptr = b.alloc();
        let gvar = b.alloc();
        let bad_ld = b.alloc();
        b.emit_type(OP_TYPE_INT, &[t_u32, 32, 0]);
        b.emit_type(OP_TYPE_POINTER, &[t_ptr, SC_INPUT, t_u32]);
        b.emit_global(OP_VARIABLE, &[t_ptr, gvar, SC_INPUT]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LOAD, &[t_u32, bad_ld, gvar]);
        b.emit_body(OP_LABEL, &[l0]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("OpLoad before first OpLabel must fail")
            .to_string();
        assert!(
            err.contains("before first OpLabel") || err.contains("outside block"),
            "err: {err}"
        );
    }

    // Negative: non-bool scalar OpBranchConditional condition.
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = new_compute_builder();
        let t_u32 = b.alloc();
        let c1 = b.alloc();
        let l1 = b.alloc();
        let l2 = b.alloc();
        b.emit_type(OP_TYPE_INT, &[t_u32, 32, 0]);
        b.emit_global(OP_CONSTANT, &[t_u32, c1, 1]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[l0]);
        b.emit_body(OP_SELECTION_MERGE, &[l2, 0]);
        b.emit_body(OP_BRANCH_CONDITIONAL, &[c1, l1, l2]);
        b.emit_body(OP_LABEL, &[l1]);
        b.emit_body(OP_BRANCH, &[l2]);
        b.emit_body(OP_LABEL, &[l2]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("non-bool OpBranchConditional must fail")
            .to_string();
        assert!(err.contains("OpTypeBool"), "err: {err}");
    }

    // Negative: vector bool2 OpBranchConditional condition (must be scalar OpTypeBool).
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = new_compute_builder();
        let t_bool = b.alloc();
        let t_b2 = b.alloc();
        let c_t = b.alloc();
        let c_b2 = b.alloc();
        let l1 = b.alloc();
        let l2 = b.alloc();
        b.emit_type(OP_TYPE_BOOL, &[t_bool]);
        b.emit_type(OP_TYPE_VECTOR, &[t_b2, t_bool, 2]);
        b.emit_global(OP_CONSTANT_TRUE, &[t_bool, c_t]);
        b.emit_global(44, &[t_b2, c_b2, c_t, c_t]); // OpConstantComposite
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[l0]);
        b.emit_body(OP_SELECTION_MERGE, &[l2, 0]);
        b.emit_body(OP_BRANCH_CONDITIONAL, &[c_b2, l1, l2]);
        b.emit_body(OP_LABEL, &[l1]);
        b.emit_body(OP_BRANCH, &[l2]);
        b.emit_body(OP_LABEL, &[l2]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("bool2 OpBranchConditional must fail")
            .to_string();
        assert!(err.contains("OpTypeBool"), "err: {err}");
    }

    // Negative: undeclared OpBranch target ID (within bound, never labeled).
    {
        let (mut b, entry_id, t_void, t_fn_void, l0) = new_compute_builder();
        let ghost = b.alloc();
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[l0]);
        b.emit_body(OP_BRANCH, &[ghost]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("undeclared OpBranch target must fail")
            .to_string();
        assert!(err.contains("undefined label"), "err: {err}");
    }

    // Negative: cross-function OpBranch target ID.
    {
        let (mut b, entry_id, t_void, t_fn_void, l_main) = new_compute_builder();
        let helper_id = b.alloc();
        let l_helper = b.alloc();
        b.emit_body(OP_FUNCTION, &[t_void, helper_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[l_helper]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[l_main]);
        b.emit_body(OP_BRANCH, &[l_helper]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("cross-function OpBranch target must fail")
            .to_string();
        assert!(err.contains("undefined label"), "err: {err}");
    }

    // Negative: cross-function OpBranchConditional false target ID.
    {
        let (mut b, entry_id, t_void, t_fn_void, l_main) = new_compute_builder();
        let t_bool = b.alloc();
        let c_t = b.alloc();
        let helper_id = b.alloc();
        let l_helper = b.alloc();
        let l_then = b.alloc();
        b.emit_type(OP_TYPE_BOOL, &[t_bool]);
        b.emit_global(OP_CONSTANT_TRUE, &[t_bool, c_t]);
        b.emit_body(OP_FUNCTION, &[t_void, helper_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[l_helper]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        b.emit_body(OP_FUNCTION, &[t_void, entry_id, 0, t_fn_void]);
        b.emit_body(OP_LABEL, &[l_main]);
        b.emit_body(OP_SELECTION_MERGE, &[l_then, 0]);
        b.emit_body(OP_BRANCH_CONDITIONAL, &[c_t, l_then, l_helper]);
        b.emit_body(OP_LABEL, &[l_then]);
        b.emit_body(OP_RETURN, &[]);
        b.emit_body(OP_FUNCTION_END, &[]);
        let err = validate_spirv(&b.finish())
            .expect_err("cross-function OpBranchConditional target must fail")
            .to_string();
        assert!(err.contains("undefined label"), "err: {err}");
    }
}

// ---------------------------------------------------------------------------
// 4. 2,640 deterministic multi-stage fuzz cases
// ---------------------------------------------------------------------------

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

fn gen_vec_bool_and_cfg_body(rng: &mut Rng, seed_expr: &str) -> String {
    let thresh_a = rng.range(-4, 5);
    let thresh_b = rng.range(-3, 6);
    let loop_iters = rng.range(2, 5);
    let case_a = rng.range(0, 3);
    let case_b = case_a + rng.range(1, 3);
    let op1 = ["&&", "||"][rng.pick(2)];
    let op2 = ["&&", "||"][rng.pick(2)];
    let op3 = ["&&", "||"][rng.pick(2)];
    let red = ["any", "all"][rng.pick(2)];
    let neg1 = if rng.pick(2) == 0 { "!" } else { "" };
    let neg2 = if rng.pick(2) == 0 { "!" } else { "" };
    let use_scalar_mix = rng.pick(2) == 0;
    let mix_expr = if use_scalar_mix {
        format!("((({seed_expr} & 1u) != 0u) {op2} b_fin)")
    } else {
        format!("(b_gt {op2} b_lt)")
    };
    let use_nan_inf = rng.pick(2) == 0;
    let extra_bool = if use_nan_inf {
        "bool4 b_sp = isnan(fv) || isinf(fv);\n    bool has_sp = any(b_sp);"
    } else {
        "bool4 b_sp = !(fv > 100.0) && !(fv < -100.0);\n    bool has_sp = all(b_sp);"
    };
    let sw_expr = match rng.pick(3) {
        0 => "res.x = res.x + 1.0;",
        1 => "res = (b_comb ? (res + fv) : (res * 0.5));",
        _ => "res.yz = (b_comb.yz ? fv.yz : res.zy);",
    };
    format!(
        r#"
    float4 fv = float4((float)({seed_expr} & 7u) - 3.0, (float)(({seed_expr} + 2u) & 7u) - 2.0, (float)(({seed_expr} + 5u) & 7u) - 4.0, 1.5);
    bool4 b_gt = fv > (float){thresh_a};
    bool4 b_lt = fv < (float){thresh_b};
    bool4 b_fin = isfinite(fv);
    {extra_bool}
    bool4 b_comb = {neg1}(b_gt {op1} b_lt) {op3} {neg2}{mix_expr};
    bool3 b3 = b_comb.xyz {op1} b_fin.xyz;
    bool2 b2 = b_comb.xy {op2} b_gt.xy;
    float4 res = b_comb ? fv : float4(0.25, 0.5, 0.75, 1.0);
    float3 r3 = b3 ? res.xyz : fv.zyx;
    float2 r2 = b2 ? res.xy : fv.zw;
    res = res + float4(r3, 0.0) + float4(r2, 0.0, 0.0);
    if ({red}(b_comb) && has_sp) {{
        res = res + float4(1.0, 0.0, 0.0, 0.0);
    }} else if (any(b3) || all(b2)) {{
        res = res - float4(0.0, 1.0, 0.0, 0.0);
    }} else {{
        res = !b_comb ? res : (res * 2.0);
    }}
    uint acc = 0u;
    for (int i = 0; i < {loop_iters}; i++) {{
        bool4 lb = (fv + (float)i) > (float){thresh_a};
        if (all(lb)) {{
            acc += 3u;
            continue;
        }}
        if (any(lb {op1} b_comb)) {{
            acc += 1u;
        }} else {{
            break;
        }}
    }}
    switch ((int)(acc + ({seed_expr} & 3u))) {{
        case {case_a}:
            {sw_expr}
            break;
        case {case_b}:
            res = res.wzyx;
            break;
        default:
            res = res + float4((float)acc, 0.0, 0.0, 0.0);
            break;
    }}
"#
    )
}

#[test]
fn entry528_fuzz_2640_multistage_vec_bool_and_cfg() {
    const PER_STAGE: usize = 528;
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let mut rng = Rng(0x0528_CAFE_BABE_1234);
    let mut total = 0usize;

    for profile in stages {
        for i in 0..PER_STAGE {
            let src = match profile {
                "cs_6_6" => {
                    let body = gen_vec_bool_and_cfg_body(&mut rng, "dtid.x");
                    format!(
                        r#"
RWStructuredBuffer<float4> gOut : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
{body}
    gOut[dtid.x] = res;
}}
"#
                    )
                }
                "ps_6_6" => {
                    let body = gen_vec_bool_and_cfg_body(&mut rng, "(uint)abs(pos.x)");
                    format!(
                        r#"
float4 main(float4 pos : SV_Position) : SV_Target {{
{body}
    return res;
}}
"#
                    )
                }
                "ms_6_5" => {
                    let body = gen_vec_bool_and_cfg_body(&mut rng, "gtid");
                    format!(
                        r#"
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
                    let body = gen_vec_bool_and_cfg_body(&mut rng, "gtid");
                    format!(
                        r#"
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
                    let body = gen_vec_bool_and_cfg_body(&mut rng, "idx");
                    format!(
                        r#"
[shader("raygeneration")]
void main() {{
    uint idx = 3u;
{body}
    (void)res;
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
