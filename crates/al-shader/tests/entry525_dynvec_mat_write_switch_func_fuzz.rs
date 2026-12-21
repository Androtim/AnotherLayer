//! Entry #525 integration tests:
//! 1. Dynamic vector element writes (`v[idx] = val`, compound assignments, `++`) and dynamic
//!    matrix row/element/swizzle writes (`m[r] = row`, `m[r][c] = val`, `m[r][0] = val`,
//!    `m[0][c] = val`, `m[r].yz += ...`) across SM5 (`cs_5_0`/`ps_5_0`/`vs_5_0`), SM6
//!    (`cs_6_6`/`ps_6_6`), and DX12U (`ms_6_5`/`as_6_5`/`lib_6_5`), confirming non-constant
//!    writes genuinely index dynamically (not hardcoded lane 0).
//! 2. Strengthened `validate_spirv` Rule A (`OpSwitch` (251) validation): scalar `OpTypeInt`
//!    selector, same-function `OpLabel` default and case targets, exact literal word width
//!    (1 word for <=32-bit, 2 words for 64-bit), tail alignment, and duplicate case literal
//!    rejection (including masked narrow-width duplicates).
//! 3. Strengthened `validate_spirv` Rule B (`OpFunction` (54), `OpFunctionParameter` (55),
//!    `OpFunctionCall` (57), `OpReturn` (253), `OpReturnValue` (254) signature validation):
//!    declared `OpTypeFunction`, return type match, parameter placement/count/type order,
//!    call block placement/target/return/arg count/arg types, and return/void matching.
//! 4. 2,640 deterministic multi-stage fuzz cases (528 each across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`) including dynamic vector/matrix writes, `switch` statements, and
//!    helper function calls, asserting pre-opt valid, post-opt valid, double-opt byte-for-byte
//!    idempotent, and zero panics.

use al_shader::dxbc::{parse_dxbc_container, Sm5Opcode};
use al_shader::hlsl::{compile_hlsl_to_dxbc, compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header and opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_I_EQUAL: u16 = 170;
const OP_SELECT: u16 = 169;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;
const OP_RETURN_VALUE: u16 = 254;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_INT16: u32 = 22;
const CAP_INT64: u32 = 11;

// Execution model and mode
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Storage classes
const SC_FUNCTION: u32 = 7;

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

    fn push_raw(dst: &mut Vec<u32>, op: u16, ops: &[u32]) {
        let wc = (ops.len() + 1) as u32;
        dst.push((wc << 16) | u32::from(op));
        dst.extend_from_slice(ops);
    }

    fn finish(self, entry_fn: u32) -> Vec<u32> {
        let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, self.next_id, 0];
        Self::push_raw(&mut out, OP_CAPABILITY, &[CAP_SHADER]);
        out.extend_from_slice(&self.header_caps);
        Self::push_raw(&mut out, OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450
        let mut ep = vec![EXEC_MODEL_GL_COMPUTE, entry_fn];
        ep.extend(encode_str("main"));
        Self::push_raw(&mut out, OP_ENTRY_POINT, &ep);
        Self::push_raw(
            &mut out,
            OP_EXECUTION_MODE,
            &[entry_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
        out.extend_from_slice(&self.types);
        out.extend_from_slice(&self.globals);
        out.extend_from_slice(&self.body);
        out
    }
}

fn compile_hlsl(src: &str, entry: &str, target: &str, name: &str) -> Vec<u32> {
    let opts = HlslCompileOptions {
        entry_point: entry,
        target,
        source_name: name,
        defines: &[],
        flags: 0,
    };
    compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("{name} ({target}) compile failed: {e}"))
        .spirv
        .words
}

fn compile_dxbc(src: &str, entry: &str, target: &str, name: &str) -> Vec<u8> {
    let opts = HlslCompileOptions {
        entry_point: entry,
        target,
        source_name: name,
        defines: &[],
        flags: 0,
    };
    compile_hlsl_to_dxbc(src, &opts)
        .unwrap_or_else(|e| panic!("{name} ({target}) DXBC compile failed: {e}"))
}

fn iter_spv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut idx = 5usize;
    while idx < words.len() {
        let wc = (words[idx] >> 16) as usize;
        let op = (words[idx] & 0xFFFF) as u16;
        assert!(wc >= 1 && idx + wc <= words.len());
        out.push((op, &words[idx + 1..idx + wc]));
        idx += wc;
    }
    out
}

fn check_spirv_and_double_opt(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("{label}: pre-opt invalid SPIR-V: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("{label}: opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("{label}: post-opt invalid SPIR-V: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label}: opt2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("{label}: double-opt invalid SPIR-V: {e}"));
    assert_eq!(
        opt1, opt2,
        "{label}: optimizer is not byte-for-byte idempotent"
    );
    opt1
}

fn collect_sm5_movc_masks(dxbc: &[u8]) -> Vec<u8> {
    let container = parse_dxbc_container(dxbc).expect("valid DXBC container");
    let prog = container.sm5_program.expect("decoded SM5 program");
    let mut masks = Vec::new();
    for insn in &prog.instructions {
        if insn.opcode == Sm5Opcode::Movc {
            if let Some(dst) = insn.operands.first() {
                masks.push(dst.write_mask);
            }
        }
    }
    masks
}

fn collect_u32_consts(words: &[u32]) -> std::collections::BTreeMap<u32, u32> {
    let mut map = std::collections::BTreeMap::new();
    let mut int_tys = std::collections::BTreeSet::new();
    for (op, ops) in iter_spv_insts(words) {
        if op == OP_TYPE_INT && ops.len() == 3 && ops[1] == 32 {
            int_tys.insert(ops[0]);
        } else if op == OP_CONSTANT && ops.len() == 3 && int_tys.contains(&ops[0]) {
            map.insert(ops[1], ops[2]);
        }
    }
    map
}

// =========================================================================
// 1. Dynamic vector element & matrix row/element/swizzle write tests
// =========================================================================

#[test]
fn entry525_sm5_sm6_dynamic_vec_write_uses_all_lanes() {
    let src = r#"
cbuffer DynIdxCb : register(b0) {
    float4 gBase;
    uint gIdx;
    float gVal;
    uint gPad0;
    uint gPad1;
};
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(1, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    float4 v = gBase;
    uint idx = gIdx & 3u;
    v[idx] = gVal;
    v[idx] += 2.0;
    v[idx] -= 0.5;
    v[idx] *= 3.0;
    v[idx] /= 1.5;
    gOut[dtid.x] = v;
}
"#;
    for target in ["cs_5_0", "cs_6_6"] {
        let dxbc = compile_dxbc(src, "CSMain", target, "e525_dynvec_cs");
        let masks = collect_sm5_movc_masks(&dxbc);
        // Must dynamically emit masked MOVC writes for all 4 lanes (0x1, 0x2, 0x4, 0x8),
        // never silently falling back to lane 0 (0x1).
        for bit in [0x1u8, 0x2, 0x4, 0x8] {
            assert!(
                masks.contains(&bit),
                "{target}: expected dynamic vector write MOVC mask 0x{bit:x}, saw masks {masks:?}"
            );
        }

        let spv = compile_hlsl(src, "CSMain", target, "e525_dynvec_cs_spv");
        let opt = check_spirv_and_double_opt(&spv, &format!("e525_dynvec_{target}"));
        let insts = iter_spv_insts(&spv);
        let consts = collect_u32_consts(&spv);
        let mut eq_lits = std::collections::BTreeSet::new();
        for (op, ops) in &insts {
            if *op == OP_I_EQUAL && ops.len() == 4 {
                if let Some(&c) = consts.get(&ops[3]) {
                    eq_lits.insert(c);
                }
            }
        }
        for lane in 0..4u32 {
            assert!(
                eq_lits.contains(&lane),
                "{target}: expected OpIEqual comparison against lane {lane}, saw {eq_lits:?}"
            );
        }
        assert!(
            iter_spv_insts(&opt).iter().any(|(op, _)| *op == OP_SELECT),
            "{target}: expected OpSelect to survive optimization for dynamic vector write"
        );
    }

    // Also test pixel shader and vertex shader SM5 targets.
    let ps_src = r#"
cbuffer PsDynCb : register(b0) {
    float4 gBase;
    uint gIdx;
    float gVal;
    uint gPad0;
    uint gPad1;
};
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    float4 v = gBase + pos * 0.001;
    uint idx = gIdx & 3u;
    v[idx] = gVal;
    v[idx] += pos.x * 0.01;
    return v;
}
"#;
    let ps_dxbc = compile_dxbc(ps_src, "PSMain", "ps_5_0", "e525_dynvec_ps50");
    let ps_masks = collect_sm5_movc_masks(&ps_dxbc);
    for bit in [0x1u8, 0x2, 0x4, 0x8] {
        assert!(
            ps_masks.contains(&bit),
            "ps_5_0: expected MOVC mask 0x{bit:x}, saw {ps_masks:?}"
        );
    }
    let ps_spv = compile_hlsl(ps_src, "PSMain", "ps_5_0", "e525_dynvec_ps50_spv");
    check_spirv_and_double_opt(&ps_spv, "e525_dynvec_ps50");

    let ps66_spv = compile_hlsl(ps_src, "PSMain", "ps_6_6", "e525_dynvec_ps66_spv");
    check_spirv_and_double_opt(&ps66_spv, "e525_dynvec_ps66");

    let vs_src = r#"
cbuffer VsDynCb : register(b0) {
    uint gIdx;
    float gBias;
    uint gPad0;
    uint gPad1;
};
float4 VSMain(uint vid : SV_VertexID) : SV_Position {
    float4 p = float4(0.1, 0.2, 0.3, 1.0);
    p[gIdx & 3u] = (float)vid + gBias;
    return p;
}
"#;
    let vs_dxbc = compile_dxbc(vs_src, "VSMain", "vs_5_0", "e525_dynvec_vs50");
    let vs_masks = collect_sm5_movc_masks(&vs_dxbc);
    for bit in [0x1u8, 0x2, 0x4, 0x8] {
        assert!(
            vs_masks.contains(&bit),
            "vs_5_0: expected MOVC mask 0x{bit:x}, saw {vs_masks:?}"
        );
    }
    let vs_spv = compile_hlsl(vs_src, "VSMain", "vs_5_0", "e525_dynvec_vs50_spv");
    check_spirv_and_double_opt(&vs_spv, "e525_dynvec_vs50");
}

#[test]
fn entry525_sm5_sm6_dynamic_matrix_row_elem_and_swizzle_writes() {
    let src = r#"
cbuffer DynMatCb : register(b0) {
    float4 gRow;
    uint gRowIdx;
    uint gColIdx;
    float gVal;
    float gPad;
};
RWStructuredBuffer<float4> gOut : register(u0);

[numthreads(1, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    float4x4 m = float4x4(
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0,
        9.0, 10.0, 11.0, 12.0,
        13.0, 14.0, 15.0, 16.0
    );
    uint r = gRowIdx & 3u;
    uint c = gColIdx & 3u;
    m[r] = gRow;
    m[r][c] = gVal;
    m[r][c] += 1.25;
    m[r][0] += 0.5;
    m[0][c] -= 0.25;
    m[r].yz += float2(1.0, 2.0);
    gOut[dtid.x] = m[0] + m[1] + m[2] + m[3];
}
"#;
    for target in ["cs_5_0", "cs_6_6"] {
        let dxbc = compile_dxbc(src, "CSMain", target, "e525_dynmat_cs");
        let masks = collect_sm5_movc_masks(&dxbc);
        // Full-row write uses 0xF; dynamic element and swizzle writes use 0x1, 0x2, 0x4, 0x8.
        for bit in [0x1u8, 0x2, 0x4, 0x8, 0xF] {
            assert!(
                masks.contains(&bit),
                "{target}: expected matrix write MOVC mask 0x{bit:x}, saw {masks:?}"
            );
        }
        let spv = compile_hlsl(src, "CSMain", target, "e525_dynmat_cs_spv");
        let opt = check_spirv_and_double_opt(&spv, &format!("e525_dynmat_{target}"));
        let consts = collect_u32_consts(&spv);
        let mut eq_lits = std::collections::BTreeSet::new();
        for (op, ops) in iter_spv_insts(&spv) {
            if op == OP_I_EQUAL && ops.len() == 4 {
                if let Some(&c) = consts.get(&ops[3]) {
                    eq_lits.insert(c);
                }
            }
        }
        for idx in 0..4u32 {
            assert!(
                eq_lits.contains(&idx),
                "{target}: expected OpIEqual for matrix index {idx}, saw {eq_lits:?}"
            );
        }
        assert!(
            iter_spv_insts(&opt).iter().any(|(op, _)| *op == OP_SELECT),
            "{target}: expected OpSelect in optimized dynamic matrix write shader"
        );
    }
}

#[test]
fn entry525_dx12u_dynamic_vec_and_mat_writes_emit_dynamic_access_chain() {
    let helper = r#"
float4 dyn_update(float4 base_v, uint r_in, uint c_in, float val) {
    uint r = r_in & 3u;
    uint c = c_in & 3u;
    float4 v = base_v;
    v[c] = val;
    v[c] += 1.5;
    float4x4 m = float4x4(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    );
    m[r] = v;
    m[r][c] = val * 2.0;
    m[r].yz += float2(0.25, 0.5);
    return m[r] + m[0];
}
"#;
    let ms_src = format!(
        r#"
cbuffer MsDynCb : register(b0) {{ float4 gV; uint gR; uint gC; float gVal; uint gPad; }};
{helper}
struct MV {{ float4 pos : SV_Position; float4 col : COLOR0; }};
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void MSMain(uint gtid : SV_GroupIndex, out vertices MV verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    float4 res = dyn_update(gV, gR + gtid, gC, gVal);
    verts[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);
    verts[gtid].col = res;
    if (gtid == 0u) {{ tris[0] = uint3(0u, 1u, 2u); }}
}}
"#
    );
    let as_src = format!(
        r#"
cbuffer AsDynCb : register(b0) {{ float4 gV; uint gR; uint gC; float gVal; uint gPad; }};
{helper}
struct Pay {{ uint v; }};
groupshared Pay gPay;
[numthreads(1, 1, 1)]
void ASMain(uint gtid : SV_GroupIndex) {{
    float4 res = dyn_update(gV, gR + gtid, gC, gVal);
    gPay.v = (uint)(res.x + res.y + res.z + res.w);
    DispatchMesh(1, 1, 1, gPay);
}}
"#
    );
    let lib_src = format!(
        r#"
cbuffer LibDynCb : register(b0) {{ float4 gV; uint gR; uint gC; float gVal; uint gPad; }};
RWStructuredBuffer<float4> gOut : register(u0);
{helper}
[shader("raygeneration")]
void RayGenMain() {{
    uint2 px = DispatchRaysIndex().xy;
    gOut[px.x + px.y] = dyn_update(gV, gR + px.x, gC + px.y, gVal);
}}
"#
    );

    for (target, entry, src, label) in [
        ("ms_6_5", "MSMain", ms_src.as_str(), "e525_dx12u_ms65"),
        ("as_6_5", "ASMain", as_src.as_str(), "e525_dx12u_as65"),
        (
            "lib_6_5",
            "RayGenMain",
            lib_src.as_str(),
            "e525_dx12u_lib65",
        ),
    ] {
        let spv = compile_hlsl(src, entry, target, label);
        check_spirv_and_double_opt(&spv, label);
        let consts = collect_u32_consts(&spv);
        // At least one OpAccessChain must have a non-constant index operand (dynamic indexing).
        let has_dyn_ac = iter_spv_insts(&spv).into_iter().any(|(op, ops)| {
            op == OP_ACCESS_CHAIN
                && ops.len() >= 4
                && ops[3..].iter().any(|idx_id| !consts.contains_key(idx_id))
        });
        assert!(
            has_dyn_ac,
            "{label} ({target}): expected dynamic non-constant OpAccessChain index for vector/matrix write"
        );
    }
}

// =========================================================================
// 2. Validator Rule A: OpSwitch (251) positive & negative tests
// =========================================================================

fn build_switch_module(
    sel_width: u32,
    use_float_sel: bool,
    use_vec_int_sel: bool,
    default_target_override: Option<u32>,
    tail_override: Option<Vec<u32>>,
    add_foreign_fn: bool,
) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    if sel_width == 64 {
        SpvBuilder::push_raw(&mut b.header_caps, OP_CAPABILITY, &[CAP_INT64]);
    } else if sel_width == 16 {
        SpvBuilder::push_raw(&mut b.header_caps, OP_CAPABILITY, &[CAP_INT16]);
    }
    let t_void = b.alloc();
    let t_int = b.alloc();
    let t_f32 = b.alloc();
    let t_v2i = b.alloc();
    let t_fn = b.alloc();
    let c_sel_int = b.alloc();
    let c_sel_f32 = b.alloc();
    let main_id = b.alloc();
    let l_entry = b.alloc();
    let l_case1 = b.alloc();
    let l_case2 = b.alloc();
    let l_default = b.alloc();
    let l_merge = b.alloc();
    let foreign_fn = if add_foreign_fn { b.alloc() } else { 0 };
    let l_foreign = if add_foreign_fn { b.alloc() } else { 0 };

    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VOID, &[t_void]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_INT, &[t_int, sel_width, 0]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_FLOAT, &[t_f32, 32]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VECTOR, &[t_v2i, t_int, 2]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_FUNCTION, &[t_fn, t_void]);

    if sel_width == 64 {
        SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_int, c_sel_int, 1, 0]);
    } else {
        SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_int, c_sel_int, 1]);
    }
    SpvBuilder::push_raw(
        &mut b.types,
        OP_CONSTANT,
        &[t_f32, c_sel_f32, 1.0f32.to_bits()],
    );

    let sel_id = if use_float_sel {
        c_sel_f32
    } else if use_vec_int_sel {
        let c_vec = b.alloc();
        // Constant composite of vec2(int)
        SpvBuilder::push_raw(&mut b.types, 44, &[t_v2i, c_vec, c_sel_int, c_sel_int]);
        c_vec
    } else {
        c_sel_int
    };

    if add_foreign_fn {
        SpvBuilder::push_raw(&mut b.body, OP_FUNCTION, &[t_void, foreign_fn, 0, t_fn]);
        SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_foreign]);
        SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
        SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_END, &[]);
    }

    SpvBuilder::push_raw(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
    SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_entry]);
    SpvBuilder::push_raw(&mut b.body, OP_SELECTION_MERGE, &[l_merge, 0]);
    let default_lbl = default_target_override.unwrap_or(l_default);
    let mut sw_ops = vec![sel_id, default_lbl];
    if let Some(tail) = tail_override {
        sw_ops.extend_from_slice(&tail);
    } else if sel_width == 64 {
        // Two distinct 64-bit literals sharing low word 1 (different high words 0 vs 1).
        sw_ops.extend_from_slice(&[1, 0, l_case1, 1, 1, l_case2]);
    } else {
        sw_ops.extend_from_slice(&[1, l_case1, 2, l_case2]);
    }
    SpvBuilder::push_raw(&mut b.body, OP_SWITCH, &sw_ops);

    SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_case1]);
    SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l_merge]);

    SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_case2]);
    SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l_merge]);

    SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_default]);
    SpvBuilder::push_raw(&mut b.body, OP_BRANCH, &[l_merge]);

    SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_merge]);
    SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
    SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_END, &[]);

    b.finish(main_id)
}

#[test]
fn entry525_validator_op_switch_positive_and_negative() {
    // Positive: 32-bit and 64-bit (distinct high words with same low word).
    let ok32 = build_switch_module(32, false, false, None, None, false);
    validate_spirv(&ok32).expect("valid 32-bit OpSwitch should pass");
    let ok64 = build_switch_module(64, false, false, None, None, false);
    validate_spirv(&ok64).expect("valid 64-bit OpSwitch with distinct high words should pass");
    let ok16 = build_switch_module(16, false, false, None, None, false);
    validate_spirv(&ok16).expect("valid 16-bit OpSwitch should pass");

    // Negative 1: float selector
    let bad_float = build_switch_module(32, true, false, None, None, false);
    assert!(
        validate_spirv(&bad_float).is_err(),
        "OpSwitch with float selector must be rejected"
    );

    // Negative 2: vector-of-int selector
    let bad_vec = build_switch_module(32, false, true, None, None, false);
    assert!(
        validate_spirv(&bad_vec).is_err(),
        "OpSwitch with vector-of-int selector must be rejected"
    );

    // Negative 3: duplicate 32-bit case literal
    let mut b_dup32 = build_switch_module(32, false, false, None, None, false);
    // Patch second case literal from 2 to 1 in OP_SWITCH.
    for (op, idx) in find_op_offsets(&b_dup32, OP_SWITCH) {
        assert_eq!(op, OP_SWITCH);
        b_dup32[idx + 5] = 1;
    }
    assert!(
        validate_spirv(&b_dup32).is_err(),
        "OpSwitch with duplicate 32-bit case literal must be rejected"
    );

    // Negative 4: duplicate 64-bit case literal
    let mut b_dup64 = build_switch_module(64, false, false, None, None, false);
    for (_, idx) in find_op_offsets(&b_dup64, OP_SWITCH) {
        b_dup64[idx + 7] = 0; // matches first literal (lo=1, hi=0)
    }
    assert!(
        validate_spirv(&b_dup64).is_err(),
        "OpSwitch with duplicate 64-bit case literal must be rejected"
    );

    // Negative 5: duplicate 16-bit masked literal (0x0001 vs 0x0001_0001)
    let mut b_dup16 = build_switch_module(16, false, false, None, None, false);
    for (_, idx) in find_op_offsets(&b_dup16, OP_SWITCH) {
        b_dup16[idx + 5] = 0x0001_0001;
    }
    assert!(
        validate_spirv(&b_dup16).is_err(),
        "OpSwitch with duplicate 16-bit masked case literal must be rejected"
    );

    // Negative 6: undeclared default label
    let bad_def = build_switch_module(32, false, false, Some(999), None, false);
    assert!(
        validate_spirv(&bad_def).is_err(),
        "OpSwitch with undeclared default label must be rejected"
    );

    // Negative 7: undeclared case label
    let bad_case = build_switch_module(32, false, false, None, Some(vec![1, 999]), false);
    assert!(
        validate_spirv(&bad_case).is_err(),
        "OpSwitch with undeclared case label must be rejected"
    );

    // Negative 8: foreign-function label used as default target
    let foreign_base = build_switch_module(32, false, false, None, None, true);
    let foreign_lbl = find_first_op_label(&foreign_base);
    let mut bad_foreign = foreign_base.clone();
    for (_, idx) in find_op_offsets(&bad_foreign, OP_SWITCH) {
        bad_foreign[idx + 2] = foreign_lbl;
    }
    assert!(
        validate_spirv(&bad_foreign).is_err(),
        "OpSwitch default referencing foreign function label must be rejected"
    );

    // Negative 9: truncated 32-bit tail (1 word instead of 2)
    let bad_trunc32 = build_switch_module(32, false, false, None, Some(vec![7]), false);
    assert!(
        validate_spirv(&bad_trunc32).is_err(),
        "OpSwitch 32-bit with truncated tail must be rejected"
    );

    // Negative 10: truncated 64-bit tail (2 words instead of 3)
    let bad_trunc64 = build_switch_module(64, false, false, None, Some(vec![7, 0]), false);
    assert!(
        validate_spirv(&bad_trunc64).is_err(),
        "OpSwitch 64-bit with 2-word tail (missing high literal word) must be rejected"
    );
}

fn find_op_offsets(words: &[u32], target_op: u16) -> Vec<(u16, usize)> {
    let mut out = Vec::new();
    let mut idx = 5usize;
    while idx < words.len() {
        let wc = (words[idx] >> 16) as usize;
        let op = (words[idx] & 0xFFFF) as u16;
        if op == target_op {
            out.push((op, idx));
        }
        idx += wc;
    }
    out
}

fn find_first_op_label(words: &[u32]) -> u32 {
    for (op, ops) in iter_spv_insts(words) {
        if op == OP_LABEL {
            return ops[0];
        }
    }
    panic!("no OpLabel found");
}

// =========================================================================
// 3. Validator Rule B: OpFunction / Param / Call / Return positive & negative
// =========================================================================

#[derive(Clone, Copy)]
enum FnFault {
    None,
    UnknownFnType,
    NonFnTypeId,
    FnRetMismatchUncalled,
    FnWrongOpCount,
    ParamAfterLabel,
    ParamTooFew,
    ParamTooMany,
    ParamTypeMismatch,
    CallOutsideBlock,
    CallBadTarget,
    CallRetMismatch,
    CallArgCountMismatch,
    CallArgTypeMismatch,
    ReturnValueInVoid,
    ReturnValueTypeMismatch,
    ReturnInNonVoid,
}

fn build_fn_sig_module(fault: FnFault) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let t_void = b.alloc();
    let t_f32 = b.alloc();
    let t_u32 = b.alloc();
    let t_ptr_f32 = b.alloc();
    let t_fn_void = b.alloc();
    let t_fn_helper = b.alloc();
    let c_f1 = b.alloc();
    let c_u7 = b.alloc();
    let helper_id = b.alloc();
    let p_a = b.alloc();
    let p_b = b.alloc();
    let p_extra = b.alloc();
    let l_helper = b.alloc();
    let main_id = b.alloc();
    let l_main = b.alloc();
    let v_tmp = b.alloc();
    let call_res = b.alloc();

    SpvBuilder::push_raw(&mut b.types, OP_TYPE_VOID, &[t_void]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_FLOAT, &[t_f32, 32]);
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_INT, &[t_u32, 32, 0]);
    SpvBuilder::push_raw(
        &mut b.types,
        OP_TYPE_POINTER,
        &[t_ptr_f32, SC_FUNCTION, t_f32],
    );
    SpvBuilder::push_raw(&mut b.types, OP_TYPE_FUNCTION, &[t_fn_void, t_void]);
    SpvBuilder::push_raw(
        &mut b.types,
        OP_TYPE_FUNCTION,
        &[t_fn_helper, t_f32, t_f32, t_u32],
    );
    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_f32, c_f1, 1.0f32.to_bits()]);
    SpvBuilder::push_raw(&mut b.types, OP_CONSTANT, &[t_u32, c_u7, 7]);

    // Helper function definition
    let h_ret = match fault {
        FnFault::FnRetMismatchUncalled => t_u32,
        _ => t_f32,
    };
    let h_ty = match fault {
        FnFault::UnknownFnType => 999,
        FnFault::NonFnTypeId => t_f32,
        _ => t_fn_helper,
    };
    match fault {
        FnFault::FnWrongOpCount => {
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION, &[h_ret, helper_id, 0]);
        }
        _ => {
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION, &[h_ret, helper_id, 0, h_ty]);
        }
    }

    match fault {
        FnFault::ParamAfterLabel => {
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_PARAMETER, &[t_f32, p_a]);
            SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_helper]);
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_PARAMETER, &[t_u32, p_b]);
        }
        FnFault::ParamTooFew => {
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_PARAMETER, &[t_f32, p_a]);
            SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_helper]);
        }
        FnFault::ParamTooMany => {
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_PARAMETER, &[t_f32, p_a]);
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_PARAMETER, &[t_u32, p_b]);
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_PARAMETER, &[t_f32, p_extra]);
            SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_helper]);
        }
        FnFault::ParamTypeMismatch => {
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_PARAMETER, &[t_f32, p_a]);
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_PARAMETER, &[t_f32, p_b]);
            SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_helper]);
        }
        _ => {
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_PARAMETER, &[t_f32, p_a]);
            SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_PARAMETER, &[t_u32, p_b]);
            SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_helper]);
        }
    }

    match fault {
        FnFault::ReturnInNonVoid => {
            SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
        }
        FnFault::ReturnValueTypeMismatch => {
            SpvBuilder::push_raw(&mut b.body, OP_RETURN_VALUE, &[c_u7]);
        }
        _ => {
            SpvBuilder::push_raw(&mut b.body, OP_RETURN_VALUE, &[p_a]);
        }
    }
    SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_END, &[]);

    // Entry function main
    SpvBuilder::push_raw(&mut b.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn_void]);
    if matches!(fault, FnFault::CallOutsideBlock) {
        SpvBuilder::push_raw(
            &mut b.body,
            OP_FUNCTION_CALL,
            &[t_f32, call_res, helper_id, c_f1, c_u7],
        );
    }
    SpvBuilder::push_raw(&mut b.body, OP_LABEL, &[l_main]);
    SpvBuilder::push_raw(&mut b.body, OP_VARIABLE, &[t_ptr_f32, v_tmp, SC_FUNCTION]);

    match fault {
        FnFault::FnRetMismatchUncalled | FnFault::CallOutsideBlock => {}
        FnFault::CallBadTarget => {
            SpvBuilder::push_raw(
                &mut b.body,
                OP_FUNCTION_CALL,
                &[t_f32, call_res, t_f32, c_f1, c_u7],
            );
        }
        FnFault::CallRetMismatch => {
            SpvBuilder::push_raw(
                &mut b.body,
                OP_FUNCTION_CALL,
                &[t_u32, call_res, helper_id, c_f1, c_u7],
            );
        }
        FnFault::CallArgCountMismatch => {
            SpvBuilder::push_raw(
                &mut b.body,
                OP_FUNCTION_CALL,
                &[t_f32, call_res, helper_id, c_f1],
            );
        }
        FnFault::CallArgTypeMismatch => {
            SpvBuilder::push_raw(
                &mut b.body,
                OP_FUNCTION_CALL,
                &[t_f32, call_res, helper_id, c_u7, c_f1],
            );
        }
        _ => {
            SpvBuilder::push_raw(
                &mut b.body,
                OP_FUNCTION_CALL,
                &[t_f32, call_res, helper_id, c_f1, c_u7],
            );
        }
    }

    match fault {
        FnFault::ReturnValueInVoid => {
            SpvBuilder::push_raw(&mut b.body, OP_RETURN_VALUE, &[c_f1]);
        }
        _ => {
            SpvBuilder::push_raw(&mut b.body, OP_RETURN, &[]);
        }
    }
    SpvBuilder::push_raw(&mut b.body, OP_FUNCTION_END, &[]);

    b.finish(main_id)
}

#[test]
fn entry525_validator_fn_signature_positive_and_negative() {
    let ok = build_fn_sig_module(FnFault::None);
    validate_spirv(&ok).expect("valid helper function signature and call should pass");

    let cases = [
        (FnFault::UnknownFnType, "unknown OpTypeFunction"),
        (FnFault::NonFnTypeId, "non-OpTypeFunction type"),
        (
            FnFault::FnRetMismatchUncalled,
            "uncalled OpFunction return mismatch",
        ),
        (FnFault::FnWrongOpCount, "OpFunction operand count"),
        (
            FnFault::ParamAfterLabel,
            "OpFunctionParameter after OpLabel",
        ),
        (FnFault::ParamTooFew, "too few OpFunctionParameter"),
        (FnFault::ParamTooMany, "too many OpFunctionParameter"),
        (
            FnFault::ParamTypeMismatch,
            "OpFunctionParameter type mismatch",
        ),
        (FnFault::CallOutsideBlock, "OpFunctionCall outside block"),
        (FnFault::CallBadTarget, "OpFunctionCall bad target"),
        (FnFault::CallRetMismatch, "OpFunctionCall return mismatch"),
        (
            FnFault::CallArgCountMismatch,
            "OpFunctionCall arg count mismatch",
        ),
        (
            FnFault::CallArgTypeMismatch,
            "OpFunctionCall arg type mismatch",
        ),
        (FnFault::ReturnValueInVoid, "OpReturnValue in void function"),
        (
            FnFault::ReturnValueTypeMismatch,
            "OpReturnValue type mismatch",
        ),
        (FnFault::ReturnInNonVoid, "OpReturn in non-void function"),
    ];
    for (fault, label) in cases {
        let mod_words = build_fn_sig_module(fault);
        assert!(
            validate_spirv(&mod_words).is_err(),
            "expected validator to reject: {label}"
        );
    }
}

// =========================================================================
// 4. 2,640 deterministic multi-stage fuzz cases
// =========================================================================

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

fn gen_fuzz_body(rng: &mut SplitMix64) -> String {
    let vec_part = match rng.gen_range(4) {
        0 => "lv[c] = gA.x + (float)sel; lv[c] += gB.y * 0.25;",
        1 => "lv[c] -= gB.z; lv[(c + 1u) & 3u] = lv[c] * 0.5;",
        2 => "lv[r] *= 1.25; lv[c] += lv[r] * 0.125;",
        _ => "lv[c] = helper_mix(lv, r, c, gB.w);",
    };
    let mat_part = match rng.gen_range(4) {
        0 => "m[r] = lv; m[r][c] += 0.75;",
        1 => "m[r][c] = gA.w; m[r][0] -= 0.5; m[0][c] += 0.25;",
        2 => "m[r].yz += float2(0.1, 0.2); m[r] = m[r] * 0.5 + lv * 0.5;",
        _ => "m[r] = helper_row(m[r], c, gA.y);",
    };
    let sw_part = match rng.gen_range(4) {
        0 => "switch (sel & 3u) { case 0u: acc = m[0]; break; case 1u: acc = m[1]; break; case 2u: acc = m[2]; break; default: acc = m[3]; break; }",
        1 => "switch ((int)(sel & 3u)) { case 0: acc = lv + m[r]; break; case 1: acc = lv - m[r]; break; default: acc = m[r]; break; }",
        2 => "switch (sel & 2u) { case 0u: acc = m[r]; acc[c] += 1.0; break; default: acc = lv; acc[r] -= 1.0; break; }",
        _ => "switch (sel & 1u) { case 0u: acc = helper_row(m[r], c, 0.5); break; default: acc = helper_row(lv, r, -0.5); break; }",
    };
    format!(
        "uint r = gR & 3u;\n    uint c = gC & 3u;\n    uint sel = gSel;\n    float4 lv = gA;\n    float4x4 m = float4x4(gA, gB, gA * 0.5, gB * 0.5);\n    float4 acc = float4(0.0, 0.0, 0.0, 0.0);\n    {vec_part}\n    {mat_part}\n    {sw_part}"
    )
}

#[test]
fn entry525_deterministic_fuzz_2640_cases() {
    let mut rng = SplitMix64(0xE525_2640_9D1A_3C7B);
    let stages = [
        ("cs_6_6", "CSMain"),
        ("ps_6_6", "PSMain"),
        ("ms_6_5", "MSMain"),
        ("as_6_5", "ASMain"),
        ("lib_6_5", "RayGenMain"),
    ];
    let decls = r#"
cbuffer FuzzDynSwitchFn : register(b0) {
    float4 gA;
    float4 gB;
    uint gR;
    uint gC;
    uint gSel;
    uint gPad;
};
float helper_mix(float4 v, uint r, uint c, float s) {
    float4 t = v;
    t[r & 3u] += s;
    return t[c & 3u];
}
float4 helper_row(float4 row, uint c, float bias) {
    float4 o = row;
    o[c & 3u] = o[c & 3u] * 0.75 + bias;
    return o;
}
"#;
    let mut total = 0usize;
    for (target, entry) in stages {
        for case_idx in 0..528usize {
            let body = gen_fuzz_body(&mut rng);
            let src = match target {
                "cs_6_6" => format!(
                    "{decls}\nRWStructuredBuffer<float4> gOut : register(u0);\n[numthreads(8, 1, 1)]\nvoid CSMain(uint3 dtid : SV_DispatchThreadID) {{\n    {body}\n    gOut[dtid.x] = acc;\n}}\n"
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
                    "{decls}\nRWStructuredBuffer<float4> gOut : register(u0);\n[shader(\"raygeneration\")]\nvoid RayGenMain() {{\n    uint2 px = DispatchRaysIndex().xy;\n    {body}\n    gOut[px.x + px.y] = acc;\n}}\n"
                ),
            };
            let label = format!("e525_fuzz_{target}_{case_idx}");
            let spv = compile_hlsl(&src, entry, target, &label);
            check_spirv_and_double_opt(&spv, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}

#[test]
fn entry525_hlsl_duplicate_switch_case_rejected_cleanly() {
    let cs_src = r#"
cbuffer Cb : register(b0) { int gS; int3 gPad; };
RWStructuredBuffer<int> gOut : register(u0);
[numthreads(1, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    int r = 0;
    switch (gS) {
        case -1:
        case -1:
            r = 1;
            break;
        default:
            r = 2;
            break;
    }
    gOut[dtid.x] = r;
}
"#;
    let cs_err = compile_hlsl_to_spirv(
        cs_src,
        &HlslCompileOptions {
            entry_point: "CSMain",
            target: "cs_6_6",
            source_name: "e525_dup_case_cs",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("duplicate switch case in cs_6_6 must fail");
    assert!(
        cs_err.message.contains("X3532"),
        "unexpected error: {cs_err}"
    );

    let ms_src = r#"
cbuffer Cb : register(b0) { int gS; int3 gPad; };
struct MV { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void MSMain(out vertices MV verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    int r = 0;
    switch (gS) {
        case -1:
        case -1:
            r = 1;
            break;
        default:
            r = 2;
            break;
    }
    verts[0].pos = float4((float)r, 0.0, 0.0, 1.0);
    verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
    verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
    tris[0] = uint3(0u, 1u, 2u);
}
"#;
    let ms_err = compile_hlsl_to_spirv(
        ms_src,
        &HlslCompileOptions {
            entry_point: "MSMain",
            target: "ms_6_5",
            source_name: "e525_dup_case_ms",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("duplicate switch case in ms_6_5 must fail");
    assert!(
        ms_err.message.contains("X3532"),
        "unexpected error: {ms_err}"
    );
}
