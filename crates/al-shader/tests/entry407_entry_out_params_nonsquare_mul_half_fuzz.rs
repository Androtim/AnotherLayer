//! Entry #407 tests: HLSL entry-point `out`/`inout` parameter lowering across PS, VS, GS, HS,
//! and DS (including `SV_Coverage`, `SV_Depth`, `SV_DepthGreaterEqual`, `SV_DepthLessEqual`,
//! `SV_TargetN`, `SV_Position`, struct out params, mixed return + out params, and early
//! `return;`), non-square matrix operations and `row_major`/`column_major` cbuffer packing,
//! legacy projective sampling (`tex2Dproj`, `tex3Dproj`, `texCUBEproj`), `min16float`/`half`
//! vector arithmetic and casts, and 2,640 deterministic fuzz cases validated pre-opt, post-opt,
//! and double-opt with `validate_spirv` (0 panics).

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use al_shader::dxbc::{parse_dxbc_container, Sm5Opcode};
use al_shader::hlsl::{compile_hlsl_to_dxbc, compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::validate_spirv;

const OP_EXECUTION_MODE: u16 = 16;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_FDIV: u16 = 136;

const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_DEPTH_GREATER: u32 = 14;
const EXEC_MODE_DEPTH_LESS: u32 = 15;

const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_SAMPLE_MASK: u32 = 20;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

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

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.next_usize(items.len())]
    }
}

fn iter_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(
            wc >= 1 && i + wc <= words.len(),
            "malformed SPIR-V word stream"
        );
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn count_builtin_vars(words: &[u32], sc: u32, builtin: u32) -> usize {
    let insts = iter_insts(words);
    let mut var_sc = BTreeMap::new();
    for (op, ops) in &insts {
        if *op == OP_VARIABLE && ops.len() >= 3 {
            var_sc.insert(ops[1], ops[2]);
        }
    }
    insts
        .iter()
        .filter(|(op, ops)| {
            *op == OP_DECORATE
                && ops.len() >= 3
                && ops[1] == DEC_BUILTIN
                && ops[2] == builtin
                && var_sc.get(&ops[0]).copied() == Some(sc)
        })
        .count()
}

fn count_location_vars(words: &[u32], sc: u32, loc: u32) -> usize {
    let insts = iter_insts(words);
    let mut var_sc = BTreeMap::new();
    for (op, ops) in &insts {
        if *op == OP_VARIABLE && ops.len() >= 3 {
            var_sc.insert(ops[1], ops[2]);
        }
    }
    insts
        .iter()
        .filter(|(op, ops)| {
            *op == OP_DECORATE
                && ops.len() >= 3
                && ops[1] == DEC_LOCATION
                && ops[2] == loc
                && var_sc.get(&ops[0]).copied() == Some(sc)
        })
        .count()
}

fn has_exec_mode(words: &[u32], mode: u32) -> bool {
    iter_insts(words)
        .iter()
        .any(|(op, ops)| *op == OP_EXECUTION_MODE && ops.len() >= 2 && ops[1] == mode)
}

fn has_opcode(words: &[u32], target: u16) -> bool {
    iter_insts(words).iter().any(|(op, _)| *op == target)
}

fn compile_and_validate(src: &str, entry: &str, target: &str, flags: u32, label: &str) -> Vec<u32> {
    let opts = HlslCompileOptions {
        entry_point: entry,
        target,
        source_name: label,
        flags,
        defines: &[],
    };
    let compiled = compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("{label}: compile_hlsl_to_spirv failed: {e}\n---SRC---\n{src}"));
    let pre = compiled.spirv.words;
    validate_spirv(&pre).unwrap_or_else(|e| {
        panic!("{label}: pre-opt validate_spirv failed: {e}\n---SRC---\n{src}")
    });
    let (post, _) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("{label}: optimize_spirv failed: {e}\n---SRC---\n{src}"));
    validate_spirv(&post).unwrap_or_else(|e| {
        panic!("{label}: post-opt validate_spirv failed: {e}\n---SRC---\n{src}")
    });
    let (post2, _) = optimize_spirv_with_stats(post)
        .unwrap_or_else(|e| panic!("{label}: double-opt failed: {e}\n---SRC---\n{src}"));
    validate_spirv(&post2).unwrap_or_else(|e| {
        panic!("{label}: double-opt validate_spirv failed: {e}\n---SRC---\n{src}")
    });
    pre
}

#[test]
fn ps_out_params_coverage_depth_and_target() {
    let src = r#"
void PSMain(
    float4 pos : SV_Position,
    uint covIn : SV_Coverage,
    out float4 col : SV_Target0,
    out uint covOut : SV_Coverage,
    out float depth : SV_Depth)
{
    col = float4(pos.x * 0.01, pos.y * 0.01, 0.5, 1.0);
    covOut = covIn & 0xAu;
    depth = saturate(pos.z);
}
"#;
    let dxbc = compile_hlsl_to_dxbc(
        src,
        &HlslCompileOptions {
            entry_point: "PSMain",
            target: "ps_5_0",
            source_name: "ps_out.hlsl",
            flags: 0,
            defines: &[],
        },
    )
    .expect("compile dxbc");
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    let in_cov = container
        .input_signature
        .iter()
        .filter(|s| s.semantic_name.eq_ignore_ascii_case("SV_Coverage"))
        .count();
    let in_depth = container
        .input_signature
        .iter()
        .filter(|s| s.semantic_name.eq_ignore_ascii_case("SV_Depth"))
        .count();
    let in_target = container
        .input_signature
        .iter()
        .filter(|s| s.semantic_name.eq_ignore_ascii_case("SV_Target"))
        .count();
    assert_eq!(in_cov, 1, "only covIn belongs in ISGN");
    assert_eq!(in_depth, 0, "depth out param must not be in ISGN");
    assert_eq!(in_target, 0, "col out param must not be in ISGN");
    assert_eq!(container.output_signature.len(), 3);
    assert!(container
        .output_signature
        .iter()
        .any(|s| s.semantic_name.eq_ignore_ascii_case("SV_Target") && s.register == 0));
    assert!(container
        .output_signature
        .iter()
        .any(|s| s.semantic_name.eq_ignore_ascii_case("SV_Coverage") && s.system_value_type == 66));
    assert!(container
        .output_signature
        .iter()
        .any(|s| s.semantic_name.eq_ignore_ascii_case("SV_Depth") && s.system_value_type == 65));

    let words = compile_and_validate(src, "PSMain", "ps_5_0", 0, "ps_out_params");
    assert_eq!(count_builtin_vars(&words, SC_INPUT, BUILTIN_SAMPLE_MASK), 1);
    assert_eq!(
        count_builtin_vars(&words, SC_OUTPUT, BUILTIN_SAMPLE_MASK),
        1
    );
    assert_eq!(count_builtin_vars(&words, SC_OUTPUT, BUILTIN_FRAG_DEPTH), 1);
    assert_eq!(count_location_vars(&words, SC_OUTPUT, 0), 1);
    assert!(has_exec_mode(&words, EXEC_MODE_DEPTH_REPLACING));
}

#[test]
fn ps_out_params_depth_ge_and_le() {
    for (sem, sysval, exec_mode) in [
        ("SV_DepthGreaterEqual", 67u32, EXEC_MODE_DEPTH_GREATER),
        ("SV_DepthLessEqual", 68u32, EXEC_MODE_DEPTH_LESS),
    ] {
        let src = format!(
            r#"
void PSMain(float4 pos : SV_Position, out float4 col : SV_Target0, out float depth : {sem}) {{
    col = float4(0.2, 0.4, 0.6, 1.0);
    depth = saturate(pos.z + 0.1);
}}
"#
        );
        let dxbc = compile_hlsl_to_dxbc(
            &src,
            &HlslCompileOptions {
                entry_point: "PSMain",
                target: "ps_5_0",
                source_name: sem,
                flags: 0,
                defines: &[],
            },
        )
        .expect("compile dxbc");
        let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
        assert!(container
            .output_signature
            .iter()
            .any(|s| s.system_value_type == sysval));
        let words = compile_and_validate(&src, "PSMain", "ps_5_0", 0, sem);
        assert_eq!(count_builtin_vars(&words, SC_OUTPUT, BUILTIN_FRAG_DEPTH), 1);
        assert!(has_exec_mode(&words, EXEC_MODE_DEPTH_REPLACING));
        assert!(has_exec_mode(&words, exec_mode));
    }
}

#[test]
fn ps_out_struct_early_return_mixed_return_inout_and_reversed_targets() {
    // Struct out param with early return inside branch
    let src_struct = r#"
struct PsOut {
    float4 col : SV_Target0;
    uint cov : SV_Coverage;
    float depth : SV_Depth;
};
void PSMain(float4 pos : SV_Position, uint covIn : SV_Coverage, out PsOut o) {
    o.col = float4(1.0, 0.0, 0.0, 1.0);
    o.cov = covIn;
    o.depth = 0.25;
    if (pos.x < 4.0) {
        o.col = float4(0.0, 1.0, 0.0, 1.0);
        o.cov = covIn & 0x3u;
        o.depth = 0.75;
        return;
    }
    o.cov = covIn & 0xCu;
}
"#;
    let dxbc = compile_hlsl_to_dxbc(
        src_struct,
        &HlslCompileOptions {
            entry_point: "PSMain",
            target: "ps_5_0",
            source_name: "ps_struct_early_ret.hlsl",
            flags: 0,
            defines: &[],
        },
    )
    .expect("compile struct early return");
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    let insts = &container
        .sm5_program
        .as_ref()
        .expect("sm5 program")
        .instructions;
    let ret_positions: Vec<usize> = insts
        .iter()
        .enumerate()
        .filter(|(_, i)| i.opcode == Sm5Opcode::Ret)
        .map(|(idx, _)| idx)
        .collect();
    assert!(ret_positions.len() >= 2, "expected early + final ret");
    for rp in ret_positions {
        assert!(rp >= 3, "expected output writes before ret at {rp}");
        let window = &insts[rp - 3..rp];
        assert!(
            window.iter().all(|i| i.opcode == Sm5Opcode::Mov),
            "expected 3 output movs right before ret at {rp}"
        );
    }
    let words = compile_and_validate(src_struct, "PSMain", "ps_5_0", 0, "ps_struct_early_ret");
    assert_eq!(count_builtin_vars(&words, SC_INPUT, BUILTIN_SAMPLE_MASK), 1);
    assert_eq!(
        count_builtin_vars(&words, SC_OUTPUT, BUILTIN_SAMPLE_MASK),
        1
    );
    assert_eq!(count_builtin_vars(&words, SC_OUTPUT, BUILTIN_FRAG_DEPTH), 1);
    assert_eq!(count_location_vars(&words, SC_OUTPUT, 0), 1);

    // Mixed return value + out params
    let src_mixed = r#"
float4 PSMain(
    float4 pos : SV_Position,
    uint covIn : SV_Coverage,
    out uint covOut : SV_Coverage,
    out float4 rt1 : SV_Target1) : SV_Target0
{
    rt1 = float4(0.1, 0.2, 0.3, 1.0);
    covOut = covIn & 0x5u;
    if (pos.y > 2.0) {
        rt1 = float4(0.9, 0.8, 0.7, 1.0);
        return float4(1.0, 0.0, 0.0, 1.0);
    }
    return float4(0.0, 0.0, 1.0, 1.0);
}
"#;
    let words_mixed = compile_and_validate(src_mixed, "PSMain", "ps_5_0", 0, "ps_mixed_ret");
    assert_eq!(count_location_vars(&words_mixed, SC_OUTPUT, 0), 1);
    assert_eq!(count_location_vars(&words_mixed, SC_OUTPUT, 1), 1);
    assert_eq!(
        count_builtin_vars(&words_mixed, SC_OUTPUT, BUILTIN_SAMPLE_MASK),
        1
    );

    // Reversed SV_Target order
    let src_rev = r#"
void PSMain(float4 pos : SV_Position, out float4 rt1 : SV_Target1, out float4 rt0 : SV_Target0) {
    rt1 = float4(0.0, 1.0, 0.0, 1.0);
    rt0 = float4(pos.x, pos.y, 0.0, 1.0);
}
"#;
    let dxbc_rev = compile_hlsl_to_dxbc(
        src_rev,
        &HlslCompileOptions {
            entry_point: "PSMain",
            target: "ps_5_0",
            source_name: "ps_rev.hlsl",
            flags: 0,
            defines: &[],
        },
    )
    .expect("compile reversed targets");
    let c_rev = parse_dxbc_container(&dxbc_rev).expect("parse rev");
    assert_eq!(c_rev.output_signature[0].semantic_index, 1);
    assert_eq!(c_rev.output_signature[0].register, 1);
    assert_eq!(c_rev.output_signature[1].semantic_index, 0);
    assert_eq!(c_rev.output_signature[1].register, 0);
    let _ = compile_and_validate(src_rev, "PSMain", "ps_5_0", 0, "ps_rev");

    // inout SV_Coverage
    let src_inout = r#"
float4 PSMain(float4 pos : SV_Position, inout uint cov : SV_Coverage) : SV_Target0 {
    cov = cov & 0x6u;
    return float4(pos.xy, 0.0, 1.0);
}
"#;
    let words_inout = compile_and_validate(src_inout, "PSMain", "ps_5_0", 0, "ps_inout_cov");
    assert_eq!(
        count_builtin_vars(&words_inout, SC_INPUT, BUILTIN_SAMPLE_MASK),
        1
    );
    assert_eq!(
        count_builtin_vars(&words_inout, SC_OUTPUT, BUILTIN_SAMPLE_MASK),
        1
    );

    // [earlydepthstencil] + out SV_Depth must emit X3692
    let src_eds = r#"
[earlydepthstencil]
void PSMain(float4 pos : SV_Position, out float4 col : SV_Target0, out float depth : SV_Depth) {
    col = float4(1, 1, 1, 1);
    depth = pos.z;
}
"#;
    let err = compile_hlsl_to_dxbc(
        src_eds,
        &HlslCompileOptions {
            entry_point: "PSMain",
            target: "ps_5_0",
            source_name: "ps_eds.hlsl",
            flags: 0,
            defines: &[],
        },
    )
    .expect_err("earlydepthstencil + out SV_Depth must fail");
    assert!(
        err.message.contains("X3692"),
        "expected X3692, got: {}",
        err.message
    );
}

#[test]
fn vs_gs_hs_ds_entry_out_and_inout_params() {
    // VS with out SV_Position, out struct, inout TEXCOORD0, and early return
    let vs_src = r#"
struct VsExtra {
    float4 color : COLOR0;
};
void VSMain(
    float3 pos : POSITION0,
    uint vid : SV_VertexID,
    inout float2 uv : TEXCOORD0,
    out float4 outPos : SV_Position,
    out VsExtra extra)
{
    uv = uv * 2.0 + float2(0.5, 0.5);
    outPos = float4(pos, 1.0);
    extra.color = float4(float(vid), 0.0, 1.0, 1.0);
    if (vid == 0u) {
        extra.color = float4(1.0, 1.0, 0.0, 1.0);
        return;
    }
    outPos.y += 0.25;
}
"#;
    let vs_words = compile_and_validate(vs_src, "VSMain", "vs_5_0", 0, "vs_out_params");
    assert_eq!(
        count_builtin_vars(&vs_words, SC_OUTPUT, BUILTIN_POSITION),
        1
    );
    assert_eq!(count_location_vars(&vs_words, SC_INPUT, 0), 1);
    assert_eq!(count_location_vars(&vs_words, SC_INPUT, 2), 1);
    assert_eq!(count_location_vars(&vs_words, SC_OUTPUT, 0), 1);
    assert_eq!(count_location_vars(&vs_words, SC_OUTPUT, 2), 1);

    // GS with TriangleStream plus extra out param
    let gs_src = r#"
struct GsIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
struct GsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
[maxvertexcount(3)]
void GSMain(
    triangle GsIn inp[3],
    inout TriangleStream<GsOut> stream,
    out float4 tag : TEXCOORD1)
{
    tag = float4(1.0, 2.0, 3.0, 4.0);
    for (int i = 0; i < 3; i++) {
        GsOut o;
        o.pos = inp[i].pos;
        o.uv = inp[i].uv;
        stream.Append(o);
    }
    stream.RestartStrip();
}
"#;
    let _ = compile_and_validate(gs_src, "GSMain", "gs_5_0", 0, "gs_out_params");

    // HS with out control point param and PCF with out patch constant param
    let hs_src = r#"
struct Cp {
    float4 pos : SV_Position;
};
struct Pc {
    float edge[3] : SV_TessFactor;
    float inside : SV_InsideTessFactor;
};
void PCF(InputPatch<Cp, 3> patch, out Pc pc) {
    pc.edge[0] = 2.0;
    pc.edge[1] = 2.0;
    pc.edge[2] = 2.0;
    pc.inside = 2.0;
}
[domain("tri")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("PCF")]
void HSMain(
    InputPatch<Cp, 3> patch,
    uint id : SV_OutputControlPointID,
    out Cp outCp)
{
    outCp.pos = patch[id].pos;
}
"#;
    let _ = compile_and_validate(hs_src, "HSMain", "hs_5_0", 0, "hs_out_params");

    // DS with out SV_Position and out struct
    let ds_src = r#"
struct Cp {
    float4 pos : SV_Position;
};
struct Pc {
    float edge[3] : SV_TessFactor;
    float inside : SV_InsideTessFactor;
};
struct DsExtra {
    float4 col : COLOR0;
};
[domain("tri")]
void DSMain(
    Pc pc,
    float3 uvw : SV_DomainLocation,
    const OutputPatch<Cp, 3> patch,
    out float4 outPos : SV_Position,
    out DsExtra ex)
{
    outPos = patch[0].pos * uvw.x + patch[1].pos * uvw.y + patch[2].pos * uvw.z;
    ex.col = float4(uvw, pc.inside * 0.5);
}
"#;
    let ds_words = compile_and_validate(ds_src, "DSMain", "ds_5_0", 0, "ds_out_params");
    assert_eq!(
        count_builtin_vars(&ds_words, SC_OUTPUT, BUILTIN_POSITION),
        1
    );
    assert_eq!(count_location_vars(&ds_words, SC_OUTPUT, 1), 1);
}

#[test]
fn nonsquare_matrix_mul_transpose_index_cast_and_cbuffer_layout() {
    let src = r#"
cbuffer MatCb : register(b0) {
    row_major float3x4 r34;
    column_major float3x4 c34;
    row_major float4x3 r43;
    column_major float4x3 c43;
    row_major float2x3 r23;
    column_major float2x3 c23;
    row_major float3x2 r32;
    column_major float3x2 c32;
    row_major float2x4 r24;
    column_major float2x4 c24;
    row_major float4x2 r42;
    column_major float4x2 c42;
    float4x4 m44;
};

struct SRow {
    row_major float3x4 m;
};
struct SCol {
    column_major float3x4 m;
};
StructuredBuffer<SRow> sbRow : register(t0);
StructuredBuffer<SCol> sbCol : register(t1);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    float3 v3 = pos.xyz;
    float4 v4 = pos;
    float4 a = mul(v3, r34) + mul(v3, c34);
    float4 b = mul(r43, v3) + mul(c43, v3);
    float3 c = mul(v4, r43) + mul(v4, c43);
    float3 d = mul(r34, v4) + mul(c34, v4);
    float3x2 e = mul(r34, r42);
    float2x4 f = mul(r23, r34);
    float4x3 g = mul(r42, c23);
    float4x3 t = transpose(r34);
    float4x2 t2 = transpose(r24);
    float4 h = mul(t, v3) + mul(c24[0], 1.0) + mul(t2, float2(1.0, 2.0));
    float3 row0 = r34[0].xyz + sbRow[0].m[0].xyz + sbCol[0].m[0].xyz;
    float3x3 sub = (float3x3)m44;
    float3x2 scaled = mul(2.0, e);
    float2x3 trunc = (float2x3)c34;
    float4x4 lifted = float4x4(r34, float4(0.0, 0.0, 0.0, 1.0));
    float3 s3 = mul(sub, row0) + mul(float2(1.0, 2.0), trunc) + mul(v4, lifted).xyz;
    float s = scaled[1].x + f[0].w + g[2].z + c32[0].y + r32[1].x;
    return float4(a.xyz + b.xyz + c + d + h.xyz + s3 + s, 1.0);
}
"#;
    let dxbc = compile_hlsl_to_dxbc(
        src,
        &HlslCompileOptions {
            entry_point: "PSMain",
            target: "ps_5_0",
            source_name: "nonsquare.hlsl",
            flags: 0,
            defines: &[],
        },
    )
    .expect("compile nonsquare dxbc");
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    // Expected cbuffer vec4 counts:
    // r34=3, c34=4, r43=4, c43=3, r23=2, c23=3, r32=3, c32=2, r24=2, c24=4, r42=4, c42=2, m44=4 => 40 vec4s = 640 bytes
    assert_eq!(container.constant_buffers[0].size_bytes, 40 * 16);
    let _ = compile_and_validate(src, "PSMain", "ps_5_0", 0, "nonsquare_mats");

    // Verify ConstantBuffer<T> array with struct containing non-square column_major matrix
    let dyn_cb_src = r#"
struct MatPack {
    column_major float3x4 mCol;
    float4 bias;
};
ConstantBuffer<MatPack> packs[4] : register(b0, space1);

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    float3x4 m = packs[2].mCol;
    float4 r = mul(pos.xyz, m) + packs[2].bias;
    return r;
}
"#;
    let _ = compile_and_validate(dyn_cb_src, "PSMain", "ps_5_1", 0, "cb_arr_nonsquare");

    // Verify mismatched mul dimensions fail cleanly with X3017
    let bad_mul = r#"
cbuffer Cb : register(b0) { float3x4 m; };
float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    return mul(pos, m);
}
"#;
    let err = compile_hlsl_to_dxbc(
        bad_mul,
        &HlslCompileOptions {
            entry_point: "PSMain",
            target: "ps_5_0",
            source_name: "bad_mul.hlsl",
            flags: 0,
            defines: &[],
        },
    )
    .expect_err("mismatched mul must fail");
    assert!(
        err.message.contains("X3017"),
        "expected X3017, got: {}",
        err.message
    );
}

#[test]
fn legacy_projective_sampling_tex2dproj_tex3dproj_texcubeproj() {
    let src = r#"
sampler2D s2 : register(s0);
sampler3D s3 : register(s1);
samplerCUBE sc : register(s2);

float4 PSMain(float4 uv : TEXCOORD0) : SV_Target0 {
    float4 c2 = tex2Dproj(s2, uv);
    float4 c3 = tex3Dproj(s3, uv);
    float4 cc = texCUBEproj(sc, uv);
    return (c2 + c3 + cc) * 0.333;
}
"#;
    let words = compile_and_validate(src, "PSMain", "ps_5_0", 0, "legacy_proj");
    assert!(
        has_opcode(&words, OP_FDIV),
        "expected OpFDiv for projective divide by .w"
    );
    assert!(
        has_opcode(&words, OP_IMAGE_SAMPLE_IMPLICIT_LOD),
        "expected OpImageSampleImplicitLod after projective divide"
    );

    // Wrong arg count must fail cleanly with X3013
    let bad_args = r#"
sampler2D s2 : register(s0);
float4 PSMain(float4 uv : TEXCOORD0) : SV_Target0 {
    return tex2Dproj(s2, uv, 1.0);
}
"#;
    let err = compile_hlsl_to_dxbc(
        bad_args,
        &HlslCompileOptions {
            entry_point: "PSMain",
            target: "ps_5_0",
            source_name: "bad_proj_args.hlsl",
            flags: 0,
            defines: &[],
        },
    )
    .expect_err("wrong arg count must fail");
    assert!(
        err.message.contains("X3013"),
        "expected X3013, got: {}",
        err.message
    );

    // Dimension mismatch must fail cleanly with X3017
    let bad_dim = r#"
sampler2D s2 : register(s0);
float4 PSMain(float4 uv : TEXCOORD0) : SV_Target0 {
    return tex3Dproj(s2, uv);
}
"#;
    let err = compile_hlsl_to_dxbc(
        bad_dim,
        &HlslCompileOptions {
            entry_point: "PSMain",
            target: "ps_5_0",
            source_name: "bad_proj_dim.hlsl",
            flags: 0,
            defines: &[],
        },
    )
    .expect_err("dimension mismatch must fail");
    assert!(
        err.message.contains("X3017"),
        "expected X3017, got: {}",
        err.message
    );
}

#[test]
fn min16float_half_vector_arithmetic_and_casts() {
    let src = r#"
cbuffer HalfCb : register(b0) {
    row_major half3x4 h34;
    min16float4 hBias;
};

float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
    min16float s = (min16float)1.5h;
    half2 h2 = half2(pos.xy) * s + (half2)0.25h;
    min16float3 h3 = min16float3(h2, 1.0h);
    vector<min16float, 4> hv = (vector<min16float, 4>)mul(h3, h34);
    matrix<half, 2, 3> h23 = matrix<half, 2, 3>(h3, h3 * 0.5h);
    half4 res = lerp((half4)hv, hBias, saturate(s * 0.5h));
    uint packed = f32tof16(res.x);
    float unpacked = f16tof32(packed);
    float d = dot(normalize(h3), float3(h23[0]));
    return float4(res.xyz + d + unpacked, 1.0);
}
"#;
    let _ = compile_and_validate(src, "PSMain", "ps_5_0", 0, "min16float_half");
}

#[test]
fn fuzz_2640_entry_out_params_nonsquare_mul_half_cases() {
    let mut rng = Rng(0x0407_2026_CAFE_BABEu64);
    let mut passed = 0usize;

    // Family 1: 660 entry-point out/inout param shaders across PS/VS/GS/HS/DS
    let depths = ["SV_Depth", "SV_DepthGreaterEqual", "SV_DepthLessEqual"];
    for i in 0..660usize {
        let mode = i % 5;
        let early = (i & 1) == 0;
        let (target, entry, src) = match mode {
            0 => {
                // PS void with out params + optional early return
                let dsem = rng.pick(&depths);
                let use_cov = (rng.next_u64() & 1) != 0;
                let use_depth = (rng.next_u64() & 1) != 0;
                let rev = (rng.next_u64() & 1) != 0;
                let cov_in = if use_cov {
                    ", uint covIn : SV_Coverage"
                } else {
                    ""
                };
                let cov_out = if use_cov {
                    ", out uint covOut : SV_Coverage"
                } else {
                    ""
                };
                let depth_out = if use_depth {
                    format!(", out float depthOut : {dsem}")
                } else {
                    String::new()
                };
                let targets = if rev {
                    "out float4 rt1 : SV_Target1, out float4 rt0 : SV_Target0"
                } else {
                    "out float4 rt0 : SV_Target0, out float4 rt1 : SV_Target1"
                };
                let cov_assign = if use_cov {
                    "covOut = covIn & 0x5u;"
                } else {
                    ""
                };
                let depth_assign = if use_depth {
                    "depthOut = saturate(pos.z);"
                } else {
                    ""
                };
                let early_blk = if early {
                    let cov_e = if use_cov {
                        "covOut = covIn & 0x3u;"
                    } else {
                        ""
                    };
                    let dep_e = if use_depth { "depthOut = 0.5;" } else { "" };
                    format!("if (pos.x < 1.0) {{ rt0 = float4(1,0,0,1); rt1 = float4(0,1,0,1); {cov_e} {dep_e} return; }}")
                } else {
                    String::new()
                };
                (
                    "ps_5_0",
                    "PSMain",
                    format!(
                        "void PSMain(float4 pos : SV_Position{cov_in}, {targets}{cov_out}{depth_out}) {{\n\
                         rt0 = float4(pos.xy, 0.0, 1.0); rt1 = float4(0.2, 0.3, 0.4, 1.0);\n\
                         {cov_assign} {depth_assign}\n\
                         {early_blk}\n\
                         rt0.z = 0.5; }}\n"
                    ),
                )
            }
            1 => {
                // PS mixed return value + out struct / out coverage
                let dsem = rng.pick(&depths);
                let use_inout = (rng.next_u64() & 1) != 0;
                let cov_param = if use_inout {
                    "inout uint cov : SV_Coverage"
                } else {
                    "uint covIn : SV_Coverage, out uint cov : SV_Coverage"
                };
                let cov_rhs = if use_inout {
                    "cov & 0xAu"
                } else {
                    "covIn & 0xAu"
                };
                let early_blk = if early {
                    "if (pos.y > 0.5) { depthOut = 0.25; return float4(0.9, 0.1, 0.1, 1.0); }"
                } else {
                    ""
                };
                (
                    "ps_5_0",
                    "PSMain",
                    format!(
                        "float4 PSMain(float4 pos : SV_Position, {cov_param}, out float depthOut : {dsem}) : SV_Target0 {{\n\
                         cov = {cov_rhs}; depthOut = saturate(pos.z); {early_blk}\n\
                         return float4(pos.x, pos.y, depthOut, 1.0); }}\n"
                    ),
                )
            }
            2 => {
                // VS out SV_Position + out struct + inout uv
                let early_blk = if early {
                    "if (vid == 0u) { ex.col = float4(1, 0, 0, 1); return; }"
                } else {
                    ""
                };
                (
                    "vs_5_0",
                    "VSMain",
                    format!(
                        "struct Ex {{ float4 col : COLOR0; }};\n\
                         void VSMain(float3 p : POSITION0, uint vid : SV_VertexID, inout float2 uv : TEXCOORD0, out float4 oPos : SV_Position, out Ex ex) {{\n\
                         oPos = float4(p, 1.0); uv += float2(0.1, 0.2); ex.col = float4(float(vid), uv, 1.0);\n\
                         {early_blk} oPos.w = 1.0; }}\n"
                    ),
                )
            }
            3 => {
                // GS TriangleStream + out param
                (
                    "gs_5_0",
                    "GSMain",
                    "struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; };\n\
                     [maxvertexcount(3)]\n\
                     void GSMain(triangle V inp[3], inout TriangleStream<V> s, out float4 tag : TEXCOORD1) {\n\
                     tag = float4(1, 2, 3, 4);\n\
                     for (int k = 0; k < 3; k++) { V o; o.pos = inp[k].pos; o.uv = inp[k].uv; s.Append(o); }\n\
                     s.RestartStrip(); }\n"
                        .to_owned(),
                )
            }
            _ => {
                // DS out SV_Position + out struct
                let early_blk = if early {
                    "if (uvw.x > 0.5) { ex.c = float4(1, 1, 0, 1); return; }"
                } else {
                    ""
                };
                (
                    "ds_5_0",
                    "DSMain",
                    format!(
                        "struct Cp {{ float4 pos : SV_Position; }};\n\
                         struct Pc {{ float e[3] : SV_TessFactor; float i : SV_InsideTessFactor; }};\n\
                         struct Ex {{ float4 c : COLOR0; }};\n\
                         [domain(\"tri\")]\n\
                         void DSMain(Pc pc, float3 uvw : SV_DomainLocation, const OutputPatch<Cp, 3> p, out float4 oPos : SV_Position, out Ex ex) {{\n\
                         oPos = p[0].pos * uvw.x + p[1].pos * uvw.y + p[2].pos * uvw.z;\n\
                         ex.c = float4(uvw, pc.i); {early_blk} ex.c.w += 0.5; }}\n"
                    ),
                )
            }
        };
        let label = format!("fuzz407_entry_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate(&src, entry, target, 0, &label);
        }));
        assert!(res.is_ok(), "{label} panicked or failed");
        passed += 1;
    }

    // Family 2: 660 non-square matrix mul/transpose/index/cast/cbuffer packing cases
    let dims = [(2u8, 3u8), (3, 2), (2, 4), (4, 2), (3, 4), (4, 3)];
    let quals = ["row_major", "column_major"];
    for i in 0..660usize {
        let (r1, c1) = *rng.pick(&dims);
        let c2 = 2u8 + (rng.next_usize(3) as u8);
        let q1 = *rng.pick(&quals);
        let q2 = *rng.pick(&quals);
        let flags = if (i & 3) == 0 { 0x8 } else { 0 };
        let tr = rng.next_usize(usize::from(r1));
        let tc = rng.next_usize(usize::from(c1));
        let use_sb = (i % 4) == 1;
        let sb_decl = if use_sb {
            format!("struct SbMat {{ {q1} float{r1}x{c1} m; }};\nStructuredBuffer<SbMat> sb : register(t0);")
        } else {
            String::new()
        };
        let sb_expr = if use_sb {
            format!("sb[0].m[{}].x", tr)
        } else {
            "0.0".to_owned()
        };
        let src = format!(
            "cbuffer Cb : register(b0) {{\n\
             {q1} float{r1}x{c1} mA;\n\
             {q2} float{c1}x{c2} mB;\n\
             float4x4 mSq;\n\
             }};\n\
             {sb_decl}\n\
             float4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n\
             float{r1} vr = (float{r1})pos;\n\
             float{c1} vc = (float{c1})pos;\n\
             float{c1} vm = mul(vr, mA);\n\
             float{r1} mv = mul(mA, vc);\n\
             float{r1}x{c2} mm = mul(mA, mB);\n\
             float{c1}x{r1} tm = transpose(mA);\n\
             float{c1} tmv = mul(vr, transpose(tm));\n\
             float2x2 sub = (float2x2)mSq;\n\
             float s = vm.x + mv.x + mm[{tr}].x + tm[{tc}].x + tmv.x + sub[0].y + {sb_expr};\n\
             return float4(s, s * 0.5, 0.25, 1.0); }}\n"
        );
        let label = format!("fuzz407_mat_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate(&src, "PSMain", "ps_5_0", flags, &label);
        }));
        assert!(res.is_ok(), "{label} panicked or failed");
        passed += 1;
    }

    // Family 3: 660 legacy projective + standard sampling cases
    let proj_ops = ["tex2Dproj", "tex3Dproj", "texCUBEproj"];
    let base_ops = ["tex2D", "tex3D", "texCUBE"];
    let samp_decls = [
        "sampler2D s : register(s0);",
        "sampler3D s : register(s1);",
        "samplerCUBE s : register(s2);",
    ];
    let coord_casts = ["uv.xy", "uv.xyz", "uv.xyz"];
    for i in 0..660usize {
        let k = rng.next_usize(3);
        let p_op = proj_ops[k];
        let b_op = base_ops[k];
        let decl = samp_decls[k];
        let c_cast = coord_casts[k];
        let w_scale = 0.25 + ((i % 7) as f32) * 0.25;
        let mix_base = (i & 1) == 0;
        let base_expr = if mix_base {
            format!(" + {b_op}(s, {c_cast})")
        } else {
            String::new()
        };
        let src = format!(
            "{decl}\n\
             float4 PSMain(float4 uv : TEXCOORD0) : SV_Target0 {{\n\
             float4 p = float4(uv.xyz, max(abs(uv.w), {w_scale:.2}));\n\
             return {p_op}(s, p){base_expr}; }}\n"
        );
        let label = format!("fuzz407_proj_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate(&src, "PSMain", "ps_5_0", 0, &label);
        }));
        assert!(res.is_ok(), "{label} panicked or failed");
        passed += 1;
    }

    // Family 4: 660 min16float/half vector & matrix arithmetic/cast cases
    let h_types = ["half", "min16float", "min10float"];
    let vec_lens = [2u8, 3, 4];
    for i in 0..660usize {
        let t1 = *rng.pick(&h_types);
        let t2 = *rng.pick(&h_types);
        let n = *rng.pick(&vec_lens);
        let (r, c) = *rng.pick(&dims);
        let use_pack = (i % 3) == 0;
        let pack_expr = if use_pack {
            "f16tof32(f32tof16(a.x))"
        } else {
            "a.x"
        };
        let lit_suffix = if (i & 1) == 0 { "h" } else { "f" };
        let src = format!(
            "cbuffer HCb : register(b0) {{ row_major {t1}{r}x{c} hm; }};\n\
             float4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n\
             {t1}{n} a = ({t1}{n})pos;\n\
             {t2}{n} b = {t2}{n}(1.0{lit_suffix});\n\
             {t1}{n} m = lerp(a + b, a * b, saturate(0.5{lit_suffix}));\n\
             {t1}{r} vr = ({t1}{r})pos;\n\
             {t1}{c} mv = mul(vr, hm);\n\
             float d = dot(m, b) + mv.x + {pack_expr};\n\
             return float4(d, d * 0.5, 0.1, 1.0); }}\n"
        );
        let label = format!("fuzz407_half_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate(&src, "PSMain", "ps_5_0", 0, &label);
        }));
        assert!(res.is_ok(), "{label} panicked or failed");
        passed += 1;
    }

    assert_eq!(passed, 2640, "expected exactly 2,640 fuzz cases");
}
