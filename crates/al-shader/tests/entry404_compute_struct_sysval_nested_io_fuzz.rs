//! Entry #404 tests: native HLSL entry-point struct-parameter system-value semantic lowering
//! across `cs_*`, `ms_*`, `as_*`, `vs_*`, `ps_*`, and `gs_*`, nested struct input/output
//! semantics matching DXC/FXC signature/Location order, clean `X3502` diagnostics for invalid
//! compute/mesh/amplification struct parameters, and 2,640 deterministic fuzz cases validated
//! pre-opt, post-opt, and double-opt with `validate_spirv` (0 panics).

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use al_shader::dxbc::parse_dxbc_container;
use al_shader::hlsl::{compile_hlsl_to_dxbc, compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::validate_spirv;

const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_POINTER: u16 = 32;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_CAPABILITY: u16 = 17;

const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;

const DEC_FLAT: u32 = 14;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;

const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;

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

fn has_cap(words: &[u32], cap: u32) -> bool {
    iter_insts(words)
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first().copied() == Some(cap))
}

fn has_builtin_var(words: &[u32], sc: u32, builtin: u32) -> bool {
    let insts = iter_insts(words);
    let mut ptr_sc = BTreeMap::new();
    let mut var_sc = BTreeMap::new();
    for (op, ops) in &insts {
        if *op == OP_TYPE_POINTER && ops.len() >= 3 {
            ptr_sc.insert(ops[0], ops[1]);
        } else if *op == OP_VARIABLE && ops.len() >= 3 {
            var_sc.insert(ops[1], ops[2]);
        }
    }
    insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE
            && ops.len() >= 3
            && ops[1] == DEC_BUILTIN
            && ops[2] == builtin
            && var_sc.get(&ops[0]).copied() == Some(sc)
    })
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

fn io_location_map(words: &[u32], target_sc: u32) -> BTreeMap<u32, (String, bool, bool)> {
    let insts = iter_insts(words);
    let mut types = BTreeMap::<u32, String>::new();
    let mut ptr_elem = BTreeMap::<u32, u32>::new();
    let mut var_info = BTreeMap::<u32, (u32, u32)>::new();
    let mut locs = BTreeMap::<u32, u32>::new();
    let mut flats = std::collections::BTreeSet::new();
    let mut per_prims = std::collections::BTreeSet::new();

    for (op, ops) in &insts {
        match *op {
            OP_TYPE_FLOAT if ops.len() >= 2 => {
                types.insert(ops[0], format!("f{}", ops[1]));
            }
            OP_TYPE_INT if ops.len() >= 3 => {
                let pfx = if ops[2] == 1 { "i" } else { "u" };
                types.insert(ops[0], format!("{pfx}{}", ops[1]));
            }
            OP_TYPE_VECTOR if ops.len() >= 3 => {
                let base = types
                    .get(&ops[1])
                    .cloned()
                    .unwrap_or_else(|| "?".to_owned());
                types.insert(ops[0], format!("{base}x{}", ops[2]));
            }
            OP_TYPE_ARRAY if ops.len() >= 3 => {
                let base = types
                    .get(&ops[1])
                    .cloned()
                    .unwrap_or_else(|| "?".to_owned());
                types.insert(ops[0], format!("arr<{base}>"));
            }
            OP_TYPE_POINTER if ops.len() >= 3 => {
                ptr_elem.insert(ops[0], ops[2]);
            }
            OP_VARIABLE if ops.len() >= 3 => {
                var_info.insert(ops[1], (ops[2], ops[0]));
            }
            OP_DECORATE if ops.len() >= 2 => {
                if ops[1] == DEC_LOCATION && ops.len() >= 3 {
                    locs.insert(ops[0], ops[2]);
                } else if ops[1] == DEC_FLAT {
                    flats.insert(ops[0]);
                } else if ops[1] == DEC_PER_PRIMITIVE_EXT {
                    per_prims.insert(ops[0]);
                }
            }
            _ => {}
        }
    }

    let mut out = BTreeMap::new();
    for (vid, loc) in locs {
        if let Some(&(sc, pty)) = var_info.get(&vid) {
            if sc == target_sc {
                let ty_desc = ptr_elem
                    .get(&pty)
                    .and_then(|eid| types.get(eid))
                    .cloned()
                    .unwrap_or_else(|| "?".to_owned());
                out.insert(
                    loc,
                    (ty_desc, flats.contains(&vid), per_prims.contains(&vid)),
                );
            }
        }
    }
    out
}

fn compile_and_validate_all(src: &str, entry: &str, target: &str, label: &str) -> Vec<u32> {
    let opts = HlslCompileOptions {
        source_name: label,
        entry_point: entry,
        target,
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("[{label}] compile failed: {e}\n--- HLSL ---\n{src}"));
    let pre = compiled.spirv.words;
    validate_spirv(&pre).unwrap_or_else(|e| panic!("[{label}] pre-opt validate failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] post-opt validate failed: {e}"));
    let (opt2, _) =
        optimize_spirv_with_stats(opt1).unwrap_or_else(|e| panic!("[{label}] opt2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("[{label}] double-opt validate failed: {e}"));
    pre
}

fn compile_expect_x3502(src: &str, entry: &str, target: &str, label: &str) -> String {
    let opts = HlslCompileOptions {
        source_name: label,
        entry_point: entry,
        target,
        defines: &[],
        flags: 0,
    };
    match compile_hlsl_to_spirv(src, &opts) {
        Ok(_) => panic!("[{label}] expected X3502 error, but succeeded!\n--- HLSL ---\n{src}"),
        Err(e) => {
            assert!(
                e.message.contains("X3502"),
                "[{label}] expected X3502 in diagnostic, got: {}",
                e.message
            );
            e.message
        }
    }
}

#[test]
fn spirv_cross_instancing_compute_and_computeboids_native() {
    // Exact pattern emitted by sokol-shdc / SPIRV-Cross for instancing-compute-sapp (cs_init + cs_update).
    let instancing_src = r#"
cbuffer cs_params : register(b0)
{
    float _27_dt : packoffset(c0);
    int _27_num_particles : packoffset(c0.y);
};

RWByteAddressBuffer _18 : register(u0);
static uint3 gl_GlobalInvocationID;

struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

void comp_main()
{
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= uint(_27_num_particles))
    {
        return;
    }
    float4 pos = asfloat(_18.Load4(idx * 48 + 0));
    float4 vel = asfloat(_18.Load4(idx * 48 + 16));
    vel.y -= 1.0 * _27_dt;
    pos += vel * _27_dt;
    if (pos.y < -2.0)
    {
        pos.y = -1.8;
        vel.y = -vel.y;
        vel *= 0.8;
    }
    _18.Store4(idx * 48 + 0, asuint(pos));
    _18.Store4(idx * 48 + 16, asuint(vel));
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}
"#;
    let words = compile_and_validate_all(
        instancing_src,
        "main",
        "cs_5_0",
        "spirv_cross_instancing_cs_update",
    );
    assert!(has_builtin_var(
        &words,
        SC_INPUT,
        BUILTIN_GLOBAL_INVOCATION_ID
    ));
    assert_eq!(
        count_builtin_vars(&words, SC_INPUT, BUILTIN_GLOBAL_INVOCATION_ID),
        1
    );

    // Exact pattern emitted by sokol-shdc / SPIRV-Cross for computeboids-sapp (ping-pong SRV + UAV).
    let boids_src = r#"
cbuffer sim_params : register(b0)
{
    float _42_dt : packoffset(c0);
    float _42_rule1_dist : packoffset(c0.y);
    uint _42_num_boids : packoffset(c0.z);
};

ByteAddressBuffer _15 : register(t0);
RWByteAddressBuffer _20 : register(u0);
static uint3 gl_GlobalInvocationID;

struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

void comp_main()
{
    uint index = gl_GlobalInvocationID.x;
    if (index >= _42_num_boids)
    {
        return;
    }
    float2 vPos = asfloat(_15.Load2(index * 16 + 0));
    float2 vVel = asfloat(_15.Load2(index * 16 + 8));
    float2 cMass = float2(0.0, 0.0);
    uint cMassCount = 0u;
    for (uint i = 0u; i < 4u; i++)
    {
        if (i == index)
        {
            continue;
        }
        float2 pos = asfloat(_15.Load2(i * 16 + 0));
        if (distance(pos, vPos) < _42_rule1_dist)
        {
            cMass += pos;
            cMassCount += 1u;
        }
    }
    if (cMassCount > 0u)
    {
        cMass = (cMass / float(cMassCount)) - vPos;
    }
    vVel += cMass * 0.02;
    vPos += vVel * _42_dt;
    _20.Store2(index * 16 + 0, asuint(vPos));
    _20.Store2(index * 16 + 8, asuint(vVel));
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}
"#;
    let words2 =
        compile_and_validate_all(boids_src, "main", "cs_5_0", "spirv_cross_computeboids_cs");
    assert!(has_builtin_var(
        &words2,
        SC_INPUT,
        BUILTIN_GLOBAL_INVOCATION_ID
    ));
    assert_eq!(
        count_builtin_vars(&words2, SC_INPUT, BUILTIN_GLOBAL_INVOCATION_ID),
        1
    );
}

#[test]
fn compute_multi_struct_scalar_nested_and_dedup() {
    let src = r#"
RWStructuredBuffer<uint> g_out : register(u0);

struct Empty {};

struct InnerIds
{
    uint3 gtid : SV_GroupThreadID;
    uint gidx : sv_groupindex;
};

struct MidIds
{
    InnerIds inner;
    int3 gid : SV_GroupID;
};

struct OuterIds
{
    uint3 dtid : SV_DispatchThreadID;
    MidIds mid;
};

[numthreads(8, 8, 1)]
void main(
    Empty unused_empty,
    OuterIds a,
    uint2 dtid_dup : SV_DispatchThreadID,
    InnerIds extra_local
)
{
    uint idx = a.dtid.x + dtid_dup.y + uint(a.mid.gid.x) + a.mid.inner.gtid.y
        + a.mid.inner.gidx + extra_local.gtid.x + extra_local.gidx;
    g_out[a.dtid.x] = idx;
}
"#;
    let words = compile_and_validate_all(src, "main", "cs_5_0", "cs_multi_nested_dedup");
    assert_eq!(
        count_builtin_vars(&words, SC_INPUT, BUILTIN_GLOBAL_INVOCATION_ID),
        1
    );
    assert_eq!(
        count_builtin_vars(&words, SC_INPUT, BUILTIN_WORKGROUP_ID),
        1
    );
    assert_eq!(
        count_builtin_vars(&words, SC_INPUT, BUILTIN_LOCAL_INVOCATION_ID),
        1
    );
    assert_eq!(
        count_builtin_vars(&words, SC_INPUT, BUILTIN_LOCAL_INVOCATION_INDEX),
        1
    );
}

#[test]
fn compute_invalid_struct_params_return_x3502() {
    let missing_field_sem = r#"
RWStructuredBuffer<uint> g_out : register(u0);
struct Bad { uint3 dtid : SV_DispatchThreadID; uint missing; };
[numthreads(1, 1, 1)]
void main(Bad b) { g_out[0] = b.dtid.x + b.missing; }
"#;
    compile_expect_x3502(missing_field_sem, "main", "cs_5_0", "cs_missing_field_sem");

    let non_sv_field_sem = r#"
RWStructuredBuffer<uint> g_out : register(u0);
struct Bad { float2 uv : TEXCOORD0; };
[numthreads(1, 1, 1)]
void main(Bad b) { g_out[0] = uint(b.uv.x); }
"#;
    compile_expect_x3502(non_sv_field_sem, "main", "cs_5_0", "cs_non_sv_field_sem");

    let wrong_stage_sv = r#"
RWStructuredBuffer<uint> g_out : register(u0);
struct Bad { float4 pos : SV_Position; };
[numthreads(1, 1, 1)]
void main(Bad b) { g_out[0] = uint(b.pos.x); }
"#;
    compile_expect_x3502(wrong_stage_sv, "main", "cs_5_0", "cs_wrong_stage_sv");

    let nested_missing_sem = r#"
RWStructuredBuffer<uint> g_out : register(u0);
struct Inner { uint3 gtid : SV_GroupThreadID; uint nope; };
struct Outer { uint3 dtid : SV_DispatchThreadID; Inner inner; };
[numthreads(1, 1, 1)]
void main(Outer o) { g_out[0] = o.dtid.x + o.inner.nope; }
"#;
    let msg = compile_expect_x3502(
        nested_missing_sem,
        "main",
        "cs_5_0",
        "cs_nested_missing_sem",
    );
    assert!(
        msg.contains("o.inner.nope"),
        "expected nested path in error: {msg}"
    );

    let array_field = r#"
RWStructuredBuffer<uint> g_out : register(u0);
struct Bad { uint3 dtid[2] : SV_DispatchThreadID; };
[numthreads(1, 1, 1)]
void main(Bad b) { g_out[0] = b.dtid[0].x; }
"#;
    compile_expect_x3502(array_field, "main", "cs_5_0", "cs_array_field");

    let matrix_field = r#"
RWStructuredBuffer<uint> g_out : register(u0);
struct Bad { float4x4 m : SV_DispatchThreadID; };
[numthreads(1, 1, 1)]
void main(Bad b) { g_out[0] = uint(b.m[0][0]); }
"#;
    compile_expect_x3502(matrix_field, "main", "cs_5_0", "cs_matrix_field");

    let scalar_missing = r#"
RWStructuredBuffer<uint> g_out : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id) { g_out[0] = id.x; }
"#;
    compile_expect_x3502(scalar_missing, "main", "cs_5_0", "cs_scalar_missing");
}

#[test]
fn nested_structs_vs_ps_gs_io_and_location_order() {
    let vs_src = r#"
struct InDeep
{
    float2 uv : TEXCOORD0;
    uint mat_id : TEXCOORD1;
};

struct InSub
{
    float3 nrm : NORMAL0;
    InDeep deep;
};

struct VSIn
{
    float3 pos : POSITION0;
    InSub sub;
};

struct OutDeep
{
    float2 uv : TEXCOORD0;
    nointerpolation uint mat_id : TEXCOORD1;
};

struct OutSub
{
    float4 col : COLOR0;
    OutDeep deep;
};

struct VSOut
{
    float4 pos : SV_Position;
    OutSub sub;
    float clip[2] : SV_ClipDistance;
};

VSOut main(VSIn inp, uint vid : SV_VertexID)
{
    VSOut o;
    o.pos = float4(inp.pos, 1.0);
    o.sub.col = float4(inp.sub.nrm, float(vid));
    o.sub.deep.uv = inp.sub.deep.uv;
    o.sub.deep.mat_id = inp.sub.deep.mat_id;
    o.clip[0] = inp.pos.x + 1.0;
    o.clip[1] = 1.0 - inp.pos.x;
    return o;
}
"#;
    let vs_dxbc = compile_hlsl_to_dxbc(
        vs_src,
        &HlslCompileOptions {
            source_name: "vs_nested_3level",
            entry_point: "main",
            target: "vs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("vs_nested_3level DXBC compile failed");
    let vs_parsed = parse_dxbc_container(&vs_dxbc).expect("parse vs DXBC");
    let in_sig: Vec<(&str, u32, u32, u8)> = vs_parsed
        .input_signature
        .iter()
        .map(|e| {
            (
                e.semantic_name.as_str(),
                e.semantic_index,
                e.register,
                e.mask,
            )
        })
        .collect();
    assert_eq!(
        in_sig,
        vec![
            ("POSITION", 0, 0, 0x7),
            ("NORMAL", 0, 1, 0x7),
            ("TEXCOORD", 0, 2, 0x3),
            ("TEXCOORD", 1, 3, 0x1),
            ("SV_VertexID", 0, 4, 0x1),
        ]
    );
    let out_sig: Vec<(&str, u32, u32, u8)> = vs_parsed
        .output_signature
        .iter()
        .map(|e| {
            (
                e.semantic_name.as_str(),
                e.semantic_index,
                e.register,
                e.mask,
            )
        })
        .collect();
    assert_eq!(
        out_sig,
        vec![
            ("SV_Position", 0, 0, 0xF),
            ("COLOR", 0, 1, 0xF),
            ("TEXCOORD", 0, 2, 0x3),
            ("TEXCOORD", 1, 3, 0x1),
            ("SV_ClipDistance", 0, 4, 0x1),
            ("SV_ClipDistance", 1, 5, 0x1),
        ]
    );

    let vs_words = compile_and_validate_all(vs_src, "main", "vs_5_0", "vs_nested_3level");
    let vs_in = io_location_map(&vs_words, SC_INPUT);
    assert!(vs_in.contains_key(&0));
    assert!(vs_in.contains_key(&1));
    assert!(vs_in.contains_key(&2));
    assert!(vs_in.contains_key(&3));

    let vs_out = io_location_map(&vs_words, SC_OUTPUT);
    // SV_Position occupies register slot 0 (BuiltIn Position), so sub.col starts at Location 1.
    assert!(vs_out.contains_key(&1));
    assert!(vs_out.contains_key(&2));
    assert!(vs_out.contains_key(&3));

    let ps_src = r#"
struct InDeep
{
    float2 uv : TEXCOORD0;
    nointerpolation uint mat_id : TEXCOORD1;
};

struct InSub
{
    float4 col : COLOR0;
    InDeep deep;
};

struct PSIn
{
    float4 pos : SV_Position;
    InSub sub;
    bool ff : SV_IsFrontFace;
};

struct OutAux
{
    float4 aux : SV_Target1;
    float depth : SV_Depth;
};

struct PSOut
{
    float4 color : SV_Target0;
    OutAux aux;
};

PSOut main(PSIn inp)
{
    float2 cuv = EvaluateAttributeAtCentroid(inp.sub.deep.uv);
    float gain = inp.ff ? 1.0 : 0.5;
    PSOut o;
    o.color = inp.sub.col * gain + float4(cuv, float(inp.sub.deep.mat_id), 1.0);
    o.aux.aux = float4(cuv, 0.0, 1.0);
    o.aux.depth = clamp(inp.pos.z, 0.0, 1.0);
    return o;
}
"#;
    let ps_words = compile_and_validate_all(ps_src, "main", "ps_5_0", "ps_nested_3level");
    let ps_out = io_location_map(&ps_words, SC_OUTPUT);
    assert!(ps_out.contains_key(&0));
    assert!(ps_out.contains_key(&1));

    let gs_src = r#"
struct SubAttr
{
    float2 uv : TEXCOORD0;
    float4 col : COLOR0;
};

struct GSIn
{
    float4 pos : SV_Position;
    SubAttr attr;
};

struct LayerMeta
{
    uint rt : SV_RenderTargetArrayIndex;
    uint vp : SV_ViewportArrayIndex;
};

struct GSOut
{
    float4 pos : SV_Position;
    SubAttr attr;
    LayerMeta meta;
};

[maxvertexcount(3)]
void main(triangle GSIn inp[3], inout TriangleStream<GSOut> stream)
{
    for (uint i = 0u; i < 3u; i++)
    {
        GSOut o;
        o.pos = inp[i].pos;
        o.attr.uv = inp[i].attr.uv;
        o.attr.col = inp[i].attr.col;
        o.meta.rt = i;
        o.meta.vp = 0u;
        stream.Append(o);
    }
}
"#;
    let gs_words = compile_and_validate_all(gs_src, "main", "gs_5_0", "gs_nested_io");
    assert!(has_builtin_var(&gs_words, SC_OUTPUT, BUILTIN_LAYER));
    assert!(has_builtin_var(
        &gs_words,
        SC_OUTPUT,
        BUILTIN_VIEWPORT_INDEX
    ));

    // Struct inheritance nested inside VS output + brace init return.
    let inherit_src = r#"
struct Base { float2 uv : TEXCOORD0; };
struct Child : Base { float3 nrm : NORMAL0; };
struct VSOut { Child c; float4 pos : SV_Position; };
VSOut main(float3 p : POSITION0)
{
    return { { float2(0.0, 1.0), float3(0.0, 0.0, 1.0) }, float4(p, 1.0) };
}
"#;
    let inh_dxbc = compile_hlsl_to_dxbc(
        inherit_src,
        &HlslCompileOptions {
            source_name: "vs_nested_inherit",
            entry_point: "main",
            target: "vs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("vs_nested_inherit DXBC compile failed");
    let inh_parsed = parse_dxbc_container(&inh_dxbc).expect("parse inherit DXBC");
    let inh_sig: Vec<(&str, u32, u32, u8)> = inh_parsed
        .output_signature
        .iter()
        .map(|e| {
            (
                e.semantic_name.as_str(),
                e.semantic_index,
                e.register,
                e.mask,
            )
        })
        .collect();
    assert_eq!(
        inh_sig,
        vec![
            ("TEXCOORD", 0, 0, 0x3),
            ("NORMAL", 0, 1, 0x7),
            ("SV_Position", 0, 2, 0xF),
        ]
    );

    let inh_words = compile_and_validate_all(inherit_src, "main", "vs_5_0", "vs_nested_inherit");
    let inh_out = io_location_map(&inh_words, SC_OUTPUT);
    assert!(inh_out.contains_key(&0));
    assert!(inh_out.contains_key(&1));
}

#[test]
fn mesh_and_amplification_struct_sysvals_and_nested_outputs() {
    let ms_src = r#"
struct LocalIds
{
    uint3 gtid : SV_GroupThreadID;
    uint gidx : SV_GroupIndex;
};

struct MeshIds
{
    LocalIds local;
    uint3 gid : SV_GroupID;
    uint3 dtid : SV_DispatchThreadID;
};

struct VAttr
{
    float2 uv : TEXCOORD0;
    uint mat_id : TEXCOORD1;
};

struct VOut
{
    float4 pos : SV_Position;
    VAttr attr;
};

struct PMeta
{
    bool cull : SV_CullPrimitive;
    uint layer : SV_RenderTargetArrayIndex;
    uint vp : SV_ViewportArrayIndex;
};

struct POut
{
    PMeta meta;
    float4 tint : COLOR0;
};

[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void MS_Main(
    MeshIds ids,
    out vertices VOut verts[3],
    out indices uint3 tris[1],
    out primitives POut prims[1]
)
{
    SetMeshOutputCounts(3u, 1u);
    if (ids.local.gidx == 0u)
    {
        // Whole-struct assignment.
        VOut v0;
        v0.pos = float4(float(ids.gid.x), 0.0, 0.0, 1.0);
        v0.attr.uv = float2(0.0, 0.0);
        v0.attr.mat_id = ids.dtid.x;
        verts[0] = v0;

        // Sub-struct assignment + direct leaf write.
        VAttr a1;
        a1.uv = float2(1.0, 0.0);
        a1.mat_id = 1u;
        verts[1].pos = float4(1.0, 0.0, 0.0, 1.0);
        verts[1].attr = a1;

        // Deep leaf-by-leaf write.
        verts[2].pos = float4(0.0, 1.0, 0.0, 1.0);
        verts[2].attr.uv = float2(0.0, 1.0);
        verts[2].attr.mat_id = ids.local.gtid.x;

        tris[0] = uint3(0u, 1u, 2u);

        prims[0].meta.cull = false;
        prims[0].meta.layer = ids.gid.y;
        prims[0].meta.vp = 0u;
        prims[0].tint = float4(1.0, 0.5, 0.25, 1.0);
    }
}
"#;
    let ms_words = compile_and_validate_all(ms_src, "MS_Main", "ms_6_5", "ms_struct_nested");
    assert!(has_builtin_var(
        &ms_words,
        SC_INPUT,
        BUILTIN_LOCAL_INVOCATION_ID
    ));
    assert!(has_builtin_var(
        &ms_words,
        SC_INPUT,
        BUILTIN_LOCAL_INVOCATION_INDEX
    ));
    assert!(has_builtin_var(&ms_words, SC_INPUT, BUILTIN_WORKGROUP_ID));
    assert!(has_builtin_var(
        &ms_words,
        SC_INPUT,
        BUILTIN_GLOBAL_INVOCATION_ID
    ));
    assert!(has_builtin_var(
        &ms_words,
        SC_OUTPUT,
        BUILTIN_CULL_PRIMITIVE_EXT
    ));
    assert!(has_builtin_var(&ms_words, SC_OUTPUT, BUILTIN_LAYER));
    assert!(has_builtin_var(
        &ms_words,
        SC_OUTPUT,
        BUILTIN_VIEWPORT_INDEX
    ));
    assert!(has_cap(&ms_words, CAP_SHADER_LAYER));
    assert!(has_cap(&ms_words, CAP_SHADER_VIEWPORT_INDEX));

    let ms_out = io_location_map(&ms_words, SC_OUTPUT);
    // Vertex attr.uv -> loc 1, attr.mat_id -> loc 2 (Flat); Primitive tint -> loc 3 (PerPrimitiveEXT),
    // placed strictly after all VertOut Location slots (Entry #410).
    assert_eq!(
        ms_out.get(&1).map(|(t, f, _)| (t.as_str(), *f)),
        Some(("arr<f32x2>", false))
    );
    assert_eq!(
        ms_out.get(&2).map(|(t, f, _)| (t.as_str(), *f)),
        Some(("arr<u32>", true))
    );
    assert_eq!(
        ms_out.get(&3).map(|(t, _, pp)| (t.as_str(), *pp)),
        Some(("arr<f32x4>", true))
    );

    let as_src = r#"
struct TaskPayload { uint count; };
groupshared TaskPayload s_payload;

struct TaskLocal { uint3 gtid : SV_GroupThreadID; uint gidx : SV_GroupIndex; };
struct TaskIds { TaskLocal local; uint3 gid : SV_GroupID; uint3 dtid : SV_DispatchThreadID; };

[numthreads(32, 1, 1)]
void AS_Main(TaskIds ids)
{
    if (ids.local.gidx == 0u)
    {
        s_payload.count = ids.gid.x + ids.dtid.x + ids.local.gtid.x + 1u;
    }
    GroupMemoryBarrierWithGroupSync();
    DispatchMesh(s_payload.count, 1u, 1u, s_payload);
}
"#;
    let as_words = compile_and_validate_all(as_src, "AS_Main", "as_6_5", "as_struct_sysvals");
    assert!(has_builtin_var(
        &as_words,
        SC_INPUT,
        BUILTIN_LOCAL_INVOCATION_ID
    ));
    assert!(has_builtin_var(
        &as_words,
        SC_INPUT,
        BUILTIN_LOCAL_INVOCATION_INDEX
    ));
    assert!(has_builtin_var(&as_words, SC_INPUT, BUILTIN_WORKGROUP_ID));
    assert!(has_builtin_var(
        &as_words,
        SC_INPUT,
        BUILTIN_GLOBAL_INVOCATION_ID
    ));

    // Negative X3502 diagnostics on ms_6_5 and as_6_5.
    let ms_bad = r#"
struct BadIn { uint3 gtid : SV_GroupThreadID; uint oops; };
struct V { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void MS_Bad(BadIn b, out vertices V verts[3], out indices uint3 tris[1])
{
    SetMeshOutputCounts(3u, 1u);
    verts[0].pos = float4(0, 0, 0, 1);
    verts[1].pos = float4(1, 0, 0, 1);
    verts[2].pos = float4(0, 1, 0, 1);
    tris[0] = uint3(0u, 1u, 2u);
}
"#;
    compile_expect_x3502(ms_bad, "MS_Bad", "ms_6_5", "ms_missing_field_sem");

    let as_bad = r#"
struct Payload { uint n; };
groupshared Payload s_p;
struct BadIn { float2 uv : TEXCOORD0; };
[numthreads(1, 1, 1)]
void AS_Bad(BadIn b)
{
    s_p.n = uint(b.uv.x);
    DispatchMesh(1u, 1u, 1u, s_p);
}
"#;
    compile_expect_x3502(as_bad, "AS_Bad", "as_6_5", "as_bad_field_sem");
}

#[test]
fn entry404_fuzz_2640_deterministic_cases() {
    let mut rng = Rng(0x0404_2026_1220_ABCD);
    let mut total = 0usize;

    let cs_sems = [
        ("SV_DispatchThreadID", 3usize),
        ("SV_GroupID", 3usize),
        ("SV_GroupThreadID", 3usize),
        ("SV_GroupIndex", 1usize),
    ];
    let cs_vec_tys = ["uint", "uint2", "uint3", "uint4", "int", "int3"];
    let cs_scalar_tys = ["uint", "int"];
    let io_tys = ["float", "float2", "float3", "float4", "uint", "int2"];
    let io_sems = ["TEXCOORD", "COLOR", "NORMAL", "TANGENT"];

    // 1. 600 compute struct-sysval fuzz cases (flat, nested, multi-param, SPIRV-Cross static global).
    for i in 0..600usize {
        let mode = i % 4;
        let wg_x = 1u32 << rng.next_usize(6);
        let wg_y = 1u32 << rng.next_usize(3);
        let (s0, c0) = *rng.pick(&cs_sems);
        let (s1, c1) = *rng.pick(&cs_sems);
        let (s2, c2) = *rng.pick(&cs_sems);
        let t0 = if c0 == 1 {
            *rng.pick(&cs_scalar_tys)
        } else {
            *rng.pick(&cs_vec_tys)
        };
        let t1 = if c1 == 1 {
            *rng.pick(&cs_scalar_tys)
        } else {
            *rng.pick(&cs_vec_tys)
        };
        let t2 = if c2 == 1 {
            *rng.pick(&cs_scalar_tys)
        } else {
            *rng.pick(&cs_vec_tys)
        };
        let e0 = if t0.contains('2') || t0.contains('3') || t0.contains('4') {
            "uint(a.f0.x)"
        } else {
            "uint(a.f0)"
        };
        let e1 = if t1.contains('2') || t1.contains('3') || t1.contains('4') {
            ".x"
        } else {
            ""
        };
        let e2 = if t2.contains('2') || t2.contains('3') || t2.contains('4') {
            ".x"
        } else {
            ""
        };

        let src = match mode {
            0 => format!(
                "RWStructuredBuffer<uint> g_out : register(u0);\n\
                 static {t0} g_sv;\n\
                 struct SPIRV_Cross_Input {{ {t0} f0 : {s0}; }};\n\
                 void comp_main() {{ g_out[0] = uint({}); }}\n\
                 [numthreads({wg_x}, {wg_y}, 1)]\n\
                 void main(SPIRV_Cross_Input a) {{ g_sv = a.f0; comp_main(); }}",
                if t0.contains('2') || t0.contains('3') || t0.contains('4') {
                    "g_sv.x"
                } else {
                    "g_sv"
                }
            ),
            1 => format!(
                "RWStructuredBuffer<uint> g_out : register(u0);\n\
                 struct Inner {{ {t1} f1 : {s1}; {t2} f2 : {s2}; }};\n\
                 struct Outer {{ {t0} f0 : {s0}; Inner sub; }};\n\
                 [numthreads({wg_x}, {wg_y}, 1)]\n\
                 void main(Outer a) {{ g_out[0] = {e0} + uint(a.sub.f1{e1}) + uint(a.sub.f2{e2}); }}"
            ),
            2 => format!(
                "RWStructuredBuffer<uint> g_out : register(u0);\n\
                 struct L2 {{ {t2} f2 : {s2}; }};\n\
                 struct L1 {{ {t1} f1 : {s1}; L2 d; }};\n\
                 struct L0 {{ {t0} f0 : {s0}; L1 m; }};\n\
                 [numthreads({wg_x}, {wg_y}, 1)]\n\
                 void main(L0 a) {{ g_out[0] = {e0} + uint(a.m.f1{e1}) + uint(a.m.d.f2{e2}); }}"
            ),
            _ => format!(
                "RWStructuredBuffer<uint> g_out : register(u0);\n\
                 struct A {{ {t0} f0 : {s0}; }};\n\
                 struct B {{ {t1} f1 : {s1}; }};\n\
                 [numthreads({wg_x}, {wg_y}, 1)]\n\
                 void main(A a, B b, {t2} sc : {s2}) {{ g_out[0] = {e0} + uint(b.f1{e1}) + uint(sc{e2}); }}"
            ),
        };
        let label = format!("fuzz404_cs_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate_all(&src, "main", "cs_5_0", &label);
        }));
        assert!(res.is_ok(), "[{label}] panicked:\n{src}");
        total += 1;
    }

    // 2. 300 compute negative diagnostic fuzz cases (must return Err(X3502), 0 panics).
    let bad_sems = [
        "TEXCOORD0",
        "COLOR0",
        "NORMAL0",
        "SV_Position",
        "SV_Target0",
    ];
    for i in 0..300usize {
        let kind = i % 5;
        let bad_s = *rng.pick(&bad_sems);
        let src = match kind {
            0 => "RWStructuredBuffer<uint> g_out : register(u0);\nstruct B { uint3 a : SV_DispatchThreadID; uint nope; };\n[numthreads(1,1,1)] void main(B b) { g_out[0] = b.nope; }".to_owned(),
            1 => format!("RWStructuredBuffer<uint> g_out : register(u0);\nstruct B {{ uint3 a : {bad_s}; }};\n[numthreads(1,1,1)] void main(B b) {{ g_out[0] = b.a.x; }}"),
            2 => "RWStructuredBuffer<uint> g_out : register(u0);\nstruct I { uint nope; };\nstruct O { uint3 a : SV_GroupID; I sub; };\n[numthreads(1,1,1)] void main(O o) { g_out[0] = o.a.x; }".to_owned(),
            3 => "RWStructuredBuffer<uint> g_out : register(u0);\nstruct B { uint3 arr[2] : SV_DispatchThreadID; };\n[numthreads(1,1,1)] void main(B b) { g_out[0] = b.arr[0].x; }".to_owned(),
            _ => format!("RWStructuredBuffer<uint> g_out : register(u0);\n[numthreads(1,1,1)] void main(float4 x : {bad_s}) {{ g_out[0] = uint(x.x); }}"),
        };
        let label = format!("fuzz404_cs_neg_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_expect_x3502(&src, "main", "cs_5_0", &label);
        }));
        assert!(res.is_ok(), "[{label}] panicked:\n{src}");
        total += 1;
    }

    // 3. 600 VS nested-struct I/O fuzz cases.
    for i in 0..600usize {
        let t0 = *rng.pick(&io_tys);
        let t1 = *rng.pick(&io_tys);
        let s0 = format!("{}{}", rng.pick(&io_sems), rng.next_usize(4));
        let s1 = format!("{}{}", rng.pick(&io_sems), 4 + rng.next_usize(4));
        let interp0 = if t0.starts_with("uint") || t0.starts_with("int") {
            "nointerpolation "
        } else {
            ""
        };
        let interp1 = if t1.starts_with("uint") || t1.starts_with("int") {
            "nointerpolation "
        } else {
            ""
        };
        let pos_first = i % 2 == 0;
        let deep = i % 3 == 0;
        let src = if deep {
            format!(
                "struct L2 {{ {interp1}{t1} b : {s1}; }};\n\
                 struct L1 {{ {interp0}{t0} a : {s0}; L2 d; }};\n\
                 struct VIn {{ float3 p : POSITION0; L1 m; }};\n\
                 struct VOut {{ {} L1 m; {} }};\n\
                 VOut main(VIn inp, uint vid : SV_VertexID) {{ VOut o; {} o.m.a = inp.m.a; o.m.d.b = inp.m.d.b; return o; }}",
                if pos_first { "float4 pos : SV_Position;" } else { "" },
                if !pos_first { "float4 pos : SV_Position;" } else { "" },
                "o.pos = float4(inp.p, float(vid));"
            )
        } else {
            format!(
                "struct Sub {{ {interp0}{t0} a : {s0}; {interp1}{t1} b : {s1}; }};\n\
                 struct VIn {{ float3 p : POSITION0; Sub s; }};\n\
                 struct VOut {{ {} Sub s; {} }};\n\
                 VOut main(VIn inp) {{ VOut o; o.pos = float4(inp.p, 1.0); o.s = inp.s; return o; }}",
                if pos_first { "float4 pos : SV_Position;" } else { "" },
                if !pos_first { "float4 pos : SV_Position;" } else { "" },
            )
        };
        let label = format!("fuzz404_vs_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate_all(&src, "main", "vs_5_0", &label);
        }));
        assert!(res.is_ok(), "[{label}] panicked:\n{src}");
        total += 1;
    }

    // 4. 480 PS nested-struct I/O fuzz cases.
    for i in 0..480usize {
        let with_depth = i % 4 == 0;
        let with_ff = i % 3 == 0;
        let with_mrt = i % 2 == 0;
        let t0 = *rng.pick(&["float2", "float3", "float4"]);
        let expr_x = if t0 == "float2" {
            "float4(inp.s.d.a, 0.0, 1.0)"
        } else if t0 == "float3" {
            "float4(inp.s.d.a, 1.0)"
        } else {
            "inp.s.d.a"
        };
        let src = format!(
            "struct InD {{ {t0} a : TEXCOORD0; }};\n\
             struct InS {{ float4 c : COLOR0; InD d; }};\n\
             struct PIn {{ float4 pos : SV_Position; InS s; {} }};\n\
             struct OutAux {{ {} {} }};\n\
             struct POut {{ float4 rt0 : SV_Target0; {} }};\n\
             POut main(PIn inp) {{\n\
                 float gain = {};\n\
                 POut o;\n\
                 o.rt0 = (inp.s.c + {expr_x}) * gain;\n\
                 {}\n\
                 {}\n\
                 return o;\n\
             }}",
            if with_ff {
                "bool ff : SV_IsFrontFace;"
            } else {
                ""
            },
            if with_mrt {
                "float4 rt1 : SV_Target1;"
            } else {
                ""
            },
            if with_depth {
                "float z : SV_Depth;"
            } else {
                ""
            },
            if with_mrt || with_depth {
                "OutAux aux;"
            } else {
                ""
            },
            if with_ff { "inp.ff ? 1.0 : 0.5" } else { "1.0" },
            if with_mrt { "o.aux.rt1 = inp.s.c;" } else { "" },
            if with_depth {
                "o.aux.z = clamp(inp.pos.z, 0.0, 1.0);"
            } else {
                ""
            },
        );
        let label = format!("fuzz404_ps_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate_all(&src, "main", "ps_5_0", &label);
        }));
        assert!(res.is_ok(), "[{label}] panicked:\n{src}");
        total += 1;
    }

    // 5. 240 GS nested-struct I/O fuzz cases.
    let gs_prims = [("point", 1usize), ("line", 2usize), ("triangle", 3usize)];
    for i in 0..240usize {
        let (prim_kw, nverts) = *rng.pick(&gs_prims);
        let with_layer = i % 2 == 0;
        let with_vp = i % 3 == 0;
        let src = format!(
            "struct Sub {{ float2 uv : TEXCOORD0; float4 col : COLOR0; }};\n\
             struct GIn {{ float4 pos : SV_Position; Sub s; }};\n\
             struct Meta {{ {} {} }};\n\
             struct GOut {{ float4 pos : SV_Position; Sub s; {} }};\n\
             [maxvertexcount({nverts})]\n\
             void main({prim_kw} GIn inp[{nverts}], inout TriangleStream<GOut> st) {{\n\
                 for (uint k = 0u; k < {nverts}u; k++) {{\n\
                     GOut o;\n\
                     o.pos = inp[k].pos;\n\
                     o.s = inp[k].s;\n\
                     {}\n\
                     {}\n\
                     st.Append(o);\n\
                 }}\n\
             }}",
            if with_layer {
                "uint rt : SV_RenderTargetArrayIndex;"
            } else {
                ""
            },
            if with_vp {
                "uint vp : SV_ViewportArrayIndex;"
            } else {
                ""
            },
            if with_layer || with_vp { "Meta m;" } else { "" },
            if with_layer { "o.m.rt = k;" } else { "" },
            if with_vp { "o.m.vp = k;" } else { "" },
        );
        let label = format!("fuzz404_gs_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate_all(&src, "main", "gs_5_0", &label);
        }));
        assert!(res.is_ok(), "[{label}] panicked:\n{src}");
        total += 1;
    }

    // 6. 420 MS/AS (`ms_6_5` and `as_6_5`) struct-sysval + nested output fuzz cases.
    for i in 0..420usize {
        let (s0, c0) = *rng.pick(&cs_sems);
        let (s1, c1) = *rng.pick(&cs_sems);
        let t0 = if c0 == 1 {
            "uint"
        } else {
            *rng.pick(&["uint2", "uint3", "int3"])
        };
        let t1 = if c1 == 1 {
            "uint"
        } else {
            *rng.pick(&["uint2", "uint3", "int3"])
        };
        let acc0 = if t0 == "uint" { "ids.a" } else { "ids.a.x" };
        let acc1 = if t1 == "uint" {
            "ids.sub.b"
        } else {
            "ids.sub.b.x"
        };
        let is_as = i % 3 == 0;
        let (target, src) = if is_as {
            (
                "as_6_5",
                format!(
                    "struct P {{ uint cnt; }};\n\
                     groupshared P s_p;\n\
                     struct Sub {{ {t1} b : {s1}; }};\n\
                     struct Ids {{ {t0} a : {s0}; Sub sub; }};\n\
                     [numthreads(8, 1, 1)]\n\
                     void main(Ids ids) {{\n\
                         if (uint({acc0}) == 0u) {{ s_p.cnt = uint({acc1}) + 1u; }}\n\
                         GroupMemoryBarrierWithGroupSync();\n\
                         DispatchMesh(s_p.cnt, 1u, 1u, s_p);\n\
                     }}"
                ),
            )
        } else {
            let assign_whole = i % 2 == 0;
            let body = if assign_whole {
                format!(
                    "VOut v;\n\
                     v.pos = float4(float(uint({acc0})), 0.0, 0.0, 1.0);\n\
                     v.attr.uv = float2(float(uint({acc1})), 1.0);\n\
                     v.attr.id = uint({acc0});\n\
                     verts[0] = v; verts[1] = v; verts[2] = v;"
                )
            } else {
                format!(
                    "verts[0].pos = float4(0,0,0,1); verts[0].attr.uv = float2(0,0); verts[0].attr.id = uint({acc0});\n\
                     verts[1].pos = float4(1,0,0,1); verts[1].attr.uv = float2(1,0); verts[1].attr.id = uint({acc1});\n\
                     verts[2].pos = float4(0,1,0,1); verts[2].attr.uv = float2(0,1); verts[2].attr.id = 0u;"
                )
            };
            (
                "ms_6_5",
                format!(
                    "struct Sub {{ {t1} b : {s1}; }};\n\
                     struct Ids {{ {t0} a : {s0}; Sub sub; }};\n\
                     struct VAttr {{ float2 uv : TEXCOORD0; uint id : TEXCOORD1; }};\n\
                     struct VOut {{ float4 pos : SV_Position; VAttr attr; }};\n\
                     struct PMeta {{ bool cull : SV_CullPrimitive; }};\n\
                     struct POut {{ PMeta m; float4 col : COLOR0; }};\n\
                     [outputtopology(\"triangle\")]\n\
                     [numthreads(4, 1, 1)]\n\
                     void main(Ids ids, out vertices VOut verts[3], out indices uint3 tris[1], out primitives POut prims[1]) {{\n\
                         SetMeshOutputCounts(3u, 1u);\n\
                         {body}\n\
                         tris[0] = uint3(0u, 1u, 2u);\n\
                         prims[0].m.cull = false;\n\
                         prims[0].col = float4(1, 1, 1, 1);\n\
                     }}"
                ),
            )
        };
        let label = format!("fuzz404_dx12u_{i}");
        let res = catch_unwind(AssertUnwindSafe(|| {
            compile_and_validate_all(&src, "main", target, &label);
        }));
        assert!(res.is_ok(), "[{label}] panicked:\n{src}");
        total += 1;
    }

    assert_eq!(
        total, 2640,
        "expected exactly 2,640 deterministic fuzz cases"
    );
}
