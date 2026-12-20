use std::collections::{BTreeMap, BTreeSet};

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_EXTENSION: u16 = 10;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_POINTER: u16 = 32;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;

const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;

// Capabilities
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_MULTI_VIEW: u32 = 4439;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Storage classes
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

// Decorations
const DEC_BUILTIN: u32 = 11;
const DEC_FLAT: u32 = 14;
const DEC_LOCATION: u32 = 30;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;

// BuiltIns
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const BUILTIN_VIEW_INDEX: u32 = 4440;

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn decode_spv_str(ops: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(ops.len() * 4);
    for &w in ops {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn has_cap(words: &[u32], cap: u32) -> bool {
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == OP_CAPABILITY && ops == [cap])
}

fn has_ext(words: &[u32], name: &str) -> bool {
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == OP_EXTENSION && decode_spv_str(ops) == name)
}

fn has_op(words: &[u32], target: u16) -> bool {
    iter_spv(words).iter().any(|&(op, _)| op == target)
}

fn has_builtin(words: &[u32], bi: u32) -> bool {
    iter_spv(words).iter().any(|&(op, ops)| {
        (op == OP_DECORATE && ops.len() >= 3 && ops[1] == DEC_BUILTIN && ops[2] == bi)
            || (op == OP_MEMBER_DECORATE && ops.len() >= 4 && ops[2] == DEC_BUILTIN && ops[3] == bi)
    })
}

fn has_builtin_sc(words: &[u32], sc: u32, bi: u32) -> bool {
    let insts = iter_spv(words);
    let vars: BTreeSet<u32> = insts
        .iter()
        .filter_map(|&(op, ops)| {
            if op == OP_VARIABLE && ops.len() >= 3 && ops[2] == sc {
                Some(ops[1])
            } else {
                None
            }
        })
        .collect();
    insts.iter().any(|&(op, ops)| {
        op == OP_DECORATE
            && ops.len() >= 3
            && ops[1] == DEC_BUILTIN
            && ops[2] == bi
            && vars.contains(&ops[0])
    })
}

fn io_location_details(words: &[u32], sc: u32) -> (BTreeMap<u32, (String, bool, bool)>, bool) {
    let insts = iter_spv(words);
    let mut types: BTreeMap<u32, String> = BTreeMap::new();
    let mut ptr_pointee: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vars: BTreeMap<u32, u32> = BTreeMap::new();
    let mut locs: BTreeMap<u32, u32> = BTreeMap::new();
    let mut flats: BTreeSet<u32> = BTreeSet::new();
    let mut per_prims: BTreeSet<u32> = BTreeSet::new();

    for &(op, ops) in &insts {
        match op {
            OP_TYPE_INT if ops.len() >= 3 => {
                let name = if ops[2] == 1 { "i32" } else { "u32" };
                types.insert(ops[0], name.to_owned());
            }
            OP_TYPE_FLOAT if ops.len() >= 2 => {
                types.insert(ops[0], "f32".to_owned());
            }
            OP_TYPE_VECTOR if ops.len() >= 3 => {
                let elem = types.get(&ops[1]).map(String::as_str).unwrap_or("?");
                types.insert(ops[0], format!("{elem}x{}", ops[2]));
            }
            OP_TYPE_ARRAY if ops.len() >= 3 => {
                let elem = types.get(&ops[1]).map(String::as_str).unwrap_or("?");
                types.insert(ops[0], format!("arr<{elem}>"));
            }
            OP_TYPE_POINTER if ops.len() >= 3 => {
                ptr_pointee.insert(ops[0], ops[2]);
            }
            OP_VARIABLE if ops.len() >= 3 && ops[2] == sc => {
                vars.insert(ops[1], ops[0]);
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

    let mut by_loc: BTreeMap<u32, (String, bool, bool)> = BTreeMap::new();
    let mut collision = false;
    for (vid, ptr_ty) in vars {
        if let Some(&loc) = locs.get(&vid) {
            let pointee = ptr_pointee.get(&ptr_ty).copied().unwrap_or(0);
            let ty_desc = types
                .get(&pointee)
                .cloned()
                .unwrap_or_else(|| "other".to_owned());
            if by_loc.contains_key(&loc) {
                collision = true;
            }
            by_loc.insert(
                loc,
                (ty_desc, flats.contains(&vid), per_prims.contains(&vid)),
            );
        }
    }
    (by_loc, collision)
}

fn compile_validate_opt(source: &str, entry: &str, target: &str, label: &str) -> Vec<u32> {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) compile failed: {e}"));

    validate_spirv(&compiled.spirv.words).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) pre-opt validate_spirv failed: {e:?}")
    });

    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) spv_opt pass 1 failed: {e:?}"));
    validate_spirv(&opt1).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) post-opt validate_spirv failed: {e:?}")
    });

    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) spv_opt pass 2 failed: {e:?}"));
    validate_spirv(&opt2).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) double-opt validate_spirv failed: {e:?}")
    });

    opt1
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, max: usize) -> usize {
        (self.next() as usize) % max
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.range(items.len())]
    }

    fn coin(&mut self) -> bool {
        (self.next() & 1) == 0
    }
}

#[test]
fn entry410_mesh_prim_locations_disjoint_and_ps_per_primitive_ext() {
    // VertOut: SV_Position (slot 0), uv (slot 1), mat_id (slot 2)
    // PrimOut: cull (builtin), layer (builtin), vp (builtin), tint (slot 3), tag (slot 4)
    let ms_src = r#"
struct VertOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    uint mat_id : TEXCOORD1;
};
struct PrimOut {
    bool cull : SV_CullPrimitive;
    uint layer : SV_RenderTargetArrayIndex;
    uint vp : SV_ViewportArrayIndex;
    float4 tint : COLOR0;
    uint tag : TEXCOORD2;
};

[numthreads(3, 1, 1)]
[outputtopology("triangle")]
void MS_Main(
    uint gtid : SV_GroupThreadID,
    out vertices VertOut verts[3],
    out indices uint3 tris[1],
    out primitives PrimOut prims[1]
) {
    SetMeshOutputCounts(3, 1);
    verts[gtid].pos = float4(float(gtid), 0.0, 0.5, 1.0);
    verts[gtid].uv = float2(float(gtid), 1.0);
    verts[gtid].mat_id = gtid + 1u;
    if (gtid == 0u) {
        tris[0] = uint3(0, 1, 2);
        prims[0].cull = false;
        prims[0].layer = 0u;
        prims[0].vp = 0u;
        prims[0].tint = float4(0.25, 0.5, 0.75, 1.0);
        prims[0].tag = 42u;
    }
}
"#;
    let ms_words = compile_validate_opt(ms_src, "MS_Main", "ms_6_5", "entry410_ms_perprim");
    let (ms_out, ms_collision) = io_location_details(&ms_words, SC_OUTPUT);
    assert!(
        !ms_collision,
        "MeshEXT outputs must have zero Location collisions: {ms_out:?}"
    );
    assert_eq!(
        ms_out.get(&1),
        Some(&("arr<f32x2>".to_owned(), false, false))
    );
    assert_eq!(ms_out.get(&2), Some(&("arr<u32>".to_owned(), true, false)));
    assert_eq!(
        ms_out.get(&3),
        Some(&("arr<f32x4>".to_owned(), false, true))
    );
    assert_eq!(ms_out.get(&4), Some(&("arr<u32>".to_owned(), true, true)));

    // Reversed parameter order: `out primitives` BEFORE `out vertices` must still avoid collisions!
    let ms_rev_src = r#"
struct VertOut {
    float4 pos : SV_Position;
    float3 norm : NORMAL0;
};
struct PrimOut {
    float4 tint : COLOR0;
    uint pid : TEXCOORD1;
};

[numthreads(3, 1, 1)]
[outputtopology("triangle")]
void MS_Rev(
    out primitives PrimOut prims[1],
    uint gtid : SV_GroupThreadID,
    out indices uint3 tris[1],
    out vertices VertOut verts[3]
) {
    SetMeshOutputCounts(3, 1);
    verts[gtid].pos = float4(0.0, 0.0, 0.5, 1.0);
    verts[gtid].norm = float3(0.0, 0.0, 1.0);
    if (gtid == 0u) {
        tris[0] = uint3(0, 1, 2);
        prims[0].tint = float4(1.0, 0.0, 0.0, 1.0);
        prims[0].pid = 7u;
    }
}
"#;
    let ms_rev = compile_validate_opt(ms_rev_src, "MS_Rev", "ms_6_5", "entry410_ms_rev");
    let (rev_out, rev_collision) = io_location_details(&ms_rev, SC_OUTPUT);
    assert!(
        !rev_collision,
        "Reversed-order MeshEXT outputs must have zero Location collisions: {rev_out:?}"
    );
    assert_eq!(
        rev_out.get(&1),
        Some(&("arr<f32x3>".to_owned(), false, false))
    );
    assert_eq!(
        rev_out.get(&2),
        Some(&("arr<f32x4>".to_owned(), false, true))
    );
    assert_eq!(rev_out.get(&3), Some(&("arr<u32>".to_owned(), true, true)));

    // PS 6.5 reading custom per-primitive attributes via `perprimitive`, `[PerPrimitive]`,
    // and `nointerpolation` primitive semantic `PRIM0`.
    let ps_src = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint mat_id : TEXCOORD1;
    perprimitive float4 tint : COLOR0;
    [PerPrimitive] float4 attr : TEXCOORD2;
    nointerpolation float4 pcol : PRIM0;
};

float4 PS_Main(PSIn inp) : SV_Target {
    return inp.tint + inp.attr + inp.pcol + float4(inp.uv, float(inp.mat_id), 1.0);
}
"#;
    let ps_words = compile_validate_opt(ps_src, "PS_Main", "ps_6_5", "entry410_ps_perprim");
    assert!(has_cap(&ps_words, CAP_MESH_SHADING_EXT));
    assert!(has_ext(&ps_words, "SPV_EXT_mesh_shader"));
    let (ps_in, ps_collision) = io_location_details(&ps_words, SC_INPUT);
    assert!(!ps_collision, "PS inputs must not collide: {ps_in:?}");
    // loc 1 = uv (non-flat, non-perprim), loc 2 = mat_id (flat, non-perprim)
    // loc 3 = tint (flat, PerPrimitiveEXT), loc 4 = attr (flat, PerPrimitiveEXT), loc 5 = pcol (flat, PerPrimitiveEXT)
    assert_eq!(
        ps_in.get(&1).map(|(_, f, pp)| (*f, *pp)),
        Some((false, false))
    );
    assert_eq!(
        ps_in.get(&2).map(|(_, f, pp)| (*f, *pp)),
        Some((true, false))
    );
    assert_eq!(
        ps_in.get(&3).map(|(_, f, pp)| (*f, *pp)),
        Some((true, true))
    );
    assert_eq!(
        ps_in.get(&4).map(|(_, f, pp)| (*f, *pp)),
        Some((true, true))
    );
    assert_eq!(
        ps_in.get(&5).map(|(_, f, pp)| (*f, *pp)),
        Some((true, true))
    );

    // SM5 isolation: `ps_5_0` with `nointerpolation` + `PRIM0` MUST NOT emit PerPrimitiveEXT!
    let ps5_src = r#"
struct PSIn {
    float4 pos : SV_Position;
    nointerpolation float4 pcol : PRIM0;
};
float4 PS5_Main(PSIn inp) : SV_Target {
    return inp.pcol;
}
"#;
    let ps5_words = compile_validate_opt(ps5_src, "PS5_Main", "ps_5_0", "entry410_ps5_iso");
    assert!(!has_cap(&ps5_words, CAP_MESH_SHADING_EXT));
    assert!(!has_ext(&ps5_words, "SPV_EXT_mesh_shader"));
    let (ps5_in, _) = io_location_details(&ps5_words, SC_INPUT);
    assert_eq!(
        ps5_in.get(&1).map(|(_, f, pp)| (*f, *pp)),
        Some((true, false))
    );

    // Validator check: stripping MeshShadingEXT cap from a PerPrimitiveEXT shader must fail validate_spirv.
    let mut stripped = ps_words.clone();
    let mut i = 5;
    while i < stripped.len() {
        let wc = (stripped[i] >> 16) as usize;
        let op = (stripped[i] & 0xFFFF) as u16;
        if op == OP_CAPABILITY && wc == 2 && stripped[i + 1] == CAP_MESH_SHADING_EXT {
            stripped.drain(i..i + wc);
            break;
        }
        i += wc;
    }
    assert!(
        validate_spirv(&stripped).is_err(),
        "validate_spirv must reject PerPrimitiveEXT without MeshShadingEXT"
    );
}

#[test]
fn entry410_multiview_sv_view_id_all_stages_and_gating() {
    let vs_src = r#"
struct VSOut { float4 pos : SV_Position; uint vid : TEXCOORD0; };
VSOut VS_Main(float4 pos : POSITION, uint vid : SV_ViewID) {
    VSOut o;
    o.pos = pos;
    o.vid = vid;
    return o;
}
"#;
    let vs_no = r#"
float4 VS_No(float4 pos : POSITION) : SV_Position { return pos; }
"#;
    let vs_w = compile_validate_opt(vs_src, "VS_Main", "vs_6_5", "entry410_vs_viewid");
    assert!(has_cap(&vs_w, CAP_MULTI_VIEW));
    assert!(has_builtin_sc(&vs_w, SC_INPUT, BUILTIN_VIEW_INDEX));
    let vs_no_w = compile_validate_opt(vs_no, "VS_No", "vs_6_5", "entry410_vs_noview");
    assert!(!has_cap(&vs_no_w, CAP_MULTI_VIEW));
    assert!(!has_builtin(&vs_no_w, BUILTIN_VIEW_INDEX));

    let hs_src = r#"
struct CP { float4 pos : SV_Position; };
struct PC {
    float edges[3] : SV_TessFactor;
    float inside : SV_InsideTessFactor;
    uint vid : TEXCOORD0;
};
PC PatchConst(InputPatch<CP, 3> patch, uint vid : SV_ViewID) {
    PC o;
    o.edges[0] = 2.0 + float(vid);
    o.edges[1] = 2.0;
    o.edges[2] = 2.0;
    o.inside = 2.0;
    o.vid = vid;
    return o;
}
[domain("tri")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("PatchConst")]
CP HS_Main(InputPatch<CP, 3> patch, uint i : SV_OutputControlPointID, uint vid : SV_ViewID) {
    CP o;
    o.pos = patch[i].pos + float4(float(vid) * 0.1, 0.0, 0.0, 0.0);
    return o;
}
"#;
    let hs_w = compile_validate_opt(hs_src, "HS_Main", "hs_6_5", "entry410_hs_viewid");
    assert!(has_cap(&hs_w, CAP_MULTI_VIEW));
    assert!(has_builtin_sc(&hs_w, SC_INPUT, BUILTIN_VIEW_INDEX));

    let ds_src = r#"
struct CP { float4 pos : SV_Position; };
struct PC { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
struct DSOut { float4 pos : SV_Position; uint vid : TEXCOORD0; };
[domain("tri")]
DSOut DS_Main(PC pc, float3 uvw : SV_DomainLocation, const OutputPatch<CP, 3> patch, uint vid : SV_ViewID) {
    DSOut o;
    o.pos = patch[0].pos * uvw.x + patch[1].pos * uvw.y + patch[2].pos * uvw.z;
    o.vid = vid;
    return o;
}
"#;
    let ds_w = compile_validate_opt(ds_src, "DS_Main", "ds_6_5", "entry410_ds_viewid");
    assert!(has_cap(&ds_w, CAP_MULTI_VIEW));
    assert!(has_builtin_sc(&ds_w, SC_INPUT, BUILTIN_VIEW_INDEX));

    let gs_src = r#"
struct GSIn { float4 pos : SV_Position; };
struct GSOut { float4 pos : SV_Position; uint vid : TEXCOORD0; };
[maxvertexcount(3)]
void GS_Main(triangle GSIn inp[3], uint vid : SV_ViewID, inout TriangleStream<GSOut> st) {
    for (uint i = 0u; i < 3u; i++) {
        GSOut o;
        o.pos = inp[i].pos;
        o.vid = vid;
        st.Append(o);
    }
    st.RestartStrip();
}
"#;
    let gs_w = compile_validate_opt(gs_src, "GS_Main", "gs_6_5", "entry410_gs_viewid");
    assert!(has_cap(&gs_w, CAP_MULTI_VIEW));
    assert!(has_builtin_sc(&gs_w, SC_INPUT, BUILTIN_VIEW_INDEX));

    let ps_src = r#"
float4 PS_Main(float4 pos : SV_Position, uint vid : SV_ViewID) : SV_Target {
    return float4(float(vid), 0.0, 0.0, 1.0);
}
"#;
    let ps_w = compile_validate_opt(ps_src, "PS_Main", "ps_6_5", "entry410_ps_viewid");
    assert!(has_cap(&ps_w, CAP_MULTI_VIEW));
    assert!(has_builtin_sc(&ps_w, SC_INPUT, BUILTIN_VIEW_INDEX));

    let ms_src = r#"
struct V { float4 pos : SV_Position; uint vid : TEXCOORD0; };
[numthreads(3, 1, 1)]
[outputtopology("triangle")]
void MS_Main(uint gtid : SV_GroupThreadID, uint vid : SV_ViewID, out vertices V v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    v[gtid].pos = float4(float(gtid), 0.0, 0.5, 1.0);
    v[gtid].vid = vid;
    if (gtid == 0u) {
        t[0] = uint3(0, 1, 2);
    }
}
"#;
    let ms_w = compile_validate_opt(ms_src, "MS_Main", "ms_6_5", "entry410_ms_viewid");
    assert!(has_cap(&ms_w, CAP_MULTI_VIEW));
    assert!(has_builtin_sc(&ms_w, SC_INPUT, BUILTIN_VIEW_INDEX));

    // Negative validator test: strip OpCapability MultiView and confirm validate_spirv rejects.
    let mut stripped = ms_w.clone();
    let mut i = 5;
    while i < stripped.len() {
        let wc = (stripped[i] >> 16) as usize;
        let op = (stripped[i] & 0xFFFF) as u16;
        if op == OP_CAPABILITY && wc == 2 && stripped[i + 1] == CAP_MULTI_VIEW {
            stripped.drain(i..i + wc);
            break;
        }
        i += wc;
    }
    assert!(
        validate_spirv(&stripped).is_err(),
        "validate_spirv must reject BuiltIn ViewIndex without OpCapability MultiView"
    );
}

#[test]
fn entry410_all_20_wave_intrinsics_parity_ms_as_dxr_cs() {
    let wave_body = r#"
    uint lane = WaveGetLaneIndex();
    uint count = WaveGetLaneCount();
    bool first = WaveIsFirstLane();
    bool cond = (lane & 1u) == 0u;
    bool all_t = WaveActiveAllTrue(cond);
    bool any_t = WaveActiveAnyTrue(cond);
    bool eq_s = WaveActiveAllEqual(lane);
    bool2 eq_v = WaveActiveAllEqual(float2(float(lane), 1.0));
    uint4 bal = WaveActiveBallot(cond);
    uint cnt_b = WaveActiveCountBits(cond);
    uint pcnt_b = WavePrefixCountBits(cond);
    uint s_u = WaveActiveSum(lane);
    float s_f = WaveActiveSum(float(lane));
    uint p_u = WaveActiveProduct(lane + 1u);
    float p_f = WaveActiveProduct(float(lane + 1u));
    int mn_i = WaveActiveMin(int(lane) - 2);
    uint mn_u = WaveActiveMin(lane);
    float mn_f = WaveActiveMin(float(lane));
    int mx_i = WaveActiveMax(int(lane) - 2);
    uint mx_u = WaveActiveMax(lane);
    float mx_f = WaveActiveMax(float(lane));
    uint b_and = WaveActiveBitAnd(lane);
    uint b_or = WaveActiveBitOr(lane);
    uint b_xor = WaveActiveBitXor(lane);
    uint ps_u = WavePrefixSum(lane);
    float ps_f = WavePrefixSum(float(lane));
    uint pp_u = WavePrefixProduct(lane + 1u);
    float pp_f = WavePrefixProduct(float(lane + 1u));
    uint r_first = WaveReadLaneFirst(lane);
    uint r_at = WaveReadLaneAt(lane, 0u);
    uint total = lane + count + (first ? 1u : 0u) + (all_t ? 2u : 0u) + (any_t ? 4u : 0u)
        + (eq_s ? 8u : 0u) + (eq_v.x ? 16u : 0u) + bal.x + cnt_b + pcnt_b
        + s_u + uint(s_f) + p_u + uint(p_f)
        + uint(mn_i) + mn_u + uint(mn_f) + uint(mx_i) + mx_u + uint(mx_f)
        + b_and + b_or + b_xor + ps_u + uint(ps_f) + pp_u + uint(pp_f)
        + r_first + r_at;
"#;

    let expected_ops = [
        OP_GROUP_NON_UNIFORM_ELECT,
        OP_GROUP_NON_UNIFORM_ALL,
        OP_GROUP_NON_UNIFORM_ANY,
        OP_GROUP_NON_UNIFORM_ALL_EQUAL,
        OP_GROUP_NON_UNIFORM_BALLOT,
        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
        OP_GROUP_NON_UNIFORM_I_ADD,
        OP_GROUP_NON_UNIFORM_F_ADD,
        OP_GROUP_NON_UNIFORM_I_MUL,
        OP_GROUP_NON_UNIFORM_F_MUL,
        OP_GROUP_NON_UNIFORM_S_MIN,
        OP_GROUP_NON_UNIFORM_U_MIN,
        OP_GROUP_NON_UNIFORM_F_MIN,
        OP_GROUP_NON_UNIFORM_S_MAX,
        OP_GROUP_NON_UNIFORM_U_MAX,
        OP_GROUP_NON_UNIFORM_F_MAX,
        OP_GROUP_NON_UNIFORM_BITWISE_AND,
        OP_GROUP_NON_UNIFORM_BITWISE_OR,
        OP_GROUP_NON_UNIFORM_BITWISE_XOR,
        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
        OP_GROUP_NON_UNIFORM_SHUFFLE,
    ];

    let check_all = |words: &[u32], tag: &str| {
        for &cap in &[
            CAP_GROUP_NON_UNIFORM,
            CAP_GROUP_NON_UNIFORM_VOTE,
            CAP_GROUP_NON_UNIFORM_ARITHMETIC,
            CAP_GROUP_NON_UNIFORM_BALLOT,
            CAP_GROUP_NON_UNIFORM_SHUFFLE,
        ] {
            assert!(has_cap(words, cap), "{tag}: missing capability {cap}");
        }
        assert!(
            has_builtin(words, BUILTIN_SUBGROUP_SIZE),
            "{tag}: missing SubgroupSize"
        );
        assert!(
            has_builtin(words, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID),
            "{tag}: missing SubgroupLocalInvocationId"
        );
        for &op in &expected_ops {
            assert!(has_op(words, op), "{tag}: missing opcode {op}");
        }
    };

    // Mesh shader
    let ms_src = format!(
        r#"
struct V {{ float4 pos : SV_Position; uint acc : TEXCOORD0; }};
[numthreads(32, 1, 1)]
[outputtopology("triangle")]
void MS_Wave(uint gtid : SV_GroupThreadID, out vertices V v[3], out indices uint3 t[1]) {{
{wave_body}
    SetMeshOutputCounts(3, 1);
    if (gtid < 3u) {{
        v[gtid].pos = float4(float(gtid), 0.0, 0.5, 1.0);
        v[gtid].acc = total;
    }}
    if (gtid == 0u) {{
        t[0] = uint3(0, 1, 2);
    }}
}}
"#
    );
    let ms_w = compile_validate_opt(&ms_src, "MS_Wave", "ms_6_5", "entry410_ms_wave");
    check_all(&ms_w, "ms_6_5");

    // Amplification shader
    let as_src = format!(
        r#"
struct Payload {{ uint val; }};
groupshared Payload s_p;
[numthreads(32, 1, 1)]
void AS_Wave(uint gtid : SV_GroupThreadID) {{
{wave_body}
    if (gtid == 0u) {{
        s_p.val = total;
    }}
    GroupMemoryBarrierWithGroupSync();
    DispatchMesh(1u, 1u, 1u, s_p);
}}
"#
    );
    let as_w = compile_validate_opt(&as_src, "AS_Wave", "as_6_5", "entry410_as_wave");
    check_all(&as_w, "as_6_5");

    // DXR RayGen shader
    let rgs_src = format!(
        r#"
RWStructuredBuffer<uint> OutBuf : register(u0);
[shader("raygeneration")]
void RG_Wave() {{
{wave_body}
    OutBuf[DispatchRaysIndex().x] = total;
}}
"#
    );
    let rgs_w = compile_validate_opt(&rgs_src, "RG_Wave", "lib_6_5", "entry410_dxr_wave");
    check_all(&rgs_w, "lib_6_5:raygen");

    // Compute shader (sm5_spirv path)
    let cs_src = format!(
        r#"
RWStructuredBuffer<uint> OutBuf : register(u0);
[numthreads(32, 1, 1)]
void CS_Wave(uint3 dtid : SV_DispatchThreadID) {{
{wave_body}
    OutBuf[dtid.x] = total;
}}
"#
    );
    let cs_w = compile_validate_opt(&cs_src, "CS_Wave", "cs_6_5", "entry410_cs_wave");
    check_all(&cs_w, "cs_6_5");

    // Strict per-capability gating checks on DX12U direct path (ms_6_5)
    let gating_cases = [
        (
            "lane_only",
            "uint total = WaveGetLaneIndex();",
            vec![CAP_GROUP_NON_UNIFORM],
            vec![
                CAP_GROUP_NON_UNIFORM_VOTE,
                CAP_GROUP_NON_UNIFORM_ARITHMETIC,
                CAP_GROUP_NON_UNIFORM_BALLOT,
                CAP_GROUP_NON_UNIFORM_SHUFFLE,
            ],
        ),
        (
            "all_equal_only",
            "uint total = WaveActiveAllEqual(gtid) ? 1u : 0u;",
            vec![CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_VOTE],
            vec![
                CAP_GROUP_NON_UNIFORM_ARITHMETIC,
                CAP_GROUP_NON_UNIFORM_BALLOT,
                CAP_GROUP_NON_UNIFORM_SHUFFLE,
            ],
        ),
        (
            "count_bits_only",
            "uint total = WaveActiveCountBits(gtid == 0u);",
            vec![CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_BALLOT],
            vec![
                CAP_GROUP_NON_UNIFORM_VOTE,
                CAP_GROUP_NON_UNIFORM_ARITHMETIC,
                CAP_GROUP_NON_UNIFORM_SHUFFLE,
            ],
        ),
        (
            "prefix_prod_only",
            "uint total = WavePrefixProduct(gtid + 1u);",
            vec![CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_ARITHMETIC],
            vec![
                CAP_GROUP_NON_UNIFORM_VOTE,
                CAP_GROUP_NON_UNIFORM_BALLOT,
                CAP_GROUP_NON_UNIFORM_SHUFFLE,
            ],
        ),
        (
            "shuffle_only",
            "uint total = WaveReadLaneAt(gtid, 0u);",
            vec![CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_SHUFFLE],
            vec![
                CAP_GROUP_NON_UNIFORM_VOTE,
                CAP_GROUP_NON_UNIFORM_ARITHMETIC,
                CAP_GROUP_NON_UNIFORM_BALLOT,
            ],
        ),
    ];
    for (name, stmt, must_have, must_not) in gating_cases {
        let src = format!(
            r#"
struct V {{ float4 pos : SV_Position; uint acc : TEXCOORD0; }};
[numthreads(32, 1, 1)]
[outputtopology("triangle")]
void MS_Gate(uint gtid : SV_GroupThreadID, out vertices V v[3], out indices uint3 t[1]) {{
    {stmt}
    SetMeshOutputCounts(3, 1);
    if (gtid < 3u) {{
        v[gtid].pos = float4(0.0, 0.0, 0.5, 1.0);
        v[gtid].acc = total;
    }}
    if (gtid == 0u) {{ t[0] = uint3(0, 1, 2); }}
}}
"#
        );
        let w = compile_validate_opt(&src, "MS_Gate", "ms_6_5", name);
        for c in must_have {
            assert!(has_cap(&w, c), "{name}: missing required cap {c}");
        }
        for c in must_not {
            assert!(!has_cap(&w, c), "{name}: unexpected extra cap {c}");
        }
    }
}

#[test]
fn entry410_fuzz_2640_perprim_wave_multiview() {
    const TOTAL_CASES: usize = 2640;
    let mut rng = Rng(0x0410_DEAD_BEEF_CAFE);

    let wave_snippets: &[(&str, u8)] = &[
        // bit 0: core, bit 1: vote, bit 2: arith, bit 3: ballot, bit 4: shuffle
        ("acc += WaveGetLaneIndex();", 0x01),
        ("acc += WaveGetLaneCount();", 0x01),
        ("acc += WaveIsFirstLane() ? 1u : 0u;", 0x01),
        ("acc += WaveActiveAllTrue(x > 0u) ? 1u : 0u;", 0x03),
        ("acc += WaveActiveAnyTrue(x > 0u) ? 1u : 0u;", 0x03),
        ("acc += WaveActiveAllEqual(x) ? 1u : 0u;", 0x03),
        ("acc += WaveActiveBallot(x > 0u).x;", 0x09),
        ("acc += WaveActiveCountBits(x > 0u);", 0x09),
        ("acc += WavePrefixCountBits(x > 0u);", 0x09),
        ("acc += WaveActiveSum(x);", 0x05),
        ("acc += uint(WaveActiveSum(float(x)));", 0x05),
        ("acc += WaveActiveProduct(x + 1u);", 0x05),
        ("acc += uint(WaveActiveProduct(float(x + 1u)));", 0x05),
        ("acc += WaveActiveMin(x);", 0x05),
        ("acc += uint(WaveActiveMin(int(x) - 3));", 0x05),
        ("acc += uint(WaveActiveMin(float(x)));", 0x05),
        ("acc += WaveActiveMax(x);", 0x05),
        ("acc += uint(WaveActiveMax(int(x) - 3));", 0x05),
        ("acc += uint(WaveActiveMax(float(x)));", 0x05),
        ("acc += WaveActiveBitAnd(x);", 0x05),
        ("acc += WaveActiveBitOr(x);", 0x05),
        ("acc += WaveActiveBitXor(x);", 0x05),
        ("acc += WavePrefixSum(x);", 0x05),
        ("acc += uint(WavePrefixSum(float(x)));", 0x05),
        ("acc += WavePrefixProduct(x + 1u);", 0x05),
        ("acc += uint(WavePrefixProduct(float(x + 1u)));", 0x05),
        ("acc += WaveReadLaneFirst(x);", 0x09),
        ("acc += WaveReadLaneAt(x, 0u);", 0x11),
    ];

    let dxr_stages = [
        (
            "raygeneration",
            "RWStructuredBuffer<uint> Out : register(u0);",
            "Out[0] = acc;",
        ),
        ("miss", "struct P { uint v; };", "payload.v = acc;"),
        (
            "closesthit",
            "struct P { uint v; }; struct A { float2 b; };",
            "payload.v = acc;",
        ),
        (
            "anyhit",
            "struct P { uint v; }; struct A { float2 b; };",
            "payload.v = acc;",
        ),
        ("callable", "struct C { uint v; };", "payload.v = acc;"),
    ];

    let prim_types = ["float4", "float2", "uint", "int"];

    for case_idx in 0..TOTAL_CASES {
        let mode = case_idx % 8;
        let use_view_id = rng.coin();
        let n_waves = 1 + rng.range(4);
        let mut wave_code = String::new();
        let mut cap_mask = 0u8;
        for _ in 0..n_waves {
            let &(snippet, mask) = rng.pick(wave_snippets);
            wave_code.push_str(snippet);
            wave_code.push('\n');
            cap_mask |= mask;
        }

        let label = format!("entry410_fuzz_{case_idx}_m{mode}");
        let words = match mode {
            0 => {
                // ms_6_5 with random VertOut/PrimOut order, custom PerPrimitiveEXT fields, optional SV_ViewID, and wave ops
                let p_ty = *rng.pick(&prim_types);
                let rev = rng.coin();
                let view_param = if use_view_id {
                    ", uint vid : SV_ViewID"
                } else {
                    ""
                };
                let view_use = if use_view_id { "x += vid;" } else { "" };
                let prim_val = match p_ty {
                    "float4" => "float4(float(acc), 1.0, 0.0, 1.0)",
                    "float2" => "float2(float(acc), 1.0)",
                    "int" => "int(acc)",
                    _ => "acc",
                };
                let params = if rev {
                    format!(
                        "out primitives POut prims[1], uint gtid : SV_GroupThreadID{view_param}, out indices uint3 tris[1], out vertices VOut verts[3]"
                    )
                } else {
                    format!(
                        "uint gtid : SV_GroupThreadID{view_param}, out vertices VOut verts[3], out indices uint3 tris[1], out primitives POut prims[1]"
                    )
                };
                let src = format!(
                    r#"
struct VOut {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; uint id : TEXCOORD1; }};
struct POut {{ bool cull : SV_CullPrimitive; {p_ty} pdata : COLOR0; }};
[numthreads(3, 1, 1)]
[outputtopology("triangle")]
void Main({params}) {{
    uint x = gtid;
    uint acc = 0u;
    {view_use}
    {wave_code}
    SetMeshOutputCounts(3, 1);
    verts[gtid].pos = float4(float(gtid), 0.0, 0.5, 1.0);
    verts[gtid].uv = float2(0.0, 0.0);
    verts[gtid].id = acc;
    if (gtid == 0u) {{
        tris[0] = uint3(0, 1, 2);
        prims[0].cull = false;
        prims[0].pdata = {prim_val};
    }}
}}
"#
                );
                let w = compile_validate_opt(&src, "Main", "ms_6_5", &label);
                let (out_map, collision) = io_location_details(&w, SC_OUTPUT);
                assert!(
                    !collision,
                    "{label}: MeshEXT output Location collision: {out_map:?}"
                );
                assert!(
                    out_map.get(&3).is_some_and(|(_, _, pp)| *pp),
                    "{label}: PrimOut pdata must be at loc 3 with PerPrimitiveEXT: {out_map:?}"
                );
                w
            }
            1 => {
                // ps_6_5 with PerPrimitiveEXT + optional SV_ViewID + wave ops
                let use_attr = rng.coin();
                let view_param = if use_view_id {
                    ", uint vid : SV_ViewID"
                } else {
                    ""
                };
                let view_use = if use_view_id { "x += vid;" } else { "" };
                let pp_decl = if use_attr {
                    "[PerPrimitive] float4 pcol : COLOR0;"
                } else {
                    "perprimitive float4 pcol : COLOR0;"
                };
                let src = format!(
                    r#"
struct PSIn {{
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    {pp_decl}
}};
float4 Main(PSIn inp{view_param}) : SV_Target {{
    uint x = uint(inp.pos.x);
    uint acc = 0u;
    {view_use}
    {wave_code}
    return inp.pcol + float4(inp.uv, float(acc), 1.0);
}}
"#
                );
                let w = compile_validate_opt(&src, "Main", "ps_6_5", &label);
                assert!(
                    has_cap(&w, CAP_MESH_SHADING_EXT),
                    "{label}: missing MeshShadingEXT"
                );
                w
            }
            2 => {
                // as_6_5 with wave ops (no MultiView since TaskEXT is excluded)
                let src = format!(
                    r#"
struct Payload {{ uint val; }};
groupshared Payload s_p;
[numthreads(32, 1, 1)]
void Main(uint gtid : SV_GroupThreadID) {{
    uint x = gtid;
    uint acc = 0u;
    {wave_code}
    if (gtid == 0u) {{ s_p.val = acc; }}
    GroupMemoryBarrierWithGroupSync();
    DispatchMesh(1u, 1u, 1u, s_p);
}}
"#
                );
                compile_validate_opt(&src, "Main", "as_6_5", &label)
            }
            3 => {
                // lib_6_5 DXR with wave ops
                let &(stage, decls, store) = rng.pick(&dxr_stages);
                let param = match stage {
                    "raygeneration" => "",
                    "miss" => "inout P payload",
                    "closesthit" | "anyhit" => "inout P payload, in A attribs",
                    _ => "inout C payload",
                };
                let src = format!(
                    r#"
{decls}
[shader("{stage}")]
void Main({param}) {{
    uint x = 1u;
    uint acc = 0u;
    {wave_code}
    {store}
}}
"#
                );
                compile_validate_opt(&src, "Main", "lib_6_5", &label)
            }
            4 => {
                // vs_6_5 with optional SV_ViewID + wave ops
                let view_param = if use_view_id {
                    ", uint vid : SV_ViewID"
                } else {
                    ""
                };
                let view_use = if use_view_id { "x += vid;" } else { "" };
                let src = format!(
                    r#"
struct VOut {{ float4 pos : SV_Position; uint acc : TEXCOORD0; }};
VOut Main(float4 pos : POSITION{view_param}) {{
    uint x = 2u;
    uint acc = 0u;
    {view_use}
    {wave_code}
    VOut o;
    o.pos = pos;
    o.acc = acc;
    return o;
}}
"#
                );
                compile_validate_opt(&src, "Main", "vs_6_5", &label)
            }
            5 => {
                // hs_6_5 with optional SV_ViewID + wave ops
                let view_param = if use_view_id {
                    ", uint vid : SV_ViewID"
                } else {
                    ""
                };
                let view_use = if use_view_id { "x += vid;" } else { "" };
                let src = format!(
                    r#"
struct CP {{ float4 pos : SV_Position; }};
struct PC {{ float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; }};
PC PCF(InputPatch<CP, 3> p) {{
    PC o; o.edges[0] = 2.0; o.edges[1] = 2.0; o.edges[2] = 2.0; o.inside = 2.0; return o;
}}
[domain("tri")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("PCF")]
CP Main(InputPatch<CP, 3> p, uint i : SV_OutputControlPointID{view_param}) {{
    uint x = i;
    uint acc = 0u;
    {view_use}
    {wave_code}
    CP o;
    o.pos = p[i].pos + float4(float(acc) * 0.001, 0.0, 0.0, 0.0);
    return o;
}}
"#
                );
                compile_validate_opt(&src, "Main", "hs_6_5", &label)
            }
            6 => {
                // ds_6_5 with optional SV_ViewID + wave ops
                let view_param = if use_view_id {
                    ", uint vid : SV_ViewID"
                } else {
                    ""
                };
                let view_use = if use_view_id { "x += vid;" } else { "" };
                let src = format!(
                    r#"
struct CP {{ float4 pos : SV_Position; }};
struct PC {{ float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; }};
struct DSOut {{ float4 pos : SV_Position; uint acc : TEXCOORD0; }};
[domain("tri")]
DSOut Main(PC pc, float3 uvw : SV_DomainLocation, const OutputPatch<CP, 3> p{view_param}) {{
    uint x = 3u;
    uint acc = 0u;
    {view_use}
    {wave_code}
    DSOut o;
    o.pos = p[0].pos * uvw.x + p[1].pos * uvw.y + p[2].pos * uvw.z;
    o.acc = acc;
    return o;
}}
"#
                );
                compile_validate_opt(&src, "Main", "ds_6_5", &label)
            }
            _ => {
                // gs_6_5 with optional SV_ViewID + wave ops
                let view_param = if use_view_id {
                    ", uint vid : SV_ViewID"
                } else {
                    ""
                };
                let view_use = if use_view_id { "x += vid;" } else { "" };
                let src = format!(
                    r#"
struct GIn {{ float4 pos : SV_Position; }};
struct GOut {{ float4 pos : SV_Position; uint acc : TEXCOORD0; }};
[maxvertexcount(3)]
void Main(triangle GIn inp[3]{view_param}, inout TriangleStream<GOut> st) {{
    uint x = 4u;
    uint acc = 0u;
    {view_use}
    {wave_code}
    for (uint i = 0u; i < 3u; i++) {{
        GOut o;
        o.pos = inp[i].pos;
        o.acc = acc;
        st.Append(o);
    }}
    st.RestartStrip();
}}
"#
                );
                compile_validate_opt(&src, "Main", "gs_6_5", &label)
            }
        };

        // Check strict MultiView gating for stages that support SV_ViewID
        if matches!(mode, 0 | 1 | 4 | 5 | 6 | 7) {
            assert_eq!(
                has_cap(&words, CAP_MULTI_VIEW),
                use_view_id,
                "{label}: MultiView capability mismatch (expected {use_view_id})"
            );
            assert_eq!(
                has_builtin(&words, BUILTIN_VIEW_INDEX),
                use_view_id,
                "{label}: ViewIndex builtin mismatch (expected {use_view_id})"
            );
        }

        // Check exact GroupNonUniform* capability gating
        assert_eq!(
            has_cap(&words, CAP_GROUP_NON_UNIFORM),
            (cap_mask & 0x01) != 0,
            "{label}: GroupNonUniform"
        );
        assert_eq!(
            has_cap(&words, CAP_GROUP_NON_UNIFORM_VOTE),
            (cap_mask & 0x02) != 0,
            "{label}: GroupNonUniformVote"
        );
        assert_eq!(
            has_cap(&words, CAP_GROUP_NON_UNIFORM_ARITHMETIC),
            (cap_mask & 0x04) != 0,
            "{label}: GroupNonUniformArithmetic"
        );
        assert_eq!(
            has_cap(&words, CAP_GROUP_NON_UNIFORM_BALLOT),
            (cap_mask & 0x08) != 0,
            "{label}: GroupNonUniformBallot"
        );
        assert_eq!(
            has_cap(&words, CAP_GROUP_NON_UNIFORM_SHUFFLE),
            (cap_mask & 0x10) != 0,
            "{label}: GroupNonUniformShuffle"
        );
    }
}
