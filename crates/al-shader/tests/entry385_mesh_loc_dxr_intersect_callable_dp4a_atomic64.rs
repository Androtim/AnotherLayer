use std::collections::BTreeSet;

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_EXTENSION: u16 = 10;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_EXECUTE_CALLABLE_KHR: u16 = 4446;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;

// Capabilities
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_DOT_PRODUCT_KHR: u32 = 6019;

// Execution Models
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;

// Storage Classes
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_CALLABLE_DATA_KHR: u32 = 5328;
const SC_INCOMING_CALLABLE_DATA_KHR: u32 = 5329;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;

// Decorations
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;

// BuiltIns
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_INSTANCE_ID: u32 = 6;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_WORLD_RAY_ORIGIN_KHR: u32 = 5321;
const BUILTIN_WORLD_RAY_DIRECTION_KHR: u32 = 5322;
const BUILTIN_OBJECT_RAY_ORIGIN_KHR: u32 = 5323;
const BUILTIN_OBJECT_RAY_DIRECTION_KHR: u32 = 5324;
const BUILTIN_RAY_TMIN_KHR: u32 = 5325;
const BUILTIN_RAY_TMAX_KHR: u32 = 5326;
const BUILTIN_INSTANCE_CUSTOM_INDEX_KHR: u32 = 5327;
const BUILTIN_OBJECT_TO_WORLD_KHR: u32 = 5330;
const BUILTIN_WORLD_TO_OBJECT_KHR: u32 = 5331;
const BUILTIN_FRAG_COORD: u32 = 15;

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

fn has_exec_model(words: &[u32], em: u32) -> bool {
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == OP_ENTRY_POINT && ops.first() == Some(&em))
}

fn has_storage_class_var(words: &[u32], sc: u32) -> bool {
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == OP_VARIABLE && ops.len() >= 3 && ops[2] == sc)
}

fn io_locations(words: &[u32], sc: u32) -> Vec<u32> {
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
    let mut locs: Vec<u32> = insts
        .iter()
        .filter_map(|&(op, ops)| {
            if op == OP_DECORATE
                && ops.len() >= 3
                && ops[1] == DEC_LOCATION
                && vars.contains(&ops[0])
            {
                Some(ops[2])
            } else {
                None
            }
        })
        .collect();
    locs.sort_unstable();
    locs
}

fn compile_and_check_opt(source: &str, entry: &str, target: &str, label: &str) -> Vec<u32> {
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
        .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) spv_opt 1 failed: {e:?}"));
    validate_spirv(&opt1).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) post-opt validate_spirv failed: {e:?}")
    });

    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) spv_opt 2 failed: {e:?}"));
    assert_eq!(
        opt1, opt2,
        "{label} ({target}:{entry}) spv_opt is not idempotent"
    );
    compiled.spirv.words
}

// Deterministic SplitMix64 PRNG
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

// ============================================================================
// 1. Mesh Shader -> SM5 Pixel Shader Location Alignment
// ============================================================================

#[test]
fn entry385_mesh_ps_location_alignment_both_orderings() {
    let cases = [
        (
            "pos_then_color",
            "struct V { float4 pos : SV_Position; float4 col : COLOR0; };",
            "struct I { float4 pos : SV_Position; float4 col : COLOR0; };",
            "v.pos = float4(0,0,0,1); v.col = float4(1,0,0,1);",
            "return i.col;",
            vec![1u32],
        ),
        (
            "color_then_pos",
            "struct V { float4 col : COLOR0; float4 pos : SV_Position; };",
            "struct I { float4 col : COLOR0; float4 pos : SV_Position; };",
            "v.col = float4(0,1,0,1); v.pos = float4(0,0,0,1);",
            "return i.col;",
            vec![0u32],
        ),
        (
            "pos_uv_color",
            "struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; float4 col : COLOR0; };",
            "struct I { float4 pos : SV_Position; float2 uv : TEXCOORD0; float4 col : COLOR0; };",
            "v.pos = float4(0,0,0,1); v.uv = float2(0.5, 0.5); v.col = float4(1,1,0,1);",
            "return i.col + float4(i.uv, 0, 0);",
            vec![1u32, 2u32],
        ),
        (
            "uv_pos_color",
            "struct V { float2 uv : TEXCOORD0; float4 pos : SV_Position; float4 col : COLOR0; };",
            "struct I { float2 uv : TEXCOORD0; float4 pos : SV_Position; float4 col : COLOR0; };",
            "v.uv = float2(0.5, 0.5); v.pos = float4(0,0,0,1); v.col = float4(0,1,1,1);",
            "return i.col + float4(i.uv, 0, 0);",
            vec![0u32, 2u32],
        ),
    ];

    for (name, v_struct, i_struct, assign, ps_ret, expected_locs) in cases {
        let ms_src = format!(
            r#"
            {v_struct}
            [outputtopology("triangle")]
            [numthreads(1, 1, 1)]
            void MS_Main(out vertices V verts[3], out indices uint3 tris[1]) {{
                SetMeshOutputCounts(3u, 1u);
                V v;
                {assign}
                verts[0] = v;
                verts[1] = v;
                verts[2] = v;
                tris[0] = uint3(0u, 1u, 2u);
            }}
            "#
        );
        let ps_src = format!(
            r#"
            {i_struct}
            float4 PS_Main(I i) : SV_Target0 {{
                {ps_ret}
            }}
            "#
        );
        let ms_words = compile_and_check_opt(&ms_src, "MS_Main", "ms_6_5", name);
        let ps_words = compile_and_check_opt(&ps_src, "PS_Main", "ps_5_0", name);

        assert!(
            has_builtin(&ms_words, BUILTIN_POSITION),
            "{name}: MS missing BuiltIn Position"
        );
        assert!(
            has_builtin(&ps_words, BUILTIN_FRAG_COORD),
            "{name}: PS missing BuiltIn FragCoord"
        );

        let ms_locs = io_locations(&ms_words, SC_OUTPUT);
        let ps_locs = io_locations(&ps_words, SC_INPUT);
        assert_eq!(
            ms_locs, expected_locs,
            "{name}: MS output locations mismatch"
        );
        assert_eq!(
            ps_locs, expected_locs,
            "{name}: PS input locations mismatch"
        );
        assert_eq!(
            ms_locs, ps_locs,
            "{name}: MS output and PS input locations must match"
        );
    }
}

// ============================================================================
// 2. DXR 1.0/1.1 [shader("intersection")] and [shader("callable")]
// ============================================================================

#[test]
fn entry385_dxr_intersection_builtins_and_report_hit() {
    let src = r#"
        struct SphereAttr {
            float3 normal;
            float u;
        };

        [shader("intersection")]
        void IntersectSphere() {
            float tMin = RayTMin();
            float tCur = RayTCurrent();
            float3 oro = ObjectRayOrigin();
            float3 ord = ObjectRayDirection();
            float3 wro = WorldRayOrigin();
            float3 wrd = WorldRayDirection();
            uint prim = PrimitiveIndex();
            uint instId = InstanceID();
            uint instIdx = InstanceIndex();
            float3x4 o2w = ObjectToWorld3x4();
            float3x4 w2o = WorldToObject3x4();

            float3 hitPos = oro + ord * ((tMin + tCur) * 0.5f);
            float3 worldCheck = mul(o2w, float4(hitPos, 1.0f)) + mul(w2o, float4(wro + wrd, 1.0f));
            float tHit = tMin + 0.25f;
            if (tHit < tCur && length(worldCheck) > 0.0f) {
                SphereAttr attr;
                attr.normal = normalize(hitPos + float3((float)prim, (float)instId, (float)instIdx));
                attr.u = 0.5f;
                bool accepted = ReportHit(tHit, 1u, attr);
                if (accepted) {
                    ReportHit(tHit + 0.01f, 2u, attr);
                }
            }
        }
    "#;
    let words = compile_and_check_opt(src, "IntersectSphere", "lib_6_5", "intersect.hlsl");
    assert!(has_cap(&words, CAP_RAY_TRACING_KHR));
    assert!(has_ext(&words, "SPV_KHR_ray_tracing"));
    assert!(has_exec_model(&words, EXEC_MODEL_INTERSECTION_KHR));
    assert!(has_op(&words, OP_REPORT_INTERSECTION_KHR));
    assert!(has_storage_class_var(&words, SC_HIT_ATTRIBUTE_KHR));
    for bi in [
        BUILTIN_RAY_TMIN_KHR,
        BUILTIN_RAY_TMAX_KHR,
        BUILTIN_OBJECT_RAY_ORIGIN_KHR,
        BUILTIN_OBJECT_RAY_DIRECTION_KHR,
        BUILTIN_WORLD_RAY_ORIGIN_KHR,
        BUILTIN_WORLD_RAY_DIRECTION_KHR,
        BUILTIN_PRIMITIVE_ID,
        BUILTIN_INSTANCE_CUSTOM_INDEX_KHR,
        BUILTIN_INSTANCE_ID,
        BUILTIN_OBJECT_TO_WORLD_KHR,
        BUILTIN_WORLD_TO_OBJECT_KHR,
    ] {
        assert!(has_builtin(&words, bi), "missing intersection builtin {bi}");
    }
    // Exactly one HitAttributeKHR variable per entry point per Vulkan spec.
    let hit_attr_count = iter_spv(&words)
        .iter()
        .filter(|&&(op, ops)| op == OP_VARIABLE && ops.len() >= 3 && ops[2] == SC_HIT_ATTRIBUTE_KHR)
        .count();
    assert_eq!(
        hit_attr_count, 1,
        "expected exactly 1 HitAttributeKHR variable"
    );
}

#[test]
fn entry385_dxr_callable_and_call_shader_forwarding() {
    let callable_src = r#"
        struct CallData {
            float4 color;
            uint step;
        };

        [shader("callable")]
        void CallableMain(inout CallData data) {
            data.color = data.color * 2.0f;
            if (data.step == 0u) {
                data.step = 1u;
                CallShader(1u, data);
            }
        }
    "#;
    let cw = compile_and_check_opt(callable_src, "CallableMain", "lib_6_5", "callable.hlsl");
    assert!(has_cap(&cw, CAP_RAY_TRACING_KHR));
    assert!(has_ext(&cw, "SPV_KHR_ray_tracing"));
    assert!(has_exec_model(&cw, EXEC_MODEL_CALLABLE_KHR));
    assert!(has_op(&cw, OP_EXECUTE_CALLABLE_KHR));
    assert!(has_storage_class_var(&cw, SC_INCOMING_CALLABLE_DATA_KHR));
    assert!(has_storage_class_var(&cw, SC_CALLABLE_DATA_KHR));

    let rg_src = r#"
        struct CallData {
            float4 color;
            uint step;
        };
        RWTexture2D<float4> g_out : register(u0);

        [shader("raygeneration")]
        void RayGenCall() {
            uint2 idx = DispatchRaysIndex().xy;
            CallData d;
            d.color = float4(0.25f, 0.5f, 0.75f, 1.0f);
            d.step = 0u;
            CallShader(0u, d);
            g_out[idx] = d.color;
        }
    "#;
    let rw = compile_and_check_opt(rg_src, "RayGenCall", "lib_6_5", "raygen_call.hlsl");
    assert!(has_exec_model(&rw, EXEC_MODEL_RAY_GENERATION_KHR));
    assert!(has_op(&rw, OP_EXECUTE_CALLABLE_KHR));
    assert!(has_storage_class_var(&rw, SC_CALLABLE_DATA_KHR));
}

#[test]
fn entry385_dxr_stage_diagnostics() {
    let bad_report = r#"
        struct Attr { float2 b; };
        struct RP { float4 c; };
        [shader("closesthit")]
        void CH(inout RP p, in Attr a) {
            ReportHit(1.0f, 0u, a);
        }
    "#;
    let err = compile_hlsl_to_spirv(
        bad_report,
        &HlslCompileOptions {
            source_name: "bad_report.hlsl",
            entry_point: "CH",
            target: "lib_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("ReportHit outside intersection must fail");
    assert!(err.message.contains("ReportHit"), "unexpected error: {err}");

    let bad_call = r#"
        struct CD { float4 c; };
        struct Attr { float2 b; };
        struct RP { float4 c; };
        [shader("anyhit")]
        void AH(inout RP p, in Attr a) {
            CD d;
            d.c = float4(0,0,0,1);
            CallShader(0u, d);
        }
    "#;
    let err = compile_hlsl_to_spirv(
        bad_call,
        &HlslCompileOptions {
            source_name: "bad_call.hlsl",
            entry_point: "AH",
            target: "lib_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("CallShader in anyhit must fail");
    assert!(
        err.message.contains("CallShader"),
        "unexpected error: {err}"
    );
}

// ============================================================================
// 3. SM 6.6/6.7 64-bit Atomics, DP4a Packed Dot Products, Quad Parity
// ============================================================================

#[test]
fn entry385_sm66_int64_atomics_all_ops_and_capability_gating() {
    // 32-bit atomic shader MUST NOT emit Int64 / Int64Atomics.
    let a32_src = r#"
        RWStructuredBuffer<uint> g_buf : register(u0);
        [numthreads(8, 1, 1)]
        void CS32(uint tid : SV_DispatchThreadID) {
            uint old;
            InterlockedAdd(g_buf[tid], 1u, old);
        }
    "#;
    let w32 = compile_and_check_opt(a32_src, "CS32", "cs_6_6", "a32.hlsl");
    assert!(
        !has_cap(&w32, CAP_INT64),
        "32-bit shader must not emit Int64"
    );
    assert!(
        !has_cap(&w32, CAP_INT64_ATOMICS),
        "32-bit shader must not emit Int64Atomics"
    );

    // All 9 Interlocked*64 ops across RWByteAddressBuffer, RWStructuredBuffer, and groupshared.
    let cs64_src = r#"
        RWByteAddressBuffer g_raw : register(u0);
        RWStructuredBuffer<uint64_t> g_u64 : register(u1);
        RWStructuredBuffer<int64_t> g_i64 : register(u2);
        groupshared uint64_t s_acc;
        groupshared int64_t s_min;

        [numthreads(8, 1, 1)]
        void CS64(uint tid : SV_DispatchThreadID) {
            if (tid == 0u) {
                s_acc = 0;
                s_min = 0;
            }
            GroupMemoryBarrierWithGroupSync();
            uint64_t v = (uint64_t)tid + 0x100000001ULL;
            int64_t sv = (int64_t)tid - 4;
            uint64_t o1;
            int64_t o2;
            g_raw.InterlockedAdd64(0u, v, o1);
            g_raw.InterlockedAnd64(8u, v);
            g_raw.InterlockedOr64(16u, v);
            g_raw.InterlockedXor64(24u, v);
            g_raw.InterlockedMin64(32u, v);
            g_raw.InterlockedMax64(40u, v);
            g_raw.InterlockedExchange64(48u, v, o1);
            g_raw.InterlockedCompareStore64(56u, 0, v);
            g_raw.InterlockedCompareExchange64(64u, 0, v, o1);
            InterlockedAdd64(g_u64[tid], o1, o1);
            InterlockedMin64(g_i64[tid], sv, o2);
            InterlockedMax64(g_i64[tid], sv);
            InterlockedAdd64(s_acc, v);
            InterlockedMin64(s_min, sv);
            GroupMemoryBarrierWithGroupSync();
            g_u64[0] = s_acc;
        }
    "#;
    let w64 = compile_and_check_opt(cs64_src, "CS64", "cs_6_6", "a64_cs.hlsl");
    assert!(has_cap(&w64, CAP_INT64));
    assert!(has_cap(&w64, CAP_INT64_ATOMICS));
    for op in [
        OP_ATOMIC_I_ADD,
        OP_ATOMIC_AND,
        OP_ATOMIC_OR,
        OP_ATOMIC_XOR,
        OP_ATOMIC_U_MIN,
        OP_ATOMIC_U_MAX,
        OP_ATOMIC_S_MIN,
        OP_ATOMIC_S_MAX,
        OP_ATOMIC_EXCHANGE,
        OP_ATOMIC_COMPARE_EXCHANGE,
    ] {
        assert!(has_op(&w64, op), "CS64 missing atomic opcode {op}");
    }

    // DX12U mesh shader path with Interlocked*64 across RWByteAddressBuffer, RWStructuredBuffer, groupshared.
    let ms64_src = r#"
        RWByteAddressBuffer g_raw : register(u0);
        RWStructuredBuffer<uint64_t> g_u64 : register(u1);
        groupshared uint64_t s_count;
        struct V { float4 pos : SV_Position; };

        [outputtopology("triangle")]
        [numthreads(4, 1, 1)]
        void MS64(uint gtid : SV_GroupThreadID, out vertices V verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3u, 1u);
            if (gtid == 0u) { s_count = 0; }
            GroupMemoryBarrierWithGroupSync();
            uint64_t old;
            g_raw.InterlockedAdd64(0u, 0x200000003ULL, old);
            g_raw.InterlockedCompareExchange64(8u, 0, old, old);
            InterlockedMax64(g_u64[0], old);
            InterlockedAdd64(s_count, 1);
            V v;
            v.pos = float4(0, 0, 0, 1);
            verts[0] = v; verts[1] = v; verts[2] = v;
            tris[0] = uint3(0u, 1u, 2u);
        }
    "#;
    let wm64 = compile_and_check_opt(ms64_src, "MS64", "ms_6_6", "a64_ms.hlsl");
    assert!(has_cap(&wm64, CAP_INT64));
    assert!(has_cap(&wm64, CAP_INT64_ATOMICS));
    assert!(has_op(&wm64, OP_ATOMIC_I_ADD));
    assert!(has_op(&wm64, OP_ATOMIC_U_MAX));
    assert!(has_op(&wm64, OP_ATOMIC_COMPARE_EXCHANGE));
}

#[test]
fn entry385_dp4a_portable_lowering_and_quad_parity() {
    let cs_src = r#"
        RWStructuredBuffer<uint> g_out : register(u0);
        [numthreads(8, 1, 1)]
        void CS_DP4A_Quad(uint tid : SV_DispatchThreadID) {
            uint a = 0x01020304u ^ tid;
            uint b = 0xF0FEFD01u;
            uint udot = dot4add_u8packed(a, b, tid);
            int idot = dot4add_i8packed(a, b, (int)tid - 3);
            uint q0 = QuadReadLaneAt(udot, 0u);
            uint qx = QuadReadAcrossX(udot);
            uint qy = QuadReadAcrossY(udot);
            uint qd = QuadReadAcrossDiagonal((uint)idot);
            g_out[tid] = q0 ^ qx ^ qy ^ qd;
        }
    "#;
    let wc = compile_and_check_opt(cs_src, "CS_DP4A_Quad", "cs_6_6", "dp4a_quad_cs.hlsl");
    assert!(
        !has_cap(&wc, CAP_DOT_PRODUCT_KHR),
        "DP4a must stay portable without dot-product cap"
    );
    assert!(has_op(&wc, OP_SHIFT_RIGHT_LOGICAL));
    assert!(has_op(&wc, OP_SHIFT_RIGHT_ARITHMETIC));
    assert!(has_cap(&wc, CAP_GROUP_NON_UNIFORM_QUAD));
    assert!(has_op(&wc, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST));
    assert!(has_op(&wc, OP_GROUP_NON_UNIFORM_QUAD_SWAP));

    let ms_src = r#"
        struct V { float4 pos : SV_Position; float4 col : COLOR0; };
        [outputtopology("triangle")]
        [numthreads(4, 1, 1)]
        void MS_DP4A_Quad(uint gtid : SV_GroupThreadID, out vertices V verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3u, 1u);
            uint u = dot4add_u8packed(0x11223344u, 0x01020304u, gtid);
            int s = dot4add_i8packed(0x807F01FFu, 0x01FF0203u, -5);
            uint q0 = QuadReadLaneAt(u, 1u);
            uint qx = QuadReadAcrossX(u);
            uint qy = QuadReadAcrossY((uint)s);
            uint qd = QuadReadAcrossDiagonal(u);
            V v;
            v.pos = float4(0, 0, 0, 1);
            v.col = float4((float)q0, (float)qx, (float)qy, (float)qd) * 0.001f;
            verts[0] = v; verts[1] = v; verts[2] = v;
            tris[0] = uint3(0u, 1u, 2u);
        }
    "#;
    let wm = compile_and_check_opt(ms_src, "MS_DP4A_Quad", "ms_6_6", "dp4a_quad_ms.hlsl");
    assert!(!has_cap(&wm, CAP_DOT_PRODUCT_KHR));
    assert!(has_op(&wm, OP_SHIFT_RIGHT_LOGICAL));
    assert!(has_op(&wm, OP_SHIFT_RIGHT_ARITHMETIC));
    assert!(has_cap(&wm, CAP_GROUP_NON_UNIFORM_QUAD));
    assert!(has_op(&wm, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST));
    assert!(has_op(&wm, OP_GROUP_NON_UNIFORM_QUAD_SWAP));
}

// ============================================================================
// 4. 2,640 Deterministic Fuzz Cases (Pre-opt, Post-opt, Double-opt Idempotent)
// ============================================================================

#[test]
fn entry385_fuzz_2640_cases() {
    let mut rng = Rng(0xE385_2026_1220_0001);
    let mut total = 0usize;

    // Family 1: 440 Mesh -> PS location alignment permutations
    let extra_attrs = [
        (
            "float2 uv : TEXCOORD0;",
            "v.uv = float2(0.1, 0.2);",
            "i.uv.x",
        ),
        (
            "float3 nrm : NORMAL0;",
            "v.nrm = float3(0, 1, 0);",
            "i.nrm.y",
        ),
        (
            "float4 col : COLOR0;",
            "v.col = float4(1, 0, 0, 1);",
            "i.col.x",
        ),
        (
            "float4 tng : TANGENT0;",
            "v.tng = float4(0, 0, 1, 1);",
            "i.tng.z",
        ),
    ];
    for i in 0..440usize {
        let count = 1 + (rng.next() as usize % 3);
        let pos_slot = rng.next() as usize % (count + 1);
        let mut fields = String::new();
        let mut assigns = String::new();
        let mut sum_expr = String::from("0.0f");
        let mut expected = Vec::new();
        let mut next_loc = 0u32;
        for s in 0..=count {
            if s == pos_slot {
                fields.push_str("float4 pos : SV_Position;\n");
                assigns.push_str("v.pos = float4(0,0,0,1);\n");
                next_loc += 1;
            }
            if s < count {
                let (decl, asn, rd) = extra_attrs[rng.pick(extra_attrs.len())];
                let unique_decl = decl.replace("0;", &format!("{s};"));
                let unique_name = decl.split_whitespace().nth(1).unwrap();
                let u_name = format!("{unique_name}_{s}");
                fields.push_str(&unique_decl.replace(unique_name, &u_name));
                fields.push('\n');
                assigns.push_str(&asn.replace(&format!("v.{unique_name}"), &format!("v.{u_name}")));
                assigns.push('\n');
                sum_expr.push_str(&format!(
                    " + {}",
                    rd.replace(&format!("i.{unique_name}"), &format!("i.{u_name}"))
                ));
                expected.push(next_loc);
                next_loc += 1;
            }
        }
        let ms_src = format!(
            "struct V {{ {fields} }};\n[outputtopology(\"triangle\")]\n[numthreads(1,1,1)]\nvoid MS_F(out vertices V verts[3], out indices uint3 tris[1]) {{ SetMeshOutputCounts(3u, 1u); V v; {assigns} verts[0]=v; verts[1]=v; verts[2]=v; tris[0]=uint3(0u,1u,2u); }}"
        );
        let ps_src = format!(
            "struct I {{ {fields} }};\nfloat4 PS_F(I i) : SV_Target0 {{ float s = {sum_expr}; return float4(s, s, s, 1.0f); }}"
        );
        let ms_w = compile_and_check_opt(&ms_src, "MS_F", "ms_6_5", &format!("fuzz_ms_{i}"));
        let ps_w = compile_and_check_opt(&ps_src, "PS_F", "ps_5_0", &format!("fuzz_ps_{i}"));
        assert_eq!(io_locations(&ms_w, SC_OUTPUT), expected, "fuzz_loc_{i} MS");
        assert_eq!(io_locations(&ps_w, SC_INPUT), expected, "fuzz_loc_{i} PS");
        total += 1;
    }

    // Family 2: 440 DXR intersection shaders
    let bi_exprs = [
        "RayTMin()",
        "RayTCurrent()",
        "length(ObjectRayOrigin())",
        "length(ObjectRayDirection())",
        "length(WorldRayOrigin())",
        "length(WorldRayDirection())",
        "(float)PrimitiveIndex()",
        "(float)InstanceID()",
        "(float)InstanceIndex()",
        "mul(ObjectToWorld3x4(), float4(1,0,0,1)).x",
        "mul(WorldToObject3x4(), float4(0,1,0,1)).y",
    ];
    for i in 0..440usize {
        let e1 = bi_exprs[rng.pick(bi_exprs.len())];
        let e2 = bi_exprs[rng.pick(bi_exprs.len())];
        let kind = (rng.next() & 0x7F) as u32;
        let src = format!(
            r#"
            struct HA {{ float2 uv; float z; }};
            [shader("intersection")]
            void IS_F() {{
                float a = {e1};
                float b = {e2};
                if (a + b > 0.0f) {{
                    HA h;
                    h.uv = float2(a, b);
                    h.z = a - b;
                    ReportHit(abs(a) + 0.01f, {kind}u, h);
                }}
            }}
            "#
        );
        let w = compile_and_check_opt(&src, "IS_F", "lib_6_5", &format!("fuzz_is_{i}"));
        assert!(has_op(&w, OP_REPORT_INTERSECTION_KHR));
        total += 1;
    }

    // Family 3: 440 DXR callable shaders
    for i in 0..440usize {
        let forward = (rng.next() & 1) != 0;
        let idx = (rng.next() % 8) as u32;
        let scale = ((rng.next() % 10) + 1) as f32;
        let fwd_stmt = if forward {
            format!("CallShader({idx}u, d);")
        } else {
            String::new()
        };
        let src = format!(
            r#"
            struct CD {{ float4 val; uint k; }};
            [shader("callable")]
            void CL_F(inout CD d) {{
                d.val = d.val * {scale:.1}f;
                d.k = d.k + {idx}u;
                {fwd_stmt}
            }}
            "#
        );
        let w = compile_and_check_opt(&src, "CL_F", "lib_6_5", &format!("fuzz_cl_{i}"));
        assert!(has_exec_model(&w, EXEC_MODEL_CALLABLE_KHR));
        assert!(has_storage_class_var(&w, SC_INCOMING_CALLABLE_DATA_KHR));
        total += 1;
    }

    // Family 4: 440 SM6.6 64-bit integer atomics (cs_6_6 & ms_6_6)
    let a64_ops = [
        "InterlockedAdd64",
        "InterlockedAnd64",
        "InterlockedOr64",
        "InterlockedXor64",
        "InterlockedMin64",
        "InterlockedMax64",
        "InterlockedExchange64",
        "InterlockedCompareStore64",
        "InterlockedCompareExchange64",
    ];
    for i in 0..440usize {
        let op = a64_ops[rng.pick(a64_ops.len())];
        let use_ms = (rng.next() & 1) != 0;
        let use_raw = (rng.next() & 1) != 0;
        let use_tgsm = !use_raw && (rng.next() & 1) != 0;
        let lit = rng.next();
        let body = if use_raw {
            match op {
                "InterlockedExchange64" => format!("uint64_t o; g_raw.{op}(0u, {lit}ULL, o);"),
                "InterlockedCompareStore64" => format!("g_raw.{op}(0u, 0ULL, {lit}ULL);"),
                "InterlockedCompareExchange64" => {
                    format!("uint64_t o; g_raw.{op}(0u, 0ULL, {lit}ULL, o);")
                }
                _ => format!("g_raw.{op}(0u, {lit}ULL);"),
            }
        } else if use_tgsm {
            match op {
                "InterlockedExchange64" => format!("uint64_t o; {op}(s_g, {lit}ULL, o);"),
                "InterlockedCompareStore64" => format!("{op}(s_g, 0ULL, {lit}ULL);"),
                "InterlockedCompareExchange64" => {
                    format!("uint64_t o; {op}(s_g, 0ULL, {lit}ULL, o);")
                }
                _ => format!("{op}(s_g, {lit}ULL);"),
            }
        } else {
            match op {
                "InterlockedExchange64" => format!("uint64_t o; {op}(g_u64[0], {lit}ULL, o);"),
                "InterlockedCompareStore64" => format!("{op}(g_u64[0], 0ULL, {lit}ULL);"),
                "InterlockedCompareExchange64" => {
                    format!("uint64_t o; {op}(g_u64[0], 0ULL, {lit}ULL, o);")
                }
                _ => format!("{op}(g_u64[0], {lit}ULL);"),
            }
        };
        let (src, entry, target) = if use_ms {
            (
                format!(
                    "RWByteAddressBuffer g_raw : register(u0);\nRWStructuredBuffer<uint64_t> g_u64 : register(u1);\ngroupshared uint64_t s_g;\nstruct V {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(1,1,1)]\nvoid MS_A(out vertices V verts[3], out indices uint3 tris[1]) {{ SetMeshOutputCounts(3u, 1u); s_g = 0; {body} V v; v.pos=float4(0,0,0,1); verts[0]=v; verts[1]=v; verts[2]=v; tris[0]=uint3(0u,1u,2u); }}"
                ),
                "MS_A",
                "ms_6_6",
            )
        } else {
            (
                format!(
                    "RWByteAddressBuffer g_raw : register(u0);\nRWStructuredBuffer<uint64_t> g_u64 : register(u1);\ngroupshared uint64_t s_g;\n[numthreads(1,1,1)]\nvoid CS_A(uint tid : SV_DispatchThreadID) {{ s_g = 0; {body} }}"
                ),
                "CS_A",
                "cs_6_6",
            )
        };
        let w = compile_and_check_opt(&src, entry, target, &format!("fuzz_a64_{i}"));
        assert!(has_cap(&w, CAP_INT64) && has_cap(&w, CAP_INT64_ATOMICS));
        total += 1;
    }

    // Family 5: 440 DP4a packed dot product fuzz cases
    for i in 0..440usize {
        let a = rng.next() as u32;
        let b = rng.next() as u32;
        let acc = (rng.next() & 0xFFFF) as u32;
        let signed = (rng.next() & 1) != 0;
        let use_ms = (rng.next() & 1) != 0;
        let expr = if signed {
            format!("(uint)dot4add_i8packed(0x{a:08x}u ^ tid, 0x{b:08x}u, (int){acc})")
        } else {
            format!("dot4add_u8packed(0x{a:08x}u ^ tid, 0x{b:08x}u, {acc}u)")
        };
        let (src, entry, target) = if use_ms {
            (
                format!(
                    "struct V {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(1,1,1)]\nvoid MS_D(uint tid : SV_GroupThreadID, out vertices V verts[3], out indices uint3 tris[1]) {{ SetMeshOutputCounts(3u, 1u); uint r = {expr}; V v; v.pos=float4(0,0,0,1); v.col=float4((float)r,0,0,1); verts[0]=v; verts[1]=v; verts[2]=v; tris[0]=uint3(0u,1u,2u); }}"
                ),
                "MS_D",
                "ms_6_6",
            )
        } else {
            (
                format!(
                    "RWStructuredBuffer<uint> g_out : register(u0);\n[numthreads(4,1,1)]\nvoid CS_D(uint tid : SV_DispatchThreadID) {{ g_out[tid] = {expr}; }}"
                ),
                "CS_D",
                "cs_6_6",
            )
        };
        let w = compile_and_check_opt(&src, entry, target, &format!("fuzz_dp4a_{i}"));
        assert!(!has_cap(&w, CAP_DOT_PRODUCT_KHR));
        total += 1;
    }

    // Family 6: 440 QuadRead* parity fuzz cases (cs_6_6, ms_6_6, as_6_6)
    let quad_ops = [
        ("QuadReadLaneAt", true),
        ("QuadReadAcrossX", false),
        ("QuadReadAcrossY", false),
        ("QuadReadAcrossDiagonal", false),
    ];
    for i in 0..440usize {
        let (qop, two_arg) = quad_ops[rng.pick(quad_ops.len())];
        let lane = (rng.next() & 3) as u32;
        let call = if two_arg {
            format!("{qop}(tid + {i}u, {lane}u)")
        } else {
            format!("{qop}(tid + {i}u)")
        };
        let kind = i % 3;
        let (src, entry, target) = if kind == 0 {
            (
                format!(
                    "RWStructuredBuffer<uint> g_out : register(u0);\n[numthreads(4,1,1)]\nvoid CS_Q(uint tid : SV_DispatchThreadID) {{ g_out[tid] = {call}; }}"
                ),
                "CS_Q",
                "cs_6_6",
            )
        } else if kind == 1 {
            (
                format!(
                    "struct V {{ float4 pos : SV_Position; float4 col : COLOR0; }};\n[outputtopology(\"triangle\")]\n[numthreads(4,1,1)]\nvoid MS_Q(uint tid : SV_GroupThreadID, out vertices V verts[3], out indices uint3 tris[1]) {{ SetMeshOutputCounts(3u, 1u); uint r = {call}; V v; v.pos=float4(0,0,0,1); v.col=float4((float)r,0,0,1); verts[0]=v; verts[1]=v; verts[2]=v; tris[0]=uint3(0u,1u,2u); }}"
                ),
                "MS_Q",
                "ms_6_6",
            )
        } else {
            (
                format!(
                    "struct P {{ uint v; }};\ngroupshared P s_p;\n[numthreads(4,1,1)]\nvoid AS_Q(uint tid : SV_GroupThreadID) {{ s_p.v = {call}; GroupMemoryBarrierWithGroupSync(); DispatchMesh(1u,1u,1u,s_p); }}"
                ),
                "AS_Q",
                "as_6_6",
            )
        };
        let w = compile_and_check_opt(&src, entry, target, &format!("fuzz_quad_{i}"));
        assert!(has_cap(&w, CAP_GROUP_NON_UNIFORM_QUAD));
        total += 1;
    }

    assert_eq!(total, 2640);
}
