//! Entry #350: Structured/typed/constant buffer element types (scalars, vectors, matrices,
//! typedef aliases, fixed arrays, nested/forward-declared structs, packoffset), Append/Consume,
//! Geometry Shader streams & system values, Hull/Domain tessellation compilation, and 2,600
//! deterministic HLSL -> SM5 -> SPIR-V -> spv_opt -> validate_spirv fuzz cases (strictly CPU-only).

use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_dxbc, lower_dxbc_to_spirv, parse_dxbc_container, validate_spirv,
    DxbcBindingKind, HlslCompileOptions, WaveTarget,
};

const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_DECORATE: u16 = 71;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;

const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_MULTI_VIEWPORT: u32 = 57;

const DEC_BUILTIN: u32 = 11;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;

const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;

#[derive(Clone, Copy)]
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

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[(self.next_u64() as usize) % items.len()]
    }

    fn range(&mut self, lo: usize, hi_excl: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }
}

fn compile_full(source: &str, entry: &str, target: &str, label: &str) -> (Vec<u32>, Vec<u8>) {
    let dxbc = compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("[{label}] HLSL compile failed ({entry}, {target}): {e}\n{source}"));

    let container = parse_dxbc_container(&dxbc)
        .unwrap_or_else(|e| panic!("[{label}] parse_dxbc_container failed: {e:?}"));
    let spv = lower_dxbc_to_spirv(&container, entry, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("[{label}] lower_dxbc_to_spirv failed: {e:?}\n{source}"));

    validate_spirv(&spv.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] validate_spirv (pre-opt) failed: {e:?}\n{source}"));

    let (opt_words, _stats) = optimize_spirv_with_stats(spv.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] optimize_spirv failed: {e:?}\n{source}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] validate_spirv (post-opt) failed: {e:?}\n{source}"));

    (opt_words, dxbc)
}

fn has_capability(words: &[u32], cap: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_CAPABILITY && wc >= 2 && words[i + 1] == cap {
            return true;
        }
        i += wc;
    }
    false
}

fn has_builtin(words: &[u32], builtin: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_DECORATE && wc >= 4 && words[i + 2] == DEC_BUILTIN && words[i + 3] == builtin {
            return true;
        }
        i += wc;
    }
    false
}

fn count_opcode(words: &[u32], target_op: u16) -> usize {
    let mut count = 0usize;
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == target_op {
            count += 1;
        }
        i += wc;
    }
    count
}

fn find_exec_mode_arg(words: &[u32], mode: u32) -> Option<u32> {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_EXECUTION_MODE && wc >= 4 && words[i + 2] == mode {
            return Some(words[i + 3]);
        }
        i += wc;
    }
    None
}

#[test]
fn structured_and_typed_buffer_all_element_types_and_methods() {
    let src = r#"
        typedef float4 Vec4Alias;
        typedef row_major float4x4 Mat4Alias;
        typedef float4 Arr4Alias[4];

        StructuredBuffer<float> g_f : register(t0);
        StructuredBuffer<int> g_i : register(t1);
        StructuredBuffer<uint> g_u : register(t2);
        StructuredBuffer<bool> g_b : register(t3);
        StructuredBuffer<float2> g_f2 : register(t4);
        StructuredBuffer<float3> g_f3 : register(t5);
        StructuredBuffer<float4> g_f4 : register(t6);
        StructuredBuffer<int3> g_i3 : register(t7);
        StructuredBuffer<uint4> g_u4 : register(t8);
        StructuredBuffer<float3x3> g_m33 : register(t9);
        StructuredBuffer<float4x4> g_m44 : register(t10);
        StructuredBuffer<row_major float3x4> g_m34 : register(t11);
        StructuredBuffer<column_major float4x4> g_cm44 : register(t12);
        StructuredBuffer<Vec4Alias> g_tv : register(t13);
        StructuredBuffer<Mat4Alias> g_tm : register(t14);
        StructuredBuffer<Arr4Alias> g_ta : register(t15);
        StructuredBuffer<float4[4]> g_arr : register(t16);

        // Forward-declared struct referencing another struct declared later.
        struct Outer;
        struct Inner;
        StructuredBuffer<Outer> g_outer : register(t17);

        struct Outer {
            Inner child;
            row_major float3x4 xform;
            float4 weights[3];
            float tail : packoffset(c10.x);
        };

        struct Inner {
            float3 pos;
            uint flags;
            column_major float3x3 rot;
        };

        struct VSOut {
            float4 pos : SV_Position;
            float4 col : TEXCOORD0;
        };

        VSOut VSMain(uint vid : SV_VertexID) {
            uint n = 0u, stride = 0u;
            g_outer.GetDimensions(n, stride);
            uint idx = vid % max(n, 1u);
            uint dyn_j = vid & 3u;

            float s = g_f.Load(idx) + (float)g_i[idx] + (float)g_u[idx] + (g_b[idx] ? 1.0f : 0.0f);
            float4 v = float4(g_f2[idx], 0.0f, 1.0f) + float4(g_f3[idx], 0.0f) + g_f4.Load(idx);
            v += float4((float3)g_i3[idx], 0.0f) + (float4)g_u4[idx];

            float3 r3 = mul(g_f3[idx], g_m33[idx]);
            float4 r4 = mul(v, g_m44[idx]) + mul(v, g_cm44[idx]) + mul(v, g_tm[idx]);
            float3 r34 = mul(g_m34[idx], v);

            Vec4Alias tv = g_tv.Load(idx);
            float4 ta = g_ta[idx][dyn_j];
            float4 af = g_arr[idx][2];

            Outer o = g_outer.Load(idx);
            float3 op = g_outer[idx].child.pos;
            float4 ow = g_outer[idx].weights[min(dyn_j, 2u)];
            float3 ox = mul(o.xform, float4(op, 1.0f));

            VSOut outv;
            outv.pos = r4 + tv + ta + af + ow + float4(ox + r3 + r34, s + o.tail + (float)stride);
            outv.col = v;
            return outv;
        }
    "#;

    let (_words, dxbc) = compile_full(src, "VSMain", "vs_5_0", "entry350_sb_all_types.hlsl");
    let container = parse_dxbc_container(&dxbc).expect("parse container");
    let prog = container.sm5_program.expect("SM5 program");

    // Verify exact byte stride for Outer:
    // Inner: float3 (12) + uint (4) + float3x3 (36) = 52 bytes
    // Outer: Inner (52) + float3x4 (48) + float4[3] (48) = 148 bytes, then tail packoffset(c10.x) = 160 -> 164 bytes.
    let outer_stride = prog
        .instructions
        .iter()
        .filter(|i| format!("{:?}", i.opcode).contains("DclResourceStructured"))
        .find_map(|i| {
            let slot = i.operands.first()?.indices.first().copied()?;
            if slot == 17 {
                i.scalar_args.first().copied()
            } else {
                None
            }
        });
    assert_eq!(
        outer_stride,
        Some(164),
        "Outer struct stride should reflect forward Inner + packoffset(c10.x)"
    );
}

#[test]
fn rw_append_consume_structured_typed_and_constant_buffers() {
    let src = r#"
        typedef row_major float4x4 Mat4;
        struct Item {
            float4 pos;
            column_major float3x3 basis;
            float4 coeffs[2];
        };
        struct LaterCB;
        ConstantBuffer<LaterCB> g_cb : register(b0);
        struct LaterCB {
            Mat4 mvp;
            float4 scale;
        };

        RWStructuredBuffer<Item> g_rw : register(u0);
        AppendStructuredBuffer<Item> g_append : register(u1);
        ConsumeStructuredBuffer<Item> g_consume : register(u2);
        Buffer<float4> g_tbuf : register(t0);
        RWBuffer<float4> g_rwbuf : register(u3);

        [numthreads(64, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint i = dtid.x;
            uint count = 0u, stride = 0u;
            g_rw.GetDimensions(count, stride);
            uint ac = 0u, astr = 0u;
            g_append.GetDimensions(ac, astr);
            uint bw = 0u;
            g_rwbuf.GetDimensions(bw);

            float4 tb = g_tbuf.Load(i);
            float4 rb = g_rwbuf.Load(i) + g_rwbuf[i];
            g_rwbuf[i] = rb + tb * g_cb.scale;

            Item it = g_consume.Consume();
            Item loaded = g_rw.Load(i);
            it.pos = mul(it.pos + loaded.pos, g_cb.mvp);
            it.coeffs[0] = float4(mul(it.pos.xyz, it.basis), (float)(count + ac + bw));
            g_rw[i] = it;
            let _unused = 0; // replaced below
        }
    "#;

    let src = src.replace(
        "let _unused = 0; // replaced below",
        "uint inc = g_rw.IncrementCounter(); uint dec = g_rw.DecrementCounter(); it.pos.w = (float)(inc + dec); g_append.Append(it);",
    );
    let (_words, dxbc) = compile_full(&src, "CSMain", "cs_5_0", "entry350_rw_append_consume.hlsl");
    let container = parse_dxbc_container(&dxbc).expect("parse container");
    let spv = lower_dxbc_to_spirv(&container, "CSMain", WaveTarget::Wave32, None)
        .expect("SPIR-V compile");
    let counter_count = spv
        .bindings
        .iter()
        .filter(|b| b.kind == DxbcBindingKind::UavCounter)
        .count();
    assert_eq!(
        counter_count, 3,
        "Expected 3 UavCounter bindings (g_rw, g_append, g_consume)"
    );
}

#[test]
fn geometry_shader_all_primitives_streams_and_system_values() {
    let cases = [
        ("point", "PointStream", "GSIn[1]", 1, 1),
        ("line", "LineStream", "GSIn[2]", 4, 1),
        ("triangle", "TriangleStream", "GSIn[3]", 6, 2),
        ("lineadj", "LineStream", "GSIn[4]", 4, 1),
        ("triangleadj", "TriangleStream", "GSIn[6]", 6, 2),
    ];
    for (prim, stream_ty, in_decl, max_verts, instances) in cases {
        let src = format!(
            r#"
            struct GSIn {{
                float4 pos : SV_Position;
                float2 uv : TEXCOORD0;
            }};
            struct GSOut {{
                float4 pos : SV_Position;
                float2 uv : TEXCOORD0;
                uint prim_id : SV_PrimitiveID;
                uint rt_idx : SV_RenderTargetArrayIndex;
                uint vp_idx : SV_ViewportArrayIndex;
            }};
            [maxvertexcount({max_verts})]
            [instance({instances})]
            void GSMain({prim} GSIn inp_v, uint pid : SV_PrimitiveID, uint gid : SV_GSInstanceID, inout {stream_ty}<GSOut> outStream) {{
                GSOut o;
                o.pos = inp_v[0].pos + float4((float)gid, 0.0f, 0.0f, 0.0f);
                o.uv = inp_v[0].uv;
                o.prim_id = pid;
                o.rt_idx = gid;
                o.vp_idx = pid & 3u;
                outStream.Append(o);
                outStream.RestartStrip();
            }}
            "#
        )
        .replace("GSIn inp_v", &format!("{in_decl} inp_v"))
        // Swap back to proper HLSL syntax `GSIn inp_v[N]`
        .replace(&format!("{in_decl} inp_v"), &{
            let n = &in_decl[5..in_decl.len() - 1];
            format!("GSIn inp_v[{n}]")
        });

        let label = format!("entry350_gs_{prim}.hlsl");
        let (words, _dxbc) = compile_full(&src, "GSMain", "gs_5_0", &label);
        assert!(
            has_capability(&words, CAP_GEOMETRY),
            "[{label}] missing Geometry cap"
        );
        assert!(
            has_capability(&words, CAP_MULTI_VIEWPORT),
            "[{label}] missing MultiViewport cap"
        );
        assert!(
            has_builtin(&words, BUILTIN_LAYER),
            "[{label}] missing BuiltIn Layer"
        );
        assert!(
            has_builtin(&words, BUILTIN_VIEWPORT_INDEX),
            "[{label}] missing BuiltIn ViewportIndex"
        );
        assert!(
            has_builtin(&words, BUILTIN_PRIMITIVE_ID),
            "[{label}] missing BuiltIn PrimitiveId"
        );
        assert_eq!(
            find_exec_mode_arg(&words, EXEC_MODE_OUTPUT_VERTICES),
            Some(max_verts),
            "[{label}] wrong OutputVertices"
        );
        assert_eq!(
            find_exec_mode_arg(&words, EXEC_MODE_INVOCATIONS),
            Some(instances),
            "[{label}] wrong Invocations"
        );
        assert!(
            count_opcode(&words, OP_EMIT_VERTEX) >= 1,
            "[{label}] missing OpEmitVertex"
        );
        assert!(
            count_opcode(&words, OP_END_PRIMITIVE) >= 1,
            "[{label}] missing OpEndPrimitive"
        );
    }

    // Negative check: missing [maxvertexcount] must fail cleanly.
    let bad_gs = r#"
        struct V { float4 pos : SV_Position; };
        void GSMain(triangle V inp[3], inout TriangleStream<V> s) {
            s.Append(inp[0]);
        }
    "#;
    let err = compile_hlsl_to_dxbc(
        bad_gs,
        &HlslCompileOptions {
            source_name: "bad_gs.hlsl",
            entry_point: "GSMain",
            target: "gs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("GS without [maxvertexcount] should fail");
    assert!(err.message.contains("maxvertexcount"));
}

#[test]
fn hull_and_domain_tessellation_shaders_end_to_end() {
    let configs = [
        (
            "tri",
            "integer",
            "triangle_cw",
            3,
            "float3",
            "edges[3]",
            "float inside : SV_InsideTessFactor;",
        ),
        (
            "quad",
            "fractional_even",
            "triangle_ccw",
            4,
            "float2",
            "edges[4]",
            "float inside[2] : SV_InsideTessFactor;",
        ),
        ("isoline", "pow2", "line", 2, "float2", "edges[2]", ""),
    ];
    for (domain, part, topo, ncp, dom_ty, edges_decl, inside_decl) in configs {
        let hs_src = format!(
            r#"
            struct CP {{
                float4 pos : SV_Position;
                float2 uv : TEXCOORD0;
            }};
            struct HSConst {{
                float {edges_decl} : SV_TessFactor;
                {inside_decl}
            }};
            HSConst PatchConst(InputPatch<CP, {ncp}> patch, uint pid : SV_PrimitiveID) {{
                HSConst c;
                c.edges[0] = 4.0f + (float)(pid & 1u);
                c.edges[1] = 4.0f;
                {}
                {}
                return c;
            }}
            [domain("{domain}")]
            [partitioning("{part}")]
            [outputtopology("{topo}")]
            [outputcontrolpoints({ncp})]
            [patchconstantfunc("PatchConst")]
            [maxtessfactor(16.0f)]
            CP HSMain(InputPatch<CP, {ncp}> patch, uint i : SV_OutputControlPointID, uint pid : SV_PrimitiveID) {{
                CP o = patch[i];
                o.uv += float2((float)pid * 0.01f, 0.0f);
                return o;
            }}
            "#,
            if domain == "tri" {
                "c.edges[2] = 4.0f;"
            } else if domain == "quad" {
                "c.edges[2] = 4.0f; c.edges[3] = 4.0f;"
            } else {
                ""
            },
            if domain == "tri" {
                "c.inside = 4.0f;"
            } else if domain == "quad" {
                "c.inside[0] = 4.0f; c.inside[1] = 4.0f;"
            } else {
                ""
            },
        );
        let hs_label = format!("entry350_hs_{domain}.hlsl");
        let (hs_words, _hs_dxbc) = compile_full(&hs_src, "HSMain", "hs_5_0", &hs_label);
        assert!(
            has_capability(&hs_words, CAP_TESSELLATION),
            "[{hs_label}] missing Tessellation cap"
        );

        let interp_expr = match domain {
            "tri" => "patch[0].pos * uvw.x + patch[1].pos * uvw.y + patch[2].pos * uvw.z",
            "quad" => "lerp(lerp(patch[0].pos, patch[1].pos, uvw.x), lerp(patch[2].pos, patch[3].pos, uvw.x), uvw.y)",
            _ => "lerp(patch[0].pos, patch[1].pos, uvw.x)",
        };
        let ds_src = format!(
            r#"
            struct CP {{
                float4 pos : SV_Position;
                float2 uv : TEXCOORD0;
            }};
            struct HSConst {{
                float {edges_decl} : SV_TessFactor;
                {inside_decl}
            }};
            struct DSOut {{
                float4 pos : SV_Position;
                float2 uv : TEXCOORD0;
            }};
            [domain("{domain}")]
            DSOut DSMain(HSConst hc, {dom_ty} uvw : SV_DomainLocation, const OutputPatch<CP, {ncp}> patch, uint pid : SV_PrimitiveID) {{
                DSOut o;
                o.pos = {interp_expr};
                o.uv = patch[0].uv + float2(hc.edges[0] * 0.01f, (float)pid * 0.01f);
                return o;
            }}
            "#
        );
        let ds_label = format!("entry350_ds_{domain}.hlsl");
        let (ds_words, _ds_dxbc) = compile_full(&ds_src, "DSMain", "ds_5_0", &ds_label);
        assert!(
            has_capability(&ds_words, CAP_TESSELLATION),
            "[{ds_label}] missing Tessellation cap"
        );
    }
}

#[test]
fn fuzz_2600_structuredbuf_gs_tess_cases() {
    let mut rng = Rng(0xE350_BEEF_CAFE_2600);
    let scalar_types = [
        "float", "int", "uint", "bool", "float2", "float3", "float4", "int2", "int4", "uint2",
        "uint4",
    ];
    let mat_types = [
        ("float3x3", "row_major"),
        ("float4x4", "row_major"),
        ("float3x4", "row_major"),
        ("float4x4", "column_major"),
        ("float3x3", "column_major"),
    ];

    // 1. 1,400 structured/typed/constant buffer fuzz cases.
    for case_i in 0..1400usize {
        let mode = case_i % 7;
        let label = format!("fuzz350_buf_{case_i}.hlsl");
        match mode {
            0 => {
                // Scalar/vector StructuredBuffer with Load, indexing, GetDimensions
                let ty = *rng.pick(&scalar_types);
                let use_load = (rng.next_u64() & 1) != 0;
                let expr = if use_load {
                    "g_buf.Load(i)"
                } else {
                    "g_buf[i]"
                };
                let conv = match ty {
                    "bool" => format!("({expr} ? 1.0f : 0.0f)"),
                    "float" | "int" | "uint" => format!("(float)({expr})"),
                    "float2" | "int2" | "uint2" => format!("((float2)({expr})).x"),
                    "float3" => format!("({expr}).x"),
                    _ => format!("((float4)({expr})).x"),
                };
                let src = format!(
                    "typedef {ty} ElemT;\nStructuredBuffer<ElemT> g_buf : register(t0);\n\
                     float4 VSMain(uint i : SV_VertexID) : SV_Position {{\n\
                     uint n = 0u, st = 0u; g_buf.GetDimensions(n, st);\n\
                     float v = {conv}; return float4(v, (float)n, (float)st, 1.0f); }}"
                );
                compile_full(&src, "VSMain", "vs_5_0", &label);
            }
            1 => {
                // Matrix StructuredBuffer (row_major / column_major)
                let (mty, layout) = *rng.pick(&mat_types);
                let src = format!(
                    "typedef {layout} {mty} MyMat;\nStructuredBuffer<MyMat> g_m : register(t0);\n\
                     float4 VSMain(uint i : SV_VertexID) : SV_Position {{\n\
                     MyMat m = g_m[i];\n\
                     return float4(m[0].x, m[1].y, m[2].z, 1.0f); }}"
                );
                compile_full(&src, "VSMain", "vs_5_0", &label);
            }
            2 => {
                // Fixed array StructuredBuffer + dynamic index
                let len = rng.range(2, 6);
                let use_typedef = (rng.next_u64() & 1) != 0;
                let decl = if use_typedef {
                    format!(
                        "typedef float4 ArrT[{len}];\nStructuredBuffer<ArrT> g_a : register(t0);"
                    )
                } else {
                    format!("StructuredBuffer<float4[{len}]> g_a : register(t0);")
                };
                let src = format!(
                    "{decl}\nfloat4 VSMain(uint i : SV_VertexID) : SV_Position {{\n\
                     uint j = i % {len}u; return g_a[i][j]; }}"
                );
                compile_full(&src, "VSMain", "vs_5_0", &label);
            }
            3 => {
                // Forward-declared nested struct with matrix + array + packoffset
                let (mty, layout) = *rng.pick(&mat_types);
                let alen = rng.range(1, 4);
                let po_reg = rng.range(8, 16);
                let src = format!(
                    "struct Outer;\nstruct Inner;\nStructuredBuffer<Outer> g_o : register(t0);\n\
                     struct Outer {{ Inner ch; {layout} {mty} m; float4 arr[{alen}]; float p : packoffset(c{po_reg}.x); }};\n\
                     struct Inner {{ float3 pos; uint id; }};\n\
                     float4 VSMain(uint i : SV_VertexID) : SV_Position {{\n\
                     uint j = i % {alen}u;\n\
                     return float4(g_o[i].ch.pos + g_o[i].arr[j].xyz, g_o[i].p + g_o[i].m[0].x); }}"
                );
                compile_full(&src, "VSMain", "vs_5_0", &label);
            }
            4 => {
                // RWStructuredBuffer read/write matrix + struct
                let (mty, layout) = *rng.pick(&mat_types);
                let src = format!(
                    "struct Rec {{ float4 v; {layout} {mty} m; }};\n\
                     RWStructuredBuffer<Rec> g_rw : register(u0);\n\
                     [numthreads(8, 1, 1)]\n\
                     void CSMain(uint3 id : SV_DispatchThreadID) {{\n\
                     Rec r = g_rw.Load(id.x);\n\
                     r.v += float4(r.m[0].x, r.m[1].y, 0.0f, 1.0f);\n\
                     g_rw[id.x] = r; }}"
                );
                compile_full(&src, "CSMain", "cs_5_0", &label);
            }
            5 => {
                // AppendStructuredBuffer / ConsumeStructuredBuffer
                let ty = *rng.pick(&["float4", "uint4", "int4", "float2"]);
                let src = format!(
                    "AppendStructuredBuffer<{ty}> g_ap : register(u0);\n\
                     ConsumeStructuredBuffer<{ty}> g_co : register(u1);\n\
                     [numthreads(4, 1, 1)]\n\
                     void CSMain(uint3 id : SV_DispatchThreadID) {{\n\
                     {ty} v = g_co.Consume();\n\
                     g_ap.Append(v); }}"
                );
                compile_full(&src, "CSMain", "cs_5_0", &label);
            }
            _ => {
                // Buffer / RWBuffer / ConstantBuffer<T>
                let (mty, layout) = *rng.pick(&mat_types);
                let src = format!(
                    "struct CBData;\nConstantBuffer<CBData> g_cb : register(b0);\n\
                     struct CBData {{ {layout} {mty} m; float4 tint; }};\n\
                     Buffer<float4> g_tb : register(t0);\n\
                     RWBuffer<float4> g_rb : register(u0);\n\
                     [numthreads(8, 1, 1)]\n\
                     void CSMain(uint3 id : SV_DispatchThreadID) {{\n\
                     float4 v = g_tb.Load(id.x) + g_rb.Load(id.x) + g_cb.tint + float4(g_cb.m[0].x, 0, 0, 0);\n\
                     g_rb[id.x] = v; }}"
                );
                compile_full(&src, "CSMain", "cs_5_0", &label);
            }
        }
    }

    // 2. 600 Geometry Shader fuzz cases.
    let gs_prims = [
        ("point", 1),
        ("line", 2),
        ("triangle", 3),
        ("lineadj", 4),
        ("triangleadj", 6),
    ];
    let gs_streams = ["PointStream", "LineStream", "TriangleStream"];
    for case_i in 0..600usize {
        let (prim, vn) = *rng.pick(&gs_prims);
        let stream = *rng.pick(&gs_streams);
        let inst = rng.range(1, 5);
        let max_v = rng.range(1, 17).min(1024 / inst);
        let emit_n = rng.range(1, 4);
        let use_restart = (rng.next_u64() & 1) != 0;
        let use_vp = (rng.next_u64() & 1) != 0;
        let use_rt = (rng.next_u64() & 1) != 0;
        let use_pid = (rng.next_u64() & 1) != 0;
        let mut emits = String::new();
        for e in 0..emit_n {
            let vi = e % vn;
            emits.push_str(&format!(
                "o.pos = v_in[{vi}].pos + float4((float)gid, 0.0f, 0.0f, 0.0f);\n\
                 o.uv = v_in[{vi}].uv;\n"
            ));
            if use_pid {
                emits.push_str("o.pid = pid;\n");
            }
            if use_rt {
                emits.push_str("o.rt = gid;\n");
            }
            if use_vp {
                emits.push_str("o.vp = pid & 3u;\n");
            }
            emits.push_str("outStream.Append(o);\n");
        }
        if use_restart {
            emits.push_str("outStream.RestartStrip();\n");
        }
        let pid_field = if use_pid {
            "uint pid : SV_PrimitiveID;"
        } else {
            ""
        };
        let rt_field = if use_rt {
            "uint rt : SV_RenderTargetArrayIndex;"
        } else {
            ""
        };
        let vp_field = if use_vp {
            "uint vp : SV_ViewportArrayIndex;"
        } else {
            ""
        };
        let src = format!(
            "struct GSIn {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; }};\n\
             struct GSOut {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; {pid_field} {rt_field} {vp_field} }};\n\
             [maxvertexcount({max_v})]\n\
             [instance({inst})]\n\
             void GSMain({prim} GSIn v_in[{vn}], uint pid : SV_PrimitiveID, uint gid : SV_GSInstanceID, inout {stream}<GSOut> outStream) {{\n\
             GSOut o;\n{emits}}}"
        );
        let label = format!("fuzz350_gs_{case_i}.hlsl");
        let (words, _) = compile_full(&src, "GSMain", "gs_5_0", &label);
        assert!(has_capability(&words, CAP_GEOMETRY));
    }

    // 3. 600 Hull & Domain tessellation fuzz cases (300 HS + 300 DS).
    let parts = ["integer", "pow2", "fractional_odd", "fractional_even"];
    for case_i in 0..300usize {
        let domain_i = case_i % 3;
        let part = *rng.pick(&parts);
        let (
            domain,
            topo,
            ncp,
            dom_ty,
            edges_decl,
            inside_decl,
            edge_assign,
            inside_assign,
            ds_expr,
        ) = match domain_i {
            0 => {
                let t = if (rng.next_u64() & 1) == 0 {
                    "triangle_cw"
                } else {
                    "triangle_ccw"
                };
                (
                    "tri",
                    t,
                    rng.range(1, 5),
                    "float3",
                    "edges[3]",
                    "float inside : SV_InsideTessFactor;",
                    "c.edges[0] = 2.0f; c.edges[1] = 3.0f; c.edges[2] = 4.0f;",
                    "c.inside = 3.0f;",
                    "p[0].pos * uvw.x + p[0].pos * uvw.y",
                )
            }
            1 => {
                let t = if (rng.next_u64() & 1) == 0 {
                    "triangle_cw"
                } else {
                    "point"
                };
                (
                    "quad",
                    t,
                    rng.range(1, 5),
                    "float2",
                    "edges[4]",
                    "float inside[2] : SV_InsideTessFactor;",
                    "c.edges[0] = 2.0f; c.edges[1] = 2.0f; c.edges[2] = 2.0f; c.edges[3] = 2.0f;",
                    "c.inside[0] = 2.0f; c.inside[1] = 2.0f;",
                    "p[0].pos * (uvw.x + uvw.y)",
                )
            }
            _ => {
                let t = if (rng.next_u64() & 1) == 0 {
                    "line"
                } else {
                    "point"
                };
                (
                    "isoline",
                    t,
                    rng.range(1, 4),
                    "float2",
                    "edges[2]",
                    "",
                    "c.edges[0] = 4.0f; c.edges[1] = 2.0f;",
                    "",
                    "p[0].pos * uvw.x",
                )
            }
        };
        let max_tf = (rng.range(1, 65)) as f32;
        let hs_src = format!(
            "struct CP {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; }};\n\
             struct HSConst {{ float {edges_decl} : SV_TessFactor; {inside_decl} }};\n\
             HSConst PC(InputPatch<CP, {ncp}> patch, uint pid : SV_PrimitiveID) {{\n\
             HSConst c; {edge_assign} {inside_assign} return c; }}\n\
             [domain(\"{domain}\")]\n\
             [partitioning(\"{part}\")]\n\
             [outputtopology(\"{topo}\")]\n\
             [outputcontrolpoints({ncp})]\n\
             [patchconstantfunc(\"PC\")]\n\
             [maxtessfactor({max_tf:.1}f)]\n\
             CP HSMain(InputPatch<CP, {ncp}> patch, uint i : SV_OutputControlPointID) {{\n\
             return patch[i]; }}"
        );
        let hs_label = format!("fuzz350_hs_{case_i}.hlsl");
        let (hs_words, _) = compile_full(&hs_src, "HSMain", "hs_5_0", &hs_label);
        assert!(has_capability(&hs_words, CAP_TESSELLATION));

        let ds_src = format!(
            "struct CP {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; }};\n\
             struct HSConst {{ float {edges_decl} : SV_TessFactor; {inside_decl} }};\n\
             struct DSOut {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; }};\n\
             [domain(\"{domain}\")]\n\
             DSOut DSMain(HSConst hc, {dom_ty} uvw : SV_DomainLocation, const OutputPatch<CP, {ncp}> p) {{\n\
             DSOut o; o.pos = {ds_expr}; o.uv = p[0].uv + float2(hc.edges[0], 0.0f); return o; }}"
        );
        let ds_label = format!("fuzz350_ds_{case_i}.hlsl");
        let (ds_words, _) = compile_full(&ds_src, "DSMain", "ds_5_0", &ds_label);
        assert!(has_capability(&ds_words, CAP_TESSELLATION));
    }
}
