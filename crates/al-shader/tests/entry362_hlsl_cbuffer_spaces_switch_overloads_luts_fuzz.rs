//! Entry #362: Pure-Rust HLSL -> DXBC -> SPIR-V hardening for:
//! - SM 5.1 / 6.x `ConstantBuffer<StructType>` declarations, arrays, and
//!   `register(bN/tN/uN/sN, spaceM)` metadata propagation
//! - Nested struct arrays and `row_major` / `column_major` matrix cbuffer packing
//!   (`float3x4`, `float4x3`, `float4x4`) plus dynamic matrix row indexing
//! - `switch`/`case` fallthrough, multi-label cases, `default` in the middle,
//!   nested `break` inside loops vs `switch`, and `do-while` loops with `continue`
//! - User-defined function overloading by arity and parameter type, and
//!   `out`/`inout` struct and vector parameters
//! - `static const` lookup tables (`float4 LUT[N]`, `int2 OFFSETS[N]`) indexed
//!   dynamically in VS/PS/CS with exact constant preservation across `spv_opt`
//! - 2,600 deterministic fuzz cases (strictly CPU-only).

use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_dxbc, lower_dxbc_to_spirv, parse_dxbc_container, validate_spirv,
    DxbcBindingKind, DxbcConstantBufferDesc, DxbcSpirvBinding, HlslCompileOptions, Sm5Opcode,
    WaveTarget,
};

const OP_CONSTANT: u16 = 43;
const OP_SELECT: u16 = 169;
const OP_SWITCH: u16 = 251;

const D3DCOMPILE_PACK_MATRIX_ROW_MAJOR: u32 = 0x0000_0008;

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

struct CompileResult {
    pre_words: Vec<u32>,
    opt_words: Vec<u32>,
    ops: Vec<Sm5Opcode>,
    cbs: Vec<DxbcConstantBufferDesc>,
    bindings: Vec<DxbcSpirvBinding>,
    is_sm51: bool,
    dcl_cb_spaces: Vec<(u32, u32, u32, u32)>, // (lo, hi, vec4_count, space)
}

fn compile_full_flags(
    source: &str,
    entry: &str,
    target: &str,
    flags: u32,
    label: &str,
) -> CompileResult {
    let dxbc = compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags,
        },
    )
    .unwrap_or_else(|e| panic!("[{label}] HLSL compile failed ({entry}, {target}): {e}\n{source}"));

    let container = parse_dxbc_container(&dxbc)
        .unwrap_or_else(|e| panic!("[{label}] parse_dxbc_container failed: {e:?}"));
    let sm5 = container
        .sm5_program
        .as_ref()
        .unwrap_or_else(|| panic!("[{label}] missing parsed SM5 program"));
    let ops: Vec<Sm5Opcode> = sm5.instructions.iter().map(|i| i.opcode).collect();
    let is_sm51 = sm5.sm_major >= 5 && sm5.sm_minor >= 1;
    let mut dcl_cb_spaces = Vec::new();
    for insn in &sm5.instructions {
        if insn.opcode == Sm5Opcode::DclConstantBuffer {
            if let Some(op) = insn.operands.first() {
                if is_sm51 && op.indices.len() >= 3 {
                    let lo = op.indices[1];
                    let hi = op.indices[2];
                    let vec4s = insn.scalar_args.first().copied().unwrap_or(0);
                    let space = insn.scalar_args.last().copied().unwrap_or(0);
                    dcl_cb_spaces.push((lo, hi, vec4s, space));
                }
            }
        }
    }

    let spv = lower_dxbc_to_spirv(&container, entry, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("[{label}] lower_dxbc_to_spirv failed: {e:?}\n{source}"));

    validate_spirv(&spv.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv failed: {e:?}\n{source}"));

    let (opt_words, _stats) = optimize_spirv_with_stats(spv.spirv.words.clone())
        .unwrap_or_else(|e| panic!("[{label}] spv_opt failed: {e:?}\n{source}"));

    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv failed: {e:?}\n{source}"));

    CompileResult {
        pre_words: spv.spirv.words,
        opt_words,
        ops,
        cbs: container.constant_buffers,
        bindings: spv.bindings,
        is_sm51,
        dcl_cb_spaces,
    }
}

fn compile_full(source: &str, entry: &str, target: &str, label: &str) -> CompileResult {
    compile_full_flags(source, entry, target, 0, label)
}

fn compile_expect_err(source: &str, entry: &str, target: &str, code: &str, label: &str) {
    let err = compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .expect_err(&format!("[{label}] expected error containing `{code}`"));
    assert!(
        err.message.contains(code),
        "[{label}] expected `{code}`, got: {}",
        err.message
    );
}

fn spv_iter(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(
            wc >= 1 && i + wc <= words.len(),
            "malformed SPIR-V word count"
        );
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn spv_has_op(words: &[u32], target_op: u16) -> bool {
    spv_iter(words).iter().any(|&(op, _)| op == target_op)
}

fn spv_has_scalar_const(words: &[u32], raw_bits: u32) -> bool {
    spv_iter(words)
        .iter()
        .any(|&(op, ops)| op == OP_CONSTANT && ops.len() >= 3 && ops[2] == raw_bits)
}

#[test]
fn entry362_constant_buffer_struct_spaces_and_arrays() {
    let hlsl = r#"
        struct FrameData {
            row_major float4x4 vp;
            float4 time_params;
        };
        struct MaterialData {
            float4 albedo;
            float4 roughness_metal;
        };
        struct LightData {
            float4 pos_radius;
            float4 color;
        };

        ConstantBuffer<FrameData> cb_frame : register(b0, space0);
        ConstantBuffer<MaterialData> cb_mat : register(b0, space2);
        ConstantBuffer<LightData> cb_lights[3] : register(b1, space3);

        Texture2D<float4> tex_a : register(t0, space0);
        Texture2D<float4> tex_b : register(t0, space2);
        SamplerState samp_a : register(s0, space0);
        SamplerState samp_b : register(s0, space2);
        RWStructuredBuffer<uint> uav_a : register(u0, space0);
        RWStructuredBuffer<uint> uav_b : register(u0, space1);

        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
            float4 ta = tex_a.SampleLevel(samp_a, uv, 0.0f);
            float4 tb = tex_b.SampleLevel(samp_b, uv, 0.0f);
            float4 l = cb_lights[0].color + cb_lights[1].color + cb_lights[2].color;
            float4 p = mul(cb_frame.vp, pos);
            return (ta + tb) * cb_mat.albedo + l * 0.1f + p * 0.001f;
        }

        [numthreads(4, 1, 1)]
        void CS_Main(uint3 tid : SV_DispatchThreadID) {
            uav_a[tid.x] = asuint(cb_frame.time_params.x + cb_mat.roughness_metal.x);
            uav_b[tid.x] = asuint(cb_lights[2].pos_radius.w);
        }
    "#;

    for target in ["ps_5_1", "ps_6_0"] {
        let res = compile_full(hlsl, "PS_Main", target, "cb_spaces_ps");
        assert!(res.is_sm51, "{target} must emit SM5.1 SHEX");
        assert!(
            res.bindings
                .iter()
                .any(|b| b.kind == DxbcBindingKind::ConstantBuffer
                    && b.register == 0
                    && b.space == 0),
            "{target}: missing b0 space0"
        );
        assert!(
            res.bindings
                .iter()
                .any(|b| b.kind == DxbcBindingKind::ConstantBuffer
                    && b.register == 0
                    && b.space == 2),
            "{target}: missing b0 space2"
        );
        assert!(
            res.dcl_cb_spaces
                .iter()
                .any(|&(lo, hi, vec4s, space)| lo == 1 && hi == 3 && vec4s == 2 && space == 3),
            "{target}: expected ConstantBuffer array range b1..b3 space3 vec4s=2, got {:?}",
            res.dcl_cb_spaces
        );
        assert!(res
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::TextureSrv && b.register == 0 && b.space == 0));
        assert!(res
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::TextureSrv && b.register == 0 && b.space == 2));
        assert!(res
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::Sampler && b.register == 0 && b.space == 0));
        assert!(res
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::Sampler && b.register == 0 && b.space == 2));

        // Verify all SPIR-V bindings are strictly unique across spaces.
        let mut seen = std::collections::BTreeSet::new();
        for b in &res.bindings {
            assert!(
                seen.insert(b.spirv_binding),
                "{target}: duplicate SPIR-V binding {} for {:?}",
                b.spirv_binding,
                b
            );
        }
    }

    let cs = compile_full(hlsl, "CS_Main", "cs_6_0", "cb_spaces_cs");
    assert!(cs.is_sm51, "cs_6_0 must emit SM5.1 SHEX");
    assert!(cs
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::StructuredUav && b.register == 0 && b.space == 0));
    assert!(cs
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::StructuredUav && b.register == 0 && b.space == 1));

    // Error diagnostics: out-of-bounds, unindexed array, invalid space token.
    compile_expect_err(
        r#"
            struct S { float4 v; };
            ConstantBuffer<S> cbs[2] : register(b0, space1);
            float4 main() : SV_Target { return cbs[2].v; }
        "#,
        "main",
        "ps_5_1",
        "X3504",
        "cb_arr_oob",
    );
    compile_expect_err(
        r#"
            struct S { float4 v; };
            ConstantBuffer<S> cbs[2] : register(b0, space1);
            float4 main() : SV_Target { return cbs.v; }
        "#,
        "main",
        "ps_5_1",
        "X3000",
        "cb_arr_unindexed",
    );
    compile_expect_err(
        r#"
            cbuffer Bad : register(b0, spac1) { float4 v; };
            float4 main() : SV_Target { return v; }
        "#,
        "main",
        "ps_5_1",
        "X3000",
        "bad_space_token",
    );
}

#[test]
fn entry362_nested_struct_arrays_and_matrix_cbuffer_packing() {
    let hlsl = r#"
        struct Inner {
            float a;
            float4 b;
            float c;
        };
        struct Nested {
            float s0;
            column_major float4x3 col_m;
            row_major float3x4 row_m;
            float3 tail;
        };
        struct Outer {
            float hdr;
            Inner inners[2];
            Nested mats[2];
            column_major float4x4 vp;
            row_major float3x4 skin;
            float end_s;
        };

        ConstantBuffer<Outer> g_cb : register(b0, space1);

        float4 VS_Main(float4 pos : POSITION, uint idx : TEXCOORD0) : SV_Position {
            uint i = idx & 1u;
            uint r3 = idx % 3u;
            uint r4 = idx & 3u;
            Inner inn = g_cb.inners[i];
            Nested nm = g_cb.mats[i];
            float3 p3 = mul(pos, nm.col_m);
            float4 p4 = mul(float4(p3, 1.0f), g_cb.vp);
            float3 r_vec = mul(nm.row_m, p4) + mul(g_cb.skin, pos);
            float4 dyn_vp_row = g_cb.vp[r4];
            float4 dyn_skin_row = g_cb.skin[r3];
            float3x4 sk_t = nm.row_m;
            float4x3 tr = transpose(sk_t);
            float3 tp = mul(tr, r_vec);
            return p4 + float4(tp, g_cb.end_s + inn.c + g_cb.hdr) + (dyn_vp_row + dyn_skin_row) * 0.01f;
        }
    "#;

    let res = compile_full(hlsl, "VS_Main", "vs_5_1", "nested_struct_mat_packing");
    // Expected HLSL cbuffer packing:
    // hdr (c0.x) -> 1 vec4
    // inners[2]: each Inner is { float a (0.x), float4 b (1.xyzw), float c (2.x) } = 3 vec4s -> 6 vec4s
    // mats[2]: each Nested is { float s0 (0.x), col 4x3 (1..4), row 3x4 (4..7), float3 tail (7.xyz) } = 8 vec4s -> 16 vec4s
    // vp (col 4x4) = 4 vec4s
    // skin (row 3x4) = 3 vec4s
    // end_s (c30.x) -> 1 vec4
    // Total = 1 + 6 + 16 + 4 + 3 + 1 = 31 vec4s = 496 bytes!
    let cb = res
        .cbs
        .iter()
        .find(|c| c.name == "g_cb")
        .expect("missing g_cb in RDEF");
    assert_eq!(
        cb.size_bytes,
        31 * 16,
        "g_cb must pack to 31 vec4s (496 bytes), got {} bytes ({} vec4s)",
        cb.size_bytes,
        cb.size_bytes / 16
    );
    assert!(
        res.ops.contains(&Sm5Opcode::Movc),
        "dynamic matrix row indexing and nested struct array indexing must emit movc"
    );
    assert!(
        spv_has_op(&res.pre_words, OP_SELECT),
        "SPIR-V must contain OpSelect for dynamic indexing"
    );

    // Also compile with D3DCOMPILE_PACK_MATRIX_ROW_MAJOR (0x8) and confirm size shifts:
    // column_major is explicit on col_m and vp, row_major explicit on row_m and skin.
    let res_rm = compile_full_flags(
        hlsl,
        "VS_Main",
        "vs_6_0",
        D3DCOMPILE_PACK_MATRIX_ROW_MAJOR,
        "nested_struct_mat_packing_rm_flag",
    );
    let cb_rm = res_rm
        .cbs
        .iter()
        .find(|c| c.name == "g_cb")
        .expect("missing g_cb in RDEF (rm flag)");
    assert_eq!(cb_rm.size_bytes, 31 * 16);

    // Implicit layout flips with D3DCOMPILE_PACK_MATRIX_ROW_MAJOR:
    // float3x4 default=col_major (4 vec4s) vs flag=row_major (3 vec4s).
    let implicit_hlsl = r#"
        struct PackTest {
            float lead;
            float3x4 m34;
            float4x3 m43;
            float trail;
        };
        ConstantBuffer<PackTest> u_p : register(b0, space0);
        float4 VS_Main(float4 p : POSITION) : SV_Position {
            float3 a = mul(u_p.m34, p);
            float4 b = mul(u_p.m43, a);
            return b + u_p.lead + u_p.trail;
        }
    "#;
    let col_res = compile_full_flags(implicit_hlsl, "VS_Main", "vs_5_1", 0, "implicit_col");
    let row_res = compile_full_flags(
        implicit_hlsl,
        "VS_Main",
        "vs_5_1",
        D3DCOMPILE_PACK_MATRIX_ROW_MAJOR,
        "implicit_row",
    );
    // col_major: lead(1) + m34(4) + m43(3) + trail(1) = 9 vec4s
    // row_major: lead(1) + m34(3) + m43(4) + trail(1) = 9 vec4s
    assert_eq!(col_res.cbs[0].size_bytes, 9 * 16);
    assert_eq!(row_res.cbs[0].size_bytes, 9 * 16);

    // Asymmetric single float3x4 changes total size between col_major (4) and row_major (3):
    let asym_hlsl = r#"
        struct Asym {
            float lead;
            float3x4 m34;
            float trail;
        };
        ConstantBuffer<Asym> u_a : register(b0, space0);
        float4 VS_Main(float4 p : POSITION) : SV_Position {
            return float4(mul(u_a.m34, p), u_a.lead + u_a.trail);
        }
    "#;
    let asym_col = compile_full_flags(asym_hlsl, "VS_Main", "vs_5_1", 0, "asym_col");
    let asym_row = compile_full_flags(
        asym_hlsl,
        "VS_Main",
        "vs_5_1",
        D3DCOMPILE_PACK_MATRIX_ROW_MAJOR,
        "asym_row",
    );
    assert_eq!(asym_col.cbs[0].size_bytes, 6 * 16); // 1 + 4 + 1
    assert_eq!(asym_row.cbs[0].size_bytes, 5 * 16); // 1 + 3 + 1
}

#[test]
fn entry362_switch_fallthrough_multilabel_default_middle_and_nested_break() {
    let hlsl = r#"
        static const int kModeA = 4;

        float4 PS_Main(float4 pos : SV_Position) : SV_Target {
            int mode = int(pos.x);
            int acc = 0;

            // Multi-label, fallthrough, default in middle, negative case, nested loop break.
            switch (mode) {
                case -1:
                case 0:
                    acc += 1;
                    break;
                case 1:
                case 2:
                    acc += 2;
                    // intentional fallthrough into default!
                default:
                    acc += 10;
                    for (int i = 0; i < 6; ++i) {
                        if (i == mode) {
                            break; // breaks the for-loop, NOT the switch
                        }
                        acc += i;
                    }
                    // intentional fallthrough into case 3!
                case 3:
                    acc += 30;
                    break;
                case kModeA: {
                    switch (int(pos.y) & 3) {
                        default:
                            acc += 100;
                            break;
                        case 1:
                            acc += 200;
                            break;
                        case 2:
                    }
                    break;
                }
                case 5:
            }

            // Empty switch
            switch (mode) {}

            // Uint switch with high-bit hex case literal
            uint u = uint(mode);
            switch (u) {
                case 0x80000000u:
                    acc += 7;
                    break;
                default:
                    acc += 1;
                    break;
            }

            return float4(float(acc), float(mode), 0.0f, 1.0f);
        }
    "#;

    let res = compile_full(hlsl, "PS_Main", "ps_5_0", "switch_audit");
    assert!(res.ops.contains(&Sm5Opcode::Switch));
    assert!(res.ops.contains(&Sm5Opcode::Case));
    assert!(res.ops.contains(&Sm5Opcode::Default));
    assert!(res.ops.contains(&Sm5Opcode::Endswitch));
    assert!(spv_has_op(&res.pre_words, OP_SWITCH));
    assert!(spv_has_op(&res.opt_words, OP_SWITCH));
}

#[test]
fn entry362_do_while_continue_and_switch_in_dowhile() {
    let hlsl = r#"
        RWStructuredBuffer<int> out_buf : register(u0);

        int RunLoop(int start, int limit) {
            int i = start;
            int sum = 0;
            do {
                switch (i & 3) {
                    case 0:
                        // continue inside switch inside do-while must re-evaluate `i < limit`
                        // and exit the loop (not the switch!) when `i >= limit`.
                        continue;
                    case 1:
                        sum += 1;
                        break;
                    case 2:
                        sum += 2;
                        // fallthrough
                    default:
                        sum += 4;
                        break;
                }
                sum += 100;
            } while (++i < limit);
            return sum;
        }

        [numthreads(8, 1, 1)]
        void CS_Main(uint3 tid : SV_DispatchThreadID) {
            int res = RunLoop(int(tid.x), int(tid.x) + 8);
            int nested = 0;
            int a = 0;
            do {
                int b = 0;
                do {
                    b += 1;
                    if (b == 2) continue;
                    if (b == 4) break;
                    nested += a * 10 + b;
                } while (b < 5);
                a += 1;
                if (a == 2) continue;
            } while (a < 4);
            out_buf[tid.x] = res + nested;
        }
    "#;

    let res = compile_full(hlsl, "CS_Main", "cs_5_0", "dowhile_continue_switch");
    // Verify that no OP_CONTINUE inside RunLoop is immediately preceded by OP_BREAKC
    // (the old buggy lowering that broke out of inner switch instead of the do-while loop).
    for win in res.ops.windows(2) {
        assert!(
            !(win[0] == Sm5Opcode::Breakc && win[1] == Sm5Opcode::Continue),
            "do-while continue must use header first_iter guard, not breakc+continue"
        );
    }
    assert!(spv_has_op(&res.pre_words, OP_SWITCH));
    assert!(spv_has_op(&res.opt_words, OP_SWITCH));
}

#[test]
fn entry362_function_overloading_and_out_inout_params() {
    let hlsl = r#"
        struct Lambert {
            float3 albedo;
            float ndl;
        };
        struct Pbr {
            float3 base_color;
            float roughness;
            float ndl;
        };
        struct HitInfo {
            float3 pos;
            float3 nrm;
            float2 uv;
            float t;
        };

        // Unused overload referencing t1 must be pruned by reachability!
        Texture2D<float4> tex_unused : register(t1);
        SamplerState samp_unused : register(s1);
        float4 Shade(float2 uv, float lod) {
            return tex_unused.SampleLevel(samp_unused, uv, lod);
        }

        // Overloads by arity
        float Shade(float x) { return x * 2.0f; }
        float Shade(float x, float y, float z) { return x + y + z; }

        // Overloads by parameter type
        float3 Lift(float x) { return float3(x, x, x); }
        float3 Lift(int i) { return float3(float(i), 0.0f, 0.0f); }
        float3 Lift(uint u) { return float3(0.0f, float(u), 0.0f); }
        float3 Lift(float2 v) { return float3(v, 1.0f); }
        float3 Lift(float3 v) { return v * 1.5f; }

        // Overloads by struct type
        float EvalMat(Lambert m) { return dot(m.albedo, float3(0.3f, 0.5f, 0.2f)) * m.ndl; }
        float EvalMat(Pbr m) { return dot(m.base_color, float3(0.2f, 0.7f, 0.1f)) * (1.0f - m.roughness) * m.ndl; }

        // Overloaded out/inout vector & struct helpers
        void Tweak(inout float2 v) { v = v * 2.0f + float2(0.1f, 0.2f); }
        void Tweak(inout float4 v) { v = v * 0.5f + float4(0.1f, 0.2f, 0.3f, 0.4f); }

        bool FillHit(float d, out HitInfo h) {
            if (d < 0.0f) {
                h.pos = float3(0.0f, 0.0f, 0.0f);
                h.nrm = float3(0.0f, 1.0f, 0.0f);
                h.uv = float2(0.0f, 0.0f);
                h.t = -1.0f;
                return false;
            }
            h.pos = float3(d, d * 2.0f, 0.0f);
            h.nrm = float3(0.0f, 0.0f, 1.0f);
            h.uv = float2(d, 1.0f - d);
            h.t = d;
            return true;
        }

        void RefineHit(inout HitInfo h, float3 delta) {
            h.pos += delta;
            Tweak(h.uv);
            Tweak(h.nrm.xy);
        }

        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
            float a = Shade(uv.x);
            float b = Shade(uv.x, uv.y, pos.z);

            float3 l0 = Lift(a);
            float3 l1 = Lift(3);
            float3 l2 = Lift(5u);
            float3 l3 = Lift(uv);
            float3 l4 = Lift(l0 + l1);

            Lambert lam = { l2, saturate(uv.x) };
            Pbr pbr = { l3, 0.25f, saturate(uv.y) };
            float m = EvalMat(lam) + EvalMat(pbr);

            HitInfo h;
            bool ok = FillHit(uv.x - 0.2f, h);
            RefineHit(h, l4 * 0.1f);

            float4 c = float4(h.pos * m, b + (ok ? 1.0f : 0.0f));
            Tweak(c);
            Tweak(c.rg);

            // Local array element passed as inout
            float2 arr[2] = { uv, h.uv };
            int idx = int(pos.x) & 1;
            Tweak(arr[idx]);

            return c + float4(arr[idx], 0.0f, 0.0f);
        }
    "#;

    let res = compile_full(hlsl, "PS_Main", "ps_5_0", "overloads_and_inout");
    // Arity-based reachability must exclude tex_unused (t1) and samp_unused (s1)
    assert!(
        !res.bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::TextureSrv && b.register == 1),
        "unused 2-arg Shade overload must not pull in tex_unused (t1)"
    );
    assert!(
        !res.bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::Sampler && b.register == 1),
        "unused 2-arg Shade overload must not pull in samp_unused (s1)"
    );

    // Wrong arity on user function must report X3013.
    compile_expect_err(
        r#"
            float Foo(float x) { return x; }
            float Foo(float x, float y, float z) { return x + y + z; }
            float4 main(float4 p : SV_Position) : SV_Target { return Foo(p.x, p.y); }
        "#,
        "main",
        "ps_5_0",
        "X3013",
        "overload_bad_arity",
    );
}

#[test]
fn entry362_static_const_luts_precision_and_spv_opt_preservation() {
    const LUT_VALS: [f32; 6] = [
        0.12345679_f32,
        -std::f32::consts::PI,
        1.0e-6_f32,
        65504.0_f32,
        2.7182817_f32,
        -0.33333334_f32,
    ];
    let hlsl = r#"
        static const float4 kLutF4[4] = {
            float4(0.12345679f, -3.1415927f, 1.0e-6f, 65504.0f),
            float4(2.7182817f, -0.33333334f, 0.5f, 1.0f),
            { -2.0f, 4.0f, -8.0f, 16.0f },
            float4(0.0625f, 0.125f, 0.25f, 0.75f)
        };
        static const float4 kLutUnsized[] = {
            float4(1.25f, 2.5f, 3.75f, 5.0f),
            float4(-1.25f, -2.5f, -3.75f, -5.0f)
        };
        static const int2 kOffsets[8] = {
            int2(-1, -1), int2(0, -1), int2(1, -1),
            int2(-1,  0),              int2(1,  0),
            int2(-1,  1), int2(0,  1), int2(1,  1)
        };

        Texture2D<float4> tex : register(t0);
        RWStructuredBuffer<float4> out_buf : register(u0);

        float4 VS_Main(float4 pos : POSITION, uint idx : TEXCOORD0) : SV_Position {
            uint i = idx & 3u;
            uint j = idx & 1u;
            int2 off = kOffsets[idx & 7u];
            return pos + kLutF4[i] + kLutUnsized[j] + float4(float2(off) * 0.01f, 0.0f, 0.0f);
        }

        float4 PS_Main(float4 pos : SV_Position, uint idx : TEXCOORD0) : SV_Target {
            uint i = idx & 3u;
            uint o = idx & 7u;
            float4 t = tex.Load(int3(int2(pos.xy) + kOffsets[o], 0));
            return t * kLutF4[i] + kLutUnsized[idx & 1u];
        }

        [numthreads(8, 1, 1)]
        void CS_Main(uint3 tid : SV_DispatchThreadID) {
            uint i = tid.x & 3u;
            uint o = tid.x & 7u;
            int2 off = kOffsets[o];
            out_buf[tid.x] = kLutF4[i] + kLutUnsized[tid.x & 1u] + float4(float(off.x), float(off.y), 0.0f, 0.0f);
        }
    "#;

    for (entry, target) in [
        ("VS_Main", "vs_5_1"),
        ("PS_Main", "ps_6_0"),
        ("CS_Main", "cs_6_0"),
    ] {
        let res = compile_full(hlsl, entry, target, &format!("lut_{entry}_{target}"));
        for &val in &LUT_VALS {
            let bits = val.to_bits();
            assert!(
                spv_has_scalar_const(&res.pre_words, bits),
                "[{entry}/{target}] pre-opt SPIR-V lost float constant {val} (0x{bits:08x})"
            );
            assert!(
                spv_has_scalar_const(&res.opt_words, bits),
                "[{entry}/{target}] post-opt SPIR-V lost float constant {val} (0x{bits:08x})"
            );
        }
        // Negative integer offset -1 (0xFFFF_FFFF) must survive pre- and post-spv_opt.
        let neg_one = (-1i32) as u32;
        assert!(
            spv_has_scalar_const(&res.pre_words, neg_one),
            "[{entry}/{target}] pre-opt SPIR-V lost int offset -1"
        );
        assert!(
            spv_has_scalar_const(&res.opt_words, neg_one),
            "[{entry}/{target}] post-opt SPIR-V lost int offset -1"
        );
    }
}

#[test]
fn entry362_deterministic_fuzz_2600_cbuffer_spaces_switch_overloads_luts() {
    let mut rng = Rng(0xE362_C0DE_51A7_9B23);
    let targets = [
        ("vs_5_0", 0),
        ("vs_5_1", 0),
        ("vs_6_0", 0),
        ("ps_5_0", 1),
        ("ps_5_1", 1),
        ("ps_6_0", 1),
        ("cs_5_0", 2),
        ("cs_5_1", 2),
        ("cs_6_0", 2),
    ];
    let layouts = ["row_major", "column_major", ""];
    let mat_dims = ["float3x4", "float4x3", "float4x4"];

    for case in 0..2600usize {
        let &(target, stage_kind) = rng.pick(&targets);
        let flags = if (rng.next_u64() & 1) != 0 {
            D3DCOMPILE_PACK_MATRIX_ROW_MAJOR
        } else {
            0
        };
        let sp_cb0 = rng.range(0, 4);
        let sp_cb1 = rng.range(0, 4);
        let sp_cb_arr = rng.range(0, 4);
        let sp_uav = rng.range(0, 4);
        let sp_tex = rng.range(0, 4);
        let sp_samp = rng.range(0, 4);
        let cb_arr_len = rng.range(2, 5);
        let cb_arr_pick = rng.range(0, cb_arr_len);
        let inner_arr_len = rng.range(1, 4);
        let lut_len = rng.range(2, 9);
        let off_len = rng.range(2, 7);

        let qual0 = *rng.pick(&layouts);
        let qual1 = *rng.pick(&layouts);
        let m0 = *rng.pick(&mat_dims);
        let m1 = *rng.pick(&mat_dims);
        let m0_mul = match m0 {
            "float3x4" => "mul(m0, v)",
            "float4x3" => "mul(v, m0)",
            _ => "mul(m0, v).xyz",
        };
        let m1_mul = match m1 {
            "float3x4" => "mul(v.xyz, m1)",
            "float4x3" => "mul(m1, v.xyz)",
            _ => "mul(v, m1)",
        };
        let m0_rows = if m0 == "float3x4" { 3 } else { 4 };
        let m0_row_expr = if m0 == "float4x3" {
            "float4(m0[ri], 0.0f)"
        } else {
            "m0[ri]"
        };
        let lut_elems: String = (0..lut_len)
            .map(|k| {
                let f = ((k as f32) + 0.125) * if k % 2 == 0 { 1.0 } else { -0.5 };
                format!(
                    "float4({:.6}f, {:.6}f, {:.6}f, 1.0f)",
                    f,
                    f * 0.25,
                    f + 0.0625
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let off_elems: String = (0..off_len)
            .map(|k| {
                let ox = (k as i32) - (off_len as i32 / 2);
                let oy = if k % 2 == 0 { 1 } else { -1 };
                format!("int2({ox}, {oy})")
            })
            .collect::<Vec<_>>()
            .join(", ");

        let default_pos = rng.range(0, 3);
        let fallthrough = (rng.next_u64() & 1) != 0;
        let use_dowhile = (rng.next_u64() & 1) != 0;
        let brk = if fallthrough { "" } else { "break;" };

        let switch_body = match default_pos {
            0 => format!(
                "default: acc += 5; break; case 0: case 1: acc += 1; {brk} case 2: acc += 3; break;"
            ),
            1 => format!(
                "case -1: case 0: acc += 1; {brk} default: acc += 7; {brk} case 2: acc += 9; break;"
            ),
            _ => format!(
                "case 0: acc += 2; break; case 1: case 2: acc += 4; {brk} default: acc += 6; break;"
            ),
        };

        let loop_block = if use_dowhile {
            r#"int li = 0;
                do {
                    switch (li & 3) {
                        case 0:
                            if (acc > 100) continue;
                            acc += 1;
                            break;
                        default:
                            acc += li;
                            break;
                    }
                    li += 1;
                } while (li < 4);"#
                .to_owned()
        } else {
            r#"for (int li = 0; li < 4; ++li) {
                switch (li & 3) {
                    case 1:
                        continue;
                    case 2:
                        for (int lj = 0; lj < 2; ++lj) {
                            if (lj == 1) break;
                            acc += 1;
                        }
                        break;
                    default:
                        acc += li;
                        break;
                }
            }"#
            .to_owned()
        };

        let tex_part = if stage_kind == 1 {
            format!(
                "Texture2D<float4> g_tex : register(t0, space{sp_tex});
                 SamplerState g_samp : register(s0, space{sp_samp});"
            )
        } else {
            String::new()
        };
        let tex_sample = if stage_kind == 1 {
            "g_tex.SampleLevel(g_samp, uv, 0.0f)"
        } else {
            "float4(uv, 0.0f, 1.0f)"
        };

        let entry_fn = match stage_kind {
            0 => r#"float4 EntryMain(float4 pos : POSITION, uint idx : TEXCOORD0) : SV_Position {
                    float2 uv = pos.xy * 0.1f;
                    return RunBody(pos, uv, idx);
                }"#
            .to_owned(),
            1 => format!(
                r#"float4 EntryMain(float4 pos : SV_Position, float2 uv : TEXCOORD0, uint idx : TEXCOORD1) : SV_Target {{
                    return RunBody(pos, uv, idx) + {tex_sample} * 0.1f;
                }}"#
            ),
            _ => format!(
                r#"RWStructuredBuffer<float4> g_out : register(u0, space{sp_uav});
                [numthreads(4, 1, 1)]
                void EntryMain(uint3 tid : SV_DispatchThreadID) {{
                    float4 p = float4(float(tid.x), 1.0f, 0.0f, 1.0f);
                    float2 uv = float2(0.25f, 0.75f);
                    g_out[tid.x] = RunBody(p, uv, tid.x);
                }}"#
            ),
        };

        let src = format!(
            r#"
            struct Inner {{
                float s;
                float4 v;
                float t;
            }};
            struct MatPack {{
                {qual0} {m0} m0;
                {qual1} {m1} m1;
                Inner items[{inner_arr_len}];
                float pad;
            }};
            struct Extra {{
                float4 bias;
            }};
            ConstantBuffer<MatPack> cb_p : register(b0, space{sp_cb0});
            cbuffer Aux : register(b5, space{sp_cb1}) {{
                float4 u_aux;
            }};
            ConstantBuffer<Extra> cb_arr[{cb_arr_len}] : register(b8, space{sp_cb_arr});
            {tex_part}

            static const float4 kLut[{lut_len}] = {{ {lut_elems} }};
            static const int2 kOff[{off_len}] = {{ {off_elems} }};

            struct Acc {{
                float4 col;
                float w;
            }};

            float Mix(float x) {{ return x * 0.5f; }}
            float Mix(float x, float y) {{ return x + y; }}
            float3 Mix(float3 v) {{ return v * 1.25f; }}
            float Mix(Acc a) {{ return dot(a.col, float4(0.25f, 0.25f, 0.25f, 0.25f)) + a.w; }}

            void Update(inout float2 v) {{ v += float2(0.1f, -0.1f); }}
            void Update(inout Acc a, float k) {{
                a.col += kLut[uint(k) % {lut_len}u];
                a.w += k * 0.01f;
            }}
            void MakeAcc(float4 c, out Acc a) {{
                a.col = c;
                a.w = 1.0f;
            }}

            float4 RunBody(float4 v, float2 uv, uint idx) {{
                {qual0} {m0} m0 = cb_p.m0;
                {qual1} {m1} m1 = cb_p.m1;
                float3 r0 = {m0_mul};
                float4 r1 = {m1_mul};
                uint ri = idx % {m0_rows}u;
                float4 mrow = {m0_row_expr};
                Inner it = cb_p.items[idx % {inner_arr_len}u];
                int2 off = kOff[idx % {off_len}u];
                int acc = int(idx) & 3;
                switch (acc) {{
                    {switch_body}
                }}
                {loop_block}
                Acc a;
                MakeAcc(r1 + mrow * 0.1f + cb_arr[{cb_arr_pick}].bias + u_aux, a);
                Update(uv);
                Update(a, float(acc));
                float sc = Mix(it.s) + Mix(it.t, cb_p.pad) + Mix(a);
                float3 l3 = Mix(r0);
                return a.col + float4(l3 + float3(uv, float(off.x + off.y)), sc);
            }}

            {entry_fn}
            "#
        );

        compile_full_flags(&src, "EntryMain", target, flags, &format!("fuzz_{case}"));
    }
}
