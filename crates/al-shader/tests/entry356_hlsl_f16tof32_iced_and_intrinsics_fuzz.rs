//! Entry #356: Pure-Rust HLSL `f16tof32` / `f32tof16` (unblocking Rust `iced_wgpu` DX12 shaders),
//! full standard HLSL intrinsic parity audit (`lit`, `dst`, `D3DCOLORtoUBYTE4`, split-exponent
//! `ldexp`, `frexp`, `modf`, `sinh`, `cosh`, `tanh`, `log10`, `degrees`, `radians`, `fma`, `mad`,
//! `isfinite`, `isnan`, `isinf`, `firstbitlow`, `firstbithigh`, `reversebits`, `countbits`, and
//! memory/group barriers), and 2,600 deterministic HLSL -> SM5 -> SPIR-V -> spv_opt ->
//! validate_spirv fuzz cases (strictly CPU-only).

use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_dxbc, lower_dxbc_to_spirv, parse_dxbc_container, validate_spirv,
    HlslCompileOptions, Sm5Opcode, WaveTarget,
};

const OP_CAPABILITY: u16 = 17;
const OP_EXT_INST: u16 = 12;
const OP_BIT_COUNT: u16 = 205;
const OP_BIT_REVERSE: u16 = 204;
const OP_IS_NAN: u16 = 156;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;

const CAP_FLOAT16: u32 = 9;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_S_MSB: u32 = 74;
const GLSL_FIND_U_MSB: u32 = 75;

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

fn compile_full(
    source: &str,
    entry: &str,
    target: &str,
    label: &str,
) -> (Vec<u32>, Vec<u8>, Vec<Sm5Opcode>) {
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
    let sm5 = container
        .sm5_program
        .as_ref()
        .unwrap_or_else(|| panic!("[{label}] missing parsed SM5 program"));
    let ops: Vec<Sm5Opcode> = sm5.instructions.iter().map(|i| i.opcode).collect();

    let spv = lower_dxbc_to_spirv(&container, entry, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("[{label}] lower_dxbc_to_spirv failed: {e:?}\n{source}"));

    validate_spirv(&spv.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] validate_spirv (pre-opt) failed: {e:?}\n{source}"));

    let (opt_words, _stats) = optimize_spirv_with_stats(spv.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] optimize_spirv failed: {e:?}\n{source}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] validate_spirv (post-opt) failed: {e:?}\n{source}"));

    (opt_words, dxbc, ops)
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

fn has_glsl_ext(words: &[u32], ext_id: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_EXT_INST && wc >= 5 && words[i + 4] == ext_id {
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

#[test]
fn entry356_iced_wgpu_gradient_quad_shader_vs_ps_f16tof32_end_to_end() {
    // Mirrors the exact Naga-emitted HLSL pattern from `iced_wgpu.quad.gradient.shader`
    // that previously failed in Entry #355 with:
    //   error X3004: undeclared identifier or unsupported intrinsic `f16tof32`
    let src = r#"
        cbuffer Globals : register(b0) {
            row_major float4x4 transform;
            float2 scale;
            float2 _pad;
        };

        struct VsIn {
            uint4 color_0_3 : COLOR0;
            uint4 color_4_7 : COLOR1;
            uint4 offsets_0_7 : TEXCOORD0;
            float2 direction : TEXCOORD1;
            float2 pos : POSITION0;
            float2 size : TEXCOORD2;
            float4 border_radius : TEXCOORD3;
            uint border_color : COLOR2;
            float border_width : TEXCOORD4;
            uint vid : SV_VertexID;
        };

        struct VsOut {
            float4 pos : SV_Position;
            nointerpolation uint4 color_0_3 : COLOR0;
            nointerpolation uint4 color_4_7 : COLOR1;
            nointerpolation uint4 offsets_0_7 : TEXCOORD0;
            float2 raw_pos : TEXCOORD1;
            float2 size : TEXCOORD2;
            float2 direction : TEXCOORD3;
            float4 border_radius : TEXCOORD4;
            nointerpolation float border_width : TEXCOORD5;
            nointerpolation uint border_color : COLOR2;
        };

        float2 naga_unpack2x16float(uint e) {
            return float2(f16tof32(e), f16tof32(e >> 16u));
        }

        float4 unpack_rgba_f16(uint2 packed) {
            float2 rg = naga_unpack2x16float(packed.x);
            float2 ba = naga_unpack2x16float(packed.y);
            return float4(rg.x, rg.y, ba.x, ba.y);
        }

        uint naga_pack2x16float(float2 v) {
            return f32tof16(v.x) | (f32tof16(v.y) << 16u);
        }

        VsOut vs_main(VsIn inp) {
            VsOut o;
            float2 quad_uv = float2((inp.vid & 1u) != 0u ? 1.0 : 0.0, (inp.vid & 2u) != 0u ? 1.0 : 0.0);
            float2 world = inp.pos + quad_uv * inp.size;
            o.pos = mul(transform, float4(world * scale, 0.0, 1.0));
            o.color_0_3 = inp.color_0_3;
            o.color_4_7 = inp.color_4_7;
            o.offsets_0_7 = inp.offsets_0_7;
            o.raw_pos = world;
            o.size = inp.size;
            o.direction = inp.direction;
            o.border_radius = inp.border_radius;
            o.border_width = inp.border_width;
            o.border_color = inp.border_color;
            return o;
        }

        float4 ps_main(VsOut inp) : SV_Target0 {
            float2 dir = normalize(inp.direction + float2(1e-5, 0.0));
            float2 local = (inp.raw_pos - inp.size * 0.5) / max(inp.size, float2(1.0, 1.0));
            float t = saturate(dot(local, dir) + 0.5);

            float2 off01 = naga_unpack2x16float(inp.offsets_0_7.x);
            float2 off23 = naga_unpack2x16float(inp.offsets_0_7.y);
            float4 c0 = unpack_rgba_f16(inp.color_0_3.xy);
            float4 c1 = unpack_rgba_f16(inp.color_0_3.zw);
            float4 c2 = unpack_rgba_f16(inp.color_4_7.xy);
            float4 c3 = unpack_rgba_f16(inp.color_4_7.zw);

            float s01 = saturate((t - off01.x) / max(off01.y - off01.x, 1e-4));
            float s12 = saturate((t - off01.y) / max(off23.x - off01.y, 1e-4));
            float s23 = saturate((t - off23.x) / max(off23.y - off23.x, 1e-4));

            float4 grad = lerp(c0, c1, s01);
            grad = lerp(grad, c2, s12);
            grad = lerp(grad, c3, s23);

            // Roundtrip through f32tof16 -> f16tof32 to verify border blending path too.
            uint b_rg = naga_pack2x16float(grad.rg);
            float2 b_unpacked = naga_unpack2x16float(b_rg);
            float border_mix = saturate(inp.border_width * 0.25);
            float4 bc = float4(b_unpacked.x, b_unpacked.y, f16tof32(inp.border_color), 1.0);
            return lerp(grad, bc, border_mix);
        }
    "#;

    let (vs_spv, _vs_dxbc, _vs_ops) =
        compile_full(src, "vs_main", "vs_5_0", "entry356_iced_gradient_vs");
    assert!(
        !has_capability(&vs_spv, CAP_FLOAT16),
        "VS must not require Float16 capability"
    );

    let (ps_spv, _ps_dxbc, ps_ops) =
        compile_full(src, "ps_main", "ps_5_0", "entry356_iced_gradient_ps");
    assert!(
        ps_ops.contains(&Sm5Opcode::F16tof32),
        "PS SM5 must emit F16tof32 (0x83)"
    );
    assert!(
        ps_ops.contains(&Sm5Opcode::F32tof16),
        "PS SM5 must emit F32tof16 (0x82)"
    );
    assert!(
        has_glsl_ext(&ps_spv, GLSL_UNPACK_HALF_2X16),
        "PS SPIR-V must emit GLSL.std.450 UnpackHalf2x16"
    );
    assert!(
        has_glsl_ext(&ps_spv, GLSL_PACK_HALF_2X16),
        "PS SPIR-V must emit GLSL.std.450 PackHalf2x16"
    );
    assert!(
        !has_capability(&ps_spv, CAP_FLOAT16),
        "PS SPIR-V must not require Float16 capability (must run on all Vulkan 1.1+ GPUs)"
    );
}

#[test]
fn entry356_f16tof32_and_f32tof16_scalar_and_vectors_and_diagnostics() {
    let src = r#"
        cbuffer Params : register(b0) {
            uint4 u_in;
            float4 f_in;
            int4 i_in;
        };

        float4 ps_main() : SV_Target0 {
            // Scalar (uint, signed int literal, float)
            float s1 = f16tof32(u_in.x);
            float s2 = f16tof32(0x3C00);
            uint p1 = f32tof16(f_in.x);
            float rt1 = f16tof32(p1);

            // Vector 2, 3, 4
            float2 v2 = f16tof32(u_in.xy);
            uint2 p2 = f32tof16(v2 + f_in.xy);
            float3 v3 = f16tof32(u_in.xyz ^ p2.xyx);
            uint3 p3 = f32tof16(v3);
            float4 v4 = f16tof32(u_in);
            uint4 p4 = f32tof16(f_in + float4(i_in));

            // Sparse swizzle assignment + implicit int -> uint / int -> float
            float4 res = v4;
            res.yw = f16tof32(i_in.yw);
            res.xz += f16tof32(p4.xz);
            res += float4(s1 + s2 + rt1, v2.x, v3.z, float(p3.y));
            return res;
        }
    "#;

    let (spv, _dxbc, ops) = compile_full(src, "ps_main", "ps_5_0", "entry356_f16_vecs");
    let f16_cnt = ops.iter().filter(|&&o| o == Sm5Opcode::F16tof32).count();
    let f32_cnt = ops.iter().filter(|&&o| o == Sm5Opcode::F32tof16).count();
    assert!(
        f16_cnt >= 6,
        "expected >= 6 F16tof32 ops in SM5, got {f16_cnt}"
    );
    assert!(
        f32_cnt >= 4,
        "expected >= 4 F32tof16 ops in SM5, got {f32_cnt}"
    );
    assert!(has_glsl_ext(&spv, GLSL_UNPACK_HALF_2X16));
    assert!(has_glsl_ext(&spv, GLSL_PACK_HALF_2X16));
    assert!(!has_capability(&spv, CAP_FLOAT16));

    // Diagnostics: wrong arity (X3013) and non-scalar/vector type (X3017).
    let opts = HlslCompileOptions {
        source_name: "diag.hlsl",
        entry_point: "ps_main",
        target: "ps_5_0",
        defines: &[],
        flags: 0,
    };
    let bad_arity = "float4 ps_main() : SV_Target0 { return f16tof32(1u, 2u).xxxx; }";
    let err = compile_hlsl_to_dxbc(bad_arity, &opts).expect_err("bad arity must fail");
    assert!(err.message.contains("X3013"), "unexpected error: {err}");

    let bad_arity2 = "float4 ps_main() : SV_Target0 { return float(f32tof16(1.0, 2.0)).xxxx; }";
    let err = compile_hlsl_to_dxbc(bad_arity2, &opts).expect_err("bad arity must fail");
    assert!(err.message.contains("X3013"), "unexpected error: {err}");

    let bad_ty = r#"
        cbuffer C : register(b0) { float4x4 m; };
        float4 ps_main() : SV_Target0 { return f16tof32(m).xxxx; }
    "#;
    let err = compile_hlsl_to_dxbc(bad_ty, &opts).expect_err("matrix input must fail");
    assert!(err.message.contains("X3017"), "unexpected error: {err}");

    let bad_ty2 = r#"
        struct S { float x; };
        float4 ps_main() : SV_Target0 { S s; s.x = 1.0; return float(f32tof16(s)).xxxx; }
    "#;
    let err = compile_hlsl_to_dxbc(bad_ty2, &opts).expect_err("struct input must fail");
    assert!(err.message.contains("X3017"), "unexpected error: {err}");
}

#[test]
fn entry356_audited_math_trig_hyperbolic_specialfloat_intrinsics() {
    let src = r#"
        cbuffer Params : register(b0) {
            float4 a;
            float4 b;
            int4 e;
        };

        float4 ps_main(float4 pos : SV_Position) : SV_Target0 {
            // ldexp (scalar + vector + boundary exponent e=128)
            float ld_boundary = ldexp(0.5, 128.0);
            float4 ld_vec = ldexp(a, e);

            // frexp (scalar + vector, int & float out params)
            int fe_s = 0;
            float fm_s = frexp(a.x, fe_s);
            float4 fe_v = 0.0;
            float4 fm_v = frexp(a, fe_v);

            // modf (scalar + vector)
            float mi_s = 0.0;
            float mf_s = modf(a.y, mi_s);
            float4 mi_v = 0.0;
            float4 mf_v = modf(b, mi_v);

            // hyperbolic + log10 + degrees/radians + fma/mad
            float4 h = sinh(a) + cosh(b) - tanh(a + b);
            float l10 = log10(max(abs(a.x), 1e-4));
            float4 deg = degrees(radians(a));
            float4 fm = fma(a, b, deg) + mad(b, a, mf_v);

            // isnan, isinf, isfinite (scalar + vector)
            float flags = (isnan(a.x) ? 1.0 : 0.0)
                + (isinf(b.y) ? 2.0 : 0.0)
                + (isfinite(ld_boundary) ? 4.0 : 0.0);
            bool4 nan_v = isnan(h);
            bool4 inf_v = isinf(ld_vec);
            bool4 fin_v = isfinite(fm);
            float4 mask_f = float4(
                (nan_v.x || inf_v.x || fin_v.x) ? 1.0 : 0.0,
                (nan_v.y || inf_v.y || fin_v.y) ? 1.0 : 0.0,
                (nan_v.z || inf_v.z || fin_v.z) ? 1.0 : 0.0,
                (nan_v.w || inf_v.w || fin_v.w) ? 1.0 : 0.0
            );

            return fm + fm_v + fe_v * 0.01 + mi_v * 0.01
                + float4(fm_s + float(fe_s) + mf_s + mi_s, l10, flags, ld_boundary)
                + mask_f;
        }
    "#;

    let (spv, _dxbc, ops) = compile_full(src, "ps_main", "ps_5_0", "entry356_audited_math");
    let exp_cnt = ops.iter().filter(|&&o| o == Sm5Opcode::Exp).count();
    // 2x ldexp * 2 split OP_EXP + sinh/cosh/tanh + pow/etc.
    assert!(
        exp_cnt >= 6,
        "expected split-exponent ldexp to emit multiple OP_EXP ops, got {exp_cnt}"
    );
    assert!(
        count_opcode(&spv, OP_F_UNORD_NOT_EQUAL) > 0 || count_opcode(&spv, OP_IS_NAN) > 0,
        "expected unordered float inequality for isnan"
    );
}

#[test]
fn entry356_lit_dst_d3dcolortoubyte4_and_sm5_bitops() {
    let src = r#"
        cbuffer Params : register(b0) {
            float4 v0;
            float4 v1;
            uint4 u0;
            int4 s0;
        };

        float4 ps_main() : SV_Target0 {
            float4 lres = lit(v0.x, v0.y, v0.z);
            float4 dres = dst(v0, v1);
            int4 c_ub4 = D3DCOLORtoUBYTE4(saturate(v0));

            // Signed + unsigned scalar & vector bitops
            uint fbl_u1 = firstbitlow(u0.x);
            uint fbl_s1 = firstbitlow(s0.x);
            uint4 fbl_u4 = firstbitlow(u0);
            uint4 fbl_s4 = firstbitlow(s0);

            uint fbh_u1 = firstbithigh(u0.x);
            uint fbh_s1 = firstbithigh(s0.x);
            uint4 fbh_u4 = firstbithigh(u0);
            uint4 fbh_s4 = firstbithigh(s0);

            uint rev_u1 = reversebits(u0.x);
            uint4 rev_s4 = reversebits(s0);
            uint cnt_u1 = countbits(u0.x);
            uint4 cnt_s4 = countbits(s0);

            uint4 acc = fbl_u4 + fbl_s4 + fbh_u4 + fbh_s4 + rev_s4 + cnt_s4;
            acc.x += fbl_u1 + fbl_s1 + fbh_u1 + fbh_s1 + rev_u1 + cnt_u1;
            return lres + dres + float4(c_ub4) * 0.00390625 + float4(acc) * 0.01;
        }
    "#;

    let (spv, _dxbc, ops) = compile_full(src, "ps_main", "ps_5_0", "entry356_lit_dst_bitops");
    assert!(ops.contains(&Sm5Opcode::FirstbitLo));
    assert!(ops.contains(&Sm5Opcode::FirstbitHi));
    assert!(ops.contains(&Sm5Opcode::FirstbitShi));
    assert!(ops.contains(&Sm5Opcode::Bfrev));
    assert!(ops.contains(&Sm5Opcode::Countbits));
    assert!(has_glsl_ext(&spv, GLSL_FIND_I_LSB));
    assert!(has_glsl_ext(&spv, GLSL_FIND_U_MSB));
    assert!(has_glsl_ext(&spv, GLSL_FIND_S_MSB));
    assert!(count_opcode(&spv, OP_BIT_REVERSE) > 0);
    assert!(count_opcode(&spv, OP_BIT_COUNT) > 0);
}

#[test]
fn entry356_all_memory_and_group_barriers_cs() {
    let src = r#"
        RWStructuredBuffer<uint> out_buf : register(u0);
        groupshared uint s_vals[64];

        [numthreads(64, 1, 1)]
        void cs_main(uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
            s_vals[gidx] = tid.x;
            GroupMemoryBarrier();
            GroupMemoryBarrierWithGroupSync();
            out_buf[tid.x] = f32tof16(f16tof32(s_vals[gidx] ^ 0x3C00u));
            DeviceMemoryBarrier();
            DeviceMemoryBarrierWithGroupSync();
            AllMemoryBarrier();
            AllMemoryBarrierWithGroupSync();
            out_buf[tid.x] += countbits(reversebits(s_vals[63u - gidx]));
        }
    "#;

    let (spv, _dxbc, ops) = compile_full(src, "cs_main", "cs_5_0", "entry356_barriers_cs");
    let sync_cnt = ops.iter().filter(|&&o| o == Sm5Opcode::Sync).count();
    assert_eq!(sync_cnt, 6, "expected 6 SM5 sync instructions");
    assert_eq!(
        count_opcode(&spv, OP_MEMORY_BARRIER),
        3,
        "expected 3 OpMemoryBarrier (Group/Device/All without sync)"
    );
    assert_eq!(
        count_opcode(&spv, OP_CONTROL_BARRIER),
        3,
        "expected 3 OpControlBarrier (*WithGroupSync)"
    );
    assert!(ops.contains(&Sm5Opcode::F16tof32));
    assert!(ops.contains(&Sm5Opcode::F32tof16));
    assert!(!has_capability(&spv, CAP_FLOAT16));
}

#[test]
fn entry356_deterministic_fuzz_2600_hlsl_f16_and_intrinsics() {
    let mut rng = Rng(0x356E_F16A_1C3D_2026);
    let stages = ["vs_5_0", "ps_5_0", "cs_5_0"];
    let math_unaries = [
        "sinh", "cosh", "tanh", "log10", "degrees", "radians", "sqrt", "rsqrt", "rcp", "exp",
        "exp2", "log", "log2", "frac", "floor", "ceil", "round", "trunc", "sin", "cos", "tan",
        "asin", "acos", "atan", "saturate", "abs",
    ];
    let bit_unaries = ["firstbitlow", "firstbithigh", "reversebits", "countbits"];
    let barriers = [
        "GroupMemoryBarrier()",
        "GroupMemoryBarrierWithGroupSync()",
        "DeviceMemoryBarrier()",
        "DeviceMemoryBarrierWithGroupSync()",
        "AllMemoryBarrier()",
        "AllMemoryBarrierWithGroupSync()",
    ];
    let f16_dims = [1usize, 2, 3, 4];

    for case_idx in 0..2600usize {
        let stage = *rng.pick(&stages);
        let dim = *rng.pick(&f16_dims);
        let un_a = *rng.pick(&math_unaries);
        let un_b = *rng.pick(&math_unaries);
        let bit_a = *rng.pick(&bit_unaries);
        let bit_b = *rng.pick(&bit_unaries);
        let use_signed_bits = (rng.next_u64() & 1) == 0;
        let use_lit = (rng.next_u64() & 1) == 0;
        let use_dst = (rng.next_u64() & 1) == 0;
        let use_d3dcolor = (rng.next_u64() & 1) == 0;
        let use_special = (rng.next_u64() & 1) == 0;
        let use_ldexp_frexp = (rng.next_u64() & 1) == 0;
        let use_branch = (rng.next_u64() & 1) == 0;
        let barrier = *rng.pick(&barriers);
        let exp_lit = rng.range(0, 140) as i32 - 12;

        let (ft, ut, it, swz) = match dim {
            1 => ("float", "uint", "int", ".x"),
            2 => ("float2", "uint2", "int2", ".xy"),
            3 => ("float3", "uint3", "int3", ".xyz"),
            _ => ("float4", "uint4", "int4", ".xyzw"),
        };
        let to_f4 = match dim {
            1 => "float4(val, val, val, 1.0)",
            2 => "float4(val, val)",
            3 => "float4(val, 1.0)",
            _ => "val",
        };
        let bit_arg_ty = if use_signed_bits { it } else { ut };
        let bit_src = if use_signed_bits {
            format!("i_in{swz}")
        } else {
            format!("u_in{swz}")
        };

        let mut body = String::new();
        body.push_str(&format!(
            "    {ut} pk = f32tof16(f_in{swz});\n    {ft} up = f16tof32(pk ^ u_in{swz});\n    {ft} up2 = f16tof32(pk >> 16u);\n    {ft} val = {un_a}(up + up2 * 0.25) + {un_b}(f_in{swz}) * 0.125;\n"
        ));
        body.push_str(&format!(
            "    {bit_arg_ty} b_in = {bit_src};\n    {ut} b_res = {bit_a}(b_in) + {bit_b}(pk);\n    val += ({ft})(b_res) * 0.01;\n"
        ));
        body.push_str(&format!(
            "    val = fma(val, ({ft})(1.0 + 0.05), mad(f_in{swz}, ({ft})(0.5), up));\n"
        ));
        if use_ldexp_frexp {
            body.push_str(&format!(
                "    {it} fx_e = ({it})0;\n    {ft} fx_m = frexp(val, fx_e);\n    {ft} ld_v = ldexp(fx_m, ({ft})({exp_lit}.0));\n    {ft} mf_i = ({ft})0;\n    {ft} mf_f = modf(ld_v, mf_i);\n    val += fx_m + mf_f + ({ft})(fx_e) * 0.001;\n"
            ));
        }
        if use_special {
            body.push_str(&format!(
                "    val = any(isnan(val)) ? ({ft})(0.0) : val;\n    val = all(isfinite(val)) ? val : ({ft})(1.0);\n    val = any(isinf(val)) ? ({ft})(-1.0) : val;\n"
            ));
        }
        let mut f4_expr = format!("    float4 out4 = {to_f4};\n");
        if use_lit {
            f4_expr.push_str("    out4 += lit(f_in.x, f_in.y, max(f_in.z, 1.0));\n");
        }
        if use_dst {
            f4_expr.push_str("    out4 += dst(out4, f_in);\n");
        }
        if use_d3dcolor {
            f4_expr
                .push_str("    out4 += float4(D3DCOLORtoUBYTE4(saturate(out4))) * 0.00390625;\n");
        }
        if use_branch {
            f4_expr.push_str("    if (u_in.x > 4u) { out4.xy = float2(f16tof32(u_in.y), f16tof32(f32tof16(out4.z))); }\n");
        }
        body.push_str(&f4_expr);

        let src = match stage {
            "vs_5_0" => format!(
                r#"
                cbuffer Cb : register(b0) {{ float4 f_in; uint4 u_in; int4 i_in; }};
                struct VsOut {{ float4 pos : SV_Position; float4 col : COLOR0; }};
                VsOut main(uint vid : SV_VertexID) {{
                {body}
                    VsOut o;
                    o.pos = out4 + float4(float(vid), 0.0, 0.0, 1.0);
                    o.col = out4;
                    return o;
                }}
                "#
            ),
            "ps_5_0" => format!(
                r#"
                cbuffer Cb : register(b0) {{ float4 f_in; uint4 u_in; int4 i_in; }};
                float4 main(float4 pos : SV_Position) : SV_Target0 {{
                {body}
                    return out4 + pos * 0.001;
                }}
                "#
            ),
            _ => format!(
                r#"
                cbuffer Cb : register(b0) {{ float4 f_in; uint4 u_in; int4 i_in; }};
                RWStructuredBuffer<float4> out_buf : register(u0);
                groupshared uint s_tmp[16];
                [numthreads(16, 1, 1)]
                void main(uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {{
                    s_tmp[gidx] = u_in.x ^ dtid.x;
                    {barrier};
                {body}
                    out_buf[dtid.x] = out4 + float4(f16tof32(s_tmp[gidx]), 0.0, 0.0, 0.0);
                }}
                "#
            ),
        };

        let label = format!("entry356_fuzz_{case_idx}_{stage}_d{dim}");
        let (spv, _dxbc, ops) = compile_full(&src, "main", stage, &label);
        assert!(
            ops.contains(&Sm5Opcode::F16tof32),
            "[{label}] missing SM5 F16tof32"
        );
        assert!(
            ops.contains(&Sm5Opcode::F32tof16),
            "[{label}] missing SM5 F32tof16"
        );
        assert!(
            !has_capability(&spv, CAP_FLOAT16),
            "[{label}] must not require Float16 capability"
        );
    }
}
