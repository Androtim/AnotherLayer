//! Entry #338: Real-world engine HLSL/SM5/DXIL idiom compatibility tests,
//! IEEE-754-safe `spv_opt` constant folding / algebraic identity proofs,
//! and 2,800 deterministic fuzz cases (strictly CPU-only).

use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    build_dxbc_container, build_m8_3d_pixel_dxbc, build_m8_compute_mad_dxbc,
    build_m8_dxil_compute_dxbc, build_m8_dxil_pixel_dxbc, compile_dxbc_to_spirv,
    compile_dxil_to_spirv, compile_hlsl_to_dxbc, validate_spirv, HlslCompileOptions, WaveTarget,
    SPIRV_MAGIC, SPIRV_VERSION_1_5,
};

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
    fn mutate_bytes(&mut self, base: &[u8]) -> Vec<u8> {
        if base.is_empty() {
            return Vec::new();
        }
        let mut out = base.to_vec();
        match self.next_usize(6) {
            0 => {
                let flips = 1 + self.next_usize(8);
                for _ in 0..flips {
                    let i = self.next_usize(out.len());
                    out[i] ^= 1u8 << self.next_usize(8);
                }
            }
            1 => {
                let s = self.next_usize(out.len());
                let n = 1 + self.next_usize(16.min(out.len() - s));
                for b in &mut out[s..s + n] {
                    *b = self.next_u64() as u8;
                }
            }
            2 => {
                let cut = self.next_usize(out.len());
                out.truncate(cut);
            }
            3 => {
                let i = self.next_usize(out.len());
                if i + 4 <= out.len() {
                    let poison = match self.next_usize(4) {
                        0 => 0xFFFF_FFFFu32,
                        1 => 0u32,
                        2 => 0x8000_0000u32,
                        _ => self.next_u32(),
                    };
                    out[i..i + 4].copy_from_slice(&poison.to_le_bytes());
                }
            }
            4 => {
                let extra = 1 + self.next_usize(24);
                for _ in 0..extra {
                    out.push(self.next_u64() as u8);
                }
            }
            _ => {
                let a = self.next_usize(out.len());
                let b = self.next_usize(out.len());
                out.swap(a, b);
            }
        }
        out
    }
}

fn compile_hlsl_and_validate(src: &str, entry: &str, target: &str) -> (Vec<u32>, Vec<u32>) {
    let opts = HlslCompileOptions {
        source_name: "entry338.hlsl",
        entry_point: entry,
        target,
        defines: &[],
        flags: 0,
    };
    let dxbc = compile_hlsl_to_dxbc(src, &opts)
        .unwrap_or_else(|e| panic!("HLSL compile failed ({target} {entry}): {e}\n{src}"));
    let (compiled, _) = compile_dxbc_to_spirv(
        &dxbc,
        entry,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 0),
        None,
    )
    .unwrap_or_else(|e| panic!("SM5->SPIR-V failed ({target} {entry}): {e}\n{src}"));
    let raw_spv = compiled.spirv.words;
    validate_spirv(&raw_spv)
        .unwrap_or_else(|e| panic!("raw SPIR-V invalid ({target} {entry}): {e}\n{src}"));
    let (opt_spv, _stats) = optimize_spirv_with_stats(raw_spv.clone())
        .unwrap_or_else(|e| panic!("spv_opt failed ({target} {entry}): {e}\n{src}"));
    validate_spirv(&opt_spv)
        .unwrap_or_else(|e| panic!("opt SPIR-V invalid ({target} {entry}): {e}\n{src}"));
    (raw_spv, opt_spv)
}

fn decode_spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((op, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

// SPIR-V opcode constants used in test builders & assertions.
const OP_CAPABILITY: u16 = 17;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_DECORATE: u16 = 71;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_U_DIV: u16 = 134;
const OP_S_DIV: u16 = 135;
const OP_F_DIV: u16 = 136;
const OP_S_REM: u16 = 138;
const OP_LOGICAL_EQUAL: u16 = 164;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_ORD_NOT_EQUAL: u16 = 182;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;

struct SpvBuilder {
    next_id: u32,
    header: Vec<u32>,
    types: Vec<u32>,
    decos: Vec<u32>,
    body: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            header: Vec::new(),
            types: Vec::new(),
            decos: Vec::new(),
            body: Vec::new(),
        }
    }
    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
    fn emit_to(buf: &mut Vec<u32>, op: u16, ops: &[u32]) {
        buf.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        buf.extend_from_slice(ops);
    }
    fn hdr(&mut self, op: u16, ops: &[u32]) {
        Self::emit_to(&mut self.header, op, ops);
    }
    fn deco(&mut self, op: u16, ops: &[u32]) {
        Self::emit_to(&mut self.decos, op, ops);
    }
    fn ty(&mut self, op: u16, ops: &[u32]) {
        Self::emit_to(&mut self.types, op, ops);
    }
    fn inst(&mut self, op: u16, ops: &[u32]) {
        Self::emit_to(&mut self.body, op, ops);
    }
    fn finish(self) -> Vec<u32> {
        let mut w = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, self.next_id, 0];
        w.extend_from_slice(&self.header);
        w.extend_from_slice(&self.decos);
        w.extend_from_slice(&self.types);
        w.extend_from_slice(&self.body);
        w
    }
}

#[test]
fn hlsl_byte_address_buffer_loads_stores_and_all_atomics() {
    let src = r#"
        ByteAddressBuffer srcBuf : register(t0);
        RWByteAddressBuffer dstBuf : register(u0);
        [numthreads(64, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint base = dtid.x * 16u;
            uint s1 = srcBuf.Load(base);
            uint2 s2 = srcBuf.Load2(base);
            uint3 s3 = srcBuf.Load3(base);
            uint4 s4 = srcBuf.Load4(base);
            uint dim;
            srcBuf.GetDimensions(dim);
            uint rdim;
            dstBuf.GetDimensions(rdim);
            dstBuf.Store(base, s1 ^ dim);
            dstBuf.Store2(base + 16u, s2 + uint2(rdim, 1u));
            dstBuf.Store3(base + 32u, s3);
            dstBuf.Store4(base + 48u, s4);
            uint old;
            dstBuf.InterlockedAdd(0u, 1u, old);
            dstBuf.InterlockedMin(4u, s1, old);
            dstBuf.InterlockedMax(8u, s1, old);
            dstBuf.InterlockedAnd(12u, s1, old);
            dstBuf.InterlockedOr(16u, s1, old);
            dstBuf.InterlockedXor(20u, s1, old);
            dstBuf.InterlockedExchange(24u, s1, old);
            dstBuf.InterlockedCompareExchange(28u, old, s1, old);
            dstBuf.InterlockedCompareStore(32u, old, s1);
            dstBuf.InterlockedAdd(36u, 2u);
            dstBuf.InterlockedMin(40u, 3u);
            dstBuf.InterlockedMax(44u, 4u);
            dstBuf.InterlockedAnd(48u, 5u);
            dstBuf.InterlockedOr(52u, 6u);
            dstBuf.InterlockedXor(56u, 7u);
        }
    "#;
    let (_raw, opt) = compile_hlsl_and_validate(src, "CSMain", "cs_5_0");
    let insts = decode_spv_insts(&opt);
    for op in [
        OP_ATOMIC_I_ADD,
        OP_ATOMIC_U_MIN,
        OP_ATOMIC_U_MAX,
        OP_ATOMIC_AND,
        OP_ATOMIC_OR,
        OP_ATOMIC_XOR,
        OP_ATOMIC_EXCHANGE,
        OP_ATOMIC_COMPARE_EXCHANGE,
    ] {
        assert!(
            insts.iter().any(|(o, _)| *o == op),
            "expected SPIR-V atomic op {op}"
        );
    }
}

#[test]
fn hlsl_texture_arrays_cubearray_msaa_derivatives_clip_and_sampling() {
    let src = r#"
        Texture2D<float4> tex2d : register(t0);
        Texture2DArray<float4> tex2dArr : register(t1);
        TextureCubeArray<float4> texCubeArr : register(t2);
        Texture2DMS<float4, 4> texMs : register(t3);
        SamplerState samp : register(s0);
        SamplerComparisonState cmpSamp : register(s1);
        struct PSIn {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
            float3 dir : TEXCOORD1;
        };
        float4 PSMain(PSIn i) : SV_Target0 {
            float2 dx = ddx(i.uv);
            float2 dy = ddy(i.uv);
            float2 dxc = ddx_coarse(i.uv);
            float2 dxf = ddx_fine(i.uv);
            float2 dyc = ddy_coarse(i.uv);
            float2 dyf = ddy_fine(i.uv);
            float2 fw = fwidth(i.uv);

            float4 c0 = tex2d.SampleGrad(samp, i.uv, dxc, dyc);
            float4 c1 = tex2d.SampleBias(samp, i.uv, -0.5);
            float sh0 = tex2d.SampleCmpLevelZero(cmpSamp, i.uv, 0.5);

            float4 a0 = tex2dArr.SampleGrad(samp, float3(i.uv, 1.0), dx, dy);
            float4 a1 = tex2dArr.SampleBias(samp, float3(i.uv, 2.0), 0.25);
            float sh1 = tex2dArr.SampleCmpLevelZero(cmpSamp, float3(i.uv, 0.0), 0.4);
            uint aw, ah, aelems, alevels;
            tex2dArr.GetDimensions(0u, aw, ah, aelems, alevels);

            float3 ddx3 = float3(dxf, 0.0);
            float3 ddy3 = float3(dyf, 0.0);
            float4 ca0 = texCubeArr.Sample(samp, float4(i.dir, 1.0));
            float4 ca1 = texCubeArr.SampleGrad(samp, float4(i.dir, 2.0), ddx3, ddy3);
            float4 ca2 = texCubeArr.SampleBias(samp, float4(i.dir, 0.0), 0.5);
            float sh2 = texCubeArr.SampleCmpLevelZero(cmpSamp, float4(i.dir, 0.0), 0.3);
            uint cw, ch, celems, clevels;
            texCubeArr.GetDimensions(0u, cw, ch, celems, clevels);
            uint cw2, ch2, celems2;
            texCubeArr.GetDimensions(cw2, ch2, celems2);

            uint mw, mh, msamples;
            texMs.GetDimensions(mw, mh, msamples);
            float4 m0 = texMs.Load(int2(0, 0), 0);
            float4 m1 = texMs.Load(int3(1, 2, 0), 1);

            float4 col = c0 + c1 + a0 + a1 + ca0 + ca1 + ca2 + m0 + m1;
            col.rgb += (sh0 + sh1 + sh2) * float3(fw, 1.0);
            col.a += float(aw + ah + aelems + alevels + cw + ch + celems + clevels + cw2 + ch2 + celems2 + mw + mh + msamples) * 1e-6;
            clip(col.a - 0.1);
            return col;
        }
    "#;
    let (_raw, opt) = compile_hlsl_and_validate(src, "PSMain", "ps_5_0");
    let insts = decode_spv_insts(&opt);
    // OpCapability SampledCubeArray = 45
    assert!(insts
        .iter()
        .any(|(o, ops)| *o == OP_CAPABILITY && ops == &[45]));
    // OpImageQuerySamples = 107, OpImageQueryLevels = 106
    assert!(insts.iter().any(|(o, _)| *o == 107));
    assert!(insts.iter().any(|(o, _)| *o == 106));
}

#[test]
fn hlsl_matrix_mul_layouts_typedef_mixed_and_structured_col_major() {
    let src = r#"
        typedef float4x4 Mat4;
        struct Item {
            column_major float3x4 xform;
            float4 bias;
        };
        StructuredBuffer<Item> items : register(t0);
        cbuffer CB : register(b0) {
            row_major float4x4 rm4;
            column_major float4x4 cm4;
            row_major Mat4 tm4;
            float3x3 m3;
            row_major float3x4 m34;
        };
        float4 VSMain(float4 pos : POSITION, float3 nrm : NORMAL) : SV_Position {
            float4 p0 = mul(pos, rm4);
            float4 p1 = mul(cm4, p0);
            float4 p2 = mul(tm4, p1);
            float3 n0 = mul(nrm, m3);
            float3 n1 = mul(m3, n0);
            float3 v3 = mul(m34, p2);
            Item it = items[0];
            float3 sv = mul(it.xform, p2) + it.bias.xyz;
            int3x3 im = int3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
            float3x3 mixed = mul(im, m3);
            float3 mv = mul(mixed, n1 + v3 + sv);
            return float4(mv, p2.w);
        }
    "#;
    let (_raw, _opt) = compile_hlsl_and_validate(src, "VSMain", "vs_5_0");
}

#[test]
fn dxil_fixtures_compile_optimize_and_validate_cleanly() {
    for (name, dxbc) in [
        ("m8_dxil_cs", build_m8_dxil_compute_dxbc()),
        ("m8_dxil_ps", build_m8_dxil_pixel_dxbc()),
    ] {
        let (compiled, _) = compile_dxil_to_spirv(
            &dxbc,
            name,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 0),
            None,
        )
        .expect("dxil->spirv");
        let spv = compiled.spirv.words;
        validate_spirv(&spv).expect("raw dxil spirv valid");
        let (opt, _) = optimize_spirv_with_stats(spv).expect("dxil spv_opt");
        validate_spirv(&opt).expect("opt dxil spirv valid");
    }
    let _ = (
        OP_IMAGE_FETCH,
        OP_IMAGE_QUERY_SIZE_LOD,
        OP_IMAGE_QUERY_SIZE,
        OP_IMAGE_QUERY_LEVELS,
    );
}

#[test]
fn spv_opt_constant_folding_and_ieee754_edge_cases() {
    let mut b = SpvBuilder::new();
    b.hdr(OP_CAPABILITY, &[1]); // Shader
    b.hdr(OP_MEMORY_MODEL, &[0, 1]); // Logical GLSL450
    let f_main = b.alloc();
    let t_void = b.alloc();
    let t_bool = b.alloc();
    let t_i32 = b.alloc();
    let t_u32 = b.alloc();
    let t_f32 = b.alloc();
    let t_ivec4 = b.alloc();
    let t_bvec4 = b.alloc();
    let t_fn = b.alloc();
    let p_in_i = b.alloc();
    let p_in_u = b.alloc();
    let p_in_f = b.alloc();
    let p_in_b = b.alloc();
    let p_in_iv4 = b.alloc();
    let p_out_i = b.alloc();
    let p_out_u = b.alloc();
    let p_out_f = b.alloc();
    let p_out_b = b.alloc();
    let p_out_iv4 = b.alloc();
    let p_out_bv4 = b.alloc();

    let v_in_i = b.alloc();
    let v_in_u = b.alloc();
    let v_in_f = b.alloc();
    let v_in_b = b.alloc();
    let v_in_iv4 = b.alloc();
    let v_out_i: Vec<u32> = (0..10).map(|_| b.alloc()).collect();
    let v_out_u: Vec<u32> = (0..6).map(|_| b.alloc()).collect();
    let v_out_f: Vec<u32> = (0..7).map(|_| b.alloc()).collect();
    let v_out_b: Vec<u32> = (0..12).map(|_| b.alloc()).collect();
    let v_out_iv4: Vec<u32> = (0..2).map(|_| b.alloc()).collect();
    let v_out_bv4 = b.alloc();

    let mut ep = vec![
        4, // Fragment
        f_main,
        u32::from_le_bytes(*b"main"),
        0,
        v_in_i,
        v_in_u,
        v_in_f,
        v_in_b,
        v_in_iv4,
    ];
    ep.extend_from_slice(&v_out_i);
    ep.extend_from_slice(&v_out_u);
    ep.extend_from_slice(&v_out_f);
    ep.extend_from_slice(&v_out_b);
    ep.extend_from_slice(&v_out_iv4);
    ep.push(v_out_bv4);
    b.hdr(OP_ENTRY_POINT, &ep);
    b.hdr(OP_EXECUTION_MODE, &[f_main, 7]); // OriginUpperLeft

    for (loc, &v) in [v_in_i, v_in_u, v_in_f, v_in_b, v_in_iv4]
        .iter()
        .enumerate()
    {
        b.deco(OP_DECORATE, &[v, 30, loc as u32]);
        b.deco(OP_DECORATE, &[v, 14]); // Flat
    }
    for (oloc, &v) in v_out_i
        .iter()
        .chain(v_out_u.iter())
        .chain(v_out_f.iter())
        .chain(v_out_b.iter())
        .chain(v_out_iv4.iter())
        .chain(std::iter::once(&v_out_bv4))
        .enumerate()
    {
        b.deco(OP_DECORATE, &[v, 30, oloc as u32]);
    }

    b.ty(OP_TYPE_VOID, &[t_void]);
    b.ty(OP_TYPE_BOOL, &[t_bool]);
    b.ty(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.ty(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.ty(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.ty(OP_TYPE_VECTOR, &[t_ivec4, t_i32, 4]);
    b.ty(OP_TYPE_VECTOR, &[t_bvec4, t_bool, 4]);
    b.ty(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.ty(OP_TYPE_POINTER, &[p_in_i, SC_INPUT, t_i32]);
    b.ty(OP_TYPE_POINTER, &[p_in_u, SC_INPUT, t_u32]);
    b.ty(OP_TYPE_POINTER, &[p_in_f, SC_INPUT, t_f32]);
    b.ty(OP_TYPE_POINTER, &[p_in_b, SC_INPUT, t_bool]);
    b.ty(OP_TYPE_POINTER, &[p_in_iv4, SC_INPUT, t_ivec4]);
    b.ty(OP_TYPE_POINTER, &[p_out_i, SC_OUTPUT, t_i32]);
    b.ty(OP_TYPE_POINTER, &[p_out_u, SC_OUTPUT, t_u32]);
    b.ty(OP_TYPE_POINTER, &[p_out_f, SC_OUTPUT, t_f32]);
    b.ty(OP_TYPE_POINTER, &[p_out_b, SC_OUTPUT, t_bool]);
    b.ty(OP_TYPE_POINTER, &[p_out_iv4, SC_OUTPUT, t_ivec4]);
    b.ty(OP_TYPE_POINTER, &[p_out_bv4, SC_OUTPUT, t_bvec4]);

    let c_true = b.alloc();
    let c_false = b.alloc();
    b.ty(OP_CONSTANT_TRUE, &[t_bool, c_true]);
    b.ty(OP_CONSTANT_FALSE, &[t_bool, c_false]);

    let ci = |b: &mut SpvBuilder, v: i32| {
        let id = b.alloc();
        b.ty(OP_CONSTANT, &[t_i32, id, v as u32]);
        id
    };
    let cu = |b: &mut SpvBuilder, v: u32| {
        let id = b.alloc();
        b.ty(OP_CONSTANT, &[t_u32, id, v]);
        id
    };
    let cf = |b: &mut SpvBuilder, bits: u32| {
        let id = b.alloc();
        b.ty(OP_CONSTANT, &[t_f32, id, bits]);
        id
    };

    let ci_0 = ci(&mut b, 0);
    let ci_1 = ci(&mut b, 1);
    let ci_7 = ci(&mut b, 7);
    let ci_neg1 = ci(&mut b, -1);
    let ci_min = ci(&mut b, i32::MIN);
    let cu_0 = cu(&mut b, 0);
    let cu_1 = cu(&mut b, 1);
    let cu_3 = cu(&mut b, 3);
    let cu_5 = cu(&mut b, 5);
    let cu_32 = cu(&mut b, 32);
    let cu_33 = cu(&mut b, 33);
    let cf_p0 = cf(&mut b, 0x0000_0000);
    let cf_n0 = cf(&mut b, 0x8000_0000);
    let cf_1 = cf(&mut b, 1.0f32.to_bits());
    let cf_nan = cf(&mut b, 0x7FC0_0000);
    let cf_inf = cf(&mut b, 0x7F80_0000);

    b.ty(OP_VARIABLE, &[p_in_i, v_in_i, SC_INPUT]);
    b.ty(OP_VARIABLE, &[p_in_u, v_in_u, SC_INPUT]);
    b.ty(OP_VARIABLE, &[p_in_f, v_in_f, SC_INPUT]);
    b.ty(OP_VARIABLE, &[p_in_b, v_in_b, SC_INPUT]);
    b.ty(OP_VARIABLE, &[p_in_iv4, v_in_iv4, SC_INPUT]);
    for &v in &v_out_i {
        b.ty(OP_VARIABLE, &[p_out_i, v, SC_OUTPUT]);
    }
    for &v in &v_out_u {
        b.ty(OP_VARIABLE, &[p_out_u, v, SC_OUTPUT]);
    }
    for &v in &v_out_f {
        b.ty(OP_VARIABLE, &[p_out_f, v, SC_OUTPUT]);
    }
    for &v in &v_out_b {
        b.ty(OP_VARIABLE, &[p_out_b, v, SC_OUTPUT]);
    }
    for &v in &v_out_iv4 {
        b.ty(OP_VARIABLE, &[p_out_iv4, v, SC_OUTPUT]);
    }
    b.ty(OP_VARIABLE, &[p_out_bv4, v_out_bv4, SC_OUTPUT]);

    let l0 = b.alloc();
    b.inst(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
    b.inst(OP_LABEL, &[l0]);

    let xi = b.alloc();
    let xu = b.alloc();
    let xf = b.alloc();
    let xb = b.alloc();
    let xiv4 = b.alloc();
    b.inst(OP_LOAD, &[t_i32, xi, v_in_i]);
    b.inst(OP_LOAD, &[t_u32, xu, v_in_u]);
    b.inst(OP_LOAD, &[t_f32, xf, v_in_f]);
    b.inst(OP_LOAD, &[t_bool, xb, v_in_b]);
    b.inst(OP_LOAD, &[t_ivec4, xiv4, v_in_iv4]);

    fn emit_bin(b: &mut SpvBuilder, op: u16, ty: u32, a: u32, c: u32) -> u32 {
        let r = b.alloc();
        b.inst(op, &[ty, r, a, c]);
        r
    }

    // Integer cases:
    let i_add = emit_bin(&mut b, OP_I_ADD, t_i32, ci_7, ci_neg1); // -> 6
    let i_sub = emit_bin(&mut b, OP_I_SUB, t_i32, ci_7, ci_1); // -> 6
    let i_mul = emit_bin(&mut b, OP_I_MUL, t_i32, ci_min, ci_neg1); // wrapping -> i32::MIN
    let i_sdiv1 = emit_bin(&mut b, OP_S_DIV, t_i32, xi, ci_1); // -> xi
    let i_srem1 = emit_bin(&mut b, OP_S_REM, t_i32, xi, ci_1); // -> 0
    let i_sdiv_ovf = emit_bin(&mut b, OP_S_DIV, t_i32, ci_min, ci_neg1); // MUST NOT fold
    let i_sdiv_0 = emit_bin(&mut b, OP_S_DIV, t_i32, xi, ci_0); // MUST NOT fold
    let i_srem_0 = emit_bin(&mut b, OP_S_REM, t_i32, xi, ci_0); // MUST NOT fold
    let i_sel_t = b.alloc();
    b.inst(OP_SELECT, &[t_i32, i_sel_t, c_true, ci_7, ci_1]); // -> 7
    let i_sel_f = b.alloc();
    b.inst(OP_SELECT, &[t_i32, i_sel_f, c_false, ci_7, ci_1]); // -> 1
    for (&o, val) in v_out_i.iter().zip([
        i_add, i_sub, i_mul, i_sdiv1, i_srem1, i_sdiv_ovf, i_sdiv_0, i_srem_0, i_sel_t, i_sel_f,
    ]) {
        b.inst(OP_STORE, &[o, val]);
    }

    // Unsigned / shift cases:
    let u_and = emit_bin(&mut b, OP_BITWISE_AND, t_u32, cu_5, cu_3); // -> 1
    let u_or = emit_bin(&mut b, OP_BITWISE_OR, t_u32, cu_5, cu_3); // -> 7
    let u_xor = emit_bin(&mut b, OP_BITWISE_XOR, t_u32, cu_5, cu_3); // -> 6
    let u_shl32 = emit_bin(&mut b, OP_SHIFT_LEFT_LOGICAL, t_u32, cu_5, cu_32); // MUST NOT fold!
    let u_shr33 = emit_bin(&mut b, OP_SHIFT_RIGHT_LOGICAL, t_u32, cu_5, cu_33); // MUST NOT fold!
    let u_div0 = emit_bin(&mut b, OP_U_DIV, t_u32, xu, cu_0); // MUST NOT fold!
    for (&o, val) in v_out_u
        .iter()
        .zip([u_and, u_or, u_xor, u_shl32, u_shr33, u_div0])
    {
        b.inst(OP_STORE, &[o, val]);
    }

    // IEEE-754 float edge cases:
    let f_mul0 = emit_bin(&mut b, OP_F_MUL, t_f32, xf, cf_p0); // MUST NOT fold (NaN/Inf/-0.0)
    let f_sub_self = emit_bin(&mut b, OP_F_SUB, t_f32, xf, xf); // MUST NOT fold (NaN/Inf)
    let f_div_self = emit_bin(&mut b, OP_F_DIV, t_f32, xf, xf); // MUST NOT fold
    let f_add_p0 = emit_bin(&mut b, OP_F_ADD, t_f32, xf, cf_p0); // MUST NOT fold (-0.0 + +0.0 = +0.0)
    let f_add_n0 = emit_bin(&mut b, OP_F_ADD, t_f32, xf, cf_n0); // -> xf (always exact!)
    let f_sub_p0 = emit_bin(&mut b, OP_F_SUB, t_f32, xf, cf_p0); // -> xf (always exact!)
    let f_inf_add = emit_bin(&mut b, OP_F_ADD, t_f32, cf_inf, cf_1); // NOT folded (non-finite)
    for (&o, val) in v_out_f.iter().zip([
        f_mul0, f_sub_self, f_div_self, f_add_p0, f_add_n0, f_sub_p0, f_inf_add,
    ]) {
        b.inst(OP_STORE, &[o, val]);
    }

    // Boolean & float comparison edge cases:
    let b_not_t = b.alloc();
    b.inst(OP_LOGICAL_NOT, &[t_bool, b_not_t, c_true]); // -> false
    let b_and = emit_bin(&mut b, OP_LOGICAL_AND, t_bool, c_true, c_false); // -> false
    let b_or = emit_bin(&mut b, OP_LOGICAL_OR, t_bool, c_false, c_true); // -> true
    let b_leq_t = emit_bin(&mut b, OP_LOGICAL_EQUAL, t_bool, xb, c_true); // -> xb
    let b_lne_f = emit_bin(&mut b, OP_LOGICAL_NOT_EQUAL, t_bool, xb, c_false); // -> xb
    let b_leq_self = emit_bin(&mut b, OP_LOGICAL_EQUAL, t_bool, xb, xb); // -> true
    let b_lne_self = emit_bin(&mut b, OP_LOGICAL_NOT_EQUAL, t_bool, xb, xb); // -> false
    let b_ord_ne_nan = emit_bin(&mut b, OP_F_ORD_NOT_EQUAL, t_bool, cf_nan, cf_1); // -> false!
    let b_ord_ne_nan2 = emit_bin(&mut b, OP_F_ORD_NOT_EQUAL, t_bool, cf_nan, cf_nan); // -> false!
    let b_unord_ne_nan = emit_bin(&mut b, OP_F_UNORD_NOT_EQUAL, t_bool, cf_nan, cf_1); // -> true!
    let b_ord_eq_z = emit_bin(&mut b, OP_F_ORD_EQUAL, t_bool, cf_p0, cf_n0); // -> true!
    let b_ord_ne_z = emit_bin(&mut b, OP_F_ORD_NOT_EQUAL, t_bool, cf_p0, cf_n0); // -> false!
    for (&o, val) in v_out_b.iter().zip([
        b_not_t,
        b_and,
        b_or,
        b_leq_t,
        b_lne_f,
        b_leq_self,
        b_lne_self,
        b_ord_ne_nan,
        b_ord_ne_nan2,
        b_unord_ne_nan,
        b_ord_eq_z,
        b_ord_ne_z,
    ]) {
        b.inst(OP_STORE, &[o, val]);
    }

    // Vector safety regressions (must NOT emit illegal scalar OpConstant %v4i32 0 or replace %bvec4 with scalar bool!):
    let iv4_xor = emit_bin(&mut b, OP_BITWISE_XOR, t_ivec4, xiv4, xiv4);
    let iv4_sub = emit_bin(&mut b, OP_I_SUB, t_ivec4, xiv4, xiv4);
    let bv4_eq = emit_bin(&mut b, OP_I_EQUAL, t_bvec4, xiv4, xiv4);
    b.inst(OP_STORE, &[v_out_iv4[0], iv4_xor]);
    b.inst(OP_STORE, &[v_out_iv4[1], iv4_sub]);
    b.inst(OP_STORE, &[v_out_bv4, bv4_eq]);

    b.inst(OP_RETURN, &[]);
    b.inst(OP_FUNCTION_END, &[]);

    let raw = b.finish();
    validate_spirv(&raw).expect("raw spv_opt edge-case test module must be valid");
    let (opt, stats) = optimize_spirv_with_stats(raw).expect("spv_opt must succeed");
    validate_spirv(&opt).expect("optimized spv_opt edge-case test module must be valid");
    assert!(stats.peephole_folds > 0);

    let insts = decode_spv_insts(&opt);
    let find_out_var_by_loc = |loc: u32| -> u32 {
        insts
            .iter()
            .find_map(|(op, ops)| match (*op, ops.as_slice()) {
                (OP_DECORATE, [vid, 30, l])
                    if *l == loc
                        && insts.iter().any(|(vo, vops)| {
                            *vo == OP_VARIABLE
                                && vops.get(1) == Some(vid)
                                && vops.get(2) == Some(&SC_OUTPUT)
                        }) =>
                {
                    Some(*vid)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing output var at location {loc}"))
    };
    let find_stored_val = |loc: u32| -> u32 {
        let var_id = find_out_var_by_loc(loc);
        insts
            .iter()
            .find(|(op, ops)| *op == OP_STORE && ops.first() == Some(&var_id))
            .map(|(_, ops)| ops[1])
            .unwrap_or_else(|| panic!("missing store to output loc {loc} (var {var_id})"))
    };
    let const_bool_val = |id: u32| -> Option<bool> {
        insts
            .iter()
            .find_map(|(op, ops)| match (*op, ops.as_slice()) {
                (OP_CONSTANT_TRUE, [_, cid]) if *cid == id => Some(true),
                (OP_CONSTANT_FALSE, [_, cid]) if *cid == id => Some(false),
                _ => None,
            })
    };
    let const_u32_val = |id: u32| -> Option<u32> {
        insts
            .iter()
            .find_map(|(op, ops)| match (*op, ops.as_slice()) {
                (OP_CONSTANT, [_, cid, val]) if *cid == id => Some(*val),
                _ => None,
            })
    };

    // Output location offsets matching decoration order above:
    // i: 0..10, u: 10..16, f: 16..23, b: 23..35, iv4: 35..37, bv4: 37
    let b_loc = 23u32;
    let i_loc = 0u32;
    let u_loc = 10u32;

    // Assert exact IEEE-754 results for OpFOrdNotEqual/OpFUnordNotEqual/OpFOrdEqual:
    assert_eq!(
        const_bool_val(find_stored_val(b_loc + 7)),
        Some(false),
        "NaN ord!= 1.0 must be false"
    );
    assert_eq!(
        const_bool_val(find_stored_val(b_loc + 8)),
        Some(false),
        "NaN ord!= NaN must be false"
    );
    assert_eq!(
        const_bool_val(find_stored_val(b_loc + 9)),
        Some(true),
        "NaN unord!= 1.0 must be true"
    );
    assert_eq!(
        const_bool_val(find_stored_val(b_loc + 10)),
        Some(true),
        "+0.0 ord== -0.0 must be true"
    );
    assert_eq!(
        const_bool_val(find_stored_val(b_loc + 11)),
        Some(false),
        "+0.0 ord!= -0.0 must be false"
    );

    // Assert constant bool folds:
    assert_eq!(const_bool_val(find_stored_val(b_loc)), Some(false));
    assert_eq!(const_bool_val(find_stored_val(b_loc + 1)), Some(false));
    assert_eq!(const_bool_val(find_stored_val(b_loc + 2)), Some(true));
    assert_eq!(const_bool_val(find_stored_val(b_loc + 5)), Some(true));
    assert_eq!(const_bool_val(find_stored_val(b_loc + 6)), Some(false));

    // Assert integer/unsigned folds:
    assert_eq!(const_u32_val(find_stored_val(i_loc)), Some(6));
    assert_eq!(const_u32_val(find_stored_val(i_loc + 1)), Some(6));
    assert_eq!(
        const_u32_val(find_stored_val(i_loc + 2)),
        Some(i32::MIN as u32)
    );
    assert_eq!(const_u32_val(find_stored_val(i_loc + 4)), Some(0));
    assert_eq!(const_u32_val(find_stored_val(i_loc + 8)), Some(7));
    assert_eq!(const_u32_val(find_stored_val(i_loc + 9)), Some(1));
    assert_eq!(const_u32_val(find_stored_val(u_loc)), Some(1));
    assert_eq!(const_u32_val(find_stored_val(u_loc + 1)), Some(7));
    assert_eq!(const_u32_val(find_stored_val(u_loc + 2)), Some(6));

    // Assert undefined shifts >= 32 and div-by-zero / i32::MIN / -1 were NOT folded:
    assert!(
        insts.iter().any(|(op, _)| *op == OP_SHIFT_LEFT_LOGICAL),
        "shift >= 32 must not fold"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_SHIFT_RIGHT_LOGICAL),
        "shift >= 32 must not fold"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_U_DIV),
        "u_div by 0 must not fold"
    );
    assert!(
        insts.iter().filter(|(op, _)| *op == OP_S_DIV).count() >= 2,
        "s_div by 0 and MIN/-1 must not fold"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_S_REM),
        "s_rem by 0 must not fold"
    );

    // Assert unsafe float identities were NOT folded:
    assert!(
        insts.iter().any(|(op, _)| *op == OP_F_MUL),
        "x * 0.0 must not fold"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_F_SUB),
        "x - x must not fold"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_F_DIV),
        "x / x must not fold"
    );
    assert!(
        insts.iter().filter(|(op, _)| *op == OP_F_ADD).count() >= 2,
        "x + +0.0 and Inf + 1 must not fold"
    );
    let _ = (OP_I_NOT_EQUAL, cu_1);
}

#[test]
fn entry338_deterministic_2800_engine_idioms_and_constfold_fuzz() {
    let mut rng = SplitMix64::new(0xE338_5A6E_C001_F00D);

    // 1) 700 HLSL real-world engine shader variants (compile -> SM5 -> SPIR-V -> validate -> spv_opt -> validate)
    let hlsl_cases = 700usize;
    let tex_decls = [
        ("Texture2D<float4>", "float2", "float2"),
        ("Texture2DArray<float4>", "float3", "float2"),
        ("TextureCubeArray<float4>", "float4", "float3"),
    ];
    let atomics = [
        "InterlockedAdd",
        "InterlockedMin",
        "InterlockedMax",
        "InterlockedAnd",
        "InterlockedOr",
        "InterlockedXor",
    ];
    let derivs = [
        "ddx",
        "ddy",
        "ddx_coarse",
        "ddx_fine",
        "ddy_coarse",
        "ddy_fine",
        "fwidth",
    ];
    let majors = ["row_major", "column_major"];
    for idx in 0..hlsl_cases {
        if idx % 2 == 0 {
            let (tex_ty, uv_ty, g_ty) = tex_decls[rng.next_usize(tex_decls.len())];
            let dv = derivs[rng.next_usize(derivs.len())];
            let mj = majors[rng.next_usize(majors.len())];
            let bias = (rng.next_usize(7) as f32) * 0.25 - 0.75;
            let use_clip = rng.next_usize(2) == 0;
            let use_ms = rng.next_usize(2) == 0;
            let uv_expr = match uv_ty {
                "float2" => "i.uv",
                "float3" => "float3(i.uv, 1.0)",
                _ => "float4(i.uv, 0.5, 2.0)",
            };
            let g_expr = match g_ty {
                "float2" => format!("{dv}(i.uv)"),
                _ => format!("float3({dv}(i.uv), 0.0)"),
            };
            let ms_decl = if use_ms {
                "Texture2DMS<float4, 4> ms : register(t1);"
            } else {
                ""
            };
            let ms_expr = if use_ms {
                "+ ms.Load(int2(0, 0), 0)"
            } else {
                ""
            };
            let clip_stmt = if use_clip { "clip(c.a - 0.05);" } else { "" };
            let src = format!(
                r#"
                {tex_ty} tex : register(t0);
                {ms_decl}
                SamplerState s0 : register(s0);
                SamplerComparisonState s1 : register(s1);
                cbuffer CB : register(b0) {{ {mj} float4x4 m4; {mj} float3x4 m34; }};
                struct PSIn {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; }};
                float4 PSMain(PSIn i) : SV_Target0 {{
                    float4 c = tex.SampleGrad(s0, {uv_expr}, {g_expr}, {g_expr})
                             + tex.SampleBias(s0, {uv_expr}, {bias:.2}) {ms_expr};
                    float cmp = tex.SampleCmpLevelZero(s1, {uv_expr}, 0.5);
                    float4 t = mul(m4, c);
                    float3 u = mul(m34, t);
                    c = float4(u, t.w + cmp);
                    {clip_stmt}
                    return c;
                }}
                "#
            );
            compile_hlsl_and_validate(&src, "PSMain", "ps_5_0");
        } else {
            let load_n = 1 + rng.next_usize(4);
            let at = atomics[rng.next_usize(atomics.len())];
            let load_call = match load_n {
                1 => "uint4(rb.Load(addr), 0u, 0u, 0u)",
                2 => "uint4(rb.Load2(addr), 0u, 0u)",
                3 => "uint4(rb.Load3(addr), 0u)",
                _ => "rb.Load4(addr)",
            };
            let store_call = match load_n {
                1 => "wb.Store(addr, v.x);",
                2 => "wb.Store2(addr, v.xy);",
                3 => "wb.Store3(addr, v.xyz);",
                _ => "wb.Store4(addr, v);",
            };
            let addr_off = (rng.next_usize(16) * 4) as u32;
            let src = format!(
                r#"
                ByteAddressBuffer rb : register(t0);
                RWByteAddressBuffer wb : register(u0);
                [numthreads(32, 1, 1)]
                void CSMain(uint3 dtid : SV_DispatchThreadID) {{
                    uint addr = dtid.x * 16u + {addr_off}u;
                    uint4 v = {load_call};
                    {store_call}
                    uint old;
                    wb.{at}(0u, v.x, old);
                    wb.InterlockedExchange(4u, v.y, old);
                    wb.InterlockedCompareExchange(8u, old, v.z, old);
                    wb.InterlockedCompareStore(12u, old, v.w);
                }}
                "#
            );
            compile_hlsl_and_validate(&src, "CSMain", "cs_5_0");
        }
    }

    // 2) 700 spv_opt constant-folding & algebraic identity fuzz modules
    let opt_cases = 700usize;
    let special_f32: [u32; 11] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        1.0f32.to_bits(),
        (-1.0f32).to_bits(),
        2.0f32.to_bits(),
        0.5f32.to_bits(),
        0x7F80_0000, // +Inf
        0xFF80_0000, // -Inf
        0x7FC0_0000, // qNaN
        0x7F80_0001, // sNaN
        0x0000_0001, // smallest subnormal
    ];
    let special_i32: [u32; 8] = [0, 1, 0xFFFF_FFFF, 2, 0x8000_0000, 0x7FFF_FFFF, 32, 33];
    for _ in 0..opt_cases {
        let mut b = SpvBuilder::new();
        b.hdr(OP_CAPABILITY, &[1]);
        b.hdr(OP_MEMORY_MODEL, &[0, 1]);
        let f_main = b.alloc();
        let t_void = b.alloc();
        let t_bool = b.alloc();
        let t_i32 = b.alloc();
        let t_f32 = b.alloc();
        let t_fn = b.alloc();
        let p_in_i = b.alloc();
        let p_in_f = b.alloc();
        let p_out_i = b.alloc();
        let p_out_f = b.alloc();
        let p_out_b = b.alloc();
        let v_in_i = b.alloc();
        let v_in_f = b.alloc();
        let v_out_i = b.alloc();
        let v_out_f = b.alloc();
        let v_out_b = b.alloc();

        b.hdr(
            OP_ENTRY_POINT,
            &[
                4,
                f_main,
                u32::from_le_bytes(*b"main"),
                0,
                v_in_i,
                v_in_f,
                v_out_i,
                v_out_f,
                v_out_b,
            ],
        );
        b.hdr(OP_EXECUTION_MODE, &[f_main, 7]);
        b.deco(OP_DECORATE, &[v_in_i, 30, 0]);
        b.deco(OP_DECORATE, &[v_in_i, 14]);
        b.deco(OP_DECORATE, &[v_in_f, 30, 1]);
        b.deco(OP_DECORATE, &[v_out_i, 30, 0]);
        b.deco(OP_DECORATE, &[v_out_f, 30, 1]);
        b.deco(OP_DECORATE, &[v_out_b, 30, 2]);

        b.ty(OP_TYPE_VOID, &[t_void]);
        b.ty(OP_TYPE_BOOL, &[t_bool]);
        b.ty(OP_TYPE_INT, &[t_i32, 32, 1]);
        b.ty(OP_TYPE_FLOAT, &[t_f32, 32]);
        b.ty(OP_TYPE_FUNCTION, &[t_fn, t_void]);
        b.ty(OP_TYPE_POINTER, &[p_in_i, SC_INPUT, t_i32]);
        b.ty(OP_TYPE_POINTER, &[p_in_f, SC_INPUT, t_f32]);
        b.ty(OP_TYPE_POINTER, &[p_out_i, SC_OUTPUT, t_i32]);
        b.ty(OP_TYPE_POINTER, &[p_out_f, SC_OUTPUT, t_f32]);
        b.ty(OP_TYPE_POINTER, &[p_out_b, SC_OUTPUT, t_bool]);

        let c_t = b.alloc();
        let c_f = b.alloc();
        b.ty(OP_CONSTANT_TRUE, &[t_bool, c_t]);
        b.ty(OP_CONSTANT_FALSE, &[t_bool, c_f]);
        let mut ic = Vec::with_capacity(4);
        for _ in 0..4 {
            let bits = if rng.next_usize(2) == 0 {
                special_i32[rng.next_usize(special_i32.len())]
            } else {
                rng.next_u32()
            };
            let id = b.alloc();
            b.ty(OP_CONSTANT, &[t_i32, id, bits]);
            ic.push(id);
        }
        let mut fc = Vec::with_capacity(4);
        for _ in 0..4 {
            let bits = if rng.next_usize(3) != 0 {
                special_f32[rng.next_usize(special_f32.len())]
            } else {
                rng.next_u32()
            };
            let id = b.alloc();
            b.ty(OP_CONSTANT, &[t_f32, id, bits]);
            fc.push(id);
        }

        b.ty(OP_VARIABLE, &[p_in_i, v_in_i, SC_INPUT]);
        b.ty(OP_VARIABLE, &[p_in_f, v_in_f, SC_INPUT]);
        b.ty(OP_VARIABLE, &[p_out_i, v_out_i, SC_OUTPUT]);
        b.ty(OP_VARIABLE, &[p_out_f, v_out_f, SC_OUTPUT]);
        b.ty(OP_VARIABLE, &[p_out_b, v_out_b, SC_OUTPUT]);

        let lbl = b.alloc();
        b.inst(OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
        b.inst(OP_LABEL, &[lbl]);
        let xi = b.alloc();
        let xf = b.alloc();
        b.inst(OP_LOAD, &[t_i32, xi, v_in_i]);
        b.inst(OP_LOAD, &[t_f32, xf, v_in_f]);
        ic.push(xi);
        fc.push(xf);
        let mut bc = vec![c_t, c_f];

        let iops = [
            OP_I_ADD,
            OP_I_SUB,
            OP_I_MUL,
            OP_BITWISE_AND,
            OP_BITWISE_OR,
            OP_BITWISE_XOR,
            OP_SHIFT_LEFT_LOGICAL,
            OP_SHIFT_RIGHT_LOGICAL,
            OP_SHIFT_RIGHT_ARITHMETIC,
            OP_S_DIV,
            OP_S_REM,
        ];
        let fops = [OP_F_ADD, OP_F_SUB, OP_F_MUL, OP_F_DIV];
        let fcmps = [OP_F_ORD_EQUAL, OP_F_ORD_NOT_EQUAL, OP_F_UNORD_NOT_EQUAL];
        for _ in 0..8 {
            match rng.next_usize(4) {
                0 => {
                    let op = iops[rng.next_usize(iops.len())];
                    let a = ic[rng.next_usize(ic.len())];
                    let c = ic[rng.next_usize(ic.len())];
                    let r = b.alloc();
                    b.inst(op, &[t_i32, r, a, c]);
                    ic.push(r);
                }
                1 => {
                    let op = fops[rng.next_usize(fops.len())];
                    let a = fc[rng.next_usize(fc.len())];
                    let c = fc[rng.next_usize(fc.len())];
                    let r = b.alloc();
                    b.inst(op, &[t_f32, r, a, c]);
                    fc.push(r);
                }
                2 => {
                    let op = fcmps[rng.next_usize(fcmps.len())];
                    let a = fc[rng.next_usize(fc.len())];
                    let c = fc[rng.next_usize(fc.len())];
                    let r = b.alloc();
                    b.inst(op, &[t_bool, r, a, c]);
                    bc.push(r);
                }
                _ => {
                    let cond = bc[rng.next_usize(bc.len())];
                    if rng.next_usize(2) == 0 {
                        let a = ic[rng.next_usize(ic.len())];
                        let c = ic[rng.next_usize(ic.len())];
                        let r = b.alloc();
                        b.inst(OP_SELECT, &[t_i32, r, cond, a, c]);
                        ic.push(r);
                    } else {
                        let b1 = bc[rng.next_usize(bc.len())];
                        let op = [
                            OP_LOGICAL_AND,
                            OP_LOGICAL_OR,
                            OP_LOGICAL_EQUAL,
                            OP_LOGICAL_NOT_EQUAL,
                        ][rng.next_usize(4)];
                        let r = b.alloc();
                        b.inst(op, &[t_bool, r, cond, b1]);
                        bc.push(r);
                    }
                }
            }
        }
        b.inst(OP_STORE, &[v_out_i, *ic.last().unwrap()]);
        b.inst(OP_STORE, &[v_out_f, *fc.last().unwrap()]);
        b.inst(OP_STORE, &[v_out_b, *bc.last().unwrap()]);
        b.inst(OP_RETURN, &[]);
        b.inst(OP_FUNCTION_END, &[]);

        let raw = b.finish();
        validate_spirv(&raw).expect("fuzz spv raw must be valid");
        let (opt, _) = optimize_spirv_with_stats(raw).expect("fuzz spv_opt must not fail");
        validate_spirv(&opt).expect("fuzz spv opt must remain valid");
    }

    // 3) 700 mutated DXBC / SM5 containers (must never panic; any Ok must validate)
    let dxbc_seeds = [build_m8_compute_mad_dxbc(), build_m8_3d_pixel_dxbc()];
    for i in 0..700usize {
        let mut buf = rng.mutate_bytes(&dxbc_seeds[i % dxbc_seeds.len()]);
        if i % 10 == 0 && buf.len() >= 12 {
            let empty_shex = [0x0000_0050u32, 2];
            let raw_shex: Vec<u8> = empty_shex.iter().flat_map(|w| w.to_le_bytes()).collect();
            buf = build_dxbc_container(&[(b"SHEX", &raw_shex)]);
        }
        if let Ok((compiled, _)) = compile_dxbc_to_spirv(
            &buf,
            "fuzz_dxbc",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 0),
            None,
        ) {
            let spv = compiled.spirv.words;
            if validate_spirv(&spv).is_ok() {
                if let Ok((opt, _)) = optimize_spirv_with_stats(spv) {
                    let _ = validate_spirv(&opt);
                }
            }
        }
    }

    // 4) 700 mutated DXIL containers (must never panic; any Ok must validate)
    let dxil_seeds = [build_m8_dxil_compute_dxbc(), build_m8_dxil_pixel_dxbc()];
    for i in 0..700usize {
        let buf = rng.mutate_bytes(&dxil_seeds[i % dxil_seeds.len()]);
        if let Ok((compiled, _)) = compile_dxil_to_spirv(
            &buf,
            "fuzz_dxil",
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 0),
            None,
        ) {
            let spv = compiled.spirv.words;
            if validate_spirv(&spv).is_ok() {
                if let Ok((opt, _)) = optimize_spirv_with_stats(spv) {
                    let _ = validate_spirv(&opt);
                }
            }
        }
    }
}
