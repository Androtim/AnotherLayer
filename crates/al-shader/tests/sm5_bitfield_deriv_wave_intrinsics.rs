use al_shader::dxbc::{parse_dxbc_container, Sm5Opcode};
use al_shader::hlsl::{
    compile_hlsl_to_dxbc, compile_hlsl_to_spirv, HlslCompileOptions, HlslDefine,
};
use al_shader::spirv::validate_spirv;

fn dxbc_opts<'a>(
    entry: &'a str,
    target: &'a str,
    defines: &'a [HlslDefine],
) -> HlslCompileOptions<'a> {
    HlslCompileOptions {
        source_name: "sm5_intrinsics.hlsl",
        entry_point: entry,
        target,
        defines,
        flags: 0,
    }
}

fn assert_has_opcode(words_sm5: &al_shader::dxbc::Sm5Program, op: Sm5Opcode, name: &str) {
    assert!(
        words_sm5.instructions.iter().any(|i| i.opcode == op),
        "expected SM5 opcode {:?} for {name}",
        op
    );
}

fn compile_and_validate_spirv(hlsl: &str, entry: &str, target: &str) {
    let compiled =
        compile_hlsl_to_spirv(hlsl, &dxbc_opts(entry, target, &[])).unwrap_or_else(|e| {
            panic!("compile_hlsl_to_spirv failed for {entry}/{target}: {e}\n{hlsl}")
        });
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("spirv-val failed for {entry}/{target}: {e}\n{hlsl}"));
}

// Spec refs (public Win32 HLSL intrinsics):
// - countbits/firstbitlow/firstbithigh/reversebits/bfi/ibfe/ubfe
// - ddx/ddy/ddx_* / ddy_* / fwidth
// - WaveActive*/WavePrefixSum/WaveReadLaneFirst
#[test]
fn sm5_bitfield_intrinsics_scalar_and_vector_compile_and_validate() {
    let hlsl = r#"
        uint4 main(uint4 u : TEXCOORD0, int4 i : TEXCOORD1) : SV_Target {
            uint cb_s = countbits(u.x);
            uint2 cb_v = countbits(u.yz);
            uint rb_s = reversebits(u.x);
            uint2 rb_v = reversebits(u.yz);
            uint lo_s = firstbitlow(u.x);
            uint2 lo_v = firstbitlow(u.yz);
            uint hi_u = firstbithigh(u.x);
            uint2 hi_uv = firstbithigh(u.yz);
            uint hi_i = firstbithigh(i.x);
            uint2 hi_iv = firstbithigh(i.yz);
            uint bf = bfi(5u, 3u, u.x, u.w);
            uint2 bf_v = bfi(uint2(5, 6), uint2(3, 2), u.xy, u.zw);
            int  ie = ibfe(5u, 3u, i.x);
            int2 ie_v = ibfe(uint2(5, 6), uint2(3, 2), i.xy);
            uint ue = ubfe(5u, 3u, u.x);
            uint2 ue_v = ubfe(uint2(5, 6), uint2(3, 2), u.xy);
            return uint4(
                cb_s ^ rb_s ^ lo_s ^ hi_u ^ hi_i ^ bf ^ asuint(ie) ^ ue,
                cb_v.x ^ rb_v.y ^ lo_v.x ^ hi_uv.y ^ hi_iv.x ^ bf_v.x ^ asuint(ie_v.y) ^ ue_v.x,
                cb_v.y ^ rb_v.x ^ lo_v.y ^ hi_uv.x ^ hi_iv.y ^ bf_v.y ^ asuint(ie_v.x) ^ ue_v.y,
                1u);
        }
    "#;
    let dxbc = compile_hlsl_to_dxbc(hlsl, &dxbc_opts("main", "ps_5_0", &[])).expect("dxbc");
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    let sm5 = container.sm5_program.expect("sm5");
    for (op, name) in [
        (Sm5Opcode::Countbits, "countbits"),
        (Sm5Opcode::Bfrev, "reversebits"),
        (Sm5Opcode::FirstbitLo, "firstbitlow"),
        (Sm5Opcode::FirstbitHi, "firstbithigh(uint)"),
        (Sm5Opcode::FirstbitShi, "firstbithigh(int)"),
        (Sm5Opcode::Bfi, "bfi"),
        (Sm5Opcode::Ibfe, "ibfe"),
        (Sm5Opcode::Ubfe, "ubfe"),
    ] {
        assert_has_opcode(&sm5, op, name);
    }
    compile_and_validate_spirv(hlsl, "main", "ps_5_0");
}

#[test]
fn sm5_derivative_intrinsics_compile_and_validate() {
    let hlsl = r#"
        float4 main(float4 p : TEXCOORD0) : SV_Target {
            float4 a = ddx(p) + ddy(p);
            float4 b = ddx_coarse(p) + ddy_coarse(p);
            float4 c = ddx_fine(p) + ddy_fine(p);
            float4 d = fwidth(p);
            return a + b + c + d;
        }
    "#;
    let dxbc = compile_hlsl_to_dxbc(hlsl, &dxbc_opts("main", "ps_5_0", &[])).expect("dxbc");
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    let sm5 = container.sm5_program.expect("sm5");
    for (op, name) in [
        (Sm5Opcode::DerivRtxCoarse, "ddx/ddx_coarse"),
        (Sm5Opcode::DerivRtyCoarse, "ddy/ddy_coarse/fwidth"),
        (Sm5Opcode::DerivRtxFine, "ddx_fine"),
        (Sm5Opcode::DerivRtyFine, "ddy_fine"),
    ] {
        assert_has_opcode(&sm5, op, name);
    }
    compile_and_validate_spirv(hlsl, "main", "ps_5_0");
}

#[test]
fn sm6_wave_intrinsics_compile_and_validate() {
    // Wave intrinsics are SM6; the frontend accepts cs_6_0.
    let hlsl = r#"
        RWStructuredBuffer<uint> Out : register(u0);
        [numthreads(8, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            uint v = tid.x + 1;
            uint sum = WaveActiveSum(v);
            uint prefix = WavePrefixSum(v);
            uint allTrue = WaveActiveAllTrue(v != 0) ? 1u : 0u;
            uint anyTrue = WaveActiveAnyTrue(v == 0) ? 1u : 0u;
            uint first = WaveReadLaneFirst(v);
            Out[tid.x] = sum + prefix + allTrue + anyTrue + first;
        }
    "#;
    let dxbc = compile_hlsl_to_dxbc(hlsl, &dxbc_opts("main", "cs_6_0", &[])).expect("dxbc");
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    let sm5 = container.sm5_program.expect("sm5");
    for (op, name) in [
        (Sm5Opcode::WaveActiveIsum, "WaveActiveSum"),
        (Sm5Opcode::WavePrefixIsum, "WavePrefixSum"),
        (Sm5Opcode::WaveActiveAllTrue, "WaveActiveAllTrue"),
        (Sm5Opcode::WaveActiveAnyTrue, "WaveActiveAnyTrue"),
        (Sm5Opcode::WaveReadLaneFirst, "WaveReadLaneFirst"),
    ] {
        assert_has_opcode(&sm5, op, name);
    }
    // SPIR-V validation exercises GroupNonUniform capability/op emission.
    compile_and_validate_spirv(hlsl, "main", "cs_6_0");
}
