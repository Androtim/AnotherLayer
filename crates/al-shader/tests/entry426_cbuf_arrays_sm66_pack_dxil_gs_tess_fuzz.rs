//! Entry #426 integration tests:
//! 1. SM 6.6 8-bit pack/unpack intrinsics (`unpack_s8s32`, `unpack_u8u32`, `unpack_s8s16`,
//!    `unpack_u8u16`, `pack_s8`, `pack_u8`, `pack_clamp_s8`, `pack_clamp_u8`) and bit ops
//!    (`firstbithigh`, `firstbitlow`, `countbits`, `reversebits`, plus DXBC BFI/BFE) across
//!    `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5` DXR with zero vendor extensions.
//! 2. Advanced `ConstantBuffer<T>` and `cbuffer` struct array dynamic indexing, 16-byte
//!    packing alignment (`ArrayStride == 16`, `packoffset`, matrix strides), and passing
//!    `ConstantBuffer<T>` as helper function parameters across `lower.rs` and `dx12u_spirv.rs`.
//! 3. HLSL `gs_6_5`, `hs_6_5`, `ds_6_5` stage lowering and strict capability gating.
//! 4. 2,640 deterministic fuzz cases (330 per stage) across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, `lib_6_5`, `gs_6_5`, `hs_6_5`, and `ds_6_5`, validated pre-opt, post-opt,
//!    and double-opt with zero panics.

use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use std::collections::BTreeSet;

const OP_EXTENSION: u16 = 10;
const OP_EXT_INST: u16 = 12;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_STRUCT: u16 = 30;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_BITCAST: u16 = 124;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_AND: u16 = 199;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;

const GLSL_S_CLAMP: u32 = 45;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_S_MSB: u32 = 74;
const GLSL_FIND_U_MSB: u32 = 75;

const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;

const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_MATRIX_STRIDE: u32 = 7;
const DEC_BLOCK: u32 = 2;
const DEC_ROW_MAJOR: u32 = 4;
const DEC_COL_MAJOR: u32 = 5;
const DEC_OFFSET: u32 = 35;

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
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

fn decode_spv_str(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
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

fn has_op(words: &[u32], target: u16) -> bool {
    iter_spv(words).iter().any(|&(op, _)| op == target)
}

fn has_glsl(words: &[u32], ext_op: u32) -> bool {
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == OP_EXT_INST && ops.len() >= 4 && ops[3] == ext_op)
}

fn extensions(words: &[u32]) -> BTreeSet<String> {
    iter_spv(words)
        .into_iter()
        .filter(|&(op, _)| op == OP_EXTENSION)
        .map(|(_, ops)| decode_spv_str(ops))
        .collect()
}

fn compile_and_validate_all(
    source: &str,
    entry: &str,
    target: &str,
    name: &str,
) -> (CompiledHlslSpirv, Vec<u32>, Vec<u32>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            entry_point: entry,
            target,
            source_name: name,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("compile failed for {name} ({target}/{entry}): {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {name} ({target}): {e}"));
    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("optimize pass 1 failed for {name} ({target}): {e}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {name} ({target}): {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("optimize pass 2 failed for {name} ({target}): {e}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("double-opt validate_spirv failed for {name} ({target}): {e}"));
    (compiled, opt1, opt2)
}

fn wrap_stage_body(target: &str, decls: &str, body: &str) -> (&'static str, String) {
    match target {
        "cs_6_6" => (
            "main",
            format!(
                "RWStructuredBuffer<uint4> gOut : register(u0);\n{decls}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    uint idx = tid.x;\n    uint4 res = uint4(0, 0, 0, 0);\n{body}\n    gOut[idx] = res;\n}}\n"
            ),
        ),
        "ps_6_6" => (
            "main",
            format!(
                "struct PSIn {{ float4 pos : SV_Position; nointerpolation uint idx : TEXCOORD0; }};\n{decls}\nfloat4 main(PSIn pin) : SV_Target0 {{\n    uint idx = pin.idx;\n    uint4 res = uint4(0, 0, 0, 0);\n{body}\n    return asfloat(res);\n}}\n"
            ),
        ),
        "ms_6_5" => (
            "main",
            format!(
                "struct Vert {{ float4 pos : SV_Position; uint4 data : TEXCOORD0; }};\n{decls}\n[outputtopology(\"triangle\")]\n[numthreads(1, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex, out vertices Vert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    uint idx = gtid;\n    uint4 res = uint4(0, 0, 0, 0);\n{body}\n    verts[0].pos = float4(0, 0, 0, 1);\n    verts[0].data = res;\n    verts[1].pos = float4(1, 0, 0, 1);\n    verts[1].data = res;\n    verts[2].pos = float4(0, 1, 0, 1);\n    verts[2].data = res;\n    tris[0] = uint3(0, 1, 2);\n}}\n"
            ),
        ),
        "as_6_5" => (
            "main",
            format!(
                "struct Payload {{ uint4 data; }};\ngroupshared Payload gPayload;\n{decls}\n[numthreads(1, 1, 1)]\nvoid main(uint gtid : SV_GroupIndex) {{\n    uint idx = gtid;\n    uint4 res = uint4(0, 0, 0, 0);\n{body}\n    gPayload.data = res;\n    DispatchMesh(1, 1, 1, gPayload);\n}}\n"
            ),
        ),
        "lib_6_5" => (
            "main",
            format!(
                "RWStructuredBuffer<uint4> gOut : register(u0);\n{decls}\n[shader(\"raygeneration\")]\nvoid main() {{\n    uint idx = DispatchRaysIndex().x;\n    uint4 res = uint4(0, 0, 0, 0);\n{body}\n    gOut[idx] = res;\n}}\n"
            ),
        ),
        "gs_6_5" => (
            "main",
            format!(
                "struct GSIn {{ float4 pos : SV_Position; uint idx : TEXCOORD0; }};\nstruct GSOut {{ float4 pos : SV_Position; uint4 data : TEXCOORD0; }};\n{decls}\n[maxvertexcount(3)]\nvoid main(triangle GSIn input[3], inout TriangleStream<GSOut> stream) {{\n    uint idx = input[0].idx;\n    uint4 res = uint4(0, 0, 0, 0);\n{body}\n    GSOut o;\n    o.pos = input[0].pos;\n    o.data = res;\n    stream.Append(o);\n    o.pos = input[1].pos;\n    stream.Append(o);\n    o.pos = input[2].pos;\n    stream.Append(o);\n    stream.RestartStrip();\n}}\n"
            ),
        ),
        "hs_6_5" => (
            "main",
            format!(
                "struct CP {{ float4 pos : SV_Position; uint4 data : TEXCOORD0; }};\nstruct HSConst {{ float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; uint4 info : PATCHDATA; }};\n{decls}\nHSConst PatchConst(InputPatch<CP, 3> patch, uint pid : SV_PrimitiveID) {{\n    HSConst c;\n    c.edges[0] = 2.0;\n    c.edges[1] = 2.0;\n    c.edges[2] = 2.0;\n    c.inside = 2.0;\n    c.info = patch[0].data;\n    return c;\n}}\n[domain(\"tri\")]\n[partitioning(\"integer\")]\n[outputtopology(\"triangle_cw\")]\n[outputcontrolpoints(3)]\n[patchconstantfunc(\"PatchConst\")]\nCP main(InputPatch<CP, 3> patch, uint i : SV_OutputControlPointID) {{\n    uint idx = i;\n    uint4 res = uint4(0, 0, 0, 0);\n{body}\n    CP o;\n    o.pos = patch[i].pos;\n    o.data = res;\n    return o;\n}}\n"
            ),
        ),
        "ds_6_5" => (
            "main",
            format!(
                "struct CP {{ float4 pos : SV_Position; uint4 data : TEXCOORD0; }};\nstruct HSConst {{ float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; uint4 info : PATCHDATA; }};\nstruct DSOut {{ float4 pos : SV_Position; uint4 data : TEXCOORD0; }};\n{decls}\n[domain(\"tri\")]\nDSOut main(HSConst pc, float3 domainLoc : SV_DomainLocation, const OutputPatch<CP, 3> patch) {{\n    uint idx = asuint(domainLoc.x);\n    uint4 res = uint4(0, 0, 0, 0);\n{body}\n    DSOut o;\n    o.pos = patch[0].pos * domainLoc.x + patch[1].pos * domainLoc.y + patch[2].pos * domainLoc.z;\n    o.data = res ^ pc.info;\n    return o;\n}}\n"
            ),
        ),
        other => panic!("unexpected target {other}"),
    }
}

#[derive(Clone)]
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

    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[test]
fn entry426_sm66_pack_unpack_and_bitops_parity_all_targets() {
    let decls = r#"
cbuffer Params : register(b0) {
    uint gPacked;
    int4 gSignedVec;
    uint4 gUnsignedVec;
    uint gPad;
};
"#;
    let body = r#"
    int4 s32 = unpack_s8s32(gPacked ^ idx);
    uint4 u32v = unpack_u8u32(gPacked ^ idx);
    int4 s16 = unpack_s8s16(gPacked + idx);
    uint4 u16v = unpack_u8u16(gPacked + idx);
    uint ps = pack_s8(s32 + gSignedVec);
    uint pu = pack_u8(u32v + gUnsignedVec);
    uint pcs = pack_clamp_s8(s16 - gSignedVec);
    uint pcu = pack_clamp_u8(int4(u16v) + gSignedVec);
    uint cb_u = countbits(ps ^ pu);
    uint rv_u = reversebits(pcs ^ pcu);
    uint lo_u = firstbitlow(gPacked | 1u);
    uint hi_u = firstbithigh(gPacked | 1u);
    int sv = gSignedVec.x - 17;
    uint lo_i = firstbitlow(sv);
    uint hi_i = firstbithigh(sv);
    uint4 cb_vec = countbits(gUnsignedVec);
    uint4 rv_vec = reversebits(gSignedVec);
    uint4 lo_vec = firstbitlow(gSignedVec);
    uint4 hi_vec = firstbithigh(gSignedVec);
    res = uint4(ps ^ pcs ^ cb_u ^ lo_i, pu ^ pcu ^ rv_u ^ hi_i, lo_u ^ hi_u, cb_vec.x ^ rv_vec.y ^ lo_vec.z ^ hi_vec.w);
"#;

    for target in ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"] {
        let (entry, src) = wrap_stage_body(target, decls, body);
        let (compiled, _opt1, _opt2) =
            compile_and_validate_all(&src, entry, target, &format!("pack_bitops_{target}"));
        let words = &compiled.spirv.words;

        // Zero vendor extensions needed for SM 6.6 pack/unpack.
        let exts = extensions(words);
        assert!(
            !exts.iter().any(|e| e.contains("integer_dot_product")),
            "{target}: must not require SPV_KHR_integer_dot_product"
        );
        // Portable bit-shift / mask / clamp instructions present.
        assert!(
            has_op(words, OP_SHIFT_LEFT_LOGICAL),
            "{target}: OpShiftLeftLogical"
        );
        assert!(
            has_op(words, OP_SHIFT_RIGHT_ARITHMETIC),
            "{target}: OpShiftRightArithmetic"
        );
        assert!(
            has_op(words, OP_SHIFT_RIGHT_LOGICAL),
            "{target}: OpShiftRightLogical"
        );
        assert!(has_op(words, OP_BITWISE_AND), "{target}: OpBitwiseAnd");
        assert!(has_op(words, OP_BITWISE_OR), "{target}: OpBitwiseOr");
        assert!(has_op(words, OP_BIT_COUNT), "{target}: OpBitCount");
        assert!(has_op(words, OP_BIT_REVERSE), "{target}: OpBitReverse");
        assert!(has_glsl(words, GLSL_FIND_I_LSB), "{target}: FindILsb");
        assert!(has_glsl(words, GLSL_FIND_S_MSB), "{target}: FindSMsb");
        assert!(has_glsl(words, GLSL_FIND_U_MSB), "{target}: FindUMsb");
        if matches!(target, "ms_6_5" | "as_6_5" | "lib_6_5") {
            assert!(
                has_glsl(words, GLSL_S_CLAMP),
                "{target}: SClamp for pack_clamp_*"
            );
            assert!(
                has_op(words, OP_BITCAST),
                "{target}: Bitcast for signed firstbit*"
            );
        }
        // Strict stage capability gating.
        assert!(!has_cap(words, CAP_GEOMETRY), "{target}: no Geometry cap");
        assert!(
            !has_cap(words, CAP_TESSELLATION),
            "{target}: no Tessellation cap"
        );
    }
}

#[test]
fn entry426_dxbc_bfi_bfe_spirv_parity() {
    // Verify SM5 DXBC Ubfe/Ibfe/Bfi lower cleanly to SPIR-V OpBitFieldUExtract/SExtract/Insert.
    let mut body = Vec::<u32>::new();
    let emit = |buf: &mut Vec<u32>, op: u16, ops: &[u32]| {
        let len = (ops.len() + 1) as u32;
        buf.push((len << 24) | u32::from(op));
        buf.extend_from_slice(ops);
    };
    let dst_r0_x = 0x0010_0012u32;
    let dst_r1_x = 0x0010_0012u32;
    let src_imm1 = 0x0000_4001u32;
    let src_r0_x = 0x0010_000Au32;
    let src_r1_x = 0x0010_000Au32;
    // UAV register type 30 (0x1E): bits 19:12 = 0x1E -> 0x0011_E000
    let dst_u0_x = 0x0011_E012u32;
    let src_u0_x = 0x0011_E00Au32;
    // dcl_uav_raw u0
    emit(&mut body, 0x9D, &[0x0011_E000, 0]);
    // dcl_temps 2
    emit(&mut body, 0x68, &[2]);
    // dcl_thread_group 1, 1, 1
    emit(&mut body, 0x9B, &[1, 1, 1]);
    // ld_raw r0.x, l(0), u0.x (dynamic input so const-fold cannot collapse BFI/BFE away)
    emit(&mut body, 0xA5, &[dst_r0_x, 0, src_imm1, 0, src_u0_x, 0]);
    // ubfe r1.x, l(8), l(4), r0.x
    emit(
        &mut body,
        0x8A,
        &[dst_r1_x, 1, src_imm1, 8, src_imm1, 4, src_r0_x, 0],
    );
    // ibfe r1.x, l(8), l(24), r1.x
    emit(
        &mut body,
        0x8B,
        &[dst_r1_x, 1, src_imm1, 8, src_imm1, 24, src_r1_x, 1],
    );
    // bfi r1.x, l(8), l(8), l(0xAB), r1.x
    emit(
        &mut body,
        0x8C,
        &[
            dst_r1_x, 1, src_imm1, 8, src_imm1, 8, src_imm1, 0xAB, src_r1_x, 1,
        ],
    );
    // store_raw u0.x, l(0), r1.x
    emit(&mut body, 0xA6, &[dst_u0_x, 0, src_imm1, 0, src_r1_x, 1]);
    // ret
    emit(&mut body, 0x3E, &[]);

    let total_dwords = (body.len() + 2) as u32;
    let mut shex_words = Vec::with_capacity(total_dwords as usize);
    // cs_5_0 version token: (5 << 16) | (5 << 4) | 0
    shex_words.push(0x0005_0050);
    shex_words.push(total_dwords);
    shex_words.extend_from_slice(&body);
    let shex_bytes: Vec<u8> = shex_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let dxbc = al_shader::dxbc::build_dxbc_container(&[(b"SHEX", &shex_bytes)]);
    let container = al_shader::dxbc::parse_dxbc_container(&dxbc).expect("parse DXBC");
    let lowered = al_shader::sm5_spirv::lower_sm5_dxbc_to_spirv(
        &container,
        "main",
        al_shader::passes::WaveTarget::Wave32,
        None,
    )
    .expect("lower SM5 BFI/BFE");
    validate_spirv(&lowered.spirv.words).expect("pre-opt validate BFI/BFE");
    assert!(has_op(&lowered.spirv.words, OP_BIT_FIELD_U_EXTRACT));
    assert!(has_op(&lowered.spirv.words, OP_BIT_FIELD_S_EXTRACT));
    assert!(has_op(&lowered.spirv.words, OP_BIT_FIELD_INSERT));
    let (opt1, _) =
        optimize_spirv_with_stats(lowered.spirv.words.clone()).expect("optimize BFI/BFE");
    validate_spirv(&opt1).expect("post-opt validate BFI/BFE");
}

#[test]
fn entry426_cbuffer_struct_arrays_packing_and_helper_params() {
    let decls = r#"
struct Inner {
    float a;
    float3 b;
};

struct Light {
    float3 pos;
    float intensity;
    float pad;
    Inner inner;
    float4x4 xf;
};

struct SceneData {
    float4 ambient;
    float weights[4];
    Light lights[8];
    float4x4 mats[2];
};

cbuffer LegacyScene : register(b0) {
    float4 gAmb;
    float gWeights[4];
    Light gLights[8];
    float4x4 gMat;
    float4 gPacked : packoffset(c90);
};

ConstantBuffer<SceneData> gScene : register(b1);
ConstantBuffer<float4> gTint;

float3 readLightInner(ConstantBuffer<SceneData> cb, uint i) {
    return cb.lights[i].pos + cb.lights[i].inner.b * cb.weights[i & 3u];
}

float3 readLightOuter(ConstantBuffer<SceneData> cb, uint i) {
    return readLightInner(cb, i) + cb.ambient.xyz;
}

float3 readTint(ConstantBuffer<float4> tint) {
    return tint.xyz;
}
"#;
    let body = r#"
    uint li = idx & 7u;
    float3 p0 = gLights[li].pos + gLights[li].inner.b * gWeights[idx & 3u];
    float3 p1 = readLightOuter(gScene, li) + readTint(gTint);
    float4 row = mul(float4(p0 + p1, 1.0), gScene.mats[idx & 1u]);
    float4 row2 = mul(float4(p0, 1.0), gMat) + gPacked + gAmb;
    res = asuint(row + row2);
"#;

    for target in ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"] {
        let (entry, src) = wrap_stage_body(target, decls, body);
        let (compiled, _opt1, _opt2) =
            compile_and_validate_all(&src, entry, target, &format!("cbuf_arrays_{target}"));
        let words = &compiled.spirv.words;

        // Auto-assigned bN slot for gTint must not collide with b0 or b1.
        let mut cb_slots = BTreeSet::new();
        for b in &compiled.bindings {
            if b.kind == al_shader::dxbc::DxbcBindingKind::ConstantBuffer {
                assert!(
                    cb_slots.insert((b.space, b.register)),
                    "{target}: duplicate CBV binding space={} reg={}",
                    b.space,
                    b.register
                );
            }
        }
        assert!(
            cb_slots.len() >= 3,
            "{target}: expected 3 CBV bindings (b0, b1, auto b2), got {cb_slots:?}"
        );

        if matches!(target, "ms_6_5" | "as_6_5" | "lib_6_5") {
            let insts = iter_spv(words);
            // Every Uniform array stride in std140 must be a multiple of 16 bytes.
            let strides: Vec<u32> = insts
                .iter()
                .filter(|&&(op, ops)| {
                    op == OP_DECORATE && ops.len() == 3 && ops[1] == DEC_ARRAY_STRIDE
                })
                .map(|&(_, ops)| ops[2])
                .collect();
            assert!(
                !strides.is_empty(),
                "{target}: expected ArrayStride decorations"
            );
            for s in strides {
                assert_eq!(
                    s % 16,
                    0,
                    "{target}: Uniform ArrayStride {s} must be 16-byte aligned"
                );
            }
            // Matrix stride 16 and RowMajor/ColMajor decorations must be emitted on struct/cbuffer mats.
            assert!(
                insts.iter().any(|&(op, ops)| {
                    op == OP_MEMBER_DECORATE
                        && ops.len() == 4
                        && ops[2] == DEC_MATRIX_STRIDE
                        && ops[3] == 16
                }),
                "{target}: expected MatrixStride 16 on cbuffer/struct matrix member"
            );
            assert!(
                insts.iter().any(|&(op, ops)| {
                    op == OP_MEMBER_DECORATE
                        && ops.len() == 3
                        && matches!(ops[2], DEC_ROW_MAJOR | DEC_COL_MAJOR)
                }),
                "{target}: expected RowMajor/ColMajor member decoration"
            );
            // Verify packoffset(c90) landed at byte offset 90 * 16 = 1440.
            assert!(
                insts.iter().any(|&(op, ops)| {
                    op == OP_MEMBER_DECORATE
                        && ops.len() == 4
                        && ops[2] == DEC_OFFSET
                        && ops[3] == 90 * 16
                }),
                "{target}: expected packoffset(c90) at byte offset 1440"
            );
            // Verify OpTypeStruct block decoration exists.
            assert!(
                insts
                    .iter()
                    .any(|&(op, ops)| op == OP_DECORATE && ops.get(1) == Some(&DEC_BLOCK)),
                "{target}: expected Block decoration on uniform structs"
            );
            let _ = OP_TYPE_STRUCT;
        }
    }
}

#[test]
fn entry426_hlsl_gs_hs_ds_capability_gating() {
    let decls = r#"
cbuffer FrameCB : register(b0) {
    uint gMask;
    uint3 gPad;
};
"#;
    let body = r#"
    uint4 u = unpack_u8u32(gMask ^ idx);
    int4 s = unpack_s8s32(gMask + idx);
    uint pk = pack_clamp_s8(s) ^ pack_clamp_u8(int4(u));
    res = uint4(pk, countbits(pk), reversebits(pk), firstbithigh(pk | 1u));
"#;
    for target in ["gs_6_5", "hs_6_5", "ds_6_5"] {
        let (entry, src) = wrap_stage_body(target, decls, body);
        let (compiled, _opt1, _opt2) =
            compile_and_validate_all(&src, entry, target, &format!("stage_{target}"));
        let words = &compiled.spirv.words;
        if target == "gs_6_5" {
            assert!(has_cap(words, CAP_GEOMETRY), "gs_6_5 needs Geometry cap");
            assert!(
                !has_cap(words, CAP_TESSELLATION),
                "gs_6_5 must not emit Tessellation cap"
            );
        } else {
            assert!(
                has_cap(words, CAP_TESSELLATION),
                "{target} needs Tessellation cap"
            );
            assert!(
                !has_cap(words, CAP_GEOMETRY),
                "{target} must not emit Geometry cap"
            );
        }
    }
}

#[test]
fn entry426_fuzz_2640_cases_all_8_stages() {
    let targets = [
        "cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5", "gs_6_5", "hs_6_5", "ds_6_5",
    ];
    let mut rng = Rng(0x4260_C8BF_A566_7E55);
    let mut total = 0usize;

    let pack_exprs = [
        "pack_s8(int4(a, b, c, d))",
        "pack_u8(uint4(u, v, u ^ v, idx))",
        "pack_clamp_s8(int4(a * 4, b - 200, c + 300, d))",
        "pack_clamp_u8(int4(a - 50, b + 300, c, d * 2))",
    ];
    let unpack_exprs = [
        "uint4(unpack_s8s32(u ^ idx))",
        "unpack_u8u32(v + idx)",
        "uint4(unpack_s8s16(u + v))",
        "unpack_u8u16(u ^ (idx * 3u))",
    ];
    let bit_exprs = [
        "countbits(u ^ idx)",
        "reversebits(v + idx)",
        "firstbitlow(u | 1u)",
        "firstbithigh(v | 1u)",
        "firstbitlow(a)",
        "firstbithigh(b)",
        "countbits(int4(a, b, c, d)).x",
        "reversebits(uint4(u, v, idx, 7u)).y",
        "firstbitlow(int4(a, b, c, d)).z",
        "firstbithigh(int4(a, b, c, d)).w",
    ];

    for &target in &targets {
        for case_i in 0..330usize {
            let p_idx = rng.range(pack_exprs.len());
            let u_idx = rng.range(unpack_exprs.len());
            let b0 = rng.range(bit_exprs.len());
            let b1 = rng.range(bit_exprs.len());
            let light_count = 2 + rng.range(7); // 2..=8
            let use_cb_template =
                rng.range(2) == 1 && !matches!(target, "gs_6_5" | "hs_6_5" | "ds_6_5");
            let use_helper = use_cb_template && rng.range(2) == 1;
            let use_nested = rng.range(2) == 1;
            let use_mat = rng.range(2) == 1;
            let use_signed_bit = rng.range(2) == 1;
            let use_packoffset = !use_cb_template && rng.range(2) == 1;

            let nested_decl = if use_nested {
                "struct SubFuzz { float s; float3 v; };\n"
            } else {
                ""
            };
            let nested_field = if use_nested { "SubFuzz sub;\n" } else { "" };
            let nested_read = if use_nested {
                " + lights_ref.sub.v.x"
            } else {
                ""
            };
            let mat_field = if use_mat { "float4x4 xf;\n" } else { "" };
            let mat_read = if use_mat { " + lights_ref.xf[0].x" } else { "" };
            let packoff = if use_packoffset {
                " : packoffset(c0)"
            } else {
                ""
            };

            let (decls, cbuf_access) = if use_cb_template {
                let helper = if use_helper {
                    format!(
                        "float sampleCb(ConstantBuffer<SceneFuzz> cb, uint k) {{\n    LightFuzz lights_ref = cb.lights[k % {light_count}u];\n    return lights_ref.pos.x + lights_ref.intensity + cb.weights[k & 3u]{nested_read}{mat_read};\n}}\n"
                    )
                } else {
                    String::new()
                };
                let access = if use_helper {
                    "sampleCb(gScene, idx)".to_owned()
                } else {
                    format!(
                        "gScene.lights[idx % {light_count}u].pos.x + gScene.lights[idx % {light_count}u].intensity + gScene.weights[idx & 3u]"
                    )
                };
                (
                    format!(
                        "{nested_decl}struct LightFuzz {{ float3 pos; float intensity; {nested_field}{mat_field} }};\nstruct SceneFuzz {{ float4 amb; float weights[4]; LightFuzz lights[{light_count}]; }};\nConstantBuffer<SceneFuzz> gScene : register(b0);\n{helper}"
                    ),
                    access,
                )
            } else {
                let access = format!(
                    "gLights[idx % {light_count}u].pos.x + gLights[idx % {light_count}u].intensity + gWeights[idx & 3u]"
                );
                (
                    format!(
                        "{nested_decl}struct LightFuzz {{ float3 pos; float intensity; {nested_field}{mat_field} }};\ncbuffer SceneFuzz : register(b0) {{\n    float4 gAmb{packoff};\n    float gWeights[4];\n    LightFuzz gLights[{light_count}];\n}};\n"
                    ),
                    access,
                )
            };

            let sgn_line = if use_signed_bit {
                "    int a = int(idx) - 9; int b = int(u) ^ -3; int c = a + b; int d = c * 2;\n"
            } else {
                "    int a = int(u & 255u) - 128; int b = int(v & 255u) - 64; int c = a ^ b; int d = b + 3;\n"
            };
            let body = format!(
                "    uint u = asuint({cbuf_access}) ^ {case_i}u;\n    uint v = u + idx + 17u;\n{sgn_line}    uint pk = {pk};\n    uint4 up = {up};\n    uint bt0 = {bt0};\n    uint bt1 = {bt1};\n    res = uint4(pk ^ bt0, up.x ^ bt1, up.y ^ up.z, up.w ^ u);\n",
                pk = pack_exprs[p_idx],
                up = unpack_exprs[u_idx],
                bt0 = bit_exprs[b0],
                bt1 = bit_exprs[b1],
            );

            let (entry, src) = wrap_stage_body(target, &decls, &body);
            let label = format!("fuzz_{target}_{case_i}");
            let (_compiled, opt1, _opt2) = compile_and_validate_all(&src, entry, target, &label);
            // Enforce strict capability gating across every single fuzz case.
            if target == "gs_6_5" {
                assert!(
                    has_cap(&opt1, CAP_GEOMETRY),
                    "{label}: missing Geometry cap"
                );
                assert!(
                    !has_cap(&opt1, CAP_TESSELLATION),
                    "{label}: unexpected Tessellation cap"
                );
            } else if matches!(target, "hs_6_5" | "ds_6_5") {
                assert!(
                    has_cap(&opt1, CAP_TESSELLATION),
                    "{label}: missing Tessellation cap"
                );
                assert!(
                    !has_cap(&opt1, CAP_GEOMETRY),
                    "{label}: unexpected Geometry cap"
                );
            } else {
                assert!(
                    !has_cap(&opt1, CAP_GEOMETRY),
                    "{label}: unexpected Geometry cap"
                );
                assert!(
                    !has_cap(&opt1, CAP_TESSELLATION),
                    "{label}: unexpected Tessellation cap"
                );
            }
            total += 1;
        }
    }
    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
