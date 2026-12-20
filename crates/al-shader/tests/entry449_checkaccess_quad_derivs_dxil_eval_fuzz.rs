//! Entry #449 integration tests:
//! 1. `CheckAccessFullyMapped(uint status)` parity across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`,
//!    and `lib_6_5` (`OpImageSparseTexelsResident` + `OpCapability SparseResidency`), closing Entry
//!    #444's `X3004` gap on DX12 Ultimate direct stages.
//! 2. SM 6.6 quad (`QuadReadLaneAt`, `QuadReadAcrossX`, `QuadReadAcrossY`,
//!    `QuadReadAcrossDiagonal`, `QuadSwapX`, `QuadSwapY`, `QuadSwapDiagonal`) and derivative
//!    (`ddx`, `ddy`, `ddx_coarse`, `ddy_coarse`, `ddx_fine`, `ddy_fine`, `fwidth`) parity across
//!    `ps_6_6`, `cs_6_6`, and `ms_6_5` with strict `GroupNonUniformQuad` and `DerivativeControl`
//!    capability gating.
//! 3. Binary DXIL container hardening for `dx.op.quadOp`, `dx.op.quadReadLaneAt`,
//!    `dx.op.checkAccessFullyMapped`, `dx.op.texture2DMSGetSamplePosition`, and
//!    `dx.op.evalSampleIndex` / `evalCentroid` / `evalSnapped` (including multi-row input lookup
//!    and negative validation checks).
//! 4. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`
//!    (528 per stage; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::WaveTarget;

// SPIR-V 1.5 constants
const OP_EXT_INST: u16 = 12;
const OP_EXTENSION: u16 = 10;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_FWIDTH: u16 = 209;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_CONSTANT: u16 = 43;

const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_DERIVATIVE_CONTROL: u32 = 51;
const CAP_INTERPOLATION_FUNCTION: u32 = 52;
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5288;

const EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR: u32 = 5289;
const DEC_LOCATION: u32 = 30;

const GLSL_INTERPOLATE_AT_CENTROID: u32 = 76;
const GLSL_INTERPOLATE_AT_SAMPLE: u32 = 77;
const GLSL_INTERPOLATE_AT_OFFSET: u32 = 78;

// LLVM 3.7 bitcode constants
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;

const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CALL: u32 = 34;

// DXIL opcodes
const DXOP_STORE_OUTPUT: u64 = 5;
const DXOP_CREATE_HANDLE: u64 = 57;
const DXOP_CHECK_ACCESS_FULLY_MAPPED: u64 = 71;
const DXOP_TEXTURE_GATHER: u64 = 73;
const DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION: u64 = 75;
const DXOP_EVAL_SNAPPED: u64 = 87;
const DXOP_EVAL_SAMPLE_INDEX: u64 = 88;
const DXOP_EVAL_CENTROID: u64 = 89;
const DXOP_QUAD_READ_LANE_AT: u64 = 122;
const DXOP_QUAD_OP: u64 = 123;
const DXOP_RAW_BUFFER_STORE: u64 = 140;

fn spirv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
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

fn has_cap(words: &[u32], cap: u32) -> bool {
    spirv_insts(words)
        .into_iter()
        .any(|(op, ops)| op == OP_CAPABILITY && ops.first() == Some(&cap))
}

fn has_ext(words: &[u32], name: &str) -> bool {
    spirv_insts(words).into_iter().any(|(op, ops)| {
        if op != OP_EXTENSION {
            return false;
        }
        let mut bytes = Vec::with_capacity(ops.len() * 4);
        for &w in ops {
            for b in w.to_le_bytes() {
                if b == 0 {
                    return bytes == name.as_bytes();
                }
                bytes.push(b);
            }
        }
        bytes == name.as_bytes()
    })
}

fn has_op(words: &[u32], target: u16) -> bool {
    spirv_insts(words).into_iter().any(|(op, _)| op == target)
}

fn has_exec_mode(words: &[u32], mode: u32) -> bool {
    spirv_insts(words)
        .into_iter()
        .any(|(op, ops)| op == OP_EXECUTION_MODE && ops.get(1) == Some(&mode))
}

fn has_glsl_op(words: &[u32], glsl_op: u32) -> bool {
    spirv_insts(words)
        .into_iter()
        .any(|(op, ops)| op == OP_EXT_INST && ops.get(3) == Some(&glsl_op))
}

fn quad_swap_dirs(words: &[u32]) -> Vec<u32> {
    let insts = spirv_insts(words);
    let const_u32: std::collections::BTreeMap<u32, u32> = insts
        .iter()
        .filter(|(op, ops)| *op == OP_CONSTANT && ops.len() >= 3)
        .map(|(_, ops)| (ops[1], ops[2]))
        .collect();
    insts
        .iter()
        .filter(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_QUAD_SWAP && ops.len() >= 5)
        .filter_map(|(_, ops)| const_u32.get(&ops[4]).copied())
        .collect()
}

fn var_location_map(words: &[u32]) -> std::collections::BTreeMap<u32, u32> {
    spirv_insts(words)
        .into_iter()
        .filter(|(op, ops)| *op == OP_DECORATE && ops.len() >= 3 && ops[1] == DEC_LOCATION)
        .map(|(_, ops)| (ops[0], ops[2]))
        .collect()
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn emit_vst(w: &mut BitcodeWriter, entries: &[(u64, &str)]) {
    let vb = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(id, name) in entries {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vb);
}

fn compile_validate_opt(src: &str, entry: &str, target: &str, label: &str) -> CompiledHlslSpirv {
    let out = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({target}) compile failed: {e}"));
    validate_spirv(&out.spirv.words)
        .unwrap_or_else(|e| panic!("{label} ({target}) pre-opt validate failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(out.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}) opt1 failed: {e}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("{label} ({target}) post-opt validate failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}) opt2 failed: {e}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("{label} ({target}) double-opt validate failed: {e}"));
    assert_eq!(opt1, opt2, "{label} ({target}) opt not idempotent");
    out
}

fn compile_dxil_validate_opt(dxbc: &[u8], label: &str) -> Vec<u32> {
    let (compiled, _) = compile_dxil_to_spirv(
        dxbc,
        label,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .unwrap_or_else(|e| panic!("{label} DXIL compile failed: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} DXIL pre-opt validate failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} DXIL opt1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("{label} DXIL post-opt validate failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} DXIL opt2 failed: {e}"));
    validate_spirv(&opt2)
        .unwrap_or_else(|e| panic!("{label} DXIL double-opt validate failed: {e}"));
    assert_eq!(opt1, opt2, "{label} DXIL opt not idempotent");
    opt1
}

fn compile_dxil_expect_err(dxbc: &[u8], label: &str) -> String {
    let res = compile_dxil_to_spirv(
        dxbc,
        label,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    );
    match res {
        Ok(_) => panic!("{label} expected error but succeeded"),
        Err(e) => e.to_string(),
    }
}

fn wrap_dxil_bc(stage: DxbcProgramStage, bitcode: &[u8]) -> Vec<u8> {
    let dxil = wrap_bitcode_as_dxil_chunk(stage, 6, 6, bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

// ============================================================================
// 1. CheckAccessFullyMapped parity across all 5 stages
// ============================================================================

#[test]
fn entry449_checkaccess_fully_mapped_parity_all_stages() {
    let cases = [
        (
            "cs_6_6",
            r#"
Texture2D<float4> tex2d : register(t0);
SamplerState samp0 : register(s0);
SamplerComparisonState scmp0 : register(s1);
RWStructuredBuffer<uint> outBuf : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint st0 = 0, st1 = 0;
    float4 g0 = tex2d.GatherRed(samp0, float2(0.5, 0.5), int2(1, -1), st0);
    float4 g1 = tex2d.GatherCmpRed(scmp0, float2(0.5, 0.5), 0.5, int2(-1, 1), st1);
    bool ok0 = CheckAccessFullyMapped(st0);
    bool ok1 = CheckAccessFullyMapped(st1);
    outBuf[tid.x] = (ok0 && ok1) ? asuint(g0.x + g1.x) : 0u;
}"#,
        ),
        (
            "ps_6_6",
            r#"
Texture2D<float4> tex2d : register(t0);
SamplerState samp0 : register(s0);
SamplerComparisonState scmp0 : register(s1);
struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 main(PSIn i) : SV_Target0 {
    uint st0 = 0, st1 = 0;
    float4 g0 = tex2d.GatherRed(samp0, i.uv, int2(0, 1), st0);
    float4 g1 = tex2d.GatherCmpRed(scmp0, i.uv, 0.25, int2(1, 0), st1);
    float ok = (CheckAccessFullyMapped(st0) && CheckAccessFullyMapped(st1)) ? 1.0 : 0.0;
    return float4(g0.x, g1.x, ok, 1.0);
}"#,
        ),
        (
            "ms_6_5",
            r#"
Texture2D<float4> tex2d : register(t0);
SamplerState samp0 : register(s0);
SamplerComparisonState scmp0 : register(s1);
struct VOut { float4 pos : SV_Position; float4 col : COLOR0; };
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, out vertices VOut v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    uint st0 = 0, st1 = 0;
    float4 g0 = tex2d.GatherRed(samp0, float2(0.5, 0.5), int2(1, 0), st0);
    float4 g1 = tex2d.GatherCmpRed(scmp0, float2(0.5, 0.5), 0.5, int2(0, 1), st1);
    float ok = (CheckAccessFullyMapped(st0) && CheckAccessFullyMapped(st1)) ? 1.0 : 0.0;
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    float4 c = float4(g0.x, g1.x, ok, 1.0);
    v[0].col = c;
    v[1].col = c;
    v[2].col = c;
    t[0] = uint3(0, 1, 2);
}"#,
        ),
        (
            "as_6_5",
            r#"
struct Payload { uint ok; float v; };
Texture2D<float4> tex2d : register(t0);
SamplerState samp0 : register(s0);
groupshared Payload s_pay;
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint st = 0;
    float4 g = tex2d.GatherRed(samp0, float2(0.5, 0.5), int2(0, 0), st);
    s_pay.ok = CheckAccessFullyMapped(st) ? 1u : 0u;
    s_pay.v = g.x;
    DispatchMesh(1, 1, 1, s_pay);
}"#,
        ),
        (
            "lib_6_5",
            r#"
Texture2D<float4> tex2d : register(t0);
SamplerState samp0 : register(s0);
SamplerComparisonState scmp0 : register(s1);
RWTexture2D<float4> outTex : register(u0);
[shader("raygeneration")]
void main() {
    uint st0 = 0, st1 = 0;
    float4 g0 = tex2d.GatherRed(samp0, float2(0.5, 0.5), int2(0, 1), st0);
    float4 g1 = tex2d.GatherCmpRed(scmp0, float2(0.5, 0.5), 0.5, int2(1, 0), st1);
    float ok = (CheckAccessFullyMapped(st0) && CheckAccessFullyMapped(st1)) ? 1.0 : 0.0;
    outTex[uint2(0, 0)] = float4(g0.x, g1.x, ok, 1.0);
}"#,
        ),
    ];

    for (target, src) in cases {
        let out = compile_validate_opt(src, "main", target, "checkaccess_all_stages");
        let words = &out.spirv.words;
        assert!(
            has_cap(words, CAP_SPARSE_RESIDENCY),
            "{target} must declare OpCapability SparseResidency"
        );
        assert!(
            has_op(words, OP_IMAGE_SPARSE_GATHER),
            "{target} must emit OpImageSparseGather"
        );
        assert!(
            has_op(words, OP_IMAGE_SPARSE_TEXELS_RESIDENT),
            "{target} must emit OpImageSparseTexelsResident"
        );
        if target != "as_6_5" {
            assert!(
                has_op(words, OP_IMAGE_SPARSE_DREF_GATHER),
                "{target} must emit OpImageSparseDrefGather"
            );
        }
    }

    // Arity diagnostics on direct DX12U stages
    for target in ["ms_6_5", "as_6_5", "lib_6_5"] {
        let bad_src = match target {
            "ms_6_5" => {
                r#"
struct VOut { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    bool b = CheckAccessFullyMapped(1u, 2u);
    float4 p0 = float4(b ? 1.0 : 0.0, 0.0, 0.0, 1.0);
    v[0].pos = p0;
    v[1].pos = p0;
    v[2].pos = p0;
    t[0] = uint3(0, 1, 2);
}"#
            }
            "as_6_5" => {
                r#"
struct Payload { uint ok; };
groupshared Payload s_pay;
[numthreads(1, 1, 1)]
void main() {
    bool b = CheckAccessFullyMapped();
    s_pay.ok = b ? 1u : 0u;
    DispatchMesh(1, 1, 1, s_pay);
}"#
            }
            _ => {
                r#"
RWTexture2D<float4> outTex : register(u0);
[shader("raygeneration")]
void main() {
    bool b = CheckAccessFullyMapped(1u, 2u);
    outTex[uint2(0, 0)] = float4(b ? 1.0 : 0.0, 0.0, 0.0, 1.0);
}"#
            }
        };
        let err = compile_hlsl_to_spirv(
            bad_src,
            &HlslCompileOptions {
                source_name: "bad_checkaccess",
                entry_point: "main",
                target,
                defines: &[],
                flags: 0,
            },
        )
        .expect_err("bad arity CheckAccessFullyMapped must fail");
        assert!(
            err.message.contains("X3013"),
            "{target}: unexpected error {err}"
        );
    }
}

// ============================================================================
// 2. SM 6.6 Quad intrinsics + strict GroupNonUniformQuad capability gating
// ============================================================================

#[test]
fn entry449_sm66_quad_intrinsics_and_strict_cap_gating() {
    let quad_cases = [
        (
            "cs_6_6",
            r#"
RWStructuredBuffer<float4> outBuf : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float x = float(tid.x);
    float b = QuadReadLaneAt(x, 2u);
    float rx = QuadReadAcrossX(b);
    float ry = QuadReadAcrossY(rx);
    float rd = QuadReadAcrossDiagonal(ry);
    float sx = QuadSwapX(rd);
    float sy = QuadSwapY(sx);
    float sd = QuadSwapDiagonal(sy);
    outBuf[tid.x] = float4(b, rx, ry, sd);
}"#,
        ),
        (
            "ps_6_6",
            r#"
struct PSIn { float4 pos : SV_Position; float4 uv : TEXCOORD0; };
float4 main(PSIn i) : SV_Target0 {
    float4 b = QuadReadLaneAt(i.uv, 1u);
    float4 rx = QuadReadAcrossX(b);
    float4 ry = QuadReadAcrossY(rx);
    float4 rd = QuadReadAcrossDiagonal(ry);
    float4 sx = QuadSwapX(rd);
    float4 sy = QuadSwapY(sx);
    float4 sd = QuadSwapDiagonal(sy);
    return sd;
}"#,
        ),
        (
            "ms_6_5",
            r#"
struct VOut { float4 pos : SV_Position; float4 col : COLOR0; };
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, out vertices VOut v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    float x = float(gtid.x);
    float b = QuadReadLaneAt(x, 0u);
    float rx = QuadReadAcrossX(b);
    float ry = QuadReadAcrossY(rx);
    float rd = QuadReadAcrossDiagonal(ry);
    float sx = QuadSwapX(rd);
    float sy = QuadSwapY(sx);
    float sd = QuadSwapDiagonal(sy);
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    float4 c = float4(b, sx, sy, sd);
    v[0].col = c;
    v[1].col = c;
    v[2].col = c;
    t[0] = uint3(0, 1, 2);
}"#,
        ),
        (
            "as_6_5",
            r#"
struct Payload { float4 v; };
groupshared Payload s_pay;
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    float x = float(gtid.x);
    float b = QuadReadLaneAt(x, 3u);
    float rx = QuadReadAcrossX(b);
    float ry = QuadReadAcrossY(rx);
    float rd = QuadReadAcrossDiagonal(ry);
    float sx = QuadSwapX(rd);
    float sy = QuadSwapY(sx);
    float sd = QuadSwapDiagonal(sy);
    s_pay.v = float4(b, sx, sy, sd);
    DispatchMesh(1, 1, 1, s_pay);
}"#,
        ),
        (
            "lib_6_5",
            r#"
RWTexture2D<float4> outTex : register(u0);
[shader("raygeneration")]
void main() {
    float x = 1.5;
    float b = QuadReadLaneAt(x, 1u);
    float rx = QuadReadAcrossX(b);
    float ry = QuadReadAcrossY(rx);
    float rd = QuadReadAcrossDiagonal(ry);
    float sx = QuadSwapX(rd);
    float sy = QuadSwapY(sx);
    float sd = QuadSwapDiagonal(sy);
    outTex[uint2(0, 0)] = float4(b, sx, sy, sd);
}"#,
        ),
    ];

    for (target, src) in quad_cases {
        let out = compile_validate_opt(src, "main", target, "quad_all_ops");
        let words = &out.spirv.words;
        assert!(
            has_cap(words, CAP_GROUP_NON_UNIFORM),
            "{target} must declare GroupNonUniform"
        );
        assert!(
            has_cap(words, CAP_GROUP_NON_UNIFORM_QUAD),
            "{target} must declare GroupNonUniformQuad"
        );
        assert!(
            has_op(words, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST),
            "{target} must emit OpGroupNonUniformQuadBroadcast"
        );
        let dirs = quad_swap_dirs(words);
        for d in [0u32, 1, 2] {
            assert!(
                dirs.contains(&d),
                "{target} missing OpGroupNonUniformQuadSwap direction {d} (got {dirs:?})"
            );
        }
    }

    // Strict gating: no quad ops -> no GroupNonUniformQuad capability
    let baseline_cases = [
        (
            "cs_6_6",
            r#"
RWStructuredBuffer<float4> outBuf : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    outBuf[tid.x] = float4(float(tid.x), 0.0, 0.0, 1.0);
}"#,
        ),
        (
            "ps_6_6",
            r#"
struct PSIn { float4 pos : SV_Position; float4 uv : TEXCOORD0; };
float4 main(PSIn i) : SV_Target0 { return i.uv; }"#,
        ),
        (
            "ms_6_5",
            r#"
struct VOut { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    t[0] = uint3(0, 1, 2);
}"#,
        ),
    ];
    for (target, src) in baseline_cases {
        let out = compile_validate_opt(src, "main", target, "quad_baseline_no_cap");
        assert!(
            !has_cap(&out.spirv.words, CAP_GROUP_NON_UNIFORM_QUAD),
            "{target} without quad ops must NOT emit GroupNonUniformQuad"
        );
    }
}

// ============================================================================
// 3. Derivatives parity across ps_6_6, cs_6_6, and ms_6_5 + strict cap gating
// ============================================================================

#[test]
fn entry449_derivatives_ps66_cs66_ms65_and_strict_cap_gating() {
    // All 7 derivative ops on ps_6_6, cs_6_6, and ms_6_5
    let ps_src = r#"
struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 main(PSIn i) : SV_Target0 {
    float2 a = ddx(i.uv) + ddy(i.uv);
    float2 b = ddx_coarse(i.uv) + ddy_coarse(i.uv);
    float2 c = ddx_fine(i.uv) + ddy_fine(i.uv);
    float2 fw = fwidth(i.uv);
    return float4(a.x + b.x, a.y + c.y, fw.x, fw.y);
}"#;
    let ps_out = compile_validate_opt(ps_src, "main", "ps_6_6", "deriv_ps66");
    let pw = &ps_out.spirv.words;
    assert!(has_cap(pw, CAP_DERIVATIVE_CONTROL));
    assert!(has_op(pw, OP_DPDX_COARSE));
    assert!(has_op(pw, OP_DPDY_COARSE));
    assert!(has_op(pw, OP_DPDX_FINE));
    assert!(has_op(pw, OP_DPDY_FINE));
    assert!(!has_cap(pw, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR));
    assert!(!has_exec_mode(pw, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR));

    let cs_src = r#"
RWStructuredBuffer<float4> outBuf : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float2 uv = float2(float(tid.x) * 0.1, float(tid.y) * 0.1);
    float2 a = ddx(uv) + ddy(uv);
    float2 b = ddx_coarse(uv) + ddy_coarse(uv);
    float2 c = ddx_fine(uv) + ddy_fine(uv);
    float2 fw = fwidth(uv);
    outBuf[tid.x + tid.y * 8] = float4(a.x + b.x, a.y + c.y, fw.x, fw.y);
}"#;
    let cs_out = compile_validate_opt(cs_src, "main", "cs_6_6", "deriv_cs66");
    let cw = &cs_out.spirv.words;
    assert!(has_ext(cw, "SPV_KHR_compute_shader_derivatives"));
    assert!(has_cap(cw, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR));
    assert!(has_exec_mode(cw, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR));
    assert!(has_cap(cw, CAP_DERIVATIVE_CONTROL));
    assert!(has_op(cw, OP_DPDX_COARSE));
    assert!(has_op(cw, OP_DPDY_COARSE));
    assert!(has_op(cw, OP_DPDX_FINE));
    assert!(has_op(cw, OP_DPDY_FINE));

    let ms_all_src = r#"
struct VOut { float4 pos : SV_Position; float4 col : COLOR0; };
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, out vertices VOut v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    float2 uv = float2(float(gtid.x) * 0.25, float(gtid.x) * 0.5);
    float2 a = ddx(uv) + ddy(uv);
    float2 b = ddx_coarse(uv) + ddy_coarse(uv);
    float2 c = ddx_fine(uv) + ddy_fine(uv);
    float2 fw = fwidth(uv);
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    float4 c = float4(a.x + b.x, a.y + c.y, fw.x, fw.y);
    v[0].col = c;
    v[1].col = c;
    v[2].col = c;
    t[0] = uint3(0, 1, 2);
}"#;
    let ms_all = compile_validate_opt(ms_all_src, "main", "ms_6_5", "deriv_ms65_all");
    let mw = &ms_all.spirv.words;
    assert!(has_ext(mw, "SPV_KHR_compute_shader_derivatives"));
    assert!(has_cap(mw, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR));
    assert!(has_exec_mode(mw, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR));
    assert!(has_cap(mw, CAP_DERIVATIVE_CONTROL));
    assert!(has_op(mw, OP_DPDX));
    assert!(has_op(mw, OP_DPDY));
    assert!(has_op(mw, OP_FWIDTH));
    assert!(has_op(mw, OP_DPDX_COARSE));
    assert!(has_op(mw, OP_DPDY_COARSE));
    assert!(has_op(mw, OP_DPDX_FINE));
    assert!(has_op(mw, OP_DPDY_FINE));

    // Strict DerivativeControl gating on ms_6_5: plain ddx/ddy/fwidth must NOT declare DerivativeControl
    let ms_plain_src = r#"
struct VOut { float4 pos : SV_Position; float4 col : COLOR0; };
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, out vertices VOut v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    float2 uv = float2(float(gtid.x) * 0.25, 0.5);
    float2 dx = ddx(uv);
    float2 dy = ddy(uv);
    float2 fw = fwidth(uv);
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    float4 c = float4(dx.x, dy.y, fw.x, fw.y);
    v[0].col = c;
    v[1].col = c;
    v[2].col = c;
    t[0] = uint3(0, 1, 2);
}"#;
    let ms_plain = compile_validate_opt(ms_plain_src, "main", "ms_6_5", "deriv_ms65_plain");
    let mpw = &ms_plain.spirv.words;
    assert!(has_ext(mpw, "SPV_KHR_compute_shader_derivatives"));
    assert!(has_cap(mpw, CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR));
    assert!(has_exec_mode(mpw, EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR));
    assert!(
        !has_cap(mpw, CAP_DERIVATIVE_CONTROL),
        "ms_6_5 plain ddx/ddy/fwidth must NOT emit DerivativeControl"
    );
    assert!(has_op(mpw, OP_DPDX));
    assert!(has_op(mpw, OP_DPDY));
    assert!(has_op(mpw, OP_FWIDTH));

    // Baseline cs_6_6 and ms_6_5 without derivatives must NOT declare compute derivatives extension/cap/mode
    let cs_base = compile_validate_opt(
        r#"
RWStructuredBuffer<float4> outBuf : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) { outBuf[tid.x] = float4(1.0, 0.0, 0.0, 1.0); }"#,
        "main",
        "cs_6_6",
        "deriv_cs66_baseline",
    );
    assert!(!has_ext(
        &cs_base.spirv.words,
        "SPV_KHR_compute_shader_derivatives"
    ));
    assert!(!has_cap(
        &cs_base.spirv.words,
        CAP_COMPUTE_DERIVATIVE_GROUP_QUADS_KHR
    ));
    assert!(!has_exec_mode(
        &cs_base.spirv.words,
        EXEC_MODE_DERIVATIVE_GROUP_QUADS_KHR
    ));
    assert!(!has_cap(&cs_base.spirv.words, CAP_DERIVATIVE_CONTROL));

    // lib_6_5 must reject derivatives cleanly with X3500
    let rt_err = compile_hlsl_to_spirv(
        r#"
RWTexture2D<float4> outTex : register(u0);
[shader("raygeneration")]
void main() {
    float d = ddx(1.0);
    outTex[uint2(0, 0)] = float4(d, 0.0, 0.0, 1.0);
}"#,
        &HlslCompileOptions {
            source_name: "deriv_rt_reject",
            entry_point: "main",
            target: "lib_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("lib_6_5 derivatives must be rejected");
    assert!(
        rt_err.message.contains("X3500"),
        "unexpected error: {rt_err}"
    );

    // ms_6_5 must reject double derivatives cleanly with X3017
    let dbl_err = compile_hlsl_to_spirv(
        r#"
struct VOut { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    double d = 1.0;
    float x = float(ddx(d));
    float4 p0 = float4(x, 0.0, 0.0, 1.0);
    v[0].pos = p0;
    v[1].pos = p0;
    v[2].pos = p0;
    t[0] = uint3(0, 1, 2);
}"#,
        &HlslCompileOptions {
            source_name: "deriv_ms_double_reject",
            entry_point: "main",
            target: "ms_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("ms_6_5 double derivatives must be rejected");
    assert!(
        dbl_err.message.contains("X3017"),
        "unexpected error: {dbl_err}"
    );
}

// ============================================================================
// 4. Binary DXIL container hardening
// ============================================================================

fn build_dxil_quad_checkaccess_cs_clean(bad_mode: u32) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..14)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5: Handle
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6: ResRet.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 2, 2, 4]); // 8: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2]); // 9: textureGather
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 2, 2]); // 10: checkAccessFullyMapped
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 3]); // 11: quadOp.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 2]); // 12: quadReadLaneAt.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 3, 2]); // 13: rawBufferStore
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3]); // 14: evalCentroid
    w.end_subblock(4, tb);

    // Module functions (IDs 0..=7)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: textureGather
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: checkAccessFullyMapped
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: quadOp
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 5: quadReadLaneAt
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 6: rawBufferStore
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 7: evalCentroid

    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.textureGather.f32"),
            (3, "dx.op.checkAccessFullyMapped"),
            (4, "dx.op.quadOp.f32"),
            (5, "dx.op.quadReadLaneAt.f32"),
            (6, "dx.op.rawBufferStore.f32"),
            (7, "dx.op.evalCentroid.f32"),
        ],
    );

    // Module constants (IDs 8..=14)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_6 = 8usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]);
    let c_0 = 9usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_1 = 10usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_2 = 11usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_4 = 12usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let c_11 = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]);
    let c_32 = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]);
    w.end_subblock(4, mcb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md_idx = 1usize;
    let push_md = |w: &mut BitcodeWriter, md_idx: &mut usize, code: u32, ops: &[u64]| -> usize {
        w.write_unabbrev(4, code, ops);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let push_md_str = |w: &mut BitcodeWriter, md_idx: &mut usize, s: &str| -> usize {
        write_str_rec(w, 4, METADATA_STRING, s);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let md_cs = push_md_str(&mut w, &mut md_idx, "cs");
    let md_6 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_6 as u64]);
    let md_sm = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_cs as u64, md_6 as u64, md_6 as u64],
    );
    let md_0 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_0 as u64]);
    let md_1 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_1 as u64]);
    let md_2 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_2 as u64]);
    let md_4 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_4 as u64]);
    let md_11 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_11 as u64]);
    let md_32 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_32 as u64]);
    let md_srv0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_2 as u64,
        ],
    );
    let md_srvs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_srv0 as u64]);
    let md_uav0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_11 as u64,
        ],
    );
    let md_uavs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_uav0 as u64]);
    let md_smp0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_0 as u64, 0, 0, md_0 as u64, md_0 as u64, md_1 as u64],
    );
    let md_smps = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_smp0 as u64]);
    let md_res = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_srvs as u64, md_uavs as u64, 0, md_smps as u64],
    );
    let md_nt = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_32 as u64, md_1 as u64, md_1 as u64],
    );
    let md_props = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_4 as u64, md_nt as u64],
    );
    let md_main_name = push_md_str(&mut w, &mut md_idx, "main");
    let md_main_fn = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[7, 0]);
    let md_ep = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_main_fn as u64,
            md_main_name as u64,
            0,
            0,
            md_props as u64,
        ],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm as u64 - 1]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_res as u64 - 1]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep as u64 - 1]);
    w.end_subblock(4, mdb);

    // Function block
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

    // Function constants (IDs 15..=28)
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let lc_op_ch = 15usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE as i64)],
    );
    let lc_op_gather = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_TEXTURE_GATHER as i64)],
    );
    let lc_op_chk = 17usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CHECK_ACCESS_FULLY_MAPPED as i64)],
    );
    let lc_op_qop = 18usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_QUAD_OP as i64)],
    );
    let lc_op_qrl = 19usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_QUAD_READ_LANE_AT as i64)],
    );
    let lc_op_rbs = 20usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_RAW_BUFFER_STORE as i64)],
    );
    let lc_op_eval = 21usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_EVAL_CENTROID as i64)],
    );
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let lc_false = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let lc_d0 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let lc_d1 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let lc_d2 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let lc_d3 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let lc_half = 27usize;
    w.write_unabbrev(4, 6, &[0x3F00_0000]); // 0.5f32 (CST_CODE_FLOAT = 6)
    let lc_zero_f = 28usize;
    w.write_unabbrev(4, 6, &[0]); // 0.0f32
    w.end_subblock(4, fcb);

    let mut next_id = 29usize;
    let call_rel =
        |w: &mut BitcodeWriter, next_id: &mut usize, callee: usize, args: &[usize]| -> usize {
            let cur = *next_id;
            let mut ops = vec![0u64, 0u64, (cur - callee) as u64];
            for &a in args {
                ops.push((cur - a) as u64);
            }
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
            *next_id += 1;
            cur
        };
    let call_void_rel = |w: &mut BitcodeWriter, cur: usize, callee: usize, args: &[usize]| {
        let mut ops = vec![0u64, 0u64, (cur - callee) as u64];
        for &a in args {
            ops.push((cur - a) as u64);
        }
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    };

    match bad_mode {
        0 => {
            // SRV=0, UAV=1, Sampler=3
            let h_srv = call_rel(
                &mut w,
                &mut next_id,
                1,
                &[lc_op_ch, c_0, c_0, c_0, lc_false],
            );
            let h_uav = call_rel(
                &mut w,
                &mut next_id,
                1,
                &[lc_op_ch, c_1, c_0, c_0, lc_false],
            );
            let h_smp = call_rel(
                &mut w,
                &mut next_id,
                1,
                &[lc_op_ch, c_2, c_0, c_0, lc_false],
            );
            let _ = h_smp;
            // createHandle class 3 = Sampler (use constant 14? we have c_0, c_1, c_2, c_4; use h_smp as class 3 via lc_d3? Wait class arg is i8 in LLVM; here c_2 is i32 2=CBV, pass c_0/c_1/c_2 or pass sampler constant!)
            // Wait: in dxil.rs createHandle class 0=SRV, 1=UAV, 2=CBV, 3=Sampler. Add a class 3? Let's just use h_srv with c_0, h_uav with c_1!
            let _ = h_srv;
            let _ = h_uav;
            let qx = call_rel(&mut w, &mut next_id, 4, &[lc_op_qop, lc_half, lc_d0]);
            let qy = call_rel(&mut w, &mut next_id, 4, &[lc_op_qop, qx, lc_d1]);
            let qd = call_rel(&mut w, &mut next_id, 4, &[lc_op_qop, qy, lc_d2]);
            let qb = call_rel(&mut w, &mut next_id, 5, &[lc_op_qrl, qd, c_2]);
            let res = call_rel(
                &mut w,
                &mut next_id,
                2,
                &[
                    lc_op_gather,
                    h_srv,
                    h_srv,
                    lc_half,
                    lc_half,
                    lc_zero_f,
                    lc_zero_f,
                    c_0,
                    c_0,
                    c_0,
                ],
            );
            // extractvalue res, 4 (status)
            let status_id = next_id;
            w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[(status_id - res) as u64, 4]);
            next_id += 1;
            let _ok = call_rel(&mut w, &mut next_id, 3, &[lc_op_chk, status_id]);
            call_void_rel(
                &mut w,
                next_id,
                6,
                &[lc_op_rbs, h_uav, c_0, c_0, qb, qb, qb, qb, lc_d1, c_4],
            );
        }
        1 => {
            let _ = call_rel(&mut w, &mut next_id, 4, &[lc_op_qop, lc_half, lc_d3]);
        }
        2 => {
            let _ = call_rel(&mut w, &mut next_id, 4, &[lc_op_qop, lc_half]);
        }
        3 => {
            let _ = call_rel(&mut w, &mut next_id, 5, &[lc_op_qrl, lc_half]);
        }
        4 => {
            let _ = call_rel(&mut w, &mut next_id, 3, &[lc_op_chk]);
        }
        _ => {
            let _ = call_rel(&mut w, &mut next_id, 7, &[lc_op_eval, c_0, c_0, lc_d0]);
        }
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

fn build_dxil_quad_checkaccess_cs_with_sampler() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[14]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5: Handle
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6: ResRet.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 2, 2, 4]); // 8: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2]); // 9: textureGather
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 2, 2]); // 10: checkAccessFullyMapped
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 3]); // 11: quadOp.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 2]); // 12: quadReadLaneAt.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 3, 2]); // 13: rawBufferStore
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: textureGather
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: checkAccessFullyMapped
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: quadOp
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 5: quadReadLaneAt
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 6: rawBufferStore

    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.textureGather.f32"),
            (3, "dx.op.checkAccessFullyMapped"),
            (4, "dx.op.quadOp.f32"),
            (5, "dx.op.quadReadLaneAt.f32"),
            (6, "dx.op.rawBufferStore.f32"),
        ],
    );

    // Module constants (IDs 7..=14)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_6 = 7usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]);
    let c_0 = 8usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_1 = 9usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_2 = 10usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_3 = 11usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    let c_4 = 12usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let c_11 = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]);
    let c_32 = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]);
    w.end_subblock(4, mcb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md_idx = 1usize;
    let push_md = |w: &mut BitcodeWriter, md_idx: &mut usize, code: u32, ops: &[u64]| -> usize {
        w.write_unabbrev(4, code, ops);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let push_md_str = |w: &mut BitcodeWriter, md_idx: &mut usize, s: &str| -> usize {
        write_str_rec(w, 4, METADATA_STRING, s);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let md_cs = push_md_str(&mut w, &mut md_idx, "cs");
    let md_6 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_6 as u64]);
    let md_sm = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_cs as u64, md_6 as u64, md_6 as u64],
    );
    let md_0 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_0 as u64]);
    let md_1 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_1 as u64]);
    let md_2 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_2 as u64]);
    let md_4 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_4 as u64]);
    let md_11 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_11 as u64]);
    let md_32 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_32 as u64]);
    let md_srv0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_2 as u64,
        ],
    );
    let md_srvs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_srv0 as u64]);
    let md_uav0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_11 as u64,
        ],
    );
    let md_uavs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_uav0 as u64]);
    let md_smp0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_0 as u64, 0, 0, md_0 as u64, md_0 as u64, md_1 as u64],
    );
    let md_smps = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_smp0 as u64]);
    let md_res = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_srvs as u64, md_uavs as u64, 0, md_smps as u64],
    );
    let md_nt = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_32 as u64, md_1 as u64, md_1 as u64],
    );
    let md_props = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_4 as u64, md_nt as u64],
    );
    let md_main_name = push_md_str(&mut w, &mut md_idx, "main");
    let md_main_fn = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[7, 0]);
    let md_ep = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_main_fn as u64,
            md_main_name as u64,
            0,
            0,
            md_props as u64,
        ],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm as u64 - 1]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_res as u64 - 1]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep as u64 - 1]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let lc_op_ch = 15usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE as i64)],
    );
    let lc_op_gather = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_TEXTURE_GATHER as i64)],
    );
    let lc_op_chk = 17usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CHECK_ACCESS_FULLY_MAPPED as i64)],
    );
    let lc_op_qop = 18usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_QUAD_OP as i64)],
    );
    let lc_op_qrl = 19usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_QUAD_READ_LANE_AT as i64)],
    );
    let lc_op_rbs = 20usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_RAW_BUFFER_STORE as i64)],
    );
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let lc_false = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let lc_d0 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let lc_d1 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let lc_d2 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let lc_half = 25usize;
    w.write_unabbrev(4, 6, &[0x3F00_0000]); // 0.5
    let lc_zero_f = 26usize;
    w.write_unabbrev(4, 6, &[0]); // 0.0
    w.end_subblock(4, fcb);

    let mut next_id = 27usize;
    let call_rel =
        |w: &mut BitcodeWriter, next_id: &mut usize, callee: usize, args: &[usize]| -> usize {
            let cur = *next_id;
            let mut ops = vec![0u64, 0u64, (cur - callee) as u64];
            for &a in args {
                ops.push((cur - a) as u64);
            }
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
            *next_id += 1;
            cur
        };
    let h_srv = call_rel(
        &mut w,
        &mut next_id,
        1,
        &[lc_op_ch, c_0, c_0, c_0, lc_false],
    );
    let h_uav = call_rel(
        &mut w,
        &mut next_id,
        1,
        &[lc_op_ch, c_1, c_0, c_0, lc_false],
    );
    let h_smp = call_rel(
        &mut w,
        &mut next_id,
        1,
        &[lc_op_ch, c_3, c_0, c_0, lc_false],
    );
    let res = call_rel(
        &mut w,
        &mut next_id,
        2,
        &[
            lc_op_gather,
            h_srv,
            h_smp,
            lc_half,
            lc_half,
            lc_zero_f,
            lc_zero_f,
            c_0,
            c_0,
            c_0,
        ],
    );
    let tex_r = next_id;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[(tex_r - res) as u64, 0]);
    next_id += 1;
    let status_id = next_id;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[(status_id - res) as u64, 4]);
    next_id += 1;
    let ok = call_rel(&mut w, &mut next_id, 3, &[lc_op_chk, status_id]);
    let qx = call_rel(&mut w, &mut next_id, 4, &[lc_op_qop, tex_r, lc_d0]);
    let qy = call_rel(&mut w, &mut next_id, 4, &[lc_op_qop, qx, lc_d1]);
    let qd = call_rel(&mut w, &mut next_id, 4, &[lc_op_qop, qy, lc_d2]);
    let qb = call_rel(&mut w, &mut next_id, 5, &[lc_op_qrl, qd, c_2]);
    // mask = c_3 (0b0011) writes x=qb (keeps quad chain + gather alive) and y=ok (keeps checkAccessFullyMapped alive)
    let cur = next_id;
    let mut ops = vec![0u64, 0u64, (cur - 6) as u64];
    for a in [lc_op_rbs, h_uav, c_0, c_0, qb, ok, qb, qb, c_3, c_4] {
        ops.push((cur - a) as u64);
    }
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

fn build_dxil_ps_msaa_pos_and_multirow_eval(truncated_eval: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..13)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[14]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5: Handle
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.SamplePos");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1]); // 6: { f32, f32 }
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 2, 2, 4]); // 8: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2]); // 9: texture2DMSGetSamplePosition
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3]); // 10: evalCentroid
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2]); // 11: evalSampleIndex
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 2, 3, 2, 2]); // 12: evalSnapped
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1]); // 13: storeOutput.f32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: texture2DMSGetSamplePosition
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: evalCentroid
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: evalSampleIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 5: evalSnapped
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 6: storeOutput.f32

    emit_vst(
        &mut w,
        &[
            (0, "main"),
            (1, "dx.op.createHandle"),
            (2, "dx.op.texture2DMSGetSamplePosition"),
            (3, "dx.op.evalCentroid.f32"),
            (4, "dx.op.evalSampleIndex.f32"),
            (5, "dx.op.evalSnapped.f32"),
            (6, "dx.op.storeOutput.f32"),
        ],
    );

    // Module constants (IDs 7..=12)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_6 = 7usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]);
    let c_0 = 8usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_1 = 9usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_2 = 10usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_3 = 11usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    let c_4 = 12usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    w.end_subblock(4, mcb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md_idx = 1usize;
    let push_md = |w: &mut BitcodeWriter, md_idx: &mut usize, code: u32, ops: &[u64]| -> usize {
        w.write_unabbrev(4, code, ops);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let push_md_str = |w: &mut BitcodeWriter, md_idx: &mut usize, s: &str| -> usize {
        write_str_rec(w, 4, METADATA_STRING, s);
        let id = *md_idx;
        *md_idx += 1;
        id
    };
    let md_ps = push_md_str(&mut w, &mut md_idx, "ps");
    let md_6 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_6 as u64]);
    let md_sm = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_ps as u64, md_6 as u64, md_6 as u64],
    );
    let md_0 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_0 as u64]);
    let md_1 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_1 as u64]);
    let md_2 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_2 as u64]);
    let md_3 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_3 as u64]);
    let md_4 = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[2, c_4 as u64]);
    // SRV t0: Texture2DMS (shape 3)
    let md_srv0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            0,
            0,
            md_0 as u64,
            md_0 as u64,
            md_1 as u64,
            md_3 as u64,
        ],
    );
    let md_srvs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_srv0 as u64]);
    let md_res = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_srvs as u64, 0, 0, 0],
    );

    // Input signature: sig_id=0, TEXCOORD0, float, rows=2, cols=4, start_row=1, start_col=0, interp=2 (linear)
    let md_tc = push_md_str(&mut w, &mut md_idx, "TEXCOORD");
    let md_idx_list = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_0 as u64]);
    let md_in0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64, // sig_id
            md_tc as u64,
            md_3 as u64, // comp_type = float (3)
            md_0 as u64, // sys_val_kind = arbitrary (0)
            md_idx_list as u64,
            md_2 as u64, // interp_mode = linear (2)
            md_2 as u64, // rows = 2 (occupies locations 1 and 2!)
            md_4 as u64, // cols = 4
            md_1 as u64, // start_row = 1
            md_0 as u64, // start_col = 0
            0,
        ],
    );
    let md_ins = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_in0 as u64]);
    let md_tgt = push_md_str(&mut w, &mut md_idx, "SV_Target");
    let md_out0 = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[
            md_0 as u64,
            md_tgt as u64,
            md_3 as u64,
            md_0 as u64,
            md_idx_list as u64,
            md_0 as u64,
            md_1 as u64,
            md_4 as u64,
            md_0 as u64,
            md_0 as u64,
            0,
        ],
    );
    let md_outs = push_md(&mut w, &mut md_idx, METADATA_NODE, &[md_out0 as u64]);
    let md_sigs = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_ins as u64, md_outs as u64, 0],
    );
    let md_main_name = push_md_str(&mut w, &mut md_idx, "main");
    let md_main_fn = push_md(&mut w, &mut md_idx, METADATA_VALUE, &[7, 0]);
    let md_ep = push_md(
        &mut w,
        &mut md_idx,
        METADATA_NODE,
        &[md_main_fn as u64, md_main_name as u64, md_sigs as u64, 0, 0],
    );
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm as u64 - 1]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_res as u64 - 1]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep as u64 - 1]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);

    // Local constants (IDs 13..=22)
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let lc_op_ch = 13usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE as i64)],
    );
    let lc_op_mspos = 14usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(
            DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION as i64,
        )],
    );
    let lc_op_ec = 15usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_EVAL_CENTROID as i64)],
    );
    let lc_op_es = 16usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_EVAL_SAMPLE_INDEX as i64)],
    );
    let lc_op_eo = 17usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_EVAL_SNAPPED as i64)],
    );
    let lc_op_out = 18usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_STORE_OUTPUT as i64)],
    );
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i1
    let lc_false = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    let lc_c0 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let lc_c1 = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let lc_c2 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    w.end_subblock(4, fcb);

    let mut next_id = 23usize;
    let call_rel =
        |w: &mut BitcodeWriter, next_id: &mut usize, callee: usize, args: &[usize]| -> usize {
            let cur = *next_id;
            let mut ops = vec![0u64, 0u64, (cur - callee) as u64];
            for &a in args {
                ops.push((cur - a) as u64);
            }
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
            *next_id += 1;
            cur
        };

    if truncated_eval {
        let _ = call_rel(&mut w, &mut next_id, 5, &[lc_op_eo, c_0, c_1, lc_c0]);
    } else {
        let h_ms = call_rel(
            &mut w,
            &mut next_id,
            1,
            &[lc_op_ch, c_0, c_0, c_0, lc_false],
        );
        let pos = call_rel(&mut w, &mut next_id, 2, &[lc_op_mspos, h_ms, c_1]);
        let px = next_id;
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[(px - pos) as u64, 0]);
        next_id += 1;
        // row = 1 on multi-row input starting at start_row=1 -> MUST target Location 2!
        let ec = call_rel(&mut w, &mut next_id, 3, &[lc_op_ec, c_0, c_1, lc_c0]);
        let es = call_rel(&mut w, &mut next_id, 4, &[lc_op_es, c_0, c_1, lc_c0, c_2]);
        let eo = call_rel(
            &mut w,
            &mut next_id,
            5,
            &[lc_op_eo, c_0, c_1, lc_c0, c_3, c_4],
        );
        for (col_c, val_id) in [(lc_c0, px), (lc_c1, ec), (lc_c2, es)] {
            let cur = next_id;
            let mut ops = vec![0u64, 0u64, (cur - 6) as u64];
            for a in [lc_op_out, c_0, c_0, col_c, val_id] {
                ops.push((cur - a) as u64);
            }
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
        }
        let cur = next_id;
        let mut ops = vec![0u64, 0u64, (cur - 6) as u64];
        for a in [lc_op_out, c_0, c_0, lc_c0, eo] {
            ops.push((cur - a) as u64);
        }
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

#[test]
fn entry449_binary_dxil_quad_checkaccess_msaa_eval_hardening() {
    // 1. Valid CS DXIL: quadOp(0,1,2) + quadReadLaneAt + sparse textureGather + checkAccessFullyMapped
    let cs_dxbc = wrap_dxil_bc(
        DxbcProgramStage::Compute,
        &build_dxil_quad_checkaccess_cs_with_sampler(),
    );
    let cs_spv = compile_dxil_validate_opt(&cs_dxbc, "entry449_dxil_cs_quad_checkaccess");
    assert!(has_cap(&cs_spv, CAP_GROUP_NON_UNIFORM));
    assert!(has_cap(&cs_spv, CAP_GROUP_NON_UNIFORM_QUAD));
    assert!(has_cap(&cs_spv, CAP_SPARSE_RESIDENCY));
    assert!(has_op(&cs_spv, OP_GROUP_NON_UNIFORM_QUAD_BROADCAST));
    assert!(has_op(&cs_spv, OP_IMAGE_SPARSE_GATHER));
    assert!(has_op(&cs_spv, OP_IMAGE_SPARSE_TEXELS_RESIDENT));
    for d in [0u32, 1, 2] {
        assert!(
            quad_swap_dirs(&cs_spv).contains(&d),
            "DXIL CS missing quadSwap direction {d}"
        );
    }

    // 2. Valid PS DXIL: texture2DMSGetSamplePosition + multi-row evalCentroid/evalSampleIndex/evalSnapped
    let ps_dxbc = wrap_dxil_bc(
        DxbcProgramStage::Pixel,
        &build_dxil_ps_msaa_pos_and_multirow_eval(false),
    );
    let ps_spv = compile_dxil_validate_opt(&ps_dxbc, "entry449_dxil_ps_mspos_eval_multirow");
    assert!(has_cap(&ps_spv, CAP_IMAGE_QUERY));
    assert!(has_op(&ps_spv, OP_IMAGE_QUERY_SAMPLES));
    assert!(has_cap(&ps_spv, CAP_INTERPOLATION_FUNCTION));
    assert!(has_cap(&ps_spv, CAP_SAMPLE_RATE_SHADING));
    assert!(has_glsl_op(&ps_spv, GLSL_INTERPOLATE_AT_CENTROID));
    assert!(has_glsl_op(&ps_spv, GLSL_INTERPOLATE_AT_SAMPLE));
    assert!(has_glsl_op(&ps_spv, GLSL_INTERPOLATE_AT_OFFSET));

    // Verify row=1 on multi-row input (start_row=1, rows=2) specifically accesses Location 2!
    let locs = var_location_map(&ps_spv);
    let insts = spirv_insts(&ps_spv);
    let accessed_locs: Vec<u32> = insts
        .iter()
        .filter(|(op, ops)| *op == OP_ACCESS_CHAIN && ops.len() >= 3)
        .filter_map(|(_, ops)| locs.get(&ops[2]).copied())
        .collect();
    assert!(
        accessed_locs.contains(&2),
        "multi-row eval*(row=1) must access Location 2 (got {accessed_locs:?})"
    );

    // 3. Negative hardening checks
    for (bad_mode, label, needle) in [
        (1u32, "dxil_bad_quad_dir", "direction"),
        (2, "dxil_trunc_quad_op", "quadOp requires 3 args"),
        (3, "dxil_trunc_quad_lane", "quadReadLaneAt requires 3 args"),
        (
            4,
            "dxil_trunc_checkaccess",
            "checkAccessFullyMapped requires 2 args",
        ),
        (5, "dxil_eval_in_cs", "only valid in pixel shaders"),
    ] {
        let bc = build_dxil_quad_checkaccess_cs_clean(bad_mode);
        let dxbc = wrap_dxil_bc(DxbcProgramStage::Compute, &bc);
        let msg = compile_dxil_expect_err(&dxbc, label);
        assert!(
            msg.contains(needle),
            "{label}: expected error containing `{needle}`, got `{msg}`"
        );
    }

    let trunc_eval_dxbc = wrap_dxil_bc(
        DxbcProgramStage::Pixel,
        &build_dxil_ps_msaa_pos_and_multirow_eval(true),
    );
    let msg = compile_dxil_expect_err(&trunc_eval_dxbc, "dxil_trunc_eval_snapped");
    assert!(
        msg.contains("dx.op.eval*"),
        "expected eval* arity error, got `{msg}`"
    );
}

// ============================================================================
// 5. 2,640 deterministic fuzz cases across cs_6_6, ps_6_6, ms_6_5, as_6_5, lib_6_5
// ============================================================================

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn entry449_deterministic_fuzz_2640_cases() {
    let mut rng = XorShift64(0xE449_5A17_C0DE_2026);
    let targets = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let gather_methods = ["GatherRed", "GatherGreen", "GatherBlue", "GatherAlpha"];
    let quad_ops = [
        "QuadReadAcrossX",
        "QuadReadAcrossY",
        "QuadReadAcrossDiagonal",
        "QuadSwapX",
        "QuadSwapY",
        "QuadSwapDiagonal",
    ];
    let deriv_ops = [
        "ddx",
        "ddy",
        "ddx_coarse",
        "ddy_coarse",
        "ddx_fine",
        "ddy_fine",
        "fwidth",
    ];

    let mut total = 0usize;
    for target in targets {
        for case_idx in 0..528usize {
            let r = rng.next();
            let mode = (r % 6) as usize;
            let gm = gather_methods[((r >> 4) as usize) % gather_methods.len()];
            let qo = quad_ops[((r >> 8) as usize) % quad_ops.len()];
            let dv = deriv_ops[((r >> 12) as usize) % deriv_ops.len()];
            let lane = ((r >> 16) as u32) & 3;
            let ox = (((r >> 20) as i32) & 7) - 3;
            let oy = (((r >> 24) as i32) & 7) - 3;
            let k = ((r >> 28) % 13) as u32 + 1;
            let sidx = ((r >> 32) % 4) as u32;

            let src = match target {
                "cs_6_6" => match mode {
                    0 | 1 => format!(
                        r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);
RWStructuredBuffer<float4> g_out : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint st = 0;
    float4 g = g_tex.{gm}(g_samp, float2(0.5, 0.5), int2({ox}, {oy}), st);
    bool ok = CheckAccessFullyMapped(st);
    float q = {qo}(g.x);
    float qb = QuadReadLaneAt(q, {lane}u);
    g_out[tid.x + tid.y * 8] = ok ? float4(qb, g.y, g.z, float({k})) : g;
}}"#
                    ),
                    2 | 3 => format!(
                        r#"
RWStructuredBuffer<float4> g_out : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    float2 uv = float2(float(tid.x + {k}) * 0.1, float(tid.y) * 0.1);
    float2 d = {dv}(uv);
    float q = {qo}(d.x);
    float qb = QuadReadLaneAt(q, {lane}u);
    g_out[tid.x + tid.y * 8] = float4(d.x, d.y, q, qb);
}}"#
                    ),
                    _ => format!(
                        r#"
Texture2DMS<float4> g_ms : register(t0);
RWStructuredBuffer<float4> g_out : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    float2 sp = g_ms.GetSamplePosition({sidx}u);
    float4 c = g_ms.Load(int2(tid.x, {k}), {sidx}, int2({ox}, {oy}));
    float2 q = float2({qo}(sp.x), QuadReadLaneAt(sp.y, {lane}u));
    g_out[tid.x] = float4(q.x, q.y, c.x, c.w);
}}"#
                    ),
                },
                "ps_6_6" => match mode {
                    0 | 1 => format!(
                        r#"
Texture2D<float4> g_tex : register(t0);
SamplerComparisonState g_scmp : register(s0);
struct PSIn {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; }};
float4 main(PSIn i) : SV_Target0 {{
    uint st = 0;
    float4 g = g_tex.GatherCmpRed(g_scmp, i.uv, 0.5, int2({ox}, {oy}), st);
    bool ok = CheckAccessFullyMapped(st);
    float q = {qo}(g.x);
    float qb = QuadReadLaneAt(q, {lane}u);
    return float4(qb, ok ? 1.0 : 0.0, g.z, float({k}) * 0.05);
}}"#
                    ),
                    2 | 3 => format!(
                        r#"
struct PSIn {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; }};
float4 main(PSIn i) : SV_Target0 {{
    float2 d = {dv}(i.uv * float({k}));
    float q = {qo}(d.x);
    float qb = QuadReadLaneAt(q, {lane}u);
    return float4(d.x, d.y, q, qb);
}}"#
                    ),
                    _ => format!(
                        r#"
Texture2DMS<float4> g_ms : register(t0);
struct PSIn {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; }};
float4 main(PSIn i) : SV_Target0 {{
    float2 sp = g_ms.GetSamplePosition({sidx}u);
    float2 d = {dv}(i.uv + sp);
    float q = {qo}(d.x);
    return float4(d.x, d.y, q, QuadReadLaneAt(sp.y, {lane}u));
}}"#
                    ),
                },
                "ms_6_5" => match mode {
                    0 | 1 => format!(
                        r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);
struct VOut {{ float4 pos : SV_Position; float4 col : COLOR0; }};
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, out vertices VOut v[3], out indices uint3 t[1]) {{
    SetMeshOutputCounts(3, 1);
    uint st = 0;
    float4 g = g_tex.{gm}(g_samp, float2(0.5, 0.5), int2({ox}, {oy}), st);
    bool ok = CheckAccessFullyMapped(st);
    float q = {qo}(g.x);
    float qb = QuadReadLaneAt(q, {lane}u);
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    float4 c = float4(qb, ok ? 1.0 : 0.0, g.y, float({k}) * 0.01);
    v[0].col = c;
    v[1].col = c;
    v[2].col = c;
    t[0] = uint3(0, 1, 2);
}}"#
                    ),
                    2 | 3 => format!(
                        r#"
struct VOut {{ float4 pos : SV_Position; float4 col : COLOR0; }};
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, out vertices VOut v[3], out indices uint3 t[1]) {{
    SetMeshOutputCounts(3, 1);
    float2 uv = float2(float(gtid.x + {k}) * 0.25, float(gtid.x) * 0.1);
    float2 d = {dv}(uv);
    float q = {qo}(d.x);
    float qb = QuadReadLaneAt(q, {lane}u);
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    float4 c = float4(d.x, d.y, q, qb);
    v[0].col = c;
    v[1].col = c;
    v[2].col = c;
    t[0] = uint3(0, 1, 2);
}}"#
                    ),
                    _ => format!(
                        r#"
Texture2DMS<float4> g_ms : register(t0);
struct VOut {{ float4 pos : SV_Position; float4 col : COLOR0; }};
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, out vertices VOut v[3], out indices uint3 t[1]) {{
    SetMeshOutputCounts(3, 1);
    float2 sp = g_ms.GetSamplePosition({sidx}u);
    float q = {qo}(sp.x + float({k}));
    float qb = QuadReadLaneAt(q, {lane}u);
    v[0].pos = float4(0.0, 0.5, 0.0, 1.0);
    v[1].pos = float4(-0.5, -0.5, 0.0, 1.0);
    v[2].pos = float4(0.5, -0.5, 0.0, 1.0);
    float4 c = float4(sp.x, sp.y, q, qb);
    v[0].col = c;
    v[1].col = c;
    v[2].col = c;
    t[0] = uint3(0, 1, 2);
}}"#
                    ),
                },
                "as_6_5" => match mode {
                    0 | 1 => format!(
                        r#"
struct Payload {{ uint ok; float v; }};
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);
groupshared Payload s_pay;
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {{
    uint st = 0;
    float4 g = g_tex.{gm}(g_samp, float2(0.5, 0.5), int2({ox}, {oy}), st);
    s_pay.ok = CheckAccessFullyMapped(st) ? {k}u : 0u;
    s_pay.v = {qo}(g.x);
    DispatchMesh(1, 1, 1, s_pay);
}}"#
                    ),
                    2 | 3 => format!(
                        r#"
struct Payload {{ uint ok; float v; }};
groupshared Payload s_pay;
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {{
    float2 uv = float2(float(gtid.x + {k}) * 0.25, 0.5);
    float2 d = {dv}(uv);
    float q = {qo}(d.x);
    s_pay.ok = {k}u;
    s_pay.v = QuadReadLaneAt(q, {lane}u);
    DispatchMesh(1, 1, 1, s_pay);
}}"#
                    ),
                    _ => format!(
                        r#"
struct Payload {{ uint ok; float v; }};
Texture2DMS<float4> g_ms : register(t0);
groupshared Payload s_pay;
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {{
    float2 sp = g_ms.GetSamplePosition({sidx}u);
    s_pay.ok = {k}u;
    s_pay.v = QuadReadLaneAt({qo}(sp.x), {lane}u);
    DispatchMesh(1, 1, 1, s_pay);
}}"#
                    ),
                },
                "lib_6_5" => match mode {
                    0 | 1 => format!(
                        r#"
Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);
RWTexture2D<float4> g_out : register(u0);
[shader("raygeneration")]
void main() {{
    uint st = 0;
    float4 g = g_tex.{gm}(g_samp, float2(0.5, 0.5), int2({ox}, {oy}), st);
    bool ok = CheckAccessFullyMapped(st);
    float q = {qo}(g.x);
    g_out[uint2(0, 0)] = float4(QuadReadLaneAt(q, {lane}u), ok ? 1.0 : 0.0, g.y, float({k}));
}}"#
                    ),
                    2 | 3 => format!(
                        r#"
Texture2D<float4> g_tex : register(t0);
SamplerComparisonState g_scmp : register(s0);
RWTexture2D<float4> g_out : register(u0);
[shader("raygeneration")]
void main() {{
    uint st = 0;
    float4 g = g_tex.GatherCmpRed(g_scmp, float2(0.5, 0.5), 0.5, int2({ox}, {oy}), st);
    bool ok = CheckAccessFullyMapped(st);
    float q = {qo}(g.x);
    g_out[uint2(0, 0)] = float4(QuadReadLaneAt(q, {lane}u), ok ? 1.0 : 0.0, g.z, float({k}));
}}"#
                    ),
                    _ => format!(
                        r#"
Texture2DMS<float4> g_ms : register(t0);
RWTexture2D<float4> g_out : register(u0);
[shader("raygeneration")]
void main() {{
    float2 sp = g_ms.GetSamplePosition({sidx}u);
    float q = {qo}(sp.x + float({k}));
    g_out[uint2(0, 0)] = float4(sp.x, sp.y, q, QuadReadLaneAt(q, {lane}u));
}}"#
                    ),
                },
                _ => unreachable!(),
            };

            let label = format!("fuzz449_{target}_{case_idx}");
            compile_validate_opt(&src, "main", target, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
