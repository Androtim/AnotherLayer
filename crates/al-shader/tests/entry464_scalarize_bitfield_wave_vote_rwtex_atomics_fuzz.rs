//! Entry #464 integration tests:
//! 1. Closes Entry #459's root-cause shader finding: verifies `dx12u_spirv.rs` emits
//!    SPIR-V-spec-valid scalarized per-lane `OpBitFieldInsert`, `OpBitFieldSExtract`, and
//!    `OpBitFieldUExtract` with scalar integer `Offset` and `Count` operands across all
//!    5 stages (`cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, `lib_6_5`), and verifies
//!    `validate_spirv` rejects vector `Offset`/`Count` operands.
//! 2. SM 6.6 wave vote, ballot, match, and shuffle parity (`WaveActiveBallot`,
//!    `WaveActiveAllEqual`, `WaveActiveAllTrue`, `WaveActiveAnyTrue`, `WaveIsFirstLane`,
//!    `WaveMatch`, and `WaveReadLaneAt` scalar + vector2/3/4) across all 5 stages with
//!    strict `GroupNonUniformVote` / `GroupNonUniformBallot` / `GroupNonUniformShuffle`
//!    capability gating.
//! 3. HLSL `Interlocked*` atomics on `RWTexture1D`, `RWTexture2D`, `RWTexture3D`, and
//!    `RWTexture2DArray` (`OpImageTexelPointer` + `OpAtomicIAdd`/`And`/`Or`/`Xor`/`Min`/
//!    `Max`/`Exchange`/`CompareExchange`) across `cs_6_6`, `ps_6_6`, `ms_6_5`, and `lib_6_5`,
//!    including `int`/`uint` signedness and error guards for vector/non-`.x` targets.
//! 4. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and
//!    `lib_6_5` (528 per stage; pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use std::collections::{BTreeMap, BTreeSet};

use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_CONSTANT: u16 = 43;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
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
const OP_LOOP_MERGE: u16 = 246;
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;

// SPIR-V capabilities and image formats
const CAP_IMAGE_1D: u32 = 44;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const IMAGE_FORMAT_R32I: u32 = 24;
const IMAGE_FORMAT_R32UI: u32 = 33;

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

fn collect_caps(words: &[u32]) -> BTreeSet<u32> {
    iter_spv(words)
        .into_iter()
        .filter_map(|(op, ops)| {
            (op == OP_CAPABILITY)
                .then(|| ops.first().copied())
                .flatten()
        })
        .collect()
}

fn count_op(words: &[u32], target: u16) -> usize {
    iter_spv(words)
        .into_iter()
        .filter(|(op, _)| *op == target)
        .count()
}

fn collect_storage_image_formats(words: &[u32]) -> BTreeSet<u32> {
    // OpTypeImage: ResultId, SampledType, Dim, Depth, Arrayed, MS, Sampled, ImageFormat
    iter_spv(words)
        .into_iter()
        .filter_map(|(op, ops)| {
            if op == OP_TYPE_IMAGE && ops.len() >= 8 && ops[6] == 2 {
                Some(ops[7])
            } else {
                None
            }
        })
        .collect()
}

fn assert_all_bitfield_operands_scalar(words: &[u32], label: &str) {
    let mut int_types = BTreeSet::new();
    let mut vec_types = BTreeSet::new();
    let mut id_types = BTreeMap::new();
    for (op, ops) in iter_spv(words) {
        match op {
            OP_TYPE_INT if ops.len() >= 2 => {
                int_types.insert(ops[0]);
            }
            OP_TYPE_VECTOR if ops.len() >= 2 => {
                vec_types.insert(ops[0]);
            }
            OP_CONSTANT if ops.len() >= 2 => {
                id_types.insert(ops[1], ops[0]);
            }
            // Skip debug/extension/capability/mode/type/annotation/control/store/return opcodes.
            // Keep OpExtInst (12) because GLSL umin produces the scalar Count operand.
            0..=11 | 13..=40 | 47 | 50 | 51 | 56 | 62 | 71..=76 | 99 | 224..=226 | 245..=255 => {}
            _ => {
                if ops.len() >= 2 {
                    let res_ty = ops[0];
                    if int_types.contains(&res_ty) || vec_types.contains(&res_ty) {
                        id_types.insert(ops[1], res_ty);
                    }
                }
            }
        }
    }
    for (op, ops) in iter_spv(words) {
        let (name, res_ty, off_id, cnt_id) = match op {
            OP_BIT_FIELD_INSERT => {
                assert_eq!(ops.len(), 6, "{label}: OpBitFieldInsert operand count");
                ("OpBitFieldInsert", ops[0], ops[4], ops[5])
            }
            OP_BIT_FIELD_S_EXTRACT => {
                assert_eq!(ops.len(), 5, "{label}: OpBitFieldSExtract operand count");
                ("OpBitFieldSExtract", ops[0], ops[3], ops[4])
            }
            OP_BIT_FIELD_U_EXTRACT => {
                assert_eq!(ops.len(), 5, "{label}: OpBitFieldUExtract operand count");
                ("OpBitFieldUExtract", ops[0], ops[3], ops[4])
            }
            _ => continue,
        };
        assert!(
            int_types.contains(&res_ty) && !vec_types.contains(&res_ty),
            "{label}: {name} result type %{res_ty} must be scalar integer"
        );
        for (operand_name, operand_id) in [("Offset", off_id), ("Count", cnt_id)] {
            let ty = id_types
                .get(&operand_id)
                .copied()
                .unwrap_or_else(|| panic!("{label}: {name} {operand_name} %{operand_id} untyped"));
            assert!(
                int_types.contains(&ty) && !vec_types.contains(&ty),
                "{label}: {name} {operand_name} %{operand_id} has non-scalar type %{ty}"
            );
        }
    }
}

fn compile_checked(src: &str, entry: &str, target: &str, label: &str) -> CompiledHlslSpirv {
    let opts = HlslCompileOptions {
        source_name: label,
        entry_point: entry,
        target,
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(src, &opts)
        .unwrap_or_else(|e| panic!("{label} ({target}::{entry}) failed to compile: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} ({target}::{entry}) pre-opt validate failed: {e}"));
    assert_all_bitfield_operands_scalar(&compiled.spirv.words, &format!("{label}:pre"));
    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}::{entry}) opt1 failed: {e:?}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("{label} ({target}::{entry}) post-opt validate failed: {e}"));
    assert_all_bitfield_operands_scalar(&opt1, &format!("{label}:opt1"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}::{entry}) opt2 failed: {e:?}"));
    assert_eq!(
        opt1, opt2,
        "{label} ({target}::{entry}) spv_opt not idempotent on second pass"
    );
    compiled
}

fn wrap_stage(target: &str, decls: &str, body: &str) -> (&'static str, String) {
    match target {
        "cs_6_6" => (
            "main",
            format!(
                "{decls}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n{body}\n}}\n"
            ),
        ),
        "ps_6_6" => (
            "main",
            format!(
                "{decls}\nfloat4 main(float4 pos : SV_Position) : SV_Target0 {{\nuint3 tid = uint3((uint)pos.x, (uint)pos.y, 0u);\n{body}\nreturn float4(1.0, 0.5, 0.25, 1.0);\n}}\n"
            ),
        ),
        "ms_6_5" => (
            "main",
            format!(
                "struct VOut {{ float4 pos : SV_Position; }};\n{decls}\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID, out vertices VOut verts[3], out indices uint3 tris[1]) {{\nSetMeshOutputCounts(3, 1);\n{body}\nif (tid.x < 3) {{ verts[tid.x].pos = float4(0.0, 0.0, 0.0, 1.0); }}\nif (tid.x == 0) {{ tris[0] = uint3(0, 1, 2); }}\n}}\n"
            ),
        ),
        "as_6_5" => (
            "main",
            format!(
                "struct Payload {{ uint val; }};\ngroupshared Payload gPay;\n{decls}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n{body}\ngPay.val = tid.x;\nDispatchMesh(1, 1, 1, gPay);\n}}\n"
            ),
        ),
        "lib_6_5" => (
            "RayGen",
            format!(
                "{decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\nuint3 tid = DispatchRaysIndex();\n{body}\n}}\n"
            ),
        ),
        other => panic!("unexpected target {other}"),
    }
}

#[test]
fn entry464_scalarized_bitfield_ops_all_5_stages() {
    let decls = "RWStructuredBuffer<uint4> outBuf : register(u0);";
    let body = r#"
uint4 w4 = uint4(4u, 5u, 6u, 7u);
uint4 o4 = uint4(1u, 2u, 3u, 4u);
uint4 ins4 = uint4(0xAAu, 0xBBu, 0xCCu, 0xDDu);
uint4 baseU4 = uint4(tid.x, tid.x + 1u, tid.x + 2u, tid.x + 3u);
int4 baseI4 = int4((int)tid.x, (int)tid.x - 7, (int)tid.x + 19, (int)tid.x - 42);

uint b1 = bfi(w4.x, o4.x, ins4.x, baseU4.x);
uint2 b2 = bfi(w4.xy, o4.xy, ins4.xy, baseU4.xy + uint2(10u, 11u));
uint3 b3 = bfi(w4.xyz, o4.xyz, ins4.xyz, baseU4.xyz + uint3(20u, 21u, 22u));
uint4 b4 = bfi(w4, o4, ins4, baseU4 + uint4(30u, 31u, 32u, 33u));

uint u1 = ubfe(w4.x, o4.x, baseU4.x);
uint2 u2 = ubfe(w4.xy, o4.xy, baseU4.xy + uint2(10u, 11u));
uint3 u3 = ubfe(w4.xyz, o4.xyz, baseU4.xyz + uint3(20u, 21u, 22u));
uint4 u4 = ubfe(w4, o4, baseU4 + uint4(30u, 31u, 32u, 33u));

int i1 = ibfe(w4.x, o4.x, baseI4.x);
int2 i2 = ibfe(w4.xy, o4.xy, baseI4.xy + int2(10, 11));
int3 i3 = ibfe(w4.xyz, o4.xyz, baseI4.xyz + int3(20, 21, 22));
int4 i4 = ibfe(w4, o4, baseI4 + int4(30, 31, 32, 33));

uint fold = b1 + (b2.x + b2.y) + (b3.x + b3.y + b3.z) + (b4.x + b4.y + b4.z + b4.w)
          + u1 + (u2.x + u2.y) + (u3.x + u3.y + u3.z) + (u4.x + u4.y + u4.z + u4.w);
int foldI = i1 + (i2.x + i2.y) + (i3.x + i3.y + i3.z) + (i4.x + i4.y + i4.z + i4.w);
outBuf[tid.x & 7u] = uint4(fold, asuint(foldI), b4.x, u4.x);
"#;

    for target in ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"] {
        let (entry, src) = wrap_stage(target, decls, body);
        let compiled = compile_checked(&src, entry, target, &format!("bf_{target}"));
        assert_eq!(
            count_op(&compiled.spirv.words, OP_BIT_FIELD_INSERT),
            10,
            "{target}: expected 1+2+3+4=10 scalar OpBitFieldInsert"
        );
        assert_eq!(
            count_op(&compiled.spirv.words, OP_BIT_FIELD_U_EXTRACT),
            10,
            "{target}: expected 1+2+3+4=10 scalar OpBitFieldUExtract"
        );
        assert_eq!(
            count_op(&compiled.spirv.words, OP_BIT_FIELD_S_EXTRACT),
            10,
            "{target}: expected 1+2+3+4=10 scalar OpBitFieldSExtract"
        );
    }

    // Negative check: validate_spirv must reject vector Offset/Count operands.
    let make_invalid_bf_module = |op: u16, extra_operands: usize| -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, 16, 0];
        let emit = |buf: &mut Vec<u32>, opcode: u16, ops: &[u32]| {
            buf.push((((ops.len() + 1) as u32) << 16) | u32::from(opcode));
            buf.extend_from_slice(ops);
        };
        emit(&mut w, 17, &[1]); // OpCapability Shader
        emit(&mut w, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
        emit(&mut w, 15, &[5, 6, 0x6E69_616D, 0]); // OpEntryPoint GLCompute %6 "main"
        emit(&mut w, 16, &[6, 17, 1, 1, 1]); // OpExecutionMode LocalSize 1 1 1
        emit(&mut w, 19, &[1]); // %1 void
        emit(&mut w, 33, &[2, 1]); // %2 fn void()
        emit(&mut w, 21, &[3, 32, 0]); // %3 u32
        emit(&mut w, 23, &[4, 3, 2]); // %4 v2u32
        emit(&mut w, 43, &[3, 5, 4]); // %5 u32 4
        emit(&mut w, 44, &[4, 7, 5, 5]); // %7 v2u32 (4, 4)
        emit(&mut w, 54, &[1, 6, 0, 2]); // OpFunction %6
        emit(&mut w, 248, &[8]); // OpLabel %8
        if extra_operands == 4 {
            emit(&mut w, op, &[4, 9, 7, 7, 7, 7]); // vector OpBitFieldInsert
        } else {
            emit(&mut w, op, &[4, 9, 7, 7, 7]); // vector OpBitField{S,U}Extract
        }
        emit(&mut w, 253, &[]); // OpReturn
        emit(&mut w, 56, &[]); // OpFunctionEnd
        w
    };
    for (op, extra, name) in [
        (OP_BIT_FIELD_INSERT, 4, "OpBitFieldInsert"),
        (OP_BIT_FIELD_S_EXTRACT, 3, "OpBitFieldSExtract"),
        (OP_BIT_FIELD_U_EXTRACT, 3, "OpBitFieldUExtract"),
    ] {
        let bad = make_invalid_bf_module(op, extra);
        let res = validate_spirv(&bad);
        assert!(
            res.is_err(),
            "validate_spirv must reject vector Offset/Count on {name}"
        );
    }
}

#[test]
fn entry464_wave_vote_ballot_match_shuffle_parity_and_caps() {
    let decls = "RWStructuredBuffer<uint4> outBuf : register(u0);";

    for target in ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"] {
        // 1. WaveIsFirstLane: GroupNonUniform only (no Vote, Ballot, Shuffle).
        let (entry, src) = wrap_stage(
            target,
            decls,
            "bool f = WaveIsFirstLane();\noutBuf[tid.x & 7u] = uint4(f ? 1u : 0u, 0u, 0u, 0u);",
        );
        let c = compile_checked(&src, entry, target, &format!("wave_first_{target}"));
        let caps = collect_caps(&c.spirv.words);
        assert!(caps.contains(&CAP_GROUP_NON_UNIFORM), "{target}: elect cap");
        assert!(
            !caps.contains(&CAP_GROUP_NON_UNIFORM_VOTE),
            "{target}: elect must not request Vote"
        );
        assert!(
            !caps.contains(&CAP_GROUP_NON_UNIFORM_BALLOT),
            "{target}: elect must not request Ballot"
        );
        assert!(
            !caps.contains(&CAP_GROUP_NON_UNIFORM_SHUFFLE),
            "{target}: elect must not request Shuffle"
        );
        assert!(
            count_op(&c.spirv.words, OP_GROUP_NON_UNIFORM_ELECT) >= 1,
            "{target}: missing OpGroupNonUniformElect"
        );

        // 2. WaveActiveAllTrue / AnyTrue / AllEqual (scalar + vec2/3/4): Vote only.
        let vote_body = r#"
bool a = WaveActiveAllTrue(tid.x < 16u);
bool b = WaveActiveAnyTrue(tid.x == 3u);
bool e1 = WaveActiveAllEqual(tid.x & 3u);
bool2 e2 = WaveActiveAllEqual(uint2(tid.x & 1u, 7u));
bool3 e3 = WaveActiveAllEqual(float3((float)tid.x, 1.0, 2.0));
bool4 e4 = WaveActiveAllEqual(int4((int)tid.x, 2, 3, 4));
uint mask = (a ? 1u : 0u) | (b ? 2u : 0u) | (e1 ? 4u : 0u) | (e2.y ? 8u : 0u) | (e3.z ? 16u : 0u) | (e4.w ? 32u : 0u);
outBuf[tid.x & 7u] = uint4(mask, e4.x ? 1u : 0u, 0u, 0u);
"#;
        let (entry, src) = wrap_stage(target, decls, vote_body);
        let c = compile_checked(&src, entry, target, &format!("wave_vote_{target}"));
        let caps = collect_caps(&c.spirv.words);
        assert!(caps.contains(&CAP_GROUP_NON_UNIFORM), "{target}: vote base");
        assert!(
            caps.contains(&CAP_GROUP_NON_UNIFORM_VOTE),
            "{target}: vote cap"
        );
        assert!(
            !caps.contains(&CAP_GROUP_NON_UNIFORM_BALLOT),
            "{target}: vote must not request Ballot"
        );
        assert!(
            !caps.contains(&CAP_GROUP_NON_UNIFORM_SHUFFLE),
            "{target}: vote must not request Shuffle"
        );
        assert!(count_op(&c.spirv.words, OP_GROUP_NON_UNIFORM_ALL) >= 1);
        assert!(count_op(&c.spirv.words, OP_GROUP_NON_UNIFORM_ANY) >= 1);
        assert!(
            count_op(&c.spirv.words, OP_GROUP_NON_UNIFORM_ALL_EQUAL) >= 10,
            "{target}: expected 1+2+3+4=10 OpGroupNonUniformAllEqual"
        );

        // 3. WaveActiveBallot: Ballot only.
        let (entry, src) = wrap_stage(
            target,
            decls,
            "uint4 bal = WaveActiveBallot((tid.x & 1u) == 0u);\noutBuf[tid.x & 7u] = bal;",
        );
        let c = compile_checked(&src, entry, target, &format!("wave_ballot_{target}"));
        let caps = collect_caps(&c.spirv.words);
        assert!(caps.contains(&CAP_GROUP_NON_UNIFORM));
        assert!(caps.contains(&CAP_GROUP_NON_UNIFORM_BALLOT));
        assert!(!caps.contains(&CAP_GROUP_NON_UNIFORM_VOTE));
        assert!(!caps.contains(&CAP_GROUP_NON_UNIFORM_SHUFFLE));
        assert!(count_op(&c.spirv.words, OP_GROUP_NON_UNIFORM_BALLOT) >= 1);

        // 4. WaveMatch (scalar + vec2/3/4 across uint/int/float/bool): Ballot only.
        let match_body = r#"
uint4 mu = WaveMatch(tid.x & 3u);
uint4 mf = WaveMatch((float)(tid.x & 3u));
uint4 mb = WaveMatch((tid.x & 1u) == 0u);
uint4 mv2 = WaveMatch(uint2(tid.x & 1u, tid.y & 1u));
uint4 mv3 = WaveMatch(float3((float)(tid.x & 1u), 2.0, 3.0));
uint4 mv4 = WaveMatch(int4((int)(tid.x & 1u), 1, 2, 3));
outBuf[tid.x & 7u] = mu ^ mf ^ mb ^ mv2 ^ mv3 ^ mv4;
"#;
        let (entry, src) = wrap_stage(target, decls, match_body);
        let c = compile_checked(&src, entry, target, &format!("wave_match_{target}"));
        let caps = collect_caps(&c.spirv.words);
        assert!(caps.contains(&CAP_GROUP_NON_UNIFORM));
        assert!(caps.contains(&CAP_GROUP_NON_UNIFORM_BALLOT));
        assert!(!caps.contains(&CAP_GROUP_NON_UNIFORM_VOTE));
        assert!(!caps.contains(&CAP_GROUP_NON_UNIFORM_SHUFFLE));
        assert!(
            count_op(&c.spirv.words, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST) >= 12,
            "{target}: expected scalar+vec2+vec3+vec4 broadcast-first ops in WaveMatch"
        );
        assert!(
            count_op(&c.spirv.words, OP_GROUP_NON_UNIFORM_BALLOT) >= 6,
            "{target}: expected 6 ballots for 6 WaveMatch calls"
        );
        assert!(
            count_op(&c.spirv.words, OP_LOOP_MERGE) >= 6,
            "{target}: expected structured loop per WaveMatch"
        );

        // 5. WaveReadLaneAt (scalar + vec2/3/4): Shuffle only.
        let shuf_body = r#"
uint lane = tid.x & 3u;
uint s1 = WaveReadLaneAt(tid.x + 10u, lane);
uint2 s2 = WaveReadLaneAt(uint2(tid.x, tid.x + 1u), lane);
float3 s3 = WaveReadLaneAt(float3((float)tid.x, 2.0, 3.0), lane);
int4 s4 = WaveReadLaneAt(int4((int)tid.x, -1, 5, 9), lane);
outBuf[tid.x & 7u] = uint4(s1 + s2.y, asuint(s3.x + s3.z), asuint(s4.x + s4.w), s4.y);
"#;
        let (entry, src) = wrap_stage(target, decls, shuf_body);
        let c = compile_checked(&src, entry, target, &format!("wave_shuf_{target}"));
        let caps = collect_caps(&c.spirv.words);
        assert!(caps.contains(&CAP_GROUP_NON_UNIFORM));
        assert!(caps.contains(&CAP_GROUP_NON_UNIFORM_SHUFFLE));
        assert!(!caps.contains(&CAP_GROUP_NON_UNIFORM_VOTE));
        assert!(!caps.contains(&CAP_GROUP_NON_UNIFORM_BALLOT));
        assert!(count_op(&c.spirv.words, OP_GROUP_NON_UNIFORM_SHUFFLE) >= 4);
    }
}

#[test]
fn entry464_rwtexture_interlocked_atomics_all_dims_and_stages() {
    let decls = r#"
RWTexture1D<uint> tex1u : register(u0);
RWTexture1D<int> tex1i : register(u1);
RWTexture2D<uint> tex2u : register(u2);
RWTexture2D<int> tex2i : register(u3);
RWTexture3D<uint> tex3u : register(u4);
RWTexture3D<int> tex3i : register(u5);
RWTexture2DArray<uint> tex2au : register(u6);
RWTexture2DArray<int> tex2ai : register(u7);
RWStructuredBuffer<uint4> outBuf : register(u8);
"#;
    let body = r#"
uint origU = 0u;
int origI = 0;
uint c1 = tid.x & 7u;
uint2 c2 = uint2(tid.x & 7u, tid.y & 7u);
uint3 c3 = uint3(tid.x & 7u, tid.y & 7u, tid.z & 3u);

InterlockedAdd(tex1u[c1], 1u, origU);
InterlockedAnd(tex1u[c1], 0xFFu);
InterlockedMin(tex1i[c1], -5, origI);
InterlockedMax(tex1i[c1], 12);

InterlockedOr(tex2u[c2], 0x0Fu, origU);
InterlockedXor(tex2u[c2], 0xAAu);
InterlockedMin(tex2u[c2], 42u);
InterlockedMax(tex2u[c2], 99u);
InterlockedExchange(tex2i[c2], 7, origI);

InterlockedAdd(tex3u[c3], 3u);
InterlockedCompareExchange(tex3u[c3], 3u, 9u, origU);
InterlockedMin(tex3i[c3], -2);

InterlockedMax(tex2au[c3], 55u, origU);
InterlockedOr(tex2ai[c3], 1);
InterlockedCompareExchange(tex2ai[c3], 1, 2, origI);
InterlockedCompareStore(tex2au[c3], 55u, 77u);

outBuf[c1] = uint4(origU, asuint(origI), c2.x, c3.z);
"#;

    for target in ["cs_6_6", "ps_6_6", "ms_6_5", "lib_6_5"] {
        let (entry, src) = wrap_stage(target, decls, body);
        let c = compile_checked(&src, entry, target, &format!("rwtex_atom_{target}"));
        let caps = collect_caps(&c.spirv.words);
        assert!(
            caps.contains(&CAP_IMAGE_1D),
            "{target}: missing Image1D cap"
        );
        let fmts = collect_storage_image_formats(&c.spirv.words);
        assert!(
            fmts.contains(&IMAGE_FORMAT_R32UI),
            "{target}: expected R32ui storage image format"
        );
        assert!(
            fmts.contains(&IMAGE_FORMAT_R32I),
            "{target}: expected R32i storage image format"
        );
        assert_eq!(
            count_op(&c.spirv.words, OP_IMAGE_TEXEL_POINTER),
            16,
            "{target}: expected 16 OpImageTexelPointer ops"
        );
        assert!(count_op(&c.spirv.words, OP_ATOMIC_I_ADD) >= 2);
        assert!(count_op(&c.spirv.words, OP_ATOMIC_AND) >= 1);
        assert!(count_op(&c.spirv.words, OP_ATOMIC_OR) >= 2);
        assert!(count_op(&c.spirv.words, OP_ATOMIC_XOR) >= 1);
        assert!(count_op(&c.spirv.words, OP_ATOMIC_U_MIN) >= 1);
        assert!(count_op(&c.spirv.words, OP_ATOMIC_S_MIN) >= 2);
        assert!(count_op(&c.spirv.words, OP_ATOMIC_U_MAX) >= 2);
        assert!(count_op(&c.spirv.words, OP_ATOMIC_S_MAX) >= 1);
        assert!(count_op(&c.spirv.words, OP_ATOMIC_EXCHANGE) >= 1);
        assert!(count_op(&c.spirv.words, OP_ATOMIC_COMPARE_EXCHANGE) >= 3);
    }

    // Negative guards: vector RWTexture and non-.x swizzle rejected across both backends.
    for target in ["cs_6_6", "ms_6_5"] {
        let (entry, bad_vec) = wrap_stage(
            target,
            "RWTexture2D<uint4> tex : register(u0);",
            "InterlockedAdd(tex[uint2(0u, 0u)], 1u);",
        );
        let res = compile_hlsl_to_spirv(
            &bad_vec,
            &HlslCompileOptions {
                source_name: "bad_vec",
                entry_point: entry,
                target,
                defines: &[],
                flags: 0,
            },
        );
        assert!(
            res.is_err(),
            "{target}: InterlockedAdd on RWTexture2D<uint4> must fail"
        );

        let (entry, bad_swz) = wrap_stage(
            target,
            "RWTexture2D<uint> tex : register(u0);",
            "InterlockedAdd(tex[uint2(0u, 0u)].y, 1u);",
        );
        let res = compile_hlsl_to_spirv(
            &bad_swz,
            &HlslCompileOptions {
                source_name: "bad_swz",
                entry_point: entry,
                target,
                defines: &[],
                flags: 0,
            },
        );
        assert!(
            res.is_err(),
            "{target}: InterlockedAdd on RWTexture2D<uint>.y must fail"
        );
    }
}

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

    fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

#[test]
fn entry464_deterministic_fuzz_2640_cases() {
    const TARGETS: [&str; 5] = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    const CASES_PER_STAGE: usize = 528;
    let mut rng = Rng(0xE464_2640_CAFE_BABEu64);
    let mut total = 0usize;

    let rw_atom_ops = [
        "InterlockedAdd",
        "InterlockedAnd",
        "InterlockedOr",
        "InterlockedXor",
        "InterlockedMin",
        "InterlockedMax",
    ];
    let vec_dims = [1usize, 2, 3, 4];

    for target in TARGETS {
        for case_idx in 0..CASES_PER_STAGE {
            let mut decls = String::from("RWStructuredBuffer<uint4> outBuf : register(u0);\n");
            let mut body = String::from("uint acc = tid.x;\nuint origU = 0u;\nint origI = 0;\n");

            let include_bf = (case_idx % 3 == 0) || rng.pick(2) == 0;
            let include_wave = (case_idx % 3 == 1) || rng.pick(2) == 0;
            let include_rwtex = (target != "as_6_5") && ((case_idx % 3 == 2) || rng.pick(2) == 0);

            if include_bf {
                let d = vec_dims[rng.pick(vec_dims.len())];
                let w = 1 + rng.pick(12);
                let o = rng.pick(20);
                let op_kind = rng.pick(3);
                match (d, op_kind) {
                    (1, 0) => body.push_str(&format!(
                        "acc ^= bfi({w}u, {o}u, acc + 3u, tid.x ^ 0x55u);\n"
                    )),
                    (1, 1) => body.push_str(&format!("acc ^= ubfe({w}u, {o}u, acc + 11u);\n")),
                    (1, _) => body.push_str(&format!(
                        "acc ^= asuint(ibfe({w}u, {o}u, (int)acc - 17));\n"
                    )),
                    (2, 0) => body.push_str(&format!(
                        "uint2 bf2 = bfi(uint2({w}u, 5u), uint2({o}u, 2u), uint2(acc, 0xAAu), uint2(tid.x, tid.y));\nacc ^= bf2.x + bf2.y;\n"
                    )),
                    (2, 1) => body.push_str(&format!(
                        "uint2 ub2 = ubfe(uint2({w}u, 6u), uint2({o}u, 1u), uint2(acc, tid.x + 9u));\nacc ^= ub2.x + ub2.y;\n"
                    )),
                    (2, _) => body.push_str(&format!(
                        "int2 ib2 = ibfe(uint2({w}u, 7u), uint2({o}u, 3u), int2((int)acc, -9));\nacc ^= asuint(ib2.x + ib2.y);\n"
                    )),
                    (3, 0) => body.push_str(&format!(
                        "uint3 bf3 = bfi(uint3({w}u, 4u, 8u), uint3({o}u, 1u, 3u), uint3(acc, 7u, 13u), uint3(tid.x, tid.y, 99u));\nacc ^= bf3.x + bf3.z;\n"
                    )),
                    (3, 1) => body.push_str(&format!(
                        "uint3 ub3 = ubfe(uint3({w}u, 4u, 5u), uint3({o}u, 2u, 4u), uint3(acc, 19u, tid.x));\nacc ^= ub3.y + ub3.z;\n"
                    )),
                    (3, _) => body.push_str(&format!(
                        "int3 ib3 = ibfe(uint3({w}u, 4u, 6u), uint3({o}u, 1u, 5u), int3((int)acc, -3, 21));\nacc ^= asuint(ib3.x + ib3.z);\n"
                    )),
                    (_, 0) => body.push_str(&format!(
                        "uint4 bf4 = bfi(uint4({w}u, 3u, 5u, 7u), uint4({o}u, 1u, 2u, 4u), uint4(acc, 1u, 2u, 3u), uint4(tid.x, tid.y, 5u, 9u));\nacc ^= bf4.x + bf4.w;\n"
                    )),
                    (_, 1) => body.push_str(&format!(
                        "uint4 ub4 = ubfe(uint4({w}u, 3u, 6u, 8u), uint4({o}u, 2u, 3u, 1u), uint4(acc, 11u, 22u, 33u));\nacc ^= ub4.x + ub4.w;\n"
                    )),
                    _ => body.push_str(&format!(
                        "int4 ib4 = ibfe(uint4({w}u, 3u, 5u, 6u), uint4({o}u, 2u, 4u, 6u), int4((int)acc, -5, 17, -33));\nacc ^= asuint(ib4.x + ib4.w);\n"
                    )),
                }
            }

            if include_wave {
                let w_kind = rng.pick(7);
                let wd = vec_dims[rng.pick(vec_dims.len())];
                match w_kind {
                    0 => body.push_str("acc += WaveIsFirstLane() ? 1u : 0u;\n"),
                    1 => body.push_str("acc += WaveActiveAllTrue(acc < 1000u) ? 2u : 0u;\n"),
                    2 => body.push_str("acc += WaveActiveAnyTrue((acc & 1u) != 0u) ? 4u : 0u;\n"),
                    3 => {
                        let expr = match wd {
                            1 => "acc & 3u",
                            2 => "uint2(acc & 1u, 2u)",
                            3 => "float3((float)(acc & 1u), 1.0, 2.0)",
                            _ => "int4((int)(acc & 1u), 1, 2, 3)",
                        };
                        match wd {
                            1 => body.push_str(&format!(
                                "acc += WaveActiveAllEqual({expr}) ? 8u : 0u;\n"
                            )),
                            2 => body.push_str(&format!(
                                "bool2 eq2 = WaveActiveAllEqual({expr});\nacc += eq2.x ? 8u : 0u;\n"
                            )),
                            3 => body.push_str(&format!(
                                "bool3 eq3 = WaveActiveAllEqual({expr});\nacc += eq3.z ? 8u : 0u;\n"
                            )),
                            _ => body.push_str(&format!(
                                "bool4 eq4 = WaveActiveAllEqual({expr});\nacc += eq4.w ? 8u : 0u;\n"
                            )),
                        }
                    }
                    4 => body.push_str(
                        "uint4 bal = WaveActiveBallot((acc & 3u) == 0u);\nacc ^= bal.x + bal.y;\n",
                    ),
                    5 => {
                        let expr = match wd {
                            1 => {
                                if rng.pick(2) == 0 {
                                    "acc & 7u"
                                } else {
                                    "(float)(acc & 7u)"
                                }
                            }
                            2 => "uint2(acc & 3u, 5u)",
                            3 => "float3((float)(acc & 3u), 1.0, 2.0)",
                            _ => "int4((int)(acc & 3u), 0, 1, 2)",
                        };
                        body.push_str(&format!(
                            "uint4 wm = WaveMatch({expr});\nacc ^= wm.x ^ wm.y;\n"
                        ));
                    }
                    _ => {
                        let lane = rng.pick(8);
                        match wd {
                            1 => body.push_str(&format!(
                                "acc ^= WaveReadLaneAt(acc + 5u, {lane}u);\n"
                            )),
                            2 => body.push_str(&format!(
                                "uint2 sh2 = WaveReadLaneAt(uint2(acc, acc + 3u), {lane}u);\nacc ^= sh2.x + sh2.y;\n"
                            )),
                            3 => body.push_str(&format!(
                                "float3 sh3 = WaveReadLaneAt(float3((float)acc, 2.0, 4.0), {lane}u);\nacc ^= asuint(sh3.x + sh3.z);\n"
                            )),
                            _ => body.push_str(&format!(
                                "int4 sh4 = WaveReadLaneAt(int4((int)acc, -2, 6, 10), {lane}u);\nacc ^= asuint(sh4.x + sh4.w);\n"
                            )),
                        }
                    }
                }
            }

            if include_rwtex {
                let dim_kind = rng.pick(4);
                let signed = rng.pick(2) == 1;
                let elem = if signed { "int" } else { "uint" };
                let (decl_ty, coord) = match dim_kind {
                    0 => ("RWTexture1D", "tid.x & 7u"),
                    1 => ("RWTexture2D", "uint2(tid.x & 7u, tid.y & 7u)"),
                    2 => ("RWTexture3D", "uint3(tid.x & 7u, tid.y & 7u, tid.z & 3u)"),
                    _ => (
                        "RWTexture2DArray",
                        "uint3(tid.x & 7u, tid.y & 7u, tid.z & 3u)",
                    ),
                };
                decls.push_str(&format!("{decl_ty}<{elem}> rwt : register(u1);\n"));
                let style = rng.pick(3);
                match (style, signed) {
                    (0, false) => {
                        let op = rw_atom_ops[rng.pick(rw_atom_ops.len())];
                        body.push_str(&format!("{op}(rwt[{coord}], acc + 1u, origU);\nacc ^= origU;\n"));
                    }
                    (0, true) => {
                        let op = rw_atom_ops[rng.pick(rw_atom_ops.len())];
                        body.push_str(&format!("{op}(rwt[{coord}], (int)acc - 3, origI);\nacc ^= asuint(origI);\n"));
                    }
                    (1, false) => body.push_str(&format!(
                        "InterlockedExchange(rwt[{coord}], acc, origU);\nacc ^= origU;\n"
                    )),
                    (1, true) => body.push_str(&format!(
                        "InterlockedExchange(rwt[{coord}], (int)acc, origI);\nacc ^= asuint(origI);\n"
                    )),
                    (_, false) => body.push_str(&format!(
                        "InterlockedCompareExchange(rwt[{coord}], 0u, acc + 1u, origU);\nacc ^= origU;\n"
                    )),
                    (_, true) => body.push_str(&format!(
                        "InterlockedCompareExchange(rwt[{coord}], 0, (int)acc + 1, origI);\nacc ^= asuint(origI);\n"
                    )),
                }
            }

            if rng.pick(3) == 0 {
                body.push_str("if ((tid.x & 1u) != 0u) { acc = acc + 13u; }\n");
            }
            body.push_str("outBuf[tid.x & 7u] = uint4(acc, origU, asuint(origI), tid.x);\n");

            let (entry, src) = wrap_stage(target, &decls, &body);
            let label = format!("fuzz464_{target}_{case_idx}");
            compile_checked(&src, entry, target, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
