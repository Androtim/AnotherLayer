//! Entry #443 integration tests:
//! 1. `groupshared` 64-bit atomics (`InterlockedAdd64`, `InterlockedMin64`, `InterlockedMax64`,
//!    `InterlockedAnd64`, `InterlockedOr64`, `InterlockedXor64`, `InterlockedExchange64`,
//!    `InterlockedCompareExchange64`, `InterlockedCompareStore64`) on `uint64_t`/`int64_t`
//!    scalars, arrays, and mixed 32/64-bit struct fields across `cs_6_6`, `ms_6_5`, and `as_6_5`,
//!    with strict `OpCapability Int64` / `Int64Atomics` gating.
//! 2. Full `Gather*` and `GatherCmp*` parity (all 10 methods) across `Texture2D`,
//!    `Texture2DArray`, `TextureCube`, and `TextureCubeArray` in `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    and `lib_6_5`, covering no offset, `const int2` offset, dynamic `int2` offset,
//!    4-offset `ConstOffsets` overloads, and optional residency `out uint status`.
//! 3. Binary DXIL `cs_6_6` and `ps_6_6` container hardening: SM 6.6 `ResourceDescriptorHeap` /
//!    `SamplerDescriptorHeap` bindless indexing (including `select` on bindless handles),
//!    `WaveMultiPrefix*` (including `f64`, `f16`, `f32`, `i64`, `u32`, and bit count), and
//!    `Texture2D.Gather*` / `GatherCmp*` with offsets and sparse residency.
//! 4. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`
//!    (528 per stage), validated pre-opt, post-opt, and double-opt idempotent with 0 panics.

use std::collections::BTreeMap;

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::WaveTarget;

// SPIR-V 1.5 constants
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_POINTER: u16 = 32;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_F_ADD: u16 = 129;
const OP_F_MUL: u16 = 133;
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
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_SELECT: u16 = 169;

const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_IMAGE_GATHER_EXTENDED: u32 = 25;
const CAP_SPARSE_RESIDENCY: u32 = 41;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
const DEC_NON_UNIFORM: u32 = 5300;
const SC_WORKGROUP: u32 = 4;

const IMAGE_OPERAND_CONST_OFFSET: u32 = 0x08;
const IMAGE_OPERAND_OFFSET: u32 = 0x10;
const IMAGE_OPERAND_CONST_OFFSETS: u32 = 0x20;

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
const TYPE_CODE_DOUBLE: u32 = 4;
const TYPE_CODE_POINTER: u32 = 6;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_NULL: u32 = 2;
const CST_CODE_UNDEF: u32 = 3;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_AGGREGATE: u32 = 7;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;

// DXIL opcodes
const DXOP_LOAD_INPUT: u64 = 4;
const DXOP_STORE_OUTPUT: u64 = 5;
const DXOP_CREATE_HANDLE: u64 = 57;
const DXOP_CHECK_ACCESS_FULLY_MAPPED: u64 = 71;
const DXOP_TEXTURE_GATHER: u64 = 73;
const DXOP_TEXTURE_GATHER_CMP: u64 = 74;
const DXOP_THREAD_ID: u64 = 93;
const DXOP_RAW_BUFFER_STORE: u64 = 140;
const DXOP_WAVE_MULTI_PREFIX_OP: u64 = 166;
const DXOP_WAVE_MULTI_PREFIX_BIT_COUNT: u64 = 167;
const DXOP_ANNOTATE_HANDLE: u64 = 216;
const DXOP_CREATE_HANDLE_FROM_HEAP: u64 = 218;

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
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&cap))
}

fn has_op(words: &[u32], target: u16) -> bool {
    spirv_insts(words).iter().any(|(op, _)| *op == target)
}

fn has_dec(words: &[u32], dec: u32) -> bool {
    spirv_insts(words)
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&dec))
}

fn compile_validate_opt(src: &str, entry: &str, target: &str, label: &str) -> CompiledHlslSpirv {
    let res = compile_hlsl_to_spirv(
        src,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({target}): compile failed:\n{e}\n---src---\n{src}"));
    let w0 = &res.spirv.words;
    validate_spirv(w0).unwrap_or_else(|e| panic!("{label} ({target}): pre-opt invalid: {e}"));
    let (w1, _) = optimize_spirv_with_stats(w0.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}): opt #1 failed: {e}"));
    validate_spirv(&w1).unwrap_or_else(|e| panic!("{label} ({target}): post-opt invalid: {e}"));
    let (w2, _) = optimize_spirv_with_stats(w1.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}): opt #2 failed: {e}"));
    assert_eq!(w1, w2, "{label} ({target}): double-opt not idempotent");
    res
}

fn compile_dxil_validate_opt(dxbc: &[u8], label: &str) -> Vec<u32> {
    let (res, _) = compile_dxil_to_spirv(dxbc, label, WaveTarget::Wave32, None, (0, 0, 0), None)
        .unwrap_or_else(|e| panic!("{label}: compile_dxil_to_spirv failed: {e}"));
    let w0 = res.spirv.words;
    validate_spirv(&w0).unwrap_or_else(|e| panic!("{label}: pre-opt invalid: {e}"));
    let (w1, _) = optimize_spirv_with_stats(w0.clone())
        .unwrap_or_else(|e| panic!("{label}: opt #1 failed: {e}"));
    validate_spirv(&w1).unwrap_or_else(|e| panic!("{label}: post-opt invalid: {e}"));
    let (w2, _) = optimize_spirv_with_stats(w1.clone())
        .unwrap_or_else(|e| panic!("{label}: opt #2 failed: {e}"));
    assert_eq!(w1, w2, "{label}: double-opt not idempotent");
    w0
}

fn workgroup_atomic64_opcodes(words: &[u32]) -> Vec<u16> {
    let insts = spirv_insts(words);
    let mut int_widths: BTreeMap<u32, u32> = BTreeMap::new();
    let mut ptr_sc: BTreeMap<u32, u32> = BTreeMap::new();
    let mut var_sc: BTreeMap<u32, u32> = BTreeMap::new();
    let mut id_sc: BTreeMap<u32, u32> = BTreeMap::new();
    for &(op, ops) in &insts {
        match op {
            OP_TYPE_INT if ops.len() >= 2 => {
                int_widths.insert(ops[0], ops[1]);
            }
            OP_TYPE_POINTER if ops.len() >= 3 => {
                ptr_sc.insert(ops[0], ops[1]);
            }
            OP_VARIABLE if ops.len() >= 3 => {
                var_sc.insert(ops[1], ops[2]);
                id_sc.insert(ops[1], ops[2]);
            }
            65 if ops.len() >= 3 => {
                // OpAccessChain
                if let Some(&sc) = ptr_sc.get(&ops[0]) {
                    id_sc.insert(ops[1], sc);
                }
            }
            _ => {}
        }
    }
    let mut found = Vec::new();
    for &(op, ops) in &insts {
        if matches!(
            op,
            OP_ATOMIC_I_ADD
                | OP_ATOMIC_U_MIN
                | OP_ATOMIC_S_MIN
                | OP_ATOMIC_U_MAX
                | OP_ATOMIC_S_MAX
                | OP_ATOMIC_AND
                | OP_ATOMIC_OR
                | OP_ATOMIC_XOR
                | OP_ATOMIC_EXCHANGE
                | OP_ATOMIC_COMPARE_EXCHANGE
        ) && ops.len() >= 3
            && int_widths.get(&ops[0]) == Some(&64)
            && id_sc.get(&ops[2]) == Some(&SC_WORKGROUP)
        {
            found.push(op);
        }
    }
    found
}

fn gather_op_masks(words: &[u32]) -> Vec<(u16, u32)> {
    let mut out = Vec::new();
    for &(op, ops) in &spirv_insts(words) {
        if matches!(
            op,
            OP_IMAGE_GATHER
                | OP_IMAGE_DREF_GATHER
                | OP_IMAGE_SPARSE_GATHER
                | OP_IMAGE_SPARSE_DREF_GATHER
        ) {
            let mask = ops.get(5).copied().unwrap_or(0);
            out.push((op, mask));
        }
    }
    out
}

#[derive(Clone, Copy)]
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
        (self.next() as usize) % n.max(1)
    }
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev_w: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev_w, code, &ops);
}

fn rel(cur: usize, target: usize) -> u64 {
    cur.saturating_sub(target) as u64
}

fn emit_call(
    w: &mut BitcodeWriter,
    cur: &mut usize,
    has_ret: bool,
    callee_id: usize,
    args: &[usize],
) -> usize {
    let mut ops = vec![0u64, 0u64, rel(*cur, callee_id)];
    for &a in args {
        ops.push(rel(*cur, a));
    }
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    let out = *cur;
    if has_ret {
        *cur += 1;
    }
    out
}

fn emit_vst(w: &mut BitcodeWriter, entries: &[(u64, &str)]) {
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(id, name) in entries {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);
}

fn wrap_dxbc(bc: Vec<u8>, stage: DxbcProgramStage, major: u8, minor: u8) -> Vec<u8> {
    let chunk = wrap_bitcode_as_dxil_chunk(stage, major, minor, &bc);
    build_dxbc_container(&[(b"DXIL", &chunk)])
}

// ============================================================================
// Test 1: groupshared 64-bit atomics (all 9 ops, scalar/array/struct, cap gating)
// ============================================================================

#[test]
fn entry443_groupshared_atomic64_all_9_ops_and_cap_gating() {
    let body = r#"
struct GsNode64 {
    uint tag;
    uint64_t uval;
    int64_t ival;
};
groupshared uint64_t g_scalar_u;
groupshared int64_t g_scalar_i;
groupshared uint64_t g_arr_u[4];
groupshared int64_t g_arr_i[4];
groupshared GsNode64 g_node;
groupshared GsNode64 g_nodes[4];
RWByteAddressBuffer outBuf : register(u0);
"#;

    let run_ops = r#"
    uint idx = lane & 3u;
    uint64_t orig_u = 0;
    int64_t orig_i = 0;
    InterlockedAdd64(g_scalar_u, (uint64_t)3, orig_u);
    InterlockedMin64(g_arr_u[idx], (uint64_t)7, orig_u);
    InterlockedMax64(g_nodes[idx].uval, (uint64_t)11, orig_u);
    InterlockedAnd64(g_node.uval, (uint64_t)0xFF, orig_u);
    InterlockedOr64(g_scalar_u, (uint64_t)0x10, orig_u);
    InterlockedXor64(g_arr_u[idx], (uint64_t)0x5, orig_u);
    InterlockedExchange64(g_nodes[idx].uval, (uint64_t)19, orig_u);
    InterlockedCompareExchange64(g_node.uval, (uint64_t)1, (uint64_t)2, orig_u);
    InterlockedCompareStore64(g_scalar_u, (uint64_t)2, (uint64_t)9);
    InterlockedMin64(g_scalar_i, (int64_t)(-5), orig_i);
    InterlockedMax64(g_arr_i[idx], (int64_t)5, orig_i);
    InterlockedAdd64(g_nodes[idx].ival, (int64_t)(-2), orig_i);
    InterlockedCompareExchange64(g_node.ival, (int64_t)0, (int64_t)1, orig_i);
    InterlockedCompareStore64(g_scalar_i, (int64_t)1, (int64_t)(-1));
    GroupMemoryBarrierWithGroupSync();
    outBuf.Store(0, (uint)(g_scalar_u ^ (uint64_t)g_scalar_i ^ orig_u ^ (uint64_t)orig_i));
    outBuf.Store(4, (uint)(g_arr_u[idx] ^ (uint64_t)g_arr_i[idx]));
    outBuf.Store(8, (uint)(g_node.uval ^ g_nodes[idx].uval ^ (uint64_t)g_nodes[idx].ival));
"#;

    let cs_src = format!(
        "{body}\n[numthreads(8, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    uint lane = tid.x;\n{run_ops}\n}}\n"
    );
    let ms_src = format!(
        "{body}\nstruct VOut {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(8, 1, 1)]\nvoid main(uint lane : SV_GroupIndex, out vertices VOut verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n{run_ops}\n    if (lane < 3) {{ verts[lane].pos = float4(0, 0, 0, 1); }}\n    if (lane == 0) {{ tris[0] = uint3(0, 1, 2); }}\n}}\n"
    );
    let as_src = format!(
        "{body}\nstruct Payload {{ uint count; }};\ngroupshared Payload g_pl;\n[numthreads(8, 1, 1)]\nvoid main(uint lane : SV_GroupIndex) {{\n{run_ops}\n    g_pl.count = lane + 1u;\n    DispatchMesh(1, 1, 1, g_pl);\n}}\n"
    );

    let expected_ops = [
        OP_ATOMIC_I_ADD,
        OP_ATOMIC_U_MIN,
        OP_ATOMIC_U_MAX,
        OP_ATOMIC_S_MIN,
        OP_ATOMIC_S_MAX,
        OP_ATOMIC_AND,
        OP_ATOMIC_OR,
        OP_ATOMIC_XOR,
        OP_ATOMIC_EXCHANGE,
        OP_ATOMIC_COMPARE_EXCHANGE,
    ];

    for (target, src) in [
        ("cs_6_6", &cs_src),
        ("ms_6_5", &ms_src),
        ("as_6_5", &as_src),
    ] {
        let compiled = compile_validate_opt(src, "main", target, "entry443_gs_atomic64");
        let words = &compiled.spirv.words;
        assert!(has_cap(words, CAP_INT64), "{target}: missing Int64 cap");
        assert!(
            has_cap(words, CAP_INT64_ATOMICS),
            "{target}: missing Int64Atomics cap"
        );
        let wg_ops = workgroup_atomic64_opcodes(words);
        for op in expected_ops {
            assert!(
                wg_ops.contains(&op),
                "{target}: expected 64-bit Workgroup atomic opcode {op}, got {wg_ops:?}"
            );
        }
    }

    // Strict capability gating: 32-bit-only groupshared atomics emit NO Int64 / Int64Atomics.
    let cs_32 = r#"
groupshared uint g32[4];
RWByteAddressBuffer outBuf : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint orig = 0;
    InterlockedAdd(g32[tid.x & 3u], 1u, orig);
    GroupMemoryBarrierWithGroupSync();
    outBuf.Store(0, g32[0] + orig);
}
"#;
    let ms_32 = r#"
groupshared uint g32[4];
struct VOut { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void main(uint lane : SV_GroupIndex, out vertices VOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    uint orig = 0;
    InterlockedAdd(g32[lane & 3u], 1u, orig);
    if (lane < 3) { verts[lane].pos = float4((float)orig, 0, 0, 1); }
    if (lane == 0) { tris[0] = uint3(0, 1, 2); }
}
"#;
    for (target, src) in [("cs_6_6", cs_32), ("ms_6_5", ms_32)] {
        let compiled = compile_validate_opt(src, "main", target, "entry443_gs_atomic32_gate");
        let words = &compiled.spirv.words;
        assert!(
            !has_cap(words, CAP_INT64),
            "{target}: unexpected Int64 cap on 32-bit shader"
        );
        assert!(
            !has_cap(words, CAP_INT64_ATOMICS),
            "{target}: unexpected Int64Atomics cap on 32-bit shader"
        );
    }

    // Strict capability gating: groupshared uint64_t read/write without atomics omits Int64Atomics.
    let no_atom_64 = r#"
groupshared uint64_t g_rw;
struct VOut { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void main(uint lane : SV_GroupIndex, out vertices VOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    g_rw = (uint64_t)lane;
    if (lane < 3) { verts[lane].pos = float4((float)(uint)g_rw, 0, 0, 1); }
    if (lane == 0) { tris[0] = uint3(0, 1, 2); }
}
"#;
    let res_no_atom = compile_validate_opt(no_atom_64, "main", "ms_6_5", "entry443_gs_64_no_atom");
    assert!(has_cap(&res_no_atom.spirv.words, CAP_INT64));
    assert!(!has_cap(&res_no_atom.spirv.words, CAP_INT64_ATOMICS));

    // Calling *64 on a 32-bit groupshared variable must fail cleanly with X3025.
    let bad_cs = r#"
groupshared uint g_bad;
RWByteAddressBuffer outBuf : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint orig = 0;
    InterlockedAdd64(g_bad, 1, orig);
    outBuf.Store(0, orig);
}
"#;
    let bad_ms = r#"
groupshared uint g_bad;
struct VOut { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void main(uint lane : SV_GroupIndex, out vertices VOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    uint orig = 0;
    InterlockedAdd64(g_bad, 1, orig);
    if (lane < 3) { verts[lane].pos = float4((float)orig, 0, 0, 1); }
    if (lane == 0) { tris[0] = uint3(0, 1, 2); }
}
"#;
    let bad_as = r#"
groupshared uint g_bad;
struct Payload { uint v; };
groupshared Payload g_pl;
[numthreads(4, 1, 1)]
void main(uint lane : SV_GroupIndex) {
    uint orig = 0;
    InterlockedAdd64(g_bad, 1, orig);
    g_pl.v = orig;
    DispatchMesh(1, 1, 1, g_pl);
}
"#;
    for (target, bad_32) in [("cs_6_6", bad_cs), ("ms_6_5", bad_ms), ("as_6_5", bad_as)] {
        let err = compile_hlsl_to_spirv(
            bad_32,
            &HlslCompileOptions {
                source_name: "bad_atomic64.hlsl",
                entry_point: "main",
                target,
                defines: &[],
                flags: 0,
            },
        )
        .expect_err("expected X3025 for InterlockedAdd64 on 32-bit target");
        assert!(
            err.message.contains("X3025"),
            "{target}: expected X3025, got: {}",
            err.message
        );
    }
}

// ============================================================================
// Test 2: Full Gather* and GatherCmp* parity across dx12u_spirv & sm5_spirv
// ============================================================================

#[test]
fn entry443_gather_and_gathercmp_full_parity_all_backends() {
    let decls = r#"
Texture2D<float4> t2d : register(t0);
Texture2DArray<float4> t2da : register(t1);
TextureCube<float4> tcube : register(t2);
TextureCubeArray<float4> tcubea : register(t3);
SamplerState samp : register(s0);
SamplerComparisonState cmpSamp : register(s1);
"#;

    let gather_body = r#"
    float2 uv = float2(0.25, 0.75);
    float3 uv3 = float3(uv, 1.0);
    float4 uv4 = float4(uv3, 2.0);
    int2 dynOff = int2(1, -1);
    uint st = 0u;
    uint stAcc = 0u;
    float4 acc = float4(0, 0, 0, 0);

    // Texture2D: all 10 Gather*/GatherCmp* methods + const/dyn/4-offset/status overloads
    acc += t2d.Gather(samp, uv);
    acc += t2d.GatherRed(samp, uv, int2(1, 0));
    acc += t2d.GatherGreen(samp, uv, dynOff);
    acc += t2d.GatherBlue(samp, uv, int2(-1, 0), int2(0, 1), int2(1, 0), int2(0, -1));
    acc += t2d.GatherAlpha(samp, uv, st); stAcc += st;
    acc += t2d.GatherRed(samp, uv, int2(1, 1), st); stAcc += st;
    acc += t2d.GatherGreen(samp, uv, dynOff, st); stAcc += st;
    acc += t2d.GatherBlue(samp, uv, int2(-1, 0), int2(0, 1), int2(1, 0), int2(0, -1), st); stAcc += st;
    acc += t2d.GatherCmp(cmpSamp, uv, 0.5);
    acc += t2d.GatherCmpRed(cmpSamp, uv, 0.5, int2(0, 1));
    acc += t2d.GatherCmpGreen(cmpSamp, uv, 0.5, dynOff);
    acc += t2d.GatherCmpBlue(cmpSamp, uv, 0.5, int2(-1, -1), int2(1, -1), int2(1, 1), int2(-1, 1));
    acc += t2d.GatherCmpAlpha(cmpSamp, uv, 0.5, st); stAcc += st;
    acc += t2d.GatherCmpRed(cmpSamp, uv, 0.5, dynOff, st); stAcc += st;
    acc += t2d.GatherCmpGreen(cmpSamp, uv, 0.5, int2(-1, 0), int2(0, 1), int2(1, 0), int2(0, -1), st); stAcc += st;

    // Texture2DArray: all 10 methods + offsets + status
    acc += t2da.Gather(samp, uv3);
    acc += t2da.GatherRed(samp, uv3, int2(1, 0));
    acc += t2da.GatherGreen(samp, uv3, dynOff);
    acc += t2da.GatherBlue(samp, uv3, int2(-1, 0), int2(0, 1), int2(1, 0), int2(0, -1));
    acc += t2da.GatherAlpha(samp, uv3, st); stAcc += st;
    acc += t2da.GatherCmp(cmpSamp, uv3, 0.5);
    acc += t2da.GatherCmpRed(cmpSamp, uv3, 0.5, int2(0, -1));
    acc += t2da.GatherCmpGreen(cmpSamp, uv3, 0.5, dynOff);
    acc += t2da.GatherCmpBlue(cmpSamp, uv3, 0.5, int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1));
    acc += t2da.GatherCmpAlpha(cmpSamp, uv3, 0.5, st); stAcc += st;

    // TextureCube: all 10 methods + status
    acc += tcube.Gather(samp, uv3);
    acc += tcube.GatherRed(samp, uv3);
    acc += tcube.GatherGreen(samp, uv3);
    acc += tcube.GatherBlue(samp, uv3);
    acc += tcube.GatherAlpha(samp, uv3, st); stAcc += st;
    acc += tcube.GatherCmp(cmpSamp, uv3, 0.5);
    acc += tcube.GatherCmpRed(cmpSamp, uv3, 0.5);
    acc += tcube.GatherCmpGreen(cmpSamp, uv3, 0.5);
    acc += tcube.GatherCmpBlue(cmpSamp, uv3, 0.5);
    acc += tcube.GatherCmpAlpha(cmpSamp, uv3, 0.5, st); stAcc += st;

    // TextureCubeArray: all 10 methods + status
    acc += tcubea.Gather(samp, uv4);
    acc += tcubea.GatherRed(samp, uv4);
    acc += tcubea.GatherGreen(samp, uv4);
    acc += tcubea.GatherBlue(samp, uv4);
    acc += tcubea.GatherAlpha(samp, uv4, st); stAcc += st;
    acc += tcubea.GatherCmp(cmpSamp, uv4, 0.5);
    acc += tcubea.GatherCmpRed(cmpSamp, uv4, 0.5);
    acc += tcubea.GatherCmpGreen(cmpSamp, uv4, 0.5);
    acc += tcubea.GatherCmpBlue(cmpSamp, uv4, 0.5);
    acc += tcubea.GatherCmpAlpha(cmpSamp, uv4, 0.5, st); stAcc += st;
    acc += float4((float)stAcc, 0, 0, 0);
"#;

    let cs_src = format!(
        "{decls}\nRWStructuredBuffer<float4> outBuf : register(u0);\n[numthreads(1, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n{gather_body}\n    outBuf[tid.x] = acc;\n}}\n"
    );
    let ps_src = format!(
        "{decls}\nfloat4 main(float4 pos : SV_Position) : SV_Target {{\n{gather_body}\n    return acc + pos * 0.0;\n}}\n"
    );
    let ms_src = format!(
        "{decls}\nstruct VOut {{ float4 pos : SV_Position; float4 col : TEXCOORD0; }};\n[outputtopology(\"triangle\")]\n[numthreads(1, 1, 1)]\nvoid main(out vertices VOut verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n{gather_body}\n    verts[0].pos = float4(0, 0, 0, 1); verts[0].col = acc;\n    verts[1].pos = float4(1, 0, 0, 1); verts[1].col = acc;\n    verts[2].pos = float4(0, 1, 0, 1); verts[2].col = acc;\n    tris[0] = uint3(0, 1, 2);\n}}\n"
    );
    let lib_src = format!(
        "{decls}\nstruct Payload {{ float4 color; }};\n[shader(\"miss\")]\nvoid main(inout Payload pl) {{\n{gather_body}\n    pl.color = acc;\n}}\n"
    );

    for (target, src) in [
        ("cs_6_6", &cs_src),
        ("ps_6_6", &ps_src),
        ("ms_6_5", &ms_src),
        ("lib_6_5", &lib_src),
    ] {
        let compiled = compile_validate_opt(src, "main", target, "entry443_gather_parity");
        let words = &compiled.spirv.words;
        assert!(
            has_cap(words, CAP_IMAGE_GATHER_EXTENDED),
            "{target}: missing ImageGatherExtended cap"
        );
        assert!(
            has_cap(words, CAP_SPARSE_RESIDENCY),
            "{target}: missing SparseResidency cap"
        );
        let ops = gather_op_masks(words);
        assert!(
            ops.iter().any(|&(op, _)| op == OP_IMAGE_GATHER),
            "{target}: missing OpImageGather"
        );
        assert!(
            ops.iter().any(|&(op, _)| op == OP_IMAGE_DREF_GATHER),
            "{target}: missing OpImageDrefGather"
        );
        assert!(
            ops.iter().any(|&(op, _)| op == OP_IMAGE_SPARSE_GATHER),
            "{target}: missing OpImageSparseGather"
        );
        assert!(
            ops.iter().any(|&(op, _)| op == OP_IMAGE_SPARSE_DREF_GATHER),
            "{target}: missing OpImageSparseDrefGather"
        );
        assert!(
            ops.iter()
                .any(|&(_, m)| (m & IMAGE_OPERAND_CONST_OFFSET) != 0),
            "{target}: missing ConstOffset mask"
        );
        assert!(
            ops.iter().any(|&(_, m)| (m & IMAGE_OPERAND_OFFSET) != 0),
            "{target}: missing dynamic Offset mask"
        );
        assert!(
            ops.iter()
                .any(|&(_, m)| (m & IMAGE_OPERAND_CONST_OFFSETS) != 0),
            "{target}: missing 4-offset ConstOffsets mask"
        );
    }

    // Plain Gather with no offsets or residency must NOT emit ImageGatherExtended or SparseResidency.
    let plain_ps = r#"
Texture2D<float4> t2d : register(t0);
SamplerState samp : register(s0);
float4 main(float2 uv : TEXCOORD0) : SV_Target {
    return t2d.GatherRed(samp, uv);
}
"#;
    let plain_ms = r#"
Texture2D<float4> t2d : register(t0);
SamplerState samp : register(s0);
struct VOut { float4 pos : SV_Position; float4 col : TEXCOORD0; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices VOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    float4 g = t2d.GatherRed(samp, float2(0.5, 0.5));
    verts[0].pos = float4(0, 0, 0, 1); verts[0].col = g;
    verts[1].pos = float4(1, 0, 0, 1); verts[1].col = g;
    verts[2].pos = float4(0, 1, 0, 1); verts[2].col = g;
    tris[0] = uint3(0, 1, 2);
}
"#;
    for (target, src) in [("ps_6_6", plain_ps), ("ms_6_5", plain_ms)] {
        let res = compile_validate_opt(src, "main", target, "entry443_gather_plain_caps");
        assert!(
            !has_cap(&res.spirv.words, CAP_IMAGE_GATHER_EXTENDED),
            "{target}: unexpected ImageGatherExtended on plain Gather"
        );
        assert!(
            !has_cap(&res.spirv.words, CAP_SPARSE_RESIDENCY),
            "{target}: unexpected SparseResidency on plain Gather"
        );
    }
}

// ============================================================================
// Test 3: Binary DXIL cs_6_6 and ps_6_6 container hardening
//         (bindless heap select + WaveMultiPrefix* incl. f64 + Gather*/GatherCmp*)
// ============================================================================

fn build_dxil_bindless_wmp_gather_container(is_pixel: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let m = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: i32, 2: i1, 3: float, 4: double, 5: half, 6: i64, 7: i8
    // 8: %dx.types.Handle { i8* }, 9: i8*
    // 10: %dx.types.ResRet.f32 { f32, f32, f32, f32, i32 }
    // 11: %dx.types.ResourceProperties { i32, i32 }
    // 12: void ()
    // 13: handle (i32, i32, i1, i1)   createHandleFromHeap
    // 14: handle (i32, handle, rp)    annotateHandle
    // 15: handle (i32, i8, i32, i32, i1) createHandle
    // 16: i32 (i32, i32)              threadId
    // 17: f32 (i32, i32, i32, i8, i32) loadInput
    // 18: void (i32, i32, i32, i8, f32) storeOutput
    // 19: resret (i32, h, h, f32, f32, f32, f32, i32, i32, i32) textureGather
    // 20: resret (i32, h, h, f32, f32, f32, f32, i32, i32, i32, f32) textureGatherCmp
    // 21: i1 (i32, i32)               checkAccessFullyMapped
    // 22: f32 (i32, f32, i32, i32, i32, i32, i8) waveMultiPrefixOp.f32
    // 23: f64 (i32, f64, i32, i32, i32, i32, i8) waveMultiPrefixOp.f64
    // 24: f16 (i32, f16, i32, i32, i32, i32, i8) waveMultiPrefixOp.f16
    // 25: i64 (i32, i64, i32, i32, i32, i32, i8) waveMultiPrefixOp.i64
    // 26: i32 (i32, i1, i32, i32, i32, i32) waveMultiPrefixBitCount
    // 27: void (i32, h, i32, i32, i32, i32, i32, i32, i8, i32) rawBufferStore
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[28]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 3
    w.write_unabbrev(4, TYPE_CODE_DOUBLE, &[]); // 4
    w.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 5
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 6
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 9]); // 8
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 9
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3, 3, 3, 3, 1]); // 10
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "dx.types.ResourceProperties",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 1, 1, 2, 2]); // 13
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 1, 8, 11]); // 14
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 1, 7, 1, 1, 2]); // 15
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 16
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 1, 1, 7, 1]); // 17
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 7, 3]); // 18
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 10, 1, 8, 8, 3, 3, 3, 3, 1, 1, 1],
    ); // 19
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 10, 1, 8, 8, 3, 3, 3, 3, 1, 1, 1, 3],
    ); // 20
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 1]); // 21
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 3, 1, 1, 1, 1, 7]); // 22
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 4, 1, 1, 1, 1, 7]); // 23
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 5, 1, 1, 1, 1, 7]); // 24
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 6, 1, 1, 1, 1, 7]); // 25
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 2, 1, 1, 1, 1]); // 26
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 8, 1, 1, 1, 1, 1, 1, 7, 1]); // 27
    w.end_subblock(4, tb);

    // Function declarations (global value IDs 0..=14)
    let fn_decls: &[(u64, u64, &str)] = &[
        (12, 0, "main"),
        (13, 1, "dx.op.createHandleFromHeap"),
        (14, 1, "dx.op.annotateHandle"),
        (15, 1, "dx.op.createHandle"),
        (16, 1, "dx.op.threadId.i32"),
        (17, 1, "dx.op.loadInput.f32"),
        (18, 1, "dx.op.storeOutput.f32"),
        (19, 1, "dx.op.textureGather.f32"),
        (20, 1, "dx.op.textureGatherCmp.f32"),
        (21, 1, "dx.op.checkAccessFullyMapped"),
        (22, 1, "dx.op.waveMultiPrefixOp.f32"),
        (23, 1, "dx.op.waveMultiPrefixOp.f64"),
        (24, 1, "dx.op.waveMultiPrefixOp.f16"),
        (25, 1, "dx.op.waveMultiPrefixOp.i64"),
        (26, 1, "dx.op.waveMultiPrefixBitCount"),
        (27, 1, "dx.op.rawBufferStore.i32"),
    ];
    for &(ty, is_proto, _) in fn_decls {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty, 0, is_proto, 0, 0, 0, 0, 0]);
    }
    let fn_main = 0usize;
    let fn_heap = 1usize;
    let fn_ann = 2usize;
    let fn_create = 3usize;
    let fn_tid = 4usize;
    let fn_load_in = 5usize;
    let fn_store_out = 6usize;
    let fn_gather = 7usize;
    let fn_gather_cmp = 8usize;
    let fn_cafm = 9usize;
    let fn_wmp_f32 = 10usize;
    let fn_wmp_f64 = 11usize;
    let fn_wmp_f16 = 12usize;
    let fn_wmp_i64 = 13usize;
    let fn_wmp_cnt = 14usize;
    let fn_raw_st = 15usize;

    // Module constants start at global id 16
    let mut g = fn_decls.len();
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let mut push_i32 = |v: i32| -> usize {
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v as i64)]);
        let id = g;
        g += 1;
        id
    };
    let c0 = push_i32(0);
    let c1 = push_i32(1);
    let c2 = push_i32(2);
    let c4 = push_i32(4);
    let c11 = push_i32(11);
    let c_maj = push_i32(6);
    let c_min = push_i32(6);
    let c_wg = push_i32(64);
    let c_wg1 = push_i32(1);
    let c_neg1 = push_i32(-1);
    let c_rp_tex = push_i32(2); // Tex2D SRV
    let c_rp_smp = push_i32(14); // Sampler
    let c_op_heap = push_i32(DXOP_CREATE_HANDLE_FROM_HEAP as i32);
    let c_op_ann = push_i32(DXOP_ANNOTATE_HANDLE as i32);
    let c_op_create = push_i32(DXOP_CREATE_HANDLE as i32);
    let c_op_tid = push_i32(DXOP_THREAD_ID as i32);
    let c_op_load_in = push_i32(DXOP_LOAD_INPUT as i32);
    let c_op_store_out = push_i32(DXOP_STORE_OUTPUT as i32);
    let c_op_gather = push_i32(DXOP_TEXTURE_GATHER as i32);
    let c_op_gather_cmp = push_i32(DXOP_TEXTURE_GATHER_CMP as i32);
    let c_op_cafm = push_i32(DXOP_CHECK_ACCESS_FULLY_MAPPED as i32);
    let c_op_wmp = push_i32(DXOP_WAVE_MULTI_PREFIX_OP as i32);
    let c_op_wmp_cnt = push_i32(DXOP_WAVE_MULTI_PREFIX_BIT_COUNT as i32);
    let c_op_raw_st = push_i32(DXOP_RAW_BUFFER_STORE as i32);
    let c_mask_all = push_i32(-1);
    let c_f15 = push_i32(15);

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_NULL, &[]);
    let cb_false = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let cb_true = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0.5f32.to_bits() as u64]);
    let cf_half = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]);
    let cf_undef = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[1.25f64.to_bits()]);
    let cd_val = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x3C00]); // 1.0h
    let ch_val = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]);
    let ci64_val = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let ci8_0 = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let ci8_1 = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let ci8_2 = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]);
    let ci8_3 = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]);
    let ci8_4 = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]);
    let ci32_undef = g;
    g += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[11]);
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_rp_tex as u64, c0 as u64]);
    let rp_tex = g;
    g += 1;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_rp_smp as u64, c0 as u64]);
    let rp_smp = g;
    g += 1;
    w.end_subblock(4, cb);

    let vst_entries: Vec<(u64, &str)> = fn_decls
        .iter()
        .enumerate()
        .map(|(i, &(_, _, n))| (i as u64, n))
        .collect();
    emit_vst(&mut w, &vst_entries);

    // Function body for main
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = g;

    let (idx_v, uv_x, uv_y) = if is_pixel {
        let u = emit_call(
            &mut w,
            &mut cur,
            true,
            fn_load_in,
            &[c_op_load_in, c0, c0, ci8_0, ci32_undef],
        );
        let v = emit_call(
            &mut w,
            &mut cur,
            true,
            fn_load_in,
            &[c_op_load_in, c0, c0, ci8_1, ci32_undef],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, u), 1, 4]); // fptosi -> i32
        let dyn_idx = cur;
        cur += 1;
        (dyn_idx, u, v)
    } else {
        let tid = emit_call(&mut w, &mut cur, true, fn_tid, &[c_op_tid, c0]);
        (tid, cf_half, cf_half)
    };

    // Two bindless texture handles merged via LLVM `select` (exercises Select on BindlessHandle!)
    let h_tex_a = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_heap,
        &[c_op_heap, c0, cb_false, cb_false],
    );
    let h_tex_a_ann = emit_call(&mut w, &mut cur, true, fn_ann, &[c_op_ann, h_tex_a, rp_tex]);
    let h_tex_b = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_heap,
        &[c_op_heap, idx_v, cb_false, cb_true],
    );
    let h_tex_b_ann = emit_call(&mut w, &mut cur, true, fn_ann, &[c_op_ann, h_tex_b, rp_tex]);
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[
            rel(cur, h_tex_a_ann),
            rel(cur, h_tex_b_ann),
            rel(cur, cb_true),
        ],
    );
    let h_tex_sel = cur;
    cur += 1;

    // Bindless sampler handle
    let h_smp_raw = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_heap,
        &[c_op_heap, c2, cb_true, cb_true],
    );
    let h_smp = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_ann,
        &[c_op_ann, h_smp_raw, rp_smp],
    );

    // Gather with dynamic offset + sparse status
    let g_dyn = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_gather,
        &[
            c_op_gather,
            h_tex_sel,
            h_smp,
            uv_x,
            uv_y,
            cf_undef,
            cf_undef,
            idx_v,
            c_neg1,
            c1, // Green channel
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, g_dyn), 4]);
    let g_dyn_st = cur;
    cur += 1;
    let _g_dyn_ok = emit_call(&mut w, &mut cur, true, fn_cafm, &[c_op_cafm, g_dyn_st]);

    // GatherCmp with const offset + sparse status
    let gc = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_gather_cmp,
        &[
            c_op_gather_cmp,
            h_tex_sel,
            h_smp,
            uv_x,
            uv_y,
            cf_undef,
            cf_undef,
            c1,
            c2,
            c0,
            cf_half,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, gc), 4]);
    let gc_st = cur;
    cur += 1;
    let _gc_ok = emit_call(&mut w, &mut cur, true, fn_cafm, &[c_op_cafm, gc_st]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, gc), 0]);
    let gc_x = cur;
    cur += 1;

    // WaveMultiPrefix* across f32, f64 (must preserve Float64!), f16, i64, and bitCount
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, g_dyn), 0]);
    let g_dyn_x = cur;
    cur += 1;
    let mp_f32 = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_wmp_f32,
        &[c_op_wmp, gc_x, c_mask_all, c0, c0, c0, ci8_0],
    );
    let mp_f64_sum = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_wmp_f64,
        &[c_op_wmp, cd_val, c_mask_all, c0, c0, c0, ci8_0],
    );
    let mp_f64_prod = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_wmp_f64,
        &[c_op_wmp, cd_val, c_mask_all, c0, c0, c0, ci8_4],
    );
    let mp_f16 = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_wmp_f16,
        &[c_op_wmp, ch_val, c_mask_all, c0, c0, c0, ci8_0],
    );
    let mp_i64 = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_wmp_i64,
        &[c_op_wmp, ci64_val, c_mask_all, c0, c0, c0, ci8_0],
    );
    let mp_cnt = emit_call(
        &mut w,
        &mut cur,
        true,
        fn_wmp_cnt,
        &[c_op_wmp_cnt, cb_true, c_mask_all, c0, c0, c0],
    );

    // Narrow f64/f16/i64 results so every WMP result flows into a live output store.
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, mp_f64_sum), 3, 6]); // fptrunc -> f32
    let mp_f64_sum_f32 = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, mp_f64_prod), 3, 6]); // fptrunc -> f32
    let mp_f64_prod_f32 = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, mp_f16), 3, 7]); // fpext -> f32
    let mp_f16_f32 = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, mp_i64), 1, 0]); // trunc -> i32
    let mp_i64_i32 = cur;
    cur += 1;

    if is_pixel {
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out,
            &[c_op_store_out, c0, c0, ci8_0, mp_f64_sum_f32],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out,
            &[c_op_store_out, c0, c0, ci8_1, mp_f64_prod_f32],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out,
            &[c_op_store_out, c0, c0, ci8_2, mp_f16_f32],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out,
            &[c_op_store_out, c0, c0, ci8_3, g_dyn_x],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out,
            &[c_op_store_out, c1, c0, ci8_0, mp_f32],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out,
            &[c_op_store_out, c1, c0, ci8_1, gc_x],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out,
            &[c_op_store_out, c1, c0, ci8_2, mp_i64_i32],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_store_out,
            &[c_op_store_out, c1, c0, ci8_3, mp_cnt],
        );
    } else {
        let h_uav = emit_call(
            &mut w,
            &mut cur,
            true,
            fn_create,
            &[c_op_create, ci8_1, c0, c0, cb_false],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_raw_st,
            &[
                c_op_raw_st,
                h_uav,
                c0,
                ci32_undef,
                gc_x,
                g_dyn_x,
                mp_f64_sum_f32,
                mp_f64_prod_f32,
                c_f15,
                c4,
            ],
        );
        emit_call(
            &mut w,
            &mut cur,
            false,
            fn_raw_st,
            &[
                c_op_raw_st,
                h_uav,
                c4,
                ci32_undef,
                mp_f32,
                mp_f16_f32,
                mp_i64_i32,
                mp_cnt,
                c_f15,
                c4,
            ],
        );
    }

    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    // Metadata block
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = 1u64;
    let stage_str = if is_pixel { "ps" } else { "cs" };
    write_str_rec(&mut w, 4, METADATA_STRING, stage_str); // md 1
    let md_stage = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[1, c_maj as u64]); // md 2
    let md_maj = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[1, c_min as u64]); // md 3
    let md_min = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_stage, md_maj, md_min]); // md 4
    let md_ver = md;
    md += 1;
    w.write_unabbrev(
        4,
        METADATA_NAME,
        b"dx.shaderModel".map(u64::from).as_slice(),
    );
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ver - 1]);

    // dx.entryPoints
    w.write_unabbrev(4, METADATA_VALUE, &[12, fn_main as u64]); // md 5
    let md_fn = md;
    md += 1;
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 6
    let md_name = md;
    md += 1;
    let md_props = if is_pixel {
        0u64
    } else {
        w.write_unabbrev(4, METADATA_VALUE, &[1, c4 as u64]); // tag = 4 (numthreads)
        let t = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c_wg as u64]);
        let x = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c_wg1 as u64]);
        let y = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c_wg1 as u64]);
        let z = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[x, y, z]);
        let xyz = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[t, xyz]);
        let props = md;
        md += 1;
        props
    };
    w.write_unabbrev(4, METADATA_NODE, &[md_fn, md_name, 0, 0, md_props]);
    let md_ep = md;
    md += 1;
    let _ = md;
    w.write_unabbrev(
        4,
        METADATA_NAME,
        b"dx.entryPoints".map(u64::from).as_slice(),
    );
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep - 1]);

    // Minimal dx.resources (one RWByteAddressBuffer u0 for compute)
    if !is_pixel {
        w.write_unabbrev(4, METADATA_VALUE, &[1, c0 as u64]);
        let r0 = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c0 as u64]);
        let sp = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c1 as u64]);
        let sz = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[1, c11 as u64]); // RawBuffer = 11
        let rk = md;
        md += 1;
        w.write_unabbrev(4, METADATA_VALUE, &[2, cb_false as u64]);
        let b_false = md;
        md += 1;
        write_str_rec(&mut w, 4, METADATA_STRING, "outBuf");
        let rn = md;
        md += 1;
        w.write_unabbrev(
            4,
            METADATA_NODE,
            &[r0, 0, rn, sp, r0, sz, rk, b_false, b_false, b_false, 0],
        );
        let uav_rec = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[uav_rec]);
        let uav_list = md;
        md += 1;
        w.write_unabbrev(4, METADATA_NODE, &[0, uav_list, 0, 0]);
        let res_root = md;
        w.write_unabbrev(4, METADATA_NAME, b"dx.resources".map(u64::from).as_slice());
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[res_root - 1]);
    }
    w.end_subblock(4, mdb);
    w.end_subblock(2, m);

    let stage = if is_pixel {
        DxbcProgramStage::Pixel
    } else {
        DxbcProgramStage::Compute
    };
    wrap_dxbc(w.finish(), stage, 6, 6)
}

#[test]
fn entry443_binary_dxil_cs66_ps66_bindless_wmp_gather() {
    for is_pixel in [false, true] {
        let label = if is_pixel {
            "entry443_dxil_ps66_bindless_wmp_gather"
        } else {
            "entry443_dxil_cs66_bindless_wmp_gather"
        };
        let dxbc = build_dxil_bindless_wmp_gather_container(is_pixel);
        let words = compile_dxil_validate_opt(&dxbc, label);
        let insts = spirv_insts(&words);

        // Bindless indexing + Select non-uniform propagation
        assert!(has_cap(&words, CAP_SHADER_NON_UNIFORM), "{label}");
        assert!(has_cap(&words, CAP_RUNTIME_DESCRIPTOR_ARRAY), "{label}");
        assert!(
            has_cap(&words, CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
            "{label}"
        );
        assert!(has_dec(&words, DEC_NON_UNIFORM), "{label}");
        assert!(
            has_op(&words, OP_SELECT),
            "{label}: expected OpSelect on bindless handle"
        );

        // Gather* / GatherCmp* with dynamic offset, const offset, and sparse residency
        assert!(has_cap(&words, CAP_IMAGE_GATHER_EXTENDED), "{label}");
        assert!(has_cap(&words, CAP_SPARSE_RESIDENCY), "{label}");
        assert!(has_op(&words, OP_IMAGE_SPARSE_GATHER), "{label}");
        assert!(has_op(&words, OP_IMAGE_SPARSE_DREF_GATHER), "{label}");

        // WaveMultiPrefix* including f64 preservation
        assert!(has_cap(&words, CAP_FLOAT64), "{label}");
        assert!(has_cap(&words, CAP_INT64), "{label}");
        assert!(has_cap(&words, CAP_GROUP_NON_UNIFORM_SHUFFLE), "{label}");
        assert!(has_op(&words, OP_GROUP_NON_UNIFORM_BALLOT), "{label}");
        assert!(has_op(&words, OP_GROUP_NON_UNIFORM_SHUFFLE), "{label}");

        let f64_ty = insts
            .iter()
            .find(|(op, ops)| *op == OP_TYPE_FLOAT && ops.get(1) == Some(&64))
            .map(|(_, ops)| ops[0])
            .expect("expected OpTypeFloat 64");
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_F_ADD && ops.first() == Some(&f64_ty)),
            "{label}: expected 64-bit OpFAdd for WaveMultiPrefixSum(double)"
        );
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_F_MUL && ops.first() == Some(&f64_ty)),
            "{label}: expected 64-bit OpFMul for WaveMultiPrefixProduct(double)"
        );
    }
}

// ============================================================================
// Test 4: 2,640 deterministic fuzz cases across cs_6_6, ps_6_6, ms_6_5, as_6_5, lib_6_5
//         (528 cases per stage; pre-opt, post-opt, double-opt idempotent, 0 panics)
// ============================================================================

#[test]
fn entry443_deterministic_fuzz_2640_cases() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let gs_ops = [
        ("InterlockedAdd64", false, false),
        ("InterlockedMin64", false, false),
        ("InterlockedMax64", false, false),
        ("InterlockedAnd64", false, false),
        ("InterlockedOr64", false, false),
        ("InterlockedXor64", false, false),
        ("InterlockedExchange64", true, false),
        ("InterlockedCompareExchange64", true, true),
        ("InterlockedCompareStore64", false, true),
    ];
    let gather_methods = [
        "Gather",
        "GatherRed",
        "GatherGreen",
        "GatherBlue",
        "GatherAlpha",
        "GatherCmp",
        "GatherCmpRed",
        "GatherCmpGreen",
        "GatherCmpBlue",
        "GatherCmpAlpha",
    ];
    let tex_kinds = [
        ("Texture2D<float4>", "t2d", "float2(0.25, 0.75)", true),
        (
            "Texture2DArray<float4>",
            "t2da",
            "float3(0.25, 0.75, 1.0)",
            true,
        ),
        (
            "TextureCube<float4>",
            "tcube",
            "float3(0.25, 0.5, 0.75)",
            false,
        ),
        (
            "TextureCubeArray<float4>",
            "tcubea",
            "float4(0.25, 0.5, 0.75, 1.0)",
            false,
        ),
    ];

    let mut total = 0usize;
    let mut rng = Rng(0xE443_2640_C0DE_CAFE);

    for target in stages {
        for case_idx in 0..528usize {
            let use_gs64 = !matches!(target, "ps_6_6" | "lib_6_5") && (case_idx % 2 == 0);
            let use_signed = rng.range(2) == 1;
            let gs_target_kind = rng.range(3); // 0=scalar, 1=array, 2=struct field
            let (op_name, force_orig, is_cmp_op) = gs_ops[rng.range(gs_ops.len())];
            let with_orig = force_orig || (!is_cmp_op && rng.range(2) == 1);

            let (tex_decl, tex_name, uv_expr, has_off) = tex_kinds[rng.range(tex_kinds.len())];
            let g_method = gather_methods[rng.range(gather_methods.len())];
            let g_is_cmp = g_method.starts_with("GatherCmp");
            let off_mode = if has_off { rng.range(4) } else { 0 }; // 0=none, 1=const, 2=dyn, 3=off4
            let with_status = rng.range(2) == 1;

            let dx0 = (rng.range(7) as i32) - 3;
            let dy0 = (rng.range(7) as i32) - 3;
            let dx1 = (rng.range(7) as i32) - 3;
            let dy1 = (rng.range(7) as i32) - 3;
            let dx2 = (rng.range(7) as i32) - 3;
            let dy2 = (rng.range(7) as i32) - 3;
            let dx3 = (rng.range(7) as i32) - 3;
            let dy3 = (rng.range(7) as i32) - 3;

            let mut g_args = Vec::new();
            if g_is_cmp {
                g_args.push("cmpS".to_owned());
                g_args.push(uv_expr.to_owned());
                g_args.push("0.5".to_owned());
            } else {
                g_args.push("smp".to_owned());
                g_args.push(uv_expr.to_owned());
            }
            match off_mode {
                1 => g_args.push(format!("int2({dx0}, {dy0})")),
                2 => g_args.push("dynOff".to_owned()),
                3 => {
                    g_args.push(format!("int2({dx0}, {dy0})"));
                    g_args.push(format!("int2({dx1}, {dy1})"));
                    g_args.push(format!("int2({dx2}, {dy2})"));
                    g_args.push(format!("int2({dx3}, {dy3})"));
                }
                _ => {}
            }
            if with_status {
                g_args.push("gst".to_owned());
            }
            let gather_call = format!("{tex_name}.{g_method}({})", g_args.join(", "));

            let mut gs_decl = String::new();
            let mut gs_stmt = String::new();
            if use_gs64 {
                let s_ty = if use_signed { "int64_t" } else { "uint64_t" };
                let v0 = format!("({s_ty}){}", (rng.range(31) as i32) - 10);
                let v1 = format!("({s_ty}){}", (rng.range(31) as i32) + 1);
                let dst = match gs_target_kind {
                    0 => {
                        gs_decl = format!("groupshared {s_ty} gs_v;");
                        "gs_v"
                    }
                    1 => {
                        gs_decl = format!("groupshared {s_ty} gs_a[4];");
                        "gs_a[lane & 3u]"
                    }
                    _ => {
                        gs_decl = format!(
                            "struct GNode {{ uint k; {s_ty} v; }};\ngroupshared GNode gs_n[4];"
                        );
                        "gs_n[lane & 3u].v"
                    }
                };
                let mut a_parts = vec![dst.to_owned(), v0];
                if is_cmp_op {
                    a_parts.push(v1);
                }
                if with_orig {
                    a_parts.push("orig64".to_owned());
                }
                gs_stmt = format!(
                    "{s_ty} orig64 = ({s_ty})0;\n    {op_name}({});\n    acc += float4((float)(uint)orig64, 0, 0, 0);",
                    a_parts.join(", ")
                );
            }

            let common = format!(
                "{tex_decl} {tex_name} : register(t0);\nSamplerState smp : register(s0);\nSamplerComparisonState cmpS : register(s1);\n{gs_decl}\n"
            );
            let body = format!(
                "    int2 dynOff = int2({dx0}, {dy0});\n    uint gst = 0u;\n    float4 acc = {gather_call};\n    acc += float4((float)gst, 0, 0, 0);\n    {gs_stmt}\n"
            );
            let src = match target {
                "cs_6_6" => format!(
                    "{common}RWStructuredBuffer<float4> outBuf : register(u0);\n[numthreads(4, 1, 1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    uint lane = tid.x;\n{body}    outBuf[lane] = acc;\n}}\n"
                ),
                "ps_6_6" => format!(
                    "{common}float4 main(float4 pos : SV_Position) : SV_Target {{\n    uint lane = 0u;\n{body}    return acc + pos * 0.0;\n}}\n"
                ),
                "ms_6_5" => format!(
                    "{common}struct VOut {{ float4 pos : SV_Position; float4 col : TEXCOORD0; }};\n[outputtopology(\"triangle\")]\n[numthreads(4, 1, 1)]\nvoid main(uint lane : SV_GroupIndex, out vertices VOut verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n{body}    if (lane < 3) {{ verts[lane].pos = float4(0, 0, 0, 1); verts[lane].col = acc; }}\n    if (lane == 0) {{ tris[0] = uint3(0, 1, 2); }}\n}}\n"
                ),
                "as_6_5" => format!(
                    "{common}struct Payload {{ float4 v; }};\ngroupshared Payload g_pl;\n[numthreads(4, 1, 1)]\nvoid main(uint lane : SV_GroupIndex) {{\n{body}    g_pl.v = acc;\n    DispatchMesh(1, 1, 1, g_pl);\n}}\n"
                ),
                "lib_6_5" => format!(
                    "{common}struct Payload {{ float4 v; }};\n[shader(\"miss\")]\nvoid main(inout Payload pl) {{\n    uint lane = 0u;\n{body}    pl.v = acc;\n}}\n"
                ),
                _ => unreachable!(),
            };

            let label = format!("entry443_fuzz_{target}_{case_idx}");
            compile_validate_opt(&src, "main", target, &label);
            total += 1;
        }
    }
    assert_eq!(total, 2640);
}
