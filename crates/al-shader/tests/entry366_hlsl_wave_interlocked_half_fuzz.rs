//! Entry #366: Pure-Rust HLSL -> DXBC -> SPIR-V hardening for:
//! - `groupshared` structs, multi-element and 2D arrays, and dynamic indexing
//! - All 9 `Interlocked*` operations (`Add`, `Min`, `Max`, `And`, `Or`, `Xor`,
//!   `Exchange`, `CompareExchange`, `CompareStore`) with optional original-value
//!   output across `groupshared`, `RWStructuredBuffer`, `RWByteAddressBuffer`,
//!   and `RWTexture2D<uint>` / `RWTexture2D<int>` (including single-lane swizzles)
//! - All 20 SM 6.x Wave & Quad intrinsics lowered to SPIR-V `OpGroupNonUniform*`
//! - `min16float` / `min16int` / `min16uint` / `half` types, `asfloat`/`asint`/
//!   `asuint`/`asdouble` bitcasts (including 2x `uint` <-> `double`), and
//!   `precise` / `nointerpolation` / `centroid` / `sample` / `linear` /
//!   `noperspective` struct field and parameter modifiers
//! - 2,600 deterministic fuzz cases validated both before and after `spv_opt`
//!   (strictly CPU-only).

use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_dxbc, lower_dxbc_to_spirv, parse_dxbc_container, validate_spirv,
    HlslCompileOptions, Sm5Opcode, WaveTarget,
};

const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_POINTER: u16 = 32;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_DECORATE: u16 = 71;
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
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;

const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;

const DEC_BUILTIN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;

const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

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

struct Compiled {
    pre_words: Vec<u32>,
    opt_words: Vec<u32>,
    ops: Vec<Sm5Opcode>,
}

fn compile_and_check(source: &str, entry: &str, target: &str, label: &str) -> Compiled {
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

    let compiled = lower_dxbc_to_spirv(&container, entry, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("[{label}] lower_dxbc_to_spirv failed: {e:?}\n{source}"));
    let pre_words = compiled.spirv.words.clone();
    validate_spirv(&pre_words)
        .unwrap_or_else(|e| panic!("[{label}] pre-spv_opt validate_spirv failed: {e:?}\n{source}"));

    let (opt_words, _stats) = optimize_spirv_with_stats(pre_words.clone())
        .unwrap_or_else(|e| panic!("[{label}] spv_opt failed: {e:?}\n{source}"));
    validate_spirv(&opt_words).unwrap_or_else(|e| {
        panic!("[{label}] post-spv_opt validate_spirv failed: {e:?}\n{source}")
    });

    Compiled {
        pre_words,
        opt_words,
        ops,
    }
}

fn compile_expect_err(source: &str, entry: &str, target: &str, label: &str) -> String {
    match compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    ) {
        Ok(_) => panic!("[{label}] expected compile error, but succeeded:\n{source}"),
        Err(e) => e.message,
    }
}

fn iter_spv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut pc = 5usize;
    while pc < words.len() {
        let hdr = words[pc];
        let len = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if len == 0 || pc + len > words.len() {
            break;
        }
        out.push((op, &words[pc + 1..pc + len]));
        pc += len;
    }
    out
}

#[test]
fn entry366_groupshared_structs_arrays_and_dynamic_indexing() {
    let hlsl = r#"
struct Inner {
    uint counts[4];
    int4 signed_vec;
};

struct Bucket {
    Inner inner;
    uint tag;
    uint4 flags;
};

groupshared uint g_scalar;
groupshared uint g_arr[16];
groupshared uint g_grid[4][8];
groupshared Bucket g_buckets[8];

RWStructuredBuffer<uint> outBuf : register(u0);

[numthreads(8, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    uint i = gtid.x;
    uint k = (dtid.x * 3u) & 3u;
    uint c = (dtid.x + 1u) & 7u;

    if (i == 0u) {
        g_scalar = 0u;
    }
    g_arr[i] = dtid.x;
    g_grid[i & 3u][c] = i + 10u;
    g_buckets[i].tag = i;
    g_buckets[i].inner.counts[k] = 1u;
    g_buckets[i].inner.signed_vec = int4(1, -2, 3, -4);
    g_buckets[i].flags.y = 5u;

    GroupMemoryBarrierWithGroupSync();

    uint orig0 = 0u;
    uint orig1 = 0u;
    uint orig2 = 0u;
    int orig3 = 0;
    InterlockedAdd(g_scalar, 1u, orig0);
    InterlockedAdd(g_grid[i & 3u][c], 2u, orig1);
    g_grid[i & 3u][c] += 3u;
    g_buckets[i].inner.counts[k] += 2u;
    InterlockedAdd(g_buckets[i].inner.counts[k], 4u, orig2);
    InterlockedMin(g_buckets[i].inner.signed_vec.y, -7, orig3);
    InterlockedOr(g_buckets[i].flags.y, 8u);

    GroupMemoryBarrierWithGroupSync();

    outBuf[dtid.x] = orig0 + orig1 + orig2 + asuint(orig3) + g_arr[i] + g_grid[i & 3u][c]
        + g_buckets[i].inner.counts[k] + g_buckets[i].flags.y + g_buckets[i].tag;
}
"#;
    let c = compile_and_check(hlsl, "main", "cs_6_0", "entry366_tgsm_structs.hlsl");
    assert!(c.ops.contains(&Sm5Opcode::DclTgsmStructured));
    assert!(c.ops.contains(&Sm5Opcode::ImmAtomicIadd));
    assert!(c.ops.contains(&Sm5Opcode::ImmAtomicImin));
    assert!(c.ops.contains(&Sm5Opcode::AtomicOr));
    assert!(c.ops.contains(&Sm5Opcode::Sync));

    let insts = iter_spv_insts(&c.opt_words);
    assert!(insts.iter().any(|(op, _)| *op == OP_ATOMIC_I_ADD));
    assert!(insts.iter().any(|(op, _)| *op == OP_ATOMIC_S_MIN));
    assert!(insts.iter().any(|(op, _)| *op == OP_ATOMIC_OR));
}

#[test]
fn entry366_all_interlocked_ops_groupshared_and_structured_buf() {
    let hlsl = r#"
struct AtomicRecord {
    uint uval;
    int ival;
    uint arr[4];
    uint4 vecu;
    int4 veci;
};

groupshared AtomicRecord g_rec[4];
RWStructuredBuffer<AtomicRecord> rwRec : register(u0);
RWStructuredBuffer<uint> outBuf : register(u1);

[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint idx = gtid.x;
    uint sub = (idx * 5u) & 3u;
    uint uorig = 0u;
    int iorig = 0;

    // groupshared: all 9 ops with optional orig omitted where legal
    InterlockedAdd(g_rec[idx].uval, 1u);
    InterlockedAdd(g_rec[idx].uval, 2u, uorig);
    InterlockedMin(g_rec[idx].uval, 9u);
    InterlockedMin(g_rec[idx].ival, -5, iorig);
    InterlockedMax(g_rec[idx].uval, 12u, uorig);
    InterlockedMax(g_rec[idx].ival, 7);
    InterlockedAnd(g_rec[idx].uval, 0xFFu);
    InterlockedAnd(g_rec[idx].uval, 0x0Fu, uorig);
    InterlockedOr(g_rec[idx].uval, 0x10u);
    InterlockedOr(g_rec[idx].uval, 0x20u, uorig);
    InterlockedXor(g_rec[idx].uval, 0x33u);
    InterlockedXor(g_rec[idx].uval, 0x44u, uorig);
    InterlockedExchange(g_rec[idx].uval, 99u, uorig);
    InterlockedCompareExchange(g_rec[idx].uval, 99u, 100u, uorig);
    InterlockedCompareStore(g_rec[idx].uval, 100u, 101u);

    // RWStructuredBuffer: all 9 ops + dynamic array element + vector component swizzle
    InterlockedAdd(rwRec[idx].arr[sub], 3u);
    InterlockedAdd(rwRec[idx].vecu.z, 4u, uorig);
    InterlockedMin(rwRec[idx].vecu.x, 8u, uorig);
    InterlockedMin(rwRec[idx].veci.w, -9, iorig);
    InterlockedMax(rwRec[idx].vecu.y, 15u);
    InterlockedMax(rwRec[idx].veci.x, 11, iorig);
    InterlockedAnd(rwRec[idx].uval, 0xFEu, uorig);
    InterlockedOr(rwRec[idx].uval, 0x01u, uorig);
    InterlockedXor(rwRec[idx].uval, 0xAAu, uorig);
    InterlockedExchange(rwRec[idx].uval, 7u, uorig);
    InterlockedCompareExchange(rwRec[idx].uval, 7u, 8u, uorig);
    InterlockedCompareStore(rwRec[idx].uval, 8u, 9u);

    outBuf[idx] = uorig + asuint(iorig) + g_rec[idx].uval + rwRec[idx].uval;
}
"#;
    let c = compile_and_check(hlsl, "main", "cs_6_0", "entry366_all_interlocked.hlsl");
    let insts = iter_spv_insts(&c.opt_words);
    for (op, name) in [
        (OP_ATOMIC_I_ADD, "OpAtomicIAdd"),
        (OP_ATOMIC_S_MIN, "OpAtomicSMin"),
        (OP_ATOMIC_U_MIN, "OpAtomicUMin"),
        (OP_ATOMIC_S_MAX, "OpAtomicSMax"),
        (OP_ATOMIC_U_MAX, "OpAtomicUMax"),
        (OP_ATOMIC_AND, "OpAtomicAnd"),
        (OP_ATOMIC_OR, "OpAtomicOr"),
        (OP_ATOMIC_XOR, "OpAtomicXor"),
        (OP_ATOMIC_EXCHANGE, "OpAtomicExchange"),
        (OP_ATOMIC_COMPARE_EXCHANGE, "OpAtomicCompareExchange"),
    ] {
        assert!(
            insts.iter().any(|(o, _)| *o == op),
            "missing {name} ({op}) in post-spv_opt SPIR-V"
        );
    }
}

#[test]
fn entry366_interlocked_rw_byte_address_buffer_and_rw_texture2d() {
    let hlsl = r#"
RWByteAddressBuffer rawBuf : register(u0);
RWTexture2D<uint> texU : register(u1);
RWTexture2D<int> texI : register(u2);
RWStructuredBuffer<uint> outBuf : register(u3);

[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint addr = dtid.x * 16u;
    int2 coord = int2(dtid.xy);
    uint origU = 0u;
    int origI = 0;

    rawBuf.InterlockedAdd(addr, 1u);
    rawBuf.InterlockedAdd(addr, 2u, origU);
    rawBuf.InterlockedMin(addr + 4u, 9u);
    rawBuf.InterlockedMin(addr + 4u, 5u, origU);
    rawBuf.InterlockedMax(addr + 8u, 11u);
    rawBuf.InterlockedMax(addr + 8u, 13u, origU);
    rawBuf.InterlockedAnd(addr + 12u, 0xF0u);
    rawBuf.InterlockedOr(addr + 12u, 0x0Fu, origU);
    rawBuf.InterlockedXor(addr + 12u, 0x55u, origU);
    rawBuf.InterlockedExchange(addr, 42u, origU);
    rawBuf.InterlockedCompareExchange(addr, 42u, 43u, origU);
    rawBuf.InterlockedCompareStore(addr, 43u, 44u);

    InterlockedAdd(texU[coord], 1u, origU);
    InterlockedMin(texU[coord], 20u);
    InterlockedMax(texU[coord], 3u, origU);
    InterlockedAnd(texU[coord], 0xFFu);
    InterlockedOr(texU[coord], 0x10u, origU);
    InterlockedXor(texU[coord], 0x01u, origU);
    InterlockedExchange(texU[coord], 7u, origU);
    InterlockedCompareExchange(texU[coord], 7u, 8u, origU);
    InterlockedCompareStore(texU[coord], 8u, 9u);

    // Signed RWTexture2D<int> atomics must match %int pointer/result/operand types.
    InterlockedAdd(texI[coord], -3, origI);
    InterlockedMin(texI[coord], -10, origI);
    InterlockedMax(texI[coord], 15, origI);
    InterlockedAnd(texI[coord], 0x7FFF);
    InterlockedOr(texI[coord], 0x0100, origI);
    InterlockedXor(texI[coord], 0x0010, origI);
    InterlockedExchange(texI[coord], -1, origI);
    InterlockedCompareExchange(texI[coord], -1, 2, origI);
    InterlockedCompareStore(texI[coord], 2, 3);

    outBuf[dtid.x] = origU + asuint(origI);
}
"#;
    let c = compile_and_check(hlsl, "main", "cs_6_0", "entry366_raw_and_tex2d.hlsl");
    for (label, words) in [("pre", &c.pre_words), ("opt", &c.opt_words)] {
        let insts = iter_spv_insts(words);
        let mut int_signed = std::collections::BTreeMap::new();
        let mut ptr_pointee = std::collections::BTreeMap::new();
        let mut result_ty = std::collections::BTreeMap::new();
        for &(op, ops) in &insts {
            if op == OP_TYPE_INT && ops.len() >= 3 {
                int_signed.insert(ops[0], ops[2]);
            } else if op == OP_TYPE_POINTER && ops.len() >= 3 {
                ptr_pointee.insert(ops[0], ops[2]);
            } else if op == OP_IMAGE_TEXEL_POINTER && ops.len() >= 2 {
                result_ty.insert(ops[1], ops[0]);
            }
        }
        let mut saw_signed_img_atomic = false;
        let mut saw_unsigned_img_atomic = false;
        for &(op, ops) in &insts {
            if matches!(
                op,
                OP_ATOMIC_I_ADD
                    | OP_ATOMIC_S_MIN
                    | OP_ATOMIC_U_MIN
                    | OP_ATOMIC_S_MAX
                    | OP_ATOMIC_U_MAX
                    | OP_ATOMIC_AND
                    | OP_ATOMIC_OR
                    | OP_ATOMIC_XOR
                    | OP_ATOMIC_EXCHANGE
                    | OP_ATOMIC_COMPARE_EXCHANGE
            ) && ops.len() >= 3
            {
                let res_ty_id = ops[0];
                let ptr_id = ops[2];
                if let Some(&ptr_ty_id) = result_ty.get(&ptr_id) {
                    let pointee = ptr_pointee[&ptr_ty_id];
                    assert_eq!(
                        res_ty_id, pointee,
                        "[{label}] OpAtomic* result type {res_ty_id} must match OpImageTexelPointer pointee type {pointee}"
                    );
                    if int_signed.get(&pointee) == Some(&1) {
                        saw_signed_img_atomic = true;
                    } else if int_signed.get(&pointee) == Some(&0) {
                        saw_unsigned_img_atomic = true;
                    }
                }
            }
        }
        assert!(
            saw_signed_img_atomic,
            "[{label}] expected signed RWTexture2D<int> atomic"
        );
        assert!(
            saw_unsigned_img_atomic,
            "[{label}] expected unsigned RWTexture2D<uint> atomic"
        );
    }
}

#[test]
fn entry366_wave_and_quad_intrinsics_all_20_cs_and_ps() {
    let cs = r#"
RWStructuredBuffer<uint> outU : register(u0);
RWStructuredBuffer<float> outF : register(u1);

[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint lane = WaveGetLaneIndex();
    uint count = WaveGetLaneCount();
    bool first = WaveIsFirstLane();
    bool pred = (lane & 1u) == 0u;
    bool allT = WaveActiveAllTrue(pred);
    bool anyT = WaveActiveAnyTrue(pred);
    uint4 ballot = WaveActiveBallot(pred);

    uint sumU = WaveActiveSum(lane);
    int sumI = WaveActiveSum(int(lane) - 4);
    float3 sumF = WaveActiveSum(float3(lane, lane * 0.5, 1.0));
    uint prodU = WaveActiveProduct(lane + 1u);
    float prodF = WaveActiveProduct(1.0 + float(lane) * 0.01);

    int minI = WaveActiveMin(int(lane) - 8);
    uint minU = WaveActiveMin(lane + 2u);
    float minF = WaveActiveMin(float(lane) * -0.25);
    int maxI = WaveActiveMax(int(lane) - 8);
    uint maxU = WaveActiveMax(lane + 2u);
    float maxF = WaveActiveMax(float(lane) * 0.25);

    uint band = WaveActiveBitAnd(lane | 0xF0u);
    uint bor = WaveActiveBitOr(1u << (lane & 7u));
    uint bxor = WaveActiveBitXor(lane);

    uint psumU = WavePrefixSum(lane);
    float2 psumF = WavePrefixSum(float2(1.0, float(lane)));
    uint pcnt = WavePrefixCountBits(pred);

    uint atLane = WaveReadLaneAt(lane * 3u, 0u);
    float firstF = WaveReadLaneFirst(float(lane) + 0.5);

    uint qx = QuadReadAcrossX(lane);
    float qy = QuadReadAcrossY(float(lane));
    int qd = QuadReadAcrossDiagonal(int(lane) - 1);

    uint acc = count + lane + (first ? 1u : 0u) + (allT ? 2u : 0u) + (anyT ? 4u : 0u)
        + ballot.x + ballot.y + ballot.z + ballot.w
        + sumU + asuint(sumI) + prodU + asuint(minI) + minU + asuint(maxI) + maxU
        + band + bor + bxor + psumU + pcnt + atLane + qx + asuint(qd);
    if (first) {
        InterlockedAdd(outU[0], sumU);
    }
    outU[dtid.x] = acc;
    outF[dtid.x] = sumF.x + sumF.y + sumF.z + prodF + minF + maxF + psumF.x + psumF.y + firstF + qy;
}
"#;
    let c = compile_and_check(cs, "main", "cs_6_0", "entry366_wave_all_20_cs.hlsl");
    let insts = iter_spv_insts(&c.opt_words);

    for cap in [
        CAP_GROUP_NON_UNIFORM,
        CAP_GROUP_NON_UNIFORM_VOTE,
        CAP_GROUP_NON_UNIFORM_ARITHMETIC,
        CAP_GROUP_NON_UNIFORM_BALLOT,
        CAP_GROUP_NON_UNIFORM_SHUFFLE,
        CAP_GROUP_NON_UNIFORM_QUAD,
    ] {
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&cap)),
            "missing capability {cap} in wave shader"
        );
    }
    for bi in [BUILTIN_SUBGROUP_SIZE, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID] {
        assert!(
            insts.iter().any(|(op, ops)| *op == OP_DECORATE
                && ops.get(1) == Some(&DEC_BUILTIN)
                && ops.get(2) == Some(&bi)),
            "missing BuiltIn decoration {bi}"
        );
    }
    for (op, label) in [
        (OP_GROUP_NON_UNIFORM_ELECT, "Elect"),
        (OP_GROUP_NON_UNIFORM_ALL, "All"),
        (OP_GROUP_NON_UNIFORM_ANY, "Any"),
        (OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, "BroadcastFirst"),
        (OP_GROUP_NON_UNIFORM_BALLOT, "Ballot"),
        (OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, "BallotBitCount"),
        (OP_GROUP_NON_UNIFORM_SHUFFLE, "Shuffle"),
        (OP_GROUP_NON_UNIFORM_I_ADD, "IAdd"),
        (OP_GROUP_NON_UNIFORM_F_ADD, "FAdd"),
        (OP_GROUP_NON_UNIFORM_I_MUL, "IMul"),
        (OP_GROUP_NON_UNIFORM_F_MUL, "FMul"),
        (OP_GROUP_NON_UNIFORM_S_MIN, "SMin"),
        (OP_GROUP_NON_UNIFORM_U_MIN, "UMin"),
        (OP_GROUP_NON_UNIFORM_F_MIN, "FMin"),
        (OP_GROUP_NON_UNIFORM_S_MAX, "SMax"),
        (OP_GROUP_NON_UNIFORM_U_MAX, "UMax"),
        (OP_GROUP_NON_UNIFORM_F_MAX, "FMax"),
        (OP_GROUP_NON_UNIFORM_BITWISE_AND, "BitwiseAnd"),
        (OP_GROUP_NON_UNIFORM_BITWISE_OR, "BitwiseOr"),
        (OP_GROUP_NON_UNIFORM_BITWISE_XOR, "BitwiseXor"),
        (OP_GROUP_NON_UNIFORM_QUAD_SWAP, "QuadSwap"),
    ] {
        assert!(
            insts.iter().any(|(o, _)| *o == op),
            "missing OpGroupNonUniform{label} ({op}) in post-spv_opt SPIR-V"
        );
    }

    // Also verify wave/quad ops inside a pixel shader stage.
    let ps = r#"
struct PSIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
float4 main(PSIn pin) : SV_Target0 {
    float qx = QuadReadAcrossX(pin.uv.x);
    float qy = QuadReadAcrossY(pin.uv.y);
    float qd = QuadReadAcrossDiagonal(pin.uv.x + pin.uv.y);
    float s = WaveActiveSum(qx + qy + qd);
    return float4(qx, qy, qd, WaveReadLaneFirst(s));
}
"#;
    let _ = compile_and_check(ps, "main", "ps_6_0", "entry366_wave_quad_ps.hlsl");
}

#[test]
fn entry366_min16_half_types_asdouble_bitcasts_and_modifiers() {
    let cs = r#"
struct DoubleSlot {
    double val;
    min16float4 hvec;
    min16uint u16;
    min16int i16;
};

groupshared DoubleSlot g_slots[4];
RWStructuredBuffer<DoubleSlot> outSlots : register(u0);
RWStructuredBuffer<uint> outBits : register(u1);

[numthreads(4, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint i = dtid.x;
    half s = 1.5h;
    half1 h1 = 2.0H;
    min16float f = min16float(i) + s + h1;
    min16float3 f3 = min16float3(f, f * 2.0h, 0.5h);
    min16int mi = min16int(i) - min16int(2);
    min16uint mu = min16uint(i) + min16uint(7);

    uint lo_in = asuint(f);
    uint hi_in = asuint(asint(mu) + mi);
    double packed = asdouble(lo_in, hi_in);

    g_slots[i].val = packed;
    g_slots[i].hvec = min16float4(f3, asfloat(lo_in));
    g_slots[i].u16 = mu;
    g_slots[i].i16 = mi;
    GroupMemoryBarrierWithGroupSync();

    outSlots[i] = g_slots[i];
    uint lo_out = 0u;
    uint hi_out = 0u;
    asuint(g_slots[i].val, lo_out, hi_out);
    outBits[i] = lo_out ^ hi_out ^ asuint(g_slots[i].hvec.x) ^ g_slots[i].u16 ^ asuint(g_slots[i].i16);
}
"#;
    let _ = compile_and_check(cs, "main", "cs_6_0", "entry366_half_asdouble_cs.hlsl");

    // Verify all interpolation & precise modifier combinations on struct fields & params.
    let ps = r#"
struct PSIn {
    float4 pos : SV_Position;
    precise nointerpolation float4 flat_col : COLOR0;
    nointerpolation precise uint tag : TEXCOORD0;
    precise linear centroid float2 uv_cent : TEXCOORD1;
    precise sample float4 samp_col : COLOR1;
    precise noperspective float2 screen_uv : TEXCOORD2;
    noperspective centroid float nopersp_c : TEXCOORD3;
    noperspective sample float nopersp_s : TEXCOORD4;
};

float4 main(PSIn pin, precise linear sample float extra : TEXCOORD5) : SV_Target0 {
    return pin.flat_col + float4(pin.uv_cent + pin.screen_uv, pin.nopersp_c + pin.nopersp_s, extra)
        + pin.samp_col + float(pin.tag);
}
"#;
    let c = compile_and_check(ps, "main", "ps_6_0", "entry366_interp_modifiers_ps.hlsl");
    let insts = iter_spv_insts(&c.opt_words);
    for (dec, label) in [
        (DEC_FLAT, "Flat"),
        (DEC_NO_PERSPECTIVE, "NoPerspective"),
        (DEC_CENTROID, "Centroid"),
        (DEC_SAMPLE, "Sample"),
    ] {
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&dec)),
            "missing {label} decoration in post-spv_opt PS SPIR-V"
        );
    }

    // Negative diagnostic checks.
    let err_d = compile_expect_err(
        r#"
RWStructuredBuffer<uint> outBuf : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    double d = asdouble(id.x, id.y);
    outBuf[0] = asuint(d);
}
"#,
        "main",
        "cs_6_0",
        "entry366_bad_asuint_double.hlsl",
    );
    assert!(err_d.contains("X3013"), "unexpected diagnostic: {err_d}");

    let err_swz = compile_expect_err(
        r#"
RWStructuredBuffer<uint4> outBuf : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    InterlockedAdd(outBuf[id.x].xy, 1u);
}
"#,
        "main",
        "cs_6_0",
        "entry366_bad_interlocked_swizzle.hlsl",
    );
    assert!(
        err_swz.contains("X3025"),
        "unexpected diagnostic: {err_swz}"
    );
}

#[test]
fn entry366_deterministic_fuzz_2600_wave_interlocked_half_modifiers() {
    let mut rng = Rng(0xE366_5A17_C0DE_BEEF);
    let atomic_ops = [
        "InterlockedAdd",
        "InterlockedMin",
        "InterlockedMax",
        "InterlockedAnd",
        "InterlockedOr",
        "InterlockedXor",
        "InterlockedExchange",
        "InterlockedCompareExchange",
        "InterlockedCompareStore",
    ];
    let half_types = [
        ("half", "1.25h"),
        ("half1", "2.0H"),
        ("min16float", "0.75h"),
        ("min16float1", "3.5h"),
        ("min16int", "min16int(-3)"),
        ("min16uint", "min16uint(5)"),
        ("min10float", "1.5h"),
        ("min12int", "min12int(2)"),
    ];
    let wave_scalar_ops = [
        "WaveActiveSum",
        "WaveActiveProduct",
        "WaveActiveMin",
        "WaveActiveMax",
        "WavePrefixSum",
    ];
    let wave_bit_ops = ["WaveActiveBitAnd", "WaveActiveBitOr", "WaveActiveBitXor"];
    let quad_ops = [
        "QuadReadAcrossX",
        "QuadReadAcrossY",
        "QuadReadAcrossDiagonal",
    ];
    let interp_mods = [
        "nointerpolation",
        "precise nointerpolation",
        "nointerpolation precise",
        "linear",
        "precise linear",
        "centroid",
        "precise linear centroid",
        "sample",
        "precise sample",
        "noperspective",
        "precise noperspective",
        "noperspective centroid",
        "noperspective sample",
    ];
    let swizzles = ["x", "y", "z", "w"];

    for case in 0..2600usize {
        let mode = case % 4;
        match mode {
            0 => {
                // groupshared structs/arrays/2D arrays + Interlocked* across targets
                let op = *rng.pick(&atomic_ops);
                let signed = (rng.next_u64() & 1) == 0;
                let with_orig = match op {
                    "InterlockedCompareStore" => false,
                    "InterlockedExchange" | "InterlockedCompareExchange" => true,
                    _ => (rng.next_u64() & 1) == 0,
                };
                let target_kind = rng.range(0, 5);
                let swz = *rng.pick(&swizzles);
                let arr_len = rng.range(2, 5);
                let grid_y = rng.range(2, 5);
                let elem_ty = if signed { "int" } else { "uint" };
                let val_lit = if signed { "-3" } else { "3u" };
                let cmp_lit = if signed { "1" } else { "1u" };

                let dest_expr = match target_kind {
                    0 => "g_s[idx].arr[k]".to_string(),
                    1 => format!("g_s[idx].v.{swz}"),
                    2 => format!("g_grid[idx & 1u][k % {grid_y}u]"),
                    3 => format!("rwBuf[idx].v.{swz}"),
                    _ => "rwTex[int2(idx, 0)]".to_string(),
                };
                let tex_ty = if signed { "int" } else { "uint" };
                let effective_ty = if target_kind == 2 { "uint" } else { elem_ty };
                let orig_decl = if effective_ty == "int" {
                    "int orig = 0;"
                } else {
                    "uint orig = 0u;"
                };
                let (v_lit, c_lit) = if effective_ty == "int" {
                    (val_lit, cmp_lit)
                } else {
                    ("3u", "1u")
                };
                let call = match op {
                    "InterlockedCompareStore" => format!("{op}({dest_expr}, {c_lit}, {v_lit});"),
                    "InterlockedCompareExchange" => {
                        format!("{op}({dest_expr}, {c_lit}, {v_lit}, orig);")
                    }
                    "InterlockedExchange" => format!("{op}({dest_expr}, {v_lit}, orig);"),
                    _ if with_orig => format!("{op}({dest_expr}, {v_lit}, orig);"),
                    _ => format!("{op}({dest_expr}, {v_lit});"),
                };
                let src = format!(
                    r#"
struct Node {{
    {elem_ty} arr[{arr_len}];
    {elem_ty}4 v;
}};
groupshared Node g_s[2];
groupshared uint g_grid[2][{grid_y}];
RWStructuredBuffer<Node> rwBuf : register(u0);
RWTexture2D<{tex_ty}> rwTex : register(u1);
RWStructuredBuffer<uint> outBuf : register(u2);
[numthreads(4, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {{
    uint idx = gtid.x & 1u;
    uint k = (gtid.x * 3u) % {arr_len}u;
    {orig_decl}
    {call}
    GroupMemoryBarrierWithGroupSync();
    outBuf[gtid.x] = asuint(orig) + g_grid[idx][0] + asuint(g_s[idx].arr[0]);
}}
"#
                );
                let _ = compile_and_check(&src, "main", "cs_6_0", &format!("fuzz366_tgsm_{case}"));
            }
            1 => {
                // RWByteAddressBuffer.Interlocked* + asdouble roundtrip
                let op = *rng.pick(&atomic_ops);
                let with_orig = match op {
                    "InterlockedCompareStore" => false,
                    "InterlockedExchange" | "InterlockedCompareExchange" => true,
                    _ => (rng.next_u64() & 1) == 0,
                };
                let off = rng.range(0, 4) * 4;
                let call = match op {
                    "InterlockedCompareStore" => {
                        format!("raw.InterlockedCompareStore(base + {off}u, 1u, 2u);")
                    }
                    "InterlockedCompareExchange" => {
                        format!("raw.InterlockedCompareExchange(base + {off}u, 1u, 2u, orig);")
                    }
                    "InterlockedExchange" => {
                        format!("raw.InterlockedExchange(base + {off}u, 2u, orig);")
                    }
                    _ if with_orig => format!("raw.{op}(base + {off}u, 5u, orig);"),
                    _ => format!("raw.{op}(base + {off}u, 5u);"),
                };
                let src = format!(
                    r#"
RWByteAddressBuffer raw : register(u0);
RWStructuredBuffer<uint> outBuf : register(u1);
[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
    uint base = dtid.x * 16u;
    uint orig = 0u;
    {call}
    double d = asdouble(orig, base);
    uint lo = 0u;
    uint hi = 0u;
    asuint(d, lo, hi);
    outBuf[dtid.x] = lo ^ hi;
}}
"#
                );
                let _ = compile_and_check(&src, "main", "cs_6_0", &format!("fuzz366_raw_{case}"));
            }
            2 => {
                // SM 6.x Wave & Quad intrinsics + min16/half types
                let (hty, hlit) = *rng.pick(&half_types);
                let ws_op = *rng.pick(&wave_scalar_ops);
                let wb_op = *rng.pick(&wave_bit_ops);
                let q_op = *rng.pick(&quad_ops);
                let vec_n = rng.range(1, 5);
                let use_float = (rng.next_u64() & 1) == 0;
                let (vty, vexpr) = match (use_float, vec_n) {
                    (true, 1) => ("float".to_string(), "float(lane) + 0.5".to_string()),
                    (true, n) => (
                        format!("float{n}"),
                        format!(
                            "float{n}({}lane)",
                            if n == 2 {
                                "1.0, "
                            } else if n == 3 {
                                "1.0, 2.0, "
                            } else {
                                "1.0, 2.0, 3.0, "
                            }
                        ),
                    ),
                    (false, 1) => ("int".to_string(), "int(lane) - 2".to_string()),
                    (false, n) => (
                        format!("int{n}"),
                        format!(
                            "int{n}({}int(lane))",
                            if n == 2 {
                                "1, "
                            } else if n == 3 {
                                "1, 2, "
                            } else {
                                "1, 2, 3, "
                            }
                        ),
                    ),
                };
                let extract = if vec_n == 1 {
                    "asuint(wv) + asuint(qv)"
                } else {
                    "asuint(wv.x) + asuint(qv.x)"
                };
                let src = format!(
                    r#"
RWStructuredBuffer<uint> outBuf : register(u0);
[numthreads(32, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
    uint lane = WaveGetLaneIndex();
    uint cnt = WaveGetLaneCount();
    bool first = WaveIsFirstLane();
    bool pred = (lane & 1u) != 0u;
    bool vote = WaveActiveAnyTrue(pred) && !WaveActiveAllTrue(pred);
    uint4 b = WaveActiveBallot(pred);
    uint pc = WavePrefixCountBits(pred);
    {hty} hv = {hlit};
    {vty} wv = {ws_op}({vexpr});
    {vty} qv = {q_op}(wv);
    uint bv = {wb_op}(lane + 3u);
    uint rl = WaveReadLaneAt(bv, 0u);
    uint rf = WaveReadLaneFirst(bv);
    outBuf[dtid.x] = cnt + pc + rl + rf + b.x + (first ? 1u : 0u) + (vote ? 2u : 0u)
        + asuint(float(hv)) + {extract};
}}
"#
                );
                let _ = compile_and_check(&src, "main", "cs_6_0", &format!("fuzz366_wave_{case}"));
            }
            _ => {
                // Graphics PS with precise/interpolation modifiers + half/min16 + quad ops
                let m0 = *rng.pick(&interp_mods);
                let m1 = *rng.pick(&interp_mods);
                let m2 = *rng.pick(&interp_mods);
                let q_op = *rng.pick(&quad_ops);
                let src = format!(
                    r#"
struct PSIn {{
    float4 pos : SV_Position;
    {m0} float4 a : COLOR0;
    {m1} float2 b : TEXCOORD0;
    {m2} float c : TEXCOORD1;
}};
float4 main(PSIn pin) : SV_Target0 {{
    half h = 0.5h;
    min16float2 q = min16float2({q_op}(pin.b.x), {q_op}(pin.b.y));
    float s = WaveActiveSum(pin.c);
    uint u = asuint(s);
    int i = asint(pin.a.x);
    return pin.a + float4(q, asfloat(u ^ asuint(i)), float(h));
}}
"#
                );
                let _ = compile_and_check(&src, "main", "ps_6_0", &format!("fuzz366_ps_{case}"));
            }
        }
    }
}
