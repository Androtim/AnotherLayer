use std::collections::BTreeSet;

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_EXTENSION: u16 = 10;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_LOOP_MERGE: u16 = 246;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_BITWISE_AND: u16 = 199;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_STORE: u16 = 62;
const OP_LOAD: u16 = 61;

// Capabilities
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_MESH_SHADING_EXT: u32 = 5283;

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

fn decode_spv_str(ops: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(ops.len() * 4);
    for &w in ops {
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

fn has_ext(words: &[u32], name: &str) -> bool {
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == OP_EXTENSION && decode_spv_str(ops) == name)
}

fn has_op(words: &[u32], target: u16) -> bool {
    iter_spv(words).iter().any(|&(op, _)| op == target)
}

fn has_int_type(words: &[u32], width: u32, signed: u32) -> bool {
    iter_spv(words).iter().any(|&(op, ops)| {
        op == OP_TYPE_INT && ops.len() == 3 && ops[1] == width && ops[2] == signed
    })
}

fn has_float_type(words: &[u32], width: u32) -> bool {
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == OP_TYPE_FLOAT && ops.len() == 2 && ops[1] == width)
}

fn compile_and_check_opts(hlsl: &str, entry: &str, profile: &str) -> Vec<u32> {
    let opts = HlslCompileOptions {
        entry_point: entry,
        target: profile,
        source_name: "entry414_test.hlsl",
        defines: &[],
        flags: 0,
    };
    let res = compile_hlsl_to_spirv(hlsl, &opts)
        .unwrap_or_else(|e| panic!("failed to compile {profile} ({entry}): {e}\nsource:\n{hlsl}"));
    let pre = res.spirv.words;
    validate_spirv(&pre)
        .unwrap_or_else(|e| panic!("pre-opt SPIR-V invalid for {profile}: {e}\nsource:\n{hlsl}"));
    let (post, _) = optimize_spirv_with_stats(pre.clone())
        .unwrap_or_else(|e| panic!("post-opt failed for {profile}: {e}\nsource:\n{hlsl}"));
    validate_spirv(&post)
        .unwrap_or_else(|e| panic!("post-opt SPIR-V invalid for {profile}: {e}\nsource:\n{hlsl}"));
    let (dbl, _) = optimize_spirv_with_stats(post)
        .unwrap_or_else(|e| panic!("double-opt failed for {profile}: {e}\nsource:\n{hlsl}"));
    validate_spirv(&dbl).unwrap_or_else(|e| {
        panic!("double-opt SPIR-V invalid for {profile}: {e}\nsource:\n{hlsl}")
    });
    pre
}

#[test]
fn entry414_wavemultiprefix_all_6_across_stages_and_gating() {
    // 1. WaveMultiPrefixCountBits only needs GroupNonUniform + GroupNonUniformBallot.
    let count_cs = r#"
RWByteAddressBuffer outBuf : register(u0);
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint4 m = uint4(0xFFFFFFFFu, 0x0u, 0x0u, 0x0u);
    uint c = WaveMultiPrefixCountBits((tid.x & 1u) != 0u, m);
    outBuf.Store(tid.x * 4u, c);
}
"#;
    let w_cnt = compile_and_check_opts(count_cs, "main", "cs_6_6");
    assert!(has_cap(&w_cnt, CAP_GROUP_NON_UNIFORM));
    assert!(has_cap(&w_cnt, CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(!has_cap(&w_cnt, CAP_GROUP_NON_UNIFORM_VOTE));
    assert!(!has_cap(&w_cnt, CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(!has_cap(&w_cnt, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(has_op(&w_cnt, OP_GROUP_NON_UNIFORM_BALLOT));
    assert!(has_op(&w_cnt, OP_BITWISE_AND));
    assert!(has_op(&w_cnt, OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT));

    // 2. All 6 intrinsics across cs_6_6, ps_6_6, ms_6_5, as_6_5, lib_6_5.
    let cs_all = r#"
RWByteAddressBuffer outBuf : register(u0);
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint4 mask = WaveActiveBallot((tid.x & 1u) != 0u);
    float fs = WaveMultiPrefixSum(float(tid.x), mask);
    float fp = WaveMultiPrefixProduct(1.5 + float(tid.x) * 0.01, mask);
    int isum = WaveMultiPrefixSum(int(tid.x) - 4, mask);
    uint up = WaveMultiPrefixProduct(tid.x + 1u, mask);
    uint ba = WaveMultiPrefixBitAnd(tid.x | 0xFu, mask);
    uint bo = WaveMultiPrefixBitOr(1u << (tid.x & 7u), mask);
    uint bx = WaveMultiPrefixBitXor(tid.x * 3u, mask);
    uint bc = WaveMultiPrefixCountBits((tid.x & 2u) != 0u, mask);
    float4 v4 = WaveMultiPrefixSum(float4(fs, fp, float(isum), float(up)), mask);
    outBuf.Store<float4>(tid.x * 16u, v4 + float4(float(ba), float(bo), float(bx), float(bc)));
}
"#;
    let w_cs = compile_and_check_opts(cs_all, "main", "cs_6_6");
    for cap in [
        CAP_GROUP_NON_UNIFORM,
        CAP_GROUP_NON_UNIFORM_VOTE,
        CAP_GROUP_NON_UNIFORM_BALLOT,
        CAP_GROUP_NON_UNIFORM_SHUFFLE,
    ] {
        assert!(has_cap(&w_cs, cap), "cs_6_6 missing cap {cap}");
    }
    assert!(!has_cap(&w_cs, CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(!has_cap(&w_cs, CAP_INT64));
    assert!(!has_cap(&w_cs, CAP_FLOAT64));
    assert!(has_op(&w_cs, OP_LOOP_MERGE));
    assert!(has_op(&w_cs, OP_GROUP_NON_UNIFORM_ANY));
    assert!(has_op(&w_cs, OP_GROUP_NON_UNIFORM_SHUFFLE));

    let ps_all = r#"
float4 main(float4 pos : SV_Position, uint pid : SV_PrimitiveID) : SV_Target0 {
    uint4 m = uint4(0xFFFFu, 0u, 0u, 0u);
    float s = WaveMultiPrefixSum(pos.x, m);
    float p = WaveMultiPrefixProduct(max(pos.y, 0.5), m);
    uint a = WaveMultiPrefixBitAnd(pid | 1u, m);
    uint o = WaveMultiPrefixBitOr(pid, m);
    uint x = WaveMultiPrefixBitXor(pid * 5u, m);
    uint c = WaveMultiPrefixCountBits((pid & 1u) != 0u, m);
    return float4(s, p, float(a ^ o ^ x), float(c));
}
"#;
    let w_ps = compile_and_check_opts(ps_all, "main", "ps_6_6");
    assert!(has_cap(&w_ps, CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_op(&w_ps, OP_LOOP_MERGE));

    let ms_all = r#"
struct VertOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void main(uint gtid : SV_GroupThreadID, out vertices VertOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    uint4 m = uint4(0x7u, 0u, 0u, 0u);
    float s = WaveMultiPrefixSum(float(gtid + 1u), m);
    float p = WaveMultiPrefixProduct(float(gtid + 1u), m);
    uint b = WaveMultiPrefixBitAnd(gtid | 0xFu, m)
           | WaveMultiPrefixBitOr(1u << gtid, m)
           ^ WaveMultiPrefixBitXor(gtid * 2u, m);
    uint c = WaveMultiPrefixCountBits(gtid != 1u, m);
    if (gtid < 3) {
        verts[gtid].pos = float4(s * 0.1, p * 0.1, 0.0, 1.0);
        verts[gtid].col = float4(float(b), float(c), s, p);
    }
    if (gtid == 0) {
        tris[0] = uint3(0, 1, 2);
    }
}
"#;
    let w_ms = compile_and_check_opts(ms_all, "main", "ms_6_5");
    assert!(has_cap(&w_ms, CAP_MESH_SHADING_EXT));
    assert!(has_ext(&w_ms, "SPV_EXT_mesh_shader"));
    assert!(has_cap(&w_ms, CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_op(&w_ms, OP_LOOP_MERGE));

    let as_all = r#"
struct Payload {
    uint count;
    float scale;
};
groupshared Payload s_payload;
[numthreads(32, 1, 1)]
void main(uint gtid : SV_GroupThreadID) {
    uint4 m = uint4(0xFFFFFFFFu, 0u, 0u, 0u);
    uint s = WaveMultiPrefixSum(gtid + 1u, m);
    uint p = WaveMultiPrefixProduct((gtid & 3u) + 1u, m);
    uint bx = WaveMultiPrefixBitXor(gtid, m);
    uint ba = WaveMultiPrefixBitAnd(gtid | 0x1u, m);
    uint bo = WaveMultiPrefixBitOr(1u << (gtid & 7u), m);
    uint c = WaveMultiPrefixCountBits((gtid & 1u) == 0u, m);
    if (gtid == 0) {
        s_payload.count = (s ^ p ^ bx ^ ba ^ bo) + c;
        s_payload.scale = float(c);
    }
    GroupMemoryBarrierWithGroupSync();
    DispatchMesh(1, 1, 1, s_payload);
}
"#;
    let w_as = compile_and_check_opts(as_all, "main", "as_6_5");
    assert!(has_cap(&w_as, CAP_MESH_SHADING_EXT));
    assert!(has_ext(&w_as, "SPV_EXT_mesh_shader"));
    assert!(has_cap(&w_as, CAP_GROUP_NON_UNIFORM_SHUFFLE));

    let lib_all = r#"
RWByteAddressBuffer outBuf : register(u0);
[shader("raygeneration")]
void RayGenMain() {
    uint3 idx = DispatchRaysIndex();
    uint4 m = uint4(0xFFFFFFFFu, 0u, 0u, 0u);
    int2 iv = WaveMultiPrefixSum(int2(int(idx.x), -int(idx.y)), m);
    uint2 uv = WaveMultiPrefixBitOr(uint2(idx.x, idx.y), m);
    uint cnt = WaveMultiPrefixCountBits(idx.x > 0u, m);
    outBuf.Store<uint4>(idx.x * 16u, uint4(uint(iv.x), uint(iv.y), uv.x ^ uv.y, cnt));
}
"#;
    let w_lib = compile_and_check_opts(lib_all, "RayGenMain", "lib_6_5");
    assert!(has_cap(&w_lib, CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(has_op(&w_lib, OP_LOOP_MERGE));
}

#[test]
fn entry414_wavemultiprefix_64bit_exact_types() {
    let cs64 = r#"
ByteAddressBuffer inBuf : register(t0);
RWByteAddressBuffer outBuf : register(u0);
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint4 m = uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u);
    uint64_t u64 = inBuf.Load<uint64_t>(tid.x * 8u);
    int64_t i64 = inBuf.Load<int64_t>(tid.x * 8u + 256u);
    double d = inBuf.Load<double>(tid.x * 8u + 512u);
    uint64_t su = WaveMultiPrefixSum(u64, m);
    int64_t pi = WaveMultiPrefixProduct(i64, m);
    uint64_t ba = WaveMultiPrefixBitAnd(u64, m);
    uint64_t bo = WaveMultiPrefixBitOr(u64, m);
    uint64_t bx = WaveMultiPrefixBitXor(u64, m);
    double sd = WaveMultiPrefixSum(d, m);
    double pd = WaveMultiPrefixProduct(d, m);
    outBuf.Store<uint64_t>(tid.x * 32u, su ^ ba ^ bo ^ bx);
    outBuf.Store<int64_t>(tid.x * 32u + 8u, pi);
    outBuf.Store<double>(tid.x * 32u + 16u, sd);
    outBuf.Store<double>(tid.x * 32u + 24u, pd);
}
"#;
    let w_cs = compile_and_check_opts(cs64, "main", "cs_6_6");
    assert!(has_cap(&w_cs, CAP_INT64));
    assert!(has_cap(&w_cs, CAP_FLOAT64));
    assert!(has_int_type(&w_cs, 64, 0));
    assert!(has_float_type(&w_cs, 64));

    let lib64 = r#"
RWByteAddressBuffer outBuf : register(u0);
[shader("raygeneration")]
void RayGen64() {
    uint3 idx = DispatchRaysIndex();
    uint4 m = uint4(0xFFFFFFFFu, 0u, 0u, 0u);
    uint64_t u64 = WaveMultiPrefixSum(uint64_t(idx.x) + uint64_t(3), m);
    int64_t i64 = WaveMultiPrefixBitXor(int64_t(idx.y) - int64_t(5), m);
    double d = WaveMultiPrefixProduct(double(idx.x) + 1.5, m);
    outBuf.Store<uint64_t>(0u, u64);
    outBuf.Store<int64_t>(8u, i64);
    outBuf.Store<double>(16u, d);
}
"#;
    let w_lib = compile_and_check_opts(lib64, "RayGen64", "lib_6_5");
    assert!(has_cap(&w_lib, CAP_INT64));
    assert!(has_cap(&w_lib, CAP_FLOAT64));
    assert!(has_int_type(&w_lib, 64, 0));
    assert!(has_int_type(&w_lib, 64, 1));
    assert!(has_float_type(&w_lib, 64));
}

#[test]
fn entry414_byteaddressbuffer_loadt_storet_all_types_and_comparisons() {
    let cs_bab = r#"
struct Inner {
    uint2 ids;
    float weight;
    bool flag;
};
struct MyStruct {
    float4 pos;
    Inner inner;
    float4x4 xform;
    uint64_t handle;
    double timestamp;
};
ByteAddressBuffer inBuf : register(t0);
RWByteAddressBuffer outBuf : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint off = tid.x * 128u;
    MyStruct s = inBuf.Load<MyStruct>(off);
    float4 v4 = inBuf.Load<float4>(off + 16u);
    uint2 u2 = inBuf.Load<uint2>(off + 32u);
    float4x4 rm = inBuf.Load<row_major float4x4>(off + 48u);
    float4x4 cm = inBuf.Load<column_major float4x4>(off + 48u);
    // Ensure comparison expressions are not misparsed as templated method calls.
    bool cmp = (v4.x < s.pos.y) && (u2.x > u2.y);
    if (cmp && s.inner.flag) {
        s.pos = v4 + rm[0] + cm[0];
        s.inner.ids = u2;
        s.inner.weight = s.inner.weight + 1.0;
    }
    outBuf.Store<MyStruct>(off, s);
    outBuf.Store<float4>(off + 128u, s.pos);
    outBuf.Store<uint2>(off + 144u, s.inner.ids);
    outBuf.Store<float4x4>(off + 160u, rm);
    MyStruct roundtrip = outBuf.Load<MyStruct>(off);
    outBuf.Store<float>(off + 224u, roundtrip.inner.weight);
}
"#;
    let w_cs = compile_and_check_opts(cs_bab, "main", "cs_6_6");
    assert!(has_op(&w_cs, OP_LOAD));
    assert!(has_op(&w_cs, OP_STORE));
    assert!(has_op(&w_cs, OP_ACCESS_CHAIN));

    let ms_bab = r#"
struct PackedItem {
    float4 pos;
    uint2 meta;
    row_major float3x4 m;
};
ByteAddressBuffer inBuf : register(t0);
RWByteAddressBuffer outBuf : register(u0);
struct VertOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void main(uint gtid : SV_GroupThreadID, out vertices VertOut verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    PackedItem it = inBuf.Load<PackedItem>(gtid * 64u);
    float4x4 mat = inBuf.Load<float4x4>(gtid * 64u + 16u);
    bool cond = (it.pos.x < it.pos.y) && (it.meta.x > 0u);
    if (gtid < 3) {
        verts[gtid].pos = cond ? (it.pos + mat[0]) : it.pos;
        verts[gtid].uv = float2(it.m[0].xy);
    }
    if (gtid == 0) {
        outBuf.Store<PackedItem>(0u, it);
        outBuf.Store<float4>(80u, it.pos);
        outBuf.Store<uint2>(96u, it.meta);
        tris[0] = uint3(0, 1, 2);
    }
}
"#;
    let w_ms = compile_and_check_opts(ms_bab, "main", "ms_6_5");
    assert!(has_cap(&w_ms, CAP_MESH_SHADING_EXT));
    assert!(has_op(&w_ms, OP_LOAD));
    assert!(has_op(&w_ms, OP_STORE));

    let lib_bab = r#"
struct Node {
    float4 bounds;
    uint2 children;
    uint64_t addr;
    double score;
};
ByteAddressBuffer sceneBuf : register(t0);
RWByteAddressBuffer outBuf : register(u0);
[shader("raygeneration")]
void RayGenLoadStore() {
    uint3 idx = DispatchRaysIndex();
    Node n = sceneBuf.Load<Node>(idx.x * 48u);
    float4x4 xf = sceneBuf.Load<float4x4>(0u);
    if (n.bounds.x < n.bounds.y && n.children.x > 0u) {
        n.bounds = mul(xf, n.bounds);
    }
    outBuf.Store<Node>(idx.x * 48u, n);
    outBuf.Store<uint64_t>(idx.x * 48u + 24u, n.addr);
    outBuf.Store<double>(idx.x * 48u + 32u, n.score);
}
"#;
    let w_lib = compile_and_check_opts(lib_bab, "RayGenLoadStore", "lib_6_5");
    assert!(has_cap(&w_lib, CAP_INT64));
    assert!(has_cap(&w_lib, CAP_FLOAT64));
    assert!(has_op(&w_lib, OP_LOAD));
    assert!(has_op(&w_lib, OP_STORE));

    // Read-only ByteAddressBuffer.Store<T> must fail cleanly.
    let bad_store = r#"
ByteAddressBuffer roBuf : register(t0);
[numthreads(1, 1, 1)]
void main() {
    roBuf.Store<float4>(0u, float4(1.0, 2.0, 3.0, 4.0));
}
"#;
    let cs_opts = HlslCompileOptions {
        entry_point: "main",
        target: "cs_6_6",
        source_name: "bad_ro_store.hlsl",
        defines: &[],
        flags: 0,
    };
    assert!(compile_hlsl_to_spirv(bad_store, &cs_opts).is_err());
    let ms_opts = HlslCompileOptions {
        entry_point: "main",
        target: "ms_6_5",
        source_name: "bad_ro_store_ms.hlsl",
        defines: &[],
        flags: 0,
    };
    let bad_ms_store = r#"
ByteAddressBuffer roBuf : register(t0);
struct V { float4 pos : SV_Position; };
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices V v[1], out indices uint3 t[1]) {
    SetMeshOutputCounts(1, 1);
    roBuf.Store<float4>(0u, float4(1.0, 2.0, 3.0, 4.0));
    v[0].pos = float4(0.0, 0.0, 0.0, 1.0);
    t[0] = uint3(0, 0, 0);
}
"#;
    assert!(compile_hlsl_to_spirv(bad_ms_store, &ms_opts).is_err());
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
fn entry414_fuzz_2640_wavemultiprefix_bab_loadt_mesh() {
    let mut rng = Rng(0xE414_2640_CAFE_BABEu64);
    let profiles = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let wmp_ops = [
        ("WaveMultiPrefixSum", false),
        ("WaveMultiPrefixProduct", false),
        ("WaveMultiPrefixBitAnd", true),
        ("WaveMultiPrefixBitOr", true),
        ("WaveMultiPrefixBitXor", true),
    ];
    let int_types = ["int", "uint", "int2", "uint2", "int4", "uint4"];
    let num_types = ["float", "float2", "float4", "int", "uint", "int2", "uint4"];
    let wide_types = ["int64_t", "uint64_t", "double"];
    let mat_types = [
        "float4x4",
        "row_major float4x4",
        "column_major float4x4",
        "row_major float3x4",
        "float2x2",
    ];
    let mut validated = 0usize;
    let mut seen_profiles = BTreeSet::new();

    for case in 0..2640usize {
        let profile = profiles[case % profiles.len()];
        seen_profiles.insert(profile);
        let use_wide = (rng.pick(4) == 0) && !matches!(profile, "ps_6_6");
        let (op_name, is_bit) = wmp_ops[rng.pick(wmp_ops.len())];
        let val_ty = if use_wide {
            if is_bit {
                wide_types[rng.pick(2)]
            } else {
                wide_types[rng.pick(wide_types.len())]
            }
        } else if is_bit {
            int_types[rng.pick(int_types.len())]
        } else {
            num_types[rng.pick(num_types.len())]
        };
        let off = (rng.pick(8) as u32) * 16u32;
        let use_count_bits = rng.pick(3) == 0;
        let use_mat = rng.pick(2) == 0;
        let mat_ty = mat_types[rng.pick(mat_types.len())];
        let mask_expr = match rng.pick(3) {
            0 => "uint4(0xFFFFFFFFu, 0u, 0u, 0u)",
            1 => "uint4(0x55555555u, 0xAAAAAAAAu, 0u, 0u)",
            _ => "WaveActiveBallot(true)",
        };
        let seed_val = match val_ty {
            "float" => "float(lane) + 1.0",
            "float2" => "float2(float(lane) + 1.0, 2.0)",
            "float4" => "float4(float(lane) + 1.0, 2.0, 3.0, 4.0)",
            "int" => "int(lane) + 1",
            "int2" => "int2(int(lane) + 1, -2)",
            "int4" => "int4(int(lane) + 1, -2, 3, -4)",
            "uint" => "lane + 1u",
            "uint2" => "uint2(lane + 1u, 3u)",
            "uint4" => "uint4(lane + 1u, 3u, 5u, 7u)",
            "int64_t" => "inBuf.Load<int64_t>(off)",
            "uint64_t" => "inBuf.Load<uint64_t>(off)",
            "double" => "inBuf.Load<double>(off)",
            _ => "lane",
        };
        let load_ty = if use_wide && rng.pick(2) == 0 {
            wide_types[rng.pick(wide_types.len())]
        } else if use_mat {
            mat_ty
        } else {
            "MyRec"
        };
        let use_extra = if load_ty == "MyRec" {
            "MyRec rec = inBuf.Load<MyRec>(off);\n    bool cmp = (rec.a.x < rec.a.y) && (rec.b.x > 0u);\n    float extra = cmp ? rec.a.x : rec.a.y;\n    outBuf.Store<MyRec>(off, rec);"
        } else {
            "float extra = 0.0;"
        };
        let mat_line = if load_ty != "MyRec" && load_ty == mat_ty {
            format!("{mat_ty} mval = inBuf.Load<{mat_ty}>({off}u);\n    outBuf.Store<{mat_ty}>({off}u, mval);\n    extra = mval[0].x;")
        } else if load_ty != "MyRec" {
            format!("{load_ty} wv = inBuf.Load<{load_ty}>({off}u);\n    outBuf.Store<{load_ty}>({off}u, wv);")
        } else {
            String::new()
        };
        let cb_line = if use_count_bits {
            format!("uint cb = WaveMultiPrefixCountBits((lane & 1u) != 0u, {mask_expr});")
        } else {
            "uint cb = 0u;".to_owned()
        };
        let wmp_line = format!("{val_ty} wres = {op_name}({seed_val}, {mask_expr});");
        let wmp_store = if use_wide {
            format!("outBuf.Store<{val_ty}>({}u, wres);", off + 16u32)
        } else {
            match val_ty {
                "float" | "int" | "uint" => "extra += float(wres) + float(cb);".to_owned(),
                "float2" | "int2" | "uint2" => "extra += float(wres.x) + float(cb);".to_owned(),
                _ => "extra += float(wres.x + wres.w) + float(cb);".to_owned(),
            }
        };

        let hlsl = match profile {
            "cs_6_6" => format!(
                r#"
struct MyRec {{ float4 a; uint2 b; }};
ByteAddressBuffer inBuf : register(t0);
RWByteAddressBuffer outBuf : register(u0);
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint lane = tid.x;
    uint off = {off}u;
    {use_extra}
    {mat_line}
    {cb_line}
    {wmp_line}
    {wmp_store}
    outBuf.Store<float>(off + 64u, extra);
}}
"#
            ),
            "ps_6_6" => format!(
                r#"
struct MyRec {{ float4 a; uint2 b; }};
ByteAddressBuffer inBuf : register(t0);
RWByteAddressBuffer outBuf : register(u0);
float4 main(float4 pos : SV_Position, uint pid : SV_PrimitiveID) : SV_Target0 {{
    uint lane = pid;
    uint off = {off}u;
    {use_extra}
    {mat_line}
    {cb_line}
    {wmp_line}
    {wmp_store}
    return float4(extra, pos.x, float(cb), 1.0);
}}
"#
            ),
            "ms_6_5" => format!(
                r#"
struct MyRec {{ float4 a; uint2 b; }};
struct VertOut {{ float4 pos : SV_Position; float4 col : COLOR0; }};
ByteAddressBuffer inBuf : register(t0);
RWByteAddressBuffer outBuf : register(u0);
[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void main(uint gtid : SV_GroupThreadID, out vertices VertOut verts[3], out indices uint3 tris[1]) {{
    SetMeshOutputCounts(3, 1);
    uint lane = gtid;
    uint off = {off}u;
    {use_extra}
    {mat_line}
    {cb_line}
    {wmp_line}
    {wmp_store}
    if (gtid < 3) {{
        verts[gtid].pos = float4(extra, 0.0, 0.0, 1.0);
        verts[gtid].col = float4(extra, float(cb), 0.0, 1.0);
    }}
    if (gtid == 0) {{
        tris[0] = uint3(0, 1, 2);
    }}
}}
"#
            ),
            "as_6_5" => format!(
                r#"
struct MyRec {{ float4 a; uint2 b; }};
struct Payload {{ uint val; }};
groupshared Payload s_pay;
ByteAddressBuffer inBuf : register(t0);
RWByteAddressBuffer outBuf : register(u0);
[numthreads(32, 1, 1)]
void main(uint gtid : SV_GroupThreadID) {{
    uint lane = gtid;
    uint off = {off}u;
    {use_extra}
    {mat_line}
    {cb_line}
    {wmp_line}
    {wmp_store}
    if (gtid == 0) {{
        s_pay.val = uint(extra) + cb;
    }}
    GroupMemoryBarrierWithGroupSync();
    DispatchMesh(1, 1, 1, s_pay);
}}
"#
            ),
            _ => format!(
                r#"
struct MyRec {{ float4 a; uint2 b; }};
ByteAddressBuffer inBuf : register(t0);
RWByteAddressBuffer outBuf : register(u0);
[shader("raygeneration")]
void main() {{
    uint lane = DispatchRaysIndex().x;
    uint off = {off}u;
    {use_extra}
    {mat_line}
    {cb_line}
    {wmp_line}
    {wmp_store}
    outBuf.Store<float>(off + 64u, extra);
}}
"#
            ),
        };

        let _ = compile_and_check_opts(&hlsl, "main", profile);
        validated += 1;
    }

    assert_eq!(validated, 2640);
    assert_eq!(seen_profiles.len(), 5);
}
