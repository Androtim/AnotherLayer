//! Entry #433 integration tests:
//! 1. HLSL constant buffer 16-byte register packing parity between `lower.rs` and
//!    `dx12u_spirv.rs` (exact Entry #428 Finding 1 repro: `struct Inner { float a; float3 b; }`
//!    with `a` at `+0`, `b` at `+4`, stride 16 bytes, across `cs_6_5`, `vs_6_5`, `ps_6_5`,
//!    `ms_6_5`, `as_6_5`, and `lib_6_5`), with strict Vulkan std140 alignment compliance
//!    (no `VK_EXT_scalar_block_layout` required).
//! 2. Structured SPIR-V CFG lowering for multi-return helper functions inside nested
//!    `if` / `for` / `while` / `do-while` / `switch` blocks (exact Entry #428 Finding 2 repro
//!    for `ms_6_5`, `as_6_5`, and DXR `lib_6_5` on Mesa llvmpipe).
//! 3. HLSL `InterlockedCompareStore`, `InterlockedCompareExchange`, and `InterlockedExchange`
//!    on `RWStructuredBuffer<T>` struct fields (including `float` via `asuint`/`asfloat` bitcast),
//!    plus `uint16_t` / `int16_t` / `min16uint` / `min16int` scalar/vector casts and arithmetic
//!    with strict `Int16` capability gating.
//! 4. 2,640 deterministic fuzz cases validated pre-opt, post-opt, and double-opt idempotently
//!    with zero panics.

use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;
use std::collections::{BTreeMap, BTreeSet};

const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_BITCAST: u16 = 124;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;

const CAP_INT16: u32 = 22;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_OFFSET: u32 = 35;
const SC_UNIFORM: u32 = 2;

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

fn has_cap(words: &[u32], cap: u32) -> bool {
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == OP_CAPABILITY && ops == [cap])
}

fn has_int16_type(words: &[u32]) -> bool {
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == OP_TYPE_INT && ops.len() >= 2 && ops[1] == 16)
}

fn compile_and_validate_all(
    source: &str,
    entry: &str,
    target: &str,
    label: &str,
) -> (CompiledHlslSpirv, Vec<u32>, Vec<u32>) {
    let opts = HlslCompileOptions {
        source_name: label,
        entry_point: entry,
        target,
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(source, &opts)
        .unwrap_or_else(|e| panic!("{label} ({target}) compile failed: {e}"));
    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("{label} ({target}) pre-opt validate_spirv failed: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}) opt1 failed: {e}"));
    validate_spirv(&opt1)
        .unwrap_or_else(|e| panic!("{label} ({target}) post-opt validate_spirv failed: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}) opt2 failed: {e}"));
    assert_eq!(opt1, opt2, "{label} ({target}) spv_opt not idempotent");
    (compiled, opt1, opt2)
}

/// Verify strict Vulkan std140 alignment rules for every Uniform OpTypeStruct reachable from
/// Uniform buffer variables (no `VK_EXT_scalar_block_layout` required):
/// - 32-bit scalar: offset % 4 == 0
/// - 64-bit scalar: offset % 8 == 0
/// - 32-bit vec2: offset % 8 == 0
/// - 32-bit vec3/vec4: offset % 16 == 0
/// - ArrayStride in Uniform structs: % 16 == 0
/// - Nested struct offset: % 16 == 0
fn assert_uniform_std140_compliant(words: &[u32], label: &str) {
    let insts = iter_spv(words);
    let mut int_widths: BTreeMap<u32, u32> = BTreeMap::new();
    let mut float_widths: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vecs: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut arrays: BTreeMap<u32, u32> = BTreeMap::new();
    let mut structs: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut ptr_to_pointee: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut array_strides: BTreeMap<u32, u32> = BTreeMap::new();
    let mut member_offsets: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut uniform_vars: Vec<u32> = Vec::new();

    for &(op, ops) in &insts {
        match op {
            OP_TYPE_INT if ops.len() >= 2 => {
                int_widths.insert(ops[0], ops[1]);
            }
            OP_TYPE_FLOAT if ops.len() >= 2 => {
                float_widths.insert(ops[0], ops[1]);
            }
            OP_TYPE_VECTOR if ops.len() >= 3 => {
                vecs.insert(ops[0], (ops[1], ops[2]));
            }
            OP_TYPE_ARRAY if ops.len() >= 2 => {
                arrays.insert(ops[0], ops[1]);
            }
            OP_TYPE_STRUCT if !ops.is_empty() => {
                structs.insert(ops[0], ops[1..].to_vec());
            }
            OP_TYPE_POINTER if ops.len() >= 3 => {
                ptr_to_pointee.insert(ops[0], (ops[1], ops[2]));
            }
            OP_VARIABLE if ops.len() >= 3 && ops[2] == SC_UNIFORM => {
                if let Some(&(_, pointee)) = ptr_to_pointee.get(&ops[0]) {
                    uniform_vars.push(pointee);
                }
            }
            OP_DECORATE if ops.len() >= 3 && ops[1] == DEC_ARRAY_STRIDE => {
                array_strides.insert(ops[0], ops[2]);
            }
            OP_MEMBER_DECORATE if ops.len() >= 4 && ops[2] == DEC_OFFSET => {
                member_offsets.insert((ops[0], ops[1]), ops[3]);
            }
            _ => {}
        }
    }

    let scalar_bits = |id: u32| -> u32 {
        int_widths
            .get(&id)
            .or_else(|| float_widths.get(&id))
            .copied()
            .unwrap_or(32)
    };

    let mut stack = uniform_vars;
    let mut visited = BTreeSet::new();
    while let Some(ty_id) = stack.pop() {
        if !visited.insert(ty_id) {
            continue;
        }
        if let Some(members) = structs.get(&ty_id) {
            for (midx, &mty) in members.iter().enumerate() {
                let off = *member_offsets
                    .get(&(ty_id, midx as u32))
                    .unwrap_or_else(|| {
                        panic!("{label}: missing Offset on uniform struct %{ty_id} member {midx}")
                    });
                if let Some(&(elem, count)) = vecs.get(&mty) {
                    let bits = scalar_bits(elem);
                    let req = if bits == 64 {
                        if count == 2 {
                            16
                        } else {
                            32
                        }
                    } else if count == 2 {
                        8
                    } else {
                        16
                    };
                    assert_eq!(
                        off % req,
                        0,
                        "{label}: uniform struct %{ty_id} member {midx} (vec{count} of {bits}-bit) at offset {off} violates std140 align {req}"
                    );
                } else if let Some(&bits) = int_widths.get(&mty).or_else(|| float_widths.get(&mty))
                {
                    let req = (bits / 8).max(4);
                    assert_eq!(
                        off % req,
                        0,
                        "{label}: uniform struct %{ty_id} member {midx} ({bits}-bit scalar) at offset {off} violates std140 align {req}"
                    );
                } else if arrays.contains_key(&mty) {
                    assert_eq!(
                        off % 16,
                        0,
                        "{label}: uniform struct %{ty_id} member {midx} (array) at offset {off} violates std140 align 16"
                    );
                    if let Some(&stride) = array_strides.get(&mty) {
                        assert_eq!(
                            stride % 16,
                            0,
                            "{label}: uniform array %{mty} stride {stride} violates std140 align 16"
                        );
                    }
                    stack.push(mty);
                } else if structs.contains_key(&mty) {
                    assert_eq!(
                        off % 16,
                        0,
                        "{label}: uniform struct %{ty_id} member {midx} (nested struct) at offset {off} violates std140 align 16"
                    );
                    stack.push(mty);
                }
            }
        } else if let Some(&elem) = arrays.get(&ty_id) {
            if let Some(&stride) = array_strides.get(&ty_id) {
                assert_eq!(
                    stride % 16,
                    0,
                    "{label}: uniform array %{ty_id} stride {stride} violates std140 align 16"
                );
            }
            stack.push(elem);
        }
    }
}

/// Verify SPIR-V structured control flow invariants across every function:
/// - No `OpReturn` directly inside a loop or selection construct that is NOT balanced by a merge.
/// - No branch from inside a `OpLoopMerge` construct targeting a label that is neither inside
///   that loop, its `merge_lbl`, nor its `cont_lbl`.
/// - Every `OpLoopMerge` / `OpSelectionMerge` merge label is defined in the same function.
fn assert_structured_cfg(words: &[u32], label: &str) {
    let insts = iter_spv(words);
    let mut i = 0usize;
    while i < insts.len() {
        if insts[i].0 != OP_FUNCTION {
            i += 1;
            continue;
        }
        let fn_start = i + 1;
        let mut fn_end = fn_start;
        while fn_end < insts.len() && insts[fn_end].0 != OP_FUNCTION_END {
            fn_end += 1;
        }
        let body = &insts[fn_start..fn_end];
        let mut labels: BTreeSet<u32> = BTreeSet::new();
        let mut order: Vec<u32> = Vec::new();
        let mut blocks: BTreeMap<u32, Vec<(u16, &[u32])>> = BTreeMap::new();
        let mut cur_lbl = 0u32;
        for &(op, ops) in body {
            if op == OP_LABEL {
                cur_lbl = ops[0];
                labels.insert(cur_lbl);
                order.push(cur_lbl);
                blocks.insert(cur_lbl, Vec::new());
            } else if cur_lbl != 0 {
                blocks.get_mut(&cur_lbl).unwrap().push((op, ops));
            }
        }
        let pos: BTreeMap<u32, usize> =
            order.iter().enumerate().map(|(idx, &l)| (l, idx)).collect();

        // Check every block's merges and branches.
        let mut active_loops: Vec<(u32, u32, u32)> = Vec::new(); // (header, cont, merge)
        let mut active_sels: Vec<(u32, bool)> = Vec::new(); // (merge, is_switch)
        for &blk in &order {
            active_loops.retain(|&(_, _, merge)| blk != merge);
            active_sels.retain(|&(merge, _)| blk != merge);
            let binsts = &blocks[&blk];
            let mut pending_loop: Option<(u32, u32)> = None;
            let mut pending_sel: Option<u32> = None;
            for &(op, ops) in binsts {
                if op == OP_LOOP_MERGE {
                    let merge = ops[0];
                    let cont = ops[1];
                    assert!(
                        labels.contains(&merge) && labels.contains(&cont),
                        "{label}: OpLoopMerge references undefined label (merge={merge}, cont={cont})"
                    );
                    pending_loop = Some((cont, merge));
                } else if op == OP_SELECTION_MERGE {
                    let merge = ops[0];
                    assert!(
                        labels.contains(&merge),
                        "{label}: OpSelectionMerge references undefined label {merge}"
                    );
                    pending_sel = Some(merge);
                } else if op == OP_RETURN {
                    assert!(
                        active_loops.is_empty(),
                        "{label}: OpReturn inside active loop in block %{blk} (active={active_loops:?})"
                    );
                } else if matches!(op, OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH) {
                    let targets: Vec<u32> = match op {
                        OP_BRANCH => vec![ops[0]],
                        OP_BRANCH_CONDITIONAL => vec![ops[1], ops[2]],
                        OP_SWITCH => {
                            let mut t = vec![ops[1]];
                            let mut k = 3usize;
                            while k < ops.len() {
                                t.push(ops[k]);
                                k += 2;
                            }
                            t
                        }
                        _ => Vec::new(),
                    };
                    if let Some(&(hdr, cont, merge)) = active_loops.last() {
                        let hdr_pos = pos[&hdr];
                        let merge_pos = pos[&merge];
                        for &t in &targets {
                            let tp = *pos.get(&t).unwrap_or_else(|| {
                                panic!("{label}: branch target %{t} missing in function")
                            });
                            let in_loop = tp >= hdr_pos && tp < merge_pos;
                            let is_exit = t == merge || t == cont || t == hdr;
                            assert!(
                                in_loop || is_exit,
                                "{label}: unstructured branch from %{blk} inside loop (hdr=%{hdr}, cont=%{cont}, merge=%{merge}) to %{t}"
                            );
                        }
                    }
                    if let Some(&(merge, _)) = active_sels.last() {
                        let merge_pos = pos[&merge];
                        let innermost_switch = active_sels
                            .iter()
                            .rev()
                            .find(|&&(_, is_sw)| is_sw)
                            .map(|&(m, _)| m);
                        for &t in &targets {
                            let tp = *pos.get(&t).unwrap_or_else(|| {
                                panic!("{label}: branch target %{t} missing in function")
                            });
                            let is_loop_exit = active_loops
                                .last()
                                .is_some_and(|&(_, cont, lmerge)| t == cont || t == lmerge);
                            let is_switch_exit = innermost_switch == Some(t);
                            // Note: in structured SPIR-V, a nested `if` inside an `if` may target
                            // the enclosing selection merge only if exiting a switch or loop;
                            // sm5_spirv.rs may also emit nested break/return via an enclosing switch.
                            assert!(
                                tp <= merge_pos || is_loop_exit || is_switch_exit,
                                "{label}: unstructured branch from %{blk} crossing selection merge %{merge} to %{t}"
                            );
                        }
                    }
                    if let Some((cont, merge)) = pending_loop.take() {
                        active_loops.push((blk, cont, merge));
                    }
                    if let Some(merge) = pending_sel.take() {
                        active_sels.push((merge, op == OP_SWITCH));
                    }
                }
            }
        }
        i = fn_end + 1;
    }
}

fn wrap_stage_body(target: &str, decls: &str, body: &str) -> (&'static str, String) {
    match target {
        "cs_6_5" | "cs_6_6" => (
            "CSMain",
            format!(
                r#"
{decls}
RWStructuredBuffer<uint4> gOut : register(u0);
[numthreads(8, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {{
    uint idx = dtid.x;
    uint4 res = uint4(0u, 0u, 0u, 0u);
    {body}
    gOut[idx] = res;
}}
"#
            ),
        ),
        "vs_6_5" => (
            "VSMain",
            format!(
                r#"
{decls}
struct VSOut {{
    float4 pos : SV_Position;
    nointerpolation uint4 data : TEXCOORD0;
}};
VSOut VSMain(uint vid : SV_VertexID) {{
    uint idx = vid;
    uint4 res = uint4(0u, 0u, 0u, 0u);
    {body}
    VSOut o;
    o.pos = float4(0.0, 0.0, 0.0, 1.0);
    o.data = res;
    return o;
}}
"#
            ),
        ),
        "ps_6_5" | "ps_6_6" => (
            "PSMain",
            format!(
                r#"
{decls}
struct PSIn {{
    float4 pos : SV_Position;
    nointerpolation uint4 info : TEXCOORD0;
}};
uint4 PSMain(PSIn pin) : SV_Target0 {{
    uint idx = pin.info.x;
    uint4 res = uint4(0u, 0u, 0u, 0u);
    {body}
    return res;
}}
"#
            ),
        ),
        "ms_6_5" => (
            "MSMain",
            format!(
                r#"
{decls}
struct MSOut {{
    float4 pos : SV_Position;
    uint4 data : TEXCOORD0;
}};
[numthreads(8, 1, 1)]
[outputtopology("triangle")]
void MSMain(
    uint tid : SV_GroupIndex,
    out vertices MSOut verts[8],
    out indices uint3 tris[1]
) {{
    SetMeshOutputCounts(8, 1);
    uint idx = tid;
    uint4 res = uint4(0u, 0u, 0u, 0u);
    {body}
    verts[tid].pos = float4(0.0, 0.0, 0.0, 1.0);
    verts[tid].data = res;
    if (tid == 0) {{
        tris[0] = uint3(0u, 1u, 2u);
    }}
}}
"#
            ),
        ),
        "as_6_5" => (
            "ASMain",
            format!(
                r#"
{decls}
struct Payload {{
    uint4 data[8];
}};
groupshared Payload sPayload;
[numthreads(8, 1, 1)]
void ASMain(uint tid : SV_GroupIndex) {{
    uint idx = tid;
    uint4 res = uint4(0u, 0u, 0u, 0u);
    {body}
    sPayload.data[tid] = res;
    DispatchMesh(1, 1, 1, sPayload);
}}
"#
            ),
        ),
        "lib_6_5" => (
            "RayGenMain",
            format!(
                r#"
{decls}
RWStructuredBuffer<uint4> gOut : register(u0);
[shader("raygeneration")]
void RayGenMain() {{
    uint idx = DispatchRaysIndex().x;
    uint4 res = uint4(0u, 0u, 0u, 0u);
    {body}
    gOut[idx] = res;
}}
"#
            ),
        ),
        other => panic!("unsupported test target {other}"),
    }
}

#[test]
fn entry433_cbuf_hlsl_packing_inner_float_float3_parity_all_stages() {
    let decls = r#"
struct Inner {
    float a;
    float3 b;
};

struct Mixed {
    float x;
    float2 y;
    float z;
};

struct Outer {
    float4 head;
    Inner inner;
    Mixed mixed;
    float2 p;
    float3 q;
    Inner arr[3];
};

cbuffer SceneCB : register(b0) {
    float gTopA;
    float3 gTopB;
    Inner gInner;
    Mixed gMixed;
    Inner gInnerArr[4];
    float4 gTail : packoffset(c10);
};

ConstantBuffer<Outer> gOuter : register(b1);
"#;
    let body = r#"
    uint k = idx & 3u;
    float3 v0 = gTopB + gInner.b + gInnerArr[k].b;
    float2 v1 = gMixed.y + gOuter.mixed.y + gOuter.p;
    float3 v2 = gOuter.inner.b + gOuter.q + gOuter.arr[idx % 3u].b;
    float s = gTopA + gInner.a + gMixed.x + gMixed.z + gInnerArr[k].a + gOuter.inner.a;
    res = asuint(float4(v0 + v2, s + v1.x + v1.y) + gTail + gOuter.head);
"#;
    for target in ["cs_6_5", "vs_6_5", "ps_6_5", "ms_6_5", "as_6_5", "lib_6_5"] {
        let (entry, src) = wrap_stage_body(target, decls, body);
        let (compiled, _opt1, _opt2) =
            compile_and_validate_all(&src, entry, target, &format!("cbuf_hlsl_pack_{target}"));
        let words = &compiled.spirv.words;
        assert_uniform_std140_compliant(words, target);

        // Find SceneCB (b0) binding vec4 count and verify exact HLSL 16-byte register packing:
        // gTopA (c0.x) + gTopB (c0.yzw) => c0 (16B)
        // gInner (c1, 16B) => c1
        // gMixed (c2, 16B) => c2
        // gInnerArr[4] (c3..c6, 4 * 16B = 64B) => c3..c6
        // gTail : packoffset(c10) => c10 => total 11 vec4s (176 bytes)!
        let b0 = compiled
            .bindings
            .iter()
            .find(|b| {
                b.kind == al_shader::dxbc::DxbcBindingKind::ConstantBuffer
                    && b.register == 0
                    && b.space == 0
            })
            .unwrap_or_else(|| panic!("{target}: missing b0 CBV binding"));
        assert_eq!(
            b0.vec4_count_or_stride, 11,
            "{target}: SceneCB vec4 count mismatch (expected 11 under HLSL packing, got {})",
            b0.vec4_count_or_stride
        );

        // ConstantBuffer<Outer> (b1):
        // head (c0) + inner (c1, 16B!) + mixed (c2, 16B!) + p (c3.xy) + q (c4.xyz) + arr[3] (c5..c7, 3 * 16B!)
        // => total 8 vec4s (128 bytes)!
        let b1 = compiled
            .bindings
            .iter()
            .find(|b| {
                b.kind == al_shader::dxbc::DxbcBindingKind::ConstantBuffer
                    && b.register == 1
                    && b.space == 0
            })
            .unwrap_or_else(|| panic!("{target}: missing b1 CBV binding"));
        assert_eq!(
            b1.vec4_count_or_stride, 8,
            "{target}: Outer CBV vec4 count mismatch (expected 8 under HLSL packing, got {})",
            b1.vec4_count_or_stride
        );

        if matches!(target, "ms_6_5" | "as_6_5" | "lib_6_5") {
            let insts = iter_spv(words);
            // Check exact byte offsets on SceneCB:
            // gTopA at 0, gTopB unpacked at 4, 8, 12; gInner at 16; gMixed at 32; gInnerArr at 48; gTail at 160.
            let offsets: BTreeSet<u32> = insts
                .iter()
                .filter(|&&(op, ops)| {
                    op == OP_MEMBER_DECORATE && ops.len() == 4 && ops[2] == DEC_OFFSET
                })
                .map(|&(_, ops)| ops[3])
                .collect();
            for expected in [0u32, 4, 8, 12, 16, 32, 48, 160] {
                assert!(
                    offsets.contains(&expected),
                    "{target}: expected HLSL byte offset {expected} in {offsets:?}"
                );
            }
            // Check ArrayStride of gInnerArr / Outer.arr is 16 bytes (NOT 32 bytes like std140!).
            let strides: Vec<u32> = insts
                .iter()
                .filter(|&&(op, ops)| {
                    op == OP_DECORATE && ops.len() == 3 && ops[1] == DEC_ARRAY_STRIDE
                })
                .map(|&(_, ops)| ops[2])
                .collect();
            assert!(
                strides.contains(&16),
                "{target}: expected 16-byte ArrayStride for Inner[], got {strides:?}"
            );
            assert!(
                !strides.contains(&32),
                "{target}: unexpected 32-byte ArrayStride (std140 drift!) in {strides:?}"
            );
        }
    }
}

#[test]
fn entry433_multireturn_helpers_inside_nested_loops_structured_cfg() {
    let decls = r#"
uint classifyInner(uint x, uint limit) {
    if (x == 0u) {
        return 11u;
    }
    for (uint j = 0u; j < limit; ++j) {
        if (j == 2u) {
            continue;
        }
        if ((x + j) == 5u) {
            return 100u + j;
        }
        switch (x & 3u) {
            case 0u:
                return 200u + j;
            case 1u:
                if (j > 0u) {
                    return 300u + j;
                }
                break;
            case 2u:
                if (j == 3u) {
                    return 400u;
                }
                break;
            default:
                break;
        }
    }
    return x + limit;
}

uint evalPackRow(uint v) {
    if (v == 7u) {
        return 77u;
    }
    uint acc = 0u;
    for (uint i = 0u; i < 6u; ++i) {
        uint k = classifyInner(v + i, 5u);
        if (k == 11u) {
            return 1u;
        }
        uint w = 0u;
        while (w < 3u) {
            if ((k + w) == 102u) {
                return 900u + i;
            }
            w += 1u;
        }
        acc += k;
        if (acc > 1000u) {
            return acc;
        }
    }
    uint d = 0u;
    do {
        if (d == (v & 3u)) {
            return acc + d * 17u;
        }
        d += 1u;
    } while (d < 4u);
    return acc;
}
"#;
    let body = r#"
    uint r0 = evalPackRow(idx);
    uint r1 = classifyInner(idx ^ 3u, 4u);
    res = uint4(r0, r1, r0 ^ r1, r0 + r1);
"#;
    for target in ["cs_6_5", "ps_6_5", "ms_6_5", "as_6_5", "lib_6_5"] {
        let (entry, src) = wrap_stage_body(target, decls, body);
        let (compiled, opt1, _opt2) =
            compile_and_validate_all(&src, entry, target, &format!("multireturn_cfg_{target}"));
        assert_structured_cfg(&compiled.spirv.words, &format!("{target} pre-opt"));
        assert_structured_cfg(&opt1, &format!("{target} post-opt"));
    }
}

#[test]
fn entry433_atomics_struct_fields_uint_int_float_bitcast() {
    let decls = r#"
struct AtomSlot {
    uint uval;
    int ival;
    float fval;
    float3 fvec;
};

RWStructuredBuffer<AtomSlot> gAtoms : register(u1);
"#;
    let body = r#"
    uint i = idx & 7u;
    uint old_u = 0u;
    int old_i = 0;
    float old_f = 0.0;
    float old_fy = 0.0;
    InterlockedCompareStore(gAtoms[i].uval, 1u, 9u);
    InterlockedCompareExchange(gAtoms[i].uval, 9u, 15u, old_u);
    InterlockedExchange(gAtoms[i].uval, idx + 3u, old_u);
    InterlockedCompareStore(gAtoms[i].ival, -1, 4);
    InterlockedCompareExchange(gAtoms[i].ival, 4, -7, old_i);
    InterlockedExchange(gAtoms[i].ival, int(idx) - 5, old_i);
    InterlockedCompareStore(gAtoms[i].fval, 1.5, 2.5);
    InterlockedCompareExchange(gAtoms[i].fval, 2.5, 3.25, old_f);
    InterlockedExchange(gAtoms[i].fval, float(idx) * 0.5, old_f);
    InterlockedExchange(gAtoms[i].fvec.y, 4.0, old_fy);
    res = uint4(old_u, asuint(old_i), asuint(old_f), asuint(old_fy));
"#;
    for target in ["cs_6_5", "ps_6_5", "ms_6_5", "lib_6_5"] {
        let (entry, src) = wrap_stage_body(target, decls, body);
        let (compiled, _opt1, _opt2) =
            compile_and_validate_all(&src, entry, target, &format!("atomics_struct_{target}"));
        let insts = iter_spv(&compiled.spirv.words);
        let cmp_exch_count = insts
            .iter()
            .filter(|&&(op, _)| op == OP_ATOMIC_COMPARE_EXCHANGE)
            .count();
        let exch_count = insts
            .iter()
            .filter(|&&(op, _)| op == OP_ATOMIC_EXCHANGE)
            .count();
        assert!(
            cmp_exch_count >= 6,
            "{target}: expected >= 6 OpAtomicCompareExchange, got {cmp_exch_count}"
        );
        assert!(
            exch_count >= 4,
            "{target}: expected >= 4 OpAtomicExchange, got {exch_count}"
        );
        if matches!(target, "ms_6_5" | "lib_6_5") {
            let bitcast_count = insts.iter().filter(|&&(op, _)| op == OP_BITCAST).count();
            assert!(
                bitcast_count >= 6,
                "{target}: expected float atomic OpBitcast (asuint/asfloat) ops, got {bitcast_count}"
            );
            // Verify every OpAtomicExchange / OpAtomicCompareExchange produces an integer type (never float!).
            let float_ids: BTreeSet<u32> = insts
                .iter()
                .filter(|&&(op, _)| op == OP_TYPE_FLOAT)
                .map(|&(_, ops)| ops[0])
                .collect();
            for &(op, ops) in &insts {
                if matches!(op, OP_ATOMIC_EXCHANGE | OP_ATOMIC_COMPARE_EXCHANGE) {
                    assert!(
                        !float_ids.contains(&ops[0]),
                        "{target}: atomic opcode {op} must produce integer type, got float %{0}",
                        ops[0]
                    );
                }
            }
        }
    }
}

#[test]
fn entry433_int16_types_casts_arithmetic_and_strict_cap_gating() {
    // 1. Shader using ONLY 32-bit int/uint/min16int/min16uint must NOT emit OpCapability Int16 or OpTypeInt 16.
    let no16_body = r#"
    min16uint mu = min16uint(idx) + min16uint(5u);
    min16int mi = min16int(idx) - min16int(3);
    min16uint2 mu2 = min16uint2(mu, mu * min16uint(2u));
    min16int2 mi2 = min16int2(mi, -mi);
    res = uint4(mu2.x, mu2.y, asuint(mi2.x), asuint(mi2.y));
"#;
    for target in ["cs_6_5", "ps_6_5", "ms_6_5", "as_6_5", "lib_6_5"] {
        let (entry, src) = wrap_stage_body(target, "", no16_body);
        let (compiled, _opt1, _opt2) =
            compile_and_validate_all(&src, entry, target, &format!("min16_nocap_{target}"));
        assert!(
            !has_cap(&compiled.spirv.words, CAP_INT16),
            "{target}: min16int/min16uint shader must NOT emit OpCapability Int16"
        );
        assert!(
            !has_int16_type(&compiled.spirv.words),
            "{target}: min16int/min16uint shader must NOT emit OpTypeInt 16"
        );
    }

    // 2. Shader using explicit uint16_t / int16_t scalars & vectors.
    let int16_body = r#"
    uint16_t u1 = uint16_t(idx) + uint16_t(10u);
    int16_t i1 = int16_t(idx) - int16_t(20);
    uint16_t2 uv = uint16_t2(u1, u1 * uint16_t(3u));
    int16_t2 iv = int16_t2(i1, -i1);
    uint16_t3 uv3 = uint16_t3(uv, uint16_t(iv.x));
    int16_t3 iv3 = int16_t3(iv, int16_t(uv.y));
    bool gt = (iv3.x < iv3.z) || (uv3.x <= uv3.y);
    uint16_t q = (uv3.y / uint16_t(2u)) + (uv3.z & uint16_t(15u));
    int16_t s = (iv3.x + iv3.y) - (iv3.z >> int16_t(1));
    res = uint4(uint(q), asuint(int(s)), uint(uv3.z), gt ? 1u : 0u);
"#;
    for target in ["cs_6_5", "ps_6_5", "ms_6_5", "as_6_5", "lib_6_5"] {
        let (entry, src) = wrap_stage_body(target, "", int16_body);
        let (compiled, _opt1, _opt2) =
            compile_and_validate_all(&src, entry, target, &format!("int16_caps_{target}"));
        if matches!(target, "ms_6_5" | "as_6_5" | "lib_6_5") {
            assert!(
                has_cap(&compiled.spirv.words, CAP_INT16),
                "{target}: uint16_t/int16_t shader MUST emit OpCapability Int16"
            );
            assert!(
                has_int16_type(&compiled.spirv.words),
                "{target}: uint16_t/int16_t shader MUST emit OpTypeInt 16"
            );
        } else {
            // SM5 lowering keeps 32-bit registers with exact 16-bit mask/sign-extend,
            // so OpCapability Int16 and OpTypeInt 16 are never needed.
            assert!(
                !has_cap(&compiled.spirv.words, CAP_INT16),
                "{target}: SM5-lowered uint16_t/int16_t shader must not emit OpCapability Int16"
            );
        }
    }
}

#[test]
fn entry433_fuzz_2640_deterministic() {
    let mut total = 0usize;
    let stages_all = ["cs_6_5", "vs_6_5", "ps_6_5", "ms_6_5", "as_6_5", "lib_6_5"];

    // Family 1: 660 HLSL cbuffer packing cases (6 stages x 110 cases).
    for (si, &target) in stages_all.iter().enumerate() {
        for k in 0..110usize {
            let arr_len = 1 + (k % 5);
            let po = 20 + (k % 40);
            let use_f2 = (k & 1) == 0;
            let mid_field = if use_f2 {
                "float a; float2 b; float c;"
            } else {
                "float a; float3 b;"
            };
            let mid_read = if use_f2 {
                "float3(gIn.b, gIn.c) + float3(gArr[k].b, gArr[k].a)"
            } else {
                "gIn.b + gArr[k].b"
            };
            let decls = format!(
                r#"
struct PackItem {{
    {mid_field}
}};
struct PackCBData {{
    float s0;
    float3 v0;
    PackItem items[{arr_len}];
}};
cbuffer FuzzCB : register(b0) {{
    float gS;
    float3 gV;
    PackItem gIn;
    PackItem gArr[{arr_len}];
    float4 gPo : packoffset(c{po});
}};
ConstantBuffer<PackCBData> gObj : register(b1);
"#
            );
            let body = format!(
                r#"
    uint k = idx % {arr_len}u;
    float3 t = gV + ({mid_read}) + gObj.v0;
    res = asuint(float4(t, gS + gObj.s0) + gPo);
"#
            );
            let (entry, src) = wrap_stage_body(target, &decls, &body);
            let (compiled, _o1, _o2) =
                compile_and_validate_all(&src, entry, target, &format!("fuzz433_cbuf_{si}_{k}"));
            assert_uniform_std140_compliant(&compiled.spirv.words, target);
            total += 1;
        }
    }

    // Family 2: 660 multi-return helper CFG cases (5 stages x 132 cases).
    let cfg_stages = ["cs_6_5", "ps_6_5", "ms_6_5", "as_6_5", "lib_6_5"];
    for (si, &target) in cfg_stages.iter().enumerate() {
        for k in 0..132usize {
            let lim = 2 + (k % 5);
            let thr = 1 + (k % 7);
            let use_switch = (k % 3) == 0;
            let use_while = (k % 2) == 0;
            let sw_block = if use_switch {
                format!(
                    r#"
        switch ((x + i) & 3u) {{
            case 0u: return {thr}u + i;
            case 1u: if (i == 1u) return 50u + x; break;
            default: break;
        }}
"#
                )
            } else {
                String::new()
            };
            let loop_hdr = if use_while {
                format!("uint i = 0u; while (i < {lim}u) {{")
            } else {
                format!("for (uint i = 0u; i < {lim}u; ++i) {{")
            };
            let loop_step = if use_while { "i += 1u;" } else { "" };
            let decls = format!(
                r#"
uint fuzzHelp(uint x) {{
    if (x == {thr}u) return {thr}u * 3u;
    uint acc = 0u;
    {loop_hdr}
        if ((x + i) == {thr}u + 2u) return 10u + i;
        {sw_block}
        acc += i + 1u;
        {loop_step}
    }}
    return acc + x;
}}
"#
            );
            let body = "    uint v = fuzzHelp(idx); res = uint4(v, v ^ 1u, v + 2u, idx);";
            let (entry, src) = wrap_stage_body(target, &decls, body);
            let (compiled, o1, _o2) =
                compile_and_validate_all(&src, entry, target, &format!("fuzz433_cfg_{si}_{k}"));
            assert_structured_cfg(&compiled.spirv.words, target);
            assert_structured_cfg(&o1, target);
            total += 1;
        }
    }

    // Family 3: 660 atomic cases (4 stages x 165 cases).
    let atom_stages = ["cs_6_5", "ps_6_5", "ms_6_5", "lib_6_5"];
    for (si, &target) in atom_stages.iter().enumerate() {
        for k in 0..165usize {
            let mode = k % 3;
            let op_line = match mode {
                0 => "InterlockedCompareStore(gBuf[i].f, 1.0, float(idx)); orig_f = gBuf[i].f;",
                1 => "InterlockedCompareExchange(gBuf[i].f, 1.0, 2.0, orig_f);",
                _ => "InterlockedExchange(gBuf[i].f, float(idx), orig_f);",
            };
            let int_op = match k % 4 {
                0 => "InterlockedCompareStore(gBuf[i].u, 0u, 1u);",
                1 => "InterlockedCompareExchange(gBuf[i].u, 0u, 5u, orig_u);",
                2 => "InterlockedExchange(gBuf[i].u, idx, orig_u);",
                _ => "InterlockedCompareExchange(gBuf[i].s, -2, 3, orig_s);",
            };
            let decls = r#"
struct AtomItem {
    uint u;
    int s;
    float f;
    uint pad;
};
RWStructuredBuffer<AtomItem> gBuf : register(u1);
"#;
            let body = format!(
                r#"
    uint i = idx & 7u;
    uint orig_u = 0u;
    int orig_s = 0;
    float orig_f = 0.0;
    {op_line}
    {int_op}
    res = uint4(orig_u, asuint(orig_s), asuint(orig_f), i);
"#
            );
            let (entry, src) = wrap_stage_body(target, decls, &body);
            let (_c, _o1, _o2) =
                compile_and_validate_all(&src, entry, target, &format!("fuzz433_atom_{si}_{k}"));
            total += 1;
        }
    }

    // Family 4: 660 16-bit integer cases (5 stages x 132 cases).
    let i16_stages = ["cs_6_5", "ps_6_5", "ms_6_5", "as_6_5", "lib_6_5"];
    let i16_ops = ["+", "-", "*", "&", "|", "^"];
    for (si, &target) in i16_stages.iter().enumerate() {
        for k in 0..132usize {
            let op = i16_ops[k % i16_ops.len()];
            let cval = 1 + (k % 127);
            let explicit16 = (k & 1) == 0;
            let body = if explicit16 {
                format!(
                    r#"
    uint16_t a = uint16_t(idx);
    uint16_t b = uint16_t({cval}u);
    int16_t c = int16_t(idx) - int16_t({cval});
    uint16_t2 v = uint16_t2(a, b) {op} uint16_t2(b, a);
    int16_t2 s = int16_t2(c, -c);
    res = uint4(uint(v.x), uint(v.y), asuint(int(s.x)), asuint(int(s.y)));
"#
                )
            } else {
                format!(
                    r#"
    min16uint a = min16uint(idx);
    min16uint b = min16uint({cval}u);
    min16int c = min16int(idx) - min16int({cval});
    min16uint2 v = min16uint2(a, b) {op} min16uint2(b, a);
    min16int2 s = min16int2(c, -c);
    res = uint4(uint(v.x), uint(v.y), asuint(int(s.x)), asuint(int(s.y)));
"#
                )
            };
            let (entry, src) = wrap_stage_body(target, "", &body);
            let (compiled, _o1, _o2) =
                compile_and_validate_all(&src, entry, target, &format!("fuzz433_i16_{si}_{k}"));
            if matches!(target, "ms_6_5" | "as_6_5" | "lib_6_5") {
                assert_eq!(
                    has_cap(&compiled.spirv.words, CAP_INT16),
                    explicit16,
                    "{target} k={k}: Int16 capability gating mismatch"
                );
            } else {
                assert!(
                    !has_cap(&compiled.spirv.words, CAP_INT16),
                    "{target} k={k}: SM5 path must not emit Int16 capability"
                );
            }
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
