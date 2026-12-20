//! Entry #419 integration tests:
//! 1. Resource-typed helper function parameters (including nested helper calls,
//!    parameter shadowing/swapping, and counter propagation) in `dx12u_spirv.rs`.
//! 2. Cross-backend `float4x4` and `NxM` matrix byte-offset layout and row indexing
//!    reconciliation between `lower.rs` and `dx12u_spirv.rs` (`cs_6_5`, `vs_6_5`,
//!    `ms_6_5`, `lib_6_5`), including an exact CPU SPIR-V evaluation test.
//! 3. `groupshared` user structs/arrays, `GroupMemoryBarrierWithGroupSync()`, and
//!    `Interlocked*` atomics on scalars, array elements, and struct fields in
//!    `ms_6_5` and `as_6_5`.
//! 4. `Buffer<T>` and `RWBuffer<T>` parity in `dx12u_spirv.rs` (`ms_6_5`, `as_6_5`,
//!    `lib_6_5`) with strict `SampledBuffer` / `ImageBuffer` capability gating.
//! 5. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`,
//!    and `lib_6_5`, validated pre-opt, post-opt, and double-opt with `validate_spirv`.

use std::collections::BTreeMap;

use al_shader::dxbc::DxbcBindingKind;
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_COPY_OBJECT: u16 = 83;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_U_DIV: u16 = 134;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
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
const OP_CONTROL_BARRIER: u16 = 224;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_RETURN: u16 = 253;

const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const SC_STORAGE_BUFFER: u32 = 12;
const SCOPE_WORKGROUP: u32 = 2;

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

fn has_cap(words: &[u32], cap: u32) -> bool {
    iter_spv(words)
        .iter()
        .any(|&(op, ops)| op == OP_CAPABILITY && ops == [cap])
}

fn has_op(words: &[u32], target: u16) -> bool {
    iter_spv(words).iter().any(|&(op, _)| op == target)
}

fn compile_and_check(
    source: &str,
    entry: &str,
    target: &str,
    label: &str,
) -> (CompiledHlslSpirv, Vec<u32>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) compile failed: {e}"));

    validate_spirv(&compiled.spirv.words).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) pre-opt validate_spirv failed: {e:?}")
    });

    let (opt1, _) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) opt1 failed: {e:?}"));
    validate_spirv(&opt1).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) post-opt validate_spirv failed: {e:?}")
    });

    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("{label} ({target}:{entry}) opt2 failed: {e:?}"));
    validate_spirv(&opt2).unwrap_or_else(|e| {
        panic!("{label} ({target}:{entry}) double-opt validate_spirv failed: {e:?}")
    });
    assert_eq!(opt1, opt2, "{label} ({target}:{entry}) opt not idempotent");
    (compiled, opt1)
}

// ============================================================================
// Minimal CPU SPIR-V evaluator for straight-line ByteAddressBuffer tests
// ============================================================================

#[derive(Clone, Debug)]
enum SpvType {
    Int,
    Float,
    Vec(u32, usize),
    Mat(u32, usize),
    Array(u32, usize),
    RuntimeArray,
    Struct(Vec<u32>),
    Ptr(u32),
}

#[derive(Clone, Debug)]
enum SpvVal {
    Scalar(u32),
    Composite(Vec<SpvVal>),
    Ptr { root: u32, path: Vec<usize> },
}

impl SpvVal {
    fn as_u32(&self) -> u32 {
        match self {
            SpvVal::Scalar(v) => *v,
            other => panic!("expected scalar, got {other:?}"),
        }
    }

    fn get_path(&self, path: &[usize]) -> &SpvVal {
        let mut cur = self;
        for &idx in path {
            match cur {
                SpvVal::Composite(items) => cur = &items[idx],
                other => panic!("expected composite at index {idx}, got {other:?}"),
            }
        }
        cur
    }

    fn set_path(&mut self, path: &[usize], val: SpvVal) {
        if path.is_empty() {
            *self = val;
            return;
        }
        match self {
            SpvVal::Composite(items) => items[path[0]].set_path(&path[1..], val),
            other => panic!("expected composite for set_path {path:?}, got {other:?}"),
        }
    }
}

fn zero_for_type(ty_id: u32, types: &BTreeMap<u32, SpvType>) -> SpvVal {
    match types.get(&ty_id) {
        Some(SpvType::Int | SpvType::Float) => SpvVal::Scalar(0),
        Some(SpvType::Vec(elem, n)) => SpvVal::Composite(vec![zero_for_type(*elem, types); *n]),
        Some(SpvType::Mat(col, n)) => SpvVal::Composite(vec![zero_for_type(*col, types); *n]),
        Some(SpvType::Array(elem, n)) => SpvVal::Composite(vec![zero_for_type(*elem, types); *n]),
        Some(SpvType::Struct(fields)) => {
            SpvVal::Composite(fields.iter().map(|f| zero_for_type(*f, types)).collect())
        }
        _ => SpvVal::Scalar(0),
    }
}

fn eval_bab_module(
    words: &[u32],
    in_words: &[u32],
    out_word_len: usize,
    in_binding: u32,
    out_binding: u32,
) -> Vec<u32> {
    let insts = iter_spv(words);
    let mut types: BTreeMap<u32, SpvType> = BTreeMap::new();
    let mut bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut sets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vals: BTreeMap<u32, SpvVal> = BTreeMap::new();
    let mut mem: BTreeMap<u32, SpvVal> = BTreeMap::new();
    let mut ssbo_in_id = None;
    let mut ssbo_out_id = None;

    for &(op, ops) in &insts {
        if op == OP_DECORATE && ops.len() >= 3 {
            if ops[1] == DEC_BINDING {
                bindings.insert(ops[0], ops[2]);
            } else if ops[1] == DEC_DESCRIPTOR_SET {
                sets.insert(ops[0], ops[2]);
            }
        }
    }

    for &(op, ops) in &insts {
        match op {
            OP_TYPE_INT => {
                types.insert(ops[0], SpvType::Int);
            }
            OP_TYPE_FLOAT => {
                types.insert(ops[0], SpvType::Float);
            }
            OP_TYPE_VECTOR => {
                types.insert(ops[0], SpvType::Vec(ops[1], ops[2] as usize));
            }
            OP_TYPE_MATRIX => {
                types.insert(ops[0], SpvType::Mat(ops[1], ops[2] as usize));
            }
            OP_TYPE_ARRAY => {
                let len = vals[&ops[2]].as_u32() as usize;
                types.insert(ops[0], SpvType::Array(ops[1], len));
            }
            OP_TYPE_RUNTIME_ARRAY => {
                types.insert(ops[0], SpvType::RuntimeArray);
            }
            OP_TYPE_STRUCT => {
                types.insert(ops[0], SpvType::Struct(ops[1..].to_vec()));
            }
            OP_TYPE_POINTER => {
                types.insert(ops[0], SpvType::Ptr(ops[2]));
            }
            OP_CONSTANT => {
                vals.insert(ops[1], SpvVal::Scalar(ops[2]));
            }
            OP_CONSTANT_COMPOSITE => {
                let comps = ops[2..].iter().map(|id| vals[id].clone()).collect();
                vals.insert(ops[1], SpvVal::Composite(comps));
            }
            OP_VARIABLE => {
                let vid = ops[1];
                if ops[2] == SC_STORAGE_BUFFER {
                    let set = sets.get(&vid).copied().unwrap_or(0);
                    let bind = bindings.get(&vid).copied().unwrap_or(u32::MAX);
                    if set == 0 && bind == in_binding {
                        ssbo_in_id = Some(vid);
                        let arr = SpvVal::Composite(
                            in_words.iter().copied().map(SpvVal::Scalar).collect(),
                        );
                        mem.insert(vid, SpvVal::Composite(vec![arr]));
                    } else if set == 0 && bind == out_binding {
                        ssbo_out_id = Some(vid);
                        let arr = SpvVal::Composite(vec![SpvVal::Scalar(0); out_word_len]);
                        mem.insert(vid, SpvVal::Composite(vec![arr]));
                    } else {
                        mem.insert(vid, SpvVal::Scalar(0));
                    }
                } else {
                    let SpvType::Ptr(inner_ty) = types[&ops[0]] else {
                        continue;
                    };
                    mem.insert(vid, zero_for_type(inner_ty, &types));
                }
                vals.insert(
                    vid,
                    SpvVal::Ptr {
                        root: vid,
                        path: Vec::new(),
                    },
                );
            }
            _ => {}
        }
    }

    let mut in_fn = false;
    for &(op, ops) in &insts {
        if op == OP_FUNCTION {
            in_fn = true;
            continue;
        }
        if !in_fn {
            continue;
        }
        match op {
            OP_FUNCTION_END | OP_RETURN => break,
            OP_LABEL | OP_BRANCH | OP_SET_MESH_OUTPUTS_EXT => continue,
            OP_VARIABLE => {
                let ptr_ty = &types[&ops[0]];
                let SpvType::Ptr(inner_ty) = ptr_ty else {
                    panic!("expected pointer type for variable");
                };
                mem.insert(ops[1], zero_for_type(*inner_ty, &types));
                vals.insert(
                    ops[1],
                    SpvVal::Ptr {
                        root: ops[1],
                        path: Vec::new(),
                    },
                );
            }
            OP_ACCESS_CHAIN => {
                let SpvVal::Ptr { root, mut path } = vals[&ops[2]].clone() else {
                    panic!("access chain base not pointer");
                };
                for idx_id in &ops[3..] {
                    path.push(vals[idx_id].as_u32() as usize);
                }
                vals.insert(ops[1], SpvVal::Ptr { root, path });
            }
            OP_LOAD => {
                let SpvVal::Ptr { root, path } = &vals[&ops[2]] else {
                    panic!("load base not pointer");
                };
                let loaded = mem[root].get_path(path).clone();
                vals.insert(ops[1], loaded);
            }
            OP_STORE => {
                let SpvVal::Ptr { root, path } = vals[&ops[0]].clone() else {
                    panic!("store base not pointer");
                };
                let v = vals[&ops[1]].clone();
                mem.get_mut(&root).unwrap().set_path(&path, v);
            }
            OP_VECTOR_SHUFFLE => {
                let SpvVal::Composite(v1) = vals[&ops[2]].clone() else {
                    panic!("shuffle v1 not composite");
                };
                let SpvVal::Composite(v2) = vals[&ops[3]].clone() else {
                    panic!("shuffle v2 not composite");
                };
                let n1 = v1.len();
                let mut out = Vec::with_capacity(ops.len() - 4);
                for &idx in &ops[4..] {
                    let i = idx as usize;
                    out.push(if i < n1 {
                        v1[i].clone()
                    } else {
                        v2[i - n1].clone()
                    });
                }
                vals.insert(ops[1], SpvVal::Composite(out));
            }
            OP_COPY_OBJECT => {
                vals.insert(ops[1], vals[&ops[2]].clone());
            }
            OP_COMPOSITE_CONSTRUCT => {
                let comps = ops[2..].iter().map(|id| vals[id].clone()).collect();
                vals.insert(ops[1], SpvVal::Composite(comps));
            }
            OP_COMPOSITE_EXTRACT => {
                let mut cur = vals[&ops[2]].clone();
                for &idx in &ops[3..] {
                    match cur {
                        SpvVal::Composite(items) => cur = items[idx as usize].clone(),
                        other => panic!("extract non-composite: {other:?}"),
                    }
                }
                vals.insert(ops[1], cur);
            }
            OP_COMPOSITE_INSERT => {
                let elem = vals[&ops[2]].clone();
                let mut base = vals[&ops[3]].clone();
                let path: Vec<usize> = ops[4..].iter().map(|&i| i as usize).collect();
                base.set_path(&path, elem);
                vals.insert(ops[1], base);
            }
            OP_BITCAST => {
                vals.insert(ops[1], vals[&ops[2]].clone());
            }
            OP_I_ADD => {
                fn eval_iadd(a: &SpvVal, b: &SpvVal) -> SpvVal {
                    match (a, b) {
                        (SpvVal::Scalar(x), SpvVal::Scalar(y)) => {
                            SpvVal::Scalar(x.wrapping_add(*y))
                        }
                        (SpvVal::Composite(xs), SpvVal::Composite(ys)) => SpvVal::Composite(
                            xs.iter()
                                .zip(ys.iter())
                                .map(|(x, y)| eval_iadd(x, y))
                                .collect(),
                        ),
                        other => panic!("mismatched OpIAdd operands: {other:?}"),
                    }
                }
                let res = eval_iadd(&vals[&ops[2]], &vals[&ops[3]]);
                vals.insert(ops[1], res);
            }
            OP_F_ADD => {
                fn eval_fadd(a: &SpvVal, b: &SpvVal) -> SpvVal {
                    match (a, b) {
                        (SpvVal::Scalar(x), SpvVal::Scalar(y)) => {
                            SpvVal::Scalar((f32::from_bits(*x) + f32::from_bits(*y)).to_bits())
                        }
                        (SpvVal::Composite(xs), SpvVal::Composite(ys)) => SpvVal::Composite(
                            xs.iter()
                                .zip(ys.iter())
                                .map(|(x, y)| eval_fadd(x, y))
                                .collect(),
                        ),
                        other => panic!("mismatched OpFAdd operands: {other:?}"),
                    }
                }
                let res = eval_fadd(&vals[&ops[2]], &vals[&ops[3]]);
                vals.insert(ops[1], res);
            }
            OP_U_DIV => {
                let a = vals[&ops[2]].as_u32();
                let b = vals[&ops[3]].as_u32();
                vals.insert(ops[1], SpvVal::Scalar(a / b));
            }
            OP_SHIFT_RIGHT_LOGICAL => {
                let a = vals[&ops[2]].as_u32();
                let b = vals[&ops[3]].as_u32();
                vals.insert(ops[1], SpvVal::Scalar(a.wrapping_shr(b)));
            }
            OP_SHIFT_LEFT_LOGICAL => {
                let a = vals[&ops[2]].as_u32();
                let b = vals[&ops[3]].as_u32();
                vals.insert(ops[1], SpvVal::Scalar(a.wrapping_shl(b)));
            }
            other => {
                panic!("unexpected opcode in straight-line BAB test evaluator: {other} ({ops:?})")
            }
        }
    }

    assert!(
        ssbo_in_id.is_some(),
        "missing input ByteAddressBuffer binding {in_binding}"
    );
    let out_id = ssbo_out_id.expect("missing output RWByteAddressBuffer binding");
    let SpvVal::Composite(top) = &mem[&out_id] else {
        panic!("output SSBO not composite");
    };
    let SpvVal::Composite(words_out) = &top[0] else {
        panic!("output SSBO field 0 not array");
    };
    words_out.iter().map(SpvVal::as_u32).collect()
}

// ============================================================================
// 1. Resource-typed helper function parameters across DX12U & SM6
// ============================================================================

#[test]
fn entry419_dx12u_resource_helper_params_all_types_and_nested() {
    let mesh_src = r#"
        struct Item {
            float4 pos;
            uint tag;
        };
        struct OutV {
            float4 pos : SV_Position;
            float4 col : COLOR0;
        };

        ByteAddressBuffer g_raw_in : register(t0);
        StructuredBuffer<Item> g_sb_in : register(t1);
        Texture2D<float4> g_tex : register(t2);
        Buffer<float4> g_tbuf : register(t3);
        SamplerState g_samp : register(s0);

        RWByteAddressBuffer g_raw_out : register(u0);
        RWStructuredBuffer<Item> g_sb_out : register(u1);
        RWTexture2D<float4> g_rwtex : register(u2);
        RWBuffer<uint4> g_rwbuf : register(u3);
        AppendStructuredBuffer<Item> g_append : register(u4);
        ConsumeStructuredBuffer<Item> g_consume : register(u5);

        uint BumpNested(RWStructuredBuffer<Item> dst, uint idx, float4 c) {
            uint cidx = dst.IncrementCounter();
            Item it;
            it.pos = c;
            it.tag = cidx + idx;
            dst[idx] = it;
            return cidx;
        }

        // Deliberately shadow outer parameter name and swap two buffers.
        void WriteRawLeaf(RWByteAddressBuffer buf, ByteAddressBuffer src, uint off, uint add) {
            uint v = src.Load(off);
            buf.Store(off, v + add);
        }

        void WriteRawOuter(
            RWByteAddressBuffer dst,
            ByteAddressBuffer src,
            StructuredBuffer<Item> sb,
            RWStructuredBuffer<Item> dst_sb,
            Texture2D<float4> tex,
            RWTexture2D<float4> rwtex,
            Buffer<float4> tbuf,
            RWBuffer<uint4> rwbuf,
            SamplerState samp,
            AppendStructuredBuffer<Item> app,
            ConsumeStructuredBuffer<Item> con,
            uint tid
        ) {
            WriteRawLeaf(dst, src, tid * 4u, 7u);
            Item si = sb.Load(tid);
            float4 tc = tex.SampleLevel(samp, float2(0.25, 0.75), 0.0);
            float4 tb = tbuf.Load(int(tid));
            uint cnt = BumpNested(dst_sb, tid, si.pos + tc + tb);
            rwtex[uint2(tid, 0u)] = tc + tb;
            rwbuf[tid] = uint4(cnt, tid, 1u, 2u);
            Item ci = con.Consume();
            app.Append(ci);
        }

        [numthreads(3, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(uint tid : SV_GroupIndex, out vertices OutV verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            WriteRawOuter(
                g_raw_out, g_raw_in, g_sb_in, g_sb_out,
                g_tex, g_rwtex, g_tbuf, g_rwbuf, g_samp,
                g_append, g_consume, tid
            );
            OutV v;
            v.pos = float4(0.0, 0.0, 0.0, 1.0);
            v.col = float4(float(tid), 0.0, 0.0, 1.0);
            verts[tid] = v;
            if (tid == 0u) {
                tris[0] = uint3(0u, 1u, 2u);
            }
        }
    "#;

    let (compiled_ms, _) = compile_and_check(mesh_src, "MSMain", "ms_6_5", "e419_res_params_ms");
    // Verify transitive UavCounter binding was created for g_sb_out (register u1)
    // because BumpNested called dst.IncrementCounter() via helper param!
    assert!(
        compiled_ms
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::UavCounter && b.register == 1),
        "expected transitive UavCounter binding for g_sb_out (u1), got {:?}",
        compiled_ms.bindings
    );
    assert!(has_cap(&compiled_ms.spirv.words, CAP_SAMPLED_BUFFER));
    assert!(has_cap(&compiled_ms.spirv.words, CAP_IMAGE_BUFFER));

    // Also test amplification shader (`as_6_5`) and DXR `lib_6_5` with TraceRay in a helper.
    let as_src = r#"
        struct Payload { uint v; };
        groupshared Payload g_payload;
        RWByteAddressBuffer g_out : register(u0);
        void StoreVal(RWByteAddressBuffer dst, uint val) { dst.Store(0u, val); }
        [numthreads(1, 1, 1)]
        void ASMain(uint tid : SV_GroupIndex) {
            StoreVal(g_out, tid + 3u);
            g_payload.v = tid + 1u;
            DispatchMesh(1, 1, 1, g_payload);
        }
    "#;
    compile_and_check(as_src, "ASMain", "as_6_5", "e419_res_params_as");

    let dxr_src = r#"
        struct RayPayload { float4 color; };
        RaytracingAccelerationStructure g_tlas : register(t0);
        RWByteAddressBuffer g_out : register(u0);
        ByteAddressBuffer g_in : register(t1);

        void TraceAndWrite(
            RaytracingAccelerationStructure accel,
            ByteAddressBuffer src,
            RWByteAddressBuffer dst,
            uint off
        ) {
            RayDesc ray;
            ray.Origin = float3(0.0, 0.0, 0.0);
            ray.Direction = float3(0.0, 0.0, 1.0);
            ray.TMin = 0.01;
            ray.TMax = 100.0;
            RayPayload p;
            p.color = float4(0.0, 0.0, 0.0, 1.0);
            TraceRay(accel, 0u, 0xFFu, 0u, 0u, 0u, ray, p);
            uint x = src.Load(off);
            dst.Store(off, x + uint(p.color.x));
        }

        [shader("raygeneration")]
        void RayGen() {
            uint3 idx = DispatchRaysIndex();
            TraceAndWrite(g_tlas, g_in, g_out, idx.x * 4u);
        }
    "#;
    compile_and_check(dxr_src, "RayGen", "lib_6_5", "e419_res_params_dxr");

    // Verify CS/PS parity with the same helper signature style.
    let cs_src = r#"
        ByteAddressBuffer g_in : register(t0);
        RWByteAddressBuffer g_out : register(u0);
        void Leaf(ByteAddressBuffer src, RWByteAddressBuffer dst, uint off) {
            dst.Store(off, src.Load(off) + 1u);
        }
        void Wrap(RWByteAddressBuffer dst, ByteAddressBuffer src, uint off) {
            Leaf(src, dst, off);
        }
        [numthreads(1, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            Wrap(g_out, g_in, tid.x * 4u);
        }
    "#;
    compile_and_check(cs_src, "CSMain", "cs_6_5", "e419_res_params_cs");
}

// ============================================================================
// 2. float4x4 and NxM matrix byte-offset layout & row indexing parity
// ============================================================================

#[test]
fn entry419_bab_matrix_layout_and_row_index_cross_backend_exact() {
    // Match Entry #415's exact bug scenario:
    // struct with float4x4 loaded from ByteAddressBuffer, modifying p.xform[row] + delta.
    let src_col_major = r#"
        struct MatBox {
            float4x4 xform;
        };
        ByteAddressBuffer g_in : register(t0);
        RWByteAddressBuffer g_out : register(u0);

        void RunBody() {
            MatBox p = g_in.Load<MatBox>(0u);
            // Distinct row deltas: row 0 gets +0.25, row 1 gets +1.0, row 2 gets +2.0, row 3 gets +4.0.
            p.xform[0] = p.xform[0] + float4(0.25, 0.25, 0.25, 0.25);
            p.xform[1] = p.xform[1] + float4(1.0, 1.0, 1.0, 1.0);
            p.xform[2] = p.xform[2] + float4(2.0, 2.0, 2.0, 2.0);
            p.xform[3] = p.xform[3] + float4(4.0, 4.0, 4.0, 4.0);
            g_out.Store<MatBox>(0u, p);
        }

        [numthreads(1, 1, 1)]
        void CSMain() { RunBody(); }

        float4 VSMain() : SV_Position { RunBody(); return float4(0.0, 0.0, 0.0, 1.0); }

        struct OutV { float4 pos : SV_Position; };
        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(out vertices OutV verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            RunBody();
            OutV v; v.pos = float4(0.0, 0.0, 0.0, 1.0);
            verts[0] = v; verts[1] = v; verts[2] = v;
            tris[0] = uint3(0u, 1u, 2u);
        }

        [shader("raygeneration")]
        void RayGen() { RunBody(); }
    "#;

    let src_row_major = r#"
        struct MatBox {
            row_major float4x4 xform;
        };
        ByteAddressBuffer g_in : register(t0);
        RWByteAddressBuffer g_out : register(u0);

        void RunBody() {
            MatBox p = g_in.Load<MatBox>(0u);
            p.xform[0] = p.xform[0] + float4(0.25, 0.25, 0.25, 0.25);
            p.xform[1] = p.xform[1] + float4(1.0, 1.0, 1.0, 1.0);
            p.xform[2] = p.xform[2] + float4(2.0, 2.0, 2.0, 2.0);
            p.xform[3] = p.xform[3] + float4(4.0, 4.0, 4.0, 4.0);
            g_out.Store<MatBox>(0u, p);
        }

        [numthreads(1, 1, 1)]
        void CSMain() { RunBody(); }

        float4 VSMain() : SV_Position { RunBody(); return float4(0.0, 0.0, 0.0, 1.0); }

        struct OutV { float4 pos : SV_Position; };
        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(out vertices OutV verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            RunBody();
            OutV v; v.pos = float4(0.0, 0.0, 0.0, 1.0);
            verts[0] = v; verts[1] = v; verts[2] = v;
            tris[0] = uint3(0u, 1u, 2u);
        }

        [shader("raygeneration")]
        void RayGen() { RunBody(); }
    "#;

    let in_f32: Vec<f32> = (0..16).map(|i| (i * 10) as f32).collect();
    let in_words: Vec<u32> = in_f32.iter().map(|v| v.to_bits()).collect();

    // Expected HLSL default (column-major):
    // word idx = col * 4 + row, so delta depends on `row = idx % 4`.
    let deltas = [0.25f32, 1.0, 2.0, 4.0];
    let exp_col: Vec<u32> = (0..16)
        .map(|i| (in_f32[i] + deltas[i % 4]).to_bits())
        .collect();
    // Expected `row_major`:
    // word idx = row * 4 + col, so delta depends on `row = idx / 4`.
    let exp_row: Vec<u32> = (0..16)
        .map(|i| (in_f32[i] + deltas[i / 4]).to_bits())
        .collect();

    for (entry, target) in [
        ("CSMain", "cs_6_5"),
        ("VSMain", "vs_6_5"),
        ("MSMain", "ms_6_5"),
        ("RayGen", "lib_6_5"),
    ] {
        let (cm, _) = compile_and_check(src_col_major, entry, target, "e419_mat_col_major");
        let (rm, _) = compile_and_check(src_row_major, entry, target, "e419_mat_row_major");

        let in_b_cm = cm
            .bindings
            .iter()
            .find(|b| b.register == 0 && b.kind == DxbcBindingKind::StructuredSrv)
            .unwrap()
            .spirv_binding;
        let out_b_cm = cm
            .bindings
            .iter()
            .find(|b| b.register == 0 && b.kind == DxbcBindingKind::StructuredUav)
            .unwrap()
            .spirv_binding;
        let in_b_rm = rm
            .bindings
            .iter()
            .find(|b| b.register == 0 && b.kind == DxbcBindingKind::StructuredSrv)
            .unwrap()
            .spirv_binding;
        let out_b_rm = rm
            .bindings
            .iter()
            .find(|b| b.register == 0 && b.kind == DxbcBindingKind::StructuredUav)
            .unwrap()
            .spirv_binding;

        let got_cm = eval_bab_module(&cm.spirv.words, &in_words, 16, in_b_cm, out_b_cm);
        assert_eq!(
            got_cm, exp_col,
            "{target}:{entry} column-major float4x4 row-index mismatch"
        );

        let got_rm = eval_bab_module(&rm.spirv.words, &in_words, 16, in_b_rm, out_b_rm);
        assert_eq!(
            got_rm, exp_row,
            "{target}:{entry} row_major float4x4 row-index mismatch"
        );
    }

    // Verify exact element extraction on non-square matrices (float3x4 and float4x3)
    // plus matrix constructor ordering in ms_6_5 / cs_6_5 / vs_6_5 / lib_6_5.
    let nonsq_src = r#"
        ByteAddressBuffer g_in : register(t0);
        RWByteAddressBuffer g_out : register(u0);

        void RunBody() {
            float3x4 m34 = g_in.Load<float3x4>(0u);
            // m34[r][c]: in column-major, offset = (c * 3 + r) * 4 bytes.
            g_out.Store(0u, asuint(m34[1][0]));  // word 1 = 10.0
            g_out.Store(4u, asuint(m34[0][1]));  // word 3 = 30.0
            g_out.Store(8u, asuint(m34[2][3]));  // word 11 = 110.0
            float4 r1 = m34[1];
            g_out.Store(12u, asuint(r1.w));      // m34[1][3] = word 10 = 100.0

            row_major float3x4 mr34 = g_in.Load<row_major float3x4>(0u);
            // In row-major, offset = (r * 4 + c) * 4 bytes.
            g_out.Store(16u, asuint(mr34[1][0])); // word 4 = 40.0
            g_out.Store(20u, asuint(mr34[0][1])); // word 1 = 10.0
            g_out.Store(24u, asuint(mr34[2][3])); // word 11 = 110.0
            float4 rr1 = mr34[1];
            g_out.Store(28u, asuint(rr1.w));      // mr34[1][3] = word 7 = 70.0
        }

        [numthreads(1, 1, 1)]
        void CSMain() { RunBody(); }

        float4 VSMain() : SV_Position { RunBody(); return float4(0.0, 0.0, 0.0, 1.0); }

        struct OutV { float4 pos : SV_Position; };
        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(out vertices OutV verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            RunBody();
            OutV v; v.pos = float4(0.0, 0.0, 0.0, 1.0);
            verts[0] = v; verts[1] = v; verts[2] = v;
            tris[0] = uint3(0u, 1u, 2u);
        }

        [shader("raygeneration")]
        void RayGen() { RunBody(); }
    "#;

    let exp_nonsq: Vec<u32> = [10.0f32, 30.0, 110.0, 100.0, 40.0, 10.0, 110.0, 70.0]
        .iter()
        .map(|v| v.to_bits())
        .collect();

    for (entry, target) in [
        ("CSMain", "cs_6_5"),
        ("VSMain", "vs_6_5"),
        ("MSMain", "ms_6_5"),
        ("RayGen", "lib_6_5"),
    ] {
        let (c, _) = compile_and_check(nonsq_src, entry, target, "e419_nonsq_mat");
        let in_b = c
            .bindings
            .iter()
            .find(|b| b.register == 0 && b.kind == DxbcBindingKind::StructuredSrv)
            .unwrap()
            .spirv_binding;
        let out_b = c
            .bindings
            .iter()
            .find(|b| b.register == 0 && b.kind == DxbcBindingKind::StructuredUav)
            .unwrap()
            .spirv_binding;
        let got = eval_bab_module(&c.spirv.words, &in_words[..12], 8, in_b, out_b);
        assert_eq!(
            got, exp_nonsq,
            "{target}:{entry} float3x4 element extraction mismatch"
        );
    }

    // Check all remaining NxM shapes compile cleanly across both backends.
    let shapes = [
        "float2x2", "float2x3", "float3x2", "float2x4", "float4x2", "float3x3", "float3x4",
        "float4x3", "float4x4",
    ];
    for shape in shapes {
        let s = format!(
            r#"
            struct P {{ {shape} m; row_major {shape} rm; }};
            ByteAddressBuffer g_in : register(t0);
            RWByteAddressBuffer g_out : register(u0);
            [numthreads(1, 1, 1)]
            void CSMain() {{
                P p = g_in.Load<P>(0u);
                g_out.Store<P>(0u, p);
            }}
            struct OutV {{ float4 pos : SV_Position; }};
            [numthreads(1, 1, 1)]
            [outputtopology("triangle")]
            void MSMain(out vertices OutV verts[3], out indices uint3 tris[1]) {{
                SetMeshOutputCounts(3, 1);
                P p = g_in.Load<P>(0u);
                g_out.Store<P>(0u, p);
                OutV v; v.pos = float4(0.0, 0.0, 0.0, 1.0);
                verts[0] = v; verts[1] = v; verts[2] = v;
                tris[0] = uint3(0u, 1u, 2u);
            }}
            "#
        );
        compile_and_check(&s, "CSMain", "cs_6_5", "e419_shape_cs");
        compile_and_check(&s, "MSMain", "ms_6_5", "e419_shape_ms");
    }

    // Verify matrix constructor element order in dx12u_spirv.rs (row-major HLSL ctor order).
    let ctor_src = r#"
        ByteAddressBuffer g_in : register(t0);
        RWByteAddressBuffer g_out : register(u0);
        struct OutV { float4 pos : SV_Position; };
        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(out vertices OutV verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            float dummy = asfloat(g_in.Load(0u));
            float4x4 m = float4x4(
                float4(1.0 + dummy, 2.0, 3.0, 4.0),
                float4(5.0, 6.0, 7.0, 8.0),
                float4(9.0, 10.0, 11.0, 12.0),
                float4(13.0, 14.0, 15.0, 16.0)
            );
            m[1].z = 99.0;
            g_out.Store(0u, asuint(m[0][1])); // 2.0
            g_out.Store(4u, asuint(m[1][0])); // 5.0
            g_out.Store(8u, asuint(m[1][2])); // 99.0
            g_out.Store(12u, asuint(m[3][3])); // 16.0
            OutV v; v.pos = float4(0.0, 0.0, 0.0, 1.0);
            verts[0] = v; verts[1] = v; verts[2] = v;
            tris[0] = uint3(0u, 1u, 2u);
        }
    "#;
    let (ctor_c, _) = compile_and_check(ctor_src, "MSMain", "ms_6_5", "e419_mat_ctor_ms");
    let in_b = ctor_c
        .bindings
        .iter()
        .find(|b| b.register == 0 && b.kind == DxbcBindingKind::StructuredSrv)
        .unwrap()
        .spirv_binding;
    let out_b = ctor_c
        .bindings
        .iter()
        .find(|b| b.register == 0 && b.kind == DxbcBindingKind::StructuredUav)
        .unwrap()
        .spirv_binding;
    let got_ctor = eval_bab_module(&ctor_c.spirv.words, &[0u32], 4, in_b, out_b);
    let exp_ctor: Vec<u32> = [2.0f32, 5.0, 99.0, 16.0]
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(
        got_ctor, exp_ctor,
        "ms_6_5 float4x4 constructor / row swizzle write mismatch"
    );
}

// ============================================================================
// 3. groupshared structs/arrays + barriers + Interlocked* atomics in ms_6_5/as_6_5
// ============================================================================

#[test]
fn entry419_groupshared_structs_arrays_barriers_and_atomics_ms_as() {
    let ms_src = r#"
        struct InnerStats {
            uint sum;
            uint bits;
            int smin;
            int smax;
        };
        struct Bucket {
            InnerStats stats;
            uint arr[4];
            float weight;
        };

        groupshared uint g_scalar;
        groupshared int g_signed;
        groupshared uint g_uarr[8];
        groupshared Bucket g_buckets[4];

        RWByteAddressBuffer g_out : register(u0);
        struct OutV {
            float4 pos : SV_Position;
            uint val : TEXCOORD0;
        };

        [numthreads(4, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(uint tid : SV_GroupIndex, out vertices OutV verts[4], out indices uint3 tris[2]) {
            SetMeshOutputCounts(4, 2);
            if (tid == 0u) {
                g_scalar = 0u;
                g_signed = 0;
            }
            g_uarr[tid] = tid;
            g_buckets[tid].stats.sum = 0u;
            g_buckets[tid].stats.bits = 0xFFu;
            g_buckets[tid].stats.smin = 100;
            g_buckets[tid].stats.smax = -100;
            g_buckets[tid].arr[tid] = 1u;
            g_buckets[tid].weight = float(tid) * 0.5;
            GroupMemoryBarrierWithGroupSync();

            uint prev_u = 0u;
            int prev_i = 0;
            InterlockedAdd(g_scalar, 1u, prev_u);
            InterlockedAdd(g_buckets[0].stats.sum, tid + 1u, prev_u);
            InterlockedMin(g_buckets[0].stats.smin, int(tid) - 2, prev_i);
            InterlockedMax(g_buckets[0].stats.smax, int(tid) + 3, prev_i);
            InterlockedAnd(g_buckets[0].stats.bits, ~(1u << tid), prev_u);
            InterlockedOr(g_buckets[1].stats.bits, 1u << tid, prev_u);
            InterlockedXor(g_uarr[0], tid ^ 5u, prev_u);
            InterlockedExchange(g_buckets[0].arr[0], tid + 10u, prev_u);
            InterlockedCompareExchange(g_signed, 0, int(tid) + 1, prev_i);
            InterlockedCompareStore(g_buckets[2].arr[1], 0u, 99u);
            GroupMemoryBarrierWithGroupSync();

            if (tid == 0u) {
                g_out.Store(0u, g_scalar);
                g_out.Store(4u, g_buckets[0].stats.sum);
                g_out.Store(8u, uint(g_buckets[0].stats.smin));
                g_out.Store(12u, uint(g_buckets[0].stats.smax));
                g_out.Store(16u, g_buckets[0].stats.bits);
                g_out.Store(20u, g_buckets[1].stats.bits);
                g_out.Store(24u, g_uarr[0]);
                g_out.Store(28u, g_buckets[0].arr[0]);
                g_out.Store(32u, uint(g_signed));
                g_out.Store(36u, g_buckets[2].arr[1]);
                g_out.Store(40u, asuint(g_buckets[1].weight));
            }
            OutV v;
            v.pos = float4(0.0, 0.0, 0.0, 1.0);
            v.val = g_buckets[0].stats.sum + prev_u;
            verts[tid] = v;
            if (tid < 2u) {
                tris[tid] = uint3(0u, tid + 1u, tid + 2u);
            }
        }
    "#;

    let (ms, _) = compile_and_check(ms_src, "MSMain", "ms_6_5", "e419_groupshared_ms");
    assert!(has_op(&ms.spirv.words, OP_CONTROL_BARRIER));
    for opc in [
        OP_ATOMIC_I_ADD,
        OP_ATOMIC_S_MIN,
        OP_ATOMIC_S_MAX,
        OP_ATOMIC_AND,
        OP_ATOMIC_OR,
        OP_ATOMIC_XOR,
        OP_ATOMIC_EXCHANGE,
        OP_ATOMIC_COMPARE_EXCHANGE,
    ] {
        assert!(has_op(&ms.spirv.words, opc), "missing atomic opcode {opc}");
    }

    // Also test Workgroup scope for groupshared atomics and separate payload in as_6_5.
    let as_src = r#"
        struct Payload { uint count; };
        struct Accum { uint total; uint lo; uint hi; uint mask; };
        groupshared Payload g_payload;
        groupshared Accum g_acc[2];

        [numthreads(4, 1, 1)]
        void ASMain(uint tid : SV_GroupIndex) {
            if (tid == 0u) {
                g_acc[0].total = 0u;
                g_acc[0].lo = 999u;
                g_acc[0].hi = 0u;
                g_acc[0].mask = 0u;
            }
            GroupMemoryBarrierWithGroupSync();
            uint prev = 0u;
            InterlockedAdd(g_acc[0].total, tid + 1u, prev);
            InterlockedMin(g_acc[0].lo, tid + 5u, prev);
            InterlockedMax(g_acc[0].hi, tid + 10u, prev);
            InterlockedOr(g_acc[0].mask, 1u << tid, prev);
            GroupMemoryBarrierWithGroupSync();
            if (tid == 0u) {
                g_payload.count = g_acc[0].total + g_acc[0].lo + g_acc[0].hi + g_acc[0].mask;
            }
            DispatchMesh(1, 1, 1, g_payload);
        }
    "#;
    let (as_c, _) = compile_and_check(as_src, "ASMain", "as_6_5", "e419_groupshared_as");
    assert!(has_op(&as_c.spirv.words, OP_CONTROL_BARRIER));
    assert!(has_op(&as_c.spirv.words, OP_ATOMIC_I_ADD));
    assert!(has_op(&as_c.spirv.words, OP_ATOMIC_U_MIN));
    assert!(has_op(&as_c.spirv.words, OP_ATOMIC_U_MAX));
    assert!(has_op(&as_c.spirv.words, OP_ATOMIC_OR));

    // Confirm atomic scope operand is SCOPE_WORKGROUP (2).
    let consts: BTreeMap<u32, u32> = iter_spv(&as_c.spirv.words)
        .into_iter()
        .filter(|&(op, ops)| op == OP_CONSTANT && ops.len() == 3)
        .map(|(_, ops)| (ops[1], ops[2]))
        .collect();
    for (op, ops) in iter_spv(&as_c.spirv.words) {
        if matches!(
            op,
            OP_ATOMIC_I_ADD | OP_ATOMIC_U_MIN | OP_ATOMIC_U_MAX | OP_ATOMIC_OR
        ) {
            let scope_val = consts.get(&ops[3]).copied().unwrap_or(99);
            assert_eq!(
                scope_val, SCOPE_WORKGROUP,
                "expected Workgroup atomic scope"
            );
        }
    }
}

// ============================================================================
// 4. Buffer<T> and RWBuffer<T> parity & strict capability gating
// ============================================================================

#[test]
fn entry419_typed_buffer_rwbuffer_parity_and_strict_cap_gating() {
    // A. Neither Buffer nor RWBuffer -> neither SampledBuffer nor ImageBuffer.
    let plain_src = r#"
        RWByteAddressBuffer g_out : register(u0);
        struct OutV { float4 pos : SV_Position; };
        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(out vertices OutV verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            g_out.Store(0u, 1u);
            OutV v; v.pos = float4(0.0, 0.0, 0.0, 1.0);
            verts[0] = v; verts[1] = v; verts[2] = v;
            tris[0] = uint3(0u, 1u, 2u);
        }
    "#;
    let (plain, _) = compile_and_check(plain_src, "MSMain", "ms_6_5", "e419_no_tbuf");
    assert!(!has_cap(&plain.spirv.words, CAP_SAMPLED_BUFFER));
    assert!(!has_cap(&plain.spirv.words, CAP_IMAGE_BUFFER));

    // B. Buffer<T> only -> SampledBuffer ON, ImageBuffer OFF, TexelBufferSrv binding.
    let srv_only_src = r#"
        Buffer<float4> g_fbuf : register(t0);
        Buffer<int> g_ibuf : register(t1);
        RWByteAddressBuffer g_out : register(u0);
        struct OutV { float4 pos : SV_Position; };
        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(uint tid : SV_GroupIndex, out vertices OutV verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            uint n = 0u;
            g_fbuf.GetDimensions(n);
            float4 a = g_fbuf[int(tid)];
            float4 b = g_fbuf.Load(int(tid));
            int s = g_ibuf.Load(0);
            g_out.Store(0u, n + uint(s) + asuint(a.x + b.y));
            OutV v; v.pos = float4(0.0, 0.0, 0.0, 1.0);
            verts[0] = v; verts[1] = v; verts[2] = v;
            tris[0] = uint3(0u, 1u, 2u);
        }
    "#;
    let (srv_only, _) = compile_and_check(srv_only_src, "MSMain", "ms_6_5", "e419_srv_tbuf");
    assert!(has_cap(&srv_only.spirv.words, CAP_SAMPLED_BUFFER));
    assert!(!has_cap(&srv_only.spirv.words, CAP_IMAGE_BUFFER));
    assert!(srv_only
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::TexelBufferSrv && b.register == 0));
    // OpImageFetch on DIM_BUFFER must NOT carry ImageOperands::Lod (only 4 operands after header).
    for (op, ops) in iter_spv(&srv_only.spirv.words) {
        if op == OP_IMAGE_FETCH {
            assert_eq!(
                ops.len(),
                4,
                "OpImageFetch on Buffer must not pass Lod operand"
            );
        }
    }

    // C. RWBuffer<T> only -> ImageBuffer ON, SampledBuffer OFF, TexelBufferUav binding.
    let uav_only_src = r#"
        RWBuffer<uint4> g_rwu : register(u0);
        RWBuffer<float> g_rwf : register(u1);
        [shader("raygeneration")]
        void RayGen() {
            uint3 idx = DispatchRaysIndex();
            uint n = 0u;
            g_rwu.GetDimensions(n);
            uint4 prev = g_rwu.Load(int(idx.x));
            g_rwu[idx.x] = prev + uint4(n, 1u, 2u, 3u);
            g_rwu[idx.x].xy = uint2(7u, 8u);
            g_rwf[idx.x] = float(idx.x) + g_rwf[idx.x];
        }
    "#;
    let (uav_only, _) = compile_and_check(uav_only_src, "RayGen", "lib_6_5", "e419_uav_tbuf");
    assert!(!has_cap(&uav_only.spirv.words, CAP_SAMPLED_BUFFER));
    assert!(has_cap(&uav_only.spirv.words, CAP_IMAGE_BUFFER));
    assert!(uav_only
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::TexelBufferUav && b.register == 0));
    assert!(has_op(&uav_only.spirv.words, OP_IMAGE_QUERY_SIZE));

    // D. Both Buffer<T> and RWBuffer<T> in as_6_5.
    let both_as_src = r#"
        struct Payload { uint len; };
        groupshared Payload g_p;
        Buffer<uint4> g_in : register(t0);
        RWBuffer<uint4> g_out : register(u0);
        [numthreads(1, 1, 1)]
        void ASMain(uint tid : SV_GroupIndex) {
            uint n = 0u;
            g_in.GetDimensions(n);
            g_out[tid] = g_in[tid] + g_in.Load(int(tid));
            g_p.len = n;
            DispatchMesh(1, 1, 1, g_p);
        }
    "#;
    let (both_as, _) = compile_and_check(both_as_src, "ASMain", "as_6_5", "e419_both_tbuf_as");
    assert!(has_cap(&both_as.spirv.words, CAP_SAMPLED_BUFFER));
    assert!(has_cap(&both_as.spirv.words, CAP_IMAGE_BUFFER));
}

// ============================================================================
// 5. 2,640 deterministic fuzz cases across cs_6_6, ps_6_6, ms_6_5, as_6_5, lib_6_5
// ============================================================================

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next_u32() as usize) % n
    }
}

#[test]
fn entry419_fuzz_2640_resource_params_mat_layout_groupshared_buf() {
    let mut rng = Lcg(0x0419_BEEF_CAFE_2640);
    let mat_shapes = [
        "float2x2", "float2x3", "float3x2", "float2x4", "float4x2", "float3x3", "float3x4",
        "float4x3", "float4x4",
    ];
    let mat_rows = [2u32, 2, 3, 2, 4, 3, 3, 4, 4];
    let mat_cols = [2u32, 3, 2, 4, 2, 3, 4, 3, 4];
    let quals = ["", "row_major "];
    let tbuf_tys = ["float", "float4", "uint", "uint4", "int", "int4"];
    let atom_ops = [
        "InterlockedAdd",
        "InterlockedMin",
        "InterlockedMax",
        "InterlockedAnd",
        "InterlockedOr",
        "InterlockedXor",
        "InterlockedExchange",
    ];

    let targets = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let per_target = 528usize; // 5 * 528 = 2,640

    for &target in &targets {
        for case_i in 0..per_target {
            let si = rng.pick(mat_shapes.len());
            let shape = mat_shapes[si];
            let r_cnt = mat_rows[si];
            let c_cnt = mat_cols[si];
            let r_idx = rng.next_u32() % r_cnt;
            let c_idx = rng.next_u32() % c_cnt;
            let qual = quals[rng.pick(quals.len())];
            let tbuf_ty = tbuf_tys[rng.pick(tbuf_tys.len())];
            let use_rwbuf = (rng.next_u32() & 1) == 0;
            let use_sb = (rng.next_u32() & 1) == 0;
            let atom = atom_ops[rng.pick(atom_ops.len())];
            let use_nested_helper = (rng.next_u32() & 1) == 0;
            let use_gs_atom = (rng.next_u32() & 1) == 0;
            let delta = ((rng.next_u32() % 9) + 1) as f32 * 0.25;

            let helper_block = if use_nested_helper {
                r#"
                void InnerWrite(RWByteAddressBuffer dst, ByteAddressBuffer src, uint off, uint val) {
                    dst.Store(off, src.Load(off) + val);
                }
                void OuterWrite(RWByteAddressBuffer outb, ByteAddressBuffer inb, uint off, uint val) {
                    InnerWrite(outb, inb, off, val);
                }
                "#
                .to_string()
            } else {
                r#"
                void OuterWrite(RWByteAddressBuffer outb, ByteAddressBuffer inb, uint off, uint val) {
                    outb.Store(off, inb.Load(off) + val);
                }
                "#
                .to_string()
            };

            let tbuf_decl = if use_rwbuf {
                format!("Buffer<{tbuf_ty}> g_tb : register(t2);\nRWBuffer<{tbuf_ty}> g_rwtb : register(u2);")
            } else {
                format!("Buffer<{tbuf_ty}> g_tb : register(t2);")
            };
            let tbuf_use = if use_rwbuf {
                "uint tb_len = 0u; g_tb.GetDimensions(tb_len); g_rwtb[0u] = g_tb.Load(0); acc += tb_len;"
            } else {
                "uint tb_len = 0u; g_tb.GetDimensions(tb_len); acc += tb_len;"
            };

            let sb_decl = if use_sb {
                "struct SbItem { uint v; float w; };\nStructuredBuffer<SbItem> g_sb : register(t1);\nRWStructuredBuffer<SbItem> g_rwsb : register(u1);"
            } else {
                ""
            };
            let sb_use = if use_sb {
                "uint sc = g_rwsb.IncrementCounter(); SbItem si = g_sb.Load(0u); si.v += sc; g_rwsb[0u] = si; acc += si.v;"
            } else {
                ""
            };

            let mat_body = format!(
                r#"
                struct MatP {{ {qual}{shape} m; }};
                {helper_block}
                "#
            );

            let mat_stmt = format!(
                r#"
                MatP mp = g_in.Load<MatP>(0u);
                float mv = mp.m[{r_idx}][{c_idx}] + {delta};
                mp.m[{r_idx}][{c_idx}] = mv;
                g_out.Store<MatP>(0u, mp);
                acc += asuint(mv);
                OuterWrite(g_out, g_in, 0u, acc);
                "#
            );

            let src = match target {
                "cs_6_6" => {
                    let gs_decl = if use_gs_atom {
                        "struct Gs { uint c; uint a[4]; };\ngroupshared Gs g_gs;"
                    } else {
                        ""
                    };
                    let gs_use = if use_gs_atom {
                        format!("if (tid.x == 0u) g_gs.c = 0u; GroupMemoryBarrierWithGroupSync(); uint pv = 0u; {atom}(g_gs.c, 3u, pv); acc += pv;")
                    } else {
                        String::new()
                    };
                    format!(
                        r#"
                        ByteAddressBuffer g_in : register(t0);
                        RWByteAddressBuffer g_out : register(u0);
                        {sb_decl}
                        {tbuf_decl}
                        {gs_decl}
                        {mat_body}
                        [numthreads(4, 1, 1)]
                        void Entry(uint3 tid : SV_DispatchThreadID) {{
                            uint acc = tid.x;
                            {tbuf_use}
                            {sb_use}
                            {gs_use}
                            {mat_stmt}
                        }}
                        "#
                    )
                }
                "ps_6_6" => format!(
                    r#"
                    ByteAddressBuffer g_in : register(t0);
                    RWByteAddressBuffer g_out : register(u0);
                    {sb_decl}
                    {tbuf_decl}
                    {mat_body}
                    float4 Entry(float4 pos : SV_Position) : SV_Target0 {{
                        uint acc = uint(pos.x);
                        {tbuf_use}
                        {sb_use}
                        {mat_stmt}
                        return float4(float(acc & 255u) / 255.0, 0.0, 0.0, 1.0);
                    }}
                    "#
                ),
                "ms_6_5" => {
                    let gs_decl = if use_gs_atom {
                        "struct Gs { uint c; uint a[4]; };\ngroupshared Gs g_gs[2];"
                    } else {
                        ""
                    };
                    let gs_use = if use_gs_atom {
                        format!("if (tid == 0u) g_gs[0].c = 1u; GroupMemoryBarrierWithGroupSync(); uint pv = 0u; {atom}(g_gs[0].c, 2u, pv); acc += pv;")
                    } else {
                        String::new()
                    };
                    format!(
                        r#"
                        ByteAddressBuffer g_in : register(t0);
                        RWByteAddressBuffer g_out : register(u0);
                        {sb_decl}
                        {tbuf_decl}
                        {gs_decl}
                        {mat_body}
                        struct OutV {{ float4 pos : SV_Position; }};
                        [numthreads(3, 1, 1)]
                        [outputtopology("triangle")]
                        void Entry(uint tid : SV_GroupIndex, out vertices OutV verts[3], out indices uint3 tris[1]) {{
                            SetMeshOutputCounts(3, 1);
                            uint acc = tid;
                            {tbuf_use}
                            {sb_use}
                            {gs_use}
                            {mat_stmt}
                            OutV v; v.pos = float4(0.0, 0.0, 0.0, 1.0);
                            verts[tid] = v;
                            if (tid == 0u) {{ tris[0] = uint3(0u, 1u, 2u); }}
                        }}
                        "#
                    )
                }
                "as_6_5" => {
                    let gs_decl = if use_gs_atom {
                        "struct Gs { uint c; uint a[4]; };\ngroupshared Gs g_gs[2];"
                    } else {
                        ""
                    };
                    let gs_use = if use_gs_atom {
                        format!("if (tid == 0u) g_gs[0].c = 1u; GroupMemoryBarrierWithGroupSync(); uint pv = 0u; {atom}(g_gs[0].c, 2u, pv); acc += pv;")
                    } else {
                        String::new()
                    };
                    format!(
                        r#"
                        struct Payload {{ uint val; }};
                        groupshared Payload g_pay;
                        ByteAddressBuffer g_in : register(t0);
                        RWByteAddressBuffer g_out : register(u0);
                        {sb_decl}
                        {tbuf_decl}
                        {gs_decl}
                        {mat_body}
                        [numthreads(4, 1, 1)]
                        void Entry(uint tid : SV_GroupIndex) {{
                            uint acc = tid;
                            {tbuf_use}
                            {sb_use}
                            {gs_use}
                            {mat_stmt}
                            g_pay.val = acc;
                            DispatchMesh(1, 1, 1, g_pay);
                        }}
                        "#
                    )
                }
                "lib_6_5" => format!(
                    r#"
                    struct RayPayload {{ float4 col; }};
                    RaytracingAccelerationStructure g_tlas : register(t3);
                    ByteAddressBuffer g_in : register(t0);
                    RWByteAddressBuffer g_out : register(u0);
                    {sb_decl}
                    {tbuf_decl}
                    {mat_body}
                    void TraceH(RaytracingAccelerationStructure accel, inout RayPayload p) {{
                        RayDesc r;
                        r.Origin = float3(0.0, 0.0, 0.0);
                        r.Direction = float3(0.0, 0.0, 1.0);
                        r.TMin = 0.01;
                        r.TMax = 50.0;
                        TraceRay(accel, 0u, 0xFFu, 0u, 0u, 0u, r, p);
                    }}
                    [shader("raygeneration")]
                    void Entry() {{
                        uint acc = DispatchRaysIndex().x;
                        RayPayload rp; rp.col = float4(0.0, 0.0, 0.0, 1.0);
                        TraceH(g_tlas, rp);
                        {tbuf_use}
                        {sb_use}
                        {mat_stmt}
                    }}
                    "#
                ),
                _ => unreachable!(),
            };

            let label = format!("e419_fuzz_{target}_{case_i}");
            let (compiled, _) = compile_and_check(&src, "Entry", target, &label);
            if matches!(target, "ms_6_5" | "as_6_5" | "lib_6_5") {
                assert!(
                    has_cap(&compiled.spirv.words, CAP_SAMPLED_BUFFER),
                    "{label}: expected SampledBuffer cap"
                );
                assert_eq!(
                    has_cap(&compiled.spirv.words, CAP_IMAGE_BUFFER),
                    use_rwbuf,
                    "{label}: unexpected ImageBuffer cap gating"
                );
            }
        }
    }
}
