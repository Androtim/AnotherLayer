//! Entry #371: Pure-Rust HLSL -> DXBC -> SPIR-V audit and hardening for:
//! - Multisampled textures: `Texture2DMS<T>` and `Texture2DMSArray<T>`
//!   (`Load`, `GetDimensions`, `GetSamplePosition`)
//! - Typed buffers: `Buffer<T>` and `RWBuffer<T>`
//!   (`Load`, subscript reads/writes, `GetDimensions`, `Interlocked*` atomics)
//! - Counter-backed structured buffers: `AppendStructuredBuffer<T>` (`Append`)
//!   and `ConsumeStructuredBuffer<T>` (`Consume`)
//! - SM 6.2 templated raw buffer access: `ByteAddressBuffer.Load<T>` and
//!   `RWByteAddressBuffer.Load<T>` / `Store<T>` (scalar, vector, matrix, struct)
//! - 2,600 deterministic fuzz cases validated both before and after `spv_opt`
//!   (strictly CPU-only).

use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_dxbc, lower_dxbc_to_spirv, parse_dxbc_container, validate_spirv,
    DxbcBindingKind, HlslCompileOptions, Sm5Opcode, WaveTarget,
};
use std::collections::{BTreeMap, BTreeSet};

const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_POINTER: u16 = 32;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_I_SUB: u16 = 130;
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

const CAP_IMAGE_QUERY: u32 = 50;
const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;
const CAP_IMAGE_MS_ARRAY: u32 = 48;

const IMAGE_OPERAND_SAMPLE: u32 = 0x40;
const IMAGE_FMT_R32UI: u32 = 33;
const IMAGE_FMT_R32I: u32 = 24;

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
    binding_kinds: Vec<DxbcBindingKind>,
}

fn iter_spv_insts(words: &[u32]) -> impl Iterator<Item = (u16, &[u32])> {
    let mut i = 5usize;
    std::iter::from_fn(move || {
        if i >= words.len() {
            return None;
        }
        let header = words[i];
        let wc = (header >> 16) as usize;
        let op = (header & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            return None;
        }
        let ops = &words[i + 1..i + wc];
        i += wc;
        Some((op, ops))
    })
}

fn has_opcode(words: &[u32], target: u16) -> bool {
    iter_spv_insts(words).any(|(op, _)| op == target)
}

fn has_cap(words: &[u32], cap: u32) -> bool {
    iter_spv_insts(words).any(|(op, ops)| op == OP_CAPABILITY && ops.first() == Some(&cap))
}

fn assert_no_sampled_msaa_image(words: &[u32], label: &str) {
    let mut ms_images = BTreeSet::new();
    for (op, ops) in iter_spv_insts(words) {
        if op == OP_TYPE_IMAGE && ops.len() >= 8 {
            // OpTypeImage: id, sampled_ty, dim, depth, arrayed, ms, sampled, format
            if ops[5] == 1 {
                ms_images.insert(ops[0]);
            }
            if ops[2] == 5 {
                assert_eq!(
                    ops[3], 0,
                    "[{label}] OpTypeImage Dim=Buffer must use Depth=0, got {}",
                    ops[3]
                );
            }
        }
        if op == OP_TYPE_SAMPLED_IMAGE && ops.len() >= 2 {
            assert!(
                !ms_images.contains(&ops[1]),
                "[{label}] invalid OpTypeSampledImage referencing multisampled OpTypeImage %{}",
                ops[1]
            );
        }
    }
}

fn assert_atomic_image_formats_and_types(words: &[u32], label: &str) {
    let mut int_types: BTreeMap<u32, u32> = BTreeMap::new(); // id -> signedness (0=u, 1=s)
    let mut ptr_pointees: BTreeMap<u32, u32> = BTreeMap::new();
    let mut texel_ptr_types: BTreeMap<u32, u32> = BTreeMap::new();
    let mut image_formats: BTreeMap<u32, (u32, u32)> = BTreeMap::new(); // type_id -> (comp_ty, fmt)
    let mut var_types: BTreeMap<u32, u32> = BTreeMap::new();

    for (op, ops) in iter_spv_insts(words) {
        match op {
            OP_TYPE_INT if ops.len() >= 3 => {
                int_types.insert(ops[0], ops[2]);
            }
            OP_TYPE_IMAGE if ops.len() >= 8 => {
                image_formats.insert(ops[0], (ops[1], ops[7]));
            }
            OP_TYPE_POINTER if ops.len() >= 3 => {
                ptr_pointees.insert(ops[0], ops[2]);
            }
            59 /* OpVariable */ if ops.len() >= 3 => {
                var_types.insert(ops[1], ops[0]);
            }
            OP_IMAGE_TEXEL_POINTER if ops.len() >= 5 => {
                texel_ptr_types.insert(ops[1], ops[0]);
                if let Some(&ptr_ty) = var_types.get(&ops[2]) {
                    if let Some(&img_ty) = ptr_pointees.get(&ptr_ty) {
                        if let Some(&(comp_ty, fmt)) = image_formats.get(&img_ty) {
                            let signed = int_types.get(&comp_ty).copied().unwrap_or(0);
                            let expected_fmt = if signed == 1 {
                                IMAGE_FMT_R32I
                            } else {
                                IMAGE_FMT_R32UI
                            };
                            assert_eq!(
                                fmt, expected_fmt,
                                "[{label}] OpImageTexelPointer image must use format {expected_fmt} (got {fmt})"
                            );
                        }
                    }
                }
            }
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
                if ops.len() >= 3 =>
            {
                let res_ty = ops[0];
                let ptr_id = ops[2];
                if let Some(&ptr_ty) = texel_ptr_types.get(&ptr_id) {
                    if let Some(&pointee_ty) = ptr_pointees.get(&ptr_ty) {
                        assert_eq!(
                            res_ty, pointee_ty,
                            "[{label}] OpAtomic* result type %{res_ty} must match texel pointer pointee %{pointee_ty}"
                        );
                    }
                }
            }
            _ => {}
        }
    }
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

    let spv = lower_dxbc_to_spirv(&container, entry, WaveTarget::Wave32, None)
        .unwrap_or_else(|e| panic!("[{label}] lower_dxbc_to_spirv failed: {e:?}"));
    let pre_words = spv.spirv.words.clone();
    validate_spirv(&pre_words)
        .unwrap_or_else(|e| panic!("[{label}] pre-spv_opt validate_spirv failed: {e:?}"));
    assert_no_sampled_msaa_image(&pre_words, label);
    assert_atomic_image_formats_and_types(&pre_words, label);

    let (opt_words, _stats) = optimize_spirv_with_stats(pre_words.clone())
        .unwrap_or_else(|e| panic!("[{label}] spv_opt failed: {e:?}"));
    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] post-spv_opt validate_spirv failed: {e:?}"));
    assert_no_sampled_msaa_image(&opt_words, label);
    assert_atomic_image_formats_and_types(&opt_words, label);

    let binding_kinds = spv.bindings.iter().map(|b| b.kind).collect();
    Compiled {
        pre_words,
        opt_words,
        ops,
        binding_kinds,
    }
}

fn compile_err(source: &str, entry: &str, target: &str, label: &str) -> String {
    compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: label,
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .expect_err(&format!("[{label}] expected compile error"))
    .message
}

#[test]
fn entry371_msaa_texture2dms_and_texture2dms_array_load_dims_samplepos() {
    let hlsl = r#"
        Texture2DMS<float4, 4> msColor : register(t0);
        Texture2DMS<uint4, 8> msFlags : register(t1);
        Texture2DMS<int2, 2> msSigned : register(t2);
        Texture2DMSArray<float4, 4> msaColor : register(t3);
        Texture2DMSArray<uint4, 8> msaFlags : register(t4);
        Texture2DMS<float> msNoCount : register(t5);
        RWStructuredBuffer<float4> outBuf : register(u0);

        [numthreads(8, 8, 1)]
        void CS_Main(uint3 dtid : SV_DispatchThreadID) {
            int2 p = int2(dtid.xy);
            int s = int(dtid.x & 3u);

            uint w = 0u, h = 0u, samples = 0u;
            msColor.GetDimensions(w, h, samples);

            uint3 arrDims = uint3(0u, 0u, 0u);
            uint elems = 0u;
            msaColor.GetDimensions(arrDims.x, arrDims.y, elems, arrDims.z);

            float4 c0 = msColor.Load(p, s);
            float4 c1 = msColor.Load(p, s, int2(1, -1));
            uint4 f0 = msFlags.Load(p, s);
            int2 i0 = msSigned.Load(p, 0);
            float nc = msNoCount.Load(p, 0);

            float4 a0 = msaColor.Load(int3(p, int(dtid.z)), s);
            float4 a1 = msaColor.Load(int3(p, 1), s, int2(-1, 1));
            uint4 af = msaFlags.Load(int3(p, 0), s);

            float2 sp0 = msColor.GetSamplePosition(s);
            float2 sp1 = msaColor.GetSamplePosition(s);

            uint outIdx = dtid.y * 8u + dtid.x;
            outBuf[outIdx] = c0 + c1 + float4(f0) + float4(i0, nc, float(w + h + samples))
                + a0 + a1 + float4(af) + float4(sp0, sp1) + float4(arrDims, float(elems));
        }
    "#;

    let c = compile_and_check(hlsl, "CS_Main", "cs_5_0", "entry371_msaa_all");
    assert!(c.ops.contains(&Sm5Opcode::LdMs));
    assert!(c.ops.contains(&Sm5Opcode::Resinfo));
    assert!(c.ops.contains(&Sm5Opcode::SamplePos));
    assert!(has_cap(&c.pre_words, CAP_IMAGE_QUERY));
    assert!(has_cap(&c.pre_words, CAP_IMAGE_MS_ARRAY));
    assert!(has_opcode(&c.pre_words, OP_IMAGE_QUERY_SIZE));
    assert!(has_opcode(&c.pre_words, OP_IMAGE_QUERY_SAMPLES));
    assert!(has_opcode(&c.opt_words, OP_IMAGE_QUERY_SAMPLES));
    assert!(iter_spv_insts(&c.pre_words).any(|(op, ops)| {
        op == OP_IMAGE_FETCH && ops.len() >= 5 && (ops[4] & IMAGE_OPERAND_SAMPLE) != 0
    }));
    assert!(iter_spv_insts(&c.opt_words).any(|(op, ops)| {
        op == OP_IMAGE_FETCH && ops.len() >= 5 && (ops[4] & IMAGE_OPERAND_SAMPLE) != 0
    }));

    // Negative checks
    let e_args = compile_err(
        r#"
        Texture2DMS<float4, 4> ms : register(t0);
        float4 PS_Main() : SV_Target { return float4(ms.GetSamplePosition(0, 1), 0, 1); }
        "#,
        "PS_Main",
        "ps_5_0",
        "entry371_msaa_bad_sp_arity",
    );
    assert!(e_args.contains("X3013"), "got: {e_args}");

    let e_off = compile_err(
        r#"
        Texture2DMSArray<float4, 4> msa : register(t0);
        float4 PS_Main(float4 p : SV_Position) : SV_Target {
            int2 off = int2(int(p.x), 0);
            return msa.Load(int3(0, 0, 0), 0, off);
        }
        "#,
        "PS_Main",
        "ps_5_0",
        "entry371_msa_dyn_off",
    );
    assert!(e_off.contains("X3017"), "got: {e_off}");
}

#[test]
fn entry371_typed_buffers_load_subscript_dims_and_rwbuffer_atomics() {
    let hlsl = r#"
        Buffer<float4> bF4 : register(t0);
        Buffer<uint> bU : register(t1);
        Buffer<int2> bI2 : register(t2);
        RWBuffer<float4> rwF4 : register(u0);
        RWBuffer<uint> rwU : register(u1);
        RWBuffer<int> rwI : register(u2);

        [numthreads(16, 1, 1)]
        void CS_Main(uint3 dtid : SV_DispatchThreadID) {
            uint i = dtid.x;
            uint lenF = 0u, lenU = 0u, lenRw = 0u;
            uint2 dims = uint2(0u, 0u);
            bF4.GetDimensions(lenF);
            bU.GetDimensions(lenU);
            rwF4.GetDimensions(dims.x);
            rwU.GetDimensions(lenRw);

            float4 a = bF4.Load(i);
            float4 b = bF4[i];
            float2 c = bF4[i].yz;
            uint u = bU.Load(i) + bU[i];
            int2 iv = bI2.Load(i) + bI2[i];

            float4 prevF = rwF4.Load(i) + rwF4[i];
            rwF4[i] = a + b + prevF + float4(c, float(u), float(iv.x + iv.y));
            rwF4[i].xy = c;

            uint oldU = 0u;
            InterlockedAdd(rwU[i], 1u, oldU);
            InterlockedAdd(rwU[i], 2u);
            InterlockedAnd(rwU[i].x, 0xFFu, oldU);
            InterlockedOr(rwU[i], 0x10u);
            InterlockedXor(rwU[i], 0x05u, oldU);
            InterlockedMin(rwU[i], 99u, oldU);
            InterlockedMax(rwU[i], 4u, oldU);
            InterlockedExchange(rwU[i], lenF + lenU + lenRw + dims.x, oldU);
            InterlockedCompareExchange(rwU[i], 4u, 7u, oldU);
            InterlockedCompareStore(rwU[i], 7u, 8u);

            int oldI = 0;
            InterlockedAdd(rwI[i], -1, oldI);
            InterlockedMin(rwI[i], -10, oldI);
            InterlockedMax(rwI[i], 10, oldI);
            InterlockedAnd(rwI[i], 0x7F);
            InterlockedOr(rwI[i], 1);
            InterlockedXor(rwI[i], 2, oldI);
            InterlockedExchange(rwI[i], oldI, oldI);
            InterlockedCompareExchange(rwI[i], 0, 1, oldI);
            InterlockedCompareStore(rwI[i], 1, -2);
        }
    "#;

    let c = compile_and_check(hlsl, "CS_Main", "cs_5_0", "entry371_typed_buffers");
    assert!(c.ops.contains(&Sm5Opcode::Ld));
    assert!(c.ops.contains(&Sm5Opcode::LdUavTyped));
    assert!(c.ops.contains(&Sm5Opcode::StoreUavTyped));
    assert!(c.ops.contains(&Sm5Opcode::Resinfo));
    assert!(has_cap(&c.pre_words, CAP_SAMPLED_BUFFER));
    assert!(has_cap(&c.pre_words, CAP_IMAGE_BUFFER));
    assert!(has_cap(&c.pre_words, CAP_IMAGE_QUERY));
    assert!(has_opcode(&c.pre_words, OP_IMAGE_FETCH));
    assert!(has_opcode(&c.pre_words, OP_IMAGE_READ));
    assert!(has_opcode(&c.pre_words, OP_IMAGE_WRITE));
    assert!(has_opcode(&c.pre_words, OP_IMAGE_QUERY_SIZE));
    assert!(has_opcode(&c.pre_words, OP_IMAGE_TEXEL_POINTER));
    assert!(has_opcode(&c.pre_words, OP_ATOMIC_I_ADD));
    assert!(has_opcode(&c.pre_words, OP_ATOMIC_S_MIN));
    assert!(has_opcode(&c.pre_words, OP_ATOMIC_U_MIN));
    assert!(has_opcode(&c.pre_words, OP_ATOMIC_S_MAX));
    assert!(has_opcode(&c.pre_words, OP_ATOMIC_U_MAX));
    assert!(has_opcode(&c.pre_words, OP_ATOMIC_AND));
    assert!(has_opcode(&c.pre_words, OP_ATOMIC_OR));
    assert!(has_opcode(&c.pre_words, OP_ATOMIC_XOR));
    assert!(has_opcode(&c.pre_words, OP_ATOMIC_EXCHANGE));
    assert!(has_opcode(&c.pre_words, OP_ATOMIC_COMPARE_EXCHANGE));
    assert!(has_opcode(&c.opt_words, OP_ATOMIC_S_MIN));
    assert!(has_opcode(&c.opt_words, OP_ATOMIC_U_MIN));

    // Reject Interlocked* on float RWBuffer and non-.x swizzle on typed UAV
    let e_f32 = compile_err(
        r#"
        RWBuffer<float> rwF : register(u0);
        [numthreads(1,1,1)] void CS_Main() { InterlockedAdd(rwF[0], 1.0f); }
        "#,
        "CS_Main",
        "cs_5_0",
        "entry371_rwbuf_float_atomic",
    );
    assert!(e_f32.contains("X3025"), "got: {e_f32}");

    let e_swz = compile_err(
        r#"
        RWBuffer<uint> rwU : register(u0);
        [numthreads(1,1,1)] void CS_Main() { InterlockedAdd(rwU[0].y, 1u); }
        "#,
        "CS_Main",
        "cs_5_0",
        "entry371_rwbuf_bad_swz_atomic",
    );
    assert!(e_swz.contains("X3025"), "got: {e_swz}");
}

#[test]
fn entry371_append_consume_structured_buffers_end_to_end() {
    let hlsl = r#"
        struct Meta {
            uint flags;
            float weight;
        };
        struct Particle {
            float3 pos;
            uint id;
            Meta meta;
            float2 extra[2];
        };

        ConsumeStructuredBuffer<Particle> inParticles : register(u0, space1);
        AppendStructuredBuffer<Particle> outParticles : register(u1, space1);
        AppendStructuredBuffer<float4> outSummary : register(u2, space1);
        RWStructuredBuffer<uint> outStats : register(u3, space1);

        [numthreads(64, 1, 1)]
        void CS_Main(uint3 dtid : SV_DispatchThreadID) {
            uint inCount = 0u, inStride = 0u;
            uint outCount = 0u, outStride = 0u;
            inParticles.GetDimensions(inCount, inStride);
            outParticles.GetDimensions(outCount, outStride);

            if (dtid.x < inCount) {
                Particle p = inParticles.Consume();
                p.pos += float3(0.0f, 1.0f, 0.0f);
                p.meta.weight *= 0.5f;
                outParticles.Append(p);
                outSummary.Append(float4(p.pos, p.meta.weight));
            } else if (dtid.x == 0u) {
                Particle initP;
                initP.pos = float3(1.0f, 2.0f, 3.0f);
                initP.id = 7u;
                initP.meta.flags = 3u;
                initP.meta.weight = 1.0f;
                initP.extra[0] = float2(4.0f, 5.0f);
                initP.extra[1] = float2(6.0f, 7.0f);
                outParticles.Append(initP);
                outStats[0] = inStride + outStride + outCount;
            }
        }
    "#;

    let c = compile_and_check(hlsl, "CS_Main", "cs_5_1", "entry371_append_consume_sm51");
    assert!(c.ops.contains(&Sm5Opcode::ImmAtomicConsume));
    assert!(c.ops.contains(&Sm5Opcode::ImmAtomicAlloc));
    assert!(c.ops.contains(&Sm5Opcode::LdStructured));
    assert!(c.ops.contains(&Sm5Opcode::StoreStructured));
    assert!(c.ops.contains(&Sm5Opcode::Bufinfo));
    assert_eq!(
        c.binding_kinds
            .iter()
            .filter(|&&k| k == DxbcBindingKind::UavCounter)
            .count(),
        3
    );
    assert!(has_opcode(&c.pre_words, OP_ATOMIC_I_ADD));
    assert!(has_opcode(&c.pre_words, OP_I_SUB));
    assert!(has_opcode(&c.pre_words, OP_ARRAY_LENGTH));
    assert!(has_opcode(&c.opt_words, OP_ATOMIC_I_ADD));
    assert!(has_opcode(&c.opt_words, OP_I_SUB));

    // Also test SM 5.0 with brace-init Append({ ... }) and chained .Consume().field
    let hlsl_50 = r#"
        struct Item {
            float4 v;
            uint tag;
        };
        ConsumeStructuredBuffer<Item> src : register(u0);
        AppendStructuredBuffer<Item> dst : register(u1);
        RWStructuredBuffer<float> res : register(u2);

        [numthreads(16, 1, 1)]
        void CS_Main(uint3 dtid : SV_DispatchThreadID) {
            float x = src.Consume().v.x;
            dst.Append({ float4(x, 1.0f, 2.0f, 3.0f), dtid.x });
            res[dtid.x] = x;
        }
    "#;
    let c50 = compile_and_check(hlsl_50, "CS_Main", "cs_5_0", "entry371_append_consume_sm50");
    assert!(c50.ops.contains(&Sm5Opcode::ImmAtomicConsume));
    assert!(c50.ops.contains(&Sm5Opcode::ImmAtomicAlloc));
    assert_eq!(
        c50.binding_kinds
            .iter()
            .filter(|&&k| k == DxbcBindingKind::UavCounter)
            .count(),
        2
    );
}

#[test]
fn entry371_sm62_templated_byte_address_buffer_load_and_store() {
    let hlsl = r#"
        struct Header {
            uint magic;
            uint count;
        };
        struct Record {
            Header hdr;
            float3 pos;
            float weight;
            int2 cell;
            bool active;
            row_major float2x2 basis;
            float pad[2];
        };

        ByteAddressBuffer roRaw : register(t0);
        RWByteAddressBuffer rwRaw : register(u0);

        [numthreads(16, 1, 1)]
        void CS_Main(uint3 dtid : SV_DispatchThreadID) {
            uint off = dtid.x * 64u;

            float f1 = roRaw.Load<float>(off);
            int i1 = roRaw.Load<int>(off + 4u);
            uint u1 = roRaw.Load<uint>(off + 8u);
            bool b1 = roRaw.Load<bool>(off + 12u);
            half h1 = roRaw.Load<half>(off + 16u);
            double d1 = roRaw.Load<double>(off + 24u);

            float2 f2 = roRaw.Load<float2>(off + 32u);
            float3 f3 = roRaw.Load<float3>(off + 40u);
            float4 f4 = roRaw.Load<float4>(off + 52u);
            uint3 u3 = roRaw.Load<uint3>(off + 68u);
            int2 i2 = roRaw.Load<int2>(off + 80u);
            bool2 b2 = roRaw.Load<bool2>(off + 88u);
            double2 d2 = roRaw.Load<double2>(off + 96u);

            Record rec = roRaw.Load<Record>(off + 128u);
            Record rec2 = rwRaw.Load<Record>(off + 128u);
            uint magic = roRaw.Load<Header>(off + 128u).magic;

            // Ensure `<` comparisons after member access still parse normally
            bool cmp = (rec.hdr.count < uint(4)) && (f4.x < f4.y);

            rwRaw.Store<float>(off, f1 + float(h1) + rec.weight);
            rwRaw.Store<int>(off + 4u, i1 + i2.x);
            rwRaw.Store<uint>(off + 8u, u1 + u3.z + magic);
            rwRaw.Store<bool>(off + 12u, b1 && cmp);
            rwRaw.Store<double>(off + 24u, d1);
            rwRaw.Store<double2>(off + 96u, d2);
            rwRaw.Store<float2>(off + 32u, f2 + rec2.pos.xy);
            rwRaw.Store<float3>(off + 40u, f3 + f4.xyz);
            rwRaw.Store<float4>(off + 52u, f4);
            rwRaw.Store<bool2>(off + 88u, b2);
            rwRaw.Store<Record>(off + 128u, rec);
            rwRaw.Store<Header>(off + 192u, { magic, u1 });
        }
    "#;

    let c = compile_and_check(hlsl, "CS_Main", "cs_5_1", "entry371_templated_bab");
    assert!(c.ops.contains(&Sm5Opcode::LdRaw));
    assert!(c.ops.contains(&Sm5Opcode::StoreRaw));
    // Verify Store<float> did NOT truncate via ftou
    assert!(
        !c.ops.contains(&Sm5Opcode::Ftou),
        "templated raw Load<T>/Store<T> must preserve bit patterns without ftou"
    );

    // Reject Store<T> on read-only ByteAddressBuffer
    let err = compile_err(
        r#"
        ByteAddressBuffer roRaw : register(t0);
        [numthreads(1,1,1)] void CS_Main() { roRaw.Store<float>(0u, 1.0f); }
        "#,
        "CS_Main",
        "cs_5_1",
        "entry371_ro_bab_store_t",
    );
    assert!(err.contains("X3020"), "got: {err}");
}

#[test]
fn entry371_sm51_resource_arrays_and_spaces() {
    let hlsl = r#"
        Texture2DMS<float4, 4> msArr[4] : register(t0, space2);
        Texture2DMSArray<uint4, 8> msaArr[3] : register(t4, space2);
        Buffer<float4> bufArr[4] : register(t8, space3);
        RWBuffer<uint> rwBufArr[2] : register(u0, space1);

        [numthreads(8, 1, 1)]
        void CS_Main(uint3 dtid : SV_DispatchThreadID) {
            uint k = dtid.x & 3u;
            uint m = dtid.x % 3u;
            uint r = dtid.x & 1u;

            float4 c = msArr[k].Load(int2(dtid.xy), int(k));
            float2 sp = msArr[k].GetSamplePosition(int(k));
            uint4 a = msaArr[m].Load(int3(dtid.xy, 0), 0);
            float4 b = bufArr[k].Load(dtid.x) + bufArr[k][dtid.x];
            uint len = 0u;
            bufArr[k].GetDimensions(len);

            rwBufArr[r][dtid.x] = len + a.x;
            InterlockedAdd(rwBufArr[r][0], uint(c.x + sp.x + b.y));
        }
    "#;

    let c = compile_and_check(hlsl, "CS_Main", "cs_5_1", "entry371_sm51_arrays");
    assert!(c.ops.contains(&Sm5Opcode::LdMs));
    assert!(c.ops.contains(&Sm5Opcode::SamplePos));
    assert!(c.ops.contains(&Sm5Opcode::Ld));
    assert!(c.ops.contains(&Sm5Opcode::StoreUavTyped));
    assert!(c.ops.contains(&Sm5Opcode::AtomicIadd));
}

#[test]
fn entry371_deterministic_fuzz_2600_msaa_typedbuf_append_templated_bab() {
    let mut rng = Rng(0xE371_C0DE_5EED_2600);
    let stages = [
        ("cs_5_0", true),
        ("cs_5_1", true),
        ("ps_5_0", false),
        ("ps_5_1", false),
    ];
    let tex_elems = [
        "float", "float2", "float4", "int", "int2", "int4", "uint", "uint2", "uint4",
    ];
    let ms_counts = ["", ", 2", ", 4", ", 8"];
    let buf_elems = [
        "float", "float2", "float3", "float4", "int", "int2", "int4", "uint", "uint3", "uint4",
    ];
    let atomic_ops = [
        ("InterlockedAdd", false),
        ("InterlockedMin", false),
        ("InterlockedMax", false),
        ("InterlockedAnd", false),
        ("InterlockedOr", false),
        ("InterlockedXor", false),
        ("InterlockedExchange", true),
        ("InterlockedCompareStore", false),
        ("InterlockedCompareExchange", true),
    ];
    let bab_types = [
        ("float", "1.25f"),
        ("int", "-7"),
        ("uint", "42u"),
        ("bool", "true"),
        ("half", "half(0.5f)"),
        ("double", "asdouble(1u, 2u)"),
        ("float2", "float2(1.0f, 2.0f)"),
        ("float3", "float3(1.0f, 2.0f, 3.0f)"),
        ("float4", "float4(1.0f, 2.0f, 3.0f, 4.0f)"),
        ("int2", "int2(-1, 2)"),
        ("uint3", "uint3(1u, 2u, 3u)"),
        ("uint4", "uint4(1u, 2u, 3u, 4u)"),
        ("bool2", "bool2(true, false)"),
        ("double2", "double2(asdouble(1u, 2u), asdouble(3u, 4u))"),
        ("FuzzRec", "recVal"),
    ];

    for case_idx in 0..2600usize {
        let (target, is_cs) = *rng.pick(&stages);
        let family = case_idx % 5;
        let label = format!("entry371_fuzz_{case_idx:04}_f{family}_{target}");

        let hlsl = match family {
            // Family 0: Texture2DMS / Texture2DMSArray
            0 => {
                let is_array = (rng.next_u64() & 1) != 0;
                let elem = *rng.pick(&tex_elems);
                let cnt = *rng.pick(&ms_counts);
                let ox = (rng.range(0, 5) as i32) - 2;
                let oy = (rng.range(0, 5) as i32) - 2;
                let use_off = (rng.next_u64() & 1) != 0;
                let use_sp = (rng.next_u64() & 1) != 0;
                let use_dims = (rng.next_u64() & 1) != 0;
                let ty_decl = if is_array {
                    format!("Texture2DMSArray<{elem}{cnt}>")
                } else {
                    format!("Texture2DMS<{elem}{cnt}>")
                };
                let coord = if is_array {
                    "int3(idx, idx + 1, idx & 1)"
                } else {
                    "int2(idx, idx + 1)"
                };
                let load_expr = if use_off {
                    format!("msTex.Load({coord}, s, int2({ox}, {oy}))")
                } else {
                    format!("msTex.Load({coord}, s)")
                };
                let dims_stmt = if use_dims {
                    if is_array {
                        "uint3 dm = uint3(0u,0u,0u); uint el = 0u; msTex.GetDimensions(dm.x, dm.y, el, dm.z); acc += float(dm.x + dm.y + dm.z + el);"
                    } else {
                        "uint dw = 0u, dh = 0u, ds = 0u; msTex.GetDimensions(dw, dh, ds); acc += float(dw + dh + ds);"
                    }
                } else {
                    ""
                };
                let sp_stmt = if use_sp {
                    "float2 sp = msTex.GetSamplePosition(s); acc += sp.x + sp.y;"
                } else {
                    ""
                };
                let elem_acc = if elem.starts_with("float") {
                    if elem == "float" {
                        "acc += lv;"
                    } else {
                        "acc += lv.x;"
                    }
                } else if elem.ends_with('2') || elem.ends_with('4') {
                    "acc += float(lv.x);"
                } else {
                    "acc += float(lv);"
                };
                if is_cs {
                    format!(
                        "{ty_decl} msTex : register(t0);
                        RWStructuredBuffer<float> outBuf : register(u0);
                        [numthreads(8,1,1)] void Main(uint3 id : SV_DispatchThreadID) {{
                            int idx = int(id.x); int s = int(id.x & 3u); float acc = 0.0f;
                            {elem} lv = {load_expr}; {elem_acc} {dims_stmt} {sp_stmt}
                            outBuf[id.x] = acc;
                        }}"
                    )
                } else {
                    format!(
                        "{ty_decl} msTex : register(t0);
                        float4 Main(float4 p : SV_Position) : SV_Target {{
                            int idx = int(p.x); int s = int(p.y) & 3; float acc = 0.0f;
                            {elem} lv = {load_expr}; {elem_acc} {dims_stmt} {sp_stmt}
                            return float4(acc, acc, acc, 1.0f);
                        }}"
                    )
                }
            }
            // Family 1: Buffer<T> / RWBuffer<T>
            1 => {
                let b_elem = *rng.pick(&buf_elems);
                let is_signed_atom = (rng.next_u64() & 1) != 0;
                let a_ty = if is_signed_atom { "int" } else { "uint" };
                let (a_op, force_orig) = *rng.pick(&atomic_ops);
                let with_orig = force_orig || (rng.next_u64() & 1) != 0;
                let use_sub = (rng.next_u64() & 1) != 0;
                let read_b = if use_sub { "roB[i]" } else { "roB.Load(i)" };
                let read_rw = if use_sub { "rwB[i]" } else { "rwB.Load(i)" };
                let extract =
                    if b_elem.ends_with('2') || b_elem.ends_with('3') || b_elem.ends_with('4') {
                        "float(v.x)"
                    } else {
                        "float(v)"
                    };
                let lit = if is_signed_atom { "-3" } else { "5u" };
                let atom_stmt = match (a_op, with_orig) {
                    ("InterlockedCompareStore", _) => format!("{a_op}(rwAtom[i], {lit}, {lit});"),
                    ("InterlockedCompareExchange", _) => {
                        format!("{a_ty} orig = {lit}; {a_op}(rwAtom[i], {lit}, {lit}, orig); acc += float(orig);")
                    }
                    (_, true) => format!(
                        "{a_ty} orig = {lit}; {a_op}(rwAtom[i], {lit}, orig); acc += float(orig);"
                    ),
                    (_, false) => format!("{a_op}(rwAtom[i], {lit});"),
                };
                let rw_store = if is_cs {
                    format!("rwB[i] = {read_rw};")
                } else {
                    String::new()
                };
                if is_cs {
                    format!(
                        "Buffer<{b_elem}> roB : register(t0);
                        RWBuffer<{b_elem}> rwB : register(u0);
                        RWBuffer<{a_ty}> rwAtom : register(u1);
                        [numthreads(8,1,1)] void Main(uint3 id : SV_DispatchThreadID) {{
                            uint i = id.x; uint lb = 0u, lr = 0u;
                            roB.GetDimensions(lb); rwB.GetDimensions(lr);
                            {b_elem} v = {read_b}; float acc = {extract} + float(lb + lr);
                            {rw_store} {atom_stmt}
                        }}"
                    )
                } else {
                    format!(
                        "Buffer<{b_elem}> roB : register(t0);
                        RWBuffer<{b_elem}> rwB : register(u0);
                        RWBuffer<{a_ty}> rwAtom : register(u1);
                        float4 Main(float4 p : SV_Position) : SV_Target {{
                            uint i = uint(p.x); uint lb = 0u; roB.GetDimensions(lb);
                            {b_elem} v = {read_b}; float acc = {extract} + float(lb);
                            {atom_stmt}
                            return float4(acc, acc, acc, 1.0f);
                        }}"
                    )
                }
            }
            // Family 2: AppendStructuredBuffer / ConsumeStructuredBuffer
            2 => {
                let use_struct = (rng.next_u64() & 1) != 0;
                let use_space = target.ends_with("5_1") && (rng.next_u64() & 1) != 0;
                let sp = if use_space { ", space2" } else { "" };
                let (decl, init_val, field_acc) = if use_struct {
                    (
                        "struct Entry { float3 p; uint k; };",
                        "Entry e; e.p = float3(1.0f, 2.0f, 3.0f); e.k = i;",
                        "e.p.x + float(e.k)",
                    )
                } else {
                    (
                        "typedef float4 Entry;",
                        "Entry e = float4(1.0f, 2.0f, 3.0f, float(i));",
                        "e.x + e.w",
                    )
                };
                if is_cs {
                    format!(
                        "{decl}
                        ConsumeStructuredBuffer<Entry> cBuf : register(u0{sp});
                        AppendStructuredBuffer<Entry> aBuf : register(u1{sp});
                        RWStructuredBuffer<float> oBuf : register(u2{sp});
                        [numthreads(8,1,1)] void Main(uint3 id : SV_DispatchThreadID) {{
                            uint i = id.x; uint cnt = 0u, st = 0u;
                            cBuf.GetDimensions(cnt, st);
                            Entry e = cBuf.Consume();
                            aBuf.Append(e);
                            oBuf[i] = {field_acc} + float(cnt + st);
                        }}"
                    )
                } else {
                    format!(
                        "{decl}
                        AppendStructuredBuffer<Entry> aBuf : register(u0{sp});
                        float4 Main(float4 p : SV_Position) : SV_Target {{
                            uint i = uint(p.x);
                            {init_val}
                            aBuf.Append(e);
                            return float4({field_acc}, 0.0f, 0.0f, 1.0f);
                        }}"
                    )
                }
            }
            // Family 3: SM 6.2 templated ByteAddressBuffer Load<T> / Store<T>
            3 => {
                let (ty_name, ty_lit) = *rng.pick(&bab_types);
                let rw_load = (rng.next_u64() & 1) != 0;
                let off = rng.range(0, 8) * 16;
                let src_name = if rw_load { "rwRaw" } else { "roRaw" };
                let acc_expr = match ty_name {
                    "float" => "v",
                    "int" | "uint" | "half" => "float(v)",
                    "bool" => "v ? 1.0f : 0.0f",
                    "double" => "float(0.0f)",
                    "double2" => "float(0.0f)",
                    "bool2" => "v.x ? 1.0f : 0.0f",
                    "FuzzRec" => "v.a.x + float(v.b)",
                    _ => "float(v.x)",
                };
                if is_cs {
                    format!(
                        "struct FuzzRec {{ float2 a; uint b; int c; }};
                        ByteAddressBuffer roRaw : register(t0);
                        RWByteAddressBuffer rwRaw : register(u0);
                        RWStructuredBuffer<float> outBuf : register(u1);
                        [numthreads(8,1,1)] void Main(uint3 id : SV_DispatchThreadID) {{
                            uint off = id.x * 16u + {off}u;
                            FuzzRec recVal; recVal.a = float2(1.0f, 2.0f); recVal.b = 3u; recVal.c = -4;
                            {ty_name} v = {src_name}.Load<{ty_name}>(off);
                            rwRaw.Store<{ty_name}>(off, {ty_lit});
                            outBuf[id.x] = {acc_expr};
                        }}"
                    )
                } else {
                    format!(
                        "struct FuzzRec {{ float2 a; uint b; int c; }};
                        ByteAddressBuffer roRaw : register(t0);
                        RWByteAddressBuffer rwRaw : register(u0);
                        float4 Main(float4 p : SV_Position) : SV_Target {{
                            uint off = uint(p.x) * 4u + {off}u;
                            FuzzRec recVal; recVal.a = float2(1.0f, 2.0f); recVal.b = 3u; recVal.c = -4;
                            {ty_name} v = {src_name}.Load<{ty_name}>(off);
                            rwRaw.Store<{ty_name}>(off, v);
                            return float4({acc_expr}, 0.0f, 0.0f, 1.0f);
                        }}"
                    )
                }
            }
            // Family 4: Combined multi-resource stress shader
            _ => {
                let elem = *rng.pick(&tex_elems);
                let is_arr = (rng.next_u64() & 1) != 0;
                let ms_decl = if is_arr {
                    format!("Texture2DMSArray<{elem}, 4> ms : register(t0);")
                } else {
                    format!("Texture2DMS<{elem}, 4> ms : register(t0);")
                };
                let ms_load = if is_arr {
                    "ms.Load(int3(i, 0, 0), s)"
                } else {
                    "ms.Load(int2(i, 0), s)"
                };
                let ms_val = if elem.ends_with('2') || elem.ends_with('4') {
                    "float(mv.x)"
                } else {
                    "float(mv)"
                };
                if is_cs {
                    format!(
                        "struct Packet {{ float4 col; uint tag; }};
                        {ms_decl}
                        Buffer<float4> tb : register(t1);
                        ByteAddressBuffer rb : register(t2);
                        RWBuffer<uint> rwb : register(u0);
                        AppendStructuredBuffer<Packet> ap : register(u1);
                        ConsumeStructuredBuffer<Packet> co : register(u2);
                        RWByteAddressBuffer rwbab : register(u3);
                        [numthreads(8,1,1)] void Main(uint3 id : SV_DispatchThreadID) {{
                            int i = int(id.x); int s = int(id.x & 3u);
                            {elem} mv = {ms_load};
                            float2 sp = ms.GetSamplePosition(s);
                            float4 bv = tb[id.x];
                            Packet pk = rb.Load<Packet>(id.x * 32u);
                            Packet old = co.Consume();
                            pk.col += float4(bv.xy + sp, {ms_val}, old.col.w);
                            rwbab.Store<Packet>(id.x * 32u, pk);
                            ap.Append(pk);
                            uint prev = 0u;
                            InterlockedAdd(rwb[id.x], pk.tag, prev);
                        }}"
                    )
                } else {
                    format!(
                        "struct Packet {{ float4 col; uint tag; }};
                        {ms_decl}
                        Buffer<float4> tb : register(t1);
                        ByteAddressBuffer rb : register(t2);
                        RWByteAddressBuffer rwbab : register(u0);
                        float4 Main(float4 p : SV_Position) : SV_Target {{
                            int i = int(p.x); int s = int(p.y) & 3;
                            {elem} mv = {ms_load};
                            float2 sp = ms.GetSamplePosition(s);
                            float4 bv = tb.Load(i);
                            Packet pk = rb.Load<Packet>(uint(i) * 32u);
                            rwbab.Store<float4>(uint(i) * 16u, pk.col + bv);
                            return float4(pk.col.xy + sp, {ms_val}, 1.0f);
                        }}"
                    )
                }
            }
        };

        let _ = compile_and_check(&hlsl, "Main", target, &label);
    }
}
