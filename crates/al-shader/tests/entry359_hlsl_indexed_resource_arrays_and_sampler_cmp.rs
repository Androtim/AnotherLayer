//! Entry #359: Pure-Rust HLSL indexed resource array declarations, constant and dynamic indexing
//! (including `NonUniformResourceIndex(...)`), and method calls across `Texture2D`,
//! `Texture2DArray`, `TextureCube`, `Texture3D`, `SamplerState`, `SamplerComparisonState`,
//! `StructuredBuffer`, `RWStructuredBuffer`, `RWTexture2D`, `ByteAddressBuffer`, and
//! `RWByteAddressBuffer`, fixing the CactusViewer v2.3.0 `PSMain` blocker and auditing
//! `SampleCmp` / `SampleCmpLevelZero` / `SampleBias` / `SampleGrad` / `Gather*` through
//! DXBC -> SPIR-V -> `spv_opt`, plus 2,600 deterministic fuzz cases (strictly CPU-only).

use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_hlsl_to_dxbc, lower_dxbc_to_spirv, parse_dxbc_container, validate_spirv,
    DxbcBindingKind, HlslCompileOptions, Sm5Opcode, WaveTarget,
};

const OP_CAPABILITY: u16 = 17;
const OP_TYPE_ARRAY: u16 = 28;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_DECORATE: u16 = 71;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_ATOMIC_I_ADD: u16 = 234;

const CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
const CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING: u32 = 30;
const CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 31;
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;
const DEC_NON_UNIFORM: u32 = 5300;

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

fn compile_full(
    source: &str,
    entry: &str,
    target: &str,
    label: &str,
) -> (
    Vec<u32>,
    Vec<u32>,
    Vec<Sm5Opcode>,
    Vec<al_shader::DxbcSpirvBinding>,
) {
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
        .unwrap_or_else(|e| panic!("[{label}] lower_dxbc_to_spirv failed: {e:?}\n{source}"));

    validate_spirv(&spv.spirv.words)
        .unwrap_or_else(|e| panic!("[{label}] pre-opt validate_spirv failed: {e:?}\n{source}"));

    let (opt_words, _stats) = optimize_spirv_with_stats(spv.spirv.words.clone())
        .unwrap_or_else(|e| panic!("[{label}] spv_opt failed: {e:?}\n{source}"));

    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("[{label}] post-opt validate_spirv failed: {e:?}\n{source}"));

    (spv.spirv.words, opt_words, ops, spv.bindings)
}

fn spv_iter(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        assert!(
            wc >= 1 && i + wc <= words.len(),
            "malformed SPIR-V word count"
        );
        out.push((op, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn has_op(words: &[u32], op: u16) -> bool {
    spv_iter(words).iter().any(|(o, _)| *o == op)
}

fn has_cap(words: &[u32], cap: u32) -> bool {
    spv_iter(words)
        .iter()
        .any(|(o, ops)| *o == OP_CAPABILITY && ops.first() == Some(&cap))
}

fn has_dec(words: &[u32], dec: u32) -> bool {
    spv_iter(words)
        .iter()
        .any(|(o, ops)| *o == OP_DECORATE && ops.get(1) == Some(&dec))
}

#[test]
fn entry359_cactusviewer_v230_psmain_regression() {
    // Reproduces the CactusViewer.exe v2.3.0 PSMain pattern discovered in Entry #355.
    for max_textures in [16usize, 128usize] {
        for target in ["ps_5_0", "ps_5_1"] {
            let src = format!(
                r#"
                #define MAX_TEXTURES {max_textures}
                cbuffer Params : register(b0) {{
                    float4 tint;
                    uint tex_index;
                    uint3 pad;
                }};
                Texture2D<float4> textures[MAX_TEXTURES] : register(t1);
                SamplerState texture_sampler : register(s0);
                struct PSIn {{
                    float4 pos : SV_Position;
                    float2 uv : TEXCOORD0;
                }};
                float4 PSMain(PSIn input) : SV_Target {{
                    float4 base_col = textures[0].Sample(texture_sampler, input.uv);
                    return base_col * tint;
                }}
                "#
            );
            let (raw, opt, ops, _bindings) = compile_full(
                &src,
                "PSMain",
                target,
                &format!("cactusviewer_psmain_{max_textures}_{target}"),
            );
            assert!(ops.contains(&Sm5Opcode::Sample), "expected SM5 sample");
            assert!(has_op(&raw, OP_IMAGE_SAMPLE_IMPLICIT_LOD));
            assert!(has_op(&opt, OP_IMAGE_SAMPLE_IMPLICIT_LOD));
        }
    }

    // Dynamic and NonUniformResourceIndex variant of the same CactusViewer shader.
    let dyn_src = r#"
        #define MAX_TEXTURES 16
        cbuffer Params : register(b0) {
            float4 tint;
            uint tex_index;
            uint3 pad;
        };
        Texture2D<float4> textures[MAX_TEXTURES] : register(t1);
        SamplerState texture_sampler : register(s0);
        struct PSIn {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
            uint mat_id : TEXCOORD1;
        };
        float4 PSMain(PSIn input) : SV_Target {
            float4 a = textures[0].Sample(texture_sampler, input.uv);
            float4 b = textures[tex_index].Sample(texture_sampler, input.uv);
            float4 c = textures[NonUniformResourceIndex(input.mat_id)].Sample(texture_sampler, input.uv);
            return (a + b + c) * tint;
        }
    "#;
    let (raw, opt, ops, bindings) = compile_full(dyn_src, "PSMain", "ps_5_0", "cactusviewer_dyn");
    assert!(ops.contains(&Sm5Opcode::Sample));
    assert!(has_op(&raw, OP_TYPE_ARRAY));
    assert!(has_op(&raw, OP_ACCESS_CHAIN));
    assert!(has_op(&raw, OP_SAMPLED_IMAGE));
    assert!(has_cap(&raw, CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING));
    assert!(has_cap(&raw, CAP_SHADER_NON_UNIFORM));
    assert!(has_cap(&raw, CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
    assert!(has_dec(&raw, DEC_NON_UNIFORM));
    assert!(has_op(&opt, OP_IMAGE_SAMPLE_IMPLICIT_LOD));
    assert!(
        bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::TextureSrvArray && b.register == 1),
        "expected TextureSrvArray binding at t1: {bindings:?}"
    );
}

#[test]
fn entry359_texture_arrays_all_dims_and_sampling_methods() {
    let src = r#"
        cbuffer Params : register(b0) {
            uint idx;
            float lod;
            float bias;
            float cmp_ref;
        };
        Texture2D<float4> tex2d[4] : register(t0);
        Texture2DArray<float4> texArr[3] : register(t4);
        TextureCube<float4> texCube[2] : register(t7);
        Texture3D<float4> tex3d[2] : register(t9);
        SamplerState smp : register(s0);
        SamplerComparisonState cmpSmp : register(s1);

        struct PSIn {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
            float3 uvw : TEXCOORD1;
            uint nu_idx : TEXCOORD2;
        };

        float4 main(PSIn p) : SV_Target {
            uint i2 = NonUniformResourceIndex(p.nu_idx) & 3u;
            uint i1 = idx & 1u;
            uint iarr = idx % 3u;

            float4 c0 = tex2d[0].Sample(smp, p.uv);
            float4 c1 = tex2d[i2].SampleLevel(smp, p.uv, lod);
            float4 c2 = tex2d[NonUniformResourceIndex(idx)].SampleBias(smp, p.uv, bias);
            float4 c3 = tex2d[i2].SampleGrad(smp, p.uv, float2(0.01, 0.0), float2(0.0, 0.01));
            float s0 = tex2d[i2].SampleCmp(cmpSmp, p.uv, cmp_ref);
            float s1 = tex2d[i2].SampleCmpLevelZero(cmpSmp, p.uv, cmp_ref);
            float4 l0 = tex2d[i2].Load(int3(1, 2, 0));
            uint w = 0, h = 0, mips = 0;
            tex2d[i2].GetDimensions(0, w, h, mips);
            float4 g0 = tex2d[i2].Gather(smp, p.uv);
            float4 gr = tex2d[i2].GatherRed(smp, p.uv, int2(1, 0));
            float4 gg = tex2d[i2].GatherGreen(smp, p.uv);
            float4 gb = tex2d[i2].GatherBlue(smp, p.uv);
            float4 ga = tex2d[i2].GatherAlpha(smp, p.uv);
            float4 gc = tex2d[i2].GatherCmp(cmpSmp, p.uv, cmp_ref);

            float4 a0 = texArr[iarr].Sample(smp, p.uvw);
            float4 a1 = texArr[iarr].SampleLevel(smp, p.uvw, lod);
            float4 a2 = texArr[iarr].SampleBias(smp, p.uvw, bias);
            float4 a3 = texArr[iarr].SampleGrad(smp, p.uvw, float2(0.01, 0.0), float2(0.0, 0.01));
            float as0 = texArr[iarr].SampleCmp(cmpSmp, p.uvw, cmp_ref);
            float as1 = texArr[iarr].SampleCmpLevelZero(cmpSmp, p.uvw, cmp_ref);
            float4 al0 = texArr[iarr].Load(int4(1, 2, 0, 0));
            uint aw = 0, ah = 0, elems = 0;
            texArr[iarr].GetDimensions(aw, ah, elems);
            float4 ag = texArr[iarr].GatherRed(smp, p.uvw);

            float4 q0 = texCube[i1].Sample(smp, p.uvw);
            float4 q1 = texCube[i1].SampleLevel(smp, p.uvw, lod);
            float4 q2 = texCube[i1].SampleBias(smp, p.uvw, bias);
            float4 q3 = texCube[i1].SampleGrad(smp, p.uvw, p.uvw * 0.01, p.uvw * 0.02);
            float qs0 = texCube[i1].SampleCmp(cmpSmp, p.uvw, cmp_ref);
            float qs1 = texCube[i1].SampleCmpLevelZero(cmpSmp, p.uvw, cmp_ref);
            float4 qg = texCube[i1].GatherAlpha(smp, p.uvw);

            float4 v0 = tex3d[i1].Sample(smp, p.uvw);
            float4 v1 = tex3d[i1].SampleLevel(smp, p.uvw, lod);
            float4 v2 = tex3d[i1].SampleBias(smp, p.uvw, bias);
            float4 v3 = tex3d[i1].SampleGrad(smp, p.uvw, p.uvw * 0.01, p.uvw * 0.02);
            float4 vl0 = tex3d[i1].Load(int4(1, 2, 3, 0));
            uint vw = 0, vh = 0, vd = 0;
            tex3d[i1].GetDimensions(vw, vh, vd);

            float dims = float(w + h + mips + aw + ah + elems + vw + vh + vd) * 0.001;
            return c0 + c1 + c2 + c3 + l0 + g0 + gr + gg + gb + ga + gc
                 + a0 + a1 + a2 + a3 + al0 + ag
                 + q0 + q1 + q2 + q3 + qg
                 + v0 + v1 + v2 + v3 + vl0
                 + float4(s0, s1, as0 + as1, qs0 + qs1) + dims;
        }
    "#;
    let (_raw, opt, ops, _bindings) = compile_full(src, "main", "ps_5_1", "all_tex_arrays");
    for expected in [
        Sm5Opcode::Sample,
        Sm5Opcode::SampleL,
        Sm5Opcode::SampleB,
        Sm5Opcode::SampleD,
        Sm5Opcode::SampleC,
        Sm5Opcode::SampleCLz,
        Sm5Opcode::Ld,
        Sm5Opcode::Resinfo,
        Sm5Opcode::Gather4,
        Sm5Opcode::Gather4C,
    ] {
        assert!(ops.contains(&expected), "missing SM5 opcode {expected:?}");
    }
    for spv_op in [
        OP_TYPE_ARRAY,
        OP_ACCESS_CHAIN,
        OP_IMAGE_SAMPLE_IMPLICIT_LOD,
        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
        OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
        OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
        OP_IMAGE_FETCH,
        OP_IMAGE_GATHER,
        OP_IMAGE_DREF_GATHER,
    ] {
        assert!(
            has_op(&opt, spv_op),
            "missing SPIR-V opcode {spv_op} post-opt"
        );
    }
    assert!(has_cap(&opt, CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING));
    assert!(has_cap(&opt, CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
    assert!(has_cap(&opt, CAP_SHADER_NON_UNIFORM));
    assert!(has_dec(&opt, DEC_NON_UNIFORM));
}

#[test]
fn entry359_sampler_and_sampler_cmp_arrays_audit() {
    let ps_src = r#"
        cbuffer Params : register(b0) {
            uint t_idx;
            uint s_idx;
            float cmp_ref;
            float bias;
        };
        Texture2D<float4> tex[4] : register(t0);
        SamplerState lin_smps[4] : register(s0);
        SamplerComparisonState cmp_smps[4] : register(s4);
        struct PSIn {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
            int2 dyn_off : TEXCOORD1;
        };
        float4 main(PSIn p) : SV_Target {
            uint ti = NonUniformResourceIndex(t_idx);
            uint si = NonUniformResourceIndex(s_idx);
            float4 a = tex[ti].Sample(lin_smps[si], p.uv);
            float4 b = tex[ti].SampleBias(lin_smps[0], p.uv, bias);
            float4 c = tex[ti].SampleGrad(lin_smps[si], p.uv, float2(0.01, 0.0), float2(0.0, 0.01));
            float d0 = tex[ti].SampleCmp(cmp_smps[0], p.uv, cmp_ref);
            float d1 = tex[ti].SampleCmp(cmp_smps[si], p.uv, cmp_ref);
            float d2 = tex[ti].SampleCmpLevelZero(cmp_smps[si], p.uv, cmp_ref);
            float4 g0 = tex[ti].GatherGreen(lin_smps[si], p.uv, p.dyn_off);
            float4 gc0 = tex[ti].GatherCmp(cmp_smps[si], p.uv, cmp_ref, int2(1, 0));
            float4 gc1 = tex[ti].GatherCmp(cmp_smps[si], p.uv, cmp_ref, p.dyn_off);
            return a + b + c + g0 + gc0 + gc1 + float4(d0, d1, d2, 1.0);
        }
    "#;
    let (_raw, opt, ops, bindings) = compile_full(ps_src, "main", "ps_5_0", "sampler_cmp_audit_ps");
    assert!(ops.contains(&Sm5Opcode::SampleC));
    assert!(ops.contains(&Sm5Opcode::SampleCLz));
    assert!(ops.contains(&Sm5Opcode::SampleB));
    assert!(ops.contains(&Sm5Opcode::SampleD));
    assert!(ops.contains(&Sm5Opcode::Gather4Po));
    assert!(ops.contains(&Sm5Opcode::Gather4C));
    assert!(ops.contains(&Sm5Opcode::Gather4PoC));
    assert!(has_op(&opt, OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD));
    assert!(has_op(&opt, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
    assert!(has_op(&opt, OP_IMAGE_GATHER));
    assert!(has_op(&opt, OP_IMAGE_DREF_GATHER));
    assert!(has_dec(&opt, DEC_NON_UNIFORM));
    assert!(bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::BindlessSamplerArray));
    assert!(bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::TextureSrvArray));

    // Also verify SampleCmpLevelZero in compute shader.
    let cs_src = r#"
        Texture2D<float4> shadows[4] : register(t0);
        SamplerComparisonState cmp_smps[2] : register(s0);
        RWStructuredBuffer<float> out_buf : register(u0);
        [numthreads(8, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            uint k = NonUniformResourceIndex(tid.x & 3u);
            float v = shadows[k].SampleCmpLevelZero(cmp_smps[tid.x & 1u], float2(0.25, 0.75), 0.5);
            out_buf[tid.x] = v;
        }
    "#;
    let (_raw_cs, opt_cs, ops_cs, _) =
        compile_full(cs_src, "main", "cs_5_0", "sampler_cmp_audit_cs");
    assert!(ops_cs.contains(&Sm5Opcode::SampleCLz));
    assert!(has_op(&opt_cs, OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
}

#[test]
fn entry359_buffer_and_uav_arrays_load_store_dims_atomics() {
    let cs_src = r#"
        struct Elem {
            uint val;
            float weight;
        };
        StructuredBuffer<Elem> sbufs[3] : register(t0);
        ByteAddressBuffer babs[2] : register(t3);
        RWStructuredBuffer<Elem> rwsbufs[3] : register(u0);
        RWTexture2D<uint> rwtex_u[2] : register(u3);
        RWTexture2D<float4> rwtex_f[2] : register(u5);
        RWByteAddressBuffer rwbabs[2] : register(u7);

        [numthreads(8, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            uint k = NonUniformResourceIndex(tid.x % 3u);
            uint b = NonUniformResourceIndex(tid.x & 1u);
            uint i = tid.x;

            // StructuredBuffer array: subscript, field fast path, Load, GetDimensions
            Elem e0 = sbufs[0][i];
            float w1 = sbufs[k][i].weight;
            Elem e2 = sbufs[k].Load(i);
            uint scount = 0, sstride = 0;
            sbufs[k].GetDimensions(scount, sstride);

            // ByteAddressBuffer array: Load/Load2/Load3/Load4, GetDimensions
            uint r1 = babs[b].Load(i * 16);
            uint2 r2 = babs[b].Load2(i * 16);
            uint3 r3 = babs[b].Load3(i * 16);
            uint4 r4 = babs[b].Load4(i * 16);
            uint bdim = 0;
            babs[b].GetDimensions(bdim);

            // RWStructuredBuffer array: subscript write, field write, compound op, Load, GetDimensions, atomics
            rwsbufs[k][i].val = e0.val + e2.val + r1 + r2.x + r3.y + r4.z + scount + bdim;
            rwsbufs[k][i].weight = w1 + sstride;
            rwsbufs[0][i].val += 1u;
            uint prev = 0;
            InterlockedAdd(rwsbufs[k][i].val, 2u, prev);
            uint rwsc = 0, rwss = 0;
            rwsbufs[k].GetDimensions(rwsc, rwss);

            // RWTexture2D arrays: subscript read/write, Load, GetDimensions, atomics
            int2 coord = int2(i, 0);
            uint tu = rwtex_u[b][coord];
            rwtex_u[b][coord] = tu + prev + rwsc + rwss;
            InterlockedAdd(rwtex_u[b][coord], 1u);
            float4 tf = rwtex_f[b].Load(coord);
            rwtex_f[b][coord] = tf + float4(w1, 0.0, 0.0, 1.0);
            uint tw = 0, th = 0;
            rwtex_f[b].GetDimensions(tw, th);

            // RWByteAddressBuffer array: Store/Store2/Store3/Store4, Load, GetDimensions, Interlocked*
            rwbabs[b].Store(i * 16, tw + th);
            rwbabs[b].Store2(i * 16, r2);
            rwbabs[b].Store3(i * 16, r3);
            rwbabs[b].Store4(i * 16, r4);
            uint bp = 0;
            rwbabs[b].InterlockedAdd(i * 16, 4u, bp);
            rwbabs[b].InterlockedCompareExchange(i * 16, bp, 9u, bp);
            uint rwbdim = 0;
            rwbabs[b].GetDimensions(rwbdim);
            rwsbufs[k][i].val = rwbdim + bp;
        }
    "#;
    let (_raw, opt, ops, _bindings) = compile_full(cs_src, "main", "cs_5_0", "buf_uav_arrays");
    for expected in [
        Sm5Opcode::LdStructured,
        Sm5Opcode::StoreStructured,
        Sm5Opcode::LdRaw,
        Sm5Opcode::StoreRaw,
        Sm5Opcode::LdUavTyped,
        Sm5Opcode::StoreUavTyped,
        Sm5Opcode::Bufinfo,
        Sm5Opcode::Resinfo,
        Sm5Opcode::ImmAtomicIadd,
        Sm5Opcode::AtomicIadd,
        Sm5Opcode::ImmAtomicCmpExch,
    ] {
        assert!(ops.contains(&expected), "missing SM5 opcode {expected:?}");
    }
    assert!(has_op(&opt, OP_TYPE_ARRAY));
    assert!(has_op(&opt, OP_ARRAY_LENGTH));
    assert!(has_op(&opt, OP_IMAGE_READ));
    assert!(has_op(&opt, OP_IMAGE_WRITE));
    assert!(has_op(&opt, OP_ATOMIC_I_ADD));
    assert!(has_cap(&opt, CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING));
    assert!(has_cap(&opt, CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
    assert!(has_cap(&opt, CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING));
    assert!(has_cap(&opt, CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
    assert!(has_dec(&opt, DEC_NON_UNIFORM));
}

#[test]
fn entry359_bounds_and_error_diagnostics() {
    let oob_cases = [
        (
            "Texture2D<float4> texs[4] : register(t0); SamplerState s : register(s0);
             float4 main(float2 uv : TEXCOORD0) : SV_Target { return texs[4].Sample(s, uv); }",
            "X3504",
        ),
        (
            "Texture2D<float4> texs[4] : register(t0); SamplerState s : register(s0);
             float4 main(float2 uv : TEXCOORD0) : SV_Target { return texs[-1].Sample(s, uv); }",
            "X3504",
        ),
        (
            "Texture2D<float4> t : register(t0); SamplerState smps[2] : register(s0);
             float4 main(float2 uv : TEXCOORD0) : SV_Target { return t.Sample(smps[2], uv); }",
            "X3504",
        ),
        (
            "Texture2D<float4> single_tex : register(t0); SamplerState s : register(s0);
             float4 main(float2 uv : TEXCOORD0) : SV_Target { return single_tex[0].Sample(s, uv); }",
            "X3000",
        ),
    ];
    for (src, code) in oob_cases {
        let err = compile_hlsl_to_dxbc(
            src,
            &HlslCompileOptions {
                source_name: "diag.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect_err("expected compile diagnostic");
        assert!(
            err.to_string().contains(code),
            "expected diagnostic {code}, got: {err}"
        );
    }

    // Large array with high constant index & standalone NonUniformResourceIndex variable.
    let large_src = r#"
        cbuffer C : register(b0) { uint raw_i; uint3 pad; };
        Texture2D<float4> textures[128] : register(t1);
        SamplerState smp : register(s0);
        float4 main(float2 uv : TEXCOORD0) : SV_Target {
            uint k = NonUniformResourceIndex(raw_i);
            return textures[0].Sample(smp, uv) + textures[99].Sample(smp, uv) + textures[k].Sample(smp, uv);
        }
    "#;
    let (_raw, opt, ops, _bindings) = compile_full(large_src, "main", "ps_5_0", "large_const_idx");
    assert!(ops.contains(&Sm5Opcode::Sample));
    assert!(has_op(&opt, OP_TYPE_ARRAY));
    assert!(has_dec(&opt, DEC_NON_UNIFORM));
}

#[test]
fn entry359_deterministic_fuzz_2600_indexed_resources_and_sampler_cmp() {
    let mut rng = Rng(0xE359_54A0_1234_ABCD);
    let array_lens = [1usize, 2, 3, 4, 8, 16, 64, 128];
    let ps_targets = ["ps_5_0", "ps_5_1"];
    let cs_targets = ["cs_5_0", "cs_5_1"];
    let gather_methods = [
        "Gather",
        "GatherRed",
        "GatherGreen",
        "GatherBlue",
        "GatherAlpha",
    ];
    let interlocked_ops = [
        "InterlockedAdd",
        "InterlockedAnd",
        "InterlockedOr",
        "InterlockedXor",
        "InterlockedMin",
        "InterlockedMax",
    ];

    for case_idx in 0..2600usize {
        let len = *rng.pick(&array_lens);
        let const_idx = rng.range(0, len);
        let idx_mode = rng.range(0, 4);
        let idx_expr = match idx_mode {
            0 => format!("{const_idx}"),
            1 => "dyn_i".to_string(),
            2 => "NonUniformResourceIndex(dyn_i)".to_string(),
            _ => format!("NonUniformResourceIndex(dyn_i & {}u)", (len - 1).min(7)),
        };

        let kind = case_idx % 10;
        let label = format!("fuzz359_{case_idx}_k{kind}");
        let (src, target) = match kind {
            // 0: Texture2D array sample / bias / grad / level / cmp / cmplz / load / gather / dims
            0 => {
                let target = *rng.pick(&ps_targets);
                let use_samp_arr = (rng.next_u64() & 1) != 0;
                let s_decl = if use_samp_arr {
                    "SamplerState smp[4] : register(s0); SamplerComparisonState csmp[4] : register(s4);"
                } else {
                    "SamplerState smp : register(s0); SamplerComparisonState csmp : register(s1);"
                };
                let s_ref = if use_samp_arr { "smp[s_idx]" } else { "smp" };
                let cs_ref = if use_samp_arr { "csmp[s_idx]" } else { "csmp" };
                let op = rng.range(0, 9);
                let body = match op {
                    0 => format!("return tex[{idx_expr}].Sample({s_ref}, uv);"),
                    1 => format!("return tex[{idx_expr}].SampleLevel({s_ref}, uv, lod);"),
                    2 => format!("return tex[{idx_expr}].SampleBias({s_ref}, uv, bias);"),
                    3 => format!("return tex[{idx_expr}].SampleGrad({s_ref}, uv, float2(0.01, 0.0), float2(0.0, 0.01));"),
                    4 => format!("float c = tex[{idx_expr}].SampleCmp({cs_ref}, uv, cref); return float4(c, c, c, 1.0);"),
                    5 => format!("float c = tex[{idx_expr}].SampleCmpLevelZero({cs_ref}, uv, cref); return float4(c, c, c, 1.0);"),
                    6 => format!("return tex[{idx_expr}].Load(int3(int2(uv * 16.0), 0));"),
                    7 => {
                        let gm = *rng.pick(&gather_methods);
                        format!("return tex[{idx_expr}].{gm}({s_ref}, uv);")
                    }
                    _ => format!(
                        "uint w = 0, h = 0; tex[{idx_expr}].GetDimensions(w, h); return float4(float(w), float(h), 0.0, 1.0);"
                    ),
                };
                let s = format!(
                    "cbuffer C : register(b0) {{ uint dyn_i; uint s_idx; float lod; float bias; float cref; float3 pad; }};\n\
                     Texture2D<float4> tex[{len}] : register(t1);\n{s_decl}\n\
                     float4 main(float2 uv : TEXCOORD0) : SV_Target {{ {body} }}"
                );
                (s, target)
            }
            // 1: Texture2DArray array
            1 => {
                let target = *rng.pick(&ps_targets);
                let op = rng.range(0, 7);
                let body = match op {
                    0 => format!("return tex[{idx_expr}].Sample(smp, uvw);"),
                    1 => format!("return tex[{idx_expr}].SampleLevel(smp, uvw, lod);"),
                    2 => format!("return tex[{idx_expr}].SampleBias(smp, uvw, bias);"),
                    3 => format!("return tex[{idx_expr}].SampleGrad(smp, uvw, float2(0.01, 0.0), float2(0.0, 0.01));"),
                    4 => format!("float c = tex[{idx_expr}].SampleCmp(csmp, uvw, cref); return float4(c, c, c, 1.0);"),
                    5 => format!("return tex[{idx_expr}].Load(int4(1, 2, 0, 0));"),
                    _ => format!("return tex[{idx_expr}].GatherRed(smp, uvw);"),
                };
                let s = format!(
                    "cbuffer C : register(b0) {{ uint dyn_i; float lod; float bias; float cref; }};\n\
                     Texture2DArray<float4> tex[{len}] : register(t0);\n\
                     SamplerState smp : register(s0); SamplerComparisonState csmp : register(s1);\n\
                     float4 main(float3 uvw : TEXCOORD0) : SV_Target {{ {body} }}"
                );
                (s, target)
            }
            // 2: TextureCube array
            2 => {
                let target = *rng.pick(&ps_targets);
                let op = rng.range(0, 6);
                let body = match op {
                    0 => format!("return tex[{idx_expr}].Sample(smp, dir);"),
                    1 => format!("return tex[{idx_expr}].SampleLevel(smp, dir, lod);"),
                    2 => format!("return tex[{idx_expr}].SampleBias(smp, dir, bias);"),
                    3 => format!("return tex[{idx_expr}].SampleGrad(smp, dir, dir * 0.01, dir * 0.02);"),
                    4 => format!("float c = tex[{idx_expr}].SampleCmpLevelZero(csmp, dir, cref); return float4(c, c, c, 1.0);"),
                    _ => format!("return tex[{idx_expr}].GatherCmp(csmp, dir, cref);"),
                };
                let s = format!(
                    "cbuffer C : register(b0) {{ uint dyn_i; float lod; float bias; float cref; }};\n\
                     TextureCube<float4> tex[{len}] : register(t0);\n\
                     SamplerState smp : register(s0); SamplerComparisonState csmp : register(s1);\n\
                     float4 main(float3 dir : TEXCOORD0) : SV_Target {{ {body} }}"
                );
                (s, target)
            }
            // 3: Texture3D array
            3 => {
                let target = *rng.pick(&ps_targets);
                let op = rng.range(0, 6);
                let body = match op {
                    0 => format!("return tex[{idx_expr}].Sample(smp, uvw);"),
                    1 => format!("return tex[{idx_expr}].SampleLevel(smp, uvw, lod);"),
                    2 => format!("return tex[{idx_expr}].SampleBias(smp, uvw, bias);"),
                    3 => format!("return tex[{idx_expr}].SampleGrad(smp, uvw, uvw * 0.01, uvw * 0.02);"),
                    4 => format!("return tex[{idx_expr}].Load(int4(1, 2, 3, 0));"),
                    _ => format!(
                        "uint w = 0, h = 0, d = 0; tex[{idx_expr}].GetDimensions(w, h, d); return float4(w, h, d, 1.0);"
                    ),
                };
                let s = format!(
                    "cbuffer C : register(b0) {{ uint dyn_i; float lod; float bias; float pad; }};\n\
                     Texture3D<float4> tex[{len}] : register(t0);\nSamplerState smp : register(s0);\n\
                     float4 main(float3 uvw : TEXCOORD0) : SV_Target {{ {body} }}"
                );
                (s, target)
            }
            // 4: SamplerComparisonState array with SampleCmp / GatherCmp (dynamic and const offset)
            4 => {
                let target = *rng.pick(&ps_targets);
                let op = rng.range(0, 4);
                let body = match op {
                    0 => format!("float c = tex.SampleCmp(csmp[{idx_expr}], uv, cref); return float4(c, c, c, 1.0);"),
                    1 => format!("float c = tex.SampleCmpLevelZero(csmp[{idx_expr}], uv, cref); return float4(c, c, c, 1.0);"),
                    2 => format!("return tex.GatherCmp(csmp[{idx_expr}], uv, cref, int2(1, 0));"),
                    _ => format!("return tex.GatherCmp(csmp[{idx_expr}], uv, cref, off);"),
                };
                let s = format!(
                    "cbuffer C : register(b0) {{ uint dyn_i; float cref; int2 off; }};\n\
                     Texture2D<float4> tex : register(t0);\n\
                     SamplerComparisonState csmp[{len}] : register(s0);\n\
                     float4 main(float2 uv : TEXCOORD0) : SV_Target {{ {body} }}"
                );
                (s, target)
            }
            // 5: StructuredBuffer array
            5 => {
                let target = *rng.pick(&cs_targets);
                let op = rng.range(0, 4);
                let body = match op {
                    0 => format!("Elem e = bufs[{idx_expr}][tid.x]; out_b[tid.x] = e.a + e.b;"),
                    1 => format!("out_b[tid.x] = bufs[{idx_expr}][tid.x].b;"),
                    2 => format!("Elem e = bufs[{idx_expr}].Load(tid.x); out_b[tid.x] = e.a;"),
                    _ => format!("uint cnt = 0, st = 0; bufs[{idx_expr}].GetDimensions(cnt, st); out_b[tid.x] = cnt + st;"),
                };
                let s = format!(
                    "struct Elem {{ uint a; uint b; }};\n\
                     cbuffer C : register(b0) {{ uint dyn_i; uint3 pad; }};\n\
                     StructuredBuffer<Elem> bufs[{len}] : register(t0);\n\
                     RWStructuredBuffer<uint> out_b : register(u0);\n\
                     [numthreads(8, 1, 1)] void main(uint3 tid : SV_DispatchThreadID) {{ {body} }}"
                );
                (s, target)
            }
            // 6: RWStructuredBuffer array (subscript, compound, Load, GetDimensions, Interlocked*)
            6 => {
                let target = *rng.pick(&cs_targets);
                let op = rng.range(0, 5);
                let body = match op {
                    0 => format!("rwbufs[{idx_expr}][tid.x].a = tid.x;"),
                    1 => format!("rwbufs[{idx_expr}][tid.x].a += 3u;"),
                    2 => format!("Elem e = rwbufs[{idx_expr}].Load(tid.x); rwbufs[{idx_expr}][tid.x].b = e.a;"),
                    3 => format!("uint cnt = 0, st = 0; rwbufs[{idx_expr}].GetDimensions(cnt, st); rwbufs[{idx_expr}][tid.x].a = cnt + st;"),
                    _ => {
                        let iop = *rng.pick(&interlocked_ops);
                        format!("uint prev = 0; {iop}(rwbufs[{idx_expr}][tid.x].a, 1u, prev); rwbufs[{idx_expr}][tid.x].b = prev;")
                    }
                };
                let s = format!(
                    "struct Elem {{ uint a; uint b; }};\n\
                     cbuffer C : register(b0) {{ uint dyn_i; uint3 pad; }};\n\
                     RWStructuredBuffer<Elem> rwbufs[{len}] : register(u0);\n\
                     [numthreads(8, 1, 1)] void main(uint3 tid : SV_DispatchThreadID) {{ {body} }}"
                );
                (s, target)
            }
            // 7: RWTexture2D array (subscript read/write, Load, GetDimensions, Interlocked*)
            7 => {
                let target = *rng.pick(&cs_targets);
                let op = rng.range(0, 5);
                let body = match op {
                    0 => format!("uint v = rwtex[{idx_expr}][int2(tid.xy)]; rwtex[{idx_expr}][int2(tid.xy)] = v + 1u;"),
                    1 => format!("uint v = rwtex[{idx_expr}].Load(int2(tid.xy)); rwtex[{idx_expr}][int2(tid.xy)] = v;"),
                    2 => format!("uint w = 0, h = 0; rwtex[{idx_expr}].GetDimensions(w, h); rwtex[{idx_expr}][int2(tid.xy)] = w + h;"),
                    3 => format!("rwtex[{idx_expr}][int2(tid.xy)] += 2u;"),
                    _ => {
                        let iop = *rng.pick(&interlocked_ops);
                        format!("{iop}(rwtex[{idx_expr}][int2(tid.xy)], 1u);")
                    }
                };
                let s = format!(
                    "cbuffer C : register(b0) {{ uint dyn_i; uint3 pad; }};\n\
                     RWTexture2D<uint> rwtex[{len}] : register(u0);\n\
                     [numthreads(8, 1, 1)] void main(uint3 tid : SV_DispatchThreadID) {{ {body} }}"
                );
                (s, target)
            }
            // 8: ByteAddressBuffer array
            8 => {
                let target = *rng.pick(&cs_targets);
                let op = rng.range(0, 5);
                let body = match op {
                    0 => format!("out_b[tid.x] = babs[{idx_expr}].Load(tid.x * 16);"),
                    1 => format!("out_b[tid.x] = babs[{idx_expr}].Load2(tid.x * 16).y;"),
                    2 => format!("out_b[tid.x] = babs[{idx_expr}].Load3(tid.x * 16).z;"),
                    3 => format!("out_b[tid.x] = babs[{idx_expr}].Load4(tid.x * 16).w;"),
                    _ => format!(
                        "uint sz = 0; babs[{idx_expr}].GetDimensions(sz); out_b[tid.x] = sz;"
                    ),
                };
                let s = format!(
                    "cbuffer C : register(b0) {{ uint dyn_i; uint3 pad; }};\n\
                     ByteAddressBuffer babs[{len}] : register(t0);\n\
                     RWStructuredBuffer<uint> out_b : register(u0);\n\
                     [numthreads(8, 1, 1)] void main(uint3 tid : SV_DispatchThreadID) {{ {body} }}"
                );
                (s, target)
            }
            // 9: RWByteAddressBuffer array
            _ => {
                let target = *rng.pick(&cs_targets);
                let op = rng.range(0, 6);
                let body = match op {
                    0 => format!("rwbabs[{idx_expr}].Store(tid.x * 16, tid.x);"),
                    1 => format!("rwbabs[{idx_expr}].Store2(tid.x * 16, uint2(tid.x, 1u));"),
                    2 => format!("rwbabs[{idx_expr}].Store3(tid.x * 16, uint3(tid.x, 1u, 2u));"),
                    3 => format!("rwbabs[{idx_expr}].Store4(tid.x * 16, uint4(tid.x, 1u, 2u, 3u));"),
                    4 => format!("uint sz = 0; rwbabs[{idx_expr}].GetDimensions(sz); rwbabs[{idx_expr}].Store(tid.x * 4, sz);"),
                    _ => {
                        let iop = *rng.pick(&interlocked_ops);
                        format!("uint prev = 0; rwbabs[{idx_expr}].{iop}(tid.x * 4, 1u, prev);")
                    }
                };
                let s = format!(
                    "cbuffer C : register(b0) {{ uint dyn_i; uint3 pad; }};\n\
                     RWByteAddressBuffer rwbabs[{len}] : register(u0);\n\
                     [numthreads(8, 1, 1)] void main(uint3 tid : SV_DispatchThreadID) {{ {body} }}"
                );
                (s, target)
            }
        };

        let (_raw, _opt, _ops, _bindings) = compile_full(&src, "main", target, &label);
    }
}
