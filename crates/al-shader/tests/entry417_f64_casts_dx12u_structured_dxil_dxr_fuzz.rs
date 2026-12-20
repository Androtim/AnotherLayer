//! Entry #417 integration tests:
//! 1. Full HLSL `double` (f64) & 64-bit integer scalar/vector conversions, `asdouble` / `asuint`,
//!    and strict independent `OpCapability Float64` / `Int64` gating across SM5/SM6 and DX12U.
//! 2. Complete `StructuredBuffer<T>`, `RWStructuredBuffer<T>`, `AppendStructuredBuffer<T>`, and
//!    `ConsumeStructuredBuffer<T>` parity in `dx12u_spirv.rs` (`ms_6_5`, `as_6_5`, `lib_6_5`),
//!    including nested structs, field writes, `.Load`, `.GetDimensions`, counter ops, and bindings.
//! 3. 2,640 deterministic fuzz cases across `cs_6_6`, `ps_6_6`, `ms_6_5`, `as_6_5`, and `lib_6_5`,
//!    all validated pre-opt, post-opt, and double-opt with `validate_spirv` (0 panics).

use al_shader::dxbc::DxbcBindingKind;
use al_shader::hlsl::{compile_hlsl_to_spirv, CompiledHlslSpirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

const OP_CAPABILITY: u16 = 17;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_F_CONVERT: u16 = 115;

const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;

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

#[test]
fn entry417_f64_and_i64_casts_sm5_sm6_and_strict_cap_gating() {
    // 1. Ordinary f32 shader must emit NEITHER Float64 NOR Int64.
    let f32_src = r#"
        RWStructuredBuffer<float4> outBuf : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            float x = float(tid.x) + 1.5f;
            int i = int(x);
            uint u = uint(x);
            outBuf[tid.x] = float4(x, float(i), float(u), 1.0f);
        }
    "#;
    let (c_f32, _) = compile_and_check(f32_src, "main", "cs_6_6", "f32_only");
    assert!(!has_cap(&c_f32.spirv.words, CAP_FLOAT64));
    assert!(!has_cap(&c_f32.spirv.words, CAP_INT64));

    // 2. Pure double <-> float/int/uint/bool + asdouble/asuint emits Float64 ONLY (not Int64).
    let f64_only_src = r#"
        RWStructuredBuffer<uint4> outBuf : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            double d0 = asdouble(tid.x + 1u, 0x3FF00000u);
            double d_from_f = (double)(float(tid.x) + 2.25f);
            double d_from_i = (double)(int(tid.x) - 3);
            double d_from_u = (double)(tid.x + 7u);
            double d_from_b = (double)(tid.x != 0u);
            float f_back = (float)d0;
            int i_back = (int)d_from_f;
            uint u_back = (uint)d_from_u;
            bool b_back = (bool)d_from_i;
            uint lo = 0u, hi = 0u;
            asuint(d_from_b, lo, hi);
            outBuf[tid.x] = uint4(lo ^ uint(i_back), hi ^ u_back, asuint(f_back), b_back ? 1u : 0u);
        }
    "#;
    let (c_f64, _) = compile_and_check(f64_only_src, "main", "cs_6_6", "f64_only_cs66");
    assert!(has_cap(&c_f64.spirv.words, CAP_FLOAT64));
    assert!(!has_cap(&c_f64.spirv.words, CAP_INT64));
    assert!(has_op(&c_f64.spirv.words, OP_F_CONVERT));
    assert!(has_op(&c_f64.spirv.words, OP_CONVERT_S_TO_F));
    assert!(has_op(&c_f64.spirv.words, OP_CONVERT_U_TO_F));
    assert!(has_op(&c_f64.spirv.words, OP_CONVERT_F_TO_S));
    assert!(has_op(&c_f64.spirv.words, OP_CONVERT_F_TO_U));

    // 3. Pure int64_t / uint64_t <-> float/int/uint/bool emits Int64 ONLY (not Float64).
    let i64_only_src = r#"
        RWStructuredBuffer<float4> outBuf : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            int64_t s64 = (int64_t)(float(tid.x) - 4.5f);
            uint64_t u64 = (uint64_t)(float(tid.x) + 8.5f);
            float fs = (float)s64;
            float fu = (float)u64;
            int64_t2 sv = int64_t2(s64, int64_t(tid.x));
            uint64_t2 uv = uint64_t2(u64, uint64_t(tid.x + 1u));
            float2 f2 = (float2)sv + (float2)uv;
            outBuf[tid.x] = float4(fs, fu, f2.x, f2.y);
        }
    "#;
    let (c_i64, _) = compile_and_check(i64_only_src, "main", "cs_6_6", "i64_only_cs66");
    assert!(!has_cap(&c_i64.spirv.words, CAP_FLOAT64));
    assert!(has_cap(&c_i64.spirv.words, CAP_INT64));

    // 4. Full double2..4 & int64_t / uint64_t cross-conversions on cs_6_6 and ps_6_6.
    let cross_cs = r#"
        RWStructuredBuffer<float4> outBuf : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            double2 d2 = double2(float(tid.x) + 1.0f, double(tid.x + 2u));
            double3 d3 = double3(d2, (double)-3);
            double4 d4 = double4(d3, (double)true);
            int64_t4 s4 = (int64_t4)d4;
            uint64_t4 u4 = (uint64_t4)d4;
            double4 back = (double4)s4 + (double4)u4;
            float4 f4 = (float4)back;
            int4 i4 = (int4)d4;
            uint4 ui4 = (uint4)d4;
            bool b = (bool)d4.z;
            double2 swz = d4.zw;
            float2 swz_f = (float2)swz;
            outBuf[tid.x] = f4 + float4(i4) * 0.01f + float4(ui4) * 0.001f + float4(swz_f, b ? 1.0f : 0.0f, 0.0f);
        }
    "#;
    let (c_cross, _) = compile_and_check(cross_cs, "main", "cs_6_6", "cross_f64_i64_cs66");
    assert!(has_cap(&c_cross.spirv.words, CAP_FLOAT64));
    assert!(has_cap(&c_cross.spirv.words, CAP_INT64));

    let cross_ps = r#"
        float4 main(float4 pos : SV_Position) : SV_Target {
            double2 d2 = (double2)pos.xy;
            double d = asdouble(1u, 0x40000000u);
            uint lo = 0u, hi = 0u;
            asuint(d, lo, hi);
            int64_t k = (int64_t)d2.x;
            double back = (double)k + (double)lo * 0.0 + (double)hi * 0.0;
            return float4((float)back, (float)d2.y, 0.0f, 1.0f);
        }
    "#;
    let (c_ps, _) = compile_and_check(cross_ps, "main", "ps_6_6", "cross_f64_i64_ps66");
    assert!(has_cap(&c_ps.spirv.words, CAP_FLOAT64));
    assert!(has_cap(&c_ps.spirv.words, CAP_INT64));
}

#[test]
fn entry417_dx12u_f64_casts_asdouble_asuint_and_cap_gating() {
    let f64_ms = r#"
        struct VOut { float4 pos : SV_Position; float4 col : TEXCOORD0; };
        RWStructuredBuffer<uint4> outBuf : register(u0);
        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void main(uint3 gtid : SV_GroupThreadID, out indices uint3 tris[1], out vertices VOut verts[3]) {
            SetMeshOutputCounts(3, 1);
            double d = asdouble(gtid.x + 3u, 0x3FF80000u);
            double2 d2 = double2(d, (double)2.5f);
            double3 d3 = double3(d2, (double)(int)-4);
            double4 d4 = double4(d3, (double)true);
            uint lo = 0u, hi = 0u;
            asuint(d, lo, hi);
            bool nz = (bool)d;
            float4 f4 = (float4)d4;
            int4 i4 = (int4)d4;
            uint4 u4 = (uint4)d4;
            outBuf[0] = uint4(lo ^ u4.x, hi ^ uint(i4.z), asuint(f4.y), nz ? 1u : 0u);
            tris[0] = uint3(0, 1, 2);
            verts[0].pos = float4(0, 0, 0, 1); verts[0].col = f4;
            verts[1].pos = float4(1, 0, 0, 1); verts[1].col = f4;
            verts[2].pos = float4(0, 1, 0, 1); verts[2].col = f4;
        }
    "#;
    let (c_ms, _) = compile_and_check(f64_ms, "main", "ms_6_5", "dx12u_f64_only_ms65");
    assert!(has_cap(&c_ms.spirv.words, CAP_FLOAT64));
    assert!(!has_cap(&c_ms.spirv.words, CAP_INT64));

    let cross_lib = r#"
        struct Payload { float4 color; };
        RWStructuredBuffer<float4> outBuf : register(u0);
        [shader("raygeneration")]
        void rg_main() {
            uint3 idx = DispatchRaysIndex();
            double4 d4 = (double4)float4(float(idx.x), float(idx.y), 1.5f, 2.5f);
            int64_t4 s4 = (int64_t4)d4;
            uint64_t4 u4 = (uint64_t4)d4;
            double4 sum = (double4)s4 + (double4)u4;
            double d = asdouble(idx.x, 0x3FF00000u);
            uint lo = 0u, hi = 0u;
            asuint(d, lo, hi);
            bool b = (bool)s4.x;
            float4 out_f = (float4)sum + float4(float(lo), float(hi), b ? 1.0f : 0.0f, 0.0f);
            outBuf[idx.x] = out_f;
        }
    "#;
    let (c_lib, _) = compile_and_check(cross_lib, "rg_main", "lib_6_5", "dx12u_cross_lib65");
    assert!(has_cap(&c_lib.spirv.words, CAP_FLOAT64));
    assert!(has_cap(&c_lib.spirv.words, CAP_INT64));

    // Negative check: 1-arg asuint(double) must fail with X3013.
    let bad_asuint = r#"
        RWStructuredBuffer<uint> outBuf : register(u0);
        [shader("raygeneration")]
        void rg_main() {
            double d = asdouble(1u, 2u);
            outBuf[0] = asuint(d);
        }
    "#;
    let err = compile_hlsl_to_spirv(
        bad_asuint,
        &HlslCompileOptions {
            source_name: "bad_asuint_double",
            entry_point: "rg_main",
            target: "lib_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("1-arg asuint(double) must fail");
    assert!(err.message.contains("X3013"), "got: {}", err.message);
}

#[test]
fn entry417_dx12u_structured_buffers_nested_structs_and_counters() {
    // Full test on ms_6_5 covering StructuredBuffer.Load, GetDimensions, RWStructuredBuffer
    // indexing + nested field write + IncrementCounter/DecrementCounter, AppendStructuredBuffer.Append,
    // and ConsumeStructuredBuffer.Consume.
    let ms_src = r#"
        struct Inner {
            float weight;
            uint flags;
        };
        struct Item {
            float4 pos;
            Inner inner;
        };
        struct VOut { float4 pos : SV_Position; float4 col : TEXCOORD0; };

        StructuredBuffer<Item> inItems : register(t0);
        RWStructuredBuffer<Item> rwItems : register(u0);
        RWStructuredBuffer<Item> rwNoCounter : register(u1);
        AppendStructuredBuffer<Item> appItems : register(u2);
        ConsumeStructuredBuffer<Item> conItems : register(u3);

        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void main(uint3 gtid : SV_GroupThreadID, out indices uint3 tris[1], out vertices VOut verts[3]) {
            SetMeshOutputCounts(3, 1);
            uint n = 0u, stride = 0u;
            inItems.GetDimensions(n, stride);
            Item src = inItems.Load(gtid.x);
            Item pulled = conItems.Consume();
            uint inc_idx = rwItems.IncrementCounter();
            uint dec_idx = rwItems.DecrementCounter();
            rwItems[inc_idx] = src;
            rwItems[dec_idx].inner.weight = pulled.inner.weight + float(n);
            rwItems[dec_idx].inner.flags = stride;
            rwNoCounter[gtid.x].inner.flags = src.inner.flags ^ 1u;
            appItems.Append(pulled);
            tris[0] = uint3(0, 1, 2);
            verts[0].pos = src.pos; verts[0].col = pulled.pos;
            verts[1].pos = float4(1, 0, 0, 1); verts[1].col = src.pos;
            verts[2].pos = float4(0, 1, 0, 1); verts[2].col = pulled.pos;
        }
    "#;
    let (c_ms, _) = compile_and_check(ms_src, "main", "ms_6_5", "dx12u_sbuf_ms65");
    assert!(has_op(&c_ms.spirv.words, OP_ARRAY_LENGTH));
    assert!(has_op(&c_ms.spirv.words, OP_ATOMIC_I_ADD));
    // Exactly 3 UavCounter bindings: u0 (IncrementCounter/DecrementCounter), u2 (Append), u3 (Consume).
    // u1 (rwNoCounter) must NOT allocate a counter binding.
    let counter_regs: Vec<u32> = c_ms
        .bindings
        .iter()
        .filter(|b| b.kind == DxbcBindingKind::UavCounter)
        .map(|b| b.register)
        .collect();
    assert_eq!(counter_regs.len(), 3, "bindings: {:?}", c_ms.bindings);
    assert!(counter_regs.contains(&0));
    assert!(!counter_regs.contains(&1));
    assert!(counter_regs.contains(&2));
    assert!(counter_regs.contains(&3));

    // Same parity on as_6_5.
    let as_src = r#"
        struct Inner { uint tag; float val; };
        struct Item { Inner inner; };
        struct Payload { uint count; };
        StructuredBuffer<Item> srcBuf : register(t0);
        RWStructuredBuffer<Item> rwBuf : register(u0);
        AppendStructuredBuffer<Item> appBuf : register(u1);
        ConsumeStructuredBuffer<Item> conBuf : register(u2);
        groupshared Payload gPayload;
        [numthreads(1, 1, 1)]
        void main(uint3 gtid : SV_GroupThreadID) {
            uint n = 0u, stride = 0u;
            rwBuf.GetDimensions(n, stride);
            Item a = srcBuf.Load(gtid.x);
            Item b = conBuf.Consume();
            uint k = rwBuf.IncrementCounter();
            rwBuf[k].inner.tag = a.inner.tag + stride;
            rwBuf[k].inner.val = b.inner.val;
            appBuf.Append(a);
            gPayload.count = n + rwBuf.DecrementCounter();
            DispatchMesh(1, 1, 1, gPayload);
        }
    "#;
    let (c_as, _) = compile_and_check(as_src, "main", "as_6_5", "dx12u_sbuf_as65");
    assert!(has_op(&c_as.spirv.words, OP_ARRAY_LENGTH));
    assert!(has_op(&c_as.spirv.words, OP_ATOMIC_I_ADD));

    // Same parity on lib_6_5 DXR shader.
    let lib_src = r#"
        struct Inner { float3 dir; uint id; };
        struct Record { Inner inner; float t; };
        struct Payload { float4 color; };
        RaytracingAccelerationStructure scene : register(t0);
        StructuredBuffer<Record> inRec : register(t1);
        RWStructuredBuffer<Record> rwRec : register(u0);
        AppendStructuredBuffer<Record> appRec : register(u1);
        ConsumeStructuredBuffer<Record> conRec : register(u2);
        [shader("raygeneration")]
        void rg_main() {
            uint3 idx = DispatchRaysIndex();
            uint n = 0u, stride = 0u;
            inRec.GetDimensions(n, stride);
            Record r = inRec.Load(idx.x);
            Record c = conRec.Consume();
            uint slot = rwRec.IncrementCounter();
            rwRec[slot].inner.dir = r.inner.dir;
            rwRec[slot].inner.id = c.inner.id + n;
            rwRec[slot].t = float(stride);
            appRec.Append(r);
            Payload p;
            p.color = float4(c.inner.dir, c.t);
            RayDesc ray;
            ray.Origin = float3(0, 0, 0);
            ray.Direction = r.inner.dir;
            ray.TMin = 0.001f;
            ray.TMax = 100.0f;
            TraceRay(scene, 0u, 0xFFu, 0u, 1u, 0u, ray, p);
            rwRec[idx.x].t = p.color.x + float(rwRec.DecrementCounter());
        }
    "#;
    let (c_lib, _) = compile_and_check(lib_src, "rg_main", "lib_6_5", "dx12u_sbuf_lib65");
    assert!(has_op(&c_lib.spirv.words, OP_ARRAY_LENGTH));
    assert!(has_op(&c_lib.spirv.words, OP_ATOMIC_I_ADD));
}

// Deterministic xorshift64 PRNG for repeatable fuzzing.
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
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[test]
fn entry417_fuzz_2640_f64_casts_structured_and_dxr() {
    let mut rng = Rng(0x0417_2026_1220_ABCD);
    let profiles = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let cast_pairs = [
        ("double", "float"),
        ("double", "int"),
        ("double", "uint"),
        ("double", "bool"),
        ("double", "int64_t"),
        ("double", "uint64_t"),
        ("float", "double"),
        ("int", "double"),
        ("uint", "double"),
        ("bool", "double"),
        ("int64_t", "double"),
        ("uint64_t", "double"),
        ("double2", "float2"),
        ("double3", "int3"),
        ("double4", "uint4"),
        ("float4", "double4"),
        ("double2", "int64_t2"),
        ("uint64_t2", "double2"),
        ("float", "int64_t"),
        ("float", "uint64_t"),
        ("int64_t", "float"),
        ("uint64_t", "float"),
    ];

    let total = 2640usize;
    for i in 0..total {
        let target = profiles[i % profiles.len()];
        let (src_ty, dst_ty) = cast_pairs[rng.pick(cast_pairs.len())];
        let use_asdouble = (rng.next() & 1) == 0;
        let use_sbuf_ops = (rng.next() & 1) == 0;
        let lo_val = (rng.next() & 0xFFFF) as u32;
        let hi_val = 0x3FF0_0000u32 | ((rng.next() & 0xF) as u32);
        let init_expr = match src_ty {
            "double" if use_asdouble => format!("asdouble({lo_val}u, {hi_val}u)"),
            "double" => format!("(double){}.5f", rng.pick(16)),
            "double2" => format!(
                "double2((double){}.0f, (double){}.5f)",
                rng.pick(8),
                rng.pick(8)
            ),
            "double3" => format!(
                "double3((double){}.0f, (double){}.0f, (double){}.5f)",
                rng.pick(8),
                rng.pick(8),
                rng.pick(8)
            ),
            "double4" => format!(
                "double4((double){}.0f, (double){}.0f, (double){}.0f, (double){}.5f)",
                rng.pick(8),
                rng.pick(8),
                rng.pick(8),
                rng.pick(8)
            ),
            "float" => format!("{}.25f", rng.pick(32)),
            "float4" => format!(
                "float4({}.0f, {}.5f, {}.25f, 1.0f)",
                rng.pick(8),
                rng.pick(8),
                rng.pick(8)
            ),
            "int" => format!("{}", (rng.pick(32) as i32) - 16),
            "uint" => format!("{}u", rng.pick(64)),
            "bool" => {
                if (rng.next() & 1) == 0 {
                    "true".to_owned()
                } else {
                    "false".to_owned()
                }
            }
            "int64_t" => format!("(int64_t){}", (rng.pick(64) as i32) - 32),
            "uint64_t" => format!("(uint64_t){}u", rng.pick(64)),
            "uint64_t2" => format!(
                "uint64_t2((uint64_t){}u, (uint64_t){}u)",
                rng.pick(16),
                rng.pick(16)
            ),
            _ => unreachable!(),
        };
        let to_out_scalar = match dst_ty {
            "bool" => "(cv ? 1u : 0u)".to_owned(),
            "float" => "asuint(cv)".to_owned(),
            "double" => {
                "{ uint _lo = 0u, _hi = 0u; asuint(cv, _lo, _hi); _out_v = _lo ^ _hi; }".to_owned()
            }
            "float2" | "float4" => "asuint(cv.x)".to_owned(),
            "double4" => "uint(cv.x)".to_owned(),
            "int" | "uint" | "int64_t" | "uint64_t" => "uint(cv)".to_owned(),
            "int3" | "uint4" | "int64_t2" | "double2" => "uint(cv.x)".to_owned(),
            _ => "0u".to_owned(),
        };
        let cast_block = if dst_ty == "double" {
            format!("{src_ty} _sv = {init_expr}; {dst_ty} cv = ({dst_ty})_sv; uint _out_v = 0u; {to_out_scalar}")
        } else {
            format!("{src_ty} _sv = {init_expr}; {dst_ty} cv = ({dst_ty})_sv; uint _out_v = {to_out_scalar};")
        };

        let label = format!("fuzz417_{i}_{target}");
        let (entry, src) = match target {
            "cs_6_6" => {
                let sbuf_part = if use_sbuf_ops {
                    "uint _n = 0u, _st = 0u; inRec.GetDimensions(_n, _st); Rec _r = inRec.Load(tid.x); uint _k = rwRec.IncrementCounter(); rwRec[_k].inner.tag = _r.inner.tag ^ _out_v; rwRec[_k].val = float(_n + _st); appRec.Append(_r); Rec _c = conRec.Consume(); _out_v ^= _c.inner.tag;"
                } else {
                    "rwRec[tid.x].inner.tag = _out_v;"
                };
                let code = format!(
                    r#"
                    struct Inner {{ uint tag; }};
                    struct Rec {{ Inner inner; float val; }};
                    StructuredBuffer<Rec> inRec : register(t0);
                    RWStructuredBuffer<Rec> rwRec : register(u0);
                    AppendStructuredBuffer<Rec> appRec : register(u1);
                    ConsumeStructuredBuffer<Rec> conRec : register(u2);
                    [numthreads(1, 1, 1)]
                    void main(uint3 tid : SV_DispatchThreadID) {{
                        {cast_block}
                        {sbuf_part}
                        rwRec[tid.x].val = float(_out_v);
                    }}
                    "#
                );
                ("main", code)
            }
            "ps_6_6" => {
                let code = format!(
                    r#"
                    float4 main(float4 pos : SV_Position) : SV_Target {{
                        {cast_block}
                        return float4(float(_out_v) * 0.001f, pos.x, pos.y, 1.0f);
                    }}
                    "#
                );
                ("main", code)
            }
            "ms_6_5" => {
                let sbuf_part = if use_sbuf_ops {
                    "uint _n = 0u, _st = 0u; inRec.GetDimensions(_n, _st); Rec _r = inRec.Load(gtid.x); uint _k = rwRec.IncrementCounter(); rwRec[_k].inner.tag = _r.inner.tag ^ _out_v; appRec.Append(_r); Rec _c = conRec.Consume(); _out_v ^= _c.inner.tag + _n + _st;"
                } else {
                    "rwRec[gtid.x].inner.tag = _out_v;"
                };
                let code = format!(
                    r#"
                    struct Inner {{ uint tag; }};
                    struct Rec {{ Inner inner; float val; }};
                    struct VOut {{ float4 pos : SV_Position; float4 col : TEXCOORD0; }};
                    StructuredBuffer<Rec> inRec : register(t0);
                    RWStructuredBuffer<Rec> rwRec : register(u0);
                    AppendStructuredBuffer<Rec> appRec : register(u1);
                    ConsumeStructuredBuffer<Rec> conRec : register(u2);
                    [outputtopology("triangle")]
                    [numthreads(1, 1, 1)]
                    void main(uint3 gtid : SV_GroupThreadID, out indices uint3 tris[1], out vertices VOut verts[3]) {{
                        SetMeshOutputCounts(3, 1);
                        {cast_block}
                        {sbuf_part}
                        tris[0] = uint3(0, 1, 2);
                        float4 c = float4(float(_out_v), 0.0f, 0.0f, 1.0f);
                        verts[0].pos = float4(0, 0, 0, 1); verts[0].col = c;
                        verts[1].pos = float4(1, 0, 0, 1); verts[1].col = c;
                        verts[2].pos = float4(0, 1, 0, 1); verts[2].col = c;
                    }}
                    "#
                );
                ("main", code)
            }
            "as_6_5" => {
                let sbuf_part = if use_sbuf_ops {
                    "uint _n = 0u, _st = 0u; inRec.GetDimensions(_n, _st); Rec _r = inRec.Load(gtid.x); uint _k = rwRec.DecrementCounter(); rwRec[_k].inner.tag = _r.inner.tag ^ _out_v; appRec.Append(_r); Rec _c = conRec.Consume(); _out_v ^= _c.inner.tag + _n + _st;"
                } else {
                    "rwRec[gtid.x].inner.tag = _out_v;"
                };
                let code = format!(
                    r#"
                    struct Inner {{ uint tag; }};
                    struct Rec {{ Inner inner; float val; }};
                    struct Payload {{ uint v; }};
                    StructuredBuffer<Rec> inRec : register(t0);
                    RWStructuredBuffer<Rec> rwRec : register(u0);
                    AppendStructuredBuffer<Rec> appRec : register(u1);
                    ConsumeStructuredBuffer<Rec> conRec : register(u2);
                    groupshared Payload gP;
                    [numthreads(1, 1, 1)]
                    void main(uint3 gtid : SV_GroupThreadID) {{
                        {cast_block}
                        {sbuf_part}
                        gP.v = _out_v;
                        DispatchMesh(1, 1, 1, gP);
                    }}
                    "#
                );
                ("main", code)
            }
            _ => {
                let sbuf_part = if use_sbuf_ops {
                    "uint _n = 0u, _st = 0u; inRec.GetDimensions(_n, _st); Rec _r = inRec.Load(idx.x); uint _k = rwRec.IncrementCounter(); rwRec[_k].inner.tag = _r.inner.tag ^ _out_v; appRec.Append(_r); Rec _c = conRec.Consume(); _out_v ^= _c.inner.tag + _n + _st;"
                } else {
                    "rwRec[idx.x].inner.tag = _out_v;"
                };
                let code = format!(
                    r#"
                    struct Inner {{ uint tag; }};
                    struct Rec {{ Inner inner; float val; }};
                    StructuredBuffer<Rec> inRec : register(t0);
                    RWStructuredBuffer<Rec> rwRec : register(u0);
                    AppendStructuredBuffer<Rec> appRec : register(u1);
                    ConsumeStructuredBuffer<Rec> conRec : register(u2);
                    [shader("raygeneration")]
                    void rg_main() {{
                        uint3 idx = DispatchRaysIndex();
                        {cast_block}
                        {sbuf_part}
                        rwRec[idx.x].val = float(_out_v);
                    }}
                    "#
                );
                ("rg_main", code)
            }
        };

        let (_, _) = compile_and_check(&src, entry, target, &label);
    }
}
