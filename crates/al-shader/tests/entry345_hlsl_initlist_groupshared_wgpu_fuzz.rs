//! Entry #345: Non-declaration HLSL brace initializer lists (CactusViewer X3000),
//! groupshared/array parameter lowering (PaintFE Naga blur_compute_shader X3017),
//! Naga/SPIRV-Cross wgpu compute idioms, and 2,600 deterministic HLSL fuzz cases
//! (strictly CPU-only).

use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{
    compile_dxbc_to_spirv, compile_hlsl_to_dxbc, validate_spirv, HlslCompileOptions, HlslDefine,
    WaveTarget,
};

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
    fn pick<'a>(&mut self, items: &'a [&'a str]) -> &'a str {
        items[self.next_usize(items.len())]
    }
}

fn compile_full(source: &str, entry: &str, target: &str, defines: &[HlslDefine]) -> Vec<u8> {
    let dxbc = compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: "entry345.hlsl",
            entry_point: entry,
            target,
            defines,
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed ({entry}, {target}): {e}\n---\n{source}"));

    let (compiled, _) = compile_dxbc_to_spirv(
        &dxbc,
        entry,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 0),
        None,
    )
    .unwrap_or_else(|e| panic!("DXBC->SPIR-V failed ({entry}, {target}): {e:?}\n---\n{source}"));

    let raw_spv = compiled.spirv.words;
    validate_spirv(&raw_spv)
        .unwrap_or_else(|e| panic!("validate_spirv failed ({entry}): {e:?}\n---\n{source}"));

    let (opt_spv, _stats) = optimize_spirv_with_stats(raw_spv)
        .unwrap_or_else(|e| panic!("spv_opt failed ({entry}): {e:?}\n---\n{source}"));
    validate_spirv(&opt_spv)
        .unwrap_or_else(|e| panic!("validate_spirv(opt) failed ({entry}): {e:?}\n---\n{source}"));
    dxbc
}

fn compile_expect_valid_fuzz(source: &str, entry: &str, target: &str) {
    let dxbc = compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: "fuzz345.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("fuzz HLSL compile failed ({entry}, {target}): {e}\n---\n{source}"));

    let (compiled, _) = compile_dxbc_to_spirv(
        &dxbc,
        entry,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 0),
        None,
    )
    .unwrap_or_else(|e| {
        panic!("fuzz DXBC->SPIR-V failed ({entry}, {target}): {e:?}\n---\n{source}")
    });

    let raw_spv = compiled.spirv.words;
    validate_spirv(&raw_spv)
        .unwrap_or_else(|e| panic!("fuzz validate_spirv failed ({entry}): {e:?}\n---\n{source}"));
    let (opt_spv, _stats) = optimize_spirv_with_stats(raw_spv)
        .unwrap_or_else(|e| panic!("fuzz spv_opt failed ({entry}): {e:?}\n---\n{source}"));
    validate_spirv(&opt_spv).unwrap_or_else(|e| {
        panic!("fuzz validate_spirv(opt) failed ({entry}): {e:?}\n---\n{source}")
    });
}

#[test]
fn cactusviewer_initlist_return_assign_compound_literals() {
    let hlsl = r#"
        struct Inner {
            float2 xy;
            float z;
        };
        struct VsOut {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
        };
        struct PsOut {
            float4 col : SV_Target0;
        };

        Inner make_inner(float a, float b, float c) {
            return { { a, b }, c };
        }

        float4 make_vec(float x) {
            return { x, x * 2.0, x * 3.0, 1.0 };
        }

        float4 use_compound(Inner i, float4 extra) {
            float4 v = (float4){ i.xy.x, i.xy.y, i.z, 1.0 };
            v.xy = { extra.z, extra.w };
            float4 picked = (i.z > 0.5) ? { 1.0, 0.0, 0.0, 1.0 } : extra;
            float4 picked2 = (i.z > 0.25) ? extra : { 0.0, 1.0, 0.0, 1.0 };
            float4 picked3 = (i.z > 0.75) ? { 0.2, 0.3, 0.4, 1.0 } : { 0.5, 0.6, 0.7, 1.0 };
            float sw = (float4){ 0.1, 0.2, 0.3, 0.4 }.z;
            float f = (Inner){ { 1.0, 2.0 }, 3.0 }.z;
            return v + picked + picked2 + picked3 + float4(sw, f, 0.0, 0.0);
        }

        float4 take_init_arg(Inner a, float4 b) {
            return float4(a.xy, a.z, 1.0) + b;
        }

        VsOut vs_main(float3 pos : POSITION, float2 uv : TEXCOORD0) {
            return { { pos.x, pos.y, pos.z, 1.0 }, uv, };
        }

        PsOut ps_main(VsOut i) {
            Inner a = make_inner(i.uv.x, i.uv.y, 0.5);
            Inner b;
            b = { { 0.1, 0.2 }, 0.3 };
            float4 arr[2];
            arr = { { 1.0, 0.0, 0.0, 1.0 }, { 0.0, 1.0, 0.0, 1.0 } };
            arr[0] = { i.uv.x, i.uv.y, 0.5, 1.0 };
            float4 c = make_vec(0.25);
            c = use_compound(a, arr[0]);
            c += take_init_arg({ { 0.2, 0.3 }, 0.4 }, { 0.1, 0.1, 0.1, 0.0 });
            float4 d = (float4[2]){ { 0.25, 0.5, 0.75, 1.0 }, { 0.0, 0.0, 0.0, 1.0 } }[0];
            c = c * 0.25 + d + float4(b.xy, b.z, 0.0);
            return { c };
        }

        float4 ps_vec_ret(VsOut i) : SV_Target {
            return { i.uv.x, i.uv.y, 0.5, 1.0 };
        }

        float4 ps_cast_ret(VsOut i) : SV_Target {
            return (float4){ i.uv.x, i.uv.y, 0.25, 1.0 };
        }

        PsOut ps_struct_cast_ret(VsOut i) {
            return (PsOut){ { i.uv.x, i.uv.y, 0.75, 1.0 } };
        }
    "#;
    compile_full(hlsl, "vs_main", "vs_5_0", &[]);
    compile_full(hlsl, "ps_main", "ps_5_0", &[]);
    compile_full(hlsl, "ps_vec_ret", "ps_5_0", &[]);
    compile_full(hlsl, "ps_cast_ret", "ps_5_0", &[]);
    compile_full(hlsl, "ps_struct_cast_ret", "ps_5_0", &[]);
}

#[test]
fn initlist_short_circuit_ternary_and_empty_brace_and_reject_untyped() {
    let hlsl = r#"
        RWStructuredBuffer<float4> out_buf : register(u0);

        float4 load_val(uint i) {
            return out_buf[i];
        }

        [numthreads(8, 1, 1)]
        void cs_main(uint3 dtid : SV_DispatchThreadID) {
            float4 a = (dtid.x > 4u) ? { 1.0, 2.0, 3.0, 4.0 } : load_val(dtid.x);
            float4 b = (dtid.x < 4u) ? load_val(dtid.x) : { 0.0, 0.0, 0.0, 1.0 };
            float4 c;
            c = {};
            out_buf[dtid.x] = a + b + c;
        }
    "#;
    compile_full(hlsl, "cs_main", "cs_5_0", &[]);

    let bad = r#"
        float4 ps_bad() : SV_Target {
            float x = 1.0;
            float y = ({ 1.0, 2.0 } + x);
            return float4(y, y, y, 1.0);
        }
    "#;
    let err = compile_hlsl_to_dxbc(
        bad,
        &HlslCompileOptions {
            source_name: "bad.hlsl",
            entry_point: "ps_bad",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect_err("bare untyped InitList in arithmetic must fail");
    assert!(err.message.contains("X3000"), "unexpected error: {err}");
}

#[test]
fn paintfe_naga_groupshared_512_zero_init_loop_and_blur() {
    // Mirrors wgpu/Naga DX12 blur compute shaders with groupshared float4 cache[512]
    // and whole-array zero-initialization `cache = (float4[512])0;`.
    let hlsl = r#"
        Texture2D<float4> src_tex : register(t0);
        RWTexture2D<float4> dst_tex : register(u0);
        cbuffer BlurParams : register(b0) {
            uint radius;
            uint width;
            uint height;
            uint pad;
        };

        groupshared float4 cache[512];

        [numthreads(64, 1, 1)]
        void blur_compute_shader(
            uint3 dtid : SV_DispatchThreadID,
            uint3 gtid : SV_GroupThreadID,
            uint gidx : SV_GroupIndex
        ) {
            if (gidx == 0u) {
                cache = (float4[512])0;
            }
            GroupMemoryBarrierWithGroupSync();

            int base_i = int(gidx);
            [loop]
            for (uint k = 0u; k < 8u; k++) {
                uint slot = gidx + k * 64u;
                int2 coord = int2(int(min(dtid.x, width - 1u)), int(min(dtid.y, height - 1u)));
                cache[slot] = src_tex.Load(int3(coord, 0));
            }
            GroupMemoryBarrierWithGroupSync();

            float4 acc = { 0.0, 0.0, 0.0, 0.0 };
            [loop]
            for (int r = -2; r <= 2; r++) {
                uint idx = uint(clamp(base_i + r, 0, 511));
                acc += cache[idx];
            }
            dst_tex[int2(int(dtid.x), int(dtid.y))] = acc * 0.2;
        }
    "#;
    let dxbc = compile_full(hlsl, "blur_compute_shader", "cs_5_0", &[]);
    // Loop-based zero-init must keep bytecode compact (well under 512 unrolled stores).
    assert!(
        dxbc.len() < 8192,
        "expected compact loop zero-init for groupshared[512], got {} bytes",
        dxbc.len()
    );
}

#[test]
fn array_params_groupshared_passing_and_struct_array_fields() {
    let hlsl = r#"
        struct Tile {
            float4 weights[4];
        };

        groupshared float4 g_small[4];
        groupshared Tile g_tiles[2];
        RWStructuredBuffer<float4> out_buf : register(u0);

        float4 sum_arr(float4 arr[4]) {
            float4 acc = (float4)0;
            [unroll]
            for (uint i = 0u; i < 4u; i++) {
                acc += arr[i];
            }
            return acc;
        }

        void fill_arr(out float4 arr[4], float4 v) {
            [unroll]
            for (uint i = 0u; i < 4u; i++) {
                arr[i] = v * float(i + 1u);
            }
        }

        void scale_arr(inout float4 arr[4], float s) {
            [unroll]
            for (uint i = 0u; i < 4u; i++) {
                arr[i] *= s;
            }
        }

        float4 read_2d_arr(float4 mat[2][2]) {
            return mat[0][0] + mat[0][1] + mat[1][0] + mat[1][1];
        }

        [numthreads(4, 1, 1)]
        void cs_main(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
            if (gidx == 0u) {
                g_small = {
                    { 1.0, 0.0, 0.0, 1.0 },
                    { 0.0, 1.0, 0.0, 1.0 },
                    { 0.0, 0.0, 1.0, 1.0 },
                    { 1.0, 1.0, 1.0, 1.0 },
                };
                g_tiles[0].weights[0] = { 0.25, 0.5, 0.75, 1.0 };
                g_tiles[0].weights[1] = { 0.5, 0.25, 0.75, 1.0 };
                g_tiles[0].weights[2] = { 0.0, 0.0, 0.0, 0.0 };
                g_tiles[0].weights[3] = { 1.0, 1.0, 1.0, 1.0 };
            }
            GroupMemoryBarrierWithGroupSync();

            float4 local_a[4];
            fill_arr(local_a, g_small[gidx]);
            scale_arr(local_a, 0.5);
            float4 s1 = sum_arr(local_a);
            float4 s2 = sum_arr(g_small);
            float4 tw = g_tiles[0].weights[1];

            float4 m[2][2] = {
                { s1, s2 },
                { tw, { 0.0, 0.0, 0.0, 1.0 } },
            };
            out_buf[gidx] = read_2d_arr(m);
        }
    "#;
    compile_full(hlsl, "cs_main", "cs_5_0", &[]);
}

#[test]
fn naga_and_spirv_cross_compute_idioms_and_atomics() {
    let hlsl = r#"
        groupshared uint g_counter;
        groupshared uint g_bins[16];
        RWStructuredBuffer<uint4> out_buf : register(u0);

        [numthreads(16, 1, 1)]
        void cs_main(uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
            if (gidx == 0u) {
                g_counter = 0u;
                g_bins = {};
            }
            GroupMemoryBarrierWithGroupSync();

            uint prev = 0u;
            InterlockedAdd(g_counter, 1u, prev);
            InterlockedOr(g_bins[gidx], 1u << (gidx & 15u));
            InterlockedAnd(g_bins[gidx], 0xFFFFu, prev);
            InterlockedXor(g_bins[gidx], 0x55u, prev);
            InterlockedMin(g_bins[gidx], 0x100u, prev);
            InterlockedMax(g_bins[gidx], 0x10u, prev);
            InterlockedExchange(g_bins[gidx], prev, prev);
            InterlockedCompareStore(g_bins[gidx], 0u, 1u);
            InterlockedCompareExchange(g_bins[gidx], 1u, 2u, prev);

            AllMemoryBarrierWithGroupSync();
            DeviceMemoryBarrierWithGroupSync();
            GroupMemoryBarrier();
            AllMemoryBarrier();
            DeviceMemoryBarrier();

            float4 vf = float4(float(dtid.x), 1.5, -2.5, 3.0);
            uint4 vu = asuint(vf);
            int4 vi = asint(vf);
            float4 roundtrip = asfloat(vu) + asfloat(vi);

            uint4 bits_c = countbits(vu);
            uint4 bits_r = reversebits(vu);
            uint4 bits_lo = firstbitlow(vu);
            uint4 bits_hi_u = firstbithigh(vu);
            uint4 bits_hi_i = firstbithigh(vi);

            uint acc = prev + g_counter + g_bins[gidx];
            [branch]
            if (gidx < 8u) {
                acc += bits_c.x ^ bits_r.y;
            }
            [flatten]
            if (gidx > 0u) {
                acc += bits_lo.z ^ bits_hi_u.w ^ bits_hi_i.x;
            }
            [fastopt]
            for (uint i = 0u; i < 4u; i++) {
                acc += asuint(roundtrip[0] > 0.0 ? 1.0 : 0.0);
            }
            [forcecase]
            switch (gidx & 3u) {
                case 0: acc += 1u; break;
                case 1: acc += 2u; break;
                default: acc += 3u; break;
            }

            out_buf[dtid.x] = uint4(acc, bits_hi_u.x, bits_hi_i.x, g_counter);
        }
    "#;
    compile_full(hlsl, "cs_main", "cs_5_0", &[]);
}

#[test]
fn entry345_fuzz_2600_cases() {
    let mut rng = SplitMix64::new(0xE345_2026_1220_0345);
    let mut total = 0usize;

    // Family A: 700 non-declaration InitList cases (return, assign, compound literal, ternary, call arg).
    let vec_types = ["float2", "float3", "float4", "uint4", "int4"];
    let swiz4 = ["x", "y", "z", "w", "xy", "zw", "rgb", "xyzw"];
    for i in 0..700usize {
        let vt = rng.pick(&vec_types);
        let sw = rng.pick(&swiz4);
        let a = (rng.next_usize(10) as f32) * 0.25;
        let b = (rng.next_usize(10) as f32) * 0.25;
        let c = (rng.next_usize(10) as f32) * 0.25;
        let d = (rng.next_usize(10) as f32) * 0.25;
        let trailing = if i % 3 == 0 { "," } else { "" };
        let use_ps_struct = i % 2 == 0;
        let helper_init = match vt {
            "float2" => format!("{{ {a:.2}, {b:.2}{trailing} }}"),
            "float3" => format!("{{ {a:.2}, {b:.2}, {c:.2}{trailing} }}"),
            "float4" => format!("{{ {a:.2}, {b:.2}, {c:.2}, {d:.2}{trailing} }}"),
            "uint4" => format!(
                "{{ {}u, {}u, {}u, {}u{trailing} }}",
                i % 7,
                (i + 1) % 7,
                (i + 2) % 7,
                1
            ),
            _ => format!("{{ {}, {}, {}, {}{trailing} }}", i % 5, 1, 2, 3),
        };
        let src = if use_ps_struct {
            format!(
                r#"
                struct Pair {{ float4 a; float2 b; }};
                struct Out {{ float4 col : SV_Target0; }};
                Pair mk(float u) {{ return {{ {{ u, {a:.2}, {b:.2}, 1.0 }}, {{ {c:.2}, {d:.2} }} }}; }}
                float4 take(Pair p) {{ return p.a + float4(p.b, 0.0, 1.0); }}
                Out ps_main(float4 pos : SV_Position) {{
                    {vt} tmp = {helper_init};
                    float4 v = (float4){{ float(tmp.x), float(tmp.y), {c:.2}, 1.0 }};
                    Pair p;
                    p = mk(pos.x);
                    p.b = {{ {a:.2}, {b:.2} }};
                    float4 t1 = (pos.x > 0.5) ? {{ 1.0, 0.0, 0.0, 1.0 }} : v;
                    float4 t2 = (pos.y > 0.5) ? v : {{ 0.0, 1.0, 0.0, 1.0 }};
                    float4 t3 = take({{ v, {{ {a:.2}, {b:.2} }} }});
                    float4 s = {{ (float4){{ 0.1, 0.2, 0.3, 0.4 }}.{sw} }};
                    return {{ (t1 + t2 + t3 + s) * 0.25 }};
                }}
                "#
            )
        } else {
            format!(
                r#"
                struct S {{ float2 p; float2 q; }};
                float4 ps_main(float4 pos : SV_Position) : SV_Target {{
                    {vt} tmp;
                    tmp = {helper_init};
                    S s = (S){{ {{ pos.x, pos.y }}, {{ {a:.2}, {b:.2} }} }};
                    float4 res = (pos.x > 0.0) ? {{ s.p.x, s.p.y, s.q.x, 1.0 }} : {{ s.q.x, s.q.y, float(tmp.x), 1.0 }};
                    return {{ res.x, res.y, res.z, 1.0 }};
                }}
                "#
            )
        };
        compile_expect_valid_fuzz(&src, "ps_main", "ps_5_0");
        total += 1;
    }

    // Family B: 700 groupshared array cases (sizes up to 512/1024, zero-init, dynamic index, barrier).
    let gs_sizes = ["1", "2", "4", "8", "16", "64", "256", "512", "1024"];
    let gs_types = ["uint", "int", "float", "float2", "float4", "uint4"];
    for i in 0..700usize {
        let sz_s = rng.pick(&gs_sizes);
        let sz: usize = sz_s.parse().unwrap();
        let ty = rng.pick(&gs_types);
        let zero_expr = if sz == 1 {
            format!("({ty})0")
        } else if i % 2 == 0 {
            format!("({ty}[{sz}])0")
        } else {
            "{}".to_string()
        };
        let loop_attr = if i % 2 == 0 { "[loop]" } else { "" };
        let idx_expr = if sz == 1 {
            String::new()
        } else {
            format!("[gidx % {sz}u]")
        };
        let val_expr = match ty {
            "uint" => "gidx + 1u",
            "int" => "int(gidx) + 1",
            "float" => "float(gidx) * 0.5",
            "float2" => "float2(float(gidx), 1.0)",
            "float4" => "float4(float(gidx), 1.0, 2.0, 3.0)",
            _ => "uint4(gidx, 1u, 2u, 3u)",
        };
        let read_expr = match ty {
            "uint" => format!("float4(float(g_buf{idx_expr}), 0.0, 0.0, 1.0)"),
            "int" => format!("float4(float(g_buf{idx_expr}), 0.0, 0.0, 1.0)"),
            "float" => format!("float4(g_buf{idx_expr}, 0.0, 0.0, 1.0)"),
            "float2" => format!("float4(g_buf{idx_expr}, 0.0, 1.0)"),
            "float4" => format!("g_buf{idx_expr}"),
            _ => format!("float4(g_buf{idx_expr})"),
        };
        let decl = if sz == 1 {
            format!("groupshared {ty} g_buf;")
        } else {
            format!("groupshared {ty} g_buf[{sz}];")
        };
        let src = format!(
            r#"
            {decl}
            RWStructuredBuffer<float4> out_buf : register(u0);
            [numthreads(8, 1, 1)]
            void cs_main(uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {{
                if (gidx == 0u) {{
                    g_buf = {zero_expr};
                }}
                GroupMemoryBarrierWithGroupSync();
                {loop_attr}
                for (uint k = 0u; k < 2u; k++) {{
                    g_buf{idx_expr} = {val_expr};
                }}
                GroupMemoryBarrierWithGroupSync();
                out_buf[dtid.x] = {read_expr};
            }}
            "#
        );
        compile_expect_valid_fuzz(&src, "cs_main", "cs_5_0");
        total += 1;
    }

    // Family C: 600 helper function array-parameter & compound return cases.
    let arr_lens = ["2", "3", "4", "6"];
    let elem_tys = ["float", "float2", "float4", "uint", "int"];
    for i in 0..600usize {
        let len_s = rng.pick(&arr_lens);
        let len: usize = len_s.parse().unwrap();
        let et = rng.pick(&elem_tys);
        let dir = if i % 3 == 0 {
            "inout"
        } else if i % 3 == 1 {
            "out"
        } else {
            "in"
        };
        let init_elem = match et {
            "float" => "1.0",
            "float2" => "{ 1.0, 2.0 }",
            "float4" => "{ 1.0, 2.0, 3.0, 4.0 }",
            "uint" => "3u",
            _ => "3",
        };
        let to_f4 = match et {
            "float" => "float4(acc, 0.0, 0.0, 1.0)",
            "float2" => "float4(acc, 0.0, 1.0)",
            "float4" => "acc",
            _ => "float4(float(acc), 0.0, 0.0, 1.0)",
        };
        let maybe_gs = i % 4 == 0;
        let body = if dir == "out" {
            format!(
                r#"
                void helper({dir} {et} arr[{len}], {et} v) {{
                    [unroll]
                    for (uint j = 0u; j < {len}u; j++) {{
                        arr[j] = v;
                    }}
                }}
                "#
            )
        } else if dir == "inout" {
            format!(
                r#"
                void helper({dir} {et} arr[{len}], {et} v) {{
                    arr[0] = arr[0] + v;
                }}
                "#
            )
        } else {
            format!(
                r#"
                {et} helper({et} arr[{len}], {et} v) {{
                    return arr[{last}] + v;
                }}
                "#,
                last = len - 1
            )
        };
        let call = if dir == "in" {
            format!("acc = helper(buf, ({et}){init_elem});")
        } else {
            format!("helper(buf, ({et}){init_elem}); acc = buf[0];")
        };
        let decl = if maybe_gs {
            format!("groupshared {et} buf[{len}];")
        } else {
            format!("{et} buf[{len}] = ({et}[{len}])0;")
        };
        let src = if maybe_gs {
            format!(
                r#"
                {decl}
                RWStructuredBuffer<float4> out_buf : register(u0);
                {body}
                [numthreads(4, 1, 1)]
                void cs_main(uint gidx : SV_GroupIndex) {{
                    if (gidx == 0u) {{
                        buf = ({et}[{len}])0;
                    }}
                    GroupMemoryBarrierWithGroupSync();
                    {et} acc = ({et})0;
                    {call}
                    out_buf[gidx] = {to_f4};
                }}
                "#
            )
        } else {
            format!(
                r#"
                RWStructuredBuffer<float4> out_buf : register(u0);
                {body}
                [numthreads(4, 1, 1)]
                void cs_main(uint gidx : SV_GroupIndex) {{
                    {decl}
                    {et} acc = ({et})0;
                    {call}
                    out_buf[gidx] = {to_f4};
                }}
                "#
            )
        };
        compile_expect_valid_fuzz(&src, "cs_main", "cs_5_0");
        total += 1;
    }

    // Family D: 600 Naga/SPIRV-Cross bit-ops, asfloat/asuint/asint on vectors, Interlocked*, attrs.
    let atomics = [
        "InterlockedAdd",
        "InterlockedAnd",
        "InterlockedOr",
        "InterlockedXor",
        "InterlockedMin",
        "InterlockedMax",
    ];
    let barriers = [
        "GroupMemoryBarrierWithGroupSync",
        "AllMemoryBarrierWithGroupSync",
        "DeviceMemoryBarrierWithGroupSync",
        "GroupMemoryBarrier",
        "AllMemoryBarrier",
        "DeviceMemoryBarrier",
    ];
    let branch_attrs = ["[branch]", "[flatten]", ""];
    let loop_attrs = ["[loop]", "[unroll]", "[fastopt]", ""];
    for i in 0..600usize {
        let atomic = rng.pick(&atomics);
        let barrier = rng.pick(&barriers);
        let battr = rng.pick(&branch_attrs);
        let lattr = rng.pick(&loop_attrs);
        let width = match i % 4 {
            0 => "",
            1 => "2",
            2 => "3",
            _ => "4",
        };
        let sw_x = if width.is_empty() { "" } else { ".x" };
        let fty = format!("float{width}");
        let uty = format!("uint{width}");
        let ity = format!("int{width}");
        let f_init = match width {
            "" => "float(gidx) + 0.5",
            "2" => "float2(float(gidx), 1.5)",
            "3" => "float3(float(gidx), 1.5, -2.5)",
            _ => "float4(float(gidx), 1.5, -2.5, 3.5)",
        };
        let target_arr = i % 2 == 0;
        let gs_decl = if target_arr {
            "groupshared uint g_acc[8];"
        } else {
            "groupshared uint g_acc;"
        };
        let gs_ref = if target_arr {
            "g_acc[gidx & 7u]"
        } else {
            "g_acc"
        };
        let gs_zero = if target_arr {
            "g_acc = (uint[8])0;"
        } else {
            "g_acc = 0u;"
        };
        let src = format!(
            r#"
            {gs_decl}
            RWStructuredBuffer<uint> out_buf : register(u0);
            [numthreads(8, 1, 1)]
            void cs_main(uint gidx : SV_GroupIndex) {{
                if (gidx == 0u) {{ {gs_zero} }}
                {barrier}();
                {fty} fv = {f_init};
                {uty} uv = asuint(fv);
                {ity} iv = asint(fv);
                {fty} rf = asfloat(uv);
                uint b = countbits(uv){sw_x} ^ reversebits(uv){sw_x} ^ firstbitlow(uv){sw_x} ^ firstbithigh(uv){sw_x} ^ firstbithigh(iv){sw_x};
                b ^= asuint(rf){sw_x};
                uint prev = 0u;
                {battr}
                if (gidx < 8u) {{
                    {atomic}({gs_ref}, b, prev);
                }}
                {lattr}
                for (uint k = 0u; k < 2u; k++) {{
                    prev += k;
                }}
                out_buf[gidx] = prev ^ {gs_ref};
            }}
            "#
        );
        compile_expect_valid_fuzz(&src, "cs_main", "cs_5_0");
        total += 1;
    }

    assert_eq!(total, 2600);
}
