//! Pure-Rust zero-dependency HLSL SM5 compiler (`hlsl` -> `DXBC` `RDEF`/`ISGN`/`OSGN`/`SHEX`).

mod ast;
mod intrinsics;
mod lower;
mod parser;
mod preproc;
mod sm5_emit;

use std::fmt;

/// Macro definition equivalent to Win32 `D3D_SHADER_MACRO`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HlslDefine {
    pub name: String,
    pub value: String,
}

/// Compilation options matching `D3DCompile`.
#[derive(Debug, Clone, Copy)]
pub struct HlslCompileOptions<'a> {
    pub source_name: &'a str,
    pub entry_point: &'a str,
    pub target: &'a str,
    pub defines: &'a [HlslDefine],
    pub flags: u32,
}

/// Diagnostic error message formatted like `fxc` / `d3dcompiler_47.dll` for `ppErrorMsgs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HlslCompileError {
    pub message: String,
}

impl HlslCompileError {
    pub(crate) fn new(
        file: &str,
        line: usize,
        col: usize,
        code: &'static str,
        msg: impl Into<String>,
    ) -> Self {
        let fname = if file.is_empty() { "<source>" } else { file };
        Self {
            message: format!("{fname}({line},{col}): error {code}: {}", msg.into()),
        }
    }
}

impl fmt::Display for HlslCompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for HlslCompileError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShaderStageKind {
    Vertex,
    Pixel,
    Compute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShaderTarget {
    pub stage: ShaderStageKind,
    pub sm_minor: u8,
}

impl ShaderTarget {
    pub(crate) fn parse(target: &str, source_name: &str) -> Result<Self, HlslCompileError> {
        let lower = target.trim().to_ascii_lowercase();
        let (stage, rest) = if let Some(r) = lower.strip_prefix("vs_") {
            (ShaderStageKind::Vertex, r)
        } else if let Some(r) = lower.strip_prefix("ps_") {
            (ShaderStageKind::Pixel, r)
        } else if let Some(r) = lower.strip_prefix("cs_") {
            (ShaderStageKind::Compute, r)
        } else {
            return Err(HlslCompileError::new(
                source_name,
                1,
                1,
                "X3500",
                format!("unsupported shader target `{target}` (expected vs_*, ps_*, or cs_*)"),
            ));
        };
        let sm_minor = if rest == "5_1" { 1 } else { 0 };
        Ok(Self { stage, sm_minor })
    }

    pub(crate) const fn stage_code(self) -> u16 {
        match self.stage {
            ShaderStageKind::Pixel => 0,
            ShaderStageKind::Vertex => 1,
            ShaderStageKind::Compute => 5,
        }
    }

    pub(crate) const fn is_sm51(self) -> bool {
        self.sm_minor >= 1
    }
}

/// Compiles HLSL source text into a validated `DXBC` SM5 container byte stream.
pub fn compile_hlsl_to_dxbc(
    source: &str,
    opts: &HlslCompileOptions<'_>,
) -> Result<Vec<u8>, HlslCompileError> {
    let target = ShaderTarget::parse(opts.target, opts.source_name)?;
    // Spec: d3dcompiler.h `D3DCOMPILE_PACK_MATRIX_ROW_MAJOR = 0x0000_0008`
    let default_row_major = (opts.flags & 0x0000_0008) != 0;
    let expanded = preproc::preprocess(source, opts.source_name, opts.defines)?;
    let tu = parser::parse_hlsl(&expanded, opts.source_name, default_row_major)?;
    lower::Lowerer::compile_entry(tu, opts.source_name, opts.entry_point, target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container};
    use crate::passes::WaveTarget;
    use crate::spirv::validate_spirv;

    fn compile_and_validate_spirv(
        hlsl: &str,
        entry: &str,
        target: &str,
        defines: &[HlslDefine],
    ) -> crate::dxbc::CompiledDxbcShader {
        let dxbc = compile_hlsl_to_dxbc(
            hlsl,
            &HlslCompileOptions {
                source_name: "test.hlsl",
                entry_point: entry,
                target,
                defines,
                flags: 0,
            },
        )
        .unwrap_or_else(|e| panic!("HLSL compile failed for {entry} ({target}): {e}"));

        let container = parse_dxbc_container(&dxbc).expect("parse_dxbc_container must succeed");
        assert!(
            container.sm5_program.is_some(),
            "DXBC container must decode SM5 SHEX chunk"
        );
        let spirv = lower_dxbc_to_spirv(&container, entry, WaveTarget::Wave32, None)
            .unwrap_or_else(|e| panic!("lower_dxbc_to_spirv failed for {entry}: {e:?}"));
        validate_spirv(&spirv.spirv.words)
            .unwrap_or_else(|e| panic!("validate_spirv failed for {entry}: {e:?}"));
        spirv
    }

    #[test]
    fn preprocessor_handles_macros_and_conditionals() {
        let hlsl = r#"
            #define SCALE 2.0f
            #ifdef USE_BLUE
            #define TINT float4(0.1f, 0.2f, 1.0f, 1.0f)
            #else
            #define TINT float4(1.0f, 0.2f, 0.1f, 1.0f)
            #endif
            #if defined(SCALE) && (VERSION >= 2)
            float4 PS_Main(float4 pos : SV_Position) : SV_Target {
                return TINT * SCALE;
            }
            #endif
        "#;
        let defs = vec![
            HlslDefine {
                name: "USE_BLUE".to_owned(),
                value: "1".to_owned(),
            },
            HlslDefine {
                name: "VERSION".to_owned(),
                value: "3".to_owned(),
            },
        ];
        compile_and_validate_spirv(hlsl, "PS_Main", "ps_5_0", &defs);
    }

    #[test]
    fn reports_structured_errors_for_invalid_hlsl_or_missing_entry() {
        let err = compile_hlsl_to_dxbc(
            "float4 Foo(float4 p : SV_Position) : SV_Target { return p; }",
            &HlslCompileOptions {
                source_name: "bad.hlsl",
                entry_point: "MissingEntry",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect_err("missing entrypoint should fail");
        assert!(err.message.contains("error X3501"));

        let syn_err = compile_hlsl_to_dxbc(
            "float4 Broken( { return 0; }",
            &HlslCompileOptions {
                source_name: "bad.hlsl",
                entry_point: "Broken",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect_err("syntax error should fail");
        assert!(syn_err.message.contains("bad.hlsl("));
        assert!(syn_err.message.contains("error X"));
    }

    #[test]
    fn compiles_vertex_pixel_mrt_textures_cbuffer_and_structured_buffer() {
        let hlsl = r#"
            cbuffer FrameCB : register(b0) {
                row_major float4x4 u_view_proj;
                float4 u_sun_dir;
            };
            struct InstanceData {
                row_major float4x4 model;
                float4 color;
            };
            StructuredBuffer<InstanceData> sb_inst : register(t0);
            Texture2D<float4> tex_albedo : register(t1);
            SamplerState samp_lin : register(s0);

            struct VSIn {
                float3 pos : POSITION;
                float2 uv : TEXCOORD0;
                uint inst : TEXCOORD2;
            };
            struct VSOut {
                float4 clip_pos : SV_Position;
                float2 uv : TEXCOORD0;
                float4 tint : TEXCOORD1;
            };
            struct PSOut {
                float4 hdr : SV_TARGET0;
                float4 mask : SV_TARGET1;
            };

            VSOut VS_Main(VSIn v) {
                VSOut o;
                InstanceData inst = sb_inst[v.inst];
                float4 wp = mul(float4(v.pos, 1.0f), inst.model);
                o.clip_pos = mul(wp, u_view_proj);
                o.uv = v.uv;
                o.tint = inst.color;
                return o;
            }

            bool HitTest(float d, out float3 nrm) {
                if (d < 0.0f) {
                    nrm = float3(0.0f, 1.0f, 0.0f);
                    return false;
                }
                nrm = float3(0.0f, 0.0f, 1.0f);
                return true;
            }

            PSOut PS_Main(VSOut i) {
                float2 dirs[4] = {
                    float2(1.0f, 0.0f),
                    float2(-1.0f, 0.0f),
                    float2(0.0f, 1.0f),
                    float2(0.0f, -1.0f)
                };
                float3 acc = float3(0.0f, 0.0f, 0.0f);
                [unroll]
                for (int k = 0; k < 4; ++k) {
                    acc += tex_albedo.SampleLevel(samp_lin, i.uv + dirs[k] * 0.01f, 0.0f).rgb * 0.25f;
                }
                float3 n = float3(0.0f, 0.0f, 0.0f);
                bool hit = (i.uv.x > 0.5f) ? HitTest(i.uv.y, n) : HitTest(-1.0f, n);
                float ndl = saturate(dot(normalize(n), normalize(u_sun_dir.xyz)));
                float rim = pow(max(1.0f - ndl, 0.0f), 2.0f);
                PSOut o;
                o.hdr = float4(acc * i.tint.rgb * (ndl + rim), hit ? 1.0f : 0.0f);
                o.mask = float4(n * 0.5f + 0.5f, 1.0f);
                return o;
            }
        "#;
        let vs = compile_and_validate_spirv(hlsl, "VS_Main", "vs_5_0", &[]);
        assert!(
            vs.bindings
                .iter()
                .any(|b| b.spirv_binding == crate::spirv_binding_for_cbv(0)),
            "VS should bind b0"
        );
        assert!(
            vs.bindings
                .iter()
                .any(|b| b.spirv_binding == crate::spirv_binding_for_srv(0)),
            "VS should bind t0"
        );

        let ps = compile_and_validate_spirv(hlsl, "PS_Main", "ps_5_0", &[]);
        assert!(
            ps.bindings
                .iter()
                .any(|b| b.spirv_binding == crate::spirv_binding_for_srv(1)),
            "PS should bind t1"
        );
        assert!(
            !ps.bindings
                .iter()
                .any(|b| b.spirv_binding == crate::spirv_binding_for_srv(0)),
            "PS reachability pruning must exclude unused sb_inst (t0)"
        );
    }

    #[test]
    fn compiles_compute_with_tgsm_sync_frexp_ldexp_and_bit_ops() {
        let hlsl = r#"
            cbuffer Inputs : register(b0) {
                uint4 u_bits;
                float4 u_fvals;
            };
            RWStructuredBuffer<uint> out_buf : register(u0);
            groupshared uint s_scratch[64];

            [numthreads(64, 1, 1)]
            void CS_Main(uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
                uint lid = gtid.x;
                s_scratch[lid] = countbits(u_bits.x ^ lid) + reversebits(lid);
                GroupMemoryBarrierWithGroupSync();
                float e = 0.0f;
                float m = frexp(u_fvals.x, e);
                float rt = ldexp(m, e);
                if (dtid.x == 0u) {
                    out_buf[0] = asuint(m);
                    out_buf[1] = asuint(int(e));
                    out_buf[2] = asuint(rt);
                    out_buf[3] = isnan(u_fvals.y) ? 1u : (isinf(u_fvals.z) ? 2u : s_scratch[63u]);
                }
            }
        "#;
        let cs = compile_and_validate_spirv(hlsl, "CS_Main", "cs_5_0", &[]);
        assert!(cs
            .bindings
            .iter()
            .any(|b| b.spirv_binding == crate::spirv_binding_for_uav(0)));
    }

    fn extract_shex_words(dxbc: &[u8]) -> Vec<u32> {
        let chunk_count = u32::from_le_bytes(dxbc[28..32].try_into().unwrap()) as usize;
        for i in 0..chunk_count {
            let off_pos = 32 + i * 4;
            let off = u32::from_le_bytes(dxbc[off_pos..off_pos + 4].try_into().unwrap()) as usize;
            let fourcc = &dxbc[off..off + 4];
            let len = u32::from_le_bytes(dxbc[off + 4..off + 8].try_into().unwrap()) as usize;
            if fourcc == b"SHEX" {
                let body = &dxbc[off + 8..off + 8 + len];
                return body
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
            }
        }
        panic!("SHEX chunk not found in DXBC container");
    }

    #[test]
    fn preproc_nested_fn_macros_and_empty_define() {
        let hlsl = r#"
            #define MAX2(a, b) ((a) > (b) ? (a) : (b))
            EMPTY_TAG float4 PS_Main(float4 p : SV_Position) : SV_Target {
                float m = MAX2(p.x, MAX2(p.y, p.z));
                return float4(m, m, m, 1.0f);
            }
        "#;
        let defs = vec![HlslDefine {
            name: "EMPTY_TAG".to_owned(),
            value: String::new(),
        }];
        compile_and_validate_spirv(hlsl, "PS_Main", "ps_5_0", &defs);
    }

    #[test]
    fn pack_matrix_row_major_flag_sets_default_layout() {
        let hlsl = r#"
            cbuffer Mats : register(b0) {
                float4x4 m_default;
                column_major float4x4 m_col;
                row_major float4x4 m_row;
            };
            float4 VS_Main(float4 p : POSITION) : SV_Position {
                return mul(mul(p, m_default), m_col) + mul(p, m_row);
            }
        "#;
        let tu_row = parser::parse_hlsl(hlsl, "test.hlsl", true).expect("parse row_major default");
        let cb = match &tu_row.decls[0] {
            ast::TopDecl::CBuffer(c) => c,
            other => panic!("expected CBuffer, got {other:?}"),
        };
        let is_row_major = |f: &ast::FieldDecl| match f.ty {
            ast::Ty::Mat { row_major, .. } => row_major,
            ref other => panic!("expected matrix type, got {other:?}"),
        };
        assert!(
            is_row_major(&cb.fields[0]),
            "default matrix must be row_major when flag set"
        );
        assert!(
            !is_row_major(&cb.fields[1]),
            "explicit column_major must override flag"
        );
        assert!(
            is_row_major(&cb.fields[2]),
            "explicit row_major must stay row_major"
        );

        let dxbc = compile_hlsl_to_dxbc(
            hlsl,
            &HlslCompileOptions {
                source_name: "test.hlsl",
                entry_point: "VS_Main",
                target: "vs_5_0",
                defines: &[],
                flags: 0x0000_0008, // D3DCOMPILE_PACK_MATRIX_ROW_MAJOR
            },
        )
        .expect("compile with D3DCOMPILE_PACK_MATRIX_ROW_MAJOR");
        let container = parse_dxbc_container(&dxbc).expect("parse_dxbc_container must succeed");
        let spirv = lower_dxbc_to_spirv(&container, "VS_Main", WaveTarget::Wave32, None)
            .expect("translate to SPIR-V");
        validate_spirv(&spirv.spirv.words).expect("valid SPIR-V");
    }

    #[test]
    fn hex_literal_above_i32_max_is_unsigned_uint() {
        let hlsl = r#"
            RWStructuredBuffer<uint> out_buf : register(u0);
            [numthreads(1, 1, 1)]
            void CS_Main() {
                uint v = 0x80000000 >> 1;
                out_buf[0] = v;
            }
        "#;
        let dxbc = compile_hlsl_to_dxbc(
            hlsl,
            &HlslCompileOptions {
                source_name: "test.hlsl",
                entry_point: "CS_Main",
                target: "cs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile hex uint shift");
        let words = extract_shex_words(&dxbc);
        // OP_USHR = 0x55, OP_ISHR = 0x2A
        assert!(
            words.iter().any(|&w| (w & 0x7FF) == 0x55),
            "0x80000000 >> 1 must emit unsigned OP_USHR (0x55)"
        );
        assert!(
            !words.iter().any(|&w| (w & 0x7FF) == 0x2A),
            "0x80000000 >> 1 must not emit signed OP_ISHR (0x2A)"
        );
        compile_and_validate_spirv(hlsl, "CS_Main", "cs_5_0", &[]);
    }

    #[test]
    fn static_const_globals_and_arrays_are_initialized() {
        let hlsl = r#"
            static const float kScale = 0.5f;
            static const float kDoubled = kScale * 2.0f;
            static const float2 kOffsets[2] = {
                float2(1.0f, 0.0f),
                float2(0.0f, 1.0f)
            };
            float4 PS_Main(float4 p : SV_Position) : SV_Target {
                float2 uv = p.xy * kDoubled + kOffsets[0] + kOffsets[1];
                return float4(uv, kScale, 1.0f);
            }
        "#;
        compile_and_validate_spirv(hlsl, "PS_Main", "ps_5_0", &[]);
    }

    #[test]
    fn continue_in_for_and_do_while_and_unroll_bailout() {
        let hlsl = r#"
            float4 PS_Main(float4 p : SV_Position) : SV_Target {
                float acc = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    if (i == 1) continue;
                    acc += float(i);
                }
                int j = 0;
                do {
                    j += 1;
                    if (j == 2) continue;
                    acc += float(j);
                } while (j < 4);
                [unroll]
                for (int k = 0; k < 4; ++k) {
                    if (p.x > float(k)) break;
                    acc += float(k);
                }
                return float4(acc, acc, acc, 1.0f);
            }
        "#;
        let dxbc = compile_hlsl_to_dxbc(
            hlsl,
            &HlslCompileOptions {
                source_name: "test.hlsl",
                entry_point: "PS_Main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile loop continue & unroll bailout");
        let words = extract_shex_words(&dxbc);
        // All 3 loops must remain structured OP_LOOP (0x30) since the [unroll] loop has `break`.
        let loop_count = words.iter().filter(|&&w| (w & 0x7FF) == 0x30).count();
        assert_eq!(
            loop_count, 3,
            "all 3 loops (including [unroll] with break) must lower to OP_LOOP"
        );
        compile_and_validate_spirv(hlsl, "PS_Main", "ps_5_0", &[]);
    }

    #[test]
    fn float_rem_assign_emits_float_math_not_idiv() {
        let hlsl = r#"
            float4 PS_Main(float4 p : SV_Position) : SV_Target {
                float x = p.x;
                x %= 2.0f;
                return float4(x, x, x, 1.0f);
            }
        "#;
        let dxbc = compile_hlsl_to_dxbc(
            hlsl,
            &HlslCompileOptions {
                source_name: "test.hlsl",
                entry_point: "PS_Main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile float %=");
        let words = extract_shex_words(&dxbc);
        assert!(
            words
                .iter()
                .any(|&w| (w & 0x7FF) == u32::from(sm5_emit::OP_ROUND_Z)),
            "float %= must emit OP_ROUND_Z"
        );
        assert!(
            !words
                .iter()
                .any(|&w| (w & 0x7FF) == u32::from(sm5_emit::OP_UDIV)),
            "float %= must not fall through to integer OP_UDIV"
        );
        compile_and_validate_spirv(hlsl, "PS_Main", "ps_5_0", &[]);
    }

    #[test]
    fn compute_memory_barriers_emit_distinct_sm5_sync_flags() {
        let hlsl = r#"
            RWStructuredBuffer<uint> out_buf : register(u0);
            groupshared uint s_val[1];
            [numthreads(1, 1, 1)]
            void CS_Main(uint3 gtid : SV_GroupThreadID) {
                s_val[0] = gtid.x;
                GroupMemoryBarrierWithGroupSync();
                AllMemoryBarrier();
                DeviceMemoryBarrierWithGroupSync();
                out_buf[0] = s_val[0];
            }
        "#;
        let dxbc = compile_hlsl_to_dxbc(
            hlsl,
            &HlslCompileOptions {
                source_name: "test.hlsl",
                entry_point: "CS_Main",
                target: "cs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile compute barriers");
        let words = extract_shex_words(&dxbc);
        // Spec: D3D11_SB_OPCODE_SYNC (0xBE), length=1 (bit 24):
        // GroupMemoryBarrierWithGroupSync  = threads(11) | tgsm(12)               = 0x0100_18BE
        // AllMemoryBarrier                 = tgsm(12)    | uav_global(14)         = 0x0100_50BE
        // DeviceMemoryBarrierWithGroupSync = threads(11) | uav_global(14)         = 0x0100_48BE
        assert!(
            words.contains(&0x0100_18BE),
            "expected GroupMemoryBarrierWithGroupSync token 0x0100_18BE"
        );
        assert!(
            words.contains(&0x0100_50BE),
            "expected AllMemoryBarrier token 0x0100_50BE"
        );
        assert!(
            words.contains(&0x0100_48BE),
            "expected DeviceMemoryBarrierWithGroupSync token 0x0100_48BE"
        );
        compile_and_validate_spirv(hlsl, "CS_Main", "cs_5_0", &[]);
    }

    #[test]
    fn texture2d_load_encodes_texel_address_and_resource() {
        use crate::dxbc::{DxbcBindingKind, Sm5Opcode, Sm5RegType};

        // The extra SRV gives the SM5.1 texture a nonzero ID distinct from its slot.
        for (target, space, resources, coord) in [
            (
                "ps_5_0",
                0,
                "Texture2D<float4> tex : register(t5);",
                "int3(2, 0, 1)",
            ),
            (
                "ps_5_1",
                3,
                "StructuredBuffer<int3> coords : register(t1, space2);
                Texture2D<float4> tex : register(t5, space3);",
                "coords[0].yxz",
            ),
        ] {
            let source =
                format!("{resources} float4 main() : SV_Target {{ return tex.Load({coord}); }}");
            let dxbc = compile_hlsl_to_dxbc(
                &source,
                &HlslCompileOptions {
                    source_name: "load.hlsl",
                    entry_point: "main",
                    target,
                    defines: &[],
                    flags: 0,
                },
            )
            .unwrap();
            let program = parse_dxbc_container(&dxbc).unwrap().sm5_program.unwrap();
            let ops = &program.instructions;
            let mut loads = ops.iter().filter(|i| i.opcode == Sm5Opcode::Ld);
            let load = loads.next().expect("Texture2D.Load must emit ld");
            assert!(loads.next().is_none());
            let [dst, address, texture] = load.operands.as_slice() else {
                panic!("unexpected ld operands: {:?}", load.operands);
            };
            assert_eq!(dst.write_mask, 0xf);
            let [x, y, _, mip] = address.swizzle;
            assert_eq!([x, y, mip], [0, 1, 2]);
            assert_eq!(texture.reg_type, Sm5RegType::Resource);
            assert_eq!(texture.swizzle, [0, 1, 2, 3]);
            if space == 0 {
                assert_eq!(texture.indices, [5]);
            } else {
                let decl = ops
                    .iter()
                    .find(|i| i.opcode == Sm5Opcode::DclResource)
                    .unwrap();
                assert_eq!(decl.operands[0].indices, [1, 5, 5]);
                assert_eq!(texture.indices, [1, 5]);
                assert_eq!(
                    ops.iter()
                        .filter(|i| i.opcode == Sm5Opcode::LdStructured)
                        .count(),
                    1
                );
            }
            let compiled = compile_and_validate_spirv(&source, "main", target, &[]);
            assert!(compiled
                .bindings
                .iter()
                .any(|b| b.kind == DxbcBindingKind::TextureSrv
                    && b.register == 5
                    && b.space == space));
            assert!(!compiled
                .bindings
                .iter()
                .any(|b| b.kind == DxbcBindingKind::Sampler));
        }
    }

    #[test]
    fn texture2d_load_rejects_unsupported_calls() {
        for (element, args, code, expected) in [
            ("float4", "", "X3013", "expects 1 argument"),
            (
                "float4",
                "int3(0,0,0), int2(1,1)",
                "X3013",
                "expects 1 argument",
            ),
            ("float4", "int2(1,0)", "X3017", "int3(x, y, mip)"),
            ("uint4", "int3(0,0,0)", "X3017", "Texture2D<float4>"),
            ("float", "int3(0,0,0)", "X3017", "Texture2D<float4>"),
        ] {
            let source = format!(
                "Texture2D<{element}> tex : register(t0);
                float4 main() : SV_Target {{ return tex.Load({args}); }}"
            );
            let error = compile_hlsl_to_dxbc(
                &source,
                &HlslCompileOptions {
                    source_name: "load.hlsl",
                    entry_point: "main",
                    target: "ps_5_0",
                    defines: &[],
                    flags: 0,
                },
            )
            .unwrap_err();
            assert!(
                error.message.contains(code)
                    && error.message.contains("Texture2D.Load")
                    && error.message.contains(expected),
                "{error}"
            );
        }
    }

    #[test]
    fn texture2d_sample_grad_emits_sample_d_and_valid_spirv() {
        let hlsl = r#"
            Texture2D<float4> tex_albedo : register(t0);
            SamplerState samp_lin : register(s0);
            struct PSIn {
                float4 pos : SV_Position;
                float2 uv : TEXCOORD0;
            };
            float4 PS_Main(PSIn i) : SV_TARGET0 {
                float2 dx_uv = ddx(i.uv);
                float2 dy_uv = ddy(i.uv);
                return tex_albedo.SampleGrad(samp_lin, i.uv, dx_uv, dy_uv);
            }
        "#;
        let dxbc = compile_hlsl_to_dxbc(
            hlsl,
            &HlslCompileOptions {
                source_name: "sample_grad.hlsl",
                entry_point: "PS_Main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile Texture2D.SampleGrad");
        let words = extract_shex_words(&dxbc);
        assert!(
            words
                .iter()
                .any(|&w| (w & 0x7FF) == u32::from(sm5_emit::OP_DERIV_RTX_COARSE)),
            "ddx must emit SM5 deriv_rtx"
        );
        assert!(
            words
                .iter()
                .any(|&w| (w & 0x7FF) == u32::from(sm5_emit::OP_DERIV_RTY_COARSE)),
            "ddy must emit SM5 deriv_rty"
        );
        assert!(
            words
                .iter()
                .any(|&w| (w & 0x7FF) == u32::from(sm5_emit::OP_SAMPLE_D)),
            "Texture2D.SampleGrad must emit SM5 sample_d"
        );
        let compiled = compile_and_validate_spirv(hlsl, "PS_Main", "ps_5_0", &[]);
        // SPIR-V OpDPdx (207) and OpDPdy (208) must be emitted rather than constant zero gradients.
        assert!(
            compiled
                .spirv
                .words
                .windows(4)
                .any(|w| (w[0] & 0xFFFF) == 207),
            "SPIR-V must contain OpDPdx for ddx()"
        );
        assert!(
            compiled
                .spirv
                .words
                .windows(4)
                .any(|w| (w[0] & 0xFFFF) == 208),
            "SPIR-V must contain OpDPdy for ddy()"
        );
    }

    #[test]
    fn pixel_derivatives_ddx_ddy_fwidth_emit_sm5_and_spirv() {
        let hlsl = r#"
            struct PSIn {
                float4 pos : SV_Position;
                float3 uv : TEXCOORD0;
            };
            float4 PS_Main(PSIn i) : SV_TARGET0 {
                float3 dx = ddx(i.uv) + ddx_fine(i.uv);
                float3 dy = ddy(i.uv) + ddy_fine(i.uv);
                float3 fw = fwidth(i.uv);
                return float4(dx + dy + fw, 1.0f);
            }
        "#;
        let dxbc = compile_hlsl_to_dxbc(
            hlsl,
            &HlslCompileOptions {
                source_name: "derivs.hlsl",
                entry_point: "PS_Main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile derivative intrinsics");
        let words = extract_shex_words(&dxbc);
        for op in [
            sm5_emit::OP_DERIV_RTX_COARSE,
            sm5_emit::OP_DERIV_RTX_FINE,
            sm5_emit::OP_DERIV_RTY_COARSE,
            sm5_emit::OP_DERIV_RTY_FINE,
        ] {
            assert!(
                words.iter().any(|&w| (w & 0x7FF) == u32::from(op)),
                "expected SM5 derivative opcode 0x{op:02X}"
            );
        }
        compile_and_validate_spirv(hlsl, "PS_Main", "ps_5_0", &[]);
    }

    #[test]
    fn pow_small_positive_integer_literal_lowers_to_mul_without_log_exp() {
        let fast_hlsl = r#"
            float4 PS_Main(float4 c : COLOR0) : SV_TARGET0 {
                float3 a = pow(c.rgb, 5.0f);
                float b = pow(c.a, 2.0f);
                return float4(a, b);
            }
        "#;
        let dxbc = compile_hlsl_to_dxbc(
            fast_hlsl,
            &HlslCompileOptions {
                source_name: "pow_fast.hlsl",
                entry_point: "PS_Main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile fast pow");
        let words = extract_shex_words(&dxbc);
        assert!(
            words
                .iter()
                .any(|&w| (w & 0x7FF) == u32::from(sm5_emit::OP_MUL)),
            "expected SM5 mul for integer pow"
        );
        assert!(
            !words
                .iter()
                .any(|&w| (w & 0x7FF) == u32::from(sm5_emit::OP_LOG)
                    || (w & 0x7FF) == u32::from(sm5_emit::OP_EXP)),
            "small integer pow must avoid transcendental log/exp"
        );
        compile_and_validate_spirv(fast_hlsl, "PS_Main", "ps_5_0", &[]);

        let frac_hlsl = r#"
            float4 PS_Main(float4 c : COLOR0) : SV_TARGET0 {
                return float4(pow(max(c.rgb, 0.001f), 2.1f), 1.0f);
            }
        "#;
        compile_and_validate_spirv(frac_hlsl, "PS_Main", "ps_5_0", &[]);
    }

    #[test]
    fn constant_buffer_struct_typedef_and_zero_init_cast_compile() {
        let cs_hlsl = r#"
            struct NagaConstants {
                int first_vertex;
                int first_instance;
                uint other;
            };
            ConstantBuffer<NagaConstants> _NagaConstants : register(b0);
            ByteAddressBuffer src : register(t0);
            RWByteAddressBuffer dst : register(u0);

            [numthreads(64, 1, 1)]
            void main(uint3 gid : SV_DispatchThreadID) {
                uint n = (uint)0;
                bool done = (bool)0;
                if (gid.x >= 64u || done) {
                    return;
                }
                n = asuint(src.Load(gid.x * 4u)) + uint(_NagaConstants.other);
                dst.Store(gid.x * 4u, asuint(n));
            }
        "#;
        compile_and_validate_spirv(cs_hlsl, "main", "cs_5_1", &[]);

        let vs_hlsl = r#"
            struct NagaConstants {
                int first_vertex;
                int first_instance;
                uint other;
            };
            ConstantBuffer<NagaConstants> _NagaConstants : register(b1);
            struct Uniforms {
                float4 tint;
                float4 params;
            };
            cbuffer u : register(b0) { Uniforms u; }
            struct VsOut {
                float4 pos : SV_Position;
                float4 color : LOC0;
            };
            typedef float2 ret_arr3_f2[3];
            ret_arr3_f2 make_pos(float2 a, float2 b, float2 c) {
                float2 ret[3] = { a, b, c };
                return ret;
            }
            VsOut vs_main(uint vid : SV_VertexID) {
                float2 positions[3] = make_pos(float2(-0.5, -0.5), float2(0.5, -0.5), float2(0.0, 0.5));
                VsOut out_ = (VsOut)0;
                uint idx = min(uint(_NagaConstants.first_vertex + vid), 2u);
                out_.pos = float4(positions[idx], 0.0, 1.0);
                out_.color = u.tint + u.params * 0.05;
                const VsOut vsout = out_;
                return vsout;
            }
        "#;
        compile_and_validate_spirv(vs_hlsl, "vs_main", "vs_5_1", &[]);
    }

    #[test]
    fn sm51_register_spaces_preserved_through_dxbc_and_spirv() {
        let cs_hlsl = r#"
            RWStructuredBuffer<uint> out_buf : register(u0, space1);
            RWStructuredBuffer<uint> alt_buf : register(u0, space0);
            cbuffer Params : register(b2, space3) {
                uint mask_val;
            };
            Texture2D<float4> tex0 : register(t1, space2);
            SamplerState smp0 : register(s1, space2);

            [numthreads(64, 1, 1)]
            void cs_main(uint3 tid : SV_DispatchThreadID) {
                if (tid.x < 1024u) {
                    uint t = (uint)(tex0.SampleLevel(smp0, float2(0.5, 0.5), 0.0).x * 255.0);
                    uint v = (tid.x * 2654435761u) ^ mask_val ^ t;
                    out_buf[tid.x] = v;
                    alt_buf[tid.x] = v ^ 1u;
                }
            }
        "#;
        let compiled = compile_and_validate_spirv(cs_hlsl, "cs_main", "cs_5_1", &[]);
        let has_uav_space1 = compiled.bindings.iter().any(|b| {
            b.kind == crate::dxbc::DxbcBindingKind::StructuredUav && b.space == 1 && b.register == 0
        });
        let has_uav_space0 = compiled.bindings.iter().any(|b| {
            b.kind == crate::dxbc::DxbcBindingKind::StructuredUav && b.space == 0 && b.register == 0
        });
        let has_cb_space3 = compiled.bindings.iter().any(|b| {
            b.kind == crate::dxbc::DxbcBindingKind::ConstantBuffer
                && b.space == 3
                && b.register == 2
        });
        let has_tex_space2 = compiled.bindings.iter().any(|b| {
            b.kind == crate::dxbc::DxbcBindingKind::TextureSrv && b.space == 2 && b.register == 1
        });
        let has_smp_space2 = compiled.bindings.iter().any(|b| {
            b.kind == crate::dxbc::DxbcBindingKind::Sampler && b.space == 2 && b.register == 1
        });
        assert!(
            has_uav_space1,
            "missing u0, space1: {:?}",
            compiled.bindings
        );
        assert!(
            has_uav_space0,
            "missing u0, space0: {:?}",
            compiled.bindings
        );
        assert!(has_cb_space3, "missing b2, space3: {:?}", compiled.bindings);
        assert!(
            has_tex_space2,
            "missing t1, space2: {:?}",
            compiled.bindings
        );
        assert!(
            has_smp_space2,
            "missing s1, space2: {:?}",
            compiled.bindings
        );

        let mut spv_bindings: Vec<u32> =
            compiled.bindings.iter().map(|b| b.spirv_binding).collect();
        spv_bindings.sort_unstable();
        spv_bindings.dedup();
        assert_eq!(
            spv_bindings.len(),
            compiled.bindings.len(),
            "all SM5.1 space bindings must map to distinct SPIR-V bindings: {:?}",
            compiled.bindings
        );
    }

    #[test]
    fn mat4_truncation_cast_to_mat3_compiles_to_spirv() {
        let vs_hlsl = r#"
            cbuffer VsUniforms : register(b0, space1) {
                float4x4 mvp;
                float4x4 model;
            };
            struct VSIn {
                float3 pos : TEXCOORD0;
                float3 nrm : TEXCOORD1;
            };
            struct VSOut {
                float4 pos : SV_Position;
                float3 nrm : TEXCOORD0;
            };
            VSOut vs_main(VSIn v) {
                VSOut o;
                o.pos = mul(mvp, float4(v.pos, 1.0));
                o.nrm = mul((float3x3)model, v.nrm);
                return o;
            }
        "#;
        let compiled = compile_and_validate_spirv(vs_hlsl, "vs_main", "vs_5_1", &[]);
        assert!(compiled.spirv.validation.uses_uniform_buffers);
    }

    #[test]
    fn sm51_sampler_descriptor_array_and_static_const_sampler_compile_to_spirv() {
        let ps_hlsl = r#"
            Texture2D<float4> tex0_ : register(t0);
            SamplerState nagaSamplerHeap[2048] : register(s0, space0);
            SamplerComparisonState nagaComparisonSamplerHeap[2048] : register(s2048, space0);
            StructuredBuffer<uint> nagaGroup0SamplerIndexArray : register(t1, space0);
            static const SamplerState samp0_ = nagaSamplerHeap[nagaGroup0SamplerIndexArray[0]];
            struct PSIn {
                float4 pos : SV_Position;
                float2 uv : LOC1;
            };
            float4 fs_main(PSIn p) : SV_Target0 {
                return tex0_.Sample(samp0_, p.uv);
            }
        "#;
        let compiled = compile_and_validate_spirv(ps_hlsl, "fs_main", "ps_5_1", &[]);
        let has_bindless_smp = compiled.bindings.iter().any(|b| {
            b.kind == crate::dxbc::DxbcBindingKind::BindlessSamplerArray
                && b.spirv_binding == crate::sm5_spirv::SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY
        });
        assert!(
            has_bindless_smp,
            "missing BindlessSamplerArray binding: {:?}",
            compiled.bindings
        );
        let has_idx_buf = compiled.bindings.iter().any(|b| {
            b.kind == crate::dxbc::DxbcBindingKind::StructuredSrv && b.space == 0 && b.register == 1
        });
        assert!(
            has_idx_buf,
            "missing StructuredSrv index array t1: {:?}",
            compiled.bindings
        );
    }
}
