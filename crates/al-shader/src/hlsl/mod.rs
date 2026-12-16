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
pub(crate) enum ShaderTarget {
    Vertex,
    Pixel,
    Compute,
}

impl ShaderTarget {
    pub(crate) fn parse(target: &str, source_name: &str) -> Result<Self, HlslCompileError> {
        let lower = target.trim().to_ascii_lowercase();
        if lower.starts_with("vs_") {
            Ok(Self::Vertex)
        } else if lower.starts_with("ps_") {
            Ok(Self::Pixel)
        } else if lower.starts_with("cs_") {
            Ok(Self::Compute)
        } else {
            Err(HlslCompileError::new(
                source_name,
                1,
                1,
                "X3500",
                format!("unsupported shader target `{target}` (expected vs_*, ps_*, or cs_*)"),
            ))
        }
    }

    pub(crate) const fn stage_code(self) -> u16 {
        match self {
            Self::Pixel => 0,
            Self::Vertex => 1,
            Self::Compute => 5,
        }
    }
}

/// Compiles HLSL source text into a validated `DXBC` SM5 container byte stream.
pub fn compile_hlsl_to_dxbc(
    source: &str,
    opts: &HlslCompileOptions<'_>,
) -> Result<Vec<u8>, HlslCompileError> {
    let target = ShaderTarget::parse(opts.target, opts.source_name)?;
    let _ = opts.flags;
    let expanded = preproc::preprocess(source, opts.source_name, opts.defines)?;
    let tu = parser::parse_hlsl(&expanded, opts.source_name)?;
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
}
