//! Pure-Rust zero-dependency HLSL SM5 compiler (`hlsl` -> `DXBC` `RDEF`/`ISGN`/`OSGN`/`SHEX`).

mod ast;
mod dx12u_spirv;
mod intrinsics;
mod lower;
mod parser;
mod preproc;
mod sm5_emit;

use std::fmt;

use crate::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container, DxbcSpirvBinding};
use crate::ir::ShaderStage;
use crate::passes::WaveTarget;
use crate::spirv::SpirvCompileResult;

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
    Geometry,
    Hull,
    Domain,
    Compute,
    Mesh,
    Amplification,
    Library,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShaderTarget {
    pub stage: ShaderStageKind,
    pub sm_major: u8,
    pub sm_minor: u8,
}

impl ShaderTarget {
    pub(crate) fn parse(target: &str, source_name: &str) -> Result<Self, HlslCompileError> {
        let lower = target.trim().to_ascii_lowercase();
        let (stage, rest) = if let Some(r) = lower.strip_prefix("vs_") {
            (ShaderStageKind::Vertex, r)
        } else if let Some(r) = lower.strip_prefix("ps_") {
            (ShaderStageKind::Pixel, r)
        } else if let Some(r) = lower.strip_prefix("gs_") {
            (ShaderStageKind::Geometry, r)
        } else if let Some(r) = lower.strip_prefix("hs_") {
            (ShaderStageKind::Hull, r)
        } else if let Some(r) = lower.strip_prefix("ds_") {
            (ShaderStageKind::Domain, r)
        } else if let Some(r) = lower.strip_prefix("cs_") {
            (ShaderStageKind::Compute, r)
        } else if let Some(r) = lower.strip_prefix("ms_") {
            (ShaderStageKind::Mesh, r)
        } else if let Some(r) = lower.strip_prefix("as_") {
            (ShaderStageKind::Amplification, r)
        } else if let Some(r) = lower.strip_prefix("lib_") {
            (ShaderStageKind::Library, r)
        } else {
            return Err(HlslCompileError::new(
                source_name,
                1,
                1,
                "X3500",
                format!(
                    "unsupported shader target `{target}` (expected vs_*, ps_*, gs_*, hs_*, ds_*, cs_*, ms_*, as_*, or lib_*)"
                ),
            ));
        };
        let sm_major = if rest.starts_with("6_") {
            6
        } else if rest.starts_with("5_") {
            5
        } else {
            4
        };
        let sm_minor = if rest == "5_1" || rest.starts_with("6_") {
            1
        } else {
            0
        };
        Ok(Self {
            stage,
            sm_major,
            sm_minor,
        })
    }

    pub(crate) const fn stage_code(self) -> u16 {
        match self.stage {
            ShaderStageKind::Pixel => 0,
            ShaderStageKind::Vertex => 1,
            ShaderStageKind::Geometry => 2,
            ShaderStageKind::Hull => 3,
            ShaderStageKind::Domain => 4,
            ShaderStageKind::Compute => 5,
            ShaderStageKind::Mesh => 6,
            ShaderStageKind::Amplification => 7,
            ShaderStageKind::Library => 8,
        }
    }

    pub(crate) const fn is_sm51(self) -> bool {
        self.sm_minor >= 1
    }

    pub(crate) const fn is_sm6(self) -> bool {
        self.sm_major >= 6
    }

    pub(crate) const fn is_dx12u_direct(self) -> bool {
        matches!(
            self.stage,
            ShaderStageKind::Mesh | ShaderStageKind::Amplification | ShaderStageKind::Library
        )
    }
}

/// Output artifact from [`compile_hlsl_to_spirv`], covering both SM5 DXBC-lowered stages
/// and direct DX12 Ultimate stages (`ms_6_5`/`ms_6_6`, `as_6_5`/`as_6_6`, `lib_6_3`/`lib_6_5`).
#[derive(Debug, Clone)]
pub struct CompiledHlslSpirv {
    pub entry_point: String,
    pub stage: ShaderStage,
    pub bindings: Vec<DxbcSpirvBinding>,
    pub workgroup_size: [u32; 3],
    pub spirv: SpirvCompileResult,
}

/// Compiles HLSL source text into a validated `DXBC` SM5 container byte stream.
pub fn compile_hlsl_to_dxbc(
    source: &str,
    opts: &HlslCompileOptions<'_>,
) -> Result<Vec<u8>, HlslCompileError> {
    let target = ShaderTarget::parse(opts.target, opts.source_name)?;
    if target.is_dx12u_direct() {
        return Err(HlslCompileError::new(
            opts.source_name,
            1,
            1,
            "X3500",
            format!(
                "target `{}` is a DX12 Ultimate SM6+ stage; use compile_hlsl_to_spirv instead of SM5 DXBC output",
                opts.target
            ),
        ));
    }
    // Spec: d3dcompiler.h `D3DCOMPILE_PACK_MATRIX_ROW_MAJOR = 0x0000_0008`
    let default_row_major = (opts.flags & 0x0000_0008) != 0;
    let expanded = preproc::preprocess(source, opts.source_name, opts.defines)?;
    let tu = parser::parse_hlsl(&expanded, opts.source_name, default_row_major)?;
    lower::Lowerer::compile_entry(tu, opts.source_name, opts.entry_point, target)
}

/// Compiles HLSL source text directly into validated SPIR-V 1.5.
///
/// - For `ms_6_5`/`ms_6_6`, `as_6_5`/`as_6_6`, and `lib_6_3`/`lib_6_5`, lowers the HLSL AST
///   directly to `SPV_EXT_mesh_shader` or `SPV_KHR_ray_tracing` SPIR-V 1.5.
/// - For `vs_*`, `ps_*`, `gs_*`, `hs_*`, `ds_*`, and `cs_*`, delegates through the existing
///   `compile_hlsl_to_dxbc` -> `lower_dxbc_to_spirv` pipeline.
pub fn compile_hlsl_to_spirv(
    source: &str,
    opts: &HlslCompileOptions<'_>,
) -> Result<CompiledHlslSpirv, HlslCompileError> {
    let target = ShaderTarget::parse(opts.target, opts.source_name)?;
    if target.is_dx12u_direct() {
        let default_row_major = (opts.flags & 0x0000_0008) != 0;
        let expanded = preproc::preprocess(source, opts.source_name, opts.defines)?;
        let tu = parser::parse_hlsl(&expanded, opts.source_name, default_row_major)?;
        let out = dx12u_spirv::compile_dx12u_hlsl_to_spirv(
            tu,
            opts.source_name,
            opts.entry_point,
            target,
        )?;
        return Ok(CompiledHlslSpirv {
            entry_point: opts.entry_point.to_owned(),
            stage: out.stage,
            bindings: out.bindings,
            workgroup_size: out.workgroup_size,
            spirv: out.spirv,
        });
    }
    let dxbc = compile_hlsl_to_dxbc(source, opts)?;
    let container = parse_dxbc_container(&dxbc).map_err(|e| {
        HlslCompileError::new(
            opts.source_name,
            1,
            1,
            "X3500",
            format!("parse_dxbc_container failed: {e}"),
        )
    })?;
    let lowered = lower_dxbc_to_spirv(&container, opts.entry_point, WaveTarget::Wave32, None)
        .map_err(|e| {
            HlslCompileError::new(
                opts.source_name,
                1,
                1,
                "X3500",
                format!("lower_dxbc_to_spirv failed: {e}"),
            )
        })?;
    Ok(CompiledHlslSpirv {
        entry_point: opts.entry_point.to_owned(),
        stage: lowered.stage,
        bindings: lowered.bindings,
        workgroup_size: lowered.workgroup_size,
        spirv: lowered.spirv,
    })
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
            ("float4", "", "X3013", "expects 1..=3 argument"),
            (
                "float4",
                "int3(0,0,0), int2(1,1), int2(0,0), int2(0,0)",
                "X3013",
                "expects 1..=3 argument",
            ),
            ("float4", "int2(1,0)", "X3017", "int3(x, y, mip)"),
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
        // Non-constant offset must fail cleanly with X3017
        let dyn_off_src = "
            Texture2D<float4> tex : register(t0);
            float4 main(float4 pos : SV_Position) : SV_Target {
                int2 off = int2((int)pos.x, (int)pos.y);
                return tex.Load(int3(0, 0, 0), off);
            }";
        let err = compile_hlsl_to_dxbc(
            dyn_off_src,
            &HlslCompileOptions {
                source_name: "load_off.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .unwrap_err();
        assert!(
            err.message.contains("X3017") && err.message.contains("constant int2"),
            "{err}"
        );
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
        // SPIR-V OpDPdxCoarse (213) and OpDPdyCoarse (214) must be emitted rather than constant zero gradients.
        assert!(
            compiled
                .spirv
                .words
                .windows(4)
                .any(|w| (w[0] & 0xFFFF) == 213),
            "SPIR-V must contain OpDPdxCoarse for ddx()"
        );
        assert!(
            compiled
                .spirv
                .words
                .windows(4)
                .any(|w| (w[0] & 0xFFFF) == 214),
            "SPIR-V must contain OpDPdyCoarse for ddy()"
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

    fn spv_ops(words: &[u32]) -> Vec<u16> {
        let mut out = Vec::new();
        let mut idx = 5usize;
        while idx < words.len() {
            let wc = (words[idx] >> 16) as usize;
            let op = (words[idx] & 0xFFFF) as u16;
            out.push(op);
            idx += wc.max(1);
        }
        out
    }

    #[test]
    fn texture_load_variants_and_offsets_emit_ld_and_ld_ms_to_spirv() {
        let ps_hlsl = r#"
            Texture2D<uint4> texU : register(t0);
            Texture2D<float> texF : register(t1);
            Texture2DArray<float4> texArr : register(t2);
            Texture3D<float4> tex3D : register(t3);
            Texture2DMS<float4, 4> texMs : register(t4);
            Buffer<float4> buf : register(t5);
            RWTexture2D<float4> rwTex : register(u0);

            float4 main(float4 pos : SV_Position) : SV_Target {
                uint4 u = texU.Load(int3(1, 2, 0), int2(1, -1));
                float f = texF.Load(int3(2, 3, 0));
                float4 a = texArr.Load(int4(1, 2, 3, 0), int2(0, 1));
                float4 v = tex3D.Load(int4(1, 2, 3, 0), int3(1, 0, -1));
                float4 m = texMs.Load(int2(1, 2), 2);
                float4 b = buf.Load(3);
                float4 r = rwTex.Load(int2(4, 5));
                return float4(u) * 0.01 + float4(f, f, f, f) + a + v + m + b + r;
            }
        "#;
        let dxbc = compile_hlsl_to_dxbc(
            ps_hlsl,
            &HlslCompileOptions {
                source_name: "tex_load_variants.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile texture load variants");
        let parsed = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse DXBC");
        let prog = parsed.sm5_program.as_ref().expect("SHEX");
        let ld_count = prog
            .instructions
            .iter()
            .filter(|i| i.opcode == crate::dxbc::Sm5Opcode::Ld)
            .count();
        let ld_ms_count = prog
            .instructions
            .iter()
            .filter(|i| i.opcode == crate::dxbc::Sm5Opcode::LdMs)
            .count();
        let ld_uav_count = prog
            .instructions
            .iter()
            .filter(|i| i.opcode == crate::dxbc::Sm5Opcode::LdUavTyped)
            .count();
        assert_eq!(ld_count, 5, "expected 5 ld ops");
        assert_eq!(ld_ms_count, 1, "expected 1 ld_ms op");
        assert_eq!(ld_uav_count, 1, "expected 1 ld_uav_typed op");

        let spv = compile_and_validate_spirv(ps_hlsl, "main", "ps_5_0", &[]);
        let ops = spv_ops(&spv.spirv.words);
        assert!(
            ops.iter().filter(|&&o| o == 95).count() >= 6,
            "expected >= 6 OpImageFetch (95)"
        );
        assert!(ops.contains(&98), "expected OpImageRead (98)");
    }

    #[test]
    fn get_dimensions_across_textures_and_buffers_emit_resinfo_bufinfo_and_spirv() {
        let cs_hlsl = r#"
            Texture2D<float4> t2d : register(t0);
            Texture2DArray<float4> t2da : register(t1);
            Texture3D<float4> t3d : register(t2);
            TextureCube<float4> tcube : register(t3);
            Texture2DMS<float4, 4> tms : register(t4);
            Buffer<float4> tbuf : register(t5);
            StructuredBuffer<float4> sbuf : register(t6);
            ByteAddressBuffer rbuf : register(t7);
            RWTexture2D<float4> rw2d : register(u0);
            RWStructuredBuffer<uint> outBuf : register(u1);
            RWByteAddressBuffer rwraw : register(u2);

            [numthreads(1, 1, 1)]
            void main() {
                uint w = 0u;
                uint h = 0u;
                uint d = 0u;
                uint lv = 0u;
                uint sc = 0u;
                uint stride = 0u;
                t2d.GetDimensions(0u, w, h, lv);
                outBuf[0] = w + h + lv;
                t2da.GetDimensions(0u, w, h, d, lv);
                outBuf[1] = w + h + d + lv;
                t3d.GetDimensions(0u, w, h, d, lv);
                outBuf[2] = w + h + d + lv;
                tcube.GetDimensions(0u, w, h, lv);
                outBuf[3] = w + h + lv;
                tms.GetDimensions(w, h, sc);
                outBuf[4] = w + h + sc;
                tbuf.GetDimensions(w);
                outBuf[5] = w;
                rw2d.GetDimensions(w, h);
                outBuf[6] = w + h;
                sbuf.GetDimensions(w, stride);
                outBuf[7] = w + stride;
                outBuf.GetDimensions(w, stride);
                outBuf[8] = w + stride;
                rbuf.GetDimensions(w);
                outBuf[9] = w;
                rwraw.GetDimensions(w);
                outBuf[10] = w;
            }
        "#;
        let dxbc = compile_hlsl_to_dxbc(
            cs_hlsl,
            &HlslCompileOptions {
                source_name: "getdims.hlsl",
                entry_point: "main",
                target: "cs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile GetDimensions shader");
        let parsed = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse DXBC");
        let prog = parsed.sm5_program.as_ref().expect("SHEX");
        let resinfo_n = prog
            .instructions
            .iter()
            .filter(|i| i.opcode == crate::dxbc::Sm5Opcode::Resinfo)
            .count();
        let bufinfo_n = prog
            .instructions
            .iter()
            .filter(|i| i.opcode == crate::dxbc::Sm5Opcode::Bufinfo)
            .count();
        assert_eq!(resinfo_n, 7, "expected 7 resinfo instructions");
        assert_eq!(bufinfo_n, 4, "expected 4 bufinfo instructions");

        let spv = compile_and_validate_spirv(cs_hlsl, "main", "cs_5_0", &[]);
        let ops = spv_ops(&spv.spirv.words);
        assert!(ops.contains(&103), "expected OpImageQuerySizeLod (103)");
        assert!(ops.contains(&104), "expected OpImageQuerySize (104)");
        assert!(ops.contains(&106), "expected OpImageQueryLevels (106)");
        assert!(ops.contains(&107), "expected OpImageQuerySamples (107)");
        assert!(ops.contains(&68), "expected OpArrayLength (68)");
    }

    #[test]
    fn gather_and_lod_intrinsics_emit_gather4_lod_and_spirv() {
        let ps_hlsl = r#"
            Texture2D<float4> tex : register(t0);
            Texture2DArray<float4> texArr : register(t1);
            TextureCube<float4> texCube : register(t2);
            SamplerState samp : register(s0);
            SamplerComparisonState cmpSamp : register(s1);

            float4 main(float4 pos : SV_Position) : SV_Target {
                float2 uv = pos.xy * 0.01;
                int2 dynOff = int2((int)pos.x & 3, (int)pos.y & 3);
                float4 g0 = tex.Gather(samp, uv);
                float4 gr = tex.GatherRed(samp, uv, int2(1, 0));
                float4 gg = tex.GatherGreen(samp, uv);
                float4 gb = tex.GatherBlue(samp, uv, dynOff);
                float4 ga = tex.GatherAlpha(samp, uv);
                float4 gc = tex.GatherCmp(cmpSamp, uv, 0.5, int2(0, 1));
                float4 gArr = texArr.GatherRed(samp, float3(uv, 1.0));
                float4 gCube = texCube.GatherGreen(samp, float3(uv, 1.0));
                float lodC = tex.CalculateLevelOfDetail(samp, uv);
                float lodU = tex.CalculateLevelOfDetailUnclamped(samp, uv);
                return g0 + gr + gg + gb + ga + gc + gArr + gCube + float4(lodC, lodU, 0.0, 1.0);
            }
        "#;
        let dxbc = compile_hlsl_to_dxbc(
            ps_hlsl,
            &HlslCompileOptions {
                source_name: "gather_lod.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile Gather/LOD shader");
        let parsed = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse DXBC");
        let prog = parsed.sm5_program.as_ref().expect("SHEX");
        assert!(prog
            .instructions
            .iter()
            .any(|i| i.opcode == crate::dxbc::Sm5Opcode::Gather4));
        assert!(prog
            .instructions
            .iter()
            .any(|i| i.opcode == crate::dxbc::Sm5Opcode::Gather4Po));
        assert!(prog
            .instructions
            .iter()
            .any(|i| i.opcode == crate::dxbc::Sm5Opcode::Gather4C));
        assert_eq!(
            prog.instructions
                .iter()
                .filter(|i| i.opcode == crate::dxbc::Sm5Opcode::Lod)
                .count(),
            2
        );

        let spv = compile_and_validate_spirv(ps_hlsl, "main", "ps_5_0", &[]);
        let ops = spv_ops(&spv.spirv.words);
        assert!(ops.contains(&96), "expected OpImageGather (96)");
        assert!(ops.contains(&97), "expected OpImageDrefGather (97)");
        assert!(ops.contains(&105), "expected OpImageQueryLod (105)");
    }

    #[test]
    fn raw_buffer_load_store_and_interlocked_atomics_emit_valid_spirv() {
        let cs_hlsl = r#"
            ByteAddressBuffer rawSrc : register(t0);
            RWByteAddressBuffer rawDst : register(u0);
            RWStructuredBuffer<uint> uBuf : register(u1);
            RWStructuredBuffer<int> sBuf : register(u2);
            groupshared uint gWords[16];

            [numthreads(4, 1, 1)]
            void main(uint3 tid : SV_DispatchThreadID) {
                uint a = tid.x * 16u;
                uint v1 = rawSrc.Load(a);
                uint2 v2 = rawSrc.Load2(a);
                uint3 v3 = rawSrc.Load3(a);
                uint4 v4 = rawSrc.Load4(a);
                rawDst.Store(a, v1);
                rawDst.Store2(a + 16u, v2);
                rawDst.Store3(a + 32u, v3);
                rawDst.Store4(a + 48u, v4);

                uint orig = 0u;
                InterlockedAdd(uBuf[0], 1u, orig);
                InterlockedAnd(uBuf[1], 0xFFu);
                InterlockedOr(uBuf[2], 0x10u);
                InterlockedXor(uBuf[3], 0x05u);
                InterlockedMin(uBuf[4], v1);
                InterlockedMax(uBuf[5], orig);
                InterlockedExchange(uBuf[6], v1, orig);
                InterlockedCompareStore(uBuf[7], 0u, 1u);
                InterlockedCompareExchange(uBuf[8], 0u, 2u, orig);

                int sOrig = 0;
                InterlockedMin(sBuf[0], -5, sOrig);
                InterlockedMax(sBuf[1], 10);

                InterlockedAdd(gWords[tid.x], v1, orig);
                GroupMemoryBarrierWithGroupSync();
                uBuf[9] = orig + gWords[0];
            }
        "#;
        let dxbc = compile_hlsl_to_dxbc(
            cs_hlsl,
            &HlslCompileOptions {
                source_name: "raw_atomics.hlsl",
                entry_point: "main",
                target: "cs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile raw + atomics shader");
        let parsed = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse DXBC");
        let prog = parsed.sm5_program.as_ref().expect("SHEX");
        assert!(prog
            .instructions
            .iter()
            .any(|i| i.opcode == crate::dxbc::Sm5Opcode::DclResourceRaw));
        assert!(prog
            .instructions
            .iter()
            .any(|i| i.opcode == crate::dxbc::Sm5Opcode::DclUavRaw));
        assert_eq!(
            prog.instructions
                .iter()
                .filter(|i| i.opcode == crate::dxbc::Sm5Opcode::LdRaw)
                .count(),
            4
        );
        assert_eq!(
            prog.instructions
                .iter()
                .filter(|i| i.opcode == crate::dxbc::Sm5Opcode::StoreRaw)
                .count(),
            4
        );

        let spv = compile_and_validate_spirv(cs_hlsl, "main", "cs_5_0", &[]);
        let ops = spv_ops(&spv.spirv.words);
        for &(label, op) in &[
            ("OpAtomicExchange", 229u16),
            ("OpAtomicCompareExchange", 230),
            ("OpAtomicIAdd", 234),
            ("OpAtomicSMin", 236),
            ("OpAtomicUMin", 237),
            ("OpAtomicSMax", 238),
            ("OpAtomicUMax", 239),
            ("OpAtomicAnd", 240),
            ("OpAtomicOr", 241),
            ("OpAtomicXor", 242),
        ] {
            assert!(ops.contains(&op), "expected {label} ({op}) in SPIR-V");
        }
    }

    #[test]
    fn resource_intrinsic_diagnostics_reject_bad_arity_and_types() {
        let cases = [
            (
                "ps_5_0",
                "Texture2D<float4> t : register(t0); SamplerState s : register(s0);
                 float4 main() : SV_Target { return t.GatherCmp(s, float2(0.5, 0.5)); }",
                "X3013",
            ),
            (
                "cs_5_0",
                "Texture2D<float4> t : register(t0); SamplerState s : register(s0);
                 [numthreads(1,1,1)] void main() { float l = t.CalculateLevelOfDetail(s, float2(0.5, 0.5)); }",
                "X3020",
            ),
            (
                "cs_5_0",
                "[numthreads(1,1,1)] void main() { uint x = 0u; InterlockedAdd(x, 1u); }",
                "X3025",
            ),
            (
                "cs_5_0",
                "ByteAddressBuffer b : register(t0);
                 [numthreads(1,1,1)] void main() { uint w = 0u; uint h = 0u; b.GetDimensions(w, h); }",
                "X3013",
            ),
        ];
        for (target, src, code) in cases {
            let err = compile_hlsl_to_dxbc(
                src,
                &HlslCompileOptions {
                    source_name: "diag.hlsl",
                    entry_point: "main",
                    target,
                    defines: &[],
                    flags: 0,
                },
            )
            .unwrap_err();
            assert!(
                err.message.contains(code),
                "expected {code} for `{target}`, got: {err}"
            );
        }
    }

    #[test]
    fn entry300_wgpu30_egui_naga_hlsl_resource_params_and_aliases_compile() {
        let egui_hlsl = r#"
            struct Locals {
                float2 screen_size_in_points;
                uint dithering;
                uint predictable_texture_filtering;
            };
            cbuffer r_locals : register(b0) {
                Locals r_locals;
            };
            Texture2D<float4> r_tex_color : register(t0, space1);
            SamplerState r_tex_sampler : register(s0, space1);
            static const Texture2D<float4> r_tex_alias = r_tex_color;

            struct VertexOutput {
                float4 position : SV_Position;
                float4 color : LOC0;
                float2 tex_coord : LOC1;
            };

            uint2 NagaDimensions2D(Texture2D<float4> tex) {
                uint4 ret;
                tex.GetDimensions(0, ret.x, ret.y, ret.z);
                return ret.xy;
            }

            float4 sample_level_forwarded(Texture2D<float4> inner_tex, SamplerState inner_samp, float2 uv) {
                return inner_tex.SampleLevel(inner_samp, uv, 0.0f);
            }

            float4 sample_predictable(Texture2D<float4> tex, SamplerState samp, float2 uv) {
                float2 dims = float2(NagaDimensions2D(tex));
                float2 texel = uv * dims - 0.5f;
                int2 base = int2(floor(texel));
                float2 frac_uv = frac(texel);
                float4 c00 = tex.Load(int3(base, 0));
                float4 c10 = tex.Load(int3(base + int2(1, 0), 0));
                float4 c_hw = sample_level_forwarded(tex, samp, uv);
                return lerp(lerp(c00, c10, frac_uv.x), c_hw, 0.5f);
            }

            float3 gamma_from_linear_rgb(float3 rgb) {
                float3 cutoff = step(float3(0.0031308f, 0.0031308f, 0.0031308f), rgb);
                float3 lower = rgb * 12.92f;
                float3 higher = 1.055f * pow(max(rgb, float3(0.0f, 0.0f, 0.0f)), 1.0f / 2.4f) - 0.055f;
                return lerp(lower, higher, cutoff);
            }

            float4 gamma_from_linear_rgba(float4 linear_rgba) {
                return float4(gamma_from_linear_rgb(linear_rgba.rgb), linear_rgba.a);
            }

            float3 linear_from_gamma_rgb(float3 srgb) {
                float3 cutoff = step(float3(0.04045f, 0.04045f, 0.04045f), srgb);
                float3 lower = srgb / 12.92f;
                float3 higher = pow(max((srgb + 0.055f) / 1.055f, float3(0.0f, 0.0f, 0.0f)), 2.4f);
                return lerp(lower, higher, cutoff);
            }

            float interleaved_gradient_noise(float2 n) {
                float f = 0.06711056f * n.x + 0.00583715f * n.y;
                return frac(52.9829189f * frac(f));
            }

            VertexOutput vs_main(
                float2 a_pos : LOC0,
                float2 a_tc : LOC1,
                uint a_srgba : LOC2
            ) {
                VertexOutput out_ = (VertexOutput)0;
                out_.tex_coord = a_tc;
                float r = float(a_srgba & 255u) / 255.0f;
                float g = float((a_srgba >> 8u) & 255u) / 255.0f;
                float b = float((a_srgba >> 16u) & 255u) / 255.0f;
                float a = float((a_srgba >> 24u) & 255u) / 255.0f;
                out_.color = float4(r, g, b, a);
                out_.position = float4(
                    2.0f * a_pos.x / r_locals.screen_size_in_points.x - 1.0f,
                    1.0f - 2.0f * a_pos.y / r_locals.screen_size_in_points.y,
                    0.0f,
                    1.0f
                );
                return out_;
            }

            float4 fs_main_gamma_framebuffer(VertexOutput in_) : SV_Target0 {
                float4 tex_linear = float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r_locals.predictable_texture_filtering != 0u) {
                    tex_linear = sample_predictable(r_tex_color, r_tex_sampler, in_.tex_coord);
                } else {
                    float2 _sz = float2(NagaDimensions2D(r_tex_alias));
                    Texture2D<float4> local_tex = r_tex_color;
                    tex_linear = local_tex.Sample(r_tex_sampler, in_.tex_coord + float2(0.0f, 0.0f) / max(_sz, float2(1.0f, 1.0f)));
                }
                float4 out_color = in_.color * gamma_from_linear_rgba(tex_linear);
                if (r_locals.dithering != 0u) {
                    float n = interleaved_gradient_noise(in_.position.xy) - 0.5f;
                    out_color.rgb += float3(n, n, n) / 255.0f;
                }
                return out_color;
            }

            float4 fs_main_linear_framebuffer(VertexOutput in_) : SV_Target0 {
                float4 tex_linear = r_tex_color.Sample(r_tex_sampler, in_.tex_coord);
                float3 c_lin = linear_from_gamma_rgb(in_.color.rgb);
                return float4(c_lin, in_.color.a) * tex_linear;
            }
        "#;

        let _vs = compile_and_validate_spirv(egui_hlsl, "vs_main", "vs_5_1", &[]);
        let fs_gamma =
            compile_and_validate_spirv(egui_hlsl, "fs_main_gamma_framebuffer", "ps_5_1", &[]);
        let _fs_linear =
            compile_and_validate_spirv(egui_hlsl, "fs_main_linear_framebuffer", "ps_5_1", &[]);

        assert!(
            fs_gamma
                .bindings
                .iter()
                .any(|b| b.kind == crate::dxbc::DxbcBindingKind::TextureSrv
                    && b.space == 1
                    && b.register == 0),
            "expected canonical r_tex_color binding t0, space1 in {:?}",
            fs_gamma.bindings
        );
        assert!(
            fs_gamma
                .bindings
                .iter()
                .any(|b| b.kind == crate::dxbc::DxbcBindingKind::Sampler
                    && b.space == 1
                    && b.register == 0),
            "expected canonical r_tex_sampler binding s0, space1 in {:?}",
            fs_gamma.bindings
        );

        // SM 5.1 bindless sampler heap variant passed into helper alongside r_tex_color.
        let bindless_egui = r#"
            Texture2D<float4> r_tex_color : register(t0, space1);
            SamplerState nagaSamplerHeap[2048] : register(s0, space0);
            StructuredBuffer<uint> nagaGroup1SamplerIndexArray : register(t1, space0);
            static const SamplerState r_tex_sampler = nagaSamplerHeap[nagaGroup1SamplerIndexArray[0]];

            struct PSIn {
                float4 pos : SV_Position;
                float4 color : LOC0;
                float2 uv : LOC1;
            };

            uint2 NagaDimensions2D(Texture2D<float4> tex) {
                uint4 ret;
                tex.GetDimensions(0, ret.x, ret.y, ret.z);
                return ret.xy;
            }

            float4 sample_with_heap(Texture2D<float4> tex, SamplerState samp, float2 uv) {
                float2 sz = float2(NagaDimensions2D(tex));
                return tex.Sample(samp, uv) * (sz.x > 0.0f ? 1.0f : 0.0f);
            }

            float4 fs_main(PSIn p) : SV_Target0 {
                return p.color * sample_with_heap(r_tex_color, r_tex_sampler, p.uv);
            }
        "#;
        let bindless = compile_and_validate_spirv(bindless_egui, "fs_main", "ps_5_1", &[]);
        assert!(bindless
            .bindings
            .iter()
            .any(|b| b.kind == crate::dxbc::DxbcBindingKind::TextureSrv
                && b.space == 1
                && b.register == 0));
        assert!(bindless
            .bindings
            .iter()
            .any(|b| b.kind == crate::dxbc::DxbcBindingKind::BindlessSamplerArray));

        // Non-resource passed to a Texture2D parameter must emit X3000, not X3004.
        let bad_arg = r#"
            uint2 NagaDimensions2D(Texture2D<float4> tex) {
                uint4 ret;
                tex.GetDimensions(0, ret.x, ret.y, ret.z);
                return ret.xy;
            }
            float4 fs_main(float4 pos : SV_Position) : SV_Target0 {
                uint2 d = NagaDimensions2D(pos);
                return float4(float2(d), 0.0f, 1.0f);
            }
        "#;
        let err = compile_hlsl_to_dxbc(
            bad_arg,
            &HlslCompileOptions {
                source_name: "bad_res_arg.hlsl",
                entry_point: "fs_main",
                target: "ps_5_1",
                defines: &[],
                flags: 0,
            },
        )
        .unwrap_err();
        assert!(
            err.message.contains("X3000"),
            "expected X3000 for non-resource arg, got: {err}"
        );
    }

    #[test]
    fn entry309_wgpu30_naga_compute_array_zero_cast_and_rw_bab_atomics_compile() {
        // Mirrors Naga / wgpu 30 compute shader idioms:
        // - array zero-value casts `(float[4])0`, `(uint[4])0`, `(MyPair[2])0`, `(float[2][3])0`
        //   (previously failed with X3000: expected `;`, found `IntLit(0)` on fashioncraft.exe)
        // - static const integer sizing groupshared arrays and [numthreads(...)]
        // - scalar and array groupshared variables + barriers
        // - globallycoherent RWByteAddressBuffer Load/Store/Interlocked*
        // - bit intrinsics (firstbithigh, firstbitlow, countbits, reversebits)
        // - precise / unorm / snorm qualifiers
        let src = r#"
            static const uint BLOCK_X = 64u;
            static const uint PAIR_COUNT = 2u;

            struct MyPair {
                uint a;
                float b;
            };

            struct Params {
                uint count;
                uint flags;
                uint2 pad;
            };

            ConstantBuffer<Params> params : register(b0, space0);
            globallycoherent RWByteAddressBuffer state_buf : register(u0, space0);
            ByteAddressBuffer ro_buf : register(t0, space0);
            Texture2D<unorm float4> unorm_tex : register(t1, space0);
            groupshared uint s_scratch[BLOCK_X];
            groupshared uint s_total;
            groupshared float s_tile[2][3];

            MyPair make_zero_pair(uint seed) {
                uint local_arr[4] = (uint[4])0;
                float f_arr[4] = (float[4])0;
                float2x2 mat_z = (float2x2)0;
                MyPair pairs[PAIR_COUNT] = (MyPair[PAIR_COUNT])0;
                float nested[2][3] = (float[2][3])0;
                local_arr = (uint[4])0;
                f_arr[0] = nested[1][2] + mat_z[0][0];
                pairs[0].a = seed + local_arr[0];
                pairs[0].b = f_arr[0];
                return pairs[0];
            }

            [numthreads(BLOCK_X, 1, 1)]
            void cs_main(
                uint3 gid : SV_GroupID,
                uint3 gtid : SV_GroupThreadID,
                uint3 dtid : SV_DispatchThreadID,
                uint gidx : SV_GroupIndex
            ) {
                if (gidx == 0u) {
                    s_total = 0u;
                }
                s_scratch[gidx] = ro_buf.Load(dtid.x * 4u);
                GroupMemoryBarrierWithGroupSync();

                precise uint bits = s_scratch[gidx];
                uint pop = countbits(bits);
                uint rev = reversebits(bits);
                uint lo = firstbitlow(bits);
                uint hi = firstbithigh(bits);
                uint tag = (pop ^ rev ^ lo ^ hi) + uint(unorm_tex.Load(int3(0, 0, 0)).x * 255.0f);

                uint prev = 0u;
                InterlockedAdd(s_total, tag, prev);
                AllMemoryBarrierWithGroupSync();

                uint byte_off = (dtid.x & 63u) * 16u;
                uint old_v = 0u;
                state_buf.InterlockedAdd(byte_off, tag);
                state_buf.InterlockedAdd(byte_off, s_total, old_v);
                state_buf.InterlockedOr(byte_off + 4u, prev, old_v);
                state_buf.InterlockedMin(byte_off + 4u, old_v, prev);
                state_buf.InterlockedMax(byte_off + 4u, prev, old_v);
                state_buf.InterlockedExchange(byte_off + 8u, tag, old_v);
                state_buf.InterlockedCompareExchange(byte_off + 8u, tag, old_v, prev);
                state_buf.InterlockedCompareStore(byte_off + 12u, 0u, params.count + params.flags);
                DeviceMemoryBarrierWithGroupSync();

                MyPair p = make_zero_pair(prev + gid.x + gtid.x);
                uint4 loaded4 = state_buf.Load4(byte_off);
                uint2 loaded2 = state_buf.Load2(byte_off);
                state_buf.Store(byte_off, loaded4.x + p.a);
                state_buf.Store2(byte_off + 4u, loaded2);
                state_buf.Store4(byte_off, uint4(p.a, asuint(p.b), s_total, loaded4.w));
            }
        "#;
        let compiled = compile_and_validate_spirv(src, "cs_main", "cs_5_1", &[]);
        assert!(compiled
            .bindings
            .iter()
            .any(|b| b.kind == crate::dxbc::DxbcBindingKind::StructuredUav));
        assert!(compiled
            .bindings
            .iter()
            .any(|b| b.kind == crate::dxbc::DxbcBindingKind::StructuredSrv));
        assert!(compiled
            .bindings
            .iter()
            .any(|b| b.kind == crate::dxbc::DxbcBindingKind::TextureSrv));

        // Verify SPIR-V contains OpAtomicIAdd (234), OpAtomicOr (241), OpAtomicUMin (237),
        // OpAtomicUMax (239), OpAtomicExchange (229), OpAtomicCompareExchange (230),
        // and OpControlBarrier (224).
        let ops: Vec<u16> = {
            let mut v = Vec::new();
            let mut i = 5usize;
            while i < compiled.spirv.words.len() {
                let hdr = compiled.spirv.words[i];
                let wc = (hdr >> 16) as usize;
                v.push((hdr & 0xFFFF) as u16);
                i += wc.max(1);
            }
            v
        };
        assert!(ops.contains(&224), "expected OpControlBarrier");
        assert!(ops.contains(&234), "expected OpAtomicIAdd");
        assert!(ops.contains(&241), "expected OpAtomicOr");
        assert!(ops.contains(&237), "expected OpAtomicUMin");
        assert!(ops.contains(&239), "expected OpAtomicUMax");
        assert!(ops.contains(&229), "expected OpAtomicExchange");
        assert!(ops.contains(&230), "expected OpAtomicCompareExchange");

        // Read-only ByteAddressBuffer must reject InterlockedAdd with X3020.
        let ro_atomic = r#"
            ByteAddressBuffer ro_buf : register(t0, space0);
            [numthreads(1, 1, 1)]
            void cs_main() {
                uint old_v = 0u;
                ro_buf.InterlockedAdd(0u, 1u, old_v);
            }
        "#;
        let err = compile_hlsl_to_dxbc(
            ro_atomic,
            &HlslCompileOptions {
                source_name: "ro_bab_atomic.hlsl",
                entry_point: "cs_main",
                target: "cs_5_1",
                defines: &[],
                flags: 0,
            },
        )
        .unwrap_err();
        assert!(
            err.message.contains("X3020"),
            "expected X3020 for InterlockedAdd on read-only ByteAddressBuffer, got: {err}"
        );
    }
}
