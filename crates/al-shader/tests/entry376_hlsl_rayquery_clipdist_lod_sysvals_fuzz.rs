use al_shader::dxbc::{lower_dxbc_to_spirv, parse_dxbc_container, DxbcBindingKind};
use al_shader::hlsl::{compile_hlsl_to_dxbc, HlslCompileOptions};
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

const OP_CAPABILITY: u16 = 17;
const OP_EXTENSION: u16 = 10;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_DECORATE: u16 = 71;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_TERMINATE_KHR: u16 = 4474;
const OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR: u16 = 4476;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR: u16 = 6019;
const OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR: u16 = 6022;
const OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR: u16 = 6023;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;

const CAP_GEOMETRY: u32 = 2;
const CAP_CLIP_DISTANCE: u32 = 32;
const CAP_CULL_DISTANCE: u32 = 33;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_MULTI_VIEWPORT: u32 = 57;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;

const DEC_BUILTIN: u32 = 11;
const DEC_FLAT: u32 = 14;

const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;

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
        .into_iter()
        .any(|(op, ops)| op == OP_CAPABILITY && ops == [cap])
}

fn has_ext(words: &[u32], name: &str) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_EXTENSION && decode_spv_str(ops) == name)
}

fn has_op(words: &[u32], target: u16) -> bool {
    iter_spv(words).into_iter().any(|(op, _)| op == target)
}

fn has_builtin(words: &[u32], builtin: u32) -> bool {
    iter_spv(words).into_iter().any(|(op, ops)| {
        op == OP_DECORATE && ops.len() == 3 && ops[1] == DEC_BUILTIN && ops[2] == builtin
    })
}

fn builtin_var_has_flat(words: &[u32], builtin: u32) -> bool {
    let insts = iter_spv(words);
    let ids: Vec<u32> = insts
        .iter()
        .filter_map(|(op, ops)| {
            if *op == OP_DECORATE && ops.len() == 3 && ops[1] == DEC_BUILTIN && ops[2] == builtin {
                Some(ops[0])
            } else {
                None
            }
        })
        .collect();
    !ids.is_empty()
        && ids.iter().all(|&id| {
            insts.iter().any(|(op, ops)| {
                *op == OP_DECORATE && ops.len() == 2 && ops[0] == id && ops[1] == DEC_FLAT
            })
        })
}

fn compile_pre_post_opt(
    hlsl: &str,
    entry: &str,
    target: &str,
) -> (Vec<u32>, Vec<u32>, al_shader::dxbc::CompiledDxbcShader) {
    let dxbc = compile_hlsl_to_dxbc(
        hlsl,
        &HlslCompileOptions {
            source_name: "entry376.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| panic!("HLSL compile failed for {entry} ({target}): {e}\n{hlsl}"));

    let container = parse_dxbc_container(&dxbc).unwrap_or_else(|e| {
        panic!("parse_dxbc_container failed for {entry} ({target}): {e:?}\n{hlsl}")
    });
    let compiled =
        lower_dxbc_to_spirv(&container, entry, WaveTarget::Wave32, None).unwrap_or_else(|e| {
            panic!("lower_dxbc_to_spirv failed for {entry} ({target}): {e:?}\n{hlsl}")
        });
    let pre = compiled.spirv.words.clone();
    validate_spirv(&pre).unwrap_or_else(|e| {
        panic!("pre-opt validate_spirv failed for {entry} ({target}): {e:?}\n{hlsl}")
    });
    let (post, _stats) = optimize_spirv_with_stats(pre.clone()).unwrap_or_else(|e| {
        panic!("optimize_spirv_with_stats failed for {entry} ({target}): {e:?}\n{hlsl}")
    });
    validate_spirv(&post).unwrap_or_else(|e| {
        panic!("post-opt validate_spirv failed for {entry} ({target}): {e:?}\n{hlsl}")
    });
    (pre, post, compiled)
}

#[test]
fn entry376_rayquery_full_dxr11_pipeline_cs_and_ps() {
    let cs_hlsl = r#"
        RaytracingAccelerationStructure gScene : register(t0);
        RWStructuredBuffer<float4> gOut : register(u0);

        [numthreads(8, 8, 1)]
        void CS_Main(uint3 tid : SV_DispatchThreadID) {
            RayDesc ray;
            ray.Origin = float3((float)tid.x, (float)tid.y, 0.0f);
            ray.TMin = 0.01f;
            ray.Direction = float3(0.0f, 0.0f, 1.0f);
            ray.TMax = 1000.0f;

            RayQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
            q.TraceRayInline(gScene, RAY_FLAG_NONE, 0xFFu, ray);
            while (q.Proceed()) {
                if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                    float ct = q.CandidateTriangleRayT();
                    if (ct < 50.0f) {
                        q.CommitNonOpaqueTriangleHit();
                    } else {
                        q.Abort();
                    }
                }
            }

            RayDesc shadowRay = { ray.Origin + float3(0.0f, 0.0f, 0.1f), 0.001f, float3(0.0f, 1.0f, 0.0f), 100.0f };
            RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> sq;
            sq.TraceRayInline(gScene, RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, 0x0Fu, shadowRay);
            sq.Proceed();

            float4 outVal = float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                float2 bary = q.CommittedTriangleBarycentrics();
                uint idSum = q.CommittedInstanceID()
                    + q.CommittedPrimitiveIndex()
                    + q.CommittedGeometryIndex();
                float lit = (sq.CommittedStatus() == COMMITTED_NOTHING) ? 1.0f : 0.2f;
                outVal = float4(q.CommittedRayT() * lit, bary.x, bary.y, (float)idSum);
            }
            gOut[tid.x + tid.y * 8u] = outVal;
        }
    "#;

    let (pre, post, compiled) = compile_pre_post_opt(cs_hlsl, "CS_Main", "cs_5_1");
    assert!(
        compiled
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::AccelerationStructure && b.register == 0),
        "expected AccelerationStructure binding at t0, got {:?}",
        compiled.bindings
    );
    for (label, words) in [("pre-opt", &pre), ("post-opt", &post)] {
        assert!(
            has_cap(words, CAP_RAY_QUERY_KHR),
            "{label}: missing RayQueryKHR cap"
        );
        assert!(
            has_ext(words, "SPV_KHR_ray_query"),
            "{label}: missing SPV_KHR_ray_query ext"
        );
        for (op_name, op) in [
            (
                "OpTypeAccelerationStructureKHR",
                OP_TYPE_ACCELERATION_STRUCTURE_KHR,
            ),
            ("OpTypeRayQueryKHR", OP_TYPE_RAY_QUERY_KHR),
            ("OpRayQueryInitializeKHR", OP_RAY_QUERY_INITIALIZE_KHR),
            ("OpRayQueryProceedKHR", OP_RAY_QUERY_PROCEED_KHR),
            ("OpRayQueryTerminateKHR", OP_RAY_QUERY_TERMINATE_KHR),
            (
                "OpRayQueryConfirmIntersectionKHR",
                OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR,
            ),
            (
                "OpRayQueryGetIntersectionTypeKHR",
                OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
            ),
            (
                "OpRayQueryGetIntersectionTKHR",
                OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
            ),
            (
                "OpRayQueryGetIntersectionInstanceCustomIndexKHR",
                OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
            ),
            (
                "OpRayQueryGetIntersectionGeometryIndexKHR",
                OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
            ),
            (
                "OpRayQueryGetIntersectionPrimitiveIndexKHR",
                OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
            ),
            (
                "OpRayQueryGetIntersectionBarycentricsKHR",
                OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
            ),
        ] {
            assert!(has_op(words, op), "{label}: missing {op_name} ({op})");
        }
        // Two RayQuery local variables must produce two OpVariable entries with ray query pointer type.
        let rq_type_id = iter_spv(words)
            .into_iter()
            .find_map(|(op, ops)| (op == OP_TYPE_RAY_QUERY_KHR && !ops.is_empty()).then(|| ops[0]))
            .expect("OpTypeRayQueryKHR id");
        let rq_ptr_ids: Vec<u32> = iter_spv(words)
            .into_iter()
            .filter(|&(op, ops)| op == 32 && ops.len() >= 3 && ops[1] == 7 && ops[2] == rq_type_id)
            .map(|(_, ops)| ops[0])
            .collect();
        let rq_var_count = iter_spv(words)
            .into_iter()
            .filter(|(op, ops)| *op == 59 && ops.len() >= 3 && rq_ptr_ids.contains(&ops[0]))
            .count();
        assert_eq!(
            rq_var_count, 2,
            "{label}: expected 2 Function RayQuery variables"
        );
    }

    // Pixel shader inline shadow ray + SM5.1 register space.
    let ps_hlsl = r#"
        RaytracingAccelerationStructure gTlas : register(t2, space1);
        float4 PS_Shadow(float4 pos : SV_Position, float3 worldPos : TEXCOORD0) : SV_Target {
            RayDesc ray = (RayDesc)0;
            ray.Origin = worldPos;
            ray.TMin = 0.01f;
            ray.Direction = float3(0.0f, 1.0f, 0.0f);
            ray.TMax = 50.0f;
            RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
            q.TraceRayInline(gTlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFFu, ray);
            q.Proceed();
            float vis = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.25f : 1.0f;
            return float4(vis, vis, vis, 1.0f);
        }
    "#;
    let (pre_ps, post_ps, compiled_ps) = compile_pre_post_opt(ps_hlsl, "PS_Shadow", "ps_5_1");
    assert!(compiled_ps.bindings.iter().any(|b| {
        b.kind == DxbcBindingKind::AccelerationStructure && b.register == 2 && b.space == 1
    }));
    for words in [&pre_ps, &post_ps] {
        assert!(has_cap(words, CAP_RAY_QUERY_KHR));
        assert!(has_op(words, OP_RAY_QUERY_INITIALIZE_KHR));
        assert!(has_op(words, OP_RAY_QUERY_PROCEED_KHR));
        assert!(has_op(words, OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR));
    }
}

#[test]
fn entry376_sysvals_clip_cull_layer_vp_vid_iid_pid() {
    let vs_hlsl = r#"
        struct VsOut {
            float4 pos : SV_Position;
            float clip0 : SV_ClipDistance0;
            float2 clip1 : SV_ClipDistance1;
            float4 cull0 : SV_CullDistance0;
            float cull1 : SV_CullDistance1;
            uint rtIdx : SV_RenderTargetArrayIndex;
            uint vpIdx : SV_ViewportArrayIndex;
        };
        VsOut VS_Main(float3 p : POSITION, uint vid : SV_VertexID, uint iid : SV_InstanceID) {
            VsOut o;
            o.pos = float4(p, 1.0f);
            o.clip0 = p.x + 1.0f;
            o.clip1 = float2(p.y, p.z);
            o.cull0 = float4(p, 1.0f);
            o.cull1 = (float)vid * 0.1f;
            o.rtIdx = iid & 3u;
            o.vpIdx = vid & 1u;
            return o;
        }
    "#;
    let (pre_vs, post_vs, _) = compile_pre_post_opt(vs_hlsl, "VS_Main", "vs_5_0");
    for (label, words) in [("vs pre", &pre_vs), ("vs post", &post_vs)] {
        assert!(
            has_cap(words, CAP_CLIP_DISTANCE),
            "{label}: missing ClipDistance cap"
        );
        assert!(
            has_cap(words, CAP_CULL_DISTANCE),
            "{label}: missing CullDistance cap"
        );
        assert!(
            has_cap(words, CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT),
            "{label}: missing ShaderViewportIndexLayerEXT cap"
        );
        assert!(
            has_ext(words, "SPV_EXT_shader_viewport_index_layer"),
            "{label}: missing SPV_EXT_shader_viewport_index_layer ext"
        );
        assert!(
            has_builtin(words, BUILTIN_CLIP_DISTANCE),
            "{label}: missing BuiltIn ClipDistance"
        );
        assert!(
            has_builtin(words, BUILTIN_CULL_DISTANCE),
            "{label}: missing BuiltIn CullDistance"
        );
        assert!(
            has_builtin(words, BUILTIN_LAYER),
            "{label}: missing BuiltIn Layer"
        );
        assert!(
            has_builtin(words, BUILTIN_VIEWPORT_INDEX),
            "{label}: missing BuiltIn ViewportIndex"
        );
        assert!(
            has_builtin(words, BUILTIN_VERTEX_INDEX),
            "{label}: missing BuiltIn VertexIndex"
        );
        assert!(
            has_builtin(words, BUILTIN_INSTANCE_INDEX),
            "{label}: missing BuiltIn InstanceIndex"
        );
    }

    // Geometry shader reading/writing clip & cull distances, layer, viewport, and PrimitiveID.
    let gs_hlsl = r#"
        struct GsIn {
            float4 pos : SV_Position;
            float2 clip : SV_ClipDistance0;
            float cull : SV_CullDistance0;
        };
        struct GsOut {
            float4 pos : SV_Position;
            float2 clip : SV_ClipDistance0;
            float cull : SV_CullDistance0;
            uint rtIdx : SV_RenderTargetArrayIndex;
            uint vpIdx : SV_ViewportArrayIndex;
            uint primId : SV_PrimitiveID;
        };
        [maxvertexcount(3)]
        void GS_Main(triangle GsIn tri[3], uint pid : SV_PrimitiveID, inout TriangleStream<GsOut> stream) {
            for (int i = 0; i < 3; ++i) {
                GsOut o;
                o.pos = tri[i].pos;
                o.clip = tri[i].clip;
                o.cull = tri[i].cull;
                o.rtIdx = pid & 3u;
                o.vpIdx = (uint)i;
                o.primId = pid;
                stream.Append(o);
            }
            stream.RestartStrip();
        }
    "#;
    let (pre_gs, post_gs, _) = compile_pre_post_opt(gs_hlsl, "GS_Main", "gs_5_0");
    for (label, words) in [("gs pre", &pre_gs), ("gs post", &post_gs)] {
        assert!(
            has_cap(words, CAP_GEOMETRY),
            "{label}: missing Geometry cap"
        );
        assert!(
            has_cap(words, CAP_MULTI_VIEWPORT),
            "{label}: missing MultiViewport cap"
        );
        assert!(
            has_cap(words, CAP_CLIP_DISTANCE),
            "{label}: missing ClipDistance cap"
        );
        assert!(
            has_cap(words, CAP_CULL_DISTANCE),
            "{label}: missing CullDistance cap"
        );
        assert!(has_builtin(words, BUILTIN_CLIP_DISTANCE));
        assert!(has_builtin(words, BUILTIN_CULL_DISTANCE));
        assert!(has_builtin(words, BUILTIN_LAYER));
        assert!(has_builtin(words, BUILTIN_VIEWPORT_INDEX));
        assert!(has_builtin(words, BUILTIN_PRIMITIVE_ID));
    }

    // Pixel shader reading clip/cull distances, layer, viewport, and PrimitiveID (with Flat).
    let ps_hlsl = r#"
        struct PsIn {
            float4 pos : SV_Position;
            float clip[4] : SV_ClipDistance;
            float2 cull : SV_CullDistance0;
            uint rtIdx : SV_RenderTargetArrayIndex;
            uint vpIdx : SV_ViewportArrayIndex;
            uint primId : SV_PrimitiveID;
        };
        float4 PS_Main(PsIn i) : SV_Target {
            float c = i.clip[0] + i.clip[1] + i.clip[2] + i.clip[3] + i.cull.x + i.cull.y;
            return float4(c, (float)i.rtIdx, (float)i.vpIdx, (float)i.primId);
        }
    "#;
    let (pre_ps, post_ps, _) = compile_pre_post_opt(ps_hlsl, "PS_Main", "ps_5_0");
    for (label, words) in [("ps pre", &pre_ps), ("ps post", &post_ps)] {
        assert!(
            has_cap(words, CAP_CLIP_DISTANCE),
            "{label}: missing ClipDistance cap"
        );
        assert!(
            has_cap(words, CAP_CULL_DISTANCE),
            "{label}: missing CullDistance cap"
        );
        assert!(
            has_cap(words, CAP_GEOMETRY),
            "{label}: missing Geometry cap"
        );
        assert!(
            has_cap(words, CAP_MULTI_VIEWPORT),
            "{label}: missing MultiViewport cap"
        );
        assert!(has_builtin(words, BUILTIN_CLIP_DISTANCE));
        assert!(has_builtin(words, BUILTIN_CULL_DISTANCE));
        assert!(
            builtin_var_has_flat(words, BUILTIN_LAYER),
            "{label}: Layer must be Flat in PS"
        );
        assert!(
            builtin_var_has_flat(words, BUILTIN_VIEWPORT_INDEX),
            "{label}: ViewportIndex must be Flat in PS"
        );
        assert!(
            builtin_var_has_flat(words, BUILTIN_PRIMITIVE_ID),
            "{label}: PrimitiveId must be Flat in PS"
        );
    }
}

#[test]
fn entry376_texture_lod_and_mip_get_dimensions() {
    let hlsl = r#"
        Texture2D<float4> gTex2D : register(t0);
        Texture2DArray<float4> gTex2DA : register(t1);
        TextureCube<float4> gTexCube : register(t2);
        TextureCubeArray<float4> gTexCubeA : register(t3);
        Texture3D<float4> gTex3D : register(t4);
        SamplerState gSamp : register(s0);

        float4 PS_Lod(float4 pos : SV_Position, float3 uvw : TEXCOORD0) : SV_Target {
            float l2d = gTex2D.CalculateLevelOfDetail(gSamp, uvw.xy);
            float l2du = gTex2D.CalculateLevelOfDetailUnclamped(gSamp, uvw.xy);
            float l2da = gTex2DA.CalculateLevelOfDetail(gSamp, uvw.xy);
            float lcube = gTexCube.CalculateLevelOfDetail(gSamp, uvw);
            float lcubeu = gTexCube.CalculateLevelOfDetailUnclamped(gSamp, uvw);
            float lcubea = gTexCubeA.CalculateLevelOfDetail(gSamp, uvw);
            float l3d = gTex3D.CalculateLevelOfDetail(gSamp, uvw);
            float l3du = gTex3D.CalculateLevelOfDetailUnclamped(gSamp, uvw);

            uint w2 = 0u, h2 = 0u, m2 = 0u;
            gTex2D.GetDimensions(1u, w2, h2, m2);
            uint wc = 0u, hc = 0u, mc = 0u;
            gTexCube.GetDimensions(2u, wc, hc, mc);
            uint w3 = 0u, h3 = 0u, d3 = 0u, m3 = 0u;
            gTex3D.GetDimensions(1u, w3, h3, d3, m3);

            return float4(
                l2d + l2du + l2da,
                lcube + lcubeu + lcubea,
                l3d + l3du,
                (float)(w2 + h2 + m2 + wc + hc + mc + w3 + h3 + d3 + m3)
            );
        }
    "#;
    let (pre, post, _) = compile_pre_post_opt(hlsl, "PS_Lod", "ps_5_0");
    for (label, words) in [("pre", &pre), ("post", &post)] {
        assert!(
            has_cap(words, CAP_IMAGE_QUERY),
            "{label}: missing ImageQuery cap"
        );
        let insts = iter_spv(words);
        let lod_count = insts
            .iter()
            .filter(|(op, _)| *op == OP_IMAGE_QUERY_LOD)
            .count();
        let size_lod_count = insts
            .iter()
            .filter(|(op, _)| *op == OP_IMAGE_QUERY_SIZE_LOD)
            .count();
        let levels_count = insts
            .iter()
            .filter(|(op, _)| *op == OP_IMAGE_QUERY_LEVELS)
            .count();
        assert_eq!(
            lod_count, 8,
            "{label}: expected 8 OpImageQueryLod instructions"
        );
        assert!(
            size_lod_count >= 3,
            "{label}: expected >= 3 OpImageQuerySizeLod"
        );
        assert!(
            levels_count >= 3,
            "{label}: expected >= 3 OpImageQueryLevels"
        );

        // Verify OpImageQueryLod coordinate vector lengths match SPIR-V (no array layer):
        // two 2D/2DArray queries (vec2 x 3) and five Cube/CubeArray/3D queries (vec3 x 5).
        let vec_lens: std::collections::BTreeMap<u32, u32> = insts
            .iter()
            .filter(|&&(op, ops)| op == OP_TYPE_VECTOR && ops.len() >= 3)
            .map(|&(_, ops)| (ops[0], ops[2]))
            .collect();
        let result_ty: std::collections::BTreeMap<u32, u32> = insts
            .iter()
            .filter(|&&(_, ops)| ops.len() >= 2)
            .map(|&(_, ops)| (ops[1], ops[0]))
            .collect();
        let mut n2 = 0usize;
        let mut n3 = 0usize;
        for (op, ops) in &insts {
            if *op == OP_IMAGE_QUERY_LOD {
                let coord_id = ops[3];
                if let Some(&ty_id) = result_ty.get(&coord_id) {
                    match vec_lens.get(&ty_id) {
                        Some(&2) => n2 += 1,
                        Some(&3) => n3 += 1,
                        other => {
                            panic!("{label}: unexpected OpImageQueryLod coord vec len {other:?}")
                        }
                    }
                }
            }
        }
        assert_eq!(n2, 3, "{label}: expected 3 vec2 OpImageQueryLod calls");
        assert_eq!(n3, 5, "{label}: expected 5 vec3 OpImageQueryLod calls");
    }
}

#[test]
fn entry376_negative_diagnostics_and_spirv_validator_checks() {
    // 1. >8 SV_ClipDistance components rejected in SPIR-V lowering.
    let too_many_clips = r#"
        struct VsOut {
            float4 pos : SV_Position;
            float4 c0 : SV_ClipDistance0;
            float4 c1 : SV_ClipDistance1;
            float c2 : SV_ClipDistance2;
        };
        VsOut VS_Main(float3 p : POSITION) {
            VsOut o;
            o.pos = float4(p, 1.0f);
            o.c0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            o.c1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            o.c2 = 0.0f;
            return o;
        }
    "#;
    let dxbc = compile_hlsl_to_dxbc(
        too_many_clips,
        &HlslCompileOptions {
            source_name: "neg.hlsl",
            entry_point: "VS_Main",
            target: "vs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("hlsl builds");
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    assert!(
        lower_dxbc_to_spirv(&container, "VS_Main", WaveTarget::Wave32, None).is_err(),
        "expected >8 SV_ClipDistance components to fail"
    );

    // 2. CalculateLevelOfDetail rejected outside pixel shaders.
    for (src, entry, target) in [
        (
            r#"
            TextureCube gCube : register(t0);
            SamplerState gS : register(s0);
            float4 VS_Main(float3 d : POSITION) : SV_Position {
                float l = gCube.CalculateLevelOfDetail(gS, d);
                return float4(l, 0.0f, 0.0f, 1.0f);
            }
            "#,
            "VS_Main",
            "vs_5_0",
        ),
        (
            r#"
            Texture3D gVol : register(t0);
            SamplerState gS : register(s0);
            [numthreads(1,1,1)]
            void CS_Main() {
                float l = gVol.CalculateLevelOfDetailUnclamped(gS, float3(0.5f, 0.5f, 0.5f));
                (void)l;
            }
            "#,
            "CS_Main",
            "cs_5_0",
        ),
    ] {
        assert!(
            compile_hlsl_to_dxbc(
                src,
                &HlslCompileOptions {
                    source_name: "neg.hlsl",
                    entry_point: entry,
                    target,
                    defines: &[],
                    flags: 0,
                },
            )
            .is_err(),
            "expected CalculateLevelOfDetail to be rejected in {target}"
        );
    }

    // 3. Invalid TraceRayInline arguments rejected cleanly.
    let bad_tlas = r#"
        Texture2D<float4> gTex : register(t0);
        [numthreads(1,1,1)]
        void CS_Bad() {
            RayDesc ray = (RayDesc)0;
            RayQuery<RAY_FLAG_NONE> q;
            q.TraceRayInline(gTex, 0u, 0xFFu, ray);
        }
    "#;
    assert!(compile_hlsl_to_dxbc(
        bad_tlas,
        &HlslCompileOptions {
            source_name: "neg.hlsl",
            entry_point: "CS_Bad",
            target: "cs_5_1",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    let bad_ray = r#"
        RaytracingAccelerationStructure gTlas : register(t0);
        [numthreads(1,1,1)]
        void CS_Bad() {
            float4 notARay = float4(0.0f, 0.0f, 0.0f, 1.0f);
            RayQuery<RAY_FLAG_NONE> q;
            q.TraceRayInline(gTlas, 0u, 0xFFu, notARay);
        }
    "#;
    assert!(compile_hlsl_to_dxbc(
        bad_ray,
        &HlslCompileOptions {
            source_name: "neg.hlsl",
            entry_point: "CS_Bad",
            target: "cs_5_1",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    // 4. validate_spirv rejects missing ClipDistance/CullDistance/Layer/ViewportIndex/ImageQuery caps.
    let base_vs = r#"
        struct VsOut {
            float4 pos : SV_Position;
            float clip0 : SV_ClipDistance0;
            float cull0 : SV_CullDistance0;
            uint layer : SV_RenderTargetArrayIndex;
            uint vp : SV_ViewportArrayIndex;
        };
        VsOut VS_Main(float3 p : POSITION) {
            VsOut o;
            o.pos = float4(p, 1.0f);
            o.clip0 = p.x;
            o.cull0 = p.y;
            o.layer = 0u;
            o.vp = 0u;
            return o;
        }
    "#;
    let (pre_vs, _, _) = compile_pre_post_opt(base_vs, "VS_Main", "vs_5_0");
    for strip_cap in [
        CAP_CLIP_DISTANCE,
        CAP_CULL_DISTANCE,
        CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT,
    ] {
        let mut bad = Vec::with_capacity(pre_vs.len());
        bad.extend_from_slice(&pre_vs[..5]);
        let mut i = 5;
        while i < pre_vs.len() {
            let wc = (pre_vs[i] >> 16) as usize;
            let op = (pre_vs[i] & 0xFFFF) as u16;
            if op == OP_CAPABILITY
                && wc == 2
                && (pre_vs[i + 1] == strip_cap
                    || (strip_cap == CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT
                        && matches!(pre_vs[i + 1], 69 | 70)))
            {
                i += wc;
                continue;
            }
            bad.extend_from_slice(&pre_vs[i..i + wc]);
            i += wc;
        }
        assert!(
            validate_spirv(&bad).is_err(),
            "expected validate_spirv to reject missing capability {strip_cap}"
        );
    }

    let base_lod = r#"
        Texture2D<float4> gT : register(t0);
        SamplerState gS : register(s0);
        float4 PS_Main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
            float l = gT.CalculateLevelOfDetail(gS, uv);
            return float4(l, 0.0f, 0.0f, 1.0f);
        }
    "#;
    let (pre_lod, _, _) = compile_pre_post_opt(base_lod, "PS_Main", "ps_5_0");
    let mut bad_lod = Vec::with_capacity(pre_lod.len());
    bad_lod.extend_from_slice(&pre_lod[..5]);
    let mut i = 5;
    while i < pre_lod.len() {
        let wc = (pre_lod[i] >> 16) as usize;
        let op = (pre_lod[i] & 0xFFFF) as u16;
        if op == OP_CAPABILITY && wc == 2 && pre_lod[i + 1] == CAP_IMAGE_QUERY {
            i += wc;
            continue;
        }
        bad_lod.extend_from_slice(&pre_lod[i..i + wc]);
        i += wc;
    }
    assert!(validate_spirv(&bad_lod).is_err());

    // Ensure unused opcode constants stay referenced for completeness.
    assert_eq!(OP_TYPE_INT, 21);
    assert_eq!(OP_TYPE_FLOAT, 22);
    assert_eq!(OP_TYPE_ARRAY, 28);
}

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 16) as u32
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[(self.next_u32() as usize) % items.len()]
    }
}

#[test]
fn entry376_deterministic_fuzz_2600_rayquery_clipdist_lod_sysvals() {
    let mut rng = Rng(0xE376_2026_1220_0001);
    let ray_flags = [
        "RAY_FLAG_NONE",
        "RAY_FLAG_FORCE_OPAQUE",
        "RAY_FLAG_FORCE_NON_OPAQUE",
        "RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH",
        "RAY_FLAG_SKIP_CLOSEST_HIT_SHADER",
        "RAY_FLAG_CULL_BACK_FACING_TRIANGLES",
        "RAY_FLAG_CULL_FRONT_FACING_TRIANGLES",
        "RAY_FLAG_CULL_OPAQUE",
        "RAY_FLAG_CULL_NON_OPAQUE",
        "RAY_FLAG_SKIP_TRIANGLES",
        "RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES",
    ];
    let tex_decls = [
        ("Texture2D<float4>", "uv.xy", "uint w = 0u, h = 0u, m = 0u; gTex.GetDimensions({mip}u, w, h, m); uint dimSum = w + h + m;"),
        ("Texture2DArray<float4>", "uv.xy", "uint w = 0u, h = 0u, a = 0u, m = 0u; gTex.GetDimensions({mip}u, w, h, a, m); uint dimSum = w + h + a + m;"),
        ("TextureCube<float4>", "uv", "uint w = 0u, h = 0u, m = 0u; gTex.GetDimensions({mip}u, w, h, m); uint dimSum = w + h + m;"),
        ("TextureCubeArray<float4>", "uv", "uint w = 0u, h = 0u, a = 0u, m = 0u; gTex.GetDimensions({mip}u, w, h, a, m); uint dimSum = w + h + a + m;"),
        ("Texture3D<float4>", "uv", "uint w = 0u, h = 0u, d = 0u, m = 0u; gTex.GetDimensions({mip}u, w, h, d, m); uint dimSum = w + h + d + m;"),
    ];

    for case in 0..2600usize {
        let family = case % 4;
        match family {
            // Family A (650): DXR 1.1 RayQuery<flags> compute & pixel shaders.
            0 => {
                let sf1 = *rng.pick(&ray_flags);
                let sf2 = *rng.pick(&ray_flags);
                let df = *rng.pick(&ray_flags);
                let mask = 1u32 + (rng.next_u32() % 255);
                let tmin = 0.001 + (rng.next_u32() % 50) as f32 * 0.001;
                let tmax = 10.0 + (rng.next_u32() % 990) as f32;
                let use_ps = (rng.next_u32() & 1) != 0;
                let use_init_list = (rng.next_u32() & 1) != 0;
                let use_abort = (rng.next_u32() & 1) != 0;
                let use_bary = (rng.next_u32() & 1) != 0;
                let use_ids = (rng.next_u32() & 1) != 0;
                let use_second = (rng.next_u32() & 3) == 0;
                let space = rng.next_u32() % 3;
                let slot = rng.next_u32() % 4;
                let ray_init = if use_init_list {
                    format!(
                        "RayDesc ray = {{ float3(0.0f, 0.0f, 0.0f), {tmin:.4}f, float3(0.0f, 0.0f, 1.0f), {tmax:.1}f }};"
                    )
                } else {
                    format!(
                        "RayDesc ray = (RayDesc)0; ray.Origin = float3(1.0f, 2.0f, 3.0f); ray.TMin = {tmin:.4}f; ray.Direction = float3(0.0f, 1.0f, 0.0f); ray.TMax = {tmax:.1}f;"
                    )
                };
                let body_loop = if use_abort {
                    "if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) { if (q.CandidateTriangleRayT() < 5.0f) q.CommitNonOpaqueTriangleHit(); else q.Abort(); }"
                } else {
                    "if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) { q.CommitNonOpaqueTriangleHit(); }"
                };
                let bary_expr = if use_bary {
                    "float2 b = q.CommittedTriangleBarycentrics(); acc += b.x + b.y;"
                } else {
                    ""
                };
                let ids_expr = if use_ids {
                    "acc += (float)(q.CommittedInstanceID() + q.CommittedPrimitiveIndex() + q.CommittedGeometryIndex());"
                } else {
                    ""
                };
                let second_expr = if use_second {
                    format!(
                        "RayQuery<{sf2}> q2; q2.TraceRayInline(gTlas, {df}, {mask}u, ray); q2.Proceed(); if (q2.CommittedStatus() != COMMITTED_NOTHING) acc += q2.CommittedRayT();"
                    )
                } else {
                    String::new()
                };
                let reg_bind = if space > 0 {
                    format!("register(t{slot}, space{space})")
                } else {
                    format!("register(t{slot})")
                };
                let target = if use_ps {
                    if space > 0 {
                        "ps_5_1"
                    } else {
                        "ps_5_0"
                    }
                } else if space > 0 {
                    "cs_5_1"
                } else {
                    "cs_5_0"
                };
                let src = if use_ps {
                    format!(
                        r#"
                        RaytracingAccelerationStructure gTlas : {reg_bind};
                        float4 main(float4 pos : SV_Position) : SV_Target {{
                            {ray_init}
                            RayQuery<{sf1} | {sf2}> q;
                            q.TraceRayInline(gTlas, {df}, {mask}u, ray);
                            while (q.Proceed()) {{ {body_loop} }}
                            float acc = 0.0f;
                            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {{
                                acc += q.CommittedRayT();
                                {bary_expr}
                                {ids_expr}
                            }}
                            {second_expr}
                            return float4(acc, 0.0f, 0.0f, 1.0f);
                        }}
                        "#
                    )
                } else {
                    format!(
                        r#"
                        RaytracingAccelerationStructure gTlas : {reg_bind};
                        RWStructuredBuffer<float4> gOut : register(u0);
                        [numthreads(4, 1, 1)]
                        void main(uint3 tid : SV_DispatchThreadID) {{
                            {ray_init}
                            RayQuery<{sf1} | {sf2}> q;
                            q.TraceRayInline(gTlas, {df}, {mask}u, ray);
                            while (q.Proceed()) {{ {body_loop} }}
                            float acc = 0.0f;
                            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {{
                                acc += q.CommittedRayT();
                                {bary_expr}
                                {ids_expr}
                            }}
                            {second_expr}
                            gOut[tid.x] = float4(acc, 0.0f, 0.0f, 1.0f);
                        }}
                        "#
                    )
                };
                let (_pre, post, _) = compile_pre_post_opt(&src, "main", target);
                assert!(
                    has_cap(&post, CAP_RAY_QUERY_KHR),
                    "fuzz {case}: lost RayQueryKHR"
                );
                assert!(
                    has_op(&post, OP_RAY_QUERY_INITIALIZE_KHR),
                    "fuzz {case}: lost Init"
                );
            }
            // Family B (650): VS/GS/PS system values & SV_ClipDistance0..7 / SV_CullDistance0..7.
            1 => {
                let stage = rng.next_u32() % 3;
                let clip_n = 1 + (rng.next_u32() % 4); // 1..=4
                let cull_n = rng.next_u32() % 5; // 0..=4
                let use_layer = (rng.next_u32() & 1) != 0;
                let use_vp = (rng.next_u32() & 1) != 0;
                let use_pid = (rng.next_u32() & 1) != 0;
                let mut fields = String::new();
                let mut assigns = String::new();
                let mut reads = String::from("0.0f");
                for i in 0..clip_n {
                    fields.push_str(&format!("float cd{i} : SV_ClipDistance{i};\n"));
                    assigns.push_str(&format!("o.cd{i} = (float){i} + 0.5f;\n"));
                    reads.push_str(&format!(" + inp.cd{i}"));
                }
                if cull_n > 0 {
                    let ty = match cull_n {
                        1 => "float",
                        2 => "float2",
                        3 => "float3",
                        _ => "float4",
                    };
                    let val = match cull_n {
                        1 => "1.0f",
                        2 => "float2(1.0f, 2.0f)",
                        3 => "float3(1.0f, 2.0f, 3.0f)",
                        _ => "float4(1.0f, 2.0f, 3.0f, 4.0f)",
                    };
                    fields.push_str(&format!("{ty} ku : SV_CullDistance0;\n"));
                    assigns.push_str(&format!("o.ku = {val};\n"));
                    reads.push_str(" + inp.ku.x");
                }
                if use_layer {
                    fields.push_str("uint rt : SV_RenderTargetArrayIndex;\n");
                    assigns.push_str("o.rt = 1u;\n");
                    reads.push_str(" + (float)inp.rt");
                }
                if use_vp {
                    fields.push_str("uint vp : SV_ViewportArrayIndex;\n");
                    assigns.push_str("o.vp = 2u;\n");
                    reads.push_str(" + (float)inp.vp");
                }
                match stage {
                    0 => {
                        let vid_arg = if (rng.next_u32() & 1) != 0 {
                            ", uint vid : SV_VertexID"
                        } else {
                            ""
                        };
                        let iid_arg = if (rng.next_u32() & 1) != 0 {
                            ", uint iid : SV_InstanceID"
                        } else {
                            ""
                        };
                        let src = format!(
                            r#"
                            struct VsOut {{
                                float4 pos : SV_Position;
                                {fields}
                            }};
                            VsOut main(float3 p : POSITION{vid_arg}{iid_arg}) {{
                                VsOut o;
                                o.pos = float4(p, 1.0f);
                                {assigns}
                                return o;
                            }}
                            "#
                        );
                        let (_pre, post, _) = compile_pre_post_opt(&src, "main", "vs_5_0");
                        assert!(has_builtin(&post, BUILTIN_CLIP_DISTANCE));
                    }
                    1 => {
                        let pid_arg = if use_pid {
                            ", uint pid : SV_PrimitiveID"
                        } else {
                            ""
                        };
                        let pid_out = if use_pid {
                            "uint opid : SV_PrimitiveID;"
                        } else {
                            ""
                        };
                        let pid_set = if use_pid { "o.opid = pid;" } else { "" };
                        let src = format!(
                            r#"
                            struct V {{
                                float4 pos : SV_Position;
                            }};
                            struct G {{
                                float4 pos : SV_Position;
                                {fields}
                                {pid_out}
                            }};
                            [maxvertexcount(3)]
                            void main(triangle V tri[3]{pid_arg}, inout TriangleStream<G> st) {{
                                for (int i = 0; i < 3; ++i) {{
                                    G o;
                                    o.pos = tri[i].pos;
                                    {assigns}
                                    {pid_set}
                                    st.Append(o);
                                }}
                                st.RestartStrip();
                            }}
                            "#
                        );
                        let (_pre, post, _) = compile_pre_post_opt(&src, "main", "gs_5_0");
                        assert!(has_builtin(&post, BUILTIN_CLIP_DISTANCE));
                    }
                    _ => {
                        let pid_field = if use_pid {
                            "uint pid : SV_PrimitiveID;"
                        } else {
                            ""
                        };
                        let pid_read = if use_pid { " + (float)inp.pid" } else { "" };
                        let src = format!(
                            r#"
                            struct PsIn {{
                                float4 pos : SV_Position;
                                {fields}
                                {pid_field}
                            }};
                            float4 main(PsIn inp) : SV_Target {{
                                float v = {reads}{pid_read};
                                return float4(v, 0.0f, 0.0f, 1.0f);
                            }}
                            "#
                        );
                        let (_pre, post, _) = compile_pre_post_opt(&src, "main", "ps_5_0");
                        assert!(has_builtin(&post, BUILTIN_CLIP_DISTANCE));
                    }
                }
            }
            // Family C (650): Texture2D/2DArray/Cube/CubeArray/3D LOD + mip GetDimensions.
            2 => {
                let (tex_ty, coord_expr, dim_tmpl) = *rng.pick(&tex_decls);
                let mip = rng.next_u32() % 6;
                let dim_stmt = dim_tmpl.replace("{mip}", &mip.to_string());
                let clamped = (rng.next_u32() & 1) != 0;
                let both = (rng.next_u32() & 1) != 0;
                let lod_expr = if both {
                    format!(
                        "float lod = gTex.CalculateLevelOfDetail(gS, {coord_expr}) + gTex.CalculateLevelOfDetailUnclamped(gS, {coord_expr});"
                    )
                } else if clamped {
                    format!("float lod = gTex.CalculateLevelOfDetail(gS, {coord_expr});")
                } else {
                    format!("float lod = gTex.CalculateLevelOfDetailUnclamped(gS, {coord_expr});")
                };
                let src = format!(
                    r#"
                    {tex_ty} gTex : register(t0);
                    SamplerState gS : register(s0);
                    float4 main(float4 pos : SV_Position, float3 uv : TEXCOORD0) : SV_Target {{
                        {lod_expr}
                        {dim_stmt}
                        return float4(lod, (float)dimSum, 0.0f, 1.0f);
                    }}
                    "#
                );
                let (_pre, post, _) = compile_pre_post_opt(&src, "main", "ps_5_0");
                assert!(
                    has_cap(&post, CAP_IMAGE_QUERY),
                    "fuzz {case}: lost ImageQuery"
                );
                assert!(
                    has_op(&post, OP_IMAGE_QUERY_LOD),
                    "fuzz {case}: lost OpImageQueryLod"
                );
                assert!(
                    has_op(&post, OP_IMAGE_QUERY_SIZE_LOD),
                    "fuzz {case}: lost OpImageQuerySizeLod"
                );
            }
            // Family D (650): Combined modern 3D renderer PS mixing RayQuery + LOD + GetDimensions + sysvals.
            _ => {
                let sf = *rng.pick(&ray_flags);
                let (tex_ty, coord_expr, dim_tmpl) = *rng.pick(&tex_decls);
                let mip = rng.next_u32() % 4;
                let dim_stmt = dim_tmpl.replace("{mip}", &mip.to_string());
                let src = format!(
                    r#"
                    RaytracingAccelerationStructure gTlas : register(t0);
                    {tex_ty} gTex : register(t1);
                    SamplerState gS : register(s0);
                    struct PsIn {{
                        float4 pos : SV_Position;
                        float3 uv : TEXCOORD0;
                        float clip0 : SV_ClipDistance0;
                        uint primId : SV_PrimitiveID;
                    }};
                    float4 main(PsIn inp) : SV_Target {{
                        float3 uv = inp.uv;
                        float lod = gTex.CalculateLevelOfDetail(gS, {coord_expr});
                        {dim_stmt}
                        RayDesc ray = {{ float3(inp.pos.xy, 0.0f), 0.01f, float3(0.0f, 0.0f, 1.0f), 200.0f }};
                        RayQuery<{sf}> q;
                        q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xFFu, ray);
                        while (q.Proceed()) {{
                            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {{
                                q.CommitNonOpaqueTriangleHit();
                            }}
                        }}
                        float hit = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? q.CommittedRayT() : 0.0f;
                        return float4(hit, lod + inp.clip0, (float)dimSum, (float)inp.primId);
                    }}
                    "#
                );
                let (_pre, post, _) = compile_pre_post_opt(&src, "main", "ps_5_1");
                assert!(has_cap(&post, CAP_RAY_QUERY_KHR));
                assert!(has_cap(&post, CAP_CLIP_DISTANCE));
                assert!(has_cap(&post, CAP_IMAGE_QUERY));
                assert!(has_op(&post, OP_RAY_QUERY_INITIALIZE_KHR));
                assert!(has_op(&post, OP_IMAGE_QUERY_LOD));
            }
        }
    }
}

#[test]
fn entry376b_arrayed_sample_gather_preserve_layer_coord_while_lod_excludes_it() {
    const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    const OP_IMAGE_GATHER: u16 = 96;
    const OP_COMPOSITE_CONSTRUCT: u16 = 80;

    let find_coord_vec_len = |words: &[u32], target_op: u16| -> Option<u32> {
        let insts = iter_spv(words);
        let mut type_vec_len = std::collections::BTreeMap::new();
        let mut result_type = std::collections::BTreeMap::new();
        for &(op, ops) in &insts {
            if op == OP_TYPE_VECTOR && ops.len() >= 3 {
                type_vec_len.insert(ops[0], ops[2]);
            }
            if matches!(op, OP_COMPOSITE_CONSTRUCT) && ops.len() >= 2 {
                result_type.insert(ops[1], ops[0]);
            }
            if matches!(op, 61 | 87..=99 | 105) && ops.len() >= 2 {
                result_type.insert(ops[1], ops[0]);
            }
        }
        insts.iter().find_map(|&(op, ops)| {
            if op == target_op && ops.len() >= 4 {
                let coord_id = ops[3];
                let ty_id = result_type.get(&coord_id).copied()?;
                type_vec_len.get(&ty_id).copied()
            } else {
                None
            }
        })
    };

    // 1. TextureCubeArray::SampleLevel must pass a 4-component coord (dir.xyz, cube_index).
    let cube_sample_hlsl = r#"
        TextureCubeArray<float4> cubes : register(t0);
        SamplerState s0 : register(s0);
        RWStructuredBuffer<float4> out_buf : register(u0);
        [numthreads(1, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            float3 dir = float3(0.0f, 0.0f, 1.0f);
            out_buf[dtid.x] = cubes.SampleLevel(s0, float4(dir, (float)dtid.x), 0.0f);
        }
    "#;
    let (_pre, post, _) = compile_pre_post_opt(cube_sample_hlsl, "CSMain", "cs_6_0");
    assert_eq!(
        find_coord_vec_len(&post, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
        Some(4),
        "TextureCubeArray.SampleLevel must emit 4-component coord to OpImageSampleExplicitLod"
    );

    // 2. TextureCubeArray::Gather must pass a 4-component coord.
    let cube_gather_hlsl = r#"
        TextureCubeArray<float4> cubes : register(t0);
        SamplerState s0 : register(s0);
        RWStructuredBuffer<float4> out_buf : register(u0);
        [numthreads(1, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            out_buf[dtid.x] = cubes.GatherRed(s0, float4(0.0f, 0.0f, 1.0f, (float)dtid.x));
        }
    "#;
    let (_pre, post, _) = compile_pre_post_opt(cube_gather_hlsl, "CSMain", "cs_6_0");
    assert_eq!(
        find_coord_vec_len(&post, OP_IMAGE_GATHER),
        Some(4),
        "TextureCubeArray.GatherRed must emit 4-component coord to OpImageGather"
    );

    // 3. Texture2DArray::SampleLevel and Gather must pass a 3-component coord (uv.xy, layer).
    let arr2d_sample_hlsl = r#"
        Texture2DArray<float4> tex : register(t0);
        SamplerState s0 : register(s0);
        RWStructuredBuffer<float4> out_buf : register(u0);
        [numthreads(1, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            out_buf[dtid.x] = tex.SampleLevel(s0, float3(0.5f, 0.5f, (float)dtid.x), 0.0f);
        }
    "#;
    let (_pre, post, _) = compile_pre_post_opt(arr2d_sample_hlsl, "CSMain", "cs_6_0");
    assert_eq!(
        find_coord_vec_len(&post, OP_IMAGE_SAMPLE_EXPLICIT_LOD),
        Some(3),
        "Texture2DArray.SampleLevel must emit 3-component coord to OpImageSampleExplicitLod"
    );

    let arr2d_gather_hlsl = r#"
        Texture2DArray<float4> tex : register(t0);
        SamplerState s0 : register(s0);
        RWStructuredBuffer<float4> out_buf : register(u0);
        [numthreads(1, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            out_buf[dtid.x] = tex.GatherRed(s0, float3(0.5f, 0.5f, (float)dtid.x));
        }
    "#;
    let (_pre, post, _) = compile_pre_post_opt(arr2d_gather_hlsl, "CSMain", "cs_6_0");
    assert_eq!(
        find_coord_vec_len(&post, OP_IMAGE_GATHER),
        Some(3),
        "Texture2DArray.GatherRed must emit 3-component coord to OpImageGather"
    );

    // 4. OpImageQueryLod must continue excluding array layer (3 for CubeArray, 2 for 2DArray).
    let cube_lod_hlsl = r#"
        TextureCubeArray<float4> cubes : register(t0);
        SamplerState s0 : register(s0);
        float4 PSMain(float4 pos : SV_Position, float3 dir : TEXCOORD0) : SV_Target {
            return float4(cubes.CalculateLevelOfDetail(s0, dir), 0.0f, 0.0f, 1.0f);
        }
    "#;
    let (_pre, post, _) = compile_pre_post_opt(cube_lod_hlsl, "PSMain", "ps_5_0");
    assert_eq!(
        find_coord_vec_len(&post, OP_IMAGE_QUERY_LOD),
        Some(3),
        "TextureCubeArray.CalculateLevelOfDetail must emit 3-component coord to OpImageQueryLod"
    );

    let arr2d_lod_hlsl = r#"
        Texture2DArray<float4> tex : register(t0);
        SamplerState s0 : register(s0);
        float4 PSMain(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
            return float4(tex.CalculateLevelOfDetail(s0, uv), 0.0f, 0.0f, 1.0f);
        }
    "#;
    let (_pre, post, _) = compile_pre_post_opt(arr2d_lod_hlsl, "PSMain", "ps_5_0");
    assert_eq!(
        find_coord_vec_len(&post, OP_IMAGE_QUERY_LOD),
        Some(2),
        "Texture2DArray.CalculateLevelOfDetail must emit 2-component coord to OpImageQueryLod"
    );
}
