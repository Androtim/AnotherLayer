use al_shader::dxbc::DxbcBindingKind;
use al_shader::hlsl::{compile_hlsl_to_dxbc, compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::ir::ShaderStage;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V opcodes
const OP_EXTENSION: u16 = 10;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TERMINATE_RAY_KHR: u16 = 4449;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;

// Capabilities
const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_MESH_SHADING_EXT: u32 = 5283;

// Execution Models
const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
const EXEC_MODEL_MISS_KHR: u32 = 5317;
const EXEC_MODEL_TASK_EXT: u32 = 5364;
const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution Modes
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_POINTS: u32 = 27;
const EXEC_MODE_OUTPUT_LINES_EXT: u32 = 5269;
const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Storage Classes
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_RAY_PAYLOAD_KHR: u32 = 5342;
const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;

// Decorations
const DEC_BUILTIN: u32 = 11;
const DEC_PER_PRIMITIVE_EXT: u32 = 5271;

// BuiltIns
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_INSTANCE_ID: u32 = 6;
const BUILTIN_PRIMITIVE_ID: u32 = 7;
const BUILTIN_PRIMITIVE_POINT_INDICES_EXT: u32 = 5294;
const BUILTIN_PRIMITIVE_LINE_INDICES_EXT: u32 = 5295;
const BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;
const BUILTIN_CULL_PRIMITIVE_EXT: u32 = 5299;
const BUILTIN_LAUNCH_ID_KHR: u32 = 5319;
const BUILTIN_LAUNCH_SIZE_KHR: u32 = 5320;
const BUILTIN_WORLD_RAY_ORIGIN_KHR: u32 = 5321;
const BUILTIN_WORLD_RAY_DIRECTION_KHR: u32 = 5322;
const BUILTIN_OBJECT_RAY_ORIGIN_KHR: u32 = 5323;
const BUILTIN_OBJECT_RAY_DIRECTION_KHR: u32 = 5324;
const BUILTIN_RAY_TMIN_KHR: u32 = 5325;
const BUILTIN_RAY_TMAX_KHR: u32 = 5326;
const BUILTIN_INSTANCE_CUSTOM_INDEX_KHR: u32 = 5327;
const BUILTIN_HIT_KIND_KHR: u32 = 5333;
const BUILTIN_INCOMING_RAY_FLAGS_KHR: u32 = 5351;
const BUILTIN_RAY_GEOMETRY_INDEX_KHR: u32 = 5352;

const OP_MEMBER_DECORATE: u16 = 72;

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

fn has_exec_model(words: &[u32], model: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_ENTRY_POINT && ops.first().copied() == Some(model))
}

fn has_exec_mode(words: &[u32], mode: u32, expected_args: &[u32]) -> bool {
    iter_spv(words).into_iter().any(|(op, ops)| {
        op == OP_EXECUTION_MODE
            && ops.len() >= 2
            && ops[1] == mode
            && (expected_args.is_empty() || &ops[2..] == expected_args)
    })
}

fn has_storage_class_var(words: &[u32], sc: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_VARIABLE && ops.len() >= 3 && ops[2] == sc)
}

fn has_builtin(words: &[u32], builtin: u32) -> bool {
    iter_spv(words).into_iter().any(|(op, ops)| {
        (op == OP_DECORATE && ops.len() == 3 && ops[1] == DEC_BUILTIN && ops[2] == builtin)
            || (op == OP_MEMBER_DECORATE
                && ops.len() == 4
                && ops[2] == DEC_BUILTIN
                && ops[3] == builtin)
    })
}

fn has_cull_prim_with_per_prim(words: &[u32]) -> bool {
    let insts = iter_spv(words);
    let cull_ids: Vec<u32> = insts
        .iter()
        .filter_map(|(op, ops)| {
            if *op == OP_DECORATE
                && ops.len() == 3
                && ops[1] == DEC_BUILTIN
                && ops[2] == BUILTIN_CULL_PRIMITIVE_EXT
            {
                Some(ops[0])
            } else {
                None
            }
        })
        .collect();
    !cull_ids.is_empty()
        && cull_ids.iter().all(|id| {
            insts.iter().any(|(op, ops)| {
                *op == OP_DECORATE
                    && ops.len() == 2
                    && ops[0] == *id
                    && ops[1] == DEC_PER_PRIMITIVE_EXT
            })
        })
}

fn has_decoration(words: &[u32], dec: u32) -> bool {
    iter_spv(words)
        .into_iter()
        .any(|(op, ops)| op == OP_DECORATE && ops.len() >= 2 && ops[1] == dec)
}

fn compile_and_check_opt(
    source: &str,
    entry: &str,
    target: &str,
) -> (al_shader::CompiledHlslSpirv, Vec<u32>) {
    let compiled = compile_hlsl_to_spirv(
        source,
        &HlslCompileOptions {
            source_name: "entry380_test.hlsl",
            entry_point: entry,
            target,
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|e| {
        panic!("HLSL compile failed for {entry} ({target}): {e}\nSource:\n{source}")
    });

    validate_spirv(&compiled.spirv.words)
        .unwrap_or_else(|e| panic!("pre-opt validate_spirv failed for {entry} ({target}): {e}"));

    let (opt_words, _stats) = optimize_spirv_with_stats(compiled.spirv.words.clone())
        .unwrap_or_else(|e| panic!("spv_opt failed for {entry} ({target}): {e}"));

    validate_spirv(&opt_words)
        .unwrap_or_else(|e| panic!("post-opt validate_spirv failed for {entry} ({target}): {e}"));

    (compiled, opt_words)
}

// ============================================================================
// 1. HLSL Mesh Shaders (ms_6_5 / ms_6_6)
// ============================================================================

#[test]
fn entry380_mesh_shader_triangle_with_payload_and_per_primitive_cull() {
    let hlsl = r#"
        cbuffer SceneCB : register(b0) {
            float4x4 viewProj;
            float4 tint;
        };

        struct Meshlet {
            uint vertCount;
            uint primCount;
            uint vertOffset;
            uint primOffset;
        };
        StructuredBuffer<Meshlet> g_meshlets : register(t0);
        StructuredBuffer<float4> g_positions : register(t1);

        struct Payload {
            uint meshletIndices[32];
            float scale;
        };

        struct VertexOut {
            float4 pos : SV_Position;
            float2 uv : TEXCOORD0;
            float4 color : COLOR0;
        };

        struct PrimOut {
            uint primId : SV_PrimitiveID;
            bool cull : SV_CullPrimitive;
            float4 debugColor : COLOR1;
        };

        float4 transformPos(float3 p, float s) {
            return mul(viewProj, float4(p * s, 1.0f));
        }

        [outputtopology("triangle")]
        [numthreads(32, 1, 1)]
        void MS_Main(
            uint gtid : SV_GroupThreadID,
            uint gid : SV_GroupID,
            in payload Payload payload,
            out vertices VertexOut verts[64],
            out indices uint3 tris[64],
            out primitives PrimOut prims[64]
        ) {
            uint mi = payload.meshletIndices[gid];
            Meshlet m = g_meshlets[mi];
            SetMeshOutputCounts(m.vertCount, m.primCount);

            if (gtid < m.vertCount) {
                float4 p = g_positions[m.vertOffset + gtid];
                VertexOut v;
                v.pos = transformPos(p.xyz, payload.scale);
                v.uv = p.xy * 0.5f + 0.5f;
                v.color = tint;
                verts[gtid] = v;
            }
            if (gtid < m.primCount) {
                uint base = gtid * 3u;
                tris[gtid] = uint3(base, base + 1u, base + 2u);
                prims[gtid].primId = m.primOffset + gtid;
                prims[gtid].cull = (gtid & 1u) != 0u;
                prims[gtid].debugColor = float4(1.0f, 0.5f, 0.0f, 1.0f);
            }
        }
    "#;

    for target in ["ms_6_5", "ms_6_6"] {
        let (compiled, opt) = compile_and_check_opt(hlsl, "MS_Main", target);
        assert_eq!(compiled.stage, ShaderStage::Mesh);
        assert_eq!(compiled.workgroup_size, [32, 1, 1]);
        assert!(compiled
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::ConstantBuffer && b.register == 0));
        assert!(compiled
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::StructuredSrv && b.register == 0));

        for words in [&compiled.spirv.words, &opt] {
            assert!(has_cap(words, CAP_MESH_SHADING_EXT));
            assert!(has_ext(words, "SPV_EXT_mesh_shader"));
            assert!(has_exec_model(words, EXEC_MODEL_MESH_EXT));
            assert!(has_exec_mode(words, EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]));
            assert!(has_exec_mode(words, EXEC_MODE_OUTPUT_VERTICES, &[64]));
            assert!(has_exec_mode(words, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[64]));
            assert!(has_exec_mode(words, EXEC_MODE_OUTPUT_TRIANGLES_EXT, &[]));
            assert!(has_op(words, OP_SET_MESH_OUTPUTS_EXT));
            assert!(has_storage_class_var(words, SC_TASK_PAYLOAD_WORKGROUP_EXT));
            assert!(has_builtin(words, BUILTIN_POSITION));
            assert!(has_builtin(words, BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT));
            assert!(has_decoration(words, DEC_PER_PRIMITIVE_EXT));
            assert!(has_cull_prim_with_per_prim(words));
        }
    }
}

#[test]
fn entry380_mesh_shader_line_and_point_topologies_and_uint_cull() {
    let line_hlsl = r#"
        struct LineVert {
            float4 pos : SV_Position;
            float width : TEXCOORD0;
        };
        struct LinePrim {
            uint cull : SV_CullPrimitive;
        };
        [outputtopology("line")]
        [numthreads(16, 1, 1)]
        void MS_Lines(
            uint gtid : SV_GroupThreadID,
            out vertices LineVert verts[32],
            out indices uint2 lines[16],
            out primitives LinePrim prims[16]
        ) {
            SetMeshOutputCounts(32u, 16u);
            LineVert v;
            v.pos = float4(float(gtid), 0.0f, 0.0f, 1.0f);
            v.width = 1.5f;
            verts[gtid] = v;
            verts[gtid + 16u].pos = float4(float(gtid), 1.0f, 0.0f, 1.0f);
            verts[gtid + 16u].width = 1.5f;
            lines[gtid] = uint2(gtid, gtid + 16u);
            LinePrim p;
            p.cull = (gtid == 0u) ? 1u : 0u;
            prims[gtid] = p;
        }
    "#;
    let (lc, lopt) = compile_and_check_opt(line_hlsl, "MS_Lines", "ms_6_5");
    assert_eq!(lc.stage, ShaderStage::Mesh);
    for words in [&lc.spirv.words, &lopt] {
        assert!(has_exec_mode(words, EXEC_MODE_OUTPUT_LINES_EXT, &[]));
        assert!(has_builtin(words, BUILTIN_PRIMITIVE_LINE_INDICES_EXT));
        assert!(has_cull_prim_with_per_prim(words));
        assert!(has_op(words, OP_SET_MESH_OUTPUTS_EXT));
    }

    let point_hlsl = r#"
        struct PtVert {
            float4 pos : SV_Position;
        };
        [outputtopology("point")]
        [numthreads(8, 2, 1)]
        void MS_Points(
            uint gidx : SV_GroupIndex,
            out vertices PtVert verts[16],
            out indices uint pts[16]
        ) {
            SetMeshOutputCounts(16u, 16u);
            verts[gidx].pos = float4(float(gidx) * 0.1f, 0.0f, 0.0f, 1.0f);
            pts[gidx] = gidx;
        }
    "#;
    let (pc, popt) = compile_and_check_opt(point_hlsl, "MS_Points", "ms_6_6");
    assert_eq!(pc.workgroup_size, [8, 2, 1]);
    for words in [&pc.spirv.words, &popt] {
        assert!(has_exec_mode(words, EXEC_MODE_OUTPUT_POINTS, &[]));
        assert!(has_builtin(words, BUILTIN_PRIMITIVE_POINT_INDICES_EXT));
        assert!(has_op(words, OP_SET_MESH_OUTPUTS_EXT));
    }
}

// ============================================================================
// 2. HLSL Amplification / Task Shaders (as_6_5 / as_6_6)
// ============================================================================

#[test]
fn entry380_amplification_shader_dispatch_mesh_with_payload_and_without() {
    let hlsl = r#"
        cbuffer CullCB : register(b0) {
            float4 frustumPlane;
            uint totalMeshlets;
        };
        StructuredBuffer<float4> g_bounds : register(t0);

        struct TaskPayload {
            uint visibleIndices[32];
            float lodScale;
        };

        groupshared TaskPayload s_payload;
        groupshared uint s_visibleCount;

        [numthreads(32, 1, 1)]
        void AS_Main(uint dtid : SV_DispatchThreadID, uint gtid : SV_GroupThreadID) {
            if (gtid == 0u) {
                s_visibleCount = 0u;
                s_payload.lodScale = 1.0f;
            }
            GroupMemoryBarrierWithGroupSync();

            if (dtid < totalMeshlets) {
                float4 b = g_bounds[dtid];
                float d = dot(b.xyz, frustumPlane.xyz) + frustumPlane.w;
                if (d + b.w >= 0.0f) {
                    uint idx = 0u;
                    InterlockedAdd(s_visibleCount, 1u, idx);
                    if (idx < 32u) {
                        s_payload.visibleIndices[idx] = dtid;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
            DispatchMesh(s_visibleCount, 1u, 1u, s_payload);
        }
    "#;

    for target in ["as_6_5", "as_6_6"] {
        let (compiled, opt) = compile_and_check_opt(hlsl, "AS_Main", target);
        assert_eq!(compiled.stage, ShaderStage::Amplification);
        assert_eq!(compiled.workgroup_size, [32, 1, 1]);
        for words in [&compiled.spirv.words, &opt] {
            assert!(has_cap(words, CAP_MESH_SHADING_EXT));
            assert!(has_ext(words, "SPV_EXT_mesh_shader"));
            assert!(has_exec_model(words, EXEC_MODEL_TASK_EXT));
            assert!(has_exec_mode(words, EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]));
            assert!(has_op(words, OP_EMIT_MESH_TASKS_EXT));
            assert!(has_storage_class_var(words, SC_TASK_PAYLOAD_WORKGROUP_EXT));
        }
        // Verify 4-arg OpEmitMeshTasksEXT
        assert!(iter_spv(&compiled.spirv.words)
            .into_iter()
            .any(|(op, ops)| op == OP_EMIT_MESH_TASKS_EXT && ops.len() == 4));
    }

    // 3-arg DispatchMesh without payload
    let no_payload = r#"
        [numthreads(1, 1, 1)]
        void AS_Simple(uint3 gid : SV_GroupID) {
            DispatchMesh(4u + gid.x, 1u, 1u);
        }
    "#;
    let (sc, sopt) = compile_and_check_opt(no_payload, "AS_Simple", "as_6_5");
    for words in [&sc.spirv.words, &sopt] {
        assert!(has_exec_model(words, EXEC_MODEL_TASK_EXT));
        assert!(has_op(words, OP_EMIT_MESH_TASKS_EXT));
    }
    assert!(iter_spv(&sc.spirv.words)
        .into_iter()
        .any(|(op, ops)| op == OP_EMIT_MESH_TASKS_EXT && ops.len() == 3));
}

// ============================================================================
// 3. HLSL DXR 1.0/1.1 Shader Libraries (lib_6_3 / lib_6_5)
// ============================================================================

#[test]
fn entry380_dxr_library_raygen_closesthit_miss_anyhit() {
    let lib_hlsl = r#"
        cbuffer CameraCB : register(b0) {
            float4 camPos;
            float4 sunDir;
        };

        RaytracingAccelerationStructure g_scene : register(t0);
        Texture2D<float4> g_alphaTex : register(t1);
        SamplerState g_samp : register(s0);
        RWTexture2D<float4> g_output : register(u0);

        struct RayPayload {
            float4 color;
            float hitT;
            uint primIdx;
            uint instId;
            uint hit;
        };

        [shader("raygeneration")]
        void RayGenMain() {
            uint3 idx = DispatchRaysIndex();
            uint3 dim = DispatchRaysDimensions();
            float2 uv = (float2(idx.xy) + 0.5f) / float2(dim.xy);
            float2 ndc = uv * 2.0f - 1.0f;

            RayDesc ray;
            ray.Origin = camPos.xyz;
            ray.Direction = normalize(float3(ndc.x, ndc.y, 1.0f));
            ray.TMin = 0.001f;
            ray.TMax = 1000.0f;

            RayPayload payload = (RayPayload)0;
            TraceRay(
                g_scene,
                RAY_FLAG_CULL_BACK_FACING_TRIANGLES | RAY_FLAG_FORCE_OPAQUE,
                0xFFu,
                0u,
                1u,
                0u,
                ray,
                payload
            );
            g_output[idx.xy] = payload.color;
        }

        [shader("closesthit")]
        void ClosestHitMain(
            inout RayPayload payload,
            in BuiltInTriangleIntersectionAttributes attr
        ) {
            float3 orig = WorldRayOrigin();
            float3 dir = WorldRayDirection();
            float3 oOrig = ObjectRayOrigin();
            float3 oDir = ObjectRayDirection();
            float t = RayTCurrent();
            float tMin = RayTMin();
            uint pid = PrimitiveIndex();
            uint iid = InstanceID();
            uint iidx = InstanceIndex();
            uint gidx = GeometryIndex();
            uint hkind = HitKind();
            uint rflags = RayFlags();

            float3 hitPos = orig + dir * t;
            float ndl = saturate(dot(normalize(hitPos + oOrig + oDir), sunDir.xyz));
            payload.color = float4(attr.barycentrics.x, attr.barycentrics.y, ndl, 1.0f);
            payload.hitT = t - tMin;
            payload.primIdx = pid + gidx + hkind;
            payload.instId = iid + iidx + rflags;
            payload.hit = 1u;
        }

        [shader("miss")]
        void MissMain(inout RayPayload payload) {
            float3 dir = WorldRayDirection();
            float t = saturate(dir.y * 0.5f + 0.5f);
            payload.color = lerp(float4(0.1f, 0.1f, 0.2f, 1.0f), float4(0.5f, 0.7f, 1.0f, 1.0f), t);
            payload.hitT = RayTCurrent();
            payload.hit = 0u;
        }

        [shader("anyhit")]
        void AnyHitMain(
            inout RayPayload payload,
            in BuiltInTriangleIntersectionAttributes attr
        ) {
            float4 tex = g_alphaTex.SampleLevel(g_samp, attr.barycentrics, 0.0f);
            if (tex.a < 0.5f) {
                IgnoreHit();
            }
            if (PrimitiveIndex() == 0u && InstanceID() == 1u && RayTCurrent() < 10.0f) {
                payload.hit = 2u;
                AcceptHitAndEndSearch();
            }
        }
    "#;

    for target in ["lib_6_3", "lib_6_5"] {
        // RayGeneration
        let (rg, rg_opt) = compile_and_check_opt(lib_hlsl, "RayGenMain", target);
        assert_eq!(rg.stage, ShaderStage::RayGeneration);
        assert!(rg
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::AccelerationStructure && b.register == 0));
        assert!(rg
            .bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::StorageImage && b.register == 0));
        for words in [&rg.spirv.words, &rg_opt] {
            assert!(has_cap(words, CAP_RAY_TRACING_KHR));
            assert!(has_ext(words, "SPV_KHR_ray_tracing"));
            assert!(has_exec_model(words, EXEC_MODEL_RAY_GENERATION_KHR));
            assert!(has_op(words, OP_TYPE_ACCELERATION_STRUCTURE_KHR));
            assert!(has_op(words, OP_TRACE_RAY_KHR));
            assert!(has_storage_class_var(words, SC_RAY_PAYLOAD_KHR));
            assert!(has_builtin(words, BUILTIN_LAUNCH_ID_KHR));
            assert!(has_builtin(words, BUILTIN_LAUNCH_SIZE_KHR));
        }

        // ClosestHit
        let (ch, ch_opt) = compile_and_check_opt(lib_hlsl, "ClosestHitMain", target);
        assert_eq!(ch.stage, ShaderStage::ClosestHit);
        for words in [&ch.spirv.words, &ch_opt] {
            assert!(has_exec_model(words, EXEC_MODEL_CLOSEST_HIT_KHR));
            assert!(has_storage_class_var(words, SC_INCOMING_RAY_PAYLOAD_KHR));
            assert!(has_storage_class_var(words, SC_HIT_ATTRIBUTE_KHR));
            assert!(has_builtin(words, BUILTIN_WORLD_RAY_ORIGIN_KHR));
            assert!(has_builtin(words, BUILTIN_WORLD_RAY_DIRECTION_KHR));
            assert!(has_builtin(words, BUILTIN_OBJECT_RAY_ORIGIN_KHR));
            assert!(has_builtin(words, BUILTIN_OBJECT_RAY_DIRECTION_KHR));
            assert!(has_builtin(words, BUILTIN_RAY_TMIN_KHR));
            assert!(has_builtin(words, BUILTIN_RAY_TMAX_KHR));
            assert!(has_builtin(words, BUILTIN_PRIMITIVE_ID));
            assert!(has_builtin(words, BUILTIN_INSTANCE_CUSTOM_INDEX_KHR));
            assert!(has_builtin(words, BUILTIN_INSTANCE_ID));
            assert!(has_builtin(words, BUILTIN_RAY_GEOMETRY_INDEX_KHR));
            assert!(has_builtin(words, BUILTIN_HIT_KIND_KHR));
            assert!(has_builtin(words, BUILTIN_INCOMING_RAY_FLAGS_KHR));
        }

        // Miss
        let (ms, ms_opt) = compile_and_check_opt(lib_hlsl, "MissMain", target);
        assert_eq!(ms.stage, ShaderStage::Miss);
        for words in [&ms.spirv.words, &ms_opt] {
            assert!(has_exec_model(words, EXEC_MODEL_MISS_KHR));
            assert!(has_storage_class_var(words, SC_INCOMING_RAY_PAYLOAD_KHR));
            assert!(has_builtin(words, BUILTIN_WORLD_RAY_DIRECTION_KHR));
            assert!(has_builtin(words, BUILTIN_RAY_TMAX_KHR));
        }

        // AnyHit
        let (ah, ah_opt) = compile_and_check_opt(lib_hlsl, "AnyHitMain", target);
        assert_eq!(ah.stage, ShaderStage::AnyHit);
        for words in [&ah.spirv.words, &ah_opt] {
            assert!(has_exec_model(words, EXEC_MODEL_ANY_HIT_KHR));
            assert!(has_storage_class_var(words, SC_INCOMING_RAY_PAYLOAD_KHR));
            assert!(has_storage_class_var(words, SC_HIT_ATTRIBUTE_KHR));
            assert!(has_op(words, OP_IGNORE_INTERSECTION_KHR));
            assert!(has_op(words, OP_TERMINATE_RAY_KHR));
            assert!(has_builtin(words, BUILTIN_PRIMITIVE_ID));
            assert!(has_builtin(words, BUILTIN_INSTANCE_CUSTOM_INDEX_KHR));
            assert!(has_builtin(words, BUILTIN_RAY_TMAX_KHR));
        }
    }
}

// ============================================================================
// 4. Unified SM5 forwarding & negative diagnostics
// ============================================================================

#[test]
fn entry380_negative_diagnostics_and_sm5_forwarding() {
    // SM5 forwarding works cleanly through compile_hlsl_to_spirv
    let vs = r#"
        float4 VS_Main(float3 pos : POSITION) : SV_Position {
            return float4(pos, 1.0f);
        }
    "#;
    let (vsc, _) = compile_and_check_opt(vs, "VS_Main", "vs_5_0");
    assert_eq!(vsc.stage, ShaderStage::Vertex);

    // compile_hlsl_to_dxbc refuses DX12U SM6+ stages with clear error
    for target in ["ms_6_5", "as_6_5", "lib_6_3"] {
        let err = compile_hlsl_to_dxbc(
            "void Main() {}",
            &HlslCompileOptions {
                source_name: "bad.hlsl",
                entry_point: "Main",
                target,
                defines: &[],
                flags: 0,
            },
        )
        .expect_err("compile_hlsl_to_dxbc must reject DX12U stages");
        assert!(err.message.contains("compile_hlsl_to_spirv"));
    }

    // Missing [outputtopology] in mesh shader
    let bad_mesh = r#"
        struct V { float4 pos : SV_Position; };
        [numthreads(1, 1, 1)]
        void MS_Bad(out vertices V verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3u, 1u);
        }
    "#;
    assert!(compile_hlsl_to_spirv(
        bad_mesh,
        &HlslCompileOptions {
            source_name: "bad.hlsl",
            entry_point: "MS_Bad",
            target: "ms_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    // IgnoreHit rejected in closesthit
    let bad_ch = r#"
        struct P { float4 c; };
        [shader("closesthit")]
        void CH_Bad(inout P p) { IgnoreHit(); }
    "#;
    assert!(compile_hlsl_to_spirv(
        bad_ch,
        &HlslCompileOptions {
            source_name: "bad.hlsl",
            entry_point: "CH_Bad",
            target: "lib_6_3",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    // AcceptHitAndEndSearch rejected in miss
    let bad_miss = r#"
        struct P { float4 c; };
        [shader("miss")]
        void M_Bad(inout P p) { AcceptHitAndEndSearch(); }
    "#;
    assert!(compile_hlsl_to_spirv(
        bad_miss,
        &HlslCompileOptions {
            source_name: "bad.hlsl",
            entry_point: "M_Bad",
            target: "lib_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    // DispatchMesh rejected in mesh shader
    let bad_dm = r#"
        struct V { float4 pos : SV_Position; };
        [outputtopology("triangle")]
        [numthreads(1, 1, 1)]
        void MS_DM(out vertices V verts[3], out indices uint3 tris[1]) {
            DispatchMesh(1u, 1u, 1u);
        }
    "#;
    assert!(compile_hlsl_to_spirv(
        bad_dm,
        &HlslCompileOptions {
            source_name: "bad.hlsl",
            entry_point: "MS_DM",
            target: "ms_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    // SetMeshOutputCounts rejected in amplification shader
    let bad_smoc = r#"
        [numthreads(1, 1, 1)]
        void AS_Bad() {
            SetMeshOutputCounts(3u, 1u);
            DispatchMesh(1u, 1u, 1u);
        }
    "#;
    assert!(compile_hlsl_to_spirv(
        bad_smoc,
        &HlslCompileOptions {
            source_name: "bad.hlsl",
            entry_point: "AS_Bad",
            target: "as_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());

    // Missing [shader(...)] in lib_6_3
    assert!(compile_hlsl_to_spirv(
        "void Main() {}",
        &HlslCompileOptions {
            source_name: "bad.hlsl",
            entry_point: "Main",
            target: "lib_6_3",
            defines: &[],
            flags: 0,
        },
    )
    .is_err());
}

// ============================================================================
// 5. Deterministic 2,600-case Fuzz Suite
// ============================================================================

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

    fn range(&mut self, max: usize) -> usize {
        (self.next() as usize) % max
    }

    fn coin(&mut self) -> bool {
        (self.next() & 1) != 0
    }
}

#[test]
fn entry380_deterministic_fuzz_2600_mesh_amplification_dxr_lib() {
    let mut rng = Rng(0x0380_D12E_A5F1_9B27);
    let mut mesh_count = 0usize;
    let mut amp_count = 0usize;
    let mut dxr_count = 0usize;

    let wg_choices = [
        (1u32, 1u32, 1u32),
        (8, 1, 1),
        (16, 1, 1),
        (32, 1, 1),
        (8, 4, 1),
        (4, 4, 2),
    ];
    let ray_flags_list = [
        "RAY_FLAG_NONE",
        "RAY_FLAG_FORCE_OPAQUE",
        "RAY_FLAG_FORCE_NON_OPAQUE",
        "RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH",
        "RAY_FLAG_SKIP_CLOSEST_HIT_SHADER",
        "RAY_FLAG_CULL_BACK_FACING_TRIANGLES",
        "RAY_FLAG_CULL_FRONT_FACING_TRIANGLES",
        "RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES",
    ];
    let math_exprs = [
        "saturate(dot(a, b))",
        "abs(a.x - b.y)",
        "clamp(a.z + b.z, 0.0f, 1.0f)",
        "lerp(0.25f, 0.75f, saturate(a.y))",
        "length(a - b)",
        "sqrt(abs(a.x * b.x) + 0.01f)",
        "sin(a.x) * cos(b.y)",
        "mad(a.x, b.y, 0.5f)",
        "smoothstep(0.0f, 1.0f, saturate(a.z))",
    ];

    // 800 Mesh shader cases (ms_6_5 / ms_6_6)
    for case in 0..800 {
        let target = if rng.coin() { "ms_6_5" } else { "ms_6_6" };
        let (wx, wy, wz) = wg_choices[rng.range(wg_choices.len())];
        let topo_kind = rng.range(3);
        let (topo_str, idx_ty, idx_ctor, expected_mode, expected_builtin) = match topo_kind {
            0 => (
                "triangle",
                "uint3",
                "uint3(i, i + 1u, i + 2u)",
                EXEC_MODE_OUTPUT_TRIANGLES_EXT,
                BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT,
            ),
            1 => (
                "line",
                "uint2",
                "uint2(i, i + 1u)",
                EXEC_MODE_OUTPUT_LINES_EXT,
                BUILTIN_PRIMITIVE_LINE_INDICES_EXT,
            ),
            _ => (
                "point",
                "uint",
                "i",
                EXEC_MODE_OUTPUT_POINTS,
                BUILTIN_PRIMITIVE_POINT_INDICES_EXT,
            ),
        };
        let max_v = [8u32, 16, 32, 64, 128][rng.range(5)];
        let max_p = [4u32, 8, 16, 32, 64][rng.range(5)];
        let use_payload = rng.coin();
        let use_prim_out = rng.coin();
        let use_cull = use_prim_out && rng.coin();
        let cull_is_uint = rng.coin();
        let use_struct_write = rng.coin();
        let use_cb = rng.coin();
        let use_sb = rng.coin();
        let math_e = math_exprs[rng.range(math_exprs.len())];

        let mut src = String::new();
        if use_cb {
            src.push_str("cbuffer MeshCB : register(b0) { float4 uScale; uint uOffset; };\n");
        }
        if use_sb {
            src.push_str("StructuredBuffer<float4> gVerts : register(t0);\n");
        }
        if use_payload {
            src.push_str("struct Pay { uint baseIdx; float k; uint arr[4]; };\n");
        }
        src.push_str("struct VOut { float4 pos : SV_Position; float3 nrm : NORMAL0; uint id : TEXCOORD0; };\n");
        if use_prim_out {
            src.push_str("struct POut { uint pid : SV_PrimitiveID;\n");
            if use_cull {
                if cull_is_uint {
                    src.push_str("  uint cull : SV_CullPrimitive;\n");
                } else {
                    src.push_str("  bool cull : SV_CullPrimitive;\n");
                }
            }
            src.push_str("  float4 col : COLOR0; };\n");
        }
        src.push_str(&format!(
            "[outputtopology(\"{topo_str}\")]\n[numthreads({wx}, {wy}, {wz})]\nvoid MS_Fuzz(\n  uint gtid : SV_GroupIndex,\n  uint3 gid : SV_GroupID,\n"
        ));
        if use_payload {
            src.push_str("  in payload Pay pay,\n");
        }
        src.push_str(&format!(
            "  out vertices VOut verts[{max_v}],\n  out indices {idx_ty} inds[{max_p}]"
        ));
        if use_prim_out {
            src.push_str(&format!(",\n  out primitives POut prims[{max_p}]"));
        }
        src.push_str("\n) {\n");
        src.push_str(&format!("  uint nv = {max_v}u;\n  uint np = {max_p}u;\n"));
        src.push_str("  SetMeshOutputCounts(nv, np);\n");
        src.push_str("  float3 a = float3(float(gtid), float(gid.x), 0.5f);\n");
        src.push_str("  float3 b = float3(0.2f, 0.7f, 0.4f);\n");
        src.push_str(&format!("  float m = {math_e};\n"));
        if use_payload {
            src.push_str("  m += pay.k;\n");
        }
        if use_cb {
            src.push_str("  m *= uScale.x;\n");
        }
        if use_sb {
            src.push_str("  a += gVerts[gtid].xyz;\n");
        }
        src.push_str("  if (gtid < nv) {\n");
        if use_struct_write {
            src.push_str("    VOut vo;\n    vo.pos = float4(a * m, 1.0f);\n    vo.nrm = normalize(a + float3(0.0f, 1.0f, 0.0f));\n    vo.id = gtid;\n    verts[gtid] = vo;\n");
        } else {
            src.push_str("    verts[gtid].pos = float4(a * m, 1.0f);\n    verts[gtid].nrm = b;\n    verts[gtid].id = gtid;\n");
        }
        src.push_str("  }\n");
        src.push_str(&format!("  uint i = min(gtid, {max_p}u - 1u);\n"));
        src.push_str(&format!("  if (gtid < np) {{\n    inds[i] = {idx_ctor};\n"));
        if use_prim_out {
            if use_struct_write {
                src.push_str("    POut po;\n    po.pid = i;\n");
                if use_cull {
                    if cull_is_uint {
                        src.push_str("    po.cull = (i & 1u);\n");
                    } else {
                        src.push_str("    po.cull = (i & 1u) != 0u;\n");
                    }
                }
                src.push_str("    po.col = float4(m, 0.5f, 0.25f, 1.0f);\n    prims[i] = po;\n");
            } else {
                src.push_str("    prims[i].pid = i;\n");
                if use_cull {
                    if cull_is_uint {
                        src.push_str("    prims[i].cull = (i & 1u);\n");
                    } else {
                        src.push_str("    prims[i].cull = (i & 1u) != 0u;\n");
                    }
                }
                src.push_str("    prims[i].col = float4(m, 0.5f, 0.25f, 1.0f);\n");
            }
        }
        src.push_str("  }\n}\n");

        let (compiled, opt) = compile_and_check_opt(&src, "MS_Fuzz", target);
        assert_eq!(compiled.stage, ShaderStage::Mesh, "case {case}");
        for words in [&compiled.spirv.words, &opt] {
            assert!(has_cap(words, CAP_MESH_SHADING_EXT), "case {case}");
            assert!(has_exec_mode(words, expected_mode, &[]), "case {case}");
            assert!(
                has_exec_mode(words, EXEC_MODE_OUTPUT_VERTICES, &[max_v]),
                "case {case}"
            );
            assert!(
                has_exec_mode(words, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[max_p]),
                "case {case}"
            );
            assert!(has_builtin(words, expected_builtin), "case {case}");
            assert!(has_op(words, OP_SET_MESH_OUTPUTS_EXT), "case {case}");
            if use_payload {
                assert!(
                    has_storage_class_var(words, SC_TASK_PAYLOAD_WORKGROUP_EXT),
                    "case {case}"
                );
            }
            if use_prim_out {
                assert!(has_decoration(words, DEC_PER_PRIMITIVE_EXT), "case {case}");
            }
            if use_cull {
                assert!(has_cull_prim_with_per_prim(words), "case {case}");
            }
        }
        mesh_count += 1;
    }

    // 600 Amplification / Task shader cases (as_6_5 / as_6_6)
    for case in 0..600 {
        let target = if rng.coin() { "as_6_5" } else { "as_6_6" };
        let (wx, wy, wz) = wg_choices[rng.range(wg_choices.len())];
        let with_payload = rng.coin();
        let conditional_dm = rng.coin();
        let use_atomic = rng.coin();
        let use_loop = rng.coin();
        let gx = 1 + (rng.range(8) as u32);
        let gy = 1 + (rng.range(4) as u32);

        let mut src = String::new();
        src.push_str("cbuffer TaskCB : register(b0) { uint count; float thresh; };\n");
        src.push_str("StructuredBuffer<float4> gBounds : register(t0);\n");
        if with_payload {
            src.push_str(
                "struct TP { uint list[16]; float scale; uint flags; };\ngroupshared TP s_pay;\n",
            );
        }
        if use_atomic {
            src.push_str("groupshared uint s_cnt;\n");
        }
        src.push_str(&format!(
            "[numthreads({wx}, {wy}, {wz})]\nvoid AS_Fuzz(uint3 dtid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {{\n"
        ));
        if use_atomic {
            src.push_str(
                "  if (gtid == 0u) { s_cnt = 0u; }\n  GroupMemoryBarrierWithGroupSync();\n",
            );
        }
        if with_payload {
            src.push_str("  s_pay.scale = thresh;\n  s_pay.flags = dtid.x;\n");
            if use_loop {
                src.push_str("  for (uint k = 0u; k < 4u; ++k) { s_pay.list[k] = k + dtid.x; }\n");
            }
        }
        if use_atomic {
            src.push_str("  float4 b = gBounds[dtid.x];\n  if (b.w > thresh) { uint o = 0u; InterlockedAdd(s_cnt, 1u, o); }\n  GroupMemoryBarrierWithGroupSync();\n");
        }
        let dm_call = if with_payload {
            format!("DispatchMesh({gx}u, {gy}u, 1u, s_pay);")
        } else {
            format!("DispatchMesh({gx}u, {gy}u, 1u);")
        };
        if conditional_dm {
            src.push_str(&format!("  if (gtid == 0u) {{ {dm_call} }}\n"));
        } else {
            src.push_str(&format!("  {dm_call}\n"));
        }
        src.push_str("}\n");

        let (compiled, opt) = compile_and_check_opt(&src, "AS_Fuzz", target);
        assert_eq!(compiled.stage, ShaderStage::Amplification, "case {case}");
        for words in [&compiled.spirv.words, &opt] {
            assert!(has_cap(words, CAP_MESH_SHADING_EXT), "case {case}");
            assert!(has_exec_model(words, EXEC_MODEL_TASK_EXT), "case {case}");
            assert!(has_op(words, OP_EMIT_MESH_TASKS_EXT), "case {case}");
            if with_payload {
                assert!(
                    has_storage_class_var(words, SC_TASK_PAYLOAD_WORKGROUP_EXT),
                    "case {case}"
                );
            }
        }
        amp_count += 1;
    }

    // 1,200 DXR Library shader cases (lib_6_3 / lib_6_5)
    for case in 0..1200 {
        let target = if rng.coin() { "lib_6_3" } else { "lib_6_5" };
        let kind = rng.range(4);
        let f1 = ray_flags_list[rng.range(ray_flags_list.len())];
        let f2 = ray_flags_list[rng.range(ray_flags_list.len())];
        let math_e = math_exprs[rng.range(math_exprs.len())];
        let use_init_list = rng.coin();
        let nested_trace = rng.coin();

        let (src, entry, expected_model, check_op) = match kind {
            0 => {
                let ray_decl = if use_init_list {
                    "RayDesc r = { float3(0.0f, 0.0f, 0.0f), 0.001f, normalize(float3(ndc, 1.0f)), 500.0f };"
                } else {
                    "RayDesc r; r.Origin = float3(0.0f, 0.0f, 0.0f); r.TMin = 0.001f; r.Direction = normalize(float3(ndc, 1.0f)); r.TMax = 500.0f;"
                };
                let s = format!(
                    r#"
                    RaytracingAccelerationStructure g_as : register(t0);
                    RWTexture2D<float4> g_out : register(u0);
                    struct RP {{ float4 col; float t; }};
                    [shader("raygeneration")]
                    void RT_Fuzz() {{
                        uint3 id = DispatchRaysIndex();
                        uint3 dm = DispatchRaysDimensions();
                        float2 ndc = (float2(id.xy) / float2(dm.xy)) * 2.0f - 1.0f;
                        {ray_decl}
                        RP p = (RP)0;
                        TraceRay(g_as, {f1} | {f2}, 0xFFu, 0u, 1u, 0u, r, p);
                        float3 a = r.Direction; float3 b = float3(ndc, 0.5f);
                        p.col.x += {math_e};
                        g_out[id.xy] = p.col;
                    }}
                    "#
                );
                (
                    s,
                    "RT_Fuzz",
                    EXEC_MODEL_RAY_GENERATION_KHR,
                    Some(OP_TRACE_RAY_KHR),
                )
            }
            1 => {
                let trace_snip = if nested_trace {
                    format!(
                        "RayDesc sr; sr.Origin = orig + dir * t; sr.TMin = 0.01f; sr.Direction = float3(0.0f, 1.0f, 0.0f); sr.TMax = 100.0f; TraceRay(g_as, {f1}, 0xFFu, 0u, 1u, 0u, sr, p);"
                    )
                } else {
                    String::new()
                };
                let s = format!(
                    r#"
                    RaytracingAccelerationStructure g_as : register(t0);
                    struct RP {{ float4 col; uint meta; }};
                    [shader("closesthit")]
                    void RT_Fuzz(inout RP p, in BuiltInTriangleIntersectionAttributes attr) {{
                        float3 orig = WorldRayOrigin();
                        float3 dir = WorldRayDirection();
                        float t = RayTCurrent();
                        float3 a = orig + dir * t;
                        float3 b = float3(attr.barycentrics, 0.5f);
                        p.col = float4(attr.barycentrics.x, attr.barycentrics.y, {math_e}, 1.0f);
                        p.meta = PrimitiveIndex() + InstanceID() + InstanceIndex() + GeometryIndex() + HitKind();
                        {trace_snip}
                    }}
                    "#
                );
                (
                    s,
                    "RT_Fuzz",
                    EXEC_MODEL_CLOSEST_HIT_KHR,
                    if nested_trace {
                        Some(OP_TRACE_RAY_KHR)
                    } else {
                        None
                    },
                )
            }
            2 => {
                let s = format!(
                    r#"
                    struct RP {{ float4 col; float t; }};
                    [shader("miss")]
                    void RT_Fuzz(inout RP p) {{
                        float3 a = WorldRayDirection();
                        float3 b = WorldRayOrigin();
                        p.col = float4(saturate(a), {math_e});
                        p.t = RayTCurrent();
                    }}
                    "#
                );
                (s, "RT_Fuzz", EXEC_MODEL_MISS_KHR, None)
            }
            _ => {
                let do_ignore = rng.coin();
                let term_stmt = if do_ignore {
                    "IgnoreHit();"
                } else {
                    "AcceptHitAndEndSearch();"
                };
                let term_op = if do_ignore {
                    OP_IGNORE_INTERSECTION_KHR
                } else {
                    OP_TERMINATE_RAY_KHR
                };
                let s = format!(
                    r#"
                    struct RP {{ float4 col; uint flag; }};
                    [shader("anyhit")]
                    void RT_Fuzz(inout RP p, in BuiltInTriangleIntersectionAttributes attr) {{
                        float3 a = WorldRayDirection();
                        float3 b = float3(attr.barycentrics, 0.25f);
                        if ({math_e} < 0.5f && (PrimitiveIndex() + InstanceID()) < 16u && RayTCurrent() > 0.0f) {{
                            p.flag = 1u;
                            {term_stmt}
                        }}
                    }}
                    "#
                );
                (s, "RT_Fuzz", EXEC_MODEL_ANY_HIT_KHR, Some(term_op))
            }
        };

        let (compiled, opt) = compile_and_check_opt(&src, entry, target);
        for words in [&compiled.spirv.words, &opt] {
            assert!(has_cap(words, CAP_RAY_TRACING_KHR), "case {case}");
            assert!(has_ext(words, "SPV_KHR_ray_tracing"), "case {case}");
            assert!(has_exec_model(words, expected_model), "case {case}");
            if let Some(op) = check_op {
                assert!(has_op(words, op), "case {case} missing opcode {op}");
            }
        }
        dxr_count += 1;
    }

    assert_eq!(mesh_count, 800);
    assert_eq!(amp_count, 600);
    assert_eq!(dxr_count, 1200);
    assert_eq!(mesh_count + amp_count + dxr_count, 2600);
}
