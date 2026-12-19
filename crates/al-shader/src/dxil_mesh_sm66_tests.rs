mod mesh_sm66_tests {
use super::*;

#[test]
fn entry272_mesh_shader_triangles_lines_points_and_payload_trace() {
    let mk_c_i32 = |vals: &mut Vec<LlvmValue>, v: u64| {
        let id = vals.len();
        vals.push(LlvmValue {
            ty: 1,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 1,
                val: LlvmConstant::Int(v),
            },
        });
        id
    };
    let mk_c_f32 = |vals: &mut Vec<LlvmValue>, f: f32| {
        let id = vals.len();
        vals.push(LlvmValue {
            ty: 2,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 2,
                val: LlvmConstant::FloatBits(f.to_bits()),
            },
        });
        id
    };
    let mk_c_i1 = |vals: &mut Vec<LlvmValue>, b: bool| {
        let id = vals.len();
        vals.push(LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::Int(u64::from(b)),
            },
        });
        id
    };
    let mk_inst = |vals: &mut Vec<LlvmValue>, ty: usize| {
        let id = vals.len();
        vals.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
        id
    };
    let mk_call =
        |res_id: Option<usize>, ret_ty: usize, name: &str, args: Vec<usize>| IrInstruction::Call {
            res_id,
            ret_ty,
            callee_id: 0,
            callee_name: name.to_owned(),
            args,
        };

    for (topo_id, expect_exec_mode, expect_builtin) in [
        (
            2u32,
            EXEC_MODE_OUTPUT_TRIANGLES_EXT,
            BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT,
        ),
        (
            1u32,
            EXEC_MODE_OUTPUT_LINES_EXT,
            BUILTIN_PRIMITIVE_LINE_INDICES_EXT,
        ),
        (
            3u32,
            EXEC_MODE_OUTPUT_POINTS,
            BUILTIN_PRIMITIVE_POINT_INDICES_EXT,
        ),
    ] {
        let types = vec![
            LlvmType::Void,        // 0
            LlvmType::Integer(32), // 1
            LlvmType::Float,       // 2
            LlvmType::Integer(1),  // 3
            LlvmType::Struct {
                // 4: Payload { i32, f32 }
                name: Some("struct.Payload".to_owned()),
                fields: vec![1, 2],
                is_packed: false,
            },
            LlvmType::Pointer {
                pointee: 4,
                addr_space: 0,
            }, // 5: Payload*
        ];
        let mut vals = Vec::new();
        let op_payload = mk_c_i32(&mut vals, u64::from(DXOP_GET_MESH_PAYLOAD));
        let op_set = mk_c_i32(&mut vals, u64::from(DXOP_SET_MESH_OUTPUT_COUNTS));
        let op_emit = mk_c_i32(&mut vals, u64::from(DXOP_EMIT_INDICES));
        let op_vout = mk_c_i32(&mut vals, u64::from(DXOP_STORE_VERTEX_OUTPUT));
        let op_pout = mk_c_i32(&mut vals, u64::from(DXOP_STORE_PRIMITIVE_OUTPUT));
        let c0 = mk_c_i32(&mut vals, 0);
        let c1 = mk_c_i32(&mut vals, 1);
        let c2 = mk_c_i32(&mut vals, 2);
        let c3 = mk_c_i32(&mut vals, 3);
        let cf1 = mk_c_f32(&mut vals, 1.0);
        let cb_false = mk_c_i1(&mut vals, false);
        let payload_ptr = mk_inst(&mut vals, 5);
        let field_ptr = mk_inst(&mut vals, 5);
        let p_val = mk_inst(&mut vals, 1);

        let blk = vec![
            mk_call(
                Some(payload_ptr),
                5,
                "dx.op.getMeshPayload.struct.Payload",
                vec![op_payload],
            ),
            IrInstruction::Gep {
                res_id: field_ptr,
                ptr_ty: 5,
                base: payload_ptr,
                indices: vec![c0, c0],
            },
            IrInstruction::Load {
                res_id: p_val,
                ty: 1,
                ptr: field_ptr,
            },
            mk_call(None, 0, "dx.op.setMeshOutputCounts", vec![op_set, c3, c1]),
            mk_call(
                None,
                0,
                "dx.op.storeVertexOutput.f32",
                vec![op_vout, c0, c0, c0, cf1, c0],
            ),
            mk_call(
                None,
                0,
                "dx.op.storeVertexOutput.f32",
                vec![op_vout, c0, c0, c3, cf1, c0],
            ),
            mk_call(
                None,
                0,
                "dx.op.storeVertexOutput.i32",
                vec![op_vout, c1, c0, c0, p_val, c0],
            ),
            mk_call(
                None,
                0,
                "dx.op.storePrimitiveOutput.f32",
                vec![op_pout, c0, c0, c0, cf1, c0],
            ),
            mk_call(
                None,
                0,
                "dx.op.storePrimitiveOutput.i1",
                vec![op_pout, c1, c0, c0, cb_false, c0],
            ),
            mk_call(None, 0, "dx.op.emitIndices", vec![op_emit, c0, c0, c1, c2]),
            IrInstruction::Ret { val: None },
        ];
        let mut module = ParsedDxilModule {
            stage: ShaderStage::Mesh,
            sm_major: 6,
            sm_minor: 5,
            workgroup_size: [32, 1, 1],
            gs_state: None,
            ms_state: Some(DxilMsState {
                max_vertex_count: 3,
                max_primitive_count: 1,
                output_topology: topo_id,
                payload_size_bytes: 8,
            }),
            as_state: None,
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            resources: Vec::new(),
            inputs: Vec::new(),
            outputs: vec![
                DxilSigElem {
                    sig_id: 0,
                    semantic_name: "SV_Position".to_owned(),
                    semantic_index: 0,
                    sys_val_kind: 1,
                    comp_type: 3,
                    start_row: 0,
                    rows: 1,
                    start_col: 0,
                    cols: 4,
                },
                DxilSigElem {
                    sig_id: 1,
                    semantic_name: "COLOR".to_owned(),
                    semantic_index: 0,
                    sys_val_kind: 0,
                    comp_type: 1,
                    start_row: 1,
                    rows: 1,
                    start_col: 0,
                    cols: 1,
                },
            ],
            prim_outputs: vec![
                DxilSigElem {
                    sig_id: 0,
                    semantic_name: "PRIMCOLOR".to_owned(),
                    semantic_index: 0,
                    sys_val_kind: 0,
                    comp_type: 3,
                    start_row: 0,
                    rows: 1,
                    start_col: 0,
                    cols: 4,
                },
                DxilSigElem {
                    sig_id: 1,
                    semantic_name: "SV_CullPrimitive".to_owned(),
                    semantic_index: 0,
                    sys_val_kind: 0,
                    comp_type: 1,
                    start_row: 1,
                    rows: 1,
                    start_col: 0,
                    cols: 1,
                },
            ],
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 0,
                values: vals,
                blocks: vec![blk],
            }),
        };
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func).expect("lower MeshEXT");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid MeshEXT SPIR-V");
        let insts = decode_spv_insts(&words);
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_MESH_EXT)));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_EXECUTION_MODE && ops.get(1) == Some(&expect_exec_mode)));
        assert!(insts.iter().any(|(op, ops)| *op == OP_EXECUTION_MODE
            && ops.get(1) == Some(&EXEC_MODE_OUTPUT_VERTICES)
            && ops.get(2) == Some(&3)));
        assert!(insts.iter().any(|(op, ops)| *op == OP_EXECUTION_MODE
            && ops.get(1) == Some(&EXEC_MODE_OUTPUT_PRIMITIVES_EXT)
            && ops.get(2) == Some(&1)));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_SET_MESH_OUTPUTS_EXT && ops.len() == 2));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_PER_PRIMITIVE_EXT)));
        assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
            && ops.get(1) == Some(&DEC_BUILTIN)
            && ops.get(2) == Some(&expect_builtin)));
        assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
            && ops.get(1) == Some(&DEC_BUILTIN)
            && ops.get(2) == Some(&BUILTIN_CULL_PRIMITIVE_EXT)));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_VARIABLE
                && ops.get(2) == Some(&SC_TASK_PAYLOAD_WORKGROUP_EXT)));
    }
}

#[test]
fn entry272_amplification_shader_alloca_and_no_payload_dispatch_mesh() {
    let mk_c_i32 = |vals: &mut Vec<LlvmValue>, v: u64| {
        let id = vals.len();
        vals.push(LlvmValue {
            ty: 1,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 1,
                val: LlvmConstant::Int(v),
            },
        });
        id
    };
    let mk_inst = |vals: &mut Vec<LlvmValue>, ty: usize| {
        let id = vals.len();
        vals.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
        id
    };
    let types = vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(32), // 1
        LlvmType::Struct {
            // 2: Payload { i32 }
            name: Some("struct.Payload".to_owned()),
            fields: vec![1],
            is_packed: false,
        },
        LlvmType::Pointer {
            pointee: 2,
            addr_space: 0,
        }, // 3: Payload*
        LlvmType::Pointer {
            pointee: 1,
            addr_space: 0,
        }, // 4: i32*
    ];
    // Case 1: local alloca payload promoted to TaskPayloadWorkgroupEXT + 4-op OpEmitMeshTasksEXT.
    {
        let mut vals = Vec::new();
        let op_dm = mk_c_i32(&mut vals, u64::from(DXOP_DISPATCH_MESH));
        let c0 = mk_c_i32(&mut vals, 0);
        let c1 = mk_c_i32(&mut vals, 1);
        let c4 = mk_c_i32(&mut vals, 4);
        let payload = mk_inst(&mut vals, 3);
        let field_p = mk_inst(&mut vals, 4);
        let blk = vec![
            IrInstruction::Alloca {
                res_id: payload,
                elem_ty: 2,
                ptr_ty: 3,
            },
            IrInstruction::Gep {
                res_id: field_p,
                ptr_ty: 4,
                base: payload,
                indices: vec![c0, c0],
            },
            IrInstruction::Store {
                ptr: field_p,
                val: c4,
            },
            IrInstruction::Call {
                res_id: None,
                ret_ty: 0,
                callee_id: 0,
                callee_name: "dx.op.dispatchMesh.struct.Payload".to_owned(),
                args: vec![op_dm, c4, c1, c1, payload],
            },
            IrInstruction::Ret { val: None },
        ];
        let mut module = ParsedDxilModule {
            stage: ShaderStage::Amplification,
            sm_major: 6,
            sm_minor: 5,
            workgroup_size: [32, 1, 1],
            gs_state: None,
            ms_state: None,
            as_state: Some(DxilAsState {
                payload_size_bytes: 4,
            }),
            types: types.clone(),
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            resources: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            prim_outputs: Vec::new(),
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 0,
                values: vals,
                blocks: vec![blk],
            }),
        };
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower TaskEXT alloca payload");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid TaskEXT alloca payload SPIR-V");
        let insts = decode_spv_insts(&words);
        let payload_var_id = insts
            .iter()
            .find_map(|(op, ops)| {
                (*op == OP_VARIABLE && ops.get(2) == Some(&SC_TASK_PAYLOAD_WORKGROUP_EXT))
                    .then(|| ops.get(1).copied())
                    .flatten()
            })
            .expect("TaskPayloadWorkgroupEXT variable promoted from alloca");
        assert!(insts.iter().any(|(op, ops)| {
            *op == OP_EMIT_MESH_TASKS_EXT && ops.len() == 4 && ops[3] == payload_var_id
        }));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_TASK_EXT)));
    }
    // Case 2: DispatchMesh with no payload -> 3-operand OpEmitMeshTasksEXT.
    {
        let mut vals = Vec::new();
        let op_dm = mk_c_i32(&mut vals, u64::from(DXOP_DISPATCH_MESH));
        let c1 = mk_c_i32(&mut vals, 1);
        let blk = vec![
            IrInstruction::Call {
                res_id: None,
                ret_ty: 0,
                callee_id: 0,
                callee_name: "dx.op.dispatchMesh".to_owned(),
                args: vec![op_dm, c1, c1, c1],
            },
            IrInstruction::Ret { val: None },
        ];
        let mut module = ParsedDxilModule {
            stage: ShaderStage::Amplification,
            sm_major: 6,
            sm_minor: 5,
            workgroup_size: [16, 1, 1],
            gs_state: None,
            ms_state: None,
            as_state: None,
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            resources: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            prim_outputs: Vec::new(),
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 0,
                values: vals,
                blocks: vec![blk],
            }),
        };
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func).expect("lower TaskEXT no payload");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid TaskEXT no payload SPIR-V");
        let insts = decode_spv_insts(&words);
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_EMIT_MESH_TASKS_EXT && ops.len() == 3));
    }
}

#[test]
fn entry272_dot4_packed_dot2_half_and_pack_unpack_operand_trace() {
    let mut vals = Vec::new();
    let mut mk_c_i32 = |v: u64| {
        let id = vals.len();
        vals.push(LlvmValue {
            ty: 1,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 1,
                val: LlvmConstant::Int(v),
            },
        });
        id
    };
    let op_d2h = mk_c_i32(u64::from(DXOP_DOT2_ADD_HALF));
    let op_d4i = mk_c_i32(u64::from(DXOP_DOT4_ADD_I8_PACKED));
    let op_d4u = mk_c_i32(u64::from(DXOP_DOT4_ADD_U8_PACKED));
    let op_pack = mk_c_i32(u64::from(DXOP_PACK_4X8));
    let op_unpack = mk_c_i32(u64::from(DXOP_UNPACK_4X8));
    let c0 = mk_c_i32(0);
    let c1 = mk_c_i32(1);
    let c2 = mk_c_i32(2);
    let c_a = mk_c_i32(0x80_7F_02_FF);
    let c_b = mk_c_i32(0x01_02_03_04);
    let c_f = vals.len();
    vals.push(LlvmValue {
        ty: 2,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 2,
            val: LlvmConstant::FloatBits(1.5f32.to_bits()),
        },
    });
    let mut mk_inst = |ty: usize| {
        let id = vals.len();
        vals.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
        id
    };
    let r_d4i = mk_inst(1);
    let r_d4u = mk_inst(1);
    let r_d2h = mk_inst(2);
    let r_pk_t = mk_inst(1);
    let r_pk_u = mk_inst(1);
    let r_pk_s = mk_inst(1);
    let r_unp_u = mk_inst(4);
    let r_unp_s = mk_inst(4);
    let r_unp_s0 = mk_inst(1);
    let r_unp_vec = mk_inst(3);

    let types = vec![
        LlvmType::Void,                       // 0
        LlvmType::Integer(32),                // 1
        LlvmType::Float,                      // 2
        LlvmType::Vector { len: 4, elem: 1 }, // 3: <4 x i32>
        LlvmType::Struct {
            // 4: FourI32
            name: Some("dx.types.fouri32".to_owned()),
            fields: vec![1, 1, 1, 1],
            is_packed: false,
        },
    ];
    let mk_call =
        |res_id: Option<usize>, ret_ty: usize, name: &str, args: Vec<usize>| IrInstruction::Call {
            res_id,
            ret_ty,
            callee_id: 0,
            callee_name: name.to_owned(),
            args,
        };
    let blk = vec![
        mk_call(
            Some(r_d4i),
            1,
            "dx.op.dot4AddPacked.i32",
            vec![op_d4i, c0, c_a, c_b],
        ),
        mk_call(
            Some(r_d4u),
            1,
            "dx.op.dot4AddPacked.i32",
            vec![op_d4u, r_d4i, c_a, c_b],
        ),
        mk_call(
            Some(r_d2h),
            2,
            "dx.op.dot2AddHalf.f32",
            vec![op_d2h, c_f, c_f, c_f, c_f, c_f],
        ),
        mk_call(
            Some(r_pk_t),
            1,
            "dx.op.pack4x8.i32",
            vec![op_pack, c0, c_a, c1, c2, c0],
        ),
        mk_call(
            Some(r_pk_u),
            1,
            "dx.op.pack4x8.i32",
            vec![op_pack, c1, c_a, c1, c2, c0],
        ),
        mk_call(
            Some(r_pk_s),
            1,
            "dx.op.pack4x8.i32",
            vec![op_pack, c2, r_pk_t, r_pk_u, c2, c0],
        ),
        mk_call(
            Some(r_unp_u),
            4,
            "dx.op.unpack4x8.i32",
            vec![op_unpack, c0, r_pk_s],
        ),
        mk_call(
            Some(r_unp_s),
            4,
            "dx.op.unpack4x8.i32",
            vec![op_unpack, c1, r_pk_s],
        ),
        IrInstruction::ExtractVal {
            res_id: r_unp_s0,
            ty: 1,
            agg: r_unp_s,
            indices: vec![3],
        },
        mk_call(
            Some(r_unp_vec),
            3,
            "dx.op.unpack4x8.v4i32",
            vec![op_unpack, c0, r_unp_s0],
        ),
        IrInstruction::Ret { val: None },
    ];
    let mut module = ParsedDxilModule {
        stage: ShaderStage::Compute,
        sm_major: 6,
        sm_minor: 6,
        workgroup_size: [1, 1, 1],
        gs_state: None,
        ms_state: None,
        as_state: None,
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        resources: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        prim_outputs: Vec::new(),
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 0,
            values: vals,
            blocks: vec![blk],
        }),
    };
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower dp4a + dot2half + pack/unpack");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid dp4a/pack/unpack SPIR-V");
    let insts = decode_spv_insts(&words);

    // No extra vendor/dot-product extension needed for universal SPIR-V 1.5 compatibility.
    assert!(!insts.iter().any(|(op, _)| *op == 10)); // OpExtension absent

    // Build constant value table to verify exact byte extraction offsets (0, 8, 16, 24) and width (8).
    let const_u32: BTreeMap<u32, u32> = insts
        .iter()
        .filter(|(op, ops)| *op == 43 && ops.len() == 3)
        .map(|(_, ops)| (ops[1], ops[2]))
        .collect();
    let s_offsets: Vec<(u32, u32)> = insts
        .iter()
        .filter(|(op, _)| *op == OP_BIT_FIELD_S_EXTRACT)
        .map(|(_, ops)| (const_u32[&ops[3]], const_u32[&ops[4]]))
        .collect();
    let u_offsets: Vec<(u32, u32)> = insts
        .iter()
        .filter(|(op, _)| *op == OP_BIT_FIELD_U_EXTRACT)
        .map(|(_, ops)| (const_u32[&ops[3]], const_u32[&ops[4]]))
        .collect();
    // 8 from Dot4AddI8Packed + 4 from Unpack4x8(S8) = 12 signed extracts
    assert_eq!(s_offsets.len(), 12);
    // 8 from Dot4AddU8Packed + 4 from Unpack4x8(U8 struct) + 4 from Unpack4x8(U8 vec) = 16 unsigned extracts
    assert_eq!(u_offsets.len(), 16);
    for &(off, cnt) in s_offsets.iter().chain(u_offsets.iter()) {
        assert!(matches!(off, 0 | 8 | 16 | 24));
        assert_eq!(cnt, 8);
    }
    // 4 IMul + 4 IAdd per dp4a = 8 IMul, 8 IAdd; Dot2AddHalf = 2 FMul + 2 FAdd.
    assert_eq!(insts.iter().filter(|(op, _)| *op == OP_I_MUL).count(), 8);
    assert_eq!(insts.iter().filter(|(op, _)| *op == OP_I_ADD).count(), 8);
    assert_eq!(insts.iter().filter(|(op, _)| *op == OP_F_MUL).count(), 2);
    assert_eq!(insts.iter().filter(|(op, _)| *op == OP_F_ADD).count(), 2);
    // Pack4x8 UClamp / SClamp both lower via GLSL.std.450 SClamp (signed input range checks).
    let ext_ops: Vec<u32> = insts
        .iter()
        .filter_map(|(op, ops)| (*op == OP_EXT_INST).then(|| ops.get(3).copied()).flatten())
        .collect();
    assert_eq!(ext_ops.iter().filter(|&&e| e == 44).count(), 0);
    assert_eq!(ext_ops.iter().filter(|&&e| e == GLSL_S_CLAMP).count(), 8);
    assert!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_SHIFT_LEFT_LOGICAL)
            .count()
            >= 9
    );
    assert!(insts.iter().filter(|(op, _)| *op == OP_BITWISE_OR).count() >= 9);
    let _ = (r_d4u, r_d2h, r_unp_u, r_unp_vec);
}

#[test]
fn entry272_wave_match_and_multi_prefix_wave32_and_wave64_trace() {
    for wg_x in [32u32, 64u32] {
        let mut vals = Vec::new();
        let mut mk_c_i32 = |v: u64| {
            let id = vals.len();
            vals.push(LlvmValue {
                ty: 1,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 1,
                    val: LlvmConstant::Int(v),
                },
            });
            id
        };
        let op_wm = mk_c_i32(u64::from(DXOP_WAVE_MATCH));
        let op_mp = mk_c_i32(u64::from(DXOP_WAVE_MULTI_PREFIX_OP));
        let op_mbc = mk_c_i32(u64::from(DXOP_WAVE_MULTI_PREFIX_BIT_COUNT));
        let c0 = mk_c_i32(0);
        let c1 = mk_c_i32(1);
        let c2 = mk_c_i32(2);
        let c3 = mk_c_i32(3);
        let c4 = mk_c_i32(4);
        let c_mask0 = mk_c_i32(0x5555_5555);
        let c_mask1 = mk_c_i32(0xAAAA_AAAA);
        let c_true = vals.len();
        vals.push(LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::Int(1),
            },
        });
        let c_f = vals.len();
        vals.push(LlvmValue {
            ty: 2,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 2,
                val: LlvmConstant::FloatBits(2.0f32.to_bits()),
            },
        });
        let mut mk_inst = |ty: usize| {
            let id = vals.len();
            vals.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Inst { ty },
            });
            id
        };
        let r_wm = mk_inst(4);
        let r_wm_x = mk_inst(1);
        let r_mbc = mk_inst(1);
        let r_sum_i = mk_inst(1);
        let r_and_i = mk_inst(1);
        let r_or_i = mk_inst(1);
        let r_xor_i = mk_inst(1);
        let r_prod_i = mk_inst(1);
        let r_sum_f = mk_inst(2);
        let r_prod_f = mk_inst(2);

        let types = vec![
            LlvmType::Void,                       // 0
            LlvmType::Integer(32),                // 1
            LlvmType::Float,                      // 2
            LlvmType::Integer(1),                 // 3
            LlvmType::Vector { len: 4, elem: 1 }, // 4: <4 x i32>
        ];
        let mk_call = |res_id: Option<usize>, ret_ty: usize, name: &str, args: Vec<usize>| {
            IrInstruction::Call {
                res_id,
                ret_ty,
                callee_id: 0,
                callee_name: name.to_owned(),
                args,
            }
        };
        let blk = vec![
            mk_call(Some(r_wm), 4, "dx.op.waveMatch.i32", vec![op_wm, c1]),
            IrInstruction::ExtractVal {
                res_id: r_wm_x,
                ty: 1,
                agg: r_wm,
                indices: vec![0],
            },
            mk_call(
                Some(r_mbc),
                1,
                "dx.op.waveMultiPrefixBitCount.i32",
                vec![op_mbc, c_true, r_wm_x, c_mask1, c0, c0],
            ),
            mk_call(
                Some(r_sum_i),
                1,
                "dx.op.waveMultiPrefixOp.i32",
                vec![op_mp, r_mbc, c_mask0, c_mask1, c0, c0, c0],
            ),
            mk_call(
                Some(r_and_i),
                1,
                "dx.op.waveMultiPrefixOp.i32",
                vec![op_mp, r_sum_i, c_mask0, c_mask1, c0, c0, c1],
            ),
            mk_call(
                Some(r_or_i),
                1,
                "dx.op.waveMultiPrefixOp.i32",
                vec![op_mp, r_and_i, c_mask0, c_mask1, c0, c0, c2],
            ),
            mk_call(
                Some(r_xor_i),
                1,
                "dx.op.waveMultiPrefixOp.i32",
                vec![op_mp, r_or_i, c_mask0, c_mask1, c0, c0, c3],
            ),
            mk_call(
                Some(r_prod_i),
                1,
                "dx.op.waveMultiPrefixOp.i32",
                vec![op_mp, r_xor_i, c_mask0, c_mask1, c0, c0, c4],
            ),
            mk_call(
                Some(r_sum_f),
                2,
                "dx.op.waveMultiPrefixOp.f32",
                vec![op_mp, c_f, c_mask0, c_mask1, c0, c0, c0],
            ),
            mk_call(
                Some(r_prod_f),
                2,
                "dx.op.waveMultiPrefixOp.f32",
                vec![op_mp, r_sum_f, c_mask0, c_mask1, c0, c0, c4],
            ),
            IrInstruction::Ret { val: None },
        ];
        let mut module = ParsedDxilModule {
            stage: ShaderStage::Compute,
            sm_major: 6,
            sm_minor: 5,
            workgroup_size: [wg_x, 1, 1],
            gs_state: None,
            ms_state: None,
            as_state: None,
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            resources: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            prim_outputs: Vec::new(),
            entry_function: Some(ParsedFunction {
                fn_val_id: 0,
                name: "main".to_owned(),
                fn_ty: 0,
                values: vals,
                blocks: vec![blk],
            }),
        };
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower waveMatch + multiPrefix");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid waveMatch/multiPrefix SPIR-V");
        let insts = decode_spv_insts(&words);

        assert!(insts.iter().any(|(op, ops)| {
            *op == OP_DECORATE
                && ops.get(1) == Some(&DEC_BUILTIN)
                && ops.get(2) == Some(&BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID)
        }));
        // WaveMatch (1 loop) + 7 WaveMultiPrefixOp calls (2 word loops each = 14 loops) = 15 loops.
        assert_eq!(
            insts.iter().filter(|(op, _)| *op == OP_LOOP_MERGE).count(),
            15
        );
        assert!(insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST));
        assert!(insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT));
        assert!(insts.iter().any(|(op, ops)| {
            *op == OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
                && ops.get(3) == Some(&GROUP_OP_EXCLUSIVE_SCAN)
        }));
        assert_eq!(
            insts
                .iter()
                .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_SHUFFLE)
                .count(),
            14
        );
        assert_eq!(
            insts
                .iter()
                .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_ANY)
                .count(),
            14
        );
        assert_eq!(
            insts
                .iter()
                .filter(|(op, ops)| *op == OP_EXT_INST && ops.get(3) == Some(&GLSL_FIND_I_LSB))
                .count(),
            14
        );
        assert!(insts.iter().any(|(op, _)| *op == OP_I_ADD));
        assert!(insts.iter().any(|(op, _)| *op == OP_I_MUL));
        assert!(insts.iter().any(|(op, _)| *op == OP_F_ADD));
        assert!(insts.iter().any(|(op, _)| *op == OP_F_MUL));
        assert!(insts.iter().any(|(op, _)| *op == OP_BITWISE_AND));
        assert!(insts.iter().any(|(op, _)| *op == OP_BITWISE_OR));
        assert!(insts.iter().any(|(op, _)| *op == OP_BITWISE_XOR));
        let _ = (r_prod_i, r_prod_f);
    }
}
}
