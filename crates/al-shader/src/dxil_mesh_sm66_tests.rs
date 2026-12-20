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
            hs_state: None,
            ds_state: None,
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
                    interp_mode: 0,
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
                    interp_mode: 0,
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
                    interp_mode: 0,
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
                    interp_mode: 0,
                    cols: 1,
                },
            ],
            patch_constant_function: None,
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
            hs_state: None,
            ds_state: None,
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
            patch_constant_function: None,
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
            hs_state: None,
            ds_state: None,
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
            patch_constant_function: None,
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
        hs_state: None,
        ds_state: None,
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
        patch_constant_function: None,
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
            hs_state: None,
            ds_state: None,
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
            patch_constant_function: None,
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

#[test]
fn dxil_hs_6_0_and_ds_6_0_triangle_and_quad_lower_to_valid_tessellation_spirv() {
        use crate::tessellation::{validate_tessellation_spirv, SpirvTessExecutionMode};

        let make_types = || {
            vec![
                LlvmType::Void,       // 0
                LlvmType::Integer(32), // 1
                LlvmType::Float,      // 2
                LlvmType::Function {
                    is_vararg: false,
                    ret: 0,
                    params: vec![],
                }, // 3
                LlvmType::Struct {
                    name: Some("dx.types.Handle".into()),
                    is_packed: false,
                    fields: vec![],
                }, // 4
            ]
        };
        let c_u32 = |v: u32| LlvmValue {
            ty: 1,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 1,
                val: LlvmConstant::Int(v as u64),
            },
        };
        let c_f32 = |v: f32| LlvmValue {
            ty: 2,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 2,
                val: LlvmConstant::FloatBits(v.to_bits()),
            },
        };
        let fn_decl = |name: &str| LlvmValue {
            ty: 3,
            name: Some(name.into()),
            kind: LlvmValueKind::FunctionDecl {
                fn_ty: 3,
                is_proto: true,
            },
        };
        let has_op = |words: &[u32], target: u16| {
            let mut i = 5usize;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = (words[i] & 0xFFFF) as u16;
                if wc == 0 || i + wc > words.len() {
                    break;
                }
                if op == target {
                    return true;
                }
                i += wc;
            }
            false
        };

        for (domain, cp_count, expected_dom_mode) in [
            (2u32, 3u32, SpirvTessExecutionMode::Triangles),
            (3u32, 4u32, SpirvTessExecutionMode::Quads),
        ] {
            // Hull shader (hs_6_0) with patch_constant_function emitting TessLevelOuter/Inner
            let mut hs_vals = vec![
                c_u32(0),                            // 0
                c_u32(1),                            // 1
                c_u32(2),                            // 2
                c_u32(3),                            // 3
                c_f32(4.0),                          // 4: outer factor
                c_f32(2.0),                          // 5: inner factor
                c_u32(DXOP_OUTPUT_CONTROL_POINT_ID), // 6
                c_u32(DXOP_LOAD_INPUT),              // 7
                c_u32(DXOP_STORE_OUTPUT),            // 8
                c_u32(DXOP_STORE_PATCH_CONSTANT),    // 9
                fn_decl("dx.op.outputControlPointID"),     // 10
                fn_decl("dx.op.loadInput.f32"),            // 11
                fn_decl("dx.op.storeOutput.f32"),          // 12
                fn_decl("dx.op.storePatchConstant.f32"),   // 13
            ];
            let entry_base = hs_vals.len();
            let id_cp = entry_base;
            let id_px = entry_base + 1;
            hs_vals.push(LlvmValue {
                ty: 1,
                name: None,
                kind: LlvmValueKind::Inst { ty: 1 },
            });
            hs_vals.push(LlvmValue {
                ty: 2,
                name: None,
                kind: LlvmValueKind::Inst { ty: 2 },
            });
            let hs_entry = ParsedFunction {
                fn_val_id: 100,
                name: "hs_main".into(),
                fn_ty: 3,
                values: hs_vals.clone(),
                blocks: vec![vec![
                    IrInstruction::Call {
                        res_id: Some(id_cp),
                        ret_ty: 1,
                        callee_id: 10,
                        callee_name: "dx.op.outputControlPointID".into(),
                        args: vec![6],
                    },
                    IrInstruction::Call {
                        res_id: Some(id_px),
                        ret_ty: 2,
                        callee_id: 11,
                        callee_name: "dx.op.loadInput.f32".into(),
                        args: vec![7, 0, 0, 0, id_cp],
                    },
                    IrInstruction::Call {
                        res_id: None,
                        ret_ty: 0,
                        callee_id: 12,
                        callee_name: "dx.op.storeOutput.f32".into(),
                        args: vec![8, 0, 0, 0, id_px],
                    },
                    IrInstruction::Ret { val: None },
                ]],
            };
            let pcf = ParsedFunction {
                fn_val_id: 101,
                name: "patch_const".into(),
                fn_ty: 3,
                values: hs_vals,
                blocks: vec![vec![
                    IrInstruction::Call {
                        res_id: None,
                        ret_ty: 0,
                        callee_id: 13,
                        callee_name: "dx.op.storePatchConstant.f32".into(),
                        args: vec![9, 0, 0, 0, 4], // outer[0] = 4.0
                    },
                    IrInstruction::Call {
                        res_id: None,
                        ret_ty: 0,
                        callee_id: 13,
                        callee_name: "dx.op.storePatchConstant.f32".into(),
                        args: vec![9, 1, 0, 0, 5], // inner[0] = 2.0
                    },
                    IrInstruction::Ret { val: None },
                ]],
            };
            let hs_mod = ParsedDxilModule {
                stage: ShaderStage::Hull,
                sm_major: 6,
                sm_minor: 0,
                workgroup_size: [1, 1, 1],
                gs_state: None,
                hs_state: Some(DxilHsState {
                    patch_const_fn_val_id: Some(101),
                    input_cp_count: cp_count,
                    output_cp_count: cp_count,
                    domain,
                    partitioning: 1,
                    output_primitive: 3,
                    max_tess_factor: 64.0,
                }),
                ds_state: None,
                ms_state: None,
                as_state: None,
                types: make_types(),
                module_values: Vec::new(),
                metadata: Vec::new(),
                named_metadata: BTreeMap::new(),
                inputs: vec![DxilSigElem {
                    sig_id: 0,
                    semantic_name: "SV_Position".into(),
                    semantic_index: 0,
                    sys_val_kind: 1,
                    comp_type: 3,
                    rows: 1,
                    cols: 4,
                    start_row: 0,
                    start_col: 0,
                    interp_mode: 0,
                }],
                outputs: vec![DxilSigElem {
                    sig_id: 0,
                    semantic_name: "SV_Position".into(),
                    semantic_index: 0,
                    sys_val_kind: 1,
                    comp_type: 3,
                    rows: 1,
                    cols: 4,
                    start_row: 0,
                    start_col: 0,
                    interp_mode: 0,
                }],
                prim_outputs: vec![
                    DxilSigElem {
                        sig_id: 0,
                        semantic_name: "SV_TessFactor".into(),
                        semantic_index: 0,
                        sys_val_kind: 13,
                        comp_type: 3,
                        rows: 1,
                        cols: 1,
                        start_row: 0,
                        start_col: 0,
                    interp_mode: 0,
                    },
                    DxilSigElem {
                        sig_id: 1,
                        semantic_name: "SV_InsideTessFactor".into(),
                        semantic_index: 0,
                        sys_val_kind: 14,
                        comp_type: 3,
                        rows: 1,
                        cols: 1,
                        start_row: 1,
                        start_col: 0,
                    interp_mode: 0,
                    },
                ],
                resources: Vec::new(),
                patch_constant_function: Some(pcf),
                entry_function: Some(hs_entry),
            };
            let mut hs_ctx = DxilSpirvCtx::new(&hs_mod);
            hs_ctx
                .lower_function(hs_mod.entry_function.as_ref().unwrap())
                .expect("lower hs_6_0");
            let hs_spv = hs_ctx.spv.finish();
            let hs_rep =
                validate_tessellation_spirv(&hs_spv).expect("validate dxil hs_6_0 SPIR-V");
            assert_eq!(hs_rep.output_vertices, Some(cp_count));
            assert!(
                has_op(&hs_spv, OP_CONTROL_BARRIER),
                "expected OpControlBarrier before HS patch constant function"
            );

            // Domain shader (ds_6_0) interpolating control points via TessCoord.
            let mut ds_vals = vec![
                c_u32(0),                               // 0
                c_u32(1),                               // 1
                c_u32(DXOP_DOMAIN_LOCATION),            // 2
                c_u32(DXOP_LOAD_OUTPUT_CONTROL_POINT),  // 3
                c_u32(DXOP_LOAD_PATCH_CONSTANT),        // 4
                c_u32(DXOP_STORE_OUTPUT),               // 5
                fn_decl("dx.op.domainLocation.f32"),         // 6
                fn_decl("dx.op.loadOutputControlPoint.f32"), // 7
                fn_decl("dx.op.loadPatchConstant.f32"),      // 8
                fn_decl("dx.op.storeOutput.f32"),            // 9
            ];
            let base = ds_vals.len();
            for _ in 0..5 {
                ds_vals.push(LlvmValue {
                    ty: 2,
                    name: None,
                    kind: LlvmValueKind::Inst { ty: 2 },
                });
            }
            let (id_u, id_v, id_p0, id_p1, id_mul) = (base, base + 1, base + 2, base + 3, base + 4);
            let ds_entry = ParsedFunction {
                fn_val_id: 200,
                name: "ds_main".into(),
                fn_ty: 3,
                values: ds_vals,
                blocks: vec![vec![
                    IrInstruction::Call {
                        res_id: Some(id_u),
                        ret_ty: 2,
                        callee_id: 6,
                        callee_name: "dx.op.domainLocation.f32".into(),
                        args: vec![2, 0],
                    },
                    IrInstruction::Call {
                        res_id: Some(id_v),
                        ret_ty: 2,
                        callee_id: 6,
                        callee_name: "dx.op.domainLocation.f32".into(),
                        args: vec![2, 1],
                    },
                    IrInstruction::Call {
                        res_id: Some(id_p0),
                        ret_ty: 2,
                        callee_id: 7,
                        callee_name: "dx.op.loadOutputControlPoint.f32".into(),
                        args: vec![3, 0, 0, 0, 0],
                    },
                    IrInstruction::Call {
                        res_id: Some(id_p1),
                        ret_ty: 2,
                        callee_id: 7,
                        callee_name: "dx.op.loadOutputControlPoint.f32".into(),
                        args: vec![3, 0, 0, 0, 1],
                    },
                    IrInstruction::BinOp {
                        res_id: id_mul,
                        ty: 2,
                        op: 2, // fmul
                        lhs: id_p0,
                        rhs: id_u,
                    },
                    IrInstruction::Call {
                        res_id: None,
                        ret_ty: 0,
                        callee_id: 9,
                        callee_name: "dx.op.storeOutput.f32".into(),
                        args: vec![5, 0, 0, 0, id_mul],
                    },
                    IrInstruction::Call {
                        res_id: None,
                        ret_ty: 0,
                        callee_id: 9,
                        callee_name: "dx.op.storeOutput.f32".into(),
                        args: vec![5, 0, 0, 1, id_p1],
                    },
                    IrInstruction::Call {
                        res_id: None,
                        ret_ty: 0,
                        callee_id: 9,
                        callee_name: "dx.op.storeOutput.f32".into(),
                        args: vec![5, 0, 0, 2, id_v],
                    },
                    IrInstruction::Ret { val: None },
                ]],
            };
            let ds_mod = ParsedDxilModule {
                stage: ShaderStage::Domain,
                sm_major: 6,
                sm_minor: 0,
                workgroup_size: [1, 1, 1],
                gs_state: None,
                hs_state: None,
                ds_state: Some(DxilDsState {
                    domain,
                    input_cp_count: cp_count,
                }),
                ms_state: None,
                as_state: None,
                types: make_types(),
                module_values: Vec::new(),
                metadata: Vec::new(),
                named_metadata: BTreeMap::new(),
                inputs: vec![DxilSigElem {
                    sig_id: 0,
                    semantic_name: "SV_Position".into(),
                    semantic_index: 0,
                    sys_val_kind: 1,
                    comp_type: 3,
                    rows: 1,
                    cols: 4,
                    start_row: 0,
                    start_col: 0,
                    interp_mode: 0,
                }],
                outputs: vec![DxilSigElem {
                    sig_id: 0,
                    semantic_name: "SV_Position".into(),
                    semantic_index: 0,
                    sys_val_kind: 1,
                    comp_type: 3,
                    rows: 1,
                    cols: 4,
                    start_row: 0,
                    start_col: 0,
                    interp_mode: 0,
                }],
                prim_outputs: vec![DxilSigElem {
                    sig_id: 0,
                    semantic_name: "SV_TessFactor".into(),
                    semantic_index: 0,
                    sys_val_kind: 13,
                    comp_type: 3,
                    rows: 1,
                    cols: 1,
                    start_row: 0,
                    start_col: 0,
                    interp_mode: 0,
                }],
                resources: Vec::new(),
                patch_constant_function: None,
                entry_function: Some(ds_entry),
            };
            let mut ds_ctx = DxilSpirvCtx::new(&ds_mod);
            ds_ctx
                .lower_function(ds_mod.entry_function.as_ref().unwrap())
                .expect("lower ds_6_0");
            let ds_spv = ds_ctx.spv.finish();
            let ds_rep =
                validate_tessellation_spirv(&ds_spv).expect("validate dxil ds_6_0 SPIR-V");
            assert!(ds_rep.execution_modes.contains(&expected_dom_mode));
        }
    }

    #[test]
    fn entry309_dp4a_dot2_half_pack4x8_unpack4x8_i16_and_signed_const_edge_cases() {
        let mut vals = Vec::new();
        let mut mk_c = |ty: usize, v: u64| {
            let id = vals.len();
            vals.push(LlvmValue {
                ty,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty,
                    val: LlvmConstant::Int(v),
                },
            });
            id
        };
        let mk_half = |vals: &mut Vec<LlvmValue>, bits: u16| {
            let id = vals.len();
            vals.push(LlvmValue {
                ty: 5,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 5,
                    val: LlvmConstant::HalfBits(bits),
                },
            });
            id
        };
        let op_d2h = mk_c(1, u64::from(DXOP_DOT2_ADD_HALF));
        let op_d4i = mk_c(1, u64::from(DXOP_DOT4_ADD_I8_PACKED));
        let op_d4u = mk_c(1, u64::from(DXOP_DOT4_ADD_U8_PACKED));
        let op_pack = mk_c(1, u64::from(DXOP_PACK_4X8));
        let op_unpack = mk_c(1, u64::from(DXOP_UNPACK_4X8));
        let mode_trunc = mk_c(7, 0);
        let mode_uclamp = mk_c(7, 1);
        let mode_sclamp = mk_c(7, 2);
        let c_acc = mk_c(1, 0xFFFF_FFF6); // -10i32
        let c_pa = mk_c(1, 0x80_FF_7F_01);
        let c_pb = mk_c(1, 0x01_FE_02_80);
        // Signed i16 constants: -16 (0xFFF0), 300 (0x012C), -200 (0xFF38), 127 (0x007F)
        let h_neg16 = mk_c(6, 0xFFF0);
        let h_300 = mk_c(6, 0x012C);
        let h_neg200 = mk_c(6, 0xFF38);
        let h_127 = mk_c(6, 0x007F);
        let c_facc = vals.len();
        vals.push(LlvmValue {
            ty: 2,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 2,
                val: LlvmConstant::FloatBits(0.25f32.to_bits()),
            },
        });
        let c_h1 = mk_half(&mut vals, 0x3E00); // 1.5h
        let c_h2 = mk_half(&mut vals, 0xC000); // -2.0h
        let c_h3 = mk_half(&mut vals, 0x3C00); // 1.0h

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
        let r_unp_s16 = mk_inst(8);
        let r_unp_u16_v = mk_inst(9);
        let r_unp_s32 = mk_inst(4);
        let r_unp_u32_v = mk_inst(3);

        let types = vec![
            LlvmType::Void,                       // 0
            LlvmType::Integer(32),                // 1
            LlvmType::Float,                      // 2
            LlvmType::Vector { len: 4, elem: 1 }, // 3: <4 x i32>
            LlvmType::Struct {
                // 4: dx.types.fouri32
                name: Some("dx.types.fouri32".to_owned()),
                fields: vec![1, 1, 1, 1],
                is_packed: false,
            },
            LlvmType::Half,                       // 5
            LlvmType::Integer(16),                // 6
            LlvmType::Integer(8),                 // 7
            LlvmType::Struct {
                // 8: dx.types.fouri16
                name: Some("dx.types.fouri16".to_owned()),
                fields: vec![6, 6, 6, 6],
                is_packed: false,
            },
            LlvmType::Vector { len: 4, elem: 6 }, // 9: <4 x i16>
        ];
        let mk_call =
            |res_id: Option<usize>, ret_ty: usize, name: &str, args: Vec<usize>| {
                IrInstruction::Call {
                    res_id,
                    ret_ty,
                    callee_id: 0,
                    callee_name: name.to_owned(),
                    args,
                }
            };
        let blk = vec![
            mk_call(
                Some(r_d4i),
                1,
                "dx.op.dot4AddPacked.i32",
                vec![op_d4i, c_acc, c_pa, c_pb],
            ),
            mk_call(
                Some(r_d4u),
                1,
                "dx.op.dot4AddPacked.i32",
                vec![op_d4u, r_d4i, c_pa, c_pb],
            ),
            mk_call(
                Some(r_d2h),
                2,
                "dx.op.dot2AddHalf.f32",
                vec![op_d2h, c_facc, c_h1, c_h2, c_h3, c_h1],
            ),
            mk_call(
                Some(r_pk_t),
                1,
                "dx.op.pack4x8.i16",
                vec![op_pack, mode_trunc, h_neg16, h_300, h_neg200, h_127],
            ),
            mk_call(
                Some(r_pk_u),
                1,
                "dx.op.pack4x8.i16",
                vec![op_pack, mode_uclamp, h_neg16, h_300, h_neg200, h_127],
            ),
            mk_call(
                Some(r_pk_s),
                1,
                "dx.op.pack4x8.i16",
                vec![op_pack, mode_sclamp, h_neg16, h_300, h_neg200, h_127],
            ),
            mk_call(
                Some(r_unp_s16),
                8,
                "dx.op.unpack4x8.i16",
                vec![op_unpack, mode_uclamp, r_pk_s],
            ),
            mk_call(
                Some(r_unp_u16_v),
                9,
                "dx.op.unpack4x8.v4i16",
                vec![op_unpack, mode_trunc, r_pk_u],
            ),
            mk_call(
                Some(r_unp_s32),
                4,
                "dx.op.unpack4x8.i32",
                vec![op_unpack, mode_uclamp, r_pk_t],
            ),
            mk_call(
                Some(r_unp_u32_v),
                3,
                "dx.op.unpack4x8.v4i32",
                vec![op_unpack, mode_trunc, r_pk_t],
            ),
            IrInstruction::Ret { val: None },
        ];
        let mut module = ParsedDxilModule {
            stage: ShaderStage::Compute,
            sm_major: 6,
            sm_minor: 6,
            workgroup_size: [1, 1, 1],
            gs_state: None,
            hs_state: None,
            ds_state: None,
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
            patch_constant_function: None,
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
            .expect("lower dp4a + dot2half f16 + i16 pack/unpack");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SM 6.6 dp4a/pack/unpack i16 SPIR-V");
        let insts = decode_spv_insts(&words);

        // Must remain 100% portable core SPIR-V with zero dot-product extensions.
        assert!(!insts.iter().any(|(op, _)| *op == 10));
        // Signed i16 constants (-16 = 0xFFFF_FFF0, -200 = 0xFFFF_FF38) must be sign-extended
        // before UClamp/SClamp so they clamp to 0 / -16 / -128 instead of +255 / +127.
        let const_u32: Vec<u32> = insts
            .iter()
            .filter(|(op, ops)| *op == 43 && ops.len() == 3)
            .map(|(_, ops)| ops[2])
            .collect();
        assert!(
            const_u32.contains(&0xFFFF_FFF0),
            "expected sign-extended -16i32 constant for i16 pack4x8 clamping"
        );
        assert!(
            const_u32.contains(&0xFFFF_FF38),
            "expected sign-extended -200i32 constant for i16 pack4x8 clamping"
        );
        // Unpack4x8 returning fouri16 / <4 x i16> must emit OpSConvert (114) and OpUConvert (113).
        assert_eq!(insts.iter().filter(|(op, _)| *op == 114).count(), 4);
        assert_eq!(insts.iter().filter(|(op, _)| *op == 113).count(), 4);
        // Dot2AddHalf with HalfBits constants must emit OpFConvert (115) for each half operand.
        assert_eq!(insts.iter().filter(|(op, _)| *op == 115).count(), 4);
        let _ = (r_d4u, r_d2h, r_unp_s16, r_unp_u16_v, r_unp_s32, r_unp_u32_v);
    }

    #[test]
    fn entry333_mesh_cull_primitive_requires_and_emits_per_primitive_ext() {
        let types = vec![
            LlvmType::Void,        // 0
            LlvmType::Float,       // 1
            LlvmType::Integer(32), // 2
            LlvmType::Integer(1),  // 3
            LlvmType::Function {
                is_vararg: false,
                ret: 0,
                params: vec![],
            }, // 4
        ];
        let mk_i = |ty: usize, v: u64| LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Constant {
                ty,
                val: LlvmConstant::Int(v),
            },
        };
        let vals = vec![
            mk_i(2, u64::from(DXOP_SET_MESH_OUTPUT_COUNTS)), // 0
            mk_i(2, u64::from(DXOP_STORE_VERTEX_OUTPUT)),    // 1
            mk_i(2, u64::from(DXOP_STORE_PRIMITIVE_OUTPUT)), // 2
            mk_i(2, u64::from(DXOP_EMIT_INDICES)),           // 3
            mk_i(2, 3),                                      // 4: 3 verts
            mk_i(2, 1),                                      // 5: 1 prim
            mk_i(2, 0),                                      // 6: 0
            mk_i(2, 2),                                      // 7: 2
            mk_i(3, 1),                                      // 8: true (cull)
            LlvmValue {
                ty: 1,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 1,
                    val: LlvmConstant::FloatBits(1.0f32.to_bits()),
                },
            }, // 9: 1.0f32
        ];
        let entry = ParsedFunction {
            fn_val_id: 0,
            fn_ty: 4,
            name: "main".to_owned(),
            values: vals,
            blocks: vec![vec![
                IrInstruction::Call {
                    res_id: None,
                    ret_ty: 0,
                    callee_id: 0,
                    callee_name: "dx.op.setMeshOutputCounts".to_owned(),
                    args: vec![0, 4, 5],
                },
                IrInstruction::Call {
                    res_id: None,
                    ret_ty: 0,
                    callee_id: 0,
                    callee_name: "dx.op.storeVertexOutput.f32".to_owned(),
                    args: vec![1, 6, 6, 6, 9, 6],
                },
                IrInstruction::Call {
                    res_id: None,
                    ret_ty: 0,
                    callee_id: 0,
                    callee_name: "dx.op.storePrimitiveOutput.i1".to_owned(),
                    args: vec![2, 6, 6, 6, 8, 6],
                },
                IrInstruction::Call {
                    res_id: None,
                    ret_ty: 0,
                    callee_id: 0,
                    callee_name: "dx.op.emitIndices".to_owned(),
                    args: vec![3, 6, 6, 5, 7],
                },
                IrInstruction::Ret { val: None },
            ]],
        };
        let ms_mod = ParsedDxilModule {
            stage: ShaderStage::Mesh,
            sm_major: 6,
            sm_minor: 5,
            workgroup_size: [32, 1, 1],
            gs_state: None,
            hs_state: None,
            ds_state: None,
            ms_state: Some(DxilMsState {
                max_vertex_count: 3,
                max_primitive_count: 1,
                output_topology: 2, // triangle
                payload_size_bytes: 0,
            }),
            as_state: None,
            types,
            module_values: Vec::new(),
            metadata: Vec::new(),
            named_metadata: BTreeMap::new(),
            inputs: Vec::new(),
            outputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_Position".to_owned(),
                semantic_index: 0,
                sys_val_kind: 1,
                comp_type: 3,
                rows: 1,
                cols: 4,
                start_row: 0,
                start_col: 0,
                    interp_mode: 0,
            }],
            prim_outputs: vec![DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_CullPrimitive".to_owned(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 1,
                rows: 1,
                cols: 1,
                start_row: 0,
                start_col: 0,
                    interp_mode: 0,
            }],
            resources: Vec::new(),
            patch_constant_function: None,
            entry_function: Some(entry),
        };
        let mut ctx = DxilSpirvCtx::new(&ms_mod);
        ctx.lower_function(ms_mod.entry_function.as_ref().unwrap())
            .expect("lower ms_6_5 with SV_CullPrimitive");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid ms_6_5 SPIR-V with CullPrimitiveEXT");
        let insts = decode_spv_insts(&words);
        let cull_var_id = insts
            .iter()
            .find_map(|(op, ops)| {
                (*op == OP_DECORATE
                    && ops.get(1) == Some(&DEC_BUILTIN)
                    && ops.get(2) == Some(&BUILTIN_CULL_PRIMITIVE_EXT))
                .then_some(ops[0])
            })
            .expect("expected CullPrimitiveEXT decoration");
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_DECORATE
                    && ops.first() == Some(&cull_var_id)
                    && ops.get(1) == Some(&DEC_PER_PRIMITIVE_EXT)
            }),
            "CullPrimitiveEXT variable must also be decorated with PerPrimitiveEXT"
        );

        // Removing PerPrimitiveEXT from CullPrimitiveEXT must be rejected by validate_spirv.
        let mut stripped = words[..5].to_vec();
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xFFFF) as u16;
            let is_cull_per_prim = op == OP_DECORATE
                && wc >= 3
                && words[i + 1] == cull_var_id
                && words[i + 2] == DEC_PER_PRIMITIVE_EXT;
            if !is_cull_per_prim {
                stripped.extend_from_slice(&words[i..i + wc]);
            }
            i += wc;
        }
        assert!(
            validate_spirv(&stripped).is_err(),
            "validate_spirv must reject CullPrimitiveEXT without PerPrimitiveEXT"
        );
    }

    #[test]
    fn entry414_binary_dxil_ms_6_5_container_collision_free_and_opt() {
        let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
        // Types:
        // 0: void, 1: f32, 2: i32, 3: i1
        // 4: Payload { i32, f32 }, 5: Payload* (addr_space 0)
        // 6: ()->void, 7: ()->Payload*
        // 8: (i32, i32, i32)->void (setMeshOutputCounts)
        // 9: (i32, i32, i32, i32, f32, i32)->void (store*Output.f32)
        // 10: (i32, i32, i32, i32, i1, i32)->void (storePrimitiveOutput.i1)
        // 11: (i32, i32, i32, i32, i32, i32)->void (storePrimitiveOutput.i32)
        // 12: (i32, i32, i32, i32, i32)->void (emitIndices)
        // 13: i32* (addr_space 3, groupshared)
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.end_subblock(2, bi);

        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[14]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 1]); // 4
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2]); // 7: (i32)->Payload*
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2]); // 8
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 1, 2]); // 9
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 3, 2]); // 10
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 2, 2]); // 11
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 2]); // 12
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 3]); // 13: i32 addrspace(3)*
        w.end_subblock(4, tb);

        // Global 0: groupshared i32 (addr_space 3)
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[13, 0, 0]);
        // Functions (values 1..=7):
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 1: main
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2: getMeshPayload
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3: setMeshOutputCounts
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 4: storeVertexOutput.f32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 5: storePrimitiveOutput.f32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 6: storePrimitiveOutput.i1
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 7: storePrimitiveOutput.i32
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 8: emitIndices

        // Global constants (values 9..=16):
        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 9: 0
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 10: 1
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 11: 2
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 12: 3
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 13: 5
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 14: 6
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 15: 8
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 16: 9 (SemanticKind/Tag)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 17: 10
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 18: 32
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(29)]); // 19: 29 (CullPrimitive)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 20: 7 (PrimitiveID)
        w.end_subblock(4, mcb);

        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [
            (1u64, "main"),
            (2, "dx.op.getMeshPayload.struct.Payload"),
            (3, "dx.op.setMeshOutputCounts"),
            (4, "dx.op.storeVertexOutput.f32"),
            (5, "dx.op.storePrimitiveOutput.f32"),
            (6, "dx.op.storePrimitiveOutput.i1"),
            (7, "dx.op.storePrimitiveOutput.i32"),
            (8, "dx.op.emitIndices"),
        ] {
            let mut ops = vec![vid];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);

        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        // 0: "ms", 1: i32 6, 2: i32 5, 3: ("ms", 6, 5)
        write_str_rec(&mut w, 4, METADATA_STRING, "ms"); // 0
        w.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // 1: i32 6
        w.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // 2: i32 5
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: !{!"ms", i32 6, i32 5}
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);

        // Scalar metadata helpers
        w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // 4: i32 0
        w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 5: i32 1
        w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // 6: i32 2
        w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 7: i32 3
        w.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // 8: i32 8
        w.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // 9: i32 9 (compType f32 / kDxilMSStateTag)
        w.write_unabbrev(4, METADATA_VALUE, &[2, 18]); // 10: i32 32
        w.write_unabbrev(4, METADATA_VALUE, &[2, 19]); // 11: i32 29 (CullPrimitive)
        w.write_unabbrev(4, METADATA_VALUE, &[2, 20]); // 12: i32 7 (PrimitiveID)
        w.write_unabbrev(4, METADATA_VALUE, &[2, 17]); // 13: i32 10 (kDxilASStateTag)
        w.write_unabbrev(4, METADATA_NODE, &[5]); // 14: !{i32 0}
        let _ = 13;

        // Strings for semantics
        write_str_rec(&mut w, 4, METADATA_STRING, "SV_Position"); // 15
        write_str_rec(&mut w, 4, METADATA_STRING, "COLOR"); // 16
        write_str_rec(&mut w, 4, METADATA_STRING, "PRIMCOLOR"); // 17
        write_str_rec(&mut w, 4, METADATA_STRING, "SV_CullPrimitive"); // 18
        write_str_rec(&mut w, 4, METADATA_STRING, "SV_PrimitiveID"); // 19
        w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 20: i32 3 (SemanticKind Position = 3)
        w.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // 21: i32 5 (compType u32 = 5)
        w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 22: i32 1 (compType i1 = 1)
        w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 23: i32 3
        w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 24: i32 3
        w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 25: i32 3
        // Note: metadata indices are 1-based in METADATA_NODE operands.
        // sig elem: {id, name, compType, semKind, !{semIdx}, interp, rows, cols, startRow, startCol, !{}}
        // vert 0: SV_Position (sig 0, row 0, cols 4, semKind=3)
        w.write_unabbrev(
            4,
            METADATA_NODE,
            &[5, 16, 10, 21, 15, 5, 6, 8, 5, 5, 0],
        ); // 26
        // vert 1: COLOR (sig 1, row 0, cols 4, semKind=0) -> collides with PRIMCOLOR row 0!
        w.write_unabbrev(
            4,
            METADATA_NODE,
            &[6, 17, 10, 5, 15, 5, 6, 8, 5, 5, 0],
        ); // 27
        // prim 0: PRIMCOLOR (sig 0, row 0, cols 4, semKind=0)
        w.write_unabbrev(
            4,
            METADATA_NODE,
            &[5, 18, 10, 5, 15, 5, 6, 8, 5, 5, 0],
        ); // 28
        // prim 1: SV_CullPrimitive (sig 1, row 1, cols 1, semKind=29)
        w.write_unabbrev(
            4,
            METADATA_NODE,
            &[6, 19, 23, 12, 15, 5, 6, 6, 6, 5, 0],
        ); // 29
        // prim 2: SV_PrimitiveID (sig 2, row 2, cols 1, semKind=7)
        w.write_unabbrev(
            4,
            METADATA_NODE,
            &[7, 20, 22, 13, 15, 5, 6, 6, 7, 5, 0],
        ); // 30
        w.write_unabbrev(4, METADATA_NODE, &[27, 28]); // 31: vert outputs
        w.write_unabbrev(4, METADATA_NODE, &[29, 30, 31]); // 32: prim outputs
        w.write_unabbrev(4, METADATA_NODE, &[0, 32, 33]); // 33: signatures {null, outs, primOuts}
        // MS state: { !{32, 1, 1}, maxVerts=3, maxPrims=1, outTopo=2, payloadBytes=8 }
        w.write_unabbrev(4, METADATA_NODE, &[11, 6, 6]); // 34: !{32, 1, 1}
        w.write_unabbrev(4, METADATA_NODE, &[35, 8, 6, 7, 9]); // 35: ms state
        w.write_unabbrev(4, METADATA_NODE, &[10, 36]); // 36: props !{9, ms_state}
        w.write_unabbrev(4, METADATA_VALUE, &[6, 1]); // 37: fn main (value 1)
        write_str_rec(&mut w, 4, METADATA_STRING, "main"); // 38
        w.write_unabbrev(4, METADATA_NODE, &[38, 39, 34, 0, 37]); // 39: entryPoint
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[39]);
        w.end_subblock(4, mdb);

        // Function body (values start at 21):
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_GET_MESH_PAYLOAD))]); // 21
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_SET_MESH_OUTPUT_COUNTS))]); // 22
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_STORE_VERTEX_OUTPUT))]); // 23
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_STORE_PRIMITIVE_OUTPUT))]); // 24
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_EMIT_INDICES))]); // 25
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 26
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
        w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 27: false
        w.end_subblock(4, fcb);

        // 28: p = getMeshPayload(170)
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(28, 2), rel(28, 21)]);
        // 29: store groupshared i32 1, @gs
        w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(29, 0), rel(29, 10), 0, 0]);
        // setMeshOutputCounts(168, 3, 1)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(29, 3), rel(29, 22), rel(29, 12), rel(29, 10)],
        );
        // storeVertexOutput.f32(171, sig=0, row=0, col=0, 1.0, idx=0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(29, 4),
                rel(29, 23),
                rel(29, 9),
                rel(29, 9),
                rel(29, 9),
                rel(29, 26),
                rel(29, 9),
            ],
        );
        // storeVertexOutput.f32(171, sig=1, row=0, col=0, 1.0, idx=0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(29, 4),
                rel(29, 23),
                rel(29, 10),
                rel(29, 9),
                rel(29, 9),
                rel(29, 26),
                rel(29, 9),
            ],
        );
        // storePrimitiveOutput.f32(172, sig=0, row=0, col=0, 1.0, idx=0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(29, 5),
                rel(29, 24),
                rel(29, 9),
                rel(29, 9),
                rel(29, 9),
                rel(29, 26),
                rel(29, 9),
            ],
        );
        // storePrimitiveOutput.i1(172, sig=1, row=0, col=0, false, idx=0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(29, 6),
                rel(29, 24),
                rel(29, 10),
                rel(29, 9),
                rel(29, 9),
                rel(29, 27),
                rel(29, 9),
            ],
        );
        // storePrimitiveOutput.i32(172, sig=2, row=0, col=0, 3, idx=0)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(29, 7),
                rel(29, 24),
                rel(29, 11),
                rel(29, 9),
                rel(29, 9),
                rel(29, 12),
                rel(29, 9),
            ],
        );
        // emitIndices(169, primIdx=0, 0, 1, 2)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(29, 8),
                rel(29, 25),
                rel(29, 9),
                rel(29, 9),
                rel(29, 10),
                rel(29, 11),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);
        let bitcode = w.finish();

        // Pre-opt direct parse + lower
        let parsed =
            parse_dxil_module(&bitcode, None, &[], &[]).expect("parse binary ms_6_5 bitcode");
        assert_eq!(parsed.stage, ShaderStage::Mesh);
        assert_eq!(parsed.sm_major, 6);
        assert_eq!(parsed.sm_minor, 5);
        assert_eq!(parsed.outputs.len(), 2);
        assert_eq!(parsed.prim_outputs.len(), 3);
        let entry = parsed.entry_function.as_ref().expect("entry fn");
        let mut ctx = DxilSpirvCtx::new(&parsed);
        ctx.lower_function(entry).expect("lower binary ms_6_5");
        let pre_opt = ctx.spv.finish();
        validate_spirv(&pre_opt).expect("pre-opt ms_6_5 valid");
        let post_opt = crate::spv_opt::optimize_spirv(pre_opt.clone()).expect("post-opt ms_6_5");
        validate_spirv(&post_opt).expect("post-opt ms_6_5 valid");
        let double_opt =
            crate::spv_opt::optimize_spirv(post_opt.clone()).expect("double-opt ms_6_5");
        validate_spirv(&double_opt).expect("double-opt ms_6_5 valid");

        // Also exercise full compile_dxil_to_spirv entry point.
        let (compiled, _) = compile_dxil_to_spirv(
            &bitcode,
            "entry414_ms_6_5",
            WaveTarget::Wave32,
            None,
            (0x1002, 0x73DF, 1),
            None,
        )
        .expect("compile_dxil_to_spirv ms_6_5");
        validate_spirv(&compiled.spirv.words).expect("compiled ms_6_5 valid");

        let insts = decode_spv_insts(&pre_opt);
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_MESH_EXT)));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_MESH_SHADING_EXT)));
        assert!(insts.iter().any(|(op, _)| *op == OP_SET_MESH_OUTPUTS_EXT));
        assert!(insts.iter().any(|(op, ops)| *op == OP_VARIABLE
            && ops.get(2) == Some(&SC_TASK_PAYLOAD_WORKGROUP_EXT)));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&SC_WORKGROUP)));
        assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
            && ops.get(1) == Some(&DEC_BUILTIN)
            && ops.get(2) == Some(&BUILTIN_CULL_PRIMITIVE_EXT)));
        let pid_var = insts
            .iter()
            .find_map(|(op, ops)| {
                (*op == OP_DECORATE
                    && ops.get(1) == Some(&DEC_BUILTIN)
                    && ops.get(2) == Some(&BUILTIN_PRIMITIVE_ID))
                .then(|| ops[0])
            })
            .expect("PrimitiveId builtin on mesh primitive output");
        assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
            && ops.first() == Some(&pid_var)
            && ops.get(1) == Some(&DEC_PER_PRIMITIVE_EXT)));

        // Non-builtin vertex and primitive Locations must be strictly disjoint!
        let mut vert_locs = BTreeSet::new();
        let mut prim_locs = BTreeSet::new();
        let per_prim_vars: BTreeSet<u32> = insts
            .iter()
            .filter(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_PER_PRIMITIVE_EXT))
            .map(|(_, ops)| ops[0])
            .collect();
        for (op, ops) in &insts {
            if *op == OP_DECORATE && ops.get(1) == Some(&DEC_LOCATION) {
                let vid = ops[0];
                let loc = ops[2];
                if per_prim_vars.contains(&vid) {
                    prim_locs.insert(loc);
                } else {
                    vert_locs.insert(loc);
                }
            }
        }
        assert!(!vert_locs.is_empty() && !prim_locs.is_empty());
        assert!(
            vert_locs.is_disjoint(&prim_locs),
            "DXIL mesh vertex locs {vert_locs:?} must not collide with prim locs {prim_locs:?}"
        );
    }

    #[test]
    fn entry414_binary_dxil_as_6_5_container_dispatch_mesh_and_opt() {
        let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
        // Types:
        // 0: void, 1: f32, 2: i32
        // 3: Payload { i32, f32 }, 4: Payload addrspace(3)*
        // 5: ()->void, 6: (i32, i32, i32, i32, Payload*)->void (dispatchMesh)
        // 7: i32 addrspace(3)* (separate groupshared scratch)
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.end_subblock(2, bi);

        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
        w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
        w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 1]); // 3
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[3, 3]); // 4: Payload addrspace(3)*
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 4]); // 6
        w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 3]); // 7: i32 addrspace(3)*
        w.end_subblock(4, tb);

        // Global 0: payload (addr_space 3), Global 1: scratch groupshared (addr_space 3)
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[4, 0, 0]); // 0
        w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[7, 0, 0]); // 1
        // Functions: 2 = main, 3 = dx.op.dispatchMesh.struct.Payload
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 2
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 3

        // Constants (values 4..=9):
        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 4: 1
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 5: 2
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 6: 5
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 7: 6
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 8: 8
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 9: 10 (kDxilASStateTag)
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 10: 32
        w.end_subblock(4, mcb);

        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in [(2u64, "main"), (3, "dx.op.dispatchMesh.struct.Payload")] {
            let mut ops = vec![vid];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);

        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "as"); // 0
        w.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // 1: i32 6
        w.write_unabbrev(4, METADATA_VALUE, &[2, 6]); // 2: i32 5
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: !{!"as", 6, 5}
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        w.write_unabbrev(4, METADATA_VALUE, &[2, 4]); // 4: i32 1
        w.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // 5: i32 8
        w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // 6: i32 10
        w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 7: i32 32
        w.write_unabbrev(4, METADATA_NODE, &[8, 5, 5]); // 8: !{32, 1, 1}
        w.write_unabbrev(4, METADATA_NODE, &[9, 6]); // 9: !{!{32,1,1}, 8}
        w.write_unabbrev(4, METADATA_NODE, &[7, 10]); // 10: !{10, as_state}
        w.write_unabbrev(4, METADATA_VALUE, &[5, 2]); // 11: fn main (value 2)
        write_str_rec(&mut w, 4, METADATA_STRING, "main"); // 12
        w.write_unabbrev(4, METADATA_NODE, &[12, 13, 0, 0, 11]); // 13: ep
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[13]);
        w.end_subblock(4, mdb);

        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_DISPATCH_MESH))]); // 11
        w.end_subblock(4, fcb);

        // store i32 2, @scratch
        w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(12, 1), rel(12, 5), 0, 0]);
        // dispatchMesh(173, 2, 1, 1, @payload)
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(12, 3),
                rel(12, 11),
                rel(12, 5),
                rel(12, 4),
                rel(12, 4),
                rel(12, 0),
            ],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
        w.end_subblock(2, mb);
        let bitcode = w.finish();

        let parsed =
            parse_dxil_module(&bitcode, None, &[], &[]).expect("parse binary as_6_5 bitcode");
        assert_eq!(parsed.stage, ShaderStage::Amplification);
        assert_eq!(parsed.sm_major, 6);
        assert_eq!(parsed.sm_minor, 5);
        assert_eq!(parsed.workgroup_size, [32, 1, 1]);
        let entry = parsed.entry_function.as_ref().expect("entry fn");
        let mut ctx = DxilSpirvCtx::new(&parsed);
        ctx.lower_function(entry).expect("lower binary as_6_5");
        let pre_opt = ctx.spv.finish();
        validate_spirv(&pre_opt).expect("pre-opt as_6_5 valid");
        let post_opt = crate::spv_opt::optimize_spirv(pre_opt.clone()).expect("post-opt as_6_5");
        validate_spirv(&post_opt).expect("post-opt as_6_5 valid");
        let double_opt =
            crate::spv_opt::optimize_spirv(post_opt.clone()).expect("double-opt as_6_5");
        validate_spirv(&double_opt).expect("double-opt as_6_5 valid");

        let (compiled, _) = compile_dxil_to_spirv(
            &bitcode,
            "entry414_as_6_5",
            WaveTarget::Wave32,
            None,
            (0x1002, 0x73DF, 1),
            None,
        )
        .expect("compile_dxil_to_spirv as_6_5");
        validate_spirv(&compiled.spirv.words).expect("compiled as_6_5 valid");

        let insts = decode_spv_insts(&pre_opt);
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_TASK_EXT)));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_MESH_SHADING_EXT)));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_EMIT_MESH_TASKS_EXT && ops.len() == 4));
        assert_eq!(
            insts
                .iter()
                .filter(|(op, ops)| *op == OP_VARIABLE
                    && ops.get(2) == Some(&SC_TASK_PAYLOAD_WORKGROUP_EXT))
                .count(),
            1,
            "exactly 1 TaskPayloadWorkgroupEXT variable must be declared"
        );
        assert_eq!(
            insts
                .iter()
                .filter(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&SC_WORKGROUP))
                .count(),
            1,
            "separate groupshared variable must stay Workgroup storage class"
        );
    }

    #[test]
    fn entry414_dxil_mesh_stage_guards_reject_wrong_stage() {
        for (op_name, op_code) in [
            ("dx.op.setMeshOutputCounts", DXOP_SET_MESH_OUTPUT_COUNTS),
            ("dx.op.emitIndices", DXOP_EMIT_INDICES),
            ("dx.op.getMeshPayload", DXOP_GET_MESH_PAYLOAD),
            ("dx.op.storeVertexOutput.f32", DXOP_STORE_VERTEX_OUTPUT),
            ("dx.op.storePrimitiveOutput.f32", DXOP_STORE_PRIMITIVE_OUTPUT),
            ("dx.op.dispatchMesh", DXOP_DISPATCH_MESH),
        ] {
            let cs_mod = ParsedDxilModule {
                stage: ShaderStage::Compute,
                sm_major: 6,
                sm_minor: 5,
                workgroup_size: [1, 1, 1],
                gs_state: None,
                hs_state: None,
                ds_state: None,
                ms_state: None,
                as_state: None,
                types: vec![LlvmType::Void, LlvmType::Integer(32)],
                module_values: Vec::new(),
                metadata: Vec::new(),
                named_metadata: BTreeMap::new(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                prim_outputs: Vec::new(),
                resources: Vec::new(),
                patch_constant_function: None,
                entry_function: Some(ParsedFunction {
                    fn_val_id: 0,
                    name: "main".to_owned(),
                    fn_ty: 0,
                    values: vec![LlvmValue {
                        ty: 1,
                        name: None,
                        kind: LlvmValueKind::Constant {
                            ty: 1,
                            val: LlvmConstant::Int(u64::from(op_code)),
                        },
                    }],
                    blocks: vec![vec![
                        IrInstruction::Call {
                            res_id: None,
                            ret_ty: 0,
                            callee_id: 0,
                            callee_name: op_name.to_owned(),
                            args: vec![0, 0, 0, 0, 0, 0],
                        },
                        IrInstruction::Ret { val: None },
                    ]],
                }),
            };
            let mut ctx = DxilSpirvCtx::new(&cs_mod);
            assert!(
                ctx.lower_function(cs_mod.entry_function.as_ref().unwrap())
                    .is_err(),
                "{op_name} must be rejected in Compute stage"
            );
        }
    }
}
