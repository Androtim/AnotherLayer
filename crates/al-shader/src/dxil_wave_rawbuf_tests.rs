#[cfg(test)]
mod entry327_wave_rawbuf_tests {
    use super::*;

    fn emit_minimal_cs_dxil(
        build_types: impl FnOnce(&mut BitcodeWriter),
        func_type_indices: &[u64],
        sym_names: &[&str],
        build_fn_body: impl FnOnce(&mut BitcodeWriter),
    ) -> Vec<u8> {
        let mut w = BitcodeWriter::new();
        let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
        w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
        w.end_subblock(2, bi);

        let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
        w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

        let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
        build_types(&mut w);
        w.end_subblock(4, tb);

        for (i, &ty_idx) in func_type_indices.iter().enumerate() {
            let is_decl = u64::from(i != 0);
            w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty_idx, 0, is_decl, 0]);
        }

        // Global i32 constant 6 for dx.shaderModel [cs, 6, 6]
        let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // type 2 must be i32
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // val = func_type_indices.len()
        w.end_subblock(4, mcb);

        let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
        for (vid, name) in sym_names.iter().enumerate() {
            let mut ops = vec![vid as u64];
            ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
            w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
        }
        w.end_subblock(4, st);

        let c6_val = func_type_indices.len() as u64;
        let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
        write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
        w.write_unabbrev(4, METADATA_VALUE, &[2, c6_val]); // 1: i32 6
        w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2: ("cs", 6, 6)
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
        w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
        w.end_subblock(4, mdb);

        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        build_fn_body(&mut w);
        w.end_subblock(4, fb);

        w.end_subblock(2, mb);
        w.finish()
    }

    fn rel(cur: usize, target: usize) -> u64 {
        (cur - target) as u64
    }

    fn find_int_type_id(insts: &[(u16, Vec<u32>)], bits: u32, signed: u32) -> Option<u32> {
        insts.iter().find_map(|(op, ops)| {
            (*op == OP_TYPE_INT && ops.len() == 3 && ops[1] == bits && ops[2] == signed)
                .then_some(ops[0])
        })
    }

    #[test]
    fn entry327_wave_i64_i16_f16_bitwise_broadcast_shuffle_elect() {
        // Types:
        // 0: void, 1: f32, 2: i32, 3: i1, 4: i8, 5: i16, 6: i64, 7: half
        // 8: Handle, 9: ()->void, 10: (i32)->i1, 11: (i32,i64,i8)->i64,
        // 12: (i32,i16,i8)->i16, 13: (i32,i64)->i64, 14: (i32,half)->half,
        // 15: (i32,i64,i32)->i64, 16: (i32,i16,i32)->i16,
        // 17: (i32,i8,i32,i32,i1)->Handle,
        // 18: (i32,Handle,i32,i32,i64,i64,i64,i64,i8)->void,
        // 19: (i32,Handle,i32,i32,i16,i16,i16,i16,i8)->void,
        // 20: (i32,Handle,i32,i32,half,half,half,half,i8)->void,
        // 21: (i32)->i32
        let bitcode = emit_minimal_cs_dxil(
            |w| {
                w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[22]);
                w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
                w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
                w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
                w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
                w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
                w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]); // 5
                w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 6
                w.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 7
                write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
                w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 8
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 9
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2]); // 10
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 6, 4]); // 11
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 4]); // 12
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 6]); // 13
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 7]); // 14
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 6, 2]); // 15
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 2]); // 16
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 2, 4, 2, 2, 3]); // 17
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 8, 2, 2, 6, 6, 6, 6, 4]); // 18
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 8, 2, 2, 5, 5, 5, 5, 4]); // 19
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 8, 2, 2, 7, 7, 7, 7, 4]); // 20
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 21
            },
            &[9, 10, 21, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
            &[
                "main",
                "dx.op.waveIsFirstLane",
                "dx.op.waveGetLaneIndex",
                "dx.op.waveActiveBit.i64",
                "dx.op.waveActiveBit.i16",
                "dx.op.waveReadLaneFirst.i64",
                "dx.op.waveReadLaneFirst.f16",
                "dx.op.waveReadLaneAt.i64",
                "dx.op.waveReadLaneAt.i16",
                "dx.op.createHandle",
                "dx.op.rawBufferStore.i64",
                "dx.op.rawBufferStore.i16",
                "dx.op.rawBufferStore.f16",
            ],
            |w| {
                // Global values 0..13 (13 = i32 6). Function constants start at 14:
                let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
                w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
                for v in [57i64, 110, 111, 117, 118, 120, 140, 0, 3, 16] {
                    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
                }
                // 14:57, 15:110, 16:111, 17:117, 18:118, 19:120, 20:140, 21:0, 22:3(lane), 23:16(off)
                w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 24: false
                w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
                for v in [0i64, 1, 2] {
                    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
                }
                // 25:0(And), 26:1(Or/UAV/mask1), 27:2(Xor)
                w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]); // i16
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0x1234)]); // 28
                w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]); // i64
                w.write_unabbrev(
                    4,
                    CST_CODE_INTEGER,
                    &[encode_signed_vbr(0x0123_4567_89AB_CDEFu64 as i64)],
                ); // 29
                w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]); // half
                w.write_unabbrev(4, CST_CODE_FLOAT, &[0x3C00]); // 30: 1.0h
                w.end_subblock(4, fcb);

                // 31: uav = createHandle(57, UAV=1, 0, 0, 0)
                w.write_unabbrev(
                    4,
                    FUNC_CODE_INST_CALL,
                    &[0, 0, rel(31, 9), rel(31, 14), rel(31, 26), rel(31, 21), rel(31, 21), rel(31, 24)],
                );
                // 32: first = waveIsFirstLane(110)
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(32, 1), rel(32, 15)]);
                // 33: lane = waveGetLaneIndex(111)
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(33, 2), rel(33, 16)]);
                // 34..36: waveActiveBit.i64 (And=0, Or=1, Xor=2)
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(34, 3), rel(34, 19), rel(34, 29), rel(34, 25)]);
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(35, 3), rel(35, 19), rel(35, 34), rel(35, 26)]);
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(36, 3), rel(36, 19), rel(36, 35), rel(36, 27)]);
                // 37: bcast64 = waveReadLaneFirst.i64(118, v36)
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(37, 5), rel(37, 18), rel(37, 36)]);
                // 38: shuf64 = waveReadLaneAt.i64(117, v37, lane=v33)
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(38, 7), rel(38, 17), rel(38, 37), rel(38, 33)]);
                // 39: bit16 = waveActiveBit.i16(120, 0x1234, Or=1)
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(39, 4), rel(39, 19), rel(39, 28), rel(39, 26)]);
                // 40: shuf16 = waveReadLaneAt.i16(117, v39, 3)
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(40, 8), rel(40, 17), rel(40, 39), rel(40, 22)]);
                // 41: bcast_h = waveReadLaneFirst.f16(118, 1.0h)
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(41, 6), rel(41, 18), rel(41, 30)]);
                // Keep all results live via rawBufferStore (i64, i16, f16).
                w.write_unabbrev(
                    4,
                    FUNC_CODE_INST_CALL,
                    &[
                        0, 0, rel(42, 10), rel(42, 20), rel(42, 31), rel(42, 21), rel(42, 21),
                        rel(42, 38), rel(42, 29), rel(42, 29), rel(42, 29), rel(42, 26),
                    ],
                );
                w.write_unabbrev(
                    4,
                    FUNC_CODE_INST_CALL,
                    &[
                        0, 0, rel(42, 11), rel(42, 20), rel(42, 31), rel(42, 23), rel(42, 21),
                        rel(42, 40), rel(42, 28), rel(42, 28), rel(42, 28), rel(42, 26),
                    ],
                );
                w.write_unabbrev(
                    4,
                    FUNC_CODE_INST_CALL,
                    &[
                        0, 0, rel(42, 12), rel(42, 20), rel(42, 31), rel(42, 23), rel(42, 21),
                        rel(42, 41), rel(42, 30), rel(42, 30), rel(42, 30), rel(42, 26),
                    ],
                );
                w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
            },
        );

        let (compiled, _) = compile_dxil_to_spirv(
            &bitcode,
            "entry327_wave_multi_width",
            WaveTarget::Wave32,
            None,
            (0x1002, 0x73DF, 1),
            None,
        )
        .expect("compile multi-width wave DXIL");
        validate_spirv(&compiled.spirv.words).expect("validate multi-width wave SPIR-V");
        let insts = decode_spv_insts(&compiled.spirv.words);

        let t_i64 = find_int_type_id(&insts, 64, 1).expect("i64 type must be declared");
        let t_i16 = find_int_type_id(&insts, 16, 1).expect("i16 type must be declared");
        let t_f16 = insts
            .iter()
            .find_map(|(op, ops)| (*op == OP_TYPE_FLOAT && ops.len() == 2 && ops[1] == 16).then_some(ops[0]))
            .expect("f16 type must be declared");

        // Verify exact SPIR-V subgroup ops & result widths (i64 must NOT collapse to i32!).
        assert!(insts.iter().any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_ELECT));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_BITWISE_AND && ops[0] == t_i64));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_BITWISE_OR && ops[0] == t_i64));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_BITWISE_XOR && ops[0] == t_i64));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_BITWISE_OR && ops[0] == t_i16));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST && ops[0] == t_i64));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST && ops[0] == t_f16));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_SHUFFLE && ops[0] == t_i64));
        assert!(insts
            .iter()
            .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_SHUFFLE && ops[0] == t_i16));
    }

    #[test]
    fn entry327_wave_intrinsics_reject_invalid_op_and_short_args() {
        let bad_bit_op = emit_minimal_cs_dxil(
            |w| {
                w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[6]);
                w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
                w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
                w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
                w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 3]); // 5
            },
            &[4, 5],
            &["main", "dx.op.waveActiveBit.i32"],
            |w| {
                let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
                w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(120)]); // 3
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 4
                w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 5: invalid op kind 3
                w.end_subblock(4, fcb);
                w.write_unabbrev(
                    4,
                    FUNC_CODE_INST_CALL,
                    &[0, 0, rel(6, 1), rel(6, 3), rel(6, 4), rel(6, 5)],
                );
                w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
            },
        );
        let err = compile_dxil_to_spirv(
            &bad_bit_op,
            "bad_wave_bit_op",
            WaveTarget::Wave32,
            None,
            (0x1002, 0x73DF, 1),
            None,
        )
        .expect_err("invalid waveActiveBit kind must error");
        assert!(err.to_string().contains("waveActiveBit"), "unexpected error: {err}");
    }

    fn compile_rawbuf_test_dxil(
        elem_kind: &str, // "half", "i16", "i32", "i64"
        load_byte_off: Option<i64>, // None => dynamic (lane index * 2)
        load_mask: i64,
        store_byte_off: i64,
        store_mask: i64,
        align_bytes: i64,
    ) -> Vec<u32> {
        let bitcode = emit_minimal_cs_dxil(
            |w| {
                w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[14]);
                w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
                w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
                w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
                w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
                w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
                match elem_kind {
                    "half" => w.write_unabbrev(4, TYPE_CODE_HALF, &[]), // 5
                    "i16" => w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]),
                    "i64" => w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]),
                    _ => w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]),
                }
                write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
                w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 6
                let rr_name = format!("dx.types.ResRet.{elem_kind}");
                write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, &rr_name);
                w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5, 5, 5, 5, 2]); // 7
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8: main
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2, 3]); // 9: createHandle
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 6, 2, 2, 4, 2]); // 10: rawBufferLoad
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 5, 5, 5, 5, 4, 2]); // 11: rawBufferStore
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 12: waveGetLaneIndex
                w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 7, 2]); // 13: placeholder
            },
            &[8, 9, 10, 11, 12],
            &[
                "main",
                "dx.op.createHandle",
                &format!("dx.op.rawBufferLoad.{elem_kind}"),
                &format!("dx.op.rawBufferStore.{elem_kind}"),
                "dx.op.waveGetLaneIndex",
            ],
            |w| {
                // Globals 0..6 (5 = i32 6). Function constants start at 6:
                let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
                w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
                let l_off = load_byte_off.unwrap_or(0);
                for v in [57i64, 139, 140, 111, 0, l_off, store_byte_off, align_bytes] {
                    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
                }
                // 6:57, 7:139, 8:140, 9:111, 10:0, 11:l_off, 12:s_off, 13:align
                w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 14: false
                w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 15: UAV
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(load_mask)]); // 16: load mask
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(store_mask)]); // 17: store mask
                w.end_subblock(4, fcb);

                // 18: uav = createHandle(57, UAV=1, 0, 0, false)
                w.write_unabbrev(
                    4,
                    FUNC_CODE_INST_CALL,
                    &[0, 0, rel(18, 1), rel(18, 6), rel(18, 15), rel(18, 10), rel(18, 10), rel(18, 14)],
                );
                let mut next = 19usize;
                let load_idx_vid = if load_byte_off.is_some() {
                    11usize
                } else {
                    // 19: dynamic byte offset via rawBufferLoad(139, uav, 0, 0, mask=1, align=4)
                    //     so spv_opt cannot constant-fold it to 0.
                    w.write_unabbrev(
                        4,
                        FUNC_CODE_INST_CALL,
                        &[
                            0, 0, rel(next, 2), rel(next, 7), rel(next, 18), rel(next, 10),
                            rel(next, 10), rel(next, 15), rel(next, 13),
                        ],
                    );
                    let dyn_rr = next;
                    next += 1;
                    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(next, dyn_rr), 0]);
                    let dyn_ev = next;
                    next += 1;
                    if elem_kind != "i32" {
                        let cast_op = if elem_kind == "half" { 6u64 } else if elem_kind == "i64" { 0u64 } else { 1u64 };
                        w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(next, dyn_ev), 2, cast_op]);
                        let cast_v = next;
                        next += 1;
                        cast_v
                    } else {
                        dyn_ev
                    }
                };
                // res = rawBufferLoad(139, uav, load_idx, 0, load_mask, align)
                w.write_unabbrev(
                    4,
                    FUNC_CODE_INST_CALL,
                    &[
                        0, 0, rel(next, 2), rel(next, 7), rel(next, 18), rel(next, load_idx_vid),
                        rel(next, 10), rel(next, 16), rel(next, 13),
                    ],
                );
                let res_vid = next;
                next += 1;
                let mut ev = [0usize; 4];
                for (c, slot) in ev.iter_mut().enumerate() {
                    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(next, res_vid), c as u64]);
                    *slot = next;
                    next += 1;
                }
                // rawBufferStore(140, uav, store_byte_off, 0, ev0..3, store_mask, align)
                w.write_unabbrev(
                    4,
                    FUNC_CODE_INST_CALL,
                    &[
                        0, 0, rel(next, 3), rel(next, 8), rel(next, 18), rel(next, 12),
                        rel(next, 10), rel(next, ev[0]), rel(next, ev[1]), rel(next, ev[2]),
                        rel(next, ev[3]), rel(next, 17), rel(next, 13),
                    ],
                );
                w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
            },
        );

        let (compiled, _) = compile_dxil_to_spirv(
            &bitcode,
            "entry327_rawbuf",
            WaveTarget::Wave32,
            None,
            (0x1002, 0x73DF, 1),
            None,
        )
        .expect("compile rawbuf DXIL");
        validate_spirv(&compiled.spirv.words).expect("validate rawbuf SPIR-V");
        compiled.spirv.words
    }

    #[test]
    fn entry327_rawbuf_16bit_alignment_packing_and_masks() {
        // 1) Aligned 4-component half load+store at byte 0:
        //    2 cached OpLoad + 2 packed OpStore (zero RMW OpLoad for store!).
        let w_aligned = compile_rawbuf_test_dxil("half", Some(0), 0xF, 0, 0xF, 4);
        let insts_a = decode_spv_insts(&w_aligned);
        let loads_a = insts_a.iter().filter(|(op, _)| *op == OP_LOAD).count();
        let stores_a = insts_a.iter().filter(|(op, _)| *op == OP_STORE).count();
        assert_eq!(loads_a, 2, "half4 load at byte 0 should reuse 2 dword loads");
        assert_eq!(stores_a, 2, "half4 store at byte 0 should emit 2 packed dword stores");

        // 2) Sub-dword offset 2, mask 0xF:
        //    Load touches words 0, 1, 2 (3 loads).
        //    Store does RMW(word 0 hi) + packed(word 1) + RMW(word 2 lo) = 2 extra loads, 3 stores.
        let w_off2 = compile_rawbuf_test_dxil("i16", Some(2), 0xF, 2, 0xF, 2);
        let insts_o2 = decode_spv_insts(&w_off2);
        let loads_o2 = insts_o2.iter().filter(|(op, _)| *op == OP_LOAD).count();
        let stores_o2 = insts_o2.iter().filter(|(op, _)| *op == OP_STORE).count();
        assert_eq!(loads_o2, 5, "i16x4 at byte 2: 3 load dwords + 2 RMW dwords");
        assert_eq!(stores_o2, 3, "i16x4 store at byte 2: RMW + packed + RMW");

        // 3) Sparse mask 0x5 at byte 0: 2 loads (word 0, 1) + 2 RMW loads + 2 stores.
        let w_sparse = compile_rawbuf_test_dxil("i16", Some(0), 0x5, 0, 0x5, 2);
        let insts_sp = decode_spv_insts(&w_sparse);
        assert_eq!(insts_sp.iter().filter(|(op, _)| *op == OP_STORE).count(), 2);
        assert_eq!(insts_sp.iter().filter(|(op, _)| *op == OP_LOAD).count(), 4);

        // 4) Zero-mask store emits zero OpStore instructions.
        let w_zero = compile_rawbuf_test_dxil("half", Some(0), 0x1, 0, 0x0, 2);
        let insts_zero = decode_spv_insts(&w_zero);
        assert_eq!(insts_zero.iter().filter(|(op, _)| *op == OP_STORE).count(), 0);

        // 5) Dynamic byte offset load (mask 0x3) kept live via store (mask 0x1) with align=2:
        //    spv_opt cannot fold byte offset so OP_BITWISE_AND(..., 2) must be emitted.
        let w_dyn = compile_rawbuf_test_dxil("i16", None, 0x3, 0, 0x1, 2);
        let insts_dyn = decode_spv_insts(&w_dyn);
        assert!(
            insts_dyn.iter().any(|(op, _)| *op == OP_BITWISE_AND),
            "dynamic 16-bit rawBufferLoad must mask byte offset with 2"
        );
    }

    #[test]
    fn entry327_rawbuf_64bit_two_word_packing_and_masks() {
        // Load 2x i64 (mask 0x3) at byte offset 4 (4 loads = 4 words),
        // Store 2x i64 (sparse mask 0x5) at byte offset 8 (4 stores = 4 words).
        let words = compile_rawbuf_test_dxil("i64", Some(4), 0x3, 8, 0x5, 4);
        let insts = decode_spv_insts(&words);
        let t_u64 = find_int_type_id(&insts, 64, 0).expect("u64 type must be declared");
        assert_eq!(
            insts.iter().filter(|(op, _)| *op == OP_LOAD).count(),
            4,
            "i64 mask 0x3 must emit 4 u32 loads"
        );
        assert_eq!(
            insts.iter().filter(|(op, _)| *op == OP_STORE).count(),
            4,
            "i64 mask 0x5 must emit 4 u32 stores"
        );
        assert!(
            insts.iter().any(|(op, ops)| *op == OP_SHIFT_LEFT_LOGICAL && ops[0] == t_u64),
            "64-bit load must shift hi word left by 32 in u64"
        );
        assert!(
            insts.iter().any(|(op, ops)| *op == OP_SHIFT_RIGHT_LOGICAL && ops[0] == t_u64),
            "64-bit store must shift hi word right by 32 in u64"
        );
    }

    #[test]
    fn entry327_rawbuf_32bit_all_component_masks_1_to_f() {
        for mask in 1i64..=0xF {
            let words = compile_rawbuf_test_dxil("i32", Some(16), mask, 32, mask, 4);
            let insts = decode_spv_insts(&words);
            let expected = mask.count_ones() as usize;
            assert_eq!(
                insts.iter().filter(|(op, _)| *op == OP_LOAD).count(),
                expected,
                "32-bit load count mismatch for mask {mask:#x}"
            );
            assert_eq!(
                insts.iter().filter(|(op, _)| *op == OP_STORE).count(),
                expected,
                "32-bit store count mismatch for mask {mask:#x}"
            );
        }
    }

    #[test]
    fn entry800_sm67_sample_cmp_level_and_texture_gather_raw() {
        let mut values = Vec::new();
        let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
        let op_sample_cmp_level = push_c_u32(&mut values, DXOP_SAMPLE_CMP_LEVEL);
        let op_gather_raw = push_c_u32(&mut values, DXOP_TEXTURE_GATHER_RAW);
        let op_tid = push_c_u32(&mut values, DXOP_THREAD_ID);
        let op_buf_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

        let c0 = push_c_u32(&mut values, 0);
        let c1 = push_c_u32(&mut values, 1);
        let c2 = push_c_u32(&mut values, 2);
        let c3 = push_c_u32(&mut values, 3);
        let c4 = push_c_u32(&mut values, 4);
        let c_neg1 = push_c_u32(&mut values, (-1i32) as u32);
        let c_neg2 = push_c_u32(&mut values, (-2i32) as u32);
        let cb_false = push_c_u32(&mut values, 0);
        let cf_half = push_c_f32(&mut values, 0.5);
        let cf_ref = push_c_f32(&mut values, 0.75);
        let cf_lod = push_c_f32(&mut values, 2.5);
        let undef_f = push_undef(&mut values, 3);
        let undef_i = push_undef(&mut values, 2);

        let h_tex2d = push_inst_val(&mut values, 4);
        let h_smp = push_inst_val(&mut values, 4);
        let h_uav = push_inst_val(&mut values, 4);
        let dyn_x = push_inst_val(&mut values, 2);
        let sc_lvl = push_inst_val(&mut values, 5);
        let gr_const = push_inst_val(&mut values, 5);
        let gr_dyn = push_inst_val(&mut values, 5);
        let s0 = push_inst_val(&mut values, 3);
        let g0 = push_inst_val(&mut values, 3);
        let g1 = push_inst_val(&mut values, 3);

        let resources = vec![
            DxilResDesc {
                range_id: 0,
                class: DxilResClass::Srv,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 2, // Texture2D
                elem_type: 9,
                stride_bytes: 0,
                global_val_id: None,
            },
            DxilResDesc {
                range_id: 0,
                class: DxilResClass::Sampler,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 14,
                elem_type: 0,
                stride_bytes: 0,
                global_val_id: None,
            },
            DxilResDesc {
                range_id: 0,
                class: DxilResClass::Uav,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 11,
                elem_type: 5,
                stride_bytes: 0,
                global_val_id: None,
            },
        ];

        let blk = vec![
            mk_call(
                Some(h_tex2d),
                4,
                "dx.op.createHandle",
                vec![op_create, c0, c0, c0, cb_false],
            ),
            mk_call(
                Some(h_smp),
                4,
                "dx.op.createHandle",
                vec![op_create, c3, c0, c0, cb_false],
            ),
            mk_call(
                Some(h_uav),
                4,
                "dx.op.createHandle",
                vec![op_create, c1, c0, c0, cb_false],
            ),
            mk_call(Some(dyn_x), 2, "dx.op.threadId.i32", vec![op_tid, c0]),
            // SM6.7 SampleCmpLevel with explicit non-zero LOD (2.5) and signed ConstOffset (-1, 2)
            mk_call(
                Some(sc_lvl),
                5,
                "dx.op.sampleCmpLevel.f32",
                vec![
                    op_sample_cmp_level,
                    h_tex2d,
                    h_smp,
                    cf_half,
                    cf_half,
                    undef_f,
                    undef_f,
                    c_neg1,
                    c2,
                    undef_i,
                    cf_ref,
                    cf_lod,
                ],
            ),
            // SM6.7 TextureGatherRaw with signed ConstOffset (1, -2)
            mk_call(
                Some(gr_const),
                5,
                "dx.op.textureGatherRaw.f32",
                vec![
                    op_gather_raw,
                    h_tex2d,
                    h_smp,
                    cf_half,
                    cf_half,
                    undef_f,
                    undef_f,
                    c1,
                    c_neg2,
                ],
            ),
            // SM6.7 TextureGatherRaw with dynamic Offset (dyn_x, 0)
            mk_call(
                Some(gr_dyn),
                5,
                "dx.op.textureGatherRaw.f32",
                vec![
                    op_gather_raw,
                    h_tex2d,
                    h_smp,
                    cf_half,
                    cf_half,
                    undef_f,
                    undef_f,
                    dyn_x,
                    c0,
                ],
            ),
            IrInstruction::ExtractVal {
                res_id: s0,
                ty: 3,
                agg: sc_lvl,
                indices: vec![0],
            },
            IrInstruction::ExtractVal {
                res_id: g0,
                ty: 3,
                agg: gr_const,
                indices: vec![0],
            },
            IrInstruction::ExtractVal {
                res_id: g1,
                ty: 3,
                agg: gr_dyn,
                indices: vec![0],
            },
            mk_call(
                None,
                0,
                "dx.op.rawBufferStore.f32",
                vec![
                    op_buf_store,
                    h_uav,
                    c0,
                    c0,
                    s0,
                    g0,
                    g1,
                    s0,
                    push_c_u32(&mut values, 0xF),
                    c4,
                ],
            ),
            IrInstruction::Ret { val: None },
        ];

        let mut module = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower SM6.7 SampleCmpLevel + TextureGatherRaw");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid raw SPIR-V for SM6.7 SampleCmpLevel + RawGather");
        let (opt_words, _) = crate::spv_opt::optimize_spirv_with_stats(words)
            .expect("optimize SM6.7 SampleCmpLevel + RawGather");
        validate_spirv(&opt_words).expect("valid opt SPIR-V for SM6.7 SampleCmpLevel + RawGather");

        let insts = decode_spv_insts(&opt_words);
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                    && ops.get(5) == Some(&(IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET))
            }),
            "expected OpImageSampleDrefExplicitLod with Lod|ConstOffset for SM6.7 SampleCmpLevel"
        );
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_IMAGE_GATHER && ops.get(5) == Some(&IMAGE_OPERAND_CONST_OFFSET)
            }),
            "expected OpImageGather with ConstOffset for SM6.7 TextureGatherRaw"
        );
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_IMAGE_GATHER && ops.get(5) == Some(&IMAGE_OPERAND_OFFSET)
            }),
            "expected OpImageGather with dynamic Offset for SM6.7 TextureGatherRaw"
        );
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_IMAGE_GATHER_EXTENDED)),
            "expected ImageGatherExtended capability for dynamic RawGather offset"
        );
    }

    #[test]
    fn entry841_sm67_quad_vote_and_writable_msaa_uav() {
        let mut values = Vec::new();
        let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
        let op_tid = push_c_u32(&mut values, DXOP_THREAD_ID);
        let op_quad_vote = push_c_u32(&mut values, DXOP_QUAD_VOTE);
        let op_tex_load = push_c_u32(&mut values, DXOP_TEXTURE_LOAD);
        let op_tex_store_sample = push_c_u32(&mut values, DXOP_TEXTURE_STORE_SAMPLE);

        let c0 = push_c_u32(&mut values, 0);
        let c1 = push_c_u32(&mut values, 1);
        let c2 = push_c_u32(&mut values, 2);
        let c_mask = push_c_u32(&mut values, 0xF);
        let cb_false = push_c_u32(&mut values, 0);
        let undef_i = push_undef(&mut values, 2);

        let h_uav_ms = push_inst_val(&mut values, 4);
        let h_uav_ms_arr = push_inst_val(&mut values, 4);
        let tid_x = push_inst_val(&mut values, 2);
        let cond_val = push_inst_val(&mut values, 1);
        let q_any = push_inst_val(&mut values, 1);
        let q_all = push_inst_val(&mut values, 1);
        let q_sel = push_inst_val(&mut values, 3);
        let ld_ms = push_inst_val(&mut values, 5);
        let ld_ms_arr = push_inst_val(&mut values, 5);
        let r0 = push_inst_val(&mut values, 3);
        let r1 = push_inst_val(&mut values, 3);
        let r2 = push_inst_val(&mut values, 3);
        let cf_one = push_c_f32(&mut values, 1.0);
        let cf_zero = push_c_f32(&mut values, 0.0);

        let resources = vec![
            // u0: RWTexture2DMS<float4> (shape=3, elem_type=9 f32)
            DxilResDesc {
                range_id: 0,
                class: DxilResClass::Uav,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 3,
                elem_type: 9,
                stride_bytes: 0,
                global_val_id: None,
            },
            // u1: RWTexture2DMSArray<float4> (shape=8, elem_type=9 f32)
            DxilResDesc {
                range_id: 1,
                class: DxilResClass::Uav,
                space: 0,
                reg: 1,
                range_size: 1,
                shape: 8,
                elem_type: 9,
                stride_bytes: 0,
                global_val_id: None,
            },
        ];

        let blk = vec![
            mk_call(
                Some(h_uav_ms),
                4,
                "dx.op.createHandle",
                vec![op_create, c1, c0, c0, cb_false],
            ),
            mk_call(
                Some(h_uav_ms_arr),
                4,
                "dx.op.createHandle",
                vec![op_create, c1, c1, c1, cb_false],
            ),
            mk_call(Some(tid_x), 2, "dx.op.threadId.i32", vec![op_tid, c0]),
            IrInstruction::Cmp {
                res_id: cond_val,
                ty: 1,
                pred: 33, // ICMP_NE
                lhs: tid_x,
                rhs: c0,
            },
            // SM6.7 QuadAny (kind = 0) & QuadAll (kind = 1)
            mk_call(
                Some(q_any),
                1,
                "dx.op.quadVote",
                vec![op_quad_vote, cond_val, c0],
            ),
            mk_call(
                Some(q_all),
                1,
                "dx.op.quadVote",
                vec![op_quad_vote, q_any, c1],
            ),
            IrInstruction::Select {
                res_id: q_sel,
                ty: 3,
                cond: q_all,
                t_val: cf_one,
                f_val: cf_zero,
            },
            // SM6.7 Writable MSAA UAV load on RWTexture2DMS (sample = 1)
            mk_call(
                Some(ld_ms),
                5,
                "dx.op.textureLoad.f32",
                vec![
                    op_tex_load,
                    h_uav_ms,
                    c1,
                    tid_x,
                    c0,
                    undef_i,
                    undef_i,
                    undef_i,
                    undef_i,
                ],
            ),
            // SM6.7 Writable MSAA UAV load on RWTexture2DMSArray (sample = 2, slice = 1)
            mk_call(
                Some(ld_ms_arr),
                5,
                "dx.op.textureLoad.f32",
                vec![
                    op_tex_load,
                    h_uav_ms_arr,
                    c2,
                    tid_x,
                    c0,
                    c1,
                    undef_i,
                    undef_i,
                    undef_i,
                ],
            ),
            IrInstruction::ExtractVal {
                res_id: r0,
                ty: 3,
                agg: ld_ms,
                indices: vec![0],
            },
            IrInstruction::ExtractVal {
                res_id: r1,
                ty: 3,
                agg: ld_ms_arr,
                indices: vec![0],
            },
            IrInstruction::BinOp {
                res_id: r2,
                ty: 3,
                op: 0, // FAdd
                lhs: r0,
                rhs: q_sel,
            },
            // SM6.7 TextureStoreSample on RWTexture2DMS (sample = 2)
            mk_call(
                None,
                0,
                "dx.op.textureStoreSample.f32",
                vec![
                    op_tex_store_sample,
                    h_uav_ms,
                    tid_x,
                    c0,
                    undef_i,
                    r2,
                    r1,
                    q_sel,
                    cf_one,
                    c_mask,
                    c2,
                ],
            ),
            // SM6.7 TextureStoreSample on RWTexture2DMSArray (slice = 1, sample = 1)
            mk_call(
                None,
                0,
                "dx.op.textureStoreSample.f32",
                vec![
                    op_tex_store_sample,
                    h_uav_ms_arr,
                    tid_x,
                    c0,
                    c1,
                    r1,
                    r2,
                    q_sel,
                    cf_one,
                    c_mask,
                    c1,
                ],
            ),
            IrInstruction::Ret { val: None },
        ];

        let mut module = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func)
            .expect("lower SM6.7 QuadVote + Writable MSAA UAVs");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid raw SPIR-V for SM6.7 QuadVote + Writable MSAA UAVs");
        let (opt_words, _) = crate::spv_opt::optimize_spirv_with_stats(words.clone())
            .expect("optimize SM6.7 QuadVote + Writable MSAA UAVs");
        validate_spirv(&opt_words)
            .expect("valid opt SPIR-V for SM6.7 QuadVote + Writable MSAA UAVs");
        let (opt_words2, _) = crate::spv_opt::optimize_spirv_with_stats(opt_words.clone())
            .expect("optimize pass 2 SM6.7 QuadVote + Writable MSAA UAVs");
        assert_eq!(opt_words, opt_words2, "spv_opt must be idempotent");

        // Validate against external Khronos spirv-val if installed
        let spv_val = std::env::var("SPIRV_VAL_BIN")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                let known = std::path::PathBuf::from(
                    r"D:\AnotherLayer-cache\wsl-test-apps\w110_701\apps\spirv-tools\spirv-val.exe",
                );
                known.is_file().then_some(known)
            });
        if let Some(val_bin) = spv_val {
            for (tag, spv) in [("pre", &words), ("post", &opt_words)] {
                let mut spv_path = std::env::temp_dir();
                spv_path.push(format!(
                    "al_entry841_sm67_{}_{}.spv",
                    std::process::id(),
                    tag
                ));
                let mut bytes = Vec::with_capacity(spv.len() * 4);
                for &w in spv {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                std::fs::write(&spv_path, &bytes).expect("write temp spv");
                let out = std::process::Command::new(&val_bin)
                    .arg("--target-env")
                    .arg("vulkan1.3")
                    .arg(&spv_path)
                    .output()
                    .expect("run spirv-val");
                let _ = std::fs::remove_file(&spv_path);
                assert!(
                    out.status.success(),
                    "spirv-val failed for SM6.7 QuadVote + Writable MSAA UAV ({tag}):\n{}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }

        let insts = decode_spv_insts(&opt_words);
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_CAPABILITY && ops.first() == Some(&CAP_STORAGE_IMAGE_MULTISAMPLE)
            }),
            "expected StorageImageMultisample capability for RWTexture2DMS"
        );
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_IMAGE_MS_ARRAY)),
            "expected ImageMSArray capability for RWTexture2DMSArray"
        );
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_CAPABILITY && ops.first() == Some(&CAP_GROUP_NON_UNIFORM_QUAD)
            }),
            "expected GroupNonUniformQuad capability for SM6.7 QuadVote"
        );
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_IMAGE_READ && ops.get(4) == Some(&IMAGE_OPERAND_SAMPLE)
            }),
            "expected OpImageRead with Sample operand for RWTexture2DMS"
        );
        assert!(
            insts.iter().any(|(op, ops)| {
                *op == OP_IMAGE_WRITE && ops.get(3) == Some(&IMAGE_OPERAND_SAMPLE)
            }),
            "expected OpImageWrite with Sample operand for SM6.7 TextureStoreSample"
        );
        assert!(
            insts
                .iter()
                .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_QUAD_SWAP),
            "expected OpGroupNonUniformQuadSwap for SM6.7 QuadVote"
        );
    }
}
