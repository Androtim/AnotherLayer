mod sm66_dxr_tests {
use super::*;

fn build_sm66_all_heap_types_dxbc(non_uniform: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..23)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[24]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2, 2]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.CBufRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Dimensions");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2]); // 9
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResourceProperties");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 11: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 12: createHandleFromHeap
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 10]); // 13: annotateHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2, 1]); // 14: sample
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2, 2, 2, 2, 2, 2, 2]); // 15: textureLoad
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 1, 1, 1, 1, 4]); // 16: textureStore
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 9, 2, 5, 2]); // 17: getDimensions
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 5, 2, 2, 4, 2]); // 18: rawBufferLoad / bufferLoad
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 4, 2]); // 19: rawBufferStore
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 5, 2, 2, 2, 2, 2]); // 20: atomicBinOp
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 5, 2, 2, 2, 2, 2]); // 21: atomicCompareExchange
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 2, 5, 2]); // 22: cbufferLoadLegacy
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 5, 2]); // 23: cbufferLoad (scalar)
    w.end_subblock(4, tb);

    // Module functions (value IDs 0..=12)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 0, 0]); // 0: main
    for i in 12..=23u64 {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[i, 0, 1, 0]);
    }
    // 1: createHandleFromHeap
    // 2: annotateHandle
    // 3: sample
    // 4: textureLoad
    // 5: textureStore
    // 6: getDimensions
    // 7: rawBufferLoad
    // 8: rawBufferStore
    // 9: atomicBinOp
    // 10: atomicCompareExchange
    // 11: cbufferLoadLegacy
    // 12: cbufferLoad

    // Value symbol table
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "main"),
        (1, "dx.op.createHandleFromHeap"),
        (2, "dx.op.annotateHandle"),
        (3, "dx.op.sample"),
        (4, "dx.op.textureLoad"),
        (5, "dx.op.textureStore"),
        (6, "dx.op.getDimensions"),
        (7, "dx.op.rawBufferLoad"),
        (8, "dx.op.rawBufferStore"),
        (9, "dx.op.atomicBinOp"),
        (10, "dx.op.atomicCompareExchange"),
        (11, "dx.op.cbufferLoadLegacy"),
        (12, "dx.op.cbufferLoad"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    // Metadata block
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 13: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 14: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 15: i32 4 (numthreads/tag)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 16: i32 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 17: i32 1
    w.end_subblock(4, mcb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // md 2: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: cs 6.6
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[11, 0]); // md 5: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // md 6: tag 4 (numthreads)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // md 7: 8
    w.write_unabbrev(4, METADATA_VALUE, &[2, 17]); // md 8: 1
    w.write_unabbrev(4, METADATA_NODE, &[8, 8, 9]); // md 9: {8, 8, 1}
    w.write_unabbrev(4, METADATA_NODE, &[7, 10]); // md 10: props
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 0, 11]); // md 11: ep
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[11]);
    w.end_subblock(4, mdb);

    // Function block for main (global values are 0..=17, so function locals start at 18)
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_op_heap = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_CREATE_HANDLE_FROM_HEAP))]); // 18
    let c_op_ann = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_ANNOTATE_HANDLE))]); // 19
    let c_op_sample = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_SAMPLE))]); // 20
    let c_op_tload = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_TEXTURE_LOAD))]); // 21
    let c_op_tstore = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_TEXTURE_STORE))]); // 22
    let c_op_dims = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_GET_DIMENSIONS))]); // 23
    let c_op_rbload = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_RAW_BUFFER_LOAD))]); // 24
    let c_op_rbstore = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_RAW_BUFFER_STORE))]); // 25
    let c_op_abin = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_ATOMIC_BINOP))]); // 26
    let c_op_acas = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_ATOMIC_CMP_XCHG))]); // 27
    let c_op_cbl = 28usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_CBUFFER_LOAD_LEGACY))]); // 28
    let c_op_cb = 29usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_CBUFFER_LOAD))]); // 29
    let c_i0 = 30usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 30
    let c_i1 = 31usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 31
    let c_i2 = 32usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 32
    let c_i4 = 33usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 33
    let c_i16 = 34usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 34
    let c_w0_rwtex = 35usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(2 | DXIL_RP_FLAG_IS_UAV))]); // 35
    let c_w0_sbuf = 36usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(12)]); // 36
    let c_w0_rwsbuf = 37usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(12 | DXIL_RP_FLAG_IS_UAV))]); // 37
    let c_w0_bab = 38usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]); // 38
    let c_w0_rwbab = 39usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(11 | DXIL_RP_FLAG_IS_UAV))]); // 39
    let c_w0_cb = 40usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(13)]); // 40
    let c_w0_smp = 41usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(14)]); // 41
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_b0 = 42usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 42: i1 0
    let c_b1 = 43usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 43: i1 1
    let c_nu = 44usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(non_uniform))]); // 44
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let c_f05 = 45usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 45
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    let c_i8_15 = 46usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // 46: mask 0xF
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[10]);
    let p_tex = 47usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_i2 as u64, c_i0 as u64]); // 47
    let p_rwtex = 48usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_w0_rwtex as u64, c_i0 as u64]); // 48
    let p_sbuf = 49usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_w0_sbuf as u64, c_i16 as u64]); // 49
    let p_rwsbuf = 50usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_w0_rwsbuf as u64, c_i16 as u64]); // 50
    let p_bab = 51usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_w0_bab as u64, c_i0 as u64]); // 51
    let p_rwbab = 52usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_w0_rwbab as u64, c_i0 as u64]); // 52
    let p_cb = 53usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_w0_cb as u64, c_i0 as u64]); // 53
    let p_smp = 54usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_w0_smp as u64, c_i0 as u64]); // 54
    w.end_subblock(4, fcb);

    let mut cur = 55usize;
    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };
    let emit_call =
        |w: &mut BitcodeWriter, cur: &mut usize, has_ret: bool, callee: usize, args: &[usize]| {
            let mut ops = vec![0u64, 0, rel(*cur, callee)];
            for &a in args {
                ops.push(rel(*cur, a));
            }
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
            let id = *cur;
            if has_ret {
                *cur += 1;
            }
            id
        };

    // Create + annotate all 8 resource types
    let raw_tex = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i0, c_b0, c_nu]);
    let h_tex = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, raw_tex, p_tex]);
    let raw_rwtex = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i1, c_b0, c_nu]);
    let h_rwtex = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, raw_rwtex, p_rwtex]);
    let raw_sbuf = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i2, c_b0, c_nu]);
    let h_sbuf = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, raw_sbuf, p_sbuf]);
    let raw_rwsbuf = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i4, c_b0, c_nu]);
    let h_rwsbuf = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, raw_rwsbuf, p_rwsbuf]);
    let raw_bab = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i0, c_b0, c_nu]);
    let h_bab = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, raw_bab, p_bab]);
    let raw_rwbab = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i1, c_b0, c_nu]);
    let h_rwbab = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, raw_rwbab, p_rwbab]);
    let raw_cb = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i2, c_b0, c_nu]);
    let h_cb = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, raw_cb, p_cb]);
    let raw_smp = emit_call(&mut w, &mut cur, true, 1, &[c_op_heap, c_i0, c_b1, c_nu]);
    let h_smp = emit_call(&mut w, &mut cur, true, 2, &[c_op_ann, raw_smp, p_smp]);

    // Use every single one (and keep all results live across optimize_spirv!)
    let s = emit_call(
        &mut w,
        &mut cur,
        true,
        3,
        &[
            c_op_sample, h_tex, h_smp, c_f05, c_f05, c_f05, c_f05, c_i0, c_i0, c_i0, c_f05,
        ],
    );
    let s_x = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, s), 0]);
    cur += 1;
    let tl = emit_call(
        &mut w,
        &mut cur,
        true,
        4,
        &[
            c_op_tload, h_rwtex, c_i0, c_i0, c_i0, c_i0, c_i0, c_i0, c_i0,
        ],
    );
    let tl_x = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, tl), 0]);
    cur += 1;
    let d_rwtex = emit_call(&mut w, &mut cur, true, 6, &[c_op_dims, h_rwtex, c_i0]);
    let d_rwtex_x = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, d_rwtex), 0]);
    cur += 1;
    let d_sbuf = emit_call(&mut w, &mut cur, true, 6, &[c_op_dims, h_sbuf, c_i0]);
    let d_sbuf_x = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, d_sbuf), 0]);
    cur += 1;
    let d_bab = emit_call(&mut w, &mut cur, true, 6, &[c_op_dims, h_bab, c_i0]);
    let d_bab_x = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, d_bab), 0]);
    cur += 1;
    let _rbl_sbuf = emit_call(&mut w, &mut cur, true, 7, &[c_op_rbload, h_sbuf, c_i0, c_i4, c_i8_15, c_i4]);
    let _rbl_bab = emit_call(&mut w, &mut cur, true, 7, &[c_op_rbload, h_bab, c_i4, c_i0, c_i8_15, c_i4]);
    let _abin = emit_call(&mut w, &mut cur, true, 9, &[c_op_abin, h_rwsbuf, c_i0, c_i0, c_i4, c_i0, c_i1]);
    let _acas = emit_call(&mut w, &mut cur, true, 10, &[c_op_acas, h_rwbab, c_i0, c_i0, c_i0, c_i1, c_i2]);
    let cbl = emit_call(&mut w, &mut cur, true, 11, &[c_op_cbl, h_cb, c_i0]);
    let cbl_x = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, cbl), 0]);
    cur += 1;
    let cb_scalar = emit_call(&mut w, &mut cur, true, 12, &[c_op_cb, h_cb, c_i4]);
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        8,
        &[
            c_op_rbstore, h_rwsbuf, c_i0, c_i0, d_rwtex_x, d_sbuf_x, d_bab_x, c_i4, c_i8_15, c_i4,
        ],
    );
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        8,
        &[
            c_op_rbstore, h_rwbab, c_i4, c_i0, c_i1, c_i2, c_i0, c_i4, c_i8_15, c_i4,
        ],
    );
    let _ = emit_call(
        &mut w,
        &mut cur,
        false,
        5,
        &[
            c_op_tstore, h_rwtex, c_i0, c_i0, c_i0, s_x, tl_x, cbl_x, cb_scalar, c_i8_15,
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn entry282_sm66_dynamic_resources_all_8_heap_types_uniform_and_non_uniform() {
    for non_uniform in [false, true] {
        let dxbc = build_sm66_all_heap_types_dxbc(non_uniform);
        let (compiled, _) = compile_dxil_to_spirv(
            &dxbc,
            if non_uniform {
                "sm66_all8_nu_cs"
            } else {
                "sm66_all8_uniform_cs"
            },
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect("compile SM 6.6 all-8-heap-types DXIL");
        validate_spirv(&compiled.spirv.words).expect("validate SM 6.6 SPIR-V 1.5");
        assert!(compiled.spirv.validation.uses_bindless_descriptors);

        // Verify all 4 Set 0 bindless bindings are reflected (80, 81, 82, 83)
        let mut binding_nums: Vec<u32> = compiled
            .bindings
            .iter()
            .map(|b| b.spirv_binding)
            .collect();
        binding_nums.sort_unstable();
        for expected in [
            SPIRV_BINDING_BINDLESS_TEX_ARRAY,
            SPIRV_BINDING_BINDLESS_BUF_ARRAY,
            SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY,
            SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY,
        ] {
            assert!(
                binding_nums.contains(&expected),
                "missing expected bindless binding {expected} in {binding_nums:?}"
            );
        }

        let insts = decode_spv_insts(&compiled.spirv.words);
        let caps: Vec<u32> = insts
            .iter()
            .filter(|(op, _)| *op == OP_CAPABILITY)
            .map(|(_, ops)| ops[0])
            .collect();
        assert!(caps.contains(&CAP_RUNTIME_DESCRIPTOR_ARRAY));
        assert!(caps.contains(&CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING));
        assert!(caps.contains(&CAP_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING));
        assert!(caps.contains(&CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING));
        assert!(caps.contains(&CAP_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING));

        let nu_decs = insts
            .iter()
            .filter(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_NON_UNIFORM))
            .count();
        if non_uniform {
            assert!(caps.contains(&CAP_SHADER_NON_UNIFORM));
            assert!(caps.contains(&CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
            assert!(caps.contains(&CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
            assert!(caps.contains(&CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
            assert!(caps.contains(&CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
            assert!(
                nu_decs >= 10,
                "expected NonUniform decorations across all mixed heap accesses, got {nu_decs}"
            );
        } else {
            assert!(!caps.contains(&CAP_SHADER_NON_UNIFORM));
            assert!(!caps.contains(&CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
            assert!(!caps.contains(&CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
            assert!(!caps.contains(&CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
            assert!(!caps.contains(&CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
            assert_eq!(nu_decs, 0);
        }

        // Verify real SPIR-V instructions emitted for RWTexture2D, buffers, atomics, sample
        assert!(insts.iter().any(|(op, _)| *op == OP_IMAGE_WRITE));
        assert!(insts.iter().any(|(op, _)| *op == OP_IMAGE_READ));
        assert!(insts.iter().any(|(op, _)| *op == OP_IMAGE_QUERY_SIZE));
        assert!(insts.iter().any(|(op, _)| *op == OP_ARRAY_LENGTH));
        assert!(insts.iter().any(|(op, _)| *op == OP_ATOMIC_COMPARE_EXCHANGE));
        assert!(insts.iter().any(|(op, _)| *op == OP_SAMPLED_IMAGE));
    }
}

fn build_dxr_lib_6_6_all_6_stages_container() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..26)
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[27]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Attrib");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.CallData");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 8
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 9: ptr Payload
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 10: ptr Attrib
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[8, 0]); // 11: ptr CallData
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 12: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 9]); // 13: void (Payload*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 9, 10]); // 14: void (Payload*, Attrib*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 11]); // 15: void (CallData*)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 2, 2, 4]); // 16: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 17: i32 (i32)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 3]); // 18: i32 (i32, i8)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 3]); // 19: f32 (i32, i8)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2]); // 20: f32 (i32)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 3]); // 21: f32 (i32, i32, i8) -> ObjectToWorld/WorldToObject
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 9]); // 22: traceRay
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 2, 1, 2, 10]); // 23: reportHit
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2]); // 24: ignoreHit / acceptHitAndEndSearch
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 11]); // 25: callShader
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 0]); // 26: f32*
    w.end_subblock(4, tb);

    // Defined functions (0..=5)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 0, 0]); // 0: MyRayGen
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 0, 0]); // 1: MyMiss
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 0, 0]); // 2: MyClosestHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 0, 0]); // 3: MyAnyHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 0, 0]); // 4: MyIntersection
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 0, 0]); // 5: MyCallable

    // Intrinsic declarations (6..=17)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 6: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 7: rt_u32_query (InstanceID/Index/Prim/Geo/HitKind/RayFlags)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 8: dispatch_rays_query
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 1, 0]); // 9: ray_vec3_query
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[20, 0, 1, 0]); // 10: ray_t_query
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[21, 0, 1, 0]); // 11: matrix3x4_query
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[22, 0, 1, 0]); // 12: traceRay
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[23, 0, 1, 0]); // 13: reportHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[24, 0, 1, 0]); // 14: ignoreHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[24, 0, 1, 0]); // 15: acceptHitAndEndSearch
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[25, 0, 1, 0]); // 16: callShader
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[21, 0, 1, 0]); // 17: worldToObject

    // Constants (global value IDs 18..=45)
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    let c_0 = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_1 = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_6 = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]);
    let c_7 = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]);
    let c_8 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]);
    let c_9 = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]);
    let c_10 = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]);
    let c_11 = 25usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(11)]);
    let c_12 = 26usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(12)]);
    let c_op_create = 27usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_CREATE_HANDLE))]);
    let c_op_iid = 28usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_INSTANCE_ID))]);
    let c_op_iidx = 29usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_INSTANCE_INDEX))]);
    let c_op_hk = 30usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_HIT_KIND))]);
    let c_op_rf = 31usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_RAY_FLAGS))]);
    let c_op_dri = 32usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_DISPATCH_RAYS_INDEX))]);
    let c_op_drd = 33usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_DISPATCH_RAYS_DIMENSIONS))]);
    let c_op_wro = 34usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_WORLD_RAY_ORIGIN))]);
    let c_op_wrd = 35usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_WORLD_RAY_DIRECTION))]);
    let c_op_oro = 36usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_OBJECT_RAY_ORIGIN))]);
    let c_op_ord = 37usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_OBJECT_RAY_DIRECTION))]);
    let c_op_o2w = 38usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_OBJECT_TO_WORLD))]);
    let c_op_w2o = 39usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_WORLD_TO_OBJECT))]);
    let c_op_tmin = 40usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_RAY_TMIN))]);
    let c_op_tcur = 41usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_RAY_TCURRENT))]);
    let c_op_ign = 42usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_IGNORE_HIT))]);
    let c_op_acc = 43usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_ACCEPT_HIT_AND_END_SEARCH))]);
    let c_op_trace = 44usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_TRACE_RAY))]);
    let c_op_rep = 45usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_REPORT_HIT))]);
    let c_op_call = 46usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_CALL_SHADER))]);
    let c_op_prim = 47usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_PRIMITIVE_INDEX))]);
    let c_op_geo = 48usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(DXOP_GEOMETRY_INDEX))]);
    let c_16 = 49usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // RTAccelerationStructure shape
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    let c_i8_0 = 50usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_i8_1 = 51usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    let c_b0 = 52usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    let c_f1 = 53usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]);
    let c_f0 = 54usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]);
    w.end_subblock(4, cb);
    let base_local = 55usize;

    // Value symbol table
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [
        (0u64, "MyRayGen"),
        (1, "MyMiss"),
        (2, "MyClosestHit"),
        (3, "MyAnyHit"),
        (4, "MyIntersection"),
        (5, "MyCallable"),
        (6, "dx.op.createHandle"),
        (7, "dx.op.instanceID"),
        (8, "dx.op.dispatchRaysIndex"),
        (9, "dx.op.worldRayOrigin"),
        (10, "dx.op.rayTMin"),
        (11, "dx.op.objectToWorld3x4"),
        (12, "dx.op.traceRay"),
        (13, "dx.op.reportHit"),
        (14, "dx.op.ignoreHit"),
        (15, "dx.op.acceptHitAndEndSearch"),
        (16, "dx.op.callShader"),
        (17, "dx.op.worldToObject3x4"),
    ] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    // Metadata
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "lib"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_6 as u64]); // md 1: 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_6 as u64]); // md 2: 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: lib_6_6

    // TLAS SRV t0 in !dx.resources (shape=16)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_0 as u64]); // md 4: i32 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_1 as u64]); // md 5: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_16 as u64]); // md 6: i32 16
    w.write_unabbrev(4, METADATA_NODE, &[5, 0, 0, 5, 5, 6, 7]); // md 7: tlas t0
    w.write_unabbrev(4, METADATA_NODE, &[8]); // md 8: srvs
    w.write_unabbrev(4, METADATA_NODE, &[9, 0, 0, 0]); // md 9: resources

    // kDxilShaderKindTag = 8
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_8 as u64]); // md 10: tag 8
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_7 as u64]); // md 11: RayGen (7)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_11 as u64]); // md 12: Miss (11)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_10 as u64]); // md 13: ClosestHit (10)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_9 as u64]); // md 14: AnyHit (9)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_8 as u64]); // md 15: Intersection (8)
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_12 as u64]); // md 16: Callable (12)

    // Props nodes (md 17..22)
    w.write_unabbrev(4, METADATA_NODE, &[11, 12]); // md 17
    w.write_unabbrev(4, METADATA_NODE, &[11, 13]); // md 18
    w.write_unabbrev(4, METADATA_NODE, &[11, 14]); // md 19
    w.write_unabbrev(4, METADATA_NODE, &[11, 15]); // md 20
    w.write_unabbrev(4, METADATA_NODE, &[11, 16]); // md 21
    w.write_unabbrev(4, METADATA_NODE, &[11, 17]); // md 22

    // Function metadata refs (md 23..28)
    w.write_unabbrev(4, METADATA_VALUE, &[12, 0]); // md 23: MyRayGen
    w.write_unabbrev(4, METADATA_VALUE, &[13, 1]); // md 24: MyMiss
    w.write_unabbrev(4, METADATA_VALUE, &[14, 2]); // md 25: MyClosestHit
    w.write_unabbrev(4, METADATA_VALUE, &[14, 3]); // md 26: MyAnyHit
    w.write_unabbrev(4, METADATA_VALUE, &[12, 4]); // md 27: MyIntersection
    w.write_unabbrev(4, METADATA_VALUE, &[15, 5]); // md 28: MyCallable

    // Entry point name strings (md 29..34)
    write_str_rec(&mut w, 4, METADATA_STRING, "\x01?MyRayGen@@YAXXZ"); // md 29
    write_str_rec(&mut w, 4, METADATA_STRING, "MyMiss"); // md 30
    write_str_rec(&mut w, 4, METADATA_STRING, "MyClosestHit"); // md 31
    write_str_rec(&mut w, 4, METADATA_STRING, "MyAnyHit"); // md 32
    write_str_rec(&mut w, 4, METADATA_STRING, "MyIntersection"); // md 33
    write_str_rec(&mut w, 4, METADATA_STRING, "MyCallable"); // md 34

    // Entry point tuples (md 35..40)
    w.write_unabbrev(4, METADATA_NODE, &[24, 30, 0, 10, 18]); // md 35
    w.write_unabbrev(4, METADATA_NODE, &[25, 31, 0, 0, 19]); // md 36
    w.write_unabbrev(4, METADATA_NODE, &[26, 32, 0, 0, 20]); // md 37
    w.write_unabbrev(4, METADATA_NODE, &[27, 33, 0, 0, 21]); // md 38
    w.write_unabbrev(4, METADATA_NODE, &[28, 34, 0, 0, 22]); // md 39
    w.write_unabbrev(4, METADATA_NODE, &[29, 35, 0, 0, 23]); // md 40

    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[9]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[35, 36, 37, 38, 39, 40]);
    w.end_subblock(4, mdb);

    let rel = |c: usize, t: usize| -> u64 { (c - t) as u64 };

    // 0: MyRayGen: DispatchRaysIndex/Dim + TraceRay + CallShader
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut cur = base_local;
        let payload = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[6, 2, c_1 as u64, 0]);
        cur += 1;
        let call_data = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[8, 2, c_1 as u64, 0]);
        cur += 1;
        let tlas = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 6), rel(cur, c_op_create), rel(cur, c_0), rel(cur, c_0), rel(cur, c_0), rel(cur, c_b0)],
        );
        cur += 1;
        let _idx = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 8), rel(cur, c_op_dri), rel(cur, c_i8_0)]);
        cur += 1;
        let _dim = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 8), rel(cur, c_op_drd), rel(cur, c_i8_0)]);
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0, 0, rel(cur, 12), rel(cur, c_op_trace), rel(cur, tlas), rel(cur, c_0),
                rel(cur, c_1), rel(cur, c_0), rel(cur, c_1), rel(cur, c_0),
                rel(cur, c_f0), rel(cur, c_f0), rel(cur, c_f0), rel(cur, c_f0),
                rel(cur, c_f0), rel(cur, c_f0), rel(cur, c_f1), rel(cur, c_f1),
                rel(cur, payload),
            ],
        );
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 16), rel(cur, c_op_call), rel(cur, c_0), rel(cur, call_data)],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 1: MyMiss: WorldRayOrigin/Dir, RayTMin/TCurrent, RayFlags
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        for (cur, (callee, op, extra)) in (base_local + 1..).zip([
            (9usize, c_op_wro, Some(c_i8_0)),
            (9, c_op_wrd, Some(c_i8_1)),
            (10, c_op_tmin, None),
            (10, c_op_tcur, None),
            (7, c_op_rf, None),
        ]) {
            if let Some(e) = extra {
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, callee), rel(cur, op), rel(cur, e)]);
            } else {
                w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, callee), rel(cur, op)]);
            }
        }
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 2: MyClosestHit: InstanceID, InstanceIndex, PrimitiveIndex, GeometryIndex, HitKind, RayFlags, ObjectRayOrigin/Dir, ObjectToWorld3x4, WorldToObject3x4
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut cur = base_local + 2; // arg0=payload, arg1=attrib
        for op in [c_op_iid, c_op_iidx, c_op_prim, c_op_geo, c_op_hk, c_op_rf] {
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 7), rel(cur, op)]);
            cur += 1;
        }
        for op in [c_op_oro, c_op_ord] {
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 9), rel(cur, op), rel(cur, c_i8_0)]);
            cur += 1;
        }
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 11), rel(cur, c_op_o2w), rel(cur, c_0), rel(cur, c_i8_0)]);
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 17), rel(cur, c_op_w2o), rel(cur, c_0), rel(cur, c_i8_0)]);
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 3: MyAnyHit: conditional IgnoreHit & AcceptHitAndEndSearch across 4 blocks
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[4]);
        let mut cur = base_local + 2; // arg0=payload, arg1=attrib
        let hk = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 7), rel(cur, c_op_hk)]);
        cur += 1;
        let cmp = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(cur, hk), rel(cur, c_0), 32]); // ICMP_EQ
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(cur, cmp)]);
        // bb 1: IgnoreHit
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 14), rel(cur, c_op_ign)]);
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        // bb 2: AcceptHitAndEndSearch
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 15), rel(cur, c_op_acc)]);
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        // bb 3: fallthrough merge (unreachable in simple branch, kept for valid CFG)
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 4: MyIntersection: ObjectRayOrigin/Dir, RayTMin/TCurrent, ReportHit
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let mut cur = base_local;
        let attr = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[7, 2, c_1 as u64, 0]);
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 9), rel(cur, c_op_oro), rel(cur, c_i8_0)]);
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 9), rel(cur, c_op_ord), rel(cur, c_i8_0)]);
        cur += 1;
        let _tmin = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 10), rel(cur, c_op_tmin)]);
        cur += 1;
        let tcur = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 10), rel(cur, c_op_tcur)]);
        cur += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(cur, 13), rel(cur, c_op_rep), rel(cur, tcur), rel(cur, c_0), rel(cur, attr)],
        );
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    // 5: MyCallable: IncomingCallableDataKHR parameter
    {
        let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
        w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
        let arg0 = base_local;
        let cur = base_local + 1;
        let gep = cur;
        w.write_unabbrev(4, FUNC_CODE_INST_GEP, &[rel(cur, arg0), rel(cur, c_0), rel(cur, c_0)]);
        let cur = cur + 1;
        w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(cur, gep), rel(cur, c_f1), 0, 0]);
        w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        w.end_subblock(4, fb);
    }

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn entry282_dxr_lib_6_6_all_6_stages_and_system_values_validate() {
    let dxbc = build_dxr_lib_6_6_all_6_stages_container();
    let entries = inspect_dxil_library_entries(&dxbc).expect("inspect lib_6_6 entries");
    assert_eq!(entries.len(), 6, "expected all 6 DXR stages, got {entries:?}");
    let expected_stages = [
        ("MyRayGen", ShaderStage::RayGeneration),
        ("MyMiss", ShaderStage::Miss),
        ("MyClosestHit", ShaderStage::ClosestHit),
        ("MyAnyHit", ShaderStage::AnyHit),
        ("MyIntersection", ShaderStage::Intersection),
        ("MyCallable", ShaderStage::Callable),
    ];
    for (name, st) in expected_stages {
        assert!(
            entries.iter().any(|e| e.export_name == name && e.stage == st),
            "missing export {name} ({st:?}) in {entries:?}"
        );
    }

    let no_local = BTreeMap::new();
    let compile = |name: &str| {
        let (c, _) = compile_dxil_library_entry_to_spirv(
            &dxbc,
            name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .unwrap_or_else(|e| panic!("compile DXR export {name}: {e}"));
        validate_spirv(&c.spirv.words).unwrap_or_else(|e| panic!("validate {name}: {e}"));
        c
    };

    // RayGen: RayGenerationKHR + OpTraceRayKHR + OpExecuteCallableKHR + RayPayloadKHR + CallableDataKHR + LaunchID/LaunchSize
    let rg = compile("MyRayGen");
    let rg_i = decode_spv_insts(&rg.spirv.words);
    assert!(rg_i.iter().any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_RAY_GENERATION_KHR)));
    assert!(
        rg_i.iter().any(|(op, _)| *op == OP_TRACE_RAY_KHR),
        "MyRayGen missing OP_TRACE_RAY_KHR; bindings={:?}, insts={:?}",
        rg.bindings,
        rg_i.iter().map(|(op, _)| *op).collect::<Vec<_>>()
    );
    assert!(rg_i.iter().any(|(op, _)| *op == OP_EXECUTE_CALLABLE_KHR));
    assert!(rg_i.iter().any(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&SC_RAY_PAYLOAD_KHR)));
    assert!(rg_i.iter().any(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&SC_CALLABLE_DATA_KHR)));
    assert!(rg_i.iter().any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_BUILTIN) && ops.get(2) == Some(&BUILTIN_LAUNCH_ID_KHR)));
    assert!(rg_i.iter().any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_BUILTIN) && ops.get(2) == Some(&BUILTIN_LAUNCH_SIZE_KHR)));

    // Miss: MissKHR + IncomingRayPayloadKHR + WorldRayOrigin/Dir + RayTMin/Max + IncomingRayFlags
    let ms = compile("MyMiss");
    let ms_i = decode_spv_insts(&ms.spirv.words);
    assert!(ms_i.iter().any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_MISS_KHR)));
    assert!(ms_i.iter().any(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&SC_INCOMING_RAY_PAYLOAD_KHR)));
    for bi in [
        BUILTIN_WORLD_RAY_ORIGIN_KHR,
        BUILTIN_WORLD_RAY_DIRECTION_KHR,
        BUILTIN_RAY_TMIN_KHR,
        BUILTIN_RAY_TMAX_KHR,
        BUILTIN_INCOMING_RAY_FLAGS_KHR,
    ] {
        assert!(
            ms_i.iter().any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_BUILTIN) && ops.get(2) == Some(&bi)),
            "Miss missing builtin {bi}"
        );
    }

    // ClosestHit: all instance/primitive/geometry/hit/matrix builtins + HitAttributeKHR + IncomingRayPayloadKHR
    let ch = compile("MyClosestHit");
    let ch_i = decode_spv_insts(&ch.spirv.words);
    assert!(ch_i.iter().any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_CLOSEST_HIT_KHR)));
    assert!(ch_i.iter().any(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&SC_INCOMING_RAY_PAYLOAD_KHR)));
    assert!(ch_i.iter().any(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&SC_HIT_ATTRIBUTE_KHR)));
    for bi in [
        BUILTIN_INSTANCE_CUSTOM_INDEX_KHR,
        BUILTIN_INSTANCE_ID,
        BUILTIN_PRIMITIVE_ID,
        BUILTIN_RAY_GEOMETRY_INDEX_KHR,
        BUILTIN_HIT_KIND_KHR,
        BUILTIN_INCOMING_RAY_FLAGS_KHR,
        BUILTIN_OBJECT_RAY_ORIGIN_KHR,
        BUILTIN_OBJECT_RAY_DIRECTION_KHR,
        BUILTIN_OBJECT_TO_WORLD_KHR,
        BUILTIN_WORLD_TO_OBJECT_KHR,
    ] {
        assert!(
            ch_i.iter().any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_BUILTIN) && ops.get(2) == Some(&bi)),
            "ClosestHit missing builtin {bi}"
        );
    }

    // AnyHit: AnyHitKHR + OpIgnoreIntersectionKHR + OpTerminateRayKHR
    let ah = compile("MyAnyHit");
    let ah_i = decode_spv_insts(&ah.spirv.words);
    assert!(ah_i.iter().any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_ANY_HIT_KHR)));
    assert!(ah_i.iter().any(|(op, _)| *op == OP_IGNORE_INTERSECTION_KHR));
    assert!(ah_i.iter().any(|(op, _)| *op == OP_TERMINATE_RAY_KHR));

    // Intersection: IntersectionKHR + OpReportIntersectionKHR + HitAttributeKHR
    let is_c = compile("MyIntersection");
    let is_i = decode_spv_insts(&is_c.spirv.words);
    assert!(is_i.iter().any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_INTERSECTION_KHR)));
    assert!(is_i.iter().any(|(op, _)| *op == OP_REPORT_INTERSECTION_KHR));
    assert!(is_i.iter().any(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&SC_HIT_ATTRIBUTE_KHR)));

    // Callable: CallableKHR + IncomingCallableDataKHR (NOT IncomingRayPayloadKHR!)
    let cb = compile("MyCallable");
    let cb_i = decode_spv_insts(&cb.spirv.words);
    assert!(cb_i.iter().any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_CALLABLE_KHR)));
    assert!(cb_i.iter().any(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&SC_INCOMING_CALLABLE_DATA_KHR)));
    assert!(!cb_i.iter().any(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&SC_INCOMING_RAY_PAYLOAD_KHR)));
}

#[test]
fn entry282_spirv_validator_rejects_misplaced_anyhit_terminators_and_bad_callable() {
    let mut spv = SpvEmitter::new();
    spv.cap(CAP_SHADER);
    spv.cap(CAP_RAY_TRACING_KHR);
    spv.ext("SPV_KHR_ray_tracing");
    SpvEmitter::inst(&mut spv.memory_model, OP_MEMORY_MODEL, &[0, 1]);
    let t_void = spv.alloc();
    let t_fn = spv.alloc();
    let main_id = spv.alloc();
    let lbl = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_VOID, &[t_void]);
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_FUNCTION, &[t_fn, t_void]);
    let mut ep = vec![EXEC_MODEL_CLOSEST_HIT_KHR, main_id];
    ep.extend(encode_spv_str("main"));
    SpvEmitter::inst(&mut spv.entry_points, OP_ENTRY_POINT, &ep);
    SpvEmitter::inst(&mut spv.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
    SpvEmitter::inst(&mut spv.body, OP_LABEL, &[lbl]);
    SpvEmitter::inst(&mut spv.body, OP_IGNORE_INTERSECTION_KHR, &[]);
    SpvEmitter::inst(&mut spv.body, OP_FUNCTION_END, &[]);
    let words = spv.finish();
    assert!(
        validate_spirv(&words).is_err(),
        "validator must reject OpIgnoreIntersectionKHR in ClosestHitKHR"
    );

    let mut spv2 = SpvEmitter::new();
    spv2.cap(CAP_SHADER);
    spv2.cap(CAP_RAY_TRACING_KHR);
    spv2.ext("SPV_KHR_ray_tracing");
    SpvEmitter::inst(&mut spv2.memory_model, OP_MEMORY_MODEL, &[0, 1]);
    let t_void = spv2.alloc();
    let t_fn = spv2.alloc();
    let main_id = spv2.alloc();
    let lbl = spv2.alloc();
    SpvEmitter::inst(&mut spv2.types_globals, OP_TYPE_VOID, &[t_void]);
    SpvEmitter::inst(&mut spv2.types_globals, OP_TYPE_FUNCTION, &[t_fn, t_void]);
    let mut ep = vec![EXEC_MODEL_RAY_GENERATION_KHR, main_id];
    ep.extend(encode_spv_str("main"));
    SpvEmitter::inst(&mut spv2.entry_points, OP_ENTRY_POINT, &ep);
    SpvEmitter::inst(&mut spv2.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
    SpvEmitter::inst(&mut spv2.body, OP_LABEL, &[lbl]);
    SpvEmitter::inst(&mut spv2.body, OP_EXECUTE_CALLABLE_KHR, &[main_id]);
    SpvEmitter::inst(&mut spv2.body, OP_RETURN, &[]);
    SpvEmitter::inst(&mut spv2.body, OP_FUNCTION_END, &[]);
    let words2 = spv2.finish();
    assert!(
        validate_spirv(&words2).is_err(),
        "validator must reject OpExecuteCallableKHR with wrong operand count"
    );
}

#[test]
fn entry282_unannotated_heap_texture_store_infers_storage_image() {
    let mut values = Vec::new();
    let c_op_heap = values.len();
    values.push(LlvmValue { ty: 2, name: None, kind: LlvmValueKind::Constant { ty: 2, val: LlvmConstant::Int(u64::from(DXOP_CREATE_HANDLE_FROM_HEAP)) } });
    let c_op_tstore = values.len();
    values.push(LlvmValue { ty: 2, name: None, kind: LlvmValueKind::Constant { ty: 2, val: LlvmConstant::Int(u64::from(DXOP_TEXTURE_STORE)) } });
    let c_0 = values.len();
    values.push(LlvmValue { ty: 2, name: None, kind: LlvmValueKind::Constant { ty: 2, val: LlvmConstant::Int(0) } });
    let c_b0 = values.len();
    values.push(LlvmValue { ty: 3, name: None, kind: LlvmValueKind::Constant { ty: 3, val: LlvmConstant::Int(0) } });
    let c_b1 = values.len();
    values.push(LlvmValue { ty: 3, name: None, kind: LlvmValueKind::Constant { ty: 3, val: LlvmConstant::Int(1) } });
    let c_f1 = values.len();
    values.push(LlvmValue { ty: 1, name: None, kind: LlvmValueKind::Constant { ty: 1, val: LlvmConstant::FloatBits(1.0f32.to_bits()) } });
    let h_res = values.len();
    values.push(LlvmValue { ty: 5, name: None, kind: LlvmValueKind::Inst { ty: 5 } });

    let entry = ParsedFunction {
        fn_val_id: 0,
        fn_ty: 0,
        name: "main".to_owned(),
        values,
        blocks: vec![vec![
            IrInstruction::Call {
                res_id: Some(h_res),
                ret_ty: 5,
                callee_id: 0,
                callee_name: "dx.op.createHandleFromHeap".to_owned(),
                args: vec![c_op_heap, c_0, c_b0, c_b1],
            },
            IrInstruction::Call {
                res_id: None,
                ret_ty: 0,
                callee_id: 0,
                callee_name: "dx.op.textureStore".to_owned(),
                args: vec![c_op_tstore, h_res, c_0, c_0, c_0, c_f1, c_f1, c_f1, c_f1, c_0],
            },
            IrInstruction::Ret { val: None },
        ]],
    };
    let info = detect_bindless_usage_in_func(Some(&entry));
    assert!(info.uses_storage_img);
    assert!(info.non_uniform_storage_img);
    assert!(!info.uses_tex);
}

#[test]
fn entry333_bindless_rt_accel_struct_and_phi_select_cbuf_storage_img_hardening() {
    let mk_int = |ty: usize, v: u64| LlvmValue {
        ty,
        name: None,
        kind: LlvmValueKind::Constant {
            ty,
            val: LlvmConstant::Int(v),
        },
    };
    let mk_props = |w0_id: usize, w1_id: usize| LlvmValue {
        ty: 10,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 10,
            val: LlvmConstant::Aggregate(vec![w0_id, w1_id]),
        },
    };

    // Case 1: ResourceKind::RTAccelerationStructure (16) must not be classified as Texture.
    let mut vals_as = vec![
        mk_int(2, u64::from(DXOP_CREATE_HANDLE_FROM_HEAP)), // 0
        mk_int(2, u64::from(DXOP_ANNOTATE_HANDLE)),         // 1
        mk_int(2, 0),                                       // 2
        mk_int(2, 16),                                      // 3: RTAccelerationStructure
        mk_int(3, 0),                                       // 4: i1 0
        mk_int(3, 1),                                       // 5: i1 1 (non-uniform)
    ];
    vals_as.push(mk_props(3, 2)); // 6
    let h_raw = vals_as.len();
    vals_as.push(LlvmValue { ty: 5, name: None, kind: LlvmValueKind::Inst { ty: 5 } });
    let h_ann = vals_as.len();
    vals_as.push(LlvmValue { ty: 5, name: None, kind: LlvmValueKind::Inst { ty: 5 } });
    assert_eq!(
        BindlessHeapResKind::from_resource_properties_word0(16),
        BindlessHeapResKind::AccelerationStructure
    );
    let fn_as = ParsedFunction {
        fn_val_id: 0,
        fn_ty: 0,
        name: "as_only".to_owned(),
        values: vals_as,
        blocks: vec![vec![
            IrInstruction::Call {
                res_id: Some(h_raw),
                ret_ty: 5,
                callee_id: 0,
                callee_name: "dx.op.createHandleFromHeap".to_owned(),
                args: vec![0, 2, 4, 5],
            },
            IrInstruction::Call {
                res_id: Some(h_ann),
                ret_ty: 5,
                callee_id: 0,
                callee_name: "dx.op.annotateHandle".to_owned(),
                args: vec![1, h_raw, 6],
            },
            IrInstruction::Ret { val: None },
        ]],
    };
    let info_as = detect_bindless_usage_in_func(Some(&fn_as));
    assert!(!info_as.uses_tex);
    assert!(!info_as.non_uniform_tex_or_smp);

    // Case 2: Out-of-order annotateHandle + Phi/Select merge preserves non-uniform flag and
    // getDimensions(cbuf) / atomicBinOp(storageImage) route to the right descriptor arrays.
    let mut vals = vec![
        mk_int(2, u64::from(DXOP_CREATE_HANDLE_FROM_HEAP)), // 0
        mk_int(2, u64::from(DXOP_ANNOTATE_HANDLE)),         // 1
        mk_int(2, u64::from(DXOP_GET_DIMENSIONS)),          // 2
        mk_int(2, u64::from(DXOP_ATOMIC_BINOP)),            // 3
        mk_int(2, 0),                                       // 4
        mk_int(2, 13),                                      // 5: CBuffer
        mk_int(2, u64::from(2 | DXIL_RP_FLAG_IS_UAV)),      // 6: RWTexture2D
        mk_int(3, 0),                                       // 7: i1 0 (uniform)
        mk_int(3, 1),                                       // 8: i1 1 (non-uniform)
    ];
    vals.push(mk_props(5, 4)); // 9: cbuf props
    vals.push(mk_props(6, 4)); // 10: rwtex props
    let h_u_cb = vals.len();
    vals.push(LlvmValue { ty: 5, name: None, kind: LlvmValueKind::Inst { ty: 5 } });
    let h_nu_cb = vals.len();
    vals.push(LlvmValue { ty: 5, name: None, kind: LlvmValueKind::Inst { ty: 5 } });
    let h_sel_cb = vals.len();
    vals.push(LlvmValue { ty: 5, name: None, kind: LlvmValueKind::Inst { ty: 5 } });
    let h_ann_cb = vals.len();
    vals.push(LlvmValue { ty: 5, name: None, kind: LlvmValueKind::Inst { ty: 5 } });
    let h_rw_raw = vals.len();
    vals.push(LlvmValue { ty: 5, name: None, kind: LlvmValueKind::Inst { ty: 5 } });
    let h_rw_phi = vals.len();
    vals.push(LlvmValue { ty: 5, name: None, kind: LlvmValueKind::Inst { ty: 5 } });
    let h_rw_ann = vals.len();
    vals.push(LlvmValue { ty: 5, name: None, kind: LlvmValueKind::Inst { ty: 5 } });

    let fn_mixed = ParsedFunction {
        fn_val_id: 0,
        fn_ty: 0,
        name: "mixed_cfg".to_owned(),
        values: vals,
        blocks: vec![
            // Deliberately place annotateHandle in block 0 before definitions in block 1.
            vec![
                IrInstruction::Call {
                    res_id: Some(h_ann_cb),
                    ret_ty: 5,
                    callee_id: 0,
                    callee_name: "dx.op.annotateHandle".to_owned(),
                    args: vec![1, h_sel_cb, 9],
                },
                IrInstruction::Call {
                    res_id: None,
                    ret_ty: 0,
                    callee_id: 0,
                    callee_name: "dx.op.getDimensions".to_owned(),
                    args: vec![2, h_ann_cb, 4],
                },
                IrInstruction::Call {
                    res_id: Some(h_rw_ann),
                    ret_ty: 5,
                    callee_id: 0,
                    callee_name: "dx.op.annotateHandle".to_owned(),
                    args: vec![1, h_rw_phi, 10],
                },
                IrInstruction::Call {
                    res_id: None,
                    ret_ty: 0,
                    callee_id: 0,
                    callee_name: "dx.op.atomicBinOp".to_owned(),
                    args: vec![3, h_rw_ann, 4, 4, 4, 4, 4],
                },
                IrInstruction::Ret { val: None },
            ],
            vec![
                IrInstruction::Call {
                    res_id: Some(h_u_cb),
                    ret_ty: 5,
                    callee_id: 0,
                    callee_name: "dx.op.createHandleFromHeap".to_owned(),
                    args: vec![0, 4, 7, 7],
                },
                IrInstruction::Call {
                    res_id: Some(h_nu_cb),
                    ret_ty: 5,
                    callee_id: 0,
                    callee_name: "dx.op.createHandleFromHeap".to_owned(),
                    args: vec![0, 4, 7, 8],
                },
                IrInstruction::Select {
                    res_id: h_sel_cb,
                    ty: 5,
                    cond: 8,
                    t_val: h_u_cb,
                    f_val: h_nu_cb,
                },
                IrInstruction::Call {
                    res_id: Some(h_rw_raw),
                    ret_ty: 5,
                    callee_id: 0,
                    callee_name: "dx.op.createHandleFromHeap".to_owned(),
                    args: vec![0, 4, 7, 8],
                },
                IrInstruction::Phi {
                    res_id: h_rw_phi,
                    ty: 5,
                    incoming: vec![(h_rw_raw, 1)],
                },
                IrInstruction::Ret { val: None },
            ],
        ],
    };
    let info_mixed = detect_bindless_usage_in_func(Some(&fn_mixed));
    assert!(info_mixed.uses_cbuf);
    assert!(info_mixed.non_uniform_cbuf);
    assert!(info_mixed.uses_buf);
    assert!(info_mixed.non_uniform_buf);
    assert!(info_mixed.uses_storage_img);
    assert!(info_mixed.non_uniform_storage_img);
    assert!(!info_mixed.uses_tex);
}

#[test]
fn entry333_ray_query_all_17_getters_survive_spv_opt_and_trace_ray_validation() {
    let mut spv = SpvEmitter::new();
    spv.cap(CAP_SHADER);
    spv.cap(CAP_RAY_QUERY_KHR);
    spv.ext("SPV_KHR_ray_query");
    SpvEmitter::inst(&mut spv.memory_model, OP_MEMORY_MODEL, &[0, 1]);
    let t_void = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_VOID, &[t_void]);
    let t_bool = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_BOOL, &[t_bool]);
    let t_u32 = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_INT, &[t_u32, 32, 0]);
    let t_f32 = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_FLOAT, &[t_f32, 32]);
    let t_v2f32 = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_VECTOR, &[t_v2f32, t_f32, 2]);
    let t_v3f32 = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_VECTOR, &[t_v3f32, t_f32, 3]);
    let t_mat4x3 = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_MATRIX, &[t_mat4x3, t_v3f32, 4]);
    let t_rq = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_RAY_QUERY_KHR, &[t_rq]);
    let t_as = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_ACCELERATION_STRUCTURE_KHR, &[t_as]);
    let ptr_as = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_POINTER, &[ptr_as, SC_UNIFORM_CONSTANT, t_as]);
    let v_as = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_VARIABLE, &[ptr_as, v_as, SC_UNIFORM_CONSTANT]);
    spv.dec(v_as, DEC_DESCRIPTOR_SET, &[0]);
    spv.dec(v_as, DEC_BINDING, &[0]);

    let t_arr = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_RUNTIME_ARRAY, &[t_arr, t_u32]);
    spv.dec(t_arr, DEC_ARRAY_STRIDE, &[4]);
    let t_ssbo = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_STRUCT, &[t_ssbo, t_arr]);
    spv.dec(t_ssbo, DEC_BLOCK, &[]);
    spv.member_dec(t_ssbo, 0, DEC_OFFSET, &[0]);
    let ptr_ssbo = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_POINTER, &[ptr_ssbo, SC_STORAGE_BUFFER, t_ssbo]);
    let ptr_ssbo_u32 = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_POINTER, &[ptr_ssbo_u32, SC_STORAGE_BUFFER, t_u32]);
    let v_out = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_VARIABLE, &[ptr_ssbo, v_out, SC_STORAGE_BUFFER]);
    spv.dec(v_out, DEC_DESCRIPTOR_SET, &[0]);
    spv.dec(v_out, DEC_BINDING, &[1]);

    let ptr_rq = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_POINTER, &[ptr_rq, SC_FUNCTION, t_rq]);
    let c0 = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_CONSTANT, &[t_u32, c0, 0]);
    let c1 = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_CONSTANT, &[t_u32, c1, 1]);
    let c_ff = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_CONSTANT, &[t_u32, c_ff, 0xFF]);
    let c_f0 = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_CONSTANT, &[t_f32, c_f0, 0.0f32.to_bits()]);
    let c_f1 = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_CONSTANT, &[t_f32, c_f1, 1.0f32.to_bits()]);
    let c_v3_z = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_CONSTANT_COMPOSITE, &[t_v3f32, c_v3_z, c_f0, c_f0, c_f1]);
    let t_fn = spv.alloc();
    SpvEmitter::inst(&mut spv.types_globals, OP_TYPE_FUNCTION, &[t_fn, t_void]);

    let main_id = spv.alloc();
    let entry_lbl = spv.alloc();
    let rq_var = spv.alloc();
    SpvEmitter::inst(&mut spv.entry_points, OP_ENTRY_POINT, &[EXEC_MODEL_GL_COMPUTE, main_id, u32::from_le_bytes(*b"main"), 0, v_as, v_out]);
    SpvEmitter::inst(&mut spv.exec_modes, OP_EXECUTION_MODE, &[main_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
    SpvEmitter::inst(&mut spv.body, OP_FUNCTION, &[t_void, main_id, 0, t_fn]);
    SpvEmitter::inst(&mut spv.body, OP_LABEL, &[entry_lbl]);
    SpvEmitter::inst(&mut spv.body, OP_VARIABLE, &[ptr_rq, rq_var, SC_FUNCTION]);
    let as_val = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_LOAD, &[t_as, as_val, v_as]);
    SpvEmitter::inst(&mut spv.body, OP_RAY_QUERY_INITIALIZE_KHR, &[rq_var, as_val, c0, c_ff, c_v3_z, c_f0, c_v3_z, c_f1]);
    let _proc = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_RAY_QUERY_PROCEED_KHR, &[t_bool, _proc, rq_var]);

    // Call all 17 OpRayQueryGet*KHR opcodes (6016..=6032) and accumulate into SSBO word 0.
    let mut acc = c0;
    let mut add_u32 = |spv: &mut SpvEmitter, v: u32| {
        let next = spv.alloc();
        SpvEmitter::inst(&mut spv.body, OP_I_ADD, &[t_u32, next, acc, v]);
        acc = next;
    };
    let r_tmin = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_RAY_QUERY_GET_RAY_TMIN_KHR, &[t_f32, r_tmin, rq_var]);
    let r_tmin_u = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_BITCAST, &[t_u32, r_tmin_u, r_tmin]);
    add_u32(&mut spv, r_tmin_u);
    let r_flags = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_RAY_QUERY_GET_RAY_FLAGS_KHR, &[t_u32, r_flags, rq_var]);
    add_u32(&mut spv, r_flags);
    let r_t = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_RAY_QUERY_GET_INTERSECTION_T_KHR, &[t_f32, r_t, rq_var, c1]);
    let r_t_u = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_BITCAST, &[t_u32, r_t_u, r_t]);
    add_u32(&mut spv, r_t_u);
    for op in [
        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
    ] {
        let r = spv.alloc();
        SpvEmitter::inst(&mut spv.body, op, &[t_u32, r, rq_var, c1]);
        add_u32(&mut spv, r);
    }
    let r_bary = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR, &[t_v2f32, r_bary, rq_var, c1]);
    let r_bary_x = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_COMPOSITE_EXTRACT, &[t_f32, r_bary_x, r_bary, 0]);
    let r_bary_u = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_BITCAST, &[t_u32, r_bary_u, r_bary_x]);
    add_u32(&mut spv, r_bary_u);
    let r_ff = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR, &[t_bool, r_ff, rq_var, c1]);
    let r_ff_u = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_SELECT, &[t_u32, r_ff_u, r_ff, c1, c0]);
    add_u32(&mut spv, r_ff_u);
    let r_aabb = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR, &[t_bool, r_aabb, rq_var]);
    let r_aabb_u = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_SELECT, &[t_u32, r_aabb_u, r_aabb, c1, c0]);
    add_u32(&mut spv, r_aabb_u);
    for (op, has_isec) in [
        (OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR, true),
        (OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR, true),
        (OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR, false),
        (OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR, false),
    ] {
        let rv = spv.alloc();
        if has_isec {
            SpvEmitter::inst(&mut spv.body, op, &[t_v3f32, rv, rq_var, c1]);
        } else {
            SpvEmitter::inst(&mut spv.body, op, &[t_v3f32, rv, rq_var]);
        }
        let rs = spv.alloc();
        SpvEmitter::inst(&mut spv.body, OP_COMPOSITE_EXTRACT, &[t_f32, rs, rv, 0]);
        let ru = spv.alloc();
        SpvEmitter::inst(&mut spv.body, OP_BITCAST, &[t_u32, ru, rs]);
        add_u32(&mut spv, ru);
    }
    for op in [
        OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR,
    ] {
        let rm = spv.alloc();
        SpvEmitter::inst(&mut spv.body, op, &[t_mat4x3, rm, rq_var, c1]);
        let rs = spv.alloc();
        SpvEmitter::inst(&mut spv.body, OP_COMPOSITE_EXTRACT, &[t_f32, rs, rm, 0, 0]);
        let ru = spv.alloc();
        SpvEmitter::inst(&mut spv.body, OP_BITCAST, &[t_u32, ru, rs]);
        add_u32(&mut spv, ru);
    }
    SpvEmitter::inst(&mut spv.body, OP_RAY_QUERY_TERMINATE_KHR, &[rq_var]);
    let out_ptr = spv.alloc();
    SpvEmitter::inst(&mut spv.body, OP_ACCESS_CHAIN, &[ptr_ssbo_u32, out_ptr, v_out, c0, c0]);
    SpvEmitter::inst(&mut spv.body, OP_STORE, &[out_ptr, acc]);
    SpvEmitter::inst(&mut spv.body, OP_RETURN, &[]);
    SpvEmitter::inst(&mut spv.body, OP_FUNCTION_END, &[]);

    let words = spv.finish();
    validate_spirv(&words).expect("pre-opt all-17 RayQuery getters SPIR-V");
    let (opt, _stats) = crate::spv_opt::optimize_spirv_with_stats(words)
        .expect("spv_opt must handle all 17 RayQuery getters");
    validate_spirv(&opt).expect("post-opt all-17 RayQuery getters SPIR-V");
    let opt_insts = decode_spv_insts(&opt);
    for op in 6016u16..=6032u16 {
        assert!(
            opt_insts.iter().any(|(o, _)| *o == op),
            "expected RayQuery getter opcode {op} to survive spv_opt"
        );
    }
    assert!(opt_insts.iter().any(|(o, _)| *o == OP_RAY_QUERY_TERMINATE_KHR));

    // Validate OpTraceRayKHR operand count check (reject 10 operands instead of 11).
    let mut bad_tr = SpvEmitter::new();
    bad_tr.cap(CAP_SHADER);
    bad_tr.cap(CAP_RAY_TRACING_KHR);
    bad_tr.ext("SPV_KHR_ray_tracing");
    let v = bad_tr.alloc();
    SpvEmitter::inst(&mut bad_tr.types_globals, OP_TYPE_VOID, &[v]);
    let u = bad_tr.alloc();
    SpvEmitter::inst(&mut bad_tr.types_globals, OP_TYPE_INT, &[u, 32, 0]);
    let c = bad_tr.alloc();
    SpvEmitter::inst(&mut bad_tr.types_globals, OP_CONSTANT, &[u, c, 0]);
    let tf = bad_tr.alloc();
    SpvEmitter::inst(&mut bad_tr.types_globals, OP_TYPE_FUNCTION, &[tf, v]);
    let fn_id = bad_tr.alloc();
    let lb = bad_tr.alloc();
    SpvEmitter::inst(&mut bad_tr.entry_points, OP_ENTRY_POINT, &[EXEC_MODEL_RAY_GENERATION_KHR, fn_id, u32::from_le_bytes(*b"main"), 0]);
    SpvEmitter::inst(&mut bad_tr.body, OP_FUNCTION, &[v, fn_id, 0, tf]);
    SpvEmitter::inst(&mut bad_tr.body, OP_LABEL, &[lb]);
    SpvEmitter::inst(&mut bad_tr.body, OP_TRACE_RAY_KHR, &[c, c, c, c, c, c, c, c, c, c]);
    SpvEmitter::inst(&mut bad_tr.body, OP_RETURN, &[]);
    SpvEmitter::inst(&mut bad_tr.body, OP_FUNCTION_END, &[]);
    assert!(validate_spirv(&bad_tr.finish()).is_err());

    // Validate OpReportIntersectionKHR operand count check (reject 3 operands instead of 4).
    let mut bad_ri = SpvEmitter::new();
    bad_ri.cap(CAP_SHADER);
    bad_ri.cap(CAP_RAY_TRACING_KHR);
    bad_ri.ext("SPV_KHR_ray_tracing");
    let v = bad_ri.alloc();
    SpvEmitter::inst(&mut bad_ri.types_globals, OP_TYPE_VOID, &[v]);
    let b = bad_ri.alloc();
    SpvEmitter::inst(&mut bad_ri.types_globals, OP_TYPE_BOOL, &[b]);
    let r = bad_ri.alloc();
    let tf = bad_ri.alloc();
    SpvEmitter::inst(&mut bad_ri.types_globals, OP_TYPE_FUNCTION, &[tf, v]);
    let fn_id = bad_ri.alloc();
    let lb = bad_ri.alloc();
    SpvEmitter::inst(&mut bad_ri.entry_points, OP_ENTRY_POINT, &[EXEC_MODEL_INTERSECTION_KHR, fn_id, u32::from_le_bytes(*b"main"), 0]);
    SpvEmitter::inst(&mut bad_ri.body, OP_FUNCTION, &[v, fn_id, 0, tf]);
    SpvEmitter::inst(&mut bad_ri.body, OP_LABEL, &[lb]);
    SpvEmitter::inst(&mut bad_ri.body, OP_REPORT_INTERSECTION_KHR, &[b, r, b]);
    SpvEmitter::inst(&mut bad_ri.body, OP_RETURN, &[]);
    SpvEmitter::inst(&mut bad_ri.body, OP_FUNCTION_END, &[]);
    assert!(validate_spirv(&bad_ri.finish()).is_err());
}

fn build_dxr_lib_6_5_stage_guard_container(
    entry_name: &str,
    entry_kind: i64,
    op_code: i64,
    op_kind: u8, // 0=void(), 1=reportHit, 2=callShader, 3=traceRay
) -> Vec<u8> {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types:
    // 0: void, 1: f32, 2: i32, 3: i1, 4: i8
    // 5: dx.types.Handle { i8 }
    // 6: struct.Attr { f32, f32 }
    // 7: Attr* (addr 0)
    // 8: void ()
    // 9: void (i32) -- ignoreHit / acceptHitAndEndSearch
    // 10: i1 (i32, f32, i32, Attr*) -- reportHit
    // 11: void (i32, i32, Attr*) -- callShader
    // 12: void (i32, Handle, i32, i32, i32, i32, i32, f32, f32, f32, f32, f32, f32, f32, f32, Attr*) -- traceRay
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[13]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.Attr");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1]); // 6
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2, 1, 2, 7]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 7]); // 11
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 5, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 7],
    ); // 12
    w.end_subblock(4, tb);

    // Module functions: 0=entry, 1=dx.op callee
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]);
    let (callee_ty, callee_name) = match op_kind {
        0 => (
            9u64,
            if op_code == i64::from(DXOP_IGNORE_HIT) {
                "dx.op.ignoreHit"
            } else {
                "dx.op.acceptHitAndEndSearch"
            },
        ),
        1 => (10, "dx.op.reportHit.struct.Attr"),
        2 => (11, "dx.op.callShader.struct.Attr"),
        _ => (12, "dx.op.traceRay.struct.Attr"),
    };
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[callee_ty, 0, 1, 0]);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, name) in [(0u64, entry_name), (1, callee_name)] {
        let mut ops = vec![id];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, 1, &ops);
    }
    w.end_subblock(4, vst);

    // Constants (values 2..=9)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(op_code)]); // 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(entry_kind)]); // 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5 (sm major 6)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 6 (sm minor 5)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 7 (kDxilShaderKindTag = 8)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x3F80_0000]); // 8 (1.0f)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]); // Handle
    w.write_unabbrev(4, CST_CODE_NULL, &[]); // 9
    w.end_subblock(4, mcb);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "lib"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 5]); // md 1: 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 6]); // md 2: 5
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: ("lib", 6, 5)
    w.write_unabbrev(4, METADATA_VALUE, &[8, 0]); // md 4: fn entry
    write_str_rec(&mut w, 4, METADATA_STRING, entry_name); // md 5
    w.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // md 6: kDxilShaderKindTag (8)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 4]); // md 7: entry_kind
    w.write_unabbrev(4, METADATA_NODE, &[7, 8]); // md 8: (8, entry_kind)
    w.write_unabbrev(4, METADATA_NODE, &[5, 6, 0, 0, 9]); // md 9: entry tuple
    w.write_unabbrev(4, METADATA_NODE, &[10]); // md 10: entry list
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[9]);
    w.end_subblock(4, mdb);

    // Function body (locals start at 10)
    let base = 10usize;
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = base;
    match op_kind {
        0 => {
            w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 1), rel(cur, 2)]);
            w.write_unabbrev(4, FUNC_CODE_INST_UNREACHABLE, &[]);
        }
        1 => {
            let attr = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[7, 2, 3, 4]);
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 1), rel(cur, 2), rel(cur, 8), rel(cur, 3), rel(cur, attr)],
            );
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        }
        2 => {
            let data = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[7, 2, 3, 4]);
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 1), rel(cur, 2), rel(cur, 3), rel(cur, data)],
            );
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        }
        _ => {
            let payload = cur;
            w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[7, 2, 3, 4]);
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 1),
                    rel(cur, 2),
                    rel(cur, 9),
                    rel(cur, 3),
                    rel(cur, 3),
                    rel(cur, 3),
                    rel(cur, 3),
                    rel(cur, 3),
                    rel(cur, 8),
                    rel(cur, 8),
                    rel(cur, 8),
                    rel(cur, 8),
                    rel(cur, 8),
                    rel(cur, 8),
                    rel(cur, 8),
                    rel(cur, 8),
                    rel(cur, payload),
                ],
            );
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        }
    }
    w.end_subblock(4, fb);

    w.end_subblock(2, mb);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 5, &bitcode);
    crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn entry417_binary_dxil_lib_6_5_all_6_dxr_stages_opt_and_iface_audit() {
    let dxbc = build_dxr_lib_6_6_all_6_stages_container();
    let no_local = BTreeMap::new();
    let cases = [
        ("MyRayGen", EXEC_MODEL_RAY_GENERATION_KHR),
        ("MyMiss", EXEC_MODEL_MISS_KHR),
        ("MyClosestHit", EXEC_MODEL_CLOSEST_HIT_KHR),
        ("MyAnyHit", EXEC_MODEL_ANY_HIT_KHR),
        ("MyIntersection", EXEC_MODEL_INTERSECTION_KHR),
        ("MyCallable", EXEC_MODEL_CALLABLE_KHR),
    ];
    for (name, exec_model) in cases {
        let (compiled, _) = compile_dxil_library_entry_to_spirv(
            &dxbc,
            name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .unwrap_or_else(|e| panic!("entry417 compile {name}: {e}"));
        validate_spirv(&compiled.spirv.words)
            .unwrap_or_else(|e| panic!("entry417 pre-opt validate {name}: {e}"));

        let (opt1, _) = crate::spv_opt::optimize_spirv_with_stats(compiled.spirv.words.clone())
            .unwrap_or_else(|e| panic!("entry417 opt1 {name}: {e:?}"));
        validate_spirv(&opt1)
            .unwrap_or_else(|e| panic!("entry417 post-opt validate {name}: {e}"));

        let (opt2, _) = crate::spv_opt::optimize_spirv_with_stats(opt1.clone())
            .unwrap_or_else(|e| panic!("entry417 opt2 {name}: {e:?}"));
        validate_spirv(&opt2)
            .unwrap_or_else(|e| panic!("entry417 double-opt validate {name}: {e}"));
        assert_eq!(opt1, opt2, "entry417 spv_opt not idempotent for {name}");

        let insts = decode_spv_insts(&compiled.spirv.words);
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&exec_model)),
            "entry417 {name} missing expected execution model {exec_model}"
        );
        if name == "MyRayGen" || name == "MyIntersection" {
            assert!(
                !insts
                    .iter()
                    .any(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&SC_INCOMING_RAY_PAYLOAD_KHR)),
                "entry417 {name} must not emit IncomingRayPayloadKHR interface variable"
            );
        }
    }
}

#[test]
fn entry417_dxil_dxr_stage_guards_reject_wrong_stage() {
    let no_local = BTreeMap::new();
    let cases = [
        ("BadIgnoreHit", 10i64, i64::from(DXOP_IGNORE_HIT), 0u8, "ignoreHit"),
        ("BadAcceptHit", 11, i64::from(DXOP_ACCEPT_HIT_AND_END_SEARCH), 0, "acceptHitAndEndSearch"),
        ("BadReportHit", 10, i64::from(DXOP_REPORT_HIT), 1, "reportHit"),
        ("BadCallShader", 8, i64::from(DXOP_CALL_SHADER), 2, "callShader"),
        ("BadTraceRay", 9, i64::from(DXOP_TRACE_RAY), 3, "traceRay"),
    ];
    for (name, kind, opcode, op_kind, expected_msg) in cases {
        let dxbc = build_dxr_lib_6_5_stage_guard_container(name, kind, opcode, op_kind);
        let err = compile_dxil_library_entry_to_spirv(
            &dxbc,
            name,
            &no_local,
            WaveTarget::Wave32,
            None,
            (0x10DE, 0x2803, 1),
            None,
        )
        .expect_err(&format!("expected stage guard error for {name}"));
        let msg = err.to_string();
        assert!(
            msg.contains(expected_msg),
            "unexpected error for {name}: {msg}"
        );
    }
}

}
