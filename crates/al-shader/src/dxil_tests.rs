use super::*;
use crate::cache::LocalShaderCache;
use crate::dxbc::{compile_dxbc_to_spirv, lower_dxbc_to_spirv, parse_dxbc_container};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn lowers_sm6_dxil_vertex_pixel_and_compute_to_valid_spirv_1_5() {
    let vs_dxbc = build_m8_dxil_vertex_dxbc();
    let vs_c = parse_dxbc_container(&vs_dxbc).expect("parse DXIL VS");
    assert!(vs_c.dxil_info.is_some());
    let vs = lower_dxbc_to_spirv(&vs_c, "sm6_vs", WaveTarget::Wave32, None).expect("lower DXIL VS");
    assert_eq!(vs.stage, ShaderStage::Vertex);
    assert!(vs.has_dxil);
    assert_eq!(vs.spirv.words[0], SPIRV_MAGIC);
    assert_eq!(vs.spirv.words[1], SPIRV_VERSION_1_5);
    assert!(vs
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::ConstantBuffer && b.spirv_binding == 0));

    let ps_dxbc = build_m8_dxil_pixel_dxbc();
    let ps_c = parse_dxbc_container(&ps_dxbc).expect("parse DXIL PS");
    let ps = lower_dxbc_to_spirv(&ps_c, "sm6_ps", WaveTarget::Wave32, None).expect("lower DXIL PS");
    assert_eq!(ps.stage, ShaderStage::Fragment);
    assert!(ps.has_dxil);
    assert!(ps.spirv.validation.uses_image_sampling);
    assert!(ps
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::TextureSrv && b.spirv_binding == 16));
    assert!(ps
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::Sampler && b.spirv_binding == 48));

    let cs_dxbc = build_m8_dxil_compute_dxbc();
    let cs_c = parse_dxbc_container(&cs_dxbc).expect("parse DXIL CS");
    let cs = lower_dxbc_to_spirv(&cs_c, "sm6_cs", WaveTarget::Wave64, None).expect("lower DXIL CS");
    assert_eq!(cs.stage, ShaderStage::Compute);
    assert!(cs.has_dxil);
    assert_eq!(cs.workgroup_size, [8, 1, 1]);
    assert!(cs.spirv.validation.selection_merge_count >= 1);
    assert!(cs
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::StructuredSrv && b.spirv_binding == 16));
    assert!(cs
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::StructuredUav && b.spirv_binding == 64));
    assert!(cs
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::ConstantBuffer && b.spirv_binding == 0));
}

#[test]
fn dxil_lib_6_3_raytracing_entries_and_spirv_lowering_validate() {
    let dxbc = build_m10_dxil_raytracing_lib_dxbc();
    let entries = inspect_dxil_library_entries(&dxbc).expect("inspect lib_6_3 entries");
    assert_eq!(entries.len(), 3);
    assert!(entries
        .iter()
        .any(|e| e.export_name == "MyRaygenShader" && e.stage == ShaderStage::RayGeneration));
    assert!(entries
        .iter()
        .any(|e| e.export_name == "MyClosestHitShader" && e.stage == ShaderStage::ClosestHit));
    assert!(entries
        .iter()
        .any(|e| e.export_name == "MyMissShader" && e.stage == ShaderStage::Miss));

    let local_cbvs = BTreeMap::new();
    let (rg, _) = compile_dxil_library_entry_to_spirv(
        &dxbc,
        "MyRaygenShader",
        &local_cbvs,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile DXIL RayGeneration entry");
    assert_eq!(rg.stage, ShaderStage::RayGeneration);
    assert!(
        rg.bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::AccelerationStructure && b.spirv_binding == 16),
        "expected AccelerationStructure binding@16, got {:?}",
        rg.bindings
    );
    assert!(
        rg.bindings
            .iter()
            .any(|b| b.kind == DxbcBindingKind::StorageImage && b.spirv_binding == 64),
        "expected StorageImage binding@64, got {:?}",
        rg.bindings
    );
    let rg_insts = decode_spv_insts(&rg.spirv.words);
    assert!(rg_insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[CAP_RAY_TRACING_KHR]));
    assert!(rg_insts.iter().any(|(op, _)| *op == OP_TRACE_RAY_KHR));
    assert!(rg_insts.iter().any(|(op, _)| *op == OP_F_DIV));
    assert!(rg_insts.iter().any(|(op, _)| *op == OP_IMAGE_WRITE));

    let (ch, _) = compile_dxil_library_entry_to_spirv(
        &dxbc,
        "MyClosestHitShader",
        &local_cbvs,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile DXIL ClosestHit entry");
    assert_eq!(ch.stage, ShaderStage::ClosestHit);

    let (ms, _) = compile_dxil_library_entry_to_spirv(
        &dxbc,
        "MyMissShader",
        &local_cbvs,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile DXIL Miss entry");
    assert_eq!(ms.stage, ShaderStage::Miss);
}

#[test]
fn dxil_caches_in_alsc_v2_with_exact_reflection_on_warm_hit() {
    let uniq = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("al_dxil_alsc_{}_{}", std::process::id(), uniq));
    let cache = LocalShaderCache::new(&dir).expect("create temp ALSC v2");
    let cs_dxbc = build_m8_dxil_compute_dxbc();

    let (cold, art_cold) = compile_dxbc_to_spirv(
        &cs_dxbc,
        "dxil_cs_cache",
        WaveTarget::Wave32,
        Some(&cache),
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("cold DXIL compile");
    let cold_artifact = art_cold.expect("cold artifact");
    assert!(!cold_artifact.cache_hit);
    // The same DXIL bytes used to select a module with word-indexed raw accesses.
    let (_, old_key) =
        LocalShaderCache::compute_bytes_key(&crate::cache::ShaderCacheBytesKeyInput {
            source_tag: "DXBC-DXIL-V12",
            source_bytes: &cs_dxbc,
            wave_target: WaveTarget::Wave32,
            compiler_version: "al-shader-0.1.0-m14.210",
            device_vendor_id: 0x10DE,
            device_id: 0x2803,
            driver_version: 1,
        });
    assert_ne!(cold_artifact.key_hex, old_key);

    let (warm, art_warm) = compile_dxbc_to_spirv(
        &cs_dxbc,
        "dxil_cs_cache",
        WaveTarget::Wave32,
        Some(&cache),
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("warm DXIL reload");
    assert!(art_warm.expect("warm artifact").cache_hit);
    assert_eq!(cold.spirv.words, warm.spirv.words);
    assert_eq!(cold.bindings, warm.bindings);
    assert_eq!(cold.workgroup_size, [8, 1, 1]);
    assert_eq!(warm.workgroup_size, [8, 1, 1]);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn dxil_bitcode_blob_and_malformed_streams_are_handled_safely() {
    // Test Blob abbreviation roundtrip cleanly
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    w.write_abbrev_blob_def(4, u64::from(METADATA_STRING));
    w.write_abbrev_blob_record(4, 4, b"dxil-blob-ok");
    w.end_subblock(4, mdb);
    w.end_subblock(2, mb);
    let stream = w.finish();
    let blks = parse_bitcode_stream(&stream).expect("parse blob stream");
    let mut mds = Vec::new();
    let mut nmd = BTreeMap::new();
    if let BitcodeItem::Block(m) = &blks[0].items[0] {
        parse_metadata_block(m, &mut mds, &mut nmd).expect("parse metadata blob");
    }
    assert!(matches!(mds.first(), Some(MetadataItem::String(s)) if s == "dxil-blob-ok"));

    // Malformed cases: bad magic, truncated stream, OOB subblock words, unknown abbrev
    assert!(parse_bitcode_stream(&[0xDE, 0xAD, 0xBE, 0xEF]).is_err());
    assert!(parse_bitcode_stream(&stream[..8]).is_err());

    let mut bad_sublen = BitcodeWriter::new();
    bad_sublen.write_bits(u64::from(ENTER_SUBBLOCK), 2);
    bad_sublen.write_vbr(u64::from(MODULE_BLOCK_ID), 8);
    bad_sublen.write_vbr(4, 4);
    bad_sublen.align_32();
    let mut bad_bytes = bad_sublen.finish();
    bad_bytes.extend_from_slice(&0x0FFF_FFFFu32.to_le_bytes());
    assert!(parse_bitcode_stream(&bad_bytes).is_err());

    let mut bad_abbrev = BitcodeWriter::new();
    let mb2 = bad_abbrev.enter_subblock(2, MODULE_BLOCK_ID, 4);
    bad_abbrev.write_bits(12, 4); // undefined abbrev ID 12
    bad_abbrev.end_subblock(2, mb2);
    assert!(parse_bitcode_stream(&bad_abbrev.finish()).is_err());
}

#[test]
fn dxil_official_llvm37_encodings_binop_fmf_globalvar_sig_and_udiv_spirv() {
    // 1. decode_sign_rotated_vbr(1) must return i64::MIN per LLVM 3.7 bitcode spec.
    assert_eq!(decode_sign_rotated_vbr(0), 0);
    assert_eq!(decode_sign_rotated_vbr(1), i64::MIN);
    assert_eq!(decode_sign_rotated_vbr(2), 1);
    assert_eq!(decode_sign_rotated_vbr(3), -1);

    // 2. parse_dxil_sig_elem reads SemanticKind from field 3 (not InterpMode at field 5)
    //    and normalizes DXIL SemanticKind / CompType to DXBC D3D_NAME / component type.
    let values = vec![
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(0),
            },
        }, // 0: sig_id = 0
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(4),
            },
        }, // 1: DXIL CompType::I32 (4)
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(2),
            },
        }, // 2: DXIL SemanticKind::InstanceID (2)
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(1),
            },
        }, // 3: InterpMode::Constant (1) â€” must NOT be mistaken for SV_Position!
    ];
    let metadata = vec![
        MetadataItem::Value { ty: 0, val_id: 0 }, // 0: sig_id = 0
        MetadataItem::String("SV_InstanceID".to_owned()), // 1
        MetadataItem::Value { ty: 0, val_id: 1 }, // 2: comp_type = 4 (I32)
        MetadataItem::Value { ty: 0, val_id: 2 }, // 3: SemanticKind = 2 (InstanceID)
        MetadataItem::Node(vec![Some(0)]),        // 4: semantic_index = [0]
        MetadataItem::Value { ty: 0, val_id: 3 }, // 5: InterpMode = 1 (Constant)
        MetadataItem::Value { ty: 0, val_id: 3 }, // 6: rows = 1
        MetadataItem::Value { ty: 0, val_id: 3 }, // 7: cols = 1
        MetadataItem::Value { ty: 0, val_id: 0 }, // 8: start_row = 0
        MetadataItem::Value { ty: 0, val_id: 0 }, // 9: start_col = 0
        MetadataItem::Node(vec![
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
            Some(6),
            Some(7),
            Some(8),
            Some(9),
        ]), // 10: sig elem node
    ];
    let sig = parse_dxil_sig_elem(&metadata, &values, Some(10)).expect("sig elem");
    assert_eq!(sig.sys_val_kind, 8); // D3D_NAME_INSTANCE_ID
    assert_eq!(sig.comp_type, 2); // DXBC SINT32 (triggers Flat decoration)

    // 3. Hand-assembled LLVM 3.7 bitcode exercising:
    //    - MODULE_CODE_GLOBALVAR with explicitType=1 (`flags = 2 | (3 << 2)`) -> Pointer(f32, addrspace=3)
    //    - FUNC_CODE_INST_CALL with CALL_FMF (`cc_info = 1 << 17`) + extra FMF word before callee
    //    - Official DXIL opcodes: FAbs=6, Saturate=7, Sin=13, Sqrt=24
    //    - Official LLVM 3.7 BinaryOpcodes: 0=FAdd, 2=FMul, 3=UDiv (emits OpUDiv on unsigned t_u32)
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]); // relative value IDs

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 3: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1]); // 4: f32(i32, f32) [dx.op.unary.f32]
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5: %dx.types.Handle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 2, 2]); // 6: dummy
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 3]); // 7: float addrspace(3)*
    w.end_subblock(4, tb);

    // GlobalVar #0: explicitType = 1 (flags = 2 | (3 << 2) = 14) with pointee type 1 (f32)
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);
    // Function #1: main, Function #2: dx.op.unary.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[3, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 1, 0]);

    // Constants starting at val_id = 3:
    // 3: i32 6 (FAbs), 4: i32 13 (Sin), 5: i32 24 (Sqrt), 6: i32 10, 7: i32 3, 8: f32 2.0, 9: f32 4.0
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    for iv in [6i64, 13, 24, 10, 3] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.0f32.to_bits())]); // 8
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(4.0f32.to_bits())]); // 9
    w.end_subblock(4, cb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, sname) in [(1u64, "main"), (2, "dx.op.unary.f32")] {
        let mut ops = vec![vid];
        ops.extend(sname.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 10usize;
    let rel = |c: usize, id: usize| (c - id) as u64;
    // 10: load float from GlobalVar #0 (addrspace 3) so inputs are non-constant
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, 0), 1, 0, 0]);
    let gv_f = cur;
    cur += 1;
    // 11: fmul gv_f * 4.0 (LLVM 3.7 BINOP_MUL = 2)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, gv_f), rel(cur, 9), 2]);
    let prod = cur;
    cur += 1;
    // 12: fadd prod + 2.0 (LLVM 3.7 BINOP_ADD = 0)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, prod), rel(cur, 8), 0]);
    let sum = cur;
    cur += 1;
    // 13: cast fptoui gv_f -> i32 (op=3)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, gv_f), 2, 3]);
    let gv_u = cur;
    cur += 1;
    // 14: udiv gv_u / 3 (LLVM 3.7 BINOP_UDIV = 3)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, gv_u), rel(cur, 7), 3]);
    let udiv_v = cur;
    cur += 1;
    // 15: call dx.op.unary.f32(6=FAbs, sum) with CALL_FMF (cc_info = 1 << 17, fmf = 0x1F)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 1u64 << 17, 0x1F, rel(cur, 2), rel(cur, 3), rel(cur, sum)],
    );
    let abs_v = cur;
    cur += 1;
    // 16: call dx.op.unary.f32(13=Sin, abs_v) with CALL_FMF
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            1u64 << 17,
            0x1F,
            rel(cur, 2),
            rel(cur, 4),
            rel(cur, abs_v),
        ],
    );
    let sin_v = cur;
    cur += 1;
    // 17: call dx.op.unary.f32(24=Sqrt, sin_v)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 2), rel(cur, 5), rel(cur, sin_v)],
    );
    let sqrt_v = cur;
    cur += 1;
    // 18: uitofp udiv_v -> f32 (op=5)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(cur, udiv_v), 1, 5]);
    let udiv_f = cur;
    cur += 1;
    // 19: fadd sqrt_v + udiv_f
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, sqrt_v), rel(cur, udiv_f), 0],
    );
    let total = cur;
    cur += 1;
    // store total into GlobalVar #0 so all ops remain live
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_STORE,
        &[rel(cur, 0), rel(cur, total), 0, 0],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bc = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
    let container_bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let container = parse_dxbc_container(&container_bytes).expect("parse container");
    let parsed = parse_dxil_module(
        &bc,
        Some((ShaderStage::Compute, 6, 0)),
        &container.input_signature,
        &container.output_signature,
    )
    .expect("parse dxil module");

    // Verify GlobalVar #0 was wrapped in Pointer { pointee: 1 (Float), addr_space: 3 }.
    assert!(matches!(
        parsed.types.get(parsed.module_values[0].ty),
        Some(LlvmType::Pointer {
            pointee: 1,
            addr_space: 3
        })
    ));

    // Lower to SPIR-V and verify valid SPIR-V with OpFMul, OpFAdd, OpUDiv, FAbs, Sin, Sqrt.
    let lowered =
        lower_dxil_container_to_spirv(&container, "dxil_spec_audit", WaveTarget::Wave32, None)
            .expect("lower dxil to spirv");
    validate_spirv(&lowered.spirv.words).expect("valid SPIR-V 1.5");

    let mut saw_fmul = false;
    let mut saw_fadd = false;
    let mut saw_udiv = false;
    let mut saw_fabs = false;
    let mut saw_sin = false;
    let mut saw_sqrt = false;
    let mut idx = 5usize;
    while idx < lowered.spirv.words.len() {
        let hdr = lowered.spirv.words[idx];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        if op == OP_F_MUL {
            saw_fmul = true;
        } else if op == OP_F_ADD {
            saw_fadd = true;
        } else if op == OP_U_DIV {
            saw_udiv = true;
        } else if op == OP_EXT_INST && wc >= 5 {
            match lowered.spirv.words[idx + 4] {
                GLSL_F_ABS => saw_fabs = true,
                GLSL_SIN => saw_sin = true,
                GLSL_SQRT => saw_sqrt = true,
                _ => {}
            }
        }
        idx += wc.max(1);
    }
    assert!(saw_fmul && saw_fadd && saw_udiv && saw_fabs && saw_sin && saw_sqrt);
}

#[test]
fn dxil_sm66_bindless_descriptor_heap_and_compile_dxil_to_spirv_roundtrip() {
    // SM 6.6 Pixel Shader reading ResourceDescriptorHeap[idx] texture + buffer and SamplerDescriptorHeap[0].
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 4, 1]); // 8: storeOutput
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 9: createHandleFromHeap
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 5, 1, 1]); // 10: sample
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2, 2]); // 11: rawBufferLoad
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0 main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1 storeOutput
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2 createHandleFromHeap
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3 sample
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4 rawBufferLoad

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5: i32 6
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "main"),
        (1, "dx.op.storeOutput.f32"),
        (2, "dx.op.createHandleFromHeap"),
        (3, "dx.op.sample.f32"),
        (4, "dx.op.rawBufferLoad.f32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "ps"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 5]); // 1: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2: {"ps", 6, 6}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(218)]); // 6: CREATE_HANDLE_FROM_HEAP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 7: tex heap idx 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 8: buf heap idx 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 9: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(60)]); // 10: SAMPLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(139)]); // 11: RAW_BUFFER_LOAD
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 12: STORE_OUTPUT
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 13: i1 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 14: i1 1
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 15: f32 0.5
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 16: i8 0
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Inst 17: h_tex = call createHandleFromHeap(218, idx=2, sampler=0, nonUniform=1)
    let c = 17usize;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(c, 2),
            rel(c, 6),
            rel(c, 7),
            rel(c, 13),
            rel(c, 14),
        ],
    );
    // Inst 18: h_smp = call createHandleFromHeap(218, idx=0, sampler=1, nonUniform=1)
    let c = 18usize;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(c, 2),
            rel(c, 6),
            rel(c, 9),
            rel(c, 14),
            rel(c, 14),
        ],
    );
    // Inst 19: h_buf = call createHandleFromHeap(218, idx=3, sampler=0, nonUniform=1)
    let c = 19usize;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(c, 2),
            rel(c, 6),
            rel(c, 8),
            rel(c, 13),
            rel(c, 14),
        ],
    );
    // Inst 20: smp_ret = call sample(60, h_tex, h_smp, 0.5, 0.5)
    let c = 20usize;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(c, 3),
            rel(c, 10),
            rel(c, 17),
            rel(c, 18),
            rel(c, 15),
            rel(c, 15),
        ],
    );
    // Inst 21: buf_ret = call rawBufferLoad(139, h_buf, 0, 0)
    let c = 21usize;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(c, 4),
            rel(c, 11),
            rel(c, 19),
            rel(c, 9),
            rel(c, 9),
        ],
    );
    // Inst 22: extractval smp_ret, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(22, 20), 0]);
    // Inst 23: extractval buf_ret, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(23, 21), 0]);
    // Inst 24: fadd r22, r23
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(24, 22), rel(24, 23), 1]);
    // Inst 25: storeOutput(5, sig=0, row=0, col=0, val=24)
    let c = 25usize;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(c, 1),
            rel(c, 12),
            rel(c, 9),
            rel(c, 9),
            rel(c, 16),
            rel(c, 24),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    let raw_bitcode = w.finish();

    // Test raw bitcode auto-wrapping path in compile_dxil_to_spirv
    let (compiled_raw, _) = compile_dxil_to_spirv(
        &raw_bitcode,
        "sm66_bindless_ps_raw",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile raw SM6.6 bindless DXIL bitcode");
    assert!(compiled_raw.has_dxil);
    assert!(compiled_raw.spirv.validation.uses_bindless_descriptors);
    assert!(compiled_raw.bindings.iter().any(|b| {
        b.kind == DxbcBindingKind::BindlessTextureArray
            && b.spirv_binding == SPIRV_BINDING_BINDLESS_TEX_ARRAY
    }));
    assert!(compiled_raw.bindings.iter().any(|b| {
        b.kind == DxbcBindingKind::BindlessStorageBufferArray
            && b.spirv_binding == SPIRV_BINDING_BINDLESS_BUF_ARRAY
    }));
    assert!(compiled_raw.bindings.iter().any(|b| {
        b.kind == DxbcBindingKind::BindlessSamplerArray
            && b.spirv_binding == SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY
    }));

    // Also test DXBC-wrapped DXIL container path through compile_dxil_to_spirv
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 6, &raw_bitcode);
    let dxbc = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let (compiled_dxbc, _) = compile_dxil_to_spirv(
        &dxbc,
        "sm66_bindless_ps_dxbc",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile DXBC-wrapped SM6.6 bindless DXIL");
    assert_eq!(compiled_raw.spirv.words, compiled_dxbc.spirv.words);
}

#[test]
fn dxil_wave_intrinsics_read_lane_ballot_and_prefix_sum_emit_valid_spirv() {
    // Compute Shader (SM 6.0) invoking waveActiveBallot, waveReadLaneAt, wavePrefixOp (sum).
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_VECTOR, &[4, 1]); // 4: <4 x i32>
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 6: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 2]); // 7: <4 x i32>(i32, i1) ballot
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1]); // 8: i32(i32, i32, i32) readLaneAt
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 3, 2]); // 9: i32(i32, i32, i8, i1) prefixOp
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 2]); // 10: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 3]); // 11: rawBufferStore
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 0, 0]); // 0 cs_main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 1 waveActiveBallot
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 2 waveReadLaneAt
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3 wavePrefixOp
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4 createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 5 rawBufferStore

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 6: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 7: i32 32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 8: i32 1
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "cs_main"),
        (1, "dx.op.waveActiveBallot"),
        (2, "dx.op.waveReadLaneAt.i32"),
        (3, "dx.op.wavePrefixOp.i32"),
        (4, "dx.op.createHandle"),
        (5, "dx.op.rawBufferStore.i32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // 2: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // 3: i32 32
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 4: {"cs", 6, 1}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[4]);
    w.write_unabbrev(4, METADATA_NODE, &[4, 2, 2]); // 5: numthreads(32, 1, 1)
    w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0, 6]); // 6: entry tuple + tag? keep simple:
    let _ = 5;
    w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 7
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[7]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 9: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(116)]); // 10: WAVE_ACTIVE_BALLOT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(117)]); // 11: WAVE_READ_LANE_AT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(121)]); // 12: WAVE_PREFIX_OP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 13: RAW_BUFFER_STORE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 14: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 15: i32 4 (lane)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 16: i1 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 17: i1 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 18: i8 1 (UAV class)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 19: i8 0 (sum)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 20: i8 1 (mask)
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Inst 21: uav = createHandle(57, UAV=1, range=0, reg=0, nonUniform=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(21, 4),
            rel(21, 9),
            rel(21, 18),
            rel(21, 14),
            rel(21, 14),
            rel(21, 17),
        ],
    );
    // Inst 22: ballot = waveActiveBallot(116, true)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(22, 1), rel(22, 10), rel(22, 16)],
    );
    // Inst 23: lane0 = extractelement ballot, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTELT, &[rel(23, 22), rel(23, 14)]);
    // Inst 24: read = waveReadLaneAt(117, lane0, lane=4)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(24, 2), rel(24, 11), rel(24, 23), rel(24, 15)],
    );
    // Inst 25: prefix = wavePrefixOp(121, read, opKind=0, isSigned=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(25, 3),
            rel(25, 12),
            rel(25, 24),
            rel(25, 19),
            rel(25, 17),
        ],
    );
    // Inst 26: rawBufferStore(140, uav, idx=0, off=0, v0=prefix, v1=0, v2=0, v3=0, mask=1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(26, 5),
            rel(26, 13),
            rel(26, 21),
            rel(26, 14),
            rel(26, 14),
            rel(26, 25),
            rel(26, 14),
            rel(26, 14),
            rel(26, 14),
            rel(26, 20),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let raw_bitcode = w.finish();
    let (compiled, _) = compile_dxil_to_spirv(
        &raw_bitcode,
        "wave_intrinsics_cs",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile DXIL wave intrinsics shader");
    assert!(compiled.spirv.validation.uses_subgroup_ops);

    let ops: Vec<u16> = compiled.spirv.words[5..]
        .iter()
        .scan(0usize, |skip, &word| {
            if *skip > 0 {
                *skip -= 1;
                return Some(None);
            }
            let wc = (word >> 16) as usize;
            *skip = wc.saturating_sub(1);
            Some(Some((word & 0xFFFF) as u16))
        })
        .flatten()
        .collect();
    assert!(ops.contains(&OP_GROUP_NON_UNIFORM_BALLOT));
    assert!(ops.contains(&OP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(ops.contains(&OP_GROUP_NON_UNIFORM_I_ADD));
}

fn decode_spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut idx = 5usize;
    while idx < words.len() {
        let w0 = words[idx];
        let wc = (w0 >> 16) as usize;
        let op = (w0 & 0xFFFF) as u16;
        out.push((op, words[idx + 1..idx + wc].to_vec()));
        idx += wc.max(1);
    }
    out
}

fn build_sm66_annotate_bindless_ps_bitcode(non_uniform: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "dx.types.ResourceProperties",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.CBufRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 9: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 4, 1]); // 10: storeOutput
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 11: createHandleFromHeap
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 7]); // 12: annotateHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 5, 1, 1]); // 13: sample
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 8, 2, 5, 2]); // 14: cbufferLoadLegacy
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2, 2]); // 15: rawBufferLoad
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 0, 0]); // 0 main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 1 storeOutput
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 2 createHandleFromHeap
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 3 annotateHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 4 sample
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 5 cbufferLoadLegacy
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 6 rawBufferLoad

    // Module constant 7: i32 6 (before entry metadata)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 7: i32 6
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "main"),
        (1, "dx.op.storeOutput.f32"),
        (2, "dx.op.createHandleFromHeap"),
        (3, "dx.op.annotateHandle"),
        (4, "dx.op.sample.f32"),
        (5, "dx.op.cbufferLoadLegacy.f32"),
        (6, "dx.op.rawBufferLoad.f32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "ps"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // 1: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(218)]); // 8: CREATE_HANDLE_FROM_HEAP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(216)]); // 9: ANNOTATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(60)]); // 10: SAMPLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(59)]); // 11: CBUFFER_LOAD_LEGACY
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(139)]); // 12: RAW_BUFFER_LOAD
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 13: STORE_OUTPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 14: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 15: tex idx=2 / tex2d prop word0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 16: buf idx=3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 17: cb idx=5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(12)]); // 18: prop StructuredBuffer (12)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(13)]); // 19: prop CBuffer (13)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(14)]); // 20: prop Sampler (14)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 21: i1 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 22: i1 1
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(i64::from(non_uniform))],
    ); // 23: nonUniform flag
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 24: f32 0.5
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 25: i8 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]);
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[15, 14]); // 26: props Tex2D {2, 0}
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[18, 14]); // 27: props StructuredBuffer {12, 0}
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[19, 14]); // 28: props CBuffer {13, 0}
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[20, 14]); // 29: props Sampler {14, 0}
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Inst 30..33: createHandleFromHeap + annotateHandle for Tex2D, Sampler, CBuffer, StructuredBuffer
    // Inst 30: raw_tex = createHandleFromHeap(218, 2, 0, nonUniform)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(30, 2),
            rel(30, 8),
            rel(30, 15),
            rel(30, 21),
            rel(30, 23),
        ],
    );
    // Inst 31: h_tex = annotateHandle(216, raw_tex, props_tex)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(31, 3), rel(31, 9), rel(31, 30), rel(31, 26)],
    );
    // Inst 32: raw_smp = createHandleFromHeap(218, 0, 1, nonUniform)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(32, 2),
            rel(32, 8),
            rel(32, 14),
            rel(32, 22),
            rel(32, 23),
        ],
    );
    // Inst 33: h_smp = annotateHandle(216, raw_smp, props_smp)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(33, 3), rel(33, 9), rel(33, 32), rel(33, 29)],
    );
    // Inst 34: raw_cb = createHandleFromHeap(218, 5, 0, nonUniform)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(34, 2),
            rel(34, 8),
            rel(34, 17),
            rel(34, 21),
            rel(34, 23),
        ],
    );
    // Inst 35: h_cb = annotateHandle(216, raw_cb, props_cb)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(35, 3), rel(35, 9), rel(35, 34), rel(35, 28)],
    );
    // Inst 36: raw_buf = createHandleFromHeap(218, 3, 0, nonUniform)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(36, 2),
            rel(36, 8),
            rel(36, 16),
            rel(36, 21),
            rel(36, 23),
        ],
    );
    // Inst 37: h_buf = annotateHandle(216, raw_buf, props_buf)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(37, 3), rel(37, 9), rel(37, 36), rel(37, 27)],
    );
    // Inst 38: smp_ret = sample(60, h_tex, h_smp, 0.5, 0.5)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(38, 4),
            rel(38, 10),
            rel(38, 31),
            rel(38, 33),
            rel(38, 24),
            rel(38, 24),
        ],
    );
    // Inst 39: cb_ret = cbufferLoadLegacy(59, h_cb, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(39, 5), rel(39, 11), rel(39, 35), rel(39, 14)],
    );
    // Inst 40: buf_ret = rawBufferLoad(139, h_buf, 0, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(40, 6),
            rel(40, 12),
            rel(40, 37),
            rel(40, 14),
            rel(40, 14),
        ],
    );
    // Inst 41..43: extracts
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(41, 38), 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(42, 39), 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(43, 40), 0]);
    // Inst 44, 45: fadd
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(44, 41), rel(44, 42), 1]);
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(45, 44), rel(45, 43), 1]);
    // Inst 46: storeOutput(5, 0, 0, 0, v45)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(46, 1),
            rel(46, 13),
            rel(46, 14),
            rel(46, 14),
            rel(46, 25),
            rel(46, 45),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

#[test]
fn dxil_sm66_annotate_handle_uniform_vs_non_uniform_and_cbuffer_bindless() {
    // 1. Uniform dynamic index (`nonUniform = 0`): must NOT emit ShaderNonUniform or DEC_NON_UNIFORM
    let uniform_bc = build_sm66_annotate_bindless_ps_bitcode(false);
    let (uniform_compiled, _) = compile_dxil_to_spirv(
        &uniform_bc,
        "sm66_annotate_uniform_ps",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile uniform SM6.6 annotateHandle DXIL");
    assert!(uniform_compiled.spirv.validation.uses_bindless_descriptors);
    assert!(!uniform_compiled.spirv.validation.uses_subgroup_ops);
    let insts_u = decode_spv_insts(&uniform_compiled.spirv.words);
    let caps_u: Vec<u32> = insts_u
        .iter()
        .filter(|(op, _)| *op == OP_CAPABILITY)
        .map(|(_, ops)| ops[0])
        .collect();
    assert!(caps_u.contains(&CAP_RUNTIME_DESCRIPTOR_ARRAY));
    assert!(caps_u.contains(&CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING));
    assert!(caps_u.contains(&CAP_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING));
    assert!(!caps_u.contains(&CAP_SHADER_NON_UNIFORM));
    assert!(!caps_u.contains(&CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
    assert!(!caps_u.contains(&CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
    assert!(!caps_u.contains(&CAP_GROUP_NON_UNIFORM));
    assert!(!insts_u
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_NON_UNIFORM)));

    // 2. NonUniform dynamic index (`nonUniform = 1`): must emit ShaderNonUniform + DEC_NON_UNIFORM
    let nu_bc = build_sm66_annotate_bindless_ps_bitcode(true);
    let (nu_compiled, _) = compile_dxil_to_spirv(
        &nu_bc,
        "sm66_annotate_nonuniform_ps",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile non-uniform SM6.6 annotateHandle DXIL");
    assert!(nu_compiled.spirv.validation.uses_bindless_descriptors);
    let insts_nu = decode_spv_insts(&nu_compiled.spirv.words);
    let caps_nu: Vec<u32> = insts_nu
        .iter()
        .filter(|(op, _)| *op == OP_CAPABILITY)
        .map(|(_, ops)| ops[0])
        .collect();
    assert!(caps_nu.contains(&CAP_SHADER_NON_UNIFORM));
    assert!(caps_nu.contains(&CAP_RUNTIME_DESCRIPTOR_ARRAY));
    assert!(caps_nu.contains(&CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING));
    assert!(caps_nu.contains(&CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
    assert!(!caps_nu.contains(&CAP_GROUP_NON_UNIFORM));
    let non_uniform_decs = insts_nu
        .iter()
        .filter(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_NON_UNIFORM))
        .count();
    assert!(
        non_uniform_decs >= 7,
        "expected NonUniform on texture, sampler, sampledImage, cbuffer, and buffer pointers/loads, got {non_uniform_decs}"
    );
}

#[test]
fn dxil_sm66_all_wave_intrinsics_emit_exact_spirv_ops_and_no_spurious_caps() {
    // Compute Shader (SM 6.6) exercising ALL 10 SM6.0-6.6 wave intrinsics.
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[19]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    w.write_unabbrev(4, TYPE_CODE_VECTOR, &[4, 2]); // 5: <4 x i32>
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 6
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2]); // 8: (i32) -> i1 (waveIsFirstLane)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 9: (i32) -> i32 (laneIdx/laneCount)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2, 3]); // 10: (i32, i1) -> i1 (any/all)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 3]); // 11: (i32, i1) -> <4 x i32> (ballot)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 2]); // 12: (i32, i32, i32) -> i32 (readLaneAt)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 4, 4]); // 13: (i32, i32, i8, i8) -> i32 (activeOp/prefixOp)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 1, 4, 4]); // 14: (i32, f32, i8, i8) -> f32 (activeOp/prefixOp f32)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 4]); // 15: (i32, i32, i8) -> i32 (waveActiveBit)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 2, 2, 2, 3]); // 16: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 2, 2, 2, 2, 4]); // 17: rawBufferStore
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 18: (i32, i32) -> i32 (waveReadLaneFirst)
    w.end_subblock(4, tb);

    // Functions 0..15
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0 main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1 waveIsFirstLane
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2 waveGetLaneIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3 waveGetLaneCount
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4 waveAnyTrue
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 5 waveAllTrue
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 6 waveActiveBallot
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 7 waveReadLaneAt
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 8 waveReadLaneFirst
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 9 waveActiveOp.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 10 waveActiveOp.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 11 waveActiveBit.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 12 wavePrefixOp.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 13 wavePrefixOp.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 14 createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 15 rawBufferStore

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 16: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 17: i32 1
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "main"),
        (1, "dx.op.waveIsFirstLane"),
        (2, "dx.op.waveGetLaneIndex"),
        (3, "dx.op.waveGetLaneCount"),
        (4, "dx.op.waveAnyTrue"),
        (5, "dx.op.waveAllTrue"),
        (6, "dx.op.waveActiveBallot"),
        (7, "dx.op.waveReadLaneAt.i32"),
        (8, "dx.op.waveReadLaneFirst.i32"),
        (9, "dx.op.waveActiveOp.i32"),
        (10, "dx.op.waveActiveOp.f32"),
        (11, "dx.op.waveActiveBit.i32"),
        (12, "dx.op.wavePrefixOp.i32"),
        (13, "dx.op.wavePrefixOp.f32"),
        (14, "dx.op.createHandle"),
        (15, "dx.op.rawBufferStore.i32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // 1: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    // Function constants starting at value index 18:
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 18: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 19: RAW_BUFFER_STORE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(110)]); // 20: WAVE_IS_FIRST_LANE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(111)]); // 21: WAVE_GET_LANE_INDEX
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(112)]); // 22: WAVE_GET_LANE_COUNT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(113)]); // 23: WAVE_ANY_TRUE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(114)]); // 24: WAVE_ALL_TRUE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(116)]); // 25: WAVE_ACTIVE_BALLOT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(117)]); // 26: WAVE_READ_LANE_AT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(118)]); // 27: WAVE_READ_LANE_FIRST
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(119)]); // 28: WAVE_ACTIVE_OP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(120)]); // 29: WAVE_ACTIVE_BIT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(121)]); // 30: WAVE_PREFIX_OP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 31: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 32: i32 4 (lane)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 33: i1 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 34: i8 0 (Sum/Signed/And)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 35: i8 1 (Product/Unsigned/Or/mask)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 36: i8 2 (Min/Xor)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 37: i8 3 (Max)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 38: i8 1 (UAV class)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.5f32.to_bits())]); // 39: f32 1.5
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Inst 40: uav = createHandle(57, UAV=1, 0, 0, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(40, 14),
            rel(40, 18),
            rel(40, 38),
            rel(40, 31),
            rel(40, 31),
            rel(40, 33),
        ],
    );
    // Inst 41: first = waveIsFirstLane(110)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(41, 1), rel(41, 20)]);
    // Inst 42: lidx = waveGetLaneIndex(111)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(42, 2), rel(42, 21)]);
    // Inst 43: lcnt = waveGetLaneCount(112)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(43, 3), rel(43, 22)]);
    // Inst 44: anyt = waveAnyTrue(113, first)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(44, 4), rel(44, 23), rel(44, 41)],
    );
    // Inst 45: allt = waveAllTrue(114, anyt)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(45, 5), rel(45, 24), rel(45, 44)],
    );
    // Inst 46: bal = waveActiveBallot(116, allt)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(46, 6), rel(46, 25), rel(46, 45)],
    );
    // Inst 47: lane0 = extractelement bal, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTELT, &[rel(47, 46), rel(47, 31)]);
    // Inst 48: r_at = waveReadLaneAt(117, lane0, lane=4)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(48, 7), rel(48, 26), rel(48, 47), rel(48, 32)],
    );
    // Inst 49: r_first = waveReadLaneFirst(118, r_at)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(49, 8), rel(49, 27), rel(49, 48)],
    );
    // Inst 50..55: WaveActiveOp.i32: Sum(0,0), Prod(1,0), SMin(2,0), UMin(2,1), SMax(3,0), UMax(3,1)
    let i_ops = [(34, 34), (35, 34), (36, 34), (36, 35), (37, 34), (37, 35)];
    for (idx_i, (opk, sgn)) in i_ops.iter().enumerate() {
        let c = 50 + idx_i;
        let prev = c - 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(c, 9),
                rel(c, 28),
                rel(c, prev),
                rel(c, *opk),
                rel(c, *sgn),
            ],
        );
    }
    // Inst 56..59: WaveActiveOp.f32: Sum(0,0), Prod(1,0), FMin(2,0), FMax(3,0)
    for (idx_f, opk) in [34, 35, 36, 37].iter().enumerate() {
        let c = 56 + idx_f;
        let src = if idx_f == 0 { 39 } else { c - 1 };
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(c, 10),
                rel(c, 28),
                rel(c, src),
                rel(c, *opk),
                rel(c, 34),
            ],
        );
    }
    // Inst 60..62: WaveActiveBit.i32: And(0), Or(1), Xor(2)
    for (idx_b, opk) in [34, 35, 36].iter().enumerate() {
        let c = 60 + idx_b;
        let src = if idx_b == 0 { 55 } else { c - 1 };
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(c, 11), rel(c, 29), rel(c, src), rel(c, *opk)],
        );
    }
    // Inst 63..64: WavePrefixOp.i32: Sum(0), Prod(1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(63, 12),
            rel(63, 30),
            rel(63, 62),
            rel(63, 34),
            rel(63, 34),
        ],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(64, 12),
            rel(64, 30),
            rel(64, 63),
            rel(64, 35),
            rel(64, 34),
        ],
    );
    // Inst 65..66: WavePrefixOp.f32: Sum(0), Prod(1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(65, 13),
            rel(65, 30),
            rel(65, 59),
            rel(65, 34),
            rel(65, 34),
        ],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(66, 13),
            rel(66, 30),
            rel(66, 65),
            rel(66, 35),
            rel(66, 34),
        ],
    );
    // Inst 67: rawBufferStore(140, uav, 0, 0, v0=64, v1=42, v2=43, v3=31, mask=1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(67, 15),
            rel(67, 19),
            rel(67, 40),
            rel(67, 31),
            rel(67, 31),
            rel(67, 64),
            rel(67, 42),
            rel(67, 43),
            rel(67, 31),
            rel(67, 35),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let raw_bitcode = w.finish();
    let (compiled, _) = compile_dxil_to_spirv(
        &raw_bitcode,
        "all_wave_intrinsics_cs",
        WaveTarget::Wave64,
        None,
        (0x1002, 0x73DF, 1),
        None,
    )
    .expect("compile full SM6.6 wave intrinsics DXIL");
    assert!(compiled.spirv.validation.uses_subgroup_ops);
    assert!(!compiled.spirv.validation.uses_bindless_descriptors);

    let insts = decode_spv_insts(&compiled.spirv.words);
    let caps: Vec<u32> = insts
        .iter()
        .filter(|(op, _)| *op == OP_CAPABILITY)
        .map(|(_, ops)| ops[0])
        .collect();
    for cap in [
        CAP_GROUP_NON_UNIFORM,
        CAP_GROUP_NON_UNIFORM_VOTE,
        CAP_GROUP_NON_UNIFORM_ARITHMETIC,
        CAP_GROUP_NON_UNIFORM_BALLOT,
        CAP_GROUP_NON_UNIFORM_SHUFFLE,
    ] {
        assert!(caps.contains(&cap), "missing capability {cap}");
    }
    assert!(!caps.contains(&CAP_SHADER_NON_UNIFORM));
    assert!(!caps.contains(&CAP_RUNTIME_DESCRIPTOR_ARRAY));
    assert!(insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE
            && ops.get(1) == Some(&DEC_BUILTIN)
            && ops.get(2) == Some(&BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID)
    }));
    assert!(insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE
            && ops.get(1) == Some(&DEC_BUILTIN)
            && ops.get(2) == Some(&BUILTIN_SUBGROUP_SIZE)
    }));
    let ops: Vec<u16> = insts.iter().map(|(op, _)| *op).collect();
    for spv_op in [
        OP_GROUP_NON_UNIFORM_ELECT,
        OP_GROUP_NON_UNIFORM_ALL,
        OP_GROUP_NON_UNIFORM_ANY,
        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
        OP_GROUP_NON_UNIFORM_BALLOT,
        OP_GROUP_NON_UNIFORM_SHUFFLE,
        OP_GROUP_NON_UNIFORM_I_ADD,
        OP_GROUP_NON_UNIFORM_F_ADD,
        OP_GROUP_NON_UNIFORM_I_MUL,
        OP_GROUP_NON_UNIFORM_F_MUL,
        OP_GROUP_NON_UNIFORM_S_MIN,
        OP_GROUP_NON_UNIFORM_U_MIN,
        OP_GROUP_NON_UNIFORM_F_MIN,
        OP_GROUP_NON_UNIFORM_S_MAX,
        OP_GROUP_NON_UNIFORM_U_MAX,
        OP_GROUP_NON_UNIFORM_F_MAX,
        OP_GROUP_NON_UNIFORM_BITWISE_AND,
        OP_GROUP_NON_UNIFORM_BITWISE_OR,
        OP_GROUP_NON_UNIFORM_BITWISE_XOR,
    ] {
        assert!(ops.contains(&spv_op), "missing SPIR-V opcode {spv_op}");
    }

    // Verify a minimal wave shader (WaveGetLaneIndex only) does NOT emit Vote/Arithmetic/Ballot/Shuffle caps
    let mut w_min = BitcodeWriter::new();
    let bi2 = w_min.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w_min.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w_min.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w_min.end_subblock(3, bi2);
    let mb2 = w_min.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w_min.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let tb2 = w_min.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w_min.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[8]);
    w_min.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w_min.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w_min.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w_min.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    write_str_rec(&mut w_min, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w_min.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 4
    w_min.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: main
    w_min.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1]); // 6: waveGetLaneIndex
    w_min.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 1, 1, 1, 2]); // 7: createHandle
    w_min.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 3]); // 8: rawBufferStore
    w_min.end_subblock(4, tb2);
    w_min.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0 main
    w_min.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1 waveGetLaneIndex
    w_min.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2 createHandle
    w_min.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3 rawBufferStore
    let mcb2 = w_min.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w_min.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 4
    w_min.end_subblock(4, mcb2);
    let st2 = w_min.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "main"),
        (1, "dx.op.waveGetLaneIndex"),
        (2, "dx.op.createHandle"),
        (3, "dx.op.rawBufferStore.i32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w_min.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w_min.end_subblock(4, st2);
    let mdb2 = w_min.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w_min, 4, METADATA_STRING, "cs"); // 0
    w_min.write_unabbrev(4, METADATA_VALUE, &[1, 4]); // 1
    w_min.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2
    write_str_rec(&mut w_min, 4, METADATA_NAME, "dx.shaderModel");
    w_min.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    w_min.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
    write_str_rec(&mut w_min, 4, METADATA_NAME, "dx.entryPoints");
    w_min.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    w_min.end_subblock(4, mdb2);
    let fb2 = w_min.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w_min.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb2 = w_min.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w_min.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 5
    w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 6
    w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(111)]); // 7
    w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 8
    w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 9
    w_min.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 10
    w_min.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w_min.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 11
    w_min.end_subblock(4, fcb2);
    // Inst 12: uav = createHandle
    w_min.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(12, 2),
            rel(12, 5),
            rel(12, 9),
            rel(12, 8),
            rel(12, 8),
            rel(12, 10),
        ],
    );
    // Inst 13: lane = waveGetLaneIndex
    w_min.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(13, 1), rel(13, 7)]);
    // Inst 14: rawBufferStore
    w_min.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(14, 3),
            rel(14, 6),
            rel(14, 12),
            rel(14, 8),
            rel(14, 8),
            rel(14, 13),
            rel(14, 8),
            rel(14, 8),
            rel(14, 8),
            rel(14, 11),
        ],
    );
    w_min.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w_min.end_subblock(4, fb2);
    w_min.end_subblock(2, mb2);

    let (min_compiled, _) = compile_dxil_to_spirv(
        &w_min.finish(),
        "wave_lane_idx_only",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile laneIdx-only shader");
    let min_caps: Vec<u32> = decode_spv_insts(&min_compiled.spirv.words)
        .iter()
        .filter(|(op, _)| *op == OP_CAPABILITY)
        .map(|(_, ops)| ops[0])
        .collect();
    assert!(min_caps.contains(&CAP_GROUP_NON_UNIFORM));
    assert!(!min_caps.contains(&CAP_GROUP_NON_UNIFORM_VOTE));
    assert!(!min_caps.contains(&CAP_GROUP_NON_UNIFORM_ARITHMETIC));
    assert!(!min_caps.contains(&CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(!min_caps.contains(&CAP_GROUP_NON_UNIFORM_SHUFFLE));
}

#[test]
fn dxil_parses_uav_tags_at_field_10_and_lowers_uav_counter_and_tex_srv_array() {
    // 1. Verify UAV metadata parser reads stride tags from fields[10] (not fields[8] hasCounter)
    // and recognizes Texture2D SRV arrays with range_size > 1.
    let values = vec![
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(0),
            },
        }, // 0: reg=0, space=0, is_rov=0
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(1),
            },
        }, // 1: count=1, hasCounter=1, tag=ElementStride
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(24),
            },
        }, // 2: stride=24
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(11),
            },
        }, // 3: shape=StructuredBuffer (11)
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(2),
            },
        }, // 4: shape=Texture2D (2)
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(16),
            },
        }, // 5: range_size=16
    ];
    let metadata = vec![
        MetadataItem::Value { ty: 0, val_id: 0 },   // 0: 0
        MetadataItem::Value { ty: 0, val_id: 1 },   // 1: 1
        MetadataItem::Value { ty: 0, val_id: 2 },   // 2: 24
        MetadataItem::Value { ty: 0, val_id: 3 },   // 3: 11
        MetadataItem::Value { ty: 0, val_id: 4 },   // 4: 2
        MetadataItem::Value { ty: 0, val_id: 5 },   // 5: 16
        MetadataItem::Node(vec![Some(1), Some(2)]), // 6: tags !{i32 1, i32 24}
        // 7: SRV Texture2D[16] at t1 (9 fields: id, var, name, space, reg, count, shape, sample_cnt, tags)
        MetadataItem::Node(vec![
            Some(0),
            None,
            None,
            Some(0),
            Some(1),
            Some(5),
            Some(4),
            Some(0),
            None,
        ]),
        // 8: UAV AppendStructuredBuffer<IndirectCommand> stride=24 at u0 (11 fields: fields[8]=hasCounter=1, fields[9]=isRov=0, fields[10]=tags)
        MetadataItem::Node(vec![
            Some(0),
            None,
            None,
            Some(0),
            Some(0),
            Some(1),
            Some(3),
            Some(0),
            Some(1),
            Some(0),
            Some(6),
        ]),
        MetadataItem::Node(vec![Some(7)]), // 9: srvs list
        MetadataItem::Node(vec![Some(8)]), // 10: uavs list
    ];
    let mut res_out = Vec::new();
    parse_dxil_resources_node(
        &[],
        &metadata,
        &values,
        &[Some(9), Some(10), None, None],
        &mut res_out,
    );
    let srv_arr = res_out
        .iter()
        .find(|r| r.class == DxilResClass::Srv)
        .expect("SRV array parsed");
    assert_eq!(srv_arr.reg, 1);
    assert_eq!(srv_arr.range_size, 16);
    assert_eq!(srv_arr.shape, 2);
    let uav = res_out
        .iter()
        .find(|r| r.class == DxilResClass::Uav)
        .expect("UAV parsed");
    assert_eq!(uav.reg, 0);
    assert_eq!(uav.stride_bytes, 24);

    // 2. Verify dx.op.createHandle (UAV u0) + dx.op.bufferUpdateCounter(70, +1) lowers to UavCounter (84) + OpAtomicIAdd.
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[9]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: main
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 3, 1, 1, 2]); // 6: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 4, 3]); // 7: bufferUpdateCounter
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 3, 1]); // 8: rawBufferStore
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2: bufferUpdateCounter
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3: rawBufferStore

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 4: i32 6
    w.end_subblock(4, mcb);
    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "main"),
        (1, "dx.op.createHandle"),
        (2, "dx.op.bufferUpdateCounter"),
        (3, "dx.op.rawBufferStore.i32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 4]); // 1
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 2
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 3
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    w.end_subblock(4, mdb);
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 5: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(70)]); // 6: BUFFER_UPDATE_COUNTER
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 7: RAW_BUFFER_STORE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 8: i32 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 9: i1 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 10: i8 1 (UAV / inc / mask=1)
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Inst 11: uav = createHandle(57, class=1(UAV), range_id=0, idx=0, non_uniform=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(11, 1),
            rel(11, 5),
            rel(11, 10),
            rel(11, 8),
            rel(11, 8),
            rel(11, 9),
        ],
    );
    // Inst 12: cnt = bufferUpdateCounter(70, uav, inc=+1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(12, 2), rel(12, 6), rel(12, 11), rel(12, 10)],
    );
    // Inst 13: rawBufferStore(140, uav, idx=cnt, off=0, v0=cnt, 0, 0, 0, mask=1, align=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(13, 3),
            rel(13, 7),
            rel(13, 11),
            rel(13, 12),
            rel(13, 8),
            rel(13, 12),
            rel(13, 8),
            rel(13, 8),
            rel(13, 8),
            rel(13, 10),
            rel(13, 8),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let (compiled, _) = compile_dxil_to_spirv(
        &w.finish(),
        "append_counter_cs",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile bufferUpdateCounter CS");
    assert!(compiled.bindings.iter().any(|b| {
        b.kind == DxbcBindingKind::UavCounter
            && b.register == 0
            && b.spirv_binding == crate::spirv_binding_for_uav_counter(0)
    }));
    assert!(compiled
        .bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::StructuredUav && b.register == 0));
    let insts = decode_spv_insts(&compiled.spirv.words);
    assert!(insts.iter().any(|(op, _)| *op == OP_ATOMIC_I_ADD));
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#operations-via-external-functions
// Two counter UAVs at u1 in different spaces. Store the returned indices in u2.
fn counter_bitcode(annotated: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[13]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]);
    for bits in [32, 8, 1] {
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[bits]);
    }
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]);
    for (name, fields) in [
        ("dx.types.Handle", &[0, 4][..]),
        ("dx.types.ResBind", &[0, 1, 1, 1, 2]),
        ("dx.types.ResourceProperties", &[0, 1, 1]),
    ] {
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, name);
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, fields);
    }
    let funcs: [(&str, &[u64]); 5] = [
        ("main", &[0, 0]),
        ("dx.op.createHandleFromBinding", &[0, 5, 1, 6, 1, 3]),
        ("dx.op.annotateHandle", &[0, 5, 1, 5, 7]),
        ("dx.op.bufferUpdateCounter", &[0, 1, 1, 5, 2]),
        (
            "dx.op.rawBufferStore.i32",
            &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 2, 1],
        ),
    ];
    for (_, sig) in funcs {
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, sig);
    }
    w.end_subblock(4, tb);
    for id in 0..5 {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8 + id, 0, u64::from(id != 0), 0]);
    }
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    for (ty, ints) in [
        (1, &[0i64, 1, 2, 4, 12, 217, 216, 70, 140, 36876][..]), // IDs 5..14
        (2, &[1, -1]),                                           // IDs 15, 16
        (3, &[0]),                                               // ID 17
    ] {
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[ty]);
        for &v in ints {
            w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        }
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]);
    for binding in [[6, 6, 5, 15], [6, 6, 6, 15], [7, 7, 5, 15]] {
        w.write_unabbrev(4, CST_CODE_AGGREGATE, &binding); // 18..20
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]);
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[14, 8]); // 21: UAV counter, stride 4
    w.end_subblock(4, cb);
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, (name, _)) in funcs.iter().enumerate() {
        let mut fields = vec![id as u64];
        fields.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &fields);
    }
    w.end_subblock(4, vst);
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut next = 22;
    let mut call = |fields: &[u64]| {
        let mut data = vec![0, 0];
        data.extend(fields.iter().map(|operand| next - operand));
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &data);
        let id = next;
        if fields[0] != 4 {
            next += 1;
        }
        id
    };
    let out = call(&[1, 10, 20, 7, 17]);
    for (binding, delta, index) in [(18, 15, 5), (19, 16, 6)] {
        let raw = call(&[1, 10, binding, 6, 17]);
        let handle = if annotated {
            call(&[2, 11, raw, 21])
        } else {
            raw
        };
        let result = call(&[3, 12, handle, delta]);
        call(&[4, 13, out, index, 5, result, 5, 5, 5, 15, 8]);
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    let md = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    for v in [5, 6, 7, 8, 9] {
        w.write_unabbrev(4, METADATA_VALUE, &[1, v]);
    }
    w.write_unabbrev(4, METADATA_NODE, &[2, 4]); // stride 4
    for (range, space, reg, counter) in [(1, 1, 2, 2), (2, 2, 2, 2), (3, 1, 3, 1)] {
        w.write_unabbrev(
            4,
            METADATA_NODE,
            &[range, 0, 0, space, reg, 2, 5, 1, counter, 1, 6],
        );
    }
    w.write_unabbrev(4, METADATA_NODE, &[7, 8, 9]);
    w.write_unabbrev(4, METADATA_NODE, &[0, 10, 0, 0]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[10]);
    w.end_subblock(4, md);
    w.end_subblock(2, mb);
    w.finish()
}

#[test]
fn dxil_counter_updates_follow_annotated_registers_and_return_indices() {
    for annotated in [false, true] {
        let bc = counter_bitcode(annotated);
        let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bc);
        let bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &chunk)]);
        let container = parse_dxbc_container(&bytes).unwrap();
        let (_, _, reflection) = extract_dxil_spirv_bindings_and_wg(&container).unwrap();
        let (compiled, _) =
            compile_dxil_to_spirv(&bytes, "counter", WaveTarget::Wave32, None, (0, 0, 0), None)
                .unwrap();
        assert_eq!(reflection, compiled.bindings);
        let counters: Vec<_> = reflection
            .iter()
            .filter(|b| b.kind == DxbcBindingKind::UavCounter)
            .collect();
        assert_eq!(counters.len(), 2, "annotated={annotated}");
        assert_ne!(counters[0].spirv_binding, counters[1].spirv_binding);
        let insts = decode_spv_insts(&compiled.spirv.words);
        let definition = |op, id| {
            &insts
                .iter()
                .find(|(code, a)| *code == op && a[1] == id)
                .unwrap()
                .1
        };
        let atomics: Vec<_> = insts
            .iter()
            .filter(|(op, _)| *op == OP_ATOMIC_I_ADD)
            .collect();
        let stores: Vec<_> = insts.iter().filter(|(op, _)| *op == OP_STORE).collect();
        assert_eq!((atomics.len(), stores.len()), (2, 2));
        for (i, counter) in counters.iter().enumerate() {
            assert_eq!((counter.space, counter.register), (i as u32, 1));
            let atomic = &atomics[i].1;
            let ptr = definition(OP_ACCESS_CHAIN, atomic[2]);
            assert_eq!(ptr.len(), 5);
            assert_eq!(definition(OP_CONSTANT, ptr[3])[2], 0);
            assert_eq!(definition(OP_CONSTANT, ptr[4])[2], 0);
            assert_eq!(definition(OP_CONSTANT, atomic[3])[2], SCOPE_DEVICE);
            let var = ptr[2];
            assert!(insts.iter().any(
                |(op, a)| *op == OP_DECORATE && a == &[var, DEC_BINDING, counter.spirv_binding]
            ));
            assert_eq!(definition(OP_CONSTANT, atomic[5])[2], [1, u32::MAX][i]);
            let mut value = stores[i].1[1];
            while let Some((_, cast)) = insts
                .iter()
                .find(|(op, a)| *op == OP_BITCAST && a[1] == value)
            {
                value = cast[2];
            }
            // Increment returns the old value, decrement returns the new value.
            if i == 1 {
                let sub = definition(OP_I_SUB, value);
                assert_eq!(definition(OP_CONSTANT, sub[3])[2], 1);
                value = sub[2];
            }
            assert_eq!(value, atomic[1]);
        }
    }
}

fn counter_array_module(index: u32) -> ParsedDxilModule {
    let mut module = parse_dxil_module(
        &counter_bitcode(true),
        Some((ShaderStage::Compute, 6, 6)),
        &[],
        &[],
    )
    .unwrap();
    // Shift the second UAV declaration to u0..u1 in space 1.
    let range = &mut module.resources[1];
    range.reg = 0;
    range.range_size = 2;
    range.stride_bytes = 16;
    let f = module.entry_function.as_mut().unwrap();
    let mut constant = |ty, val| {
        let id = f.values.len();
        f.values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Constant { ty, val },
        });
        id
    };
    let index = constant(1, LlvmConstant::Int(index.into()));
    let stride = constant(1, LlvmConstant::Int(16));
    let mask = constant(2, LlvmConstant::Int(15));
    let props = constant(7, LlvmConstant::Aggregate(vec![14, stride]));
    let bind = constant(6, LlvmConstant::Aggregate(vec![5, 6, 6, 15]));
    let h = f.values.len();
    let call = |res_id, ret_ty, name: &str, args: &[usize]| IrInstruction::Call {
        res_id,
        ret_ty,
        callee_id: 0,
        callee_name: format!("dx.op.{name}"),
        args: args.to_vec(),
    };
    f.blocks = vec![vec![
        call(
            Some(h),
            5,
            "createHandleFromBinding",
            &[10, bind, index, 17],
        ),
        call(Some(h + 1), 5, "annotateHandle", &[11, h, props]),
        call(Some(h + 2), 1, "bufferUpdateCounter", &[12, h + 1, 15]),
        call(
            None,
            0,
            "rawBufferStore.i32",
            &[13, h + 1, h + 2, 5, 6, 7, 8, 9, mask, 8],
        ),
        IrInstruction::Ret { val: None },
    ]];
    module
}

#[test]
fn dxil_counter_rejects_both_members_of_a_uav_image_array() {
    for reg in [0, 1] {
        let mut module = counter_array_module(reg);
        assert!(collect_dxil_bindings(&module).unwrap().iter().any(|b| {
            b.kind == DxbcBindingKind::UavCounter && b.space == 1 && b.register == reg
        }));
        // A buffer annotation cannot turn a declared Texture2D into a counter UAV.
        module.resources[1].shape = 2;
        let err = collect_dxil_bindings(&module).expect_err("image cannot have a counter");
        assert!(
            err.message().contains("expected buffer UAV")
                && err.message().contains(&format!("space 1 register u{reg}")),
            "u{reg}: {err}"
        );
        let mut ctx = DxilSpirvCtx::new(&module);
        assert!(ctx
            .lower_function(module.entry_function.as_ref().unwrap())
            .is_err());
    }
}

#[test]
fn dxil_counter_append_uses_selected_uav_stride_for_payload() {
    let module = counter_array_module(1);
    let bindings = collect_dxil_bindings(&module).unwrap();
    let member = |kind| {
        bindings
            .iter()
            .find(|b| b.kind == kind && b.space == 1 && b.register == 1)
            .unwrap()
    };
    let payload = member(DxbcBindingKind::StructuredUav);
    let counter = member(DxbcBindingKind::UavCounter);
    assert_eq!(payload.vec4_count_or_stride, 16);
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(module.entry_function.as_ref().unwrap())
        .unwrap();
    let words = ctx.spv.finish();
    validate_spirv(&words).unwrap();
    let insts = decode_spv_insts(&words);
    // Execute the address arithmetic for the first two counter values.
    for old in [0u32, 1] {
        let mut slots = BTreeMap::new();
        let mut pointers = BTreeMap::new();
        let mut values = BTreeMap::<u32, u32>::new();
        let mut written = vec![];
        for (op, a) in &insts {
            let v = match *op {
                OP_CONSTANT => a[2],
                OP_BITCAST => values[&a[2]],
                OP_ATOMIC_I_ADD => {
                    assert_eq!(pointers[&a[2]], (counter.spirv_binding, 0));
                    old
                }
                OP_I_MUL => values[&a[2]] * values[&a[3]],
                OP_I_ADD => values[&a[2]] + values[&a[3]],
                OP_SHIFT_RIGHT_LOGICAL => values[&a[2]] >> values[&a[3]],
                OP_ACCESS_CHAIN => {
                    pointers.insert(a[1], (slots[&a[2]], values[&a[4]]));
                    continue;
                }
                OP_DECORATE if a[1] == DEC_BINDING => {
                    slots.insert(a[0], a[2]);
                    continue;
                }
                OP_STORE => {
                    written.push(pointers[&a[0]]);
                    continue;
                }
                _ => continue,
            };
            values.insert(a[1], v);
        }
        assert_eq!(
            written,
            [0, 1, 2, 3].map(|lane| (payload.spirv_binding, 4 * old + lane))
        );
    }
}

#[test]
fn dxil_counter_scan_resolves_legacy_aliases_out_of_order_and_rejects_bad_handles() {
    let mut module = parse_dxil_module(
        &counter_bitcode(true),
        Some((ShaderStage::Compute, 6, 6)),
        &[],
        &[],
    )
    .unwrap();
    let f = module.entry_function.as_mut().unwrap();
    let create = f.values.len();
    f.values.push(LlvmValue {
        ty: 1,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 1,
            val: LlvmConstant::Int(u64::from(DXOP_CREATE_HANDLE)),
        },
    });
    let call = |id, name: &str, args: &[usize]| IrInstruction::Call {
        res_id: Some(id),
        ret_ty: 1,
        callee_id: 0,
        callee_name: format!("dx.op.{name}"),
        args: args.to_vec(),
    };
    let h = create + 1;
    let scan = |handle: usize, delta: usize, class: usize| {
        let mut func = f.clone();
        func.blocks = vec![
            vec![
                call(h + 4, "bufferUpdateCounter", &[12, handle, delta]),
                call(h + 5, "bufferUpdateCounter", &[12, handle, 16]),
            ],
            vec![
                call(h + 2, "annotateHandle", &[11, h + 1, 21]),
                call(h + 3, "annotateHandle", &[11, h + 3, 21]),
                call(h + 7, "annotateHandle", &[11, h + 6, 21]),
            ],
            vec![
                call(h + 1, "annotateHandle", &[11, h, 21]),
                call(h, "createHandle", &[create, class, 6, 6, 17]),
            ],
        ];
        resolve_dxil_resource_slots_scoped(&module.resources, Some(&func), false, &BTreeMap::new())
    };
    assert_eq!(
        scan(h + 2, 15, 15).unwrap().uav_counter_slots,
        BTreeSet::from([(1, 1)])
    );
    let wrong_class = scan(h + 2, 15, 5).err().unwrap();
    assert!(
        wrong_class.message().contains("Srv space 0 register 1"),
        "{wrong_class}"
    );
    // Cycle, missing definition, and an annotation pointing to a missing source.
    // Report the original operand even if the alias chain ends at a different ID.
    for operand in [h + 3, h + 6, h + 7] {
        let missing = scan(operand, 15, 15).err().unwrap();
        assert!(
            missing
                .message()
                .contains(&format!("unresolved handle %{operand}")),
            "{missing}"
        );
    }
    assert!(scan(h + 2, 17, 15).is_err()); // invalid delta

    // Removing the uses leaves counter-capable UAV declarations and annotations only.
    f.blocks[0].retain(|inst| {
        !matches!(inst, IrInstruction::Call { callee_name, .. }
            if matches!(callee_name.as_str(), "dx.op.bufferUpdateCounter" | "dx.op.rawBufferStore.i32"))
    });
    assert!(collect_dxil_bindings(&module)
        .unwrap()
        .iter()
        .all(|b| b.kind != DxbcBindingKind::UavCounter));
}

#[test]
fn dxil_counter_updates_keep_the_side_effect_without_a_result() {
    let mut module = parse_dxil_module(
        &counter_bitcode(true),
        Some((ShaderStage::Compute, 6, 6)),
        &[],
        &[],
    )
    .unwrap();
    let f = module.entry_function.as_mut().unwrap();
    f.blocks[0].retain_mut(|inst| {
        if let IrInstruction::Call {
            res_id,
            callee_name,
            ..
        } = inst
        {
            if callee_name == "dx.op.bufferUpdateCounter" {
                *res_id = None;
            }
            return callee_name != "dx.op.rawBufferStore.i32";
        }
        true
    });
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(module.entry_function.as_ref().unwrap())
        .unwrap();
    let words = ctx.spv.finish();
    validate_spirv(&words).unwrap();
    assert_eq!(
        decode_spv_insts(&words)
            .iter()
            .filter(|(op, _)| *op == OP_ATOMIC_I_ADD)
            .count(),
        2
    );
}

#[test]
fn dxil_geometry_shader_globals_gep_emit_and_cut_to_valid_spirv() {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[11]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2: i8
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 3: f32
    w.write_unabbrev(4, TYPE_CODE_ARRAY, &[2, 3]); // 4: [2 x float]
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 0]); // 5: [2 x float]*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[3, 0]); // 6: float*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 1, 1, 2, 1]); // 8: loadInput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 2, 3]); // 9: storeOutput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 2]); // 10: emitStream / cutStream
    w.end_subblock(4, tb);

    // GlobalVar [2 x float]* @offsets, init=id+1 = val 6 (module consts start at val 6? Wait: 1 global + 5 fns = 6)
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[5, 1, 7, 0, 0, 0]); // val 0: globalVar, init ref=7 -> const id 6 (+1)
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 1: gs_main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 2: dx.op.loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 3: dx.op.storeOutput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 4: dx.op.emitStream
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 5: dx.op.cutStream

    // Module-level constant initializer for @offsets: [2 x float] = [1.0, -1.0]
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // [2 x float]
    w.write_unabbrev(
        4,
        CST_CODE_DATA,
        &[u64::from(1.0f32.to_bits()), u64::from((-1.0f32).to_bits())],
    ); // val 6
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // val 7: i32 6 (shader model 6)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // val 8: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // val 9: i32 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // val 10: i32 5
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (1usize, "gs_main"),
        (2, "dx.op.loadInput.f32"),
        (3, "dx.op.storeOutput.f32"),
        (4, "dx.op.emitStream"),
        (5, "dx.op.cutStream"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "gs"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // 2: i32 1
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // 3: !{!"gs", 6, 0} -> sm node? wait 0,2,2 in test above -> use 1,2,2
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // 4: i32 4 (maxVertexCount)
    w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // 5: i32 5 (triangleStrip)
                                                   // props tag 1 -> gsState tuple !{1, 4, 1, 5, 1} (metadata idx = node+1!)
    w.write_unabbrev(4, METADATA_NODE, &[3, 5, 3, 6, 3]); // 6: !{1, 4, 1, 5, 1}
    w.write_unabbrev(4, METADATA_NODE, &[3, 7]); // 7: props !{i32 1, !6}
    w.write_unabbrev(4, METADATA_VALUE, &[7, 1]); // 8: fn gs_main (value index 1)
    write_str_rec(&mut w, 4, METADATA_STRING, "gs_main"); // 9
    w.write_unabbrev(4, METADATA_NODE, &[9, 10, 0, 0, 8]); // 10: !{gs_main, !"gs_main", null, null, !props}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[10]);
    w.end_subblock(4, mdb);

    // Function body for gs_main (function globals 0..=10 -> fcb starts at 11)
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 11: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 12: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 13: LOAD_INPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 14: STORE_OUTPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(97)]); // 15: EMIT_STREAM
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(98)]); // 16: CUT_STREAM
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 17: i8 0
                                                                    // ConstExprGep on @offsets: [pointee_ty=4, base_ty=5, base=0, idx0_ty=1, idx0=11, idx1_ty=1, idx1=12]
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]); // float*
    w.write_unabbrev(4, CST_CODE_CE_GEP, &[4, 5, 0, 1, 11, 1, 12]); // 18: &offsets[1]
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Inst 19: %x = load float, %18 (&offsets[1])
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(19, 18), 6, 0, 0]);
    // Inst 20: %v = dx.op.loadInput.f32(4, 0, 0, 0, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(20, 2),
            rel(20, 13),
            rel(20, 11),
            rel(20, 11),
            rel(20, 17),
            rel(20, 11),
        ],
    );
    // Inst 21: %sum = fadd %x, %v
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(21, 19), rel(21, 20), 0]);
    // Call dx.op.storeOutput.f32(5, 0, 0, 0, %sum)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(22, 3),
            rel(22, 14),
            rel(22, 11),
            rel(22, 11),
            rel(22, 17),
            rel(22, 21),
        ],
    );
    // Call dx.op.emitStream(97, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(22, 4), rel(22, 15), rel(22, 17)],
    );
    // Call dx.op.cutStream(98, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(22, 5), rel(22, 16), rel(22, 17)],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let (compiled, _) = compile_dxil_to_spirv(
        &w.finish(),
        "gs_dxil_test",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile DXIL GS");
    assert_eq!(compiled.stage, ShaderStage::Geometry);
    let insts = decode_spv_insts(&compiled.spirv.words);
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_GEOMETRY)));
    assert!(insts.iter().any(|(op, _)| *op == OP_CONSTANT_COMPOSITE));
    assert!(insts.iter().any(|(op, _)| *op == OP_EMIT_VERTEX));
    assert!(insts.iter().any(|(op, _)| *op == OP_END_PRIMITIVE));
}

#[test]
fn dxil_state_machine_spills_cross_block_ssa_for_strict_dominance() {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[6]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 3: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 4: i32 (i32, i32) -> threadId
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 0]); // 5: i32*
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[3, 0, 0, 0]); // 0: cs_main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 1, 0]); // 1: dx.op.threadId.i32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 2: sm 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 3: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 4: 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 5: 1
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [(0usize, "cs_main"), (1, "dx.op.threadId.i32")] {
        let mut ops = vec![vid as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 2]); // 1: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 3]); // 2: i32 0
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3: !{!"cs", 6, 0}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    w.write_unabbrev(4, METADATA_VALUE, &[3, 0]); // 4: fn cs_main
    write_str_rec(&mut w, 4, METADATA_STRING, "cs_main"); // 5
    w.write_unabbrev(4, METADATA_NODE, &[5, 6, 0, 0, 0]); // 6: !{cs_main, !"cs_main", null, null, null}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[6]);
    w.end_subblock(4, mdb);

    // 5-block irreducible CFG (forces state-machine lowering):
    // bb0: %t = call threadId(93, 0); %sum = add %t, 1; %c = icmp eq %sum, 0; br i1 %c, bb1, bb2
    // bb1: %v1 = add %sum, 7; br i1 %c, bb2, bb3  <-- two-entry cycle 1 <-> 2!
    // bb2: %v2 = add %sum, 9; br i1 %c, bb1, bb3
    // bb3: %p = phi [%v1, bb1], [%v2, bb2]; br bb4
    // bb4: ret void
    // Values: 0..1 module (2), 2..5 mod consts -> fn consts start at 6
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[5]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(93)]); // 6: THREAD_ID
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 7: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 8: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(7)]); // 9: 7
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 10: 9
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Inst 11 (bb0): %t = threadId(93, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(11, 1), rel(11, 6), rel(11, 7)],
    );
    // Inst 12 (bb0): %sum = add %t, 1
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(12, 11), rel(12, 8), 0]);
    // Inst 13 (bb0): %c = icmp eq %sum, 0 (pred=32 EQ)
    w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(13, 12), rel(13, 7), 32]);
    // Terminator bb0: CondBr(cond=%c, true=1, false=2)
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 2, rel(14, 13)]);
    // Inst 14 (bb1): %v1 = add %sum, 7; CondBr(%c, bb2, bb3)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(14, 12), rel(14, 9), 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[2, 3, rel(15, 13)]);
    // Inst 15 (bb2): %v2 = add %sum, 9; CondBr(%c, bb1, bb3)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(15, 12), rel(15, 10), 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[1, 3, rel(16, 13)]);
    // Inst 16 (bb3): phi [%v1, bb1], [%v2, bb2]
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_PHI,
        &[1, encode_signed_vbr(-2), 1, encode_signed_vbr(-1), 2],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[4]);
    // bb4: ret
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let (compiled, _) = compile_dxil_to_spirv(
        &w.finish(),
        "cross_block_dom_cs",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile multi-block CS");
    let insts = decode_spv_insts(&compiled.spirv.words);
    assert!(insts.iter().any(|(op, _)| *op == OP_SWITCH));
    // Verify strict block-local SSA dominance: once inside OpSwitch arms, no operand ID
    // computed in one arm is ever referenced inside another arm without an OpLoad spill.
    let mut global_and_entry_defs = std::collections::BTreeSet::new();
    let mut arm_defs = std::collections::BTreeSet::new();
    let mut in_func = false;
    let mut blk_idx = 0usize;
    for (op, ops) in &insts {
        if *op == OP_FUNCTION {
            in_func = true;
            continue;
        }
        if *op == OP_LABEL {
            blk_idx += 1;
            arm_defs.clear();
            continue;
        }
        if !in_func || blk_idx <= 4 {
            // Global section + entry/loop header/switch header blocks
            if matches!(
                *op,
                OP_TYPE_VOID..=OP_TYPE_FUNCTION
                    | OP_CONSTANT..=OP_CONSTANT_NULL
                    | OP_VARIABLE
                    | OP_LOAD
                    | OP_FUNCTION
            ) {
                if let Some(&id) = ops.get(if *op <= OP_TYPE_FUNCTION { 0 } else { 1 }) {
                    global_and_entry_defs.insert(id);
                }
            }
            continue;
        }
        if matches!(
            *op,
            OP_LOAD
                | OP_BITCAST
                | OP_COMPOSITE_EXTRACT
                | OP_COMPOSITE_CONSTRUCT
                | OP_I_ADD
                | OP_I_EQUAL
                | OP_SELECT
        ) {
            for &oid in ops.iter().skip(2) {
                if *op == OP_COMPOSITE_EXTRACT && oid == ops[3] {
                    continue; // literal lane index
                }
                assert!(
                    global_and_entry_defs.contains(&oid) || arm_defs.contains(&oid),
                    "cross-block op {op} operand {oid} used without block-local dominance",
                );
            }
            arm_defs.insert(ops[1]);
        }
    }
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#createhandlefrombinding
fn sm66_texture_array_bitcode(non_uniform: bool) -> Vec<u8> {
    texture_array_with_binding(
        non_uniform,
        &[5, 8, 5, 16],
        if non_uniform { 19 } else { 18 },
        true,
    )
}

fn texture_array_with_binding(
    non_uniform: bool,
    binding: &[u64],
    flag: u64,
    with_resources: bool,
) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]);
    for bits in [32, 8, 1] {
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[bits]);
    }
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]); // 5
    for (name, fields) in [
        ("dx.types.Handle", &[0, 5][..]),
        ("dx.types.ResBind", &[0, 1, 1, 1, 2][..]),
        ("dx.types.ResourceProperties", &[0, 1, 1][..]),
        ("dx.types.ResRet.f32", &[0, 4, 4, 4, 4, 1][..]),
    ] {
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, name);
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, fields);
    }
    let (index_name, index_op) = if non_uniform {
        ("dx.op.threadId.i32", DXOP_THREAD_ID)
    } else {
        ("dx.op.groupId.i32", DXOP_GROUP_ID)
    };
    let funcs: [(&str, &[u64]); 5] = [
        ("main", &[0, 0]),
        ("dx.op.createHandleFromBinding", &[0, 6, 1, 7, 1, 3]),
        ("dx.op.annotateHandle", &[0, 6, 1, 6, 8]),
        (index_name, &[0, 1, 1, 1]),
        (
            "dx.op.sampleLevel.f32",
            &[0, 9, 1, 6, 6, 4, 4, 4, 4, 1, 1, 1, 4],
        ),
    ];
    for (_, sig) in funcs {
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, sig);
    }
    w.end_subblock(4, tb);
    for i in 0..funcs.len() as u64 {
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10 + i, 0, u64::from(i > 0), 0]);
    }
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    let ints = [
        0i64,
        1,
        2,
        3,
        4,
        14,
        217,
        216,
        i64::from(index_op),
        62,
        1033,
    ];
    for (ty, constants) in [
        (1, &ints[..]),    // IDs 5..=15
        (2, &[0, 3][..]),  // IDs 16,17
        (3, &[0, -1][..]), // IDs 18,19
    ] {
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[ty]);
        for &v in constants {
            w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        }
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]);
    w.write_unabbrev(4, CST_CODE_AGGREGATE, binding); // 20: t0..3, space0
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[5, 5, 5, 17]); // 21: s0, space0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[8]);
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[7, 15]); // 22: Texture2D<float4>
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[10, 5]); // 23: Sampler
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0]); // 24
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 25
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 26
    w.end_subblock(4, cb);
    // 27: groupshared f32 sink so sampleLevel is live without adding resource bindings
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[4, 14, 0, 0, 0, 0]);
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, (name, _)) in funcs.iter().enumerate() {
        let mut fields = vec![id as u64];
        fields.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &fields);
    }
    w.end_subblock(4, vst);
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut call = |id: u64, fields: &[u64]| {
        let mut data = vec![0, 0];
        data.extend(fields.iter().map(|&x| id - x));
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &data);
    };
    // t[threadId.x] or t[groupId.x], sampled at LOD 0 with s0.
    call(28, &[3, 13, 5]);
    let index = if binding == [5, 5, 5, 16] { 5 } else { 28 }; // t0 or dynamic
    call(29, &[1, 11, 20, index, flag]);
    call(30, &[2, 12, 29, 22]);
    call(31, &[1, 11, 21, 5, 18]);
    call(32, &[2, 12, 31, 23]);
    call(33, &[4, 14, 30, 32, 24, 24, 25, 25, 5, 5, 26, 24]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[34 - 33, 0]); // 34
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[35 - 27, 35 - 34, 0, 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    let md = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    for v in [5, 6, 7, 9] {
        w.write_unabbrev(4, METADATA_VALUE, &[1, v]);
    }
    w.write_unabbrev(4, METADATA_NODE, &[1, 0, 0, 1, 1, 4, 3, 1, 0]); // id4: t0[4] Texture2D
    w.write_unabbrev(4, METADATA_NODE, &[1, 0, 0, 1, 1, 2, 1, 0]); // id5: s0
    w.write_unabbrev(4, METADATA_NODE, &[5]);
    w.write_unabbrev(4, METADATA_NODE, &[6]);
    w.write_unabbrev(4, METADATA_NODE, &[7, 0, 0, 8]);
    if with_resources {
        write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
        w.write_unabbrev(4, METADATA_NAMED_NODE, &[8]);
    }
    // dx.entryPoints with numthreads(4, 1, 1) so threadId.x can diverge within one group.
    write_str_rec(&mut w, 4, METADATA_STRING, "main");
    w.write_unabbrev(4, METADATA_VALUE, &[10, 0]);
    w.write_unabbrev(4, METADATA_NODE, &[4, 2, 2]);
    w.write_unabbrev(4, METADATA_NODE, &[4, 12]);
    w.write_unabbrev(4, METADATA_NODE, &[11, 10, 0, 0, 13]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[13]);
    w.end_subblock(4, md);
    w.end_subblock(2, mb);

    w.finish()
}

// Spec: https://github.khronos.org/SPIRV-Registry/extensions/EXT/SPV_EXT_descriptor_indexing.html
#[test]
fn dxil_sm66_resbind_texture_array_matches_non_uniform_capabilities() {
    for non_uniform in [false, true] {
        let bitcode = sm66_texture_array_bitcode(non_uniform);
        let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
        let bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &chunk)]);
        let container = parse_dxbc_container(&bytes).unwrap();
        let lowered =
            lower_dxil_container_to_spirv(&container, "srv_array", WaveTarget::Wave32, None)
                .unwrap();
        let insts = decode_spv_insts(&lowered.spirv.words);
        let has_cap = |cap| {
            insts
                .iter()
                .any(|(op, args)| *op == OP_CAPABILITY && args[0] == cap)
        };
        assert!(has_cap(CAP_RUNTIME_DESCRIPTOR_ARRAY));
        assert!(has_cap(CAP_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING));
        assert_eq!(has_cap(CAP_SHADER_NON_UNIFORM), non_uniform);
        assert_eq!(
            has_cap(CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
            non_uniform
        );
        assert!(!has_cap(CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING));
        let sample = insts
            .iter()
            .find(|(op, _)| *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD)
            .expect("sample must survive lowering");
        // Follow the sampled image back to the descriptor access, excluding the sampler.
        let definition = |op, id| {
            &insts
                .iter()
                .find(|(code, args)| *code == op && args[1] == id)
                .unwrap()
                .1
        };
        let combined = sample.1[2];
        let image = definition(OP_SAMPLED_IMAGE, combined)[2];
        let ptr = definition(OP_LOAD, image)[2];
        let index = definition(OP_ACCESS_CHAIN, ptr)[3];
        assert_eq!(lowered.workgroup_size, [4, 1, 1]);
        // Ignore signedness conversions and trace the index to the correct builtin's x lane.
        let mut source = index;
        while let Some((_, cast)) = insts
            .iter()
            .find(|(op, args)| *op == OP_BITCAST && args[1] == source)
        {
            source = cast[2];
        }
        let extract = definition(OP_COMPOSITE_EXTRACT, source);
        assert_eq!(&extract[3..], &[0]);
        let input = definition(OP_LOAD, extract[2])[2];
        let builtin = if non_uniform {
            BUILTIN_GLOBAL_INVOCATION_ID
        } else {
            BUILTIN_WORKGROUP_ID
        };
        assert!(insts
            .iter()
            .any(|(op, args)| *op == OP_DECORATE && args == &[input, DEC_BUILTIN, builtin]));
        let decorated: BTreeSet<_> = insts
            .iter()
            .filter(|(op, args)| *op == OP_DECORATE && args[1] == DEC_NON_UNIFORM)
            .map(|(_, args)| args[0])
            .collect();
        if non_uniform {
            assert_eq!(decorated, BTreeSet::from([ptr, image, combined]));
        } else {
            assert!(decorated.is_empty());
        }
        assert_eq!(lowered.bindings.len(), 2);
        assert_eq!(lowered.bindings[0].kind, DxbcBindingKind::TextureSrvArray);
        assert_eq!(lowered.bindings[1].kind, DxbcBindingKind::Sampler);
    }
}

#[test]
fn dxil_sm66_resbind_rejects_malformed_handles_before_sampling() {
    for (binding, flag, reason) in [
        (&[5, 8, 5][..], 19, "four fields"),
        (&[5, 8, 5, 16, 5], 19, "four fields"),
        (&[5, 8, 5, 9], 19, "class"),
        (&[5, 8, 5, 26], 19, "class"),
        (&[26, 8, 5, 16], 19, "lower"),
        (&[8, 5, 5, 16], 19, "bounds"),
        (&[5, 8, 5, 16], 26, "NonUniform"),
        (&[6, 8, 5, 16], 19, "Srv space 0 [1, 3]"),
        (&[5, 7, 5, 16], 19, "Srv space 0 [0, 2]"),
        (&[5, 8, 6, 16], 19, "Srv space 1 [0, 3]"),
    ] {
        let code = texture_array_with_binding(true, binding, flag, true);
        let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &code);
        let bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &chunk)]);
        let err = compile_dxbc_to_spirv(
            &bytes,
            "bad_binding",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .unwrap_err();
        let container = parse_dxbc_container(&bytes).unwrap();
        let reflection = extract_dxil_spirv_bindings_and_wg(&container).unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
        assert_eq!(reflection.to_string(), err.to_string());
    }
}

#[test]
fn dxil_sm66_resbind_does_not_collapse_an_undeclared_array_to_a_scalar() {
    let compile = |binding: &[u64]| {
        let code = texture_array_with_binding(true, binding, 19, false);
        let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &code);
        let bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &chunk)]);
        let container = parse_dxbc_container(&bytes).unwrap();
        (
            extract_dxil_spirv_bindings_and_wg(&container),
            compile_dxbc_to_spirv(
                &bytes,
                "no_metadata",
                WaveTarget::Wave32,
                None,
                (0, 0, 0),
                None,
            ),
        )
    };
    let (reflection, shader) = compile(&[5, 8, 5, 16]);
    for error in [reflection.unwrap_err(), shader.unwrap_err()] {
        assert!(error.to_string().contains("dx.resources"), "{error}");
    }
    // A single register still works without resource metadata.
    let (reflection, shader) = compile(&[5, 5, 5, 16]);
    assert_eq!(reflection.unwrap().2, shader.unwrap().0.bindings);
}

#[test]
fn dxil_sm66_resbind_unbounded_range_uses_absolute_register_without_overflow() {
    let mut module = parse_dxil_module(
        &sm66_texture_array_bitcode(false),
        Some((ShaderStage::Compute, 6, 6)),
        &[],
        &[],
    )
    .unwrap();
    module.resources = vec![DxilResDesc {
        class: DxilResClass::Srv,
        range_id: 0,
        global_val_id: None,
        reg: 2,
        space: 0,
        range_size: u32::MAX,
        shape: 12,
        elem_type: 9,
        stride_bytes: 4,
    }];
    // Resolve the handle only. No array of buffer descriptors is required.
    let values = [
        LlvmConstant::Int(DXOP_CREATE_HANDLE_FROM_BINDING.into()),
        LlvmConstant::Int(0),
        LlvmConstant::Int(2),
        LlvmConstant::Int(3),
        LlvmConstant::Int(u32::MAX.into()),
        LlvmConstant::Aggregate(vec![2, 4, 1, 1]),
        LlvmConstant::Aggregate(vec![1, 4, 1, 1]), // t0..unbounded
        LlvmConstant::Aggregate(vec![1, 2, 1, 1]), // t0..t2
        LlvmConstant::Int(DXOP_CREATE_HANDLE.into()),
    ]
    .into_iter()
    .map(|val| LlvmValue {
        ty: 0,
        name: None,
        kind: LlvmValueKind::Constant { ty: 0, val },
    })
    .collect::<Vec<_>>();
    let mut ctx = DxilSpirvCtx::new(&module);
    for (index, expected) in [(2, 2), (3, 3), (4, u32::MAX), (1, 2)] {
        ctx.emit_dxil_call(
            Some(9),
            0,
            "dx.op.createHandleFromBinding",
            &[0, 5, index, 1],
            &values,
        )
        .unwrap();
        assert!(matches!(
            ctx.val_map[&9],
            DxilLoweredVal::Handle {
                class: DxilResClass::Srv,
                reg,
                ..
            } if reg == expected
        ));
    }

    // Only the unbounded declaration includes UINT_MAX at base zero.
    module.resources[0].reg = 0;
    for (size, binding, expected) in [(u32::MAX, 6, u32::MAX), (3, 7, 0)] {
        module.resources[0].range_size = size;
        for (opcode, args) in [
            (DXOP_CREATE_HANDLE_FROM_BINDING, &[0, binding, 4, 1][..]),
            (DXOP_CREATE_HANDLE, &[8, 1, 1, 4, 1]),
        ] {
            let handle = decode_register_handle(opcode, args, &values, &module.resources).unwrap();
            let DxilLoweredVal::Handle { reg, .. } = handle else {
                panic!("expected a structured-buffer handle");
            };
            assert_eq!(reg, expected);
        }
    }
}

#[test]
fn dxil_sm66_resbind_and_legacy_array_operands_agree() {
    let module = parse_dxil_module(
        &sm66_texture_array_bitcode(true),
        Some((ShaderStage::Compute, 6, 6)),
        &[],
        &[],
    )
    .unwrap();
    let values = &module.entry_function.as_ref().unwrap().values;
    // The legacy encoding supplies SRV class and range ID separately.
    for (op, args) in [
        (DXOP_CREATE_HANDLE, &[11, 16, 5, 27, 19][..]),
        (DXOP_CREATE_HANDLE_FROM_BINDING, &[11, 16, 5, 27, 19]),
        (DXOP_CREATE_HANDLE_FROM_BINDING, &[11, 20, 27, 19]),
    ] {
        assert!(matches!(
            decode_register_handle(op, args, values, &module.resources),
            Ok(DxilLoweredVal::TextureArrayHandle {
                space: 0,
                base_reg: 0,
                index_val_id: 27,
                non_uniform: true,
                is_uav: false,
            })
        ));
    }
}

// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#rawbufferload
// Model both direct and annotated reads of t2[1].y and t3[1].y.
fn structured_array_bitcode(annotate: bool) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]);
    for bits in [32, 8, 1] {
        w.write_unabbrev(4, TYPE_CODE_INTEGER, &[bits]);
    }
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]);
    for (name, fields) in [
        ("dx.types.Handle", &[0, 4][..]),
        ("dx.types.ResBind", &[0, 1, 1, 1, 2]),
        ("dx.types.ResourceProperties", &[0, 1, 1]),
        ("dx.types.ResRet.i32", &[0, 1, 1, 1, 1, 1]),
        ("dx.types.Dimensions", &[0, 1, 1, 1, 1]),
    ] {
        write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, name);
        w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, fields);
    }
    let funcs: [(&str, &[u64]); 5] = [
        ("main", &[0, 0]),
        ("dx.op.createHandleFromBinding", &[0, 5, 1, 6, 1, 3]),
        ("dx.op.annotateHandle", &[0, 5, 1, 5, 7]),
        ("dx.op.rawBufferLoad.i32", &[0, 8, 1, 5, 1, 1, 2, 1]),
        ("dx.op.getDimensions", &[0, 9, 1, 5, 1]),
    ];
    for (_, sig) in funcs {
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, sig);
    }
    w.end_subblock(4, tb);
    for id in 0..5 {
        w.write_unabbrev(
            4,
            MODULE_CODE_FUNCTION,
            &[10 + id, 0, u64::from(id != 0), 0],
        );
    }
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    for (ty, ints) in [
        (1, &[0i64, 1, 2, 3, 4, 12, 16, 217, 216, 139, 72, 524][..]), // IDs 5..=16
        (2, &[0, 1]),                                                 // class, mask
        (3, &[0]),                                                    // uniform
    ] {
        w.write_unabbrev(4, CST_CODE_SETTYPE, &[ty]);
        for &v in ints {
            w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
        }
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]);
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[7, 8, 5, 17]); // 20: t2..t3
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]);
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[16, 11]); // 21: structured, stride 16
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 22: no mip level
    w.end_subblock(4, cb);
    // 23..=26: groupshared i32 sinks so both member loads and getDimensions stay live
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (id, (name, _)) in funcs.iter().enumerate() {
        let mut fields = vec![id as u64];
        fields.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &fields);
    }
    w.end_subblock(4, vst);
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut next = 27;
    let emit_call = |w: &mut BitcodeWriter, next: &mut u64, fields: &[u64]| -> u64 {
        let mut args = vec![0, 0];
        args.extend(fields.iter().map(|operand| *next - operand));
        w.write_unabbrev(4, FUNC_CODE_INST_CALL, &args);
        *next += 1;
        *next - 1
    };
    for (slot, index) in [7u64, 8].into_iter().enumerate() {
        let handle = emit_call(&mut w, &mut next, &[1, 12, 20, index, 19]);
        let srv = if annotate {
            emit_call(&mut w, &mut next, &[2, 13, handle, 21])
        } else {
            handle
        };
        let ld = emit_call(&mut w, &mut next, &[3, 14, srv, 6, 9, 18, 9]);
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[next - ld, 0]);
        let elt = next;
        next += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[next - (23 + slot as u64), next - elt, 0, 0],
        );
        let dims = emit_call(&mut w, &mut next, &[4, 15, srv, 22]);
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[next - dims, 0]);
        let dim_x = next;
        next += 1;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_STORE,
            &[next - (25 + slot as u64), next - dim_x, 0, 0],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    let md = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    for value in [5, 6, 7, 10, 11] {
        w.write_unabbrev(4, METADATA_VALUE, &[1, value]);
    }
    w.write_unabbrev(4, METADATA_NODE, &[2, 5]); // tag 1, stride 16
    w.write_unabbrev(4, METADATA_NODE, &[1, 0, 0, 1, 3, 3, 4, 1, 6]); // t2[2]
    w.write_unabbrev(4, METADATA_NODE, &[7]);
    w.write_unabbrev(4, METADATA_NODE, &[8, 0, 0, 0]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[8]);
    w.end_subblock(4, md);
    w.end_subblock(2, mb);
    w.finish()
}

// Map each SSBO pointer to its binding and evaluated word offset.
fn buffer_word_addresses(words: &[u32], variant: &str) -> BTreeMap<u32, (u32, u32)> {
    let mut bindings = BTreeMap::new();
    let mut values = BTreeMap::<u32, u32>::new();
    let mut addresses = BTreeMap::new();
    for (op, a) in decode_spv_insts(words) {
        let operand = |instruction: &str, id: u32| {
            *values.get(&id).unwrap_or_else(|| {
                panic!(
                    "{variant}, {instruction} %{} missing word operand %{id}",
                    a[1]
                )
            })
        };
        let value = match op {
            OP_CONSTANT => a[2],
            OP_I_ADD => match (values.get(&a[2]), values.get(&a[3])) {
                (Some(&x), Some(&y)) => x + y,
                _ => continue,
            },
            OP_I_MUL => match (values.get(&a[2]), values.get(&a[3])) {
                (Some(&x), Some(&y)) => x * y,
                _ => continue,
            },
            OP_SHIFT_LEFT_LOGICAL => match (values.get(&a[2]), values.get(&a[3])) {
                (Some(&x), Some(&y)) => x << y,
                _ => continue,
            },
            OP_SHIFT_RIGHT_LOGICAL => match (values.get(&a[2]), values.get(&a[3])) {
                (Some(&x), Some(&y)) => x >> y,
                _ => continue,
            },
            OP_DECORATE if a[1] == DEC_BINDING => {
                bindings.insert(a[0], a[2]);
                continue;
            }
            OP_ACCESS_CHAIN => {
                assert_eq!(a.len(), 5, "{variant}, OpAccessChain operands {a:?}");
                assert_eq!(
                    operand("OpAccessChain", a[3]),
                    0,
                    "{variant}, OpAccessChain %{} member",
                    a[1]
                );
                let binding = *bindings.get(&a[2]).unwrap_or_else(|| {
                    panic!(
                        "{variant}, OpAccessChain %{} missing Binding for %{}",
                        a[1], a[2]
                    )
                });
                addresses.insert(a[1], (binding, operand("OpAccessChain", a[4])));
                continue;
            }
            _ => continue,
        };
        values.insert(a[1], value);
    }
    addresses
}

fn buffer_load_words(words: &[u32], variant: &str) -> Vec<(u32, u32)> {
    let addresses = buffer_word_addresses(words, variant);
    decode_spv_insts(words)
        .into_iter()
        .filter(|(op, _)| *op == OP_LOAD)
        .map(|(_, a)| addresses[&a[2]])
        .collect()
}

#[test]
fn dxil_buffer_load_and_store_word_addresses_follow_resource_shape() {
    // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#bufferload
    // shape, stride in bytes, c0, c1, expected first word, use RawBuffer opcodes
    for (shape, stride, index, offset, word, raw_ops) in [
        (Some(11), 4, 0, 0, 0, false),
        (Some(11), 4, 4, 0, 1, false),
        (Some(11), 4, 12, 0, 3, false),
        (Some(11), 4, 12, 0, 3, true),
        (Some(10), 4, 7, 0, 7, false),
        (Some(12), 4, 4, 0, 4, false),
        (Some(12), 16, 2, 4, 9, false),
        (Some(12), 16, 2, 4, 9, true),
        (None, 4, 4, 0, 4, false),
        (None, 4, 4, 0, 1, true),
    ] {
        let mut module = parse_dxil_module(
            &structured_array_bitcode(false),
            Some((ShaderStage::Compute, 6, 6)),
            &[],
            &[],
        )
        .unwrap();
        let template = module.resources.remove(0);
        if let Some(shape) = shape {
            for class in [DxilResClass::Srv, DxilResClass::Uav] {
                module.resources.push(DxilResDesc {
                    class,
                    reg: 0,
                    range_size: 1,
                    shape,
                    stride_bytes: stride,
                    ..template.clone()
                });
            }
        }
        let f = module.entry_function.as_mut().unwrap();
        let (load, store) = if raw_ops {
            (DXOP_RAW_BUFFER_LOAD, DXOP_RAW_BUFFER_STORE)
        } else {
            (DXOP_BUFFER_LOAD, DXOP_BUFFER_STORE)
        };
        // Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#bufferstore
        let mask = if shape == Some(11) { 3 } else { 1 };
        let mut constant = |v: u32| {
            let id = f.values.len();
            f.values.push(LlvmValue {
                ty: 1,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 1,
                    val: LlvmConstant::Int(v.into()),
                },
            });
            id
        };
        let [zero, one, four, create] = [0, 1, 4, DXOP_CREATE_HANDLE].map(&mut constant);
        let [ld, st, c0, c1, write_mask] = [load, store, index, offset, mask].map(constant);
        let srv = f.values.len();
        let uav = srv + 1;
        let call = |res_id, ret_ty, name: &str, args: &[usize]| IrInstruction::Call {
            res_id,
            ret_ty,
            callee_id: 0,
            callee_name: format!("dx.op.{name}"),
            args: args.to_vec(),
        };
        let mut read = vec![ld, srv, c0, c1];
        let x = uav + 2;
        let y = uav + 4;
        let mut write = vec![st, uav, c0, c1, x, zero, zero, zero, write_mask];
        let (read_name, write_name) = if raw_ops {
            read.extend([one, four]);
            write.push(four);
            ("rawBufferLoad.i32", "rawBufferStore.i32")
        } else {
            ("bufferLoad.i32", "bufferStore.i32")
        };
        let handle = |id, class| {
            call(
                Some(id),
                5,
                "createHandle",
                &[create, class, zero, zero, zero],
            )
        };
        let first_lane = |agg, res_id| IrInstruction::ExtractVal {
            res_id,
            ty: 1,
            agg,
            indices: vec![0],
        };
        let mut block = vec![
            handle(srv, zero),
            handle(uav, one),
            call(Some(uav + 1), 8, read_name, &read),
            first_lane(uav + 1, x),
        ];
        if mask == 3 {
            read[1] = uav;
            block.push(call(Some(uav + 3), 8, read_name, &read));
            block.push(first_lane(uav + 3, y));
            write[5] = y;
        }
        block.push(call(None, 0, write_name, &write));
        block.push(IrInstruction::Ret { val: None });
        f.blocks = vec![block];
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(module.entry_function.as_ref().unwrap())
            .unwrap();
        let words = ctx.spv.finish();
        validate_spirv(&words).unwrap();
        let variant = format!("shape={shape:?}, c0={index}, c1={offset}, op={load}/{store}");
        // Follow only values that reach a store. Unused legacy load lanes can disappear.
        let addresses = buffer_word_addresses(&words, &variant);
        let mut sources = BTreeMap::new();
        let mut copies = Vec::new();
        for (op, a) in decode_spv_insts(&words) {
            match op {
                OP_LOAD => {
                    sources.insert(a[1], addresses[&a[2]]);
                }
                OP_BITCAST if sources.contains_key(&a[2]) => {
                    sources.insert(a[1], sources[&a[2]]);
                }
                OP_STORE => copies.push((sources[&a[1]], addresses[&a[0]])),
                _ => {}
            }
        }
        let mut expected = vec![((16, word), (64, word))];
        if mask == 3 {
            expected.push(((64, word), (64, word + 1)));
        }
        assert_eq!(copies, expected, "{variant}");
    }
}

#[test]
fn dxil_structured_array_reflects_and_loads_each_member() {
    for annotate in [false, true] {
        let bc = structured_array_bitcode(annotate);
        let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bc);
        let bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &chunk)]);
        let container = parse_dxbc_container(&bytes).unwrap();
        let (_, _, reflection) = extract_dxil_spirv_bindings_and_wg(&container).unwrap();
        let (compiled, _) = compile_dxil_to_spirv(
            &bytes,
            "structured_array",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .unwrap();
        assert_eq!(compiled.bindings, reflection);
        assert_eq!(reflection.len(), 2);
        for (srv, reg) in reflection.iter().zip([2, 3]) {
            assert_eq!(srv.kind, DxbcBindingKind::StructuredSrv);
            assert_eq!(
                (srv.space, srv.register, srv.spirv_binding),
                (0, reg, 16 + reg)
            );
            assert_eq!(srv.vec4_count_or_stride, 16, "t{reg}, annotate={annotate}");
        }
        let words = &compiled.spirv.words;
        let variant = format!("annotate={annotate}");
        assert_eq!(
            buffer_load_words(words, &variant),
            [(18, 5), (19, 5)],
            "{variant}, OpLoad binding and word"
        );
        let insts = decode_spv_insts(words);
        let mut queried = BTreeSet::new();
        for (_, length) in insts.iter().filter(|(op, _)| *op == OP_ARRAY_LENGTH) {
            let (_, decoration) = insts
                .iter()
                .find(|(op, a)| *op == OP_DECORATE && a[0] == length[2] && a[1] == DEC_BINDING)
                .unwrap_or_else(|| {
                    panic!(
                        "{variant}, OpArrayLength missing Binding for %{}",
                        length[2]
                    )
                });
            let binding = decoration[2];
            queried.insert(binding);
            let (div_op, division) = insts
                .iter()
                .find(|(op, a)| {
                    (*op == OP_U_DIV || *op == OP_SHIFT_RIGHT_LOGICAL) && a[2] == length[1]
                })
                .unwrap_or_else(|| {
                    panic!(
                        "{variant}, binding {binding} missing OpUDiv/OpShiftRightLogical for OpArrayLength %{}",
                        length[1]
                    )
                });
            let (_, divisor) = insts
                .iter()
                .find(|(op, a)| *op == OP_CONSTANT && a[1] == division[3])
                .unwrap_or_else(|| {
                    panic!(
                        "{variant}, binding {binding} missing OpConstant %{} for OpUDiv/OpShiftRightLogical",
                        division[3]
                    )
                });
            let effective_divisor = if *div_op == OP_SHIFT_RIGHT_LOGICAL {
                1u32 << divisor[2]
            } else {
                divisor[2]
            };
            assert_eq!(
                effective_divisor, 4,
                "{variant}, binding {binding} GetDimensions effective divisor for %{}",
                division[3]
            );
        }
        assert_eq!(
            queried,
            BTreeSet::from([18, 19]),
            "{variant}, OpArrayLength bindings"
        );
    }
}

#[test]
fn dxil_structured_array_legacy_slots_are_sparse_and_space_scoped() {
    for (base, count, reg, stride) in [
        (2, 1, 2, 4),
        (2, 2, 3, 4),
        (0, 3, 0, 8),
        (4, 3, 5, 12),
        (7, 3, 9, 16),
        (u32::MAX - 2, 3, u32::MAX, 32),
        (2, u32::MAX, u32::MAX, 16),
        (0, u32::MAX, u32::MAX, 16),
    ] {
        let mut module = parse_dxil_module(
            &structured_array_bitcode(false),
            Some((ShaderStage::Compute, 6, 6)),
            &[],
            &[],
        )
        .unwrap();
        let srv = &mut module.resources[0];
        srv.reg = base;
        srv.range_size = count;
        srv.stride_bytes = stride;
        // Keep a ByteAddressBuffer at the very same register in space 1.
        let raw = DxilResDesc {
            range_id: 1,
            space: 1,
            shape: 11,
            stride_bytes: 4,
            ..srv.clone()
        };
        module.resources.push(raw);
        let f = module.entry_function.as_mut().unwrap();
        let mut constant = |v: u32| {
            let id = f.values.len();
            f.values.push(LlvmValue {
                ty: 1,
                name: None,
                kind: LlvmValueKind::Constant {
                    ty: 1,
                    val: LlvmConstant::Int(v.into()),
                },
            });
            id
        };
        let [zero, one, four, index, create, load] =
            [0, 1, 4, reg, DXOP_CREATE_HANDLE, DXOP_RAW_BUFFER_LOAD].map(&mut constant);
        let h = f.values.len();
        let call = |id, ret_ty, name: &str, args: &[usize]| IrInstruction::Call {
            res_id: Some(id),
            ret_ty,
            callee_id: 0,
            callee_name: format!("dx.op.{name}"),
            args: args.to_vec(),
        };
        f.blocks = vec![vec![
            call(h, 5, "createHandle", &[create, zero, zero, index, zero]),
            call(
                h + 1,
                8,
                "rawBufferLoad.i32",
                &[load, h, one, zero, one, four],
            ),
            call(h + 2, 5, "createHandle", &[create, zero, one, index, zero]),
            call(
                h + 3,
                8,
                "rawBufferLoad.i32",
                &[load, h + 2, four, zero, one, four],
            ),
            IrInstruction::Ret { val: None },
        ]];
        let slots =
            resolve_dxil_resource_slots_scoped(&module.resources, Some(f), false, &BTreeMap::new())
                .unwrap();
        assert!(slots.tex_slots.is_empty());
        assert_eq!(slots.srv_buf_slots.len(), if base == reg { 2 } else { 4 });
        assert_eq!(slots.srv_buf_slots[&(0, reg)], (stride, Some(12)));
        assert_eq!(slots.srv_buf_slots[&(1, reg)], (4, Some(11)));

        let reflected = collect_dxil_bindings(&module).unwrap();
        let binding = |space| {
            reflected
                .iter()
                .find(|b| b.space == space && b.register == reg)
                .unwrap()
                .spirv_binding
        };
        assert_ne!(binding(0), binding(1));
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(module.entry_function.as_ref().unwrap())
            .unwrap();
        let words = ctx.spv.finish();
        validate_spirv(&words).unwrap();
        assert_eq!(
            buffer_load_words(&words, &format!("legacy t{reg}, stride={stride}")),
            [(binding(0), stride / 4), (binding(1), 1)]
        );
    }
}

#[test]
fn dxil_sm66_resbind_ballot_extractval_structured_stride_mask_and_gs_per_vertex_block() {
    // 1. decode_dxil_res_bind & decode_dxil_resource_properties helpers.
    let vals = vec![
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(2),
            },
        }, // 0: lower=2
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(5),
            },
        }, // 1: upper=5
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(0),
            },
        }, // 2: space=0
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(1),
            },
        }, // 3: resClass=1 (UAV)
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Aggregate(vec![0, 1, 2, 3]),
            },
        }, // 4: ResBind
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(12),
            },
        }, // 5: word0=StructuredBuffer(12)
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Int(16),
            },
        }, // 6: word1=structStride=16
        LlvmValue {
            ty: 0,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 0,
                val: LlvmConstant::Aggregate(vec![5, 6]),
            },
        }, // 7: ResourceProperties
    ];
    assert_eq!(decode_dxil_res_bind(4, &vals).unwrap(), (2, 5, 0, 1));
    assert_eq!(decode_dxil_resource_properties(7, &vals), Some((12, 16)));

    // 2. SM6.6 compute shader using:
    //    - createHandleFromBinding(217, %dx.types.ResBind{0,0,0,0}, 0, false) for StructuredBuffer t0 (stride=16)
    //    - rawBufferLoad(139, h, idx=1, off=4, mask=1, align=4) -> must emit OpIMul (stride) & only 1 SSBO OpLoad!
    //    - waveActiveBallot(116, true) + extractvalue %dx.types.fouri32 %b, 0 -> must emit OpCompositeExtract!
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 4: %dx.types.Handle
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 2]); // 5: %dx.types.ResBind
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1]); // 6: %dx.types.fouri32
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 1]); // 7: %dx.types.ResRet.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 5, 1, 3]); // 9: createHandleFromBinding
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 1, 4, 1, 1, 2, 1]); // 10: rawBufferLoad.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 3]); // 11: waveActiveBallot
    w.end_subblock(4, tb);

    // Functions: 0=main, 1=createHandleFromBinding, 2=rawBufferLoad.i32, 3=waveActiveBallot
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]);
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]);

    // Constants starting at val_id 4:
    // 4:i32 0, 5:i32 1, 6:i32 4, 7:i32 12, 8:i32 16, 9:i32 116(ballot), 10:i32 139(rawLoad), 11:i32 217(createFromBinding)
    // 12:i8 0, 13:i8 1, 14:i1 0, 15:i1 1, 16:ResBind{0,0,0,0}
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    for iv in [0i64, 1, 4, 12, 16, 116, 139, 217] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 12: i8 0 (SRV)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 13: i8 1 (mask=1)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]); // 14: i1 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(-1)]); // 15: i1 1
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]);
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[4, 4, 4, 12]); // 16: ResBind{0,0,0,SRV}
    w.end_subblock(4, cb);
    // 17: groupshared i32 sink so rawBufferLoad and ballot extracts remain live
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[1, 14, 0, 0, 0, 0]);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, sname) in [
        (0u64, "main"),
        (1, "dx.op.createHandleFromBinding"),
        (2, "dx.op.rawBufferLoad.i32"),
        (3, "dx.op.waveActiveBallot"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 18usize;
    let rel = |c: usize, id: usize| (c - id) as u64;
    // 18: load dynamic element index from groupshared val 17 so stride multiply isn't const-folded
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur, 17), 1, 0, 0]);
    let dyn_idx = cur;
    cur += 1;
    // 19: h = createHandleFromBinding(217, ResBind{0,0,0,0}, 0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, 11),
            rel(cur, 16),
            rel(cur, 4),
            rel(cur, 14),
        ],
    );
    let h_srv = cur;
    cur += 1;
    // 20: ret = rawBufferLoad(139, h_srv, idx=dyn_idx, off=4, mask=1, align=4)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, 10),
            rel(cur, h_srv),
            rel(cur, dyn_idx),
            rel(cur, 6),
            rel(cur, 13),
            rel(cur, 6),
        ],
    );
    let load_ret = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, load_ret), 0]);
    let mut acc = cur;
    cur += 1;
    // ballot = waveActiveBallot(116, true)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 3), rel(cur, 9), rel(cur, 15)],
    );
    let ballot_v = cur;
    cur += 1;
    // Exercise all four uint32 words of the WaveActiveBallot result.
    for word in 0..4 {
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, ballot_v), word]);
        let w_id = cur;
        cur += 1;
        w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, acc), rel(cur, w_id), 0]);
        acc = cur;
        cur += 1;
    }
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_STORE,
        &[rel(cur, 17), rel(cur, acc), 0, 0],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    // Minimal dx.resources metadata declaring SRV t0 as StructuredBuffer (shape=12) with stride=16.
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "t0"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 4]); // md 1: i32 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 5]); // md 2: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // md 3: i32 12 (StructuredBuffer)
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 4: i32 16 (stride)
                                                  // md 5: srv0 = [range_id=0, null, "t0", space=0, reg=0, size=1, shape=12, sample=0, props=[1, 16]]
    w.write_unabbrev(4, METADATA_NODE, &[3, 5]); // md 5: [1 (stride tag), 16]
    w.write_unabbrev(4, METADATA_NODE, &[2, 0, 1, 2, 2, 3, 4, 2, 6]); // md 6: srv0
    w.write_unabbrev(4, METADATA_NODE, &[7]); // md 7: srvs list
    w.write_unabbrev(4, METADATA_NODE, &[8, 0, 0, 0]); // md 8: dx.resources
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[8]);
    w.end_subblock(4, mdb);
    w.end_subblock(2, mb);

    let bc = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bc);
    let container_bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let container = parse_dxbc_container(&container_bytes).expect("parse SM6.6 container");
    let lowered =
        lower_dxil_container_to_spirv(&container, "dxil_sm66_spec", WaveTarget::Wave32, None)
            .expect("lower SM6.6 compute");
    validate_spirv(&lowered.spirv.words).expect("valid SM6.6 SPIR-V");

    let mut saw_imul = false;
    let mut access_ptrs = BTreeSet::new();
    let mut ssbo_load_count = 0usize;
    let mut ballot_id = 0u32;
    let mut extracted_words = Vec::new();
    let mut idx = 5usize;
    while idx < lowered.spirv.words.len() {
        let hdr = lowered.spirv.words[idx];
        let wc = ((hdr >> 16) as usize).max(1);
        let op = (hdr & 0xFFFF) as u16;
        if op == OP_I_MUL || op == OP_SHIFT_LEFT_LOGICAL {
            saw_imul = true;
        } else if op == OP_ACCESS_CHAIN && wc >= 3 {
            access_ptrs.insert(lowered.spirv.words[idx + 2]);
        } else if op == OP_LOAD && wc >= 4 && access_ptrs.contains(&lowered.spirv.words[idx + 3]) {
            ssbo_load_count += 1;
        } else if op == OP_GROUP_NON_UNIFORM_BALLOT && wc >= 3 {
            ballot_id = lowered.spirv.words[idx + 2];
        } else if op == OP_COMPOSITE_EXTRACT
            && wc >= 5
            && ballot_id != 0
            && lowered.spirv.words[idx + 3] == ballot_id
        {
            extracted_words.push(lowered.spirv.words[idx + 4]);
        }
        idx += wc;
    }
    assert!(
        saw_imul,
        "StructuredBuffer rawBufferLoad must emit stride scaling (OpIMul or strength-reduced OpShiftLeftLogical)"
    );
    assert_eq!(
        ssbo_load_count, 1,
        "rawBufferLoad mask=1 must only issue 1 SSBO OpLoad"
    );
    assert_eq!(extracted_words, [0, 1, 2, 3]);

    // 3. DXIL Geometry Shader with SV_Position input must use Block-decorated OpTypeStruct
    //    (OpMemberDecorate BuiltIn Position) per Vulkan VUID-Position-Position-04321.
    let mut gw = BitcodeWriter::new();
    let gmb = gw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    gw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let gtb = gw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    gw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[2]);
    gw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    gw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 1: void()
    gw.end_subblock(4, gtb);
    gw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[1, 0, 0, 0]);
    let gvst = gw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    let mut gops = vec![0u64];
    gops.extend(b"main".iter().map(|&b| u64::from(b)));
    gw.write_unabbrev(4, VST_CODE_ENTRY, &gops);
    gw.end_subblock(4, gvst);
    let gfb = gw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    gw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    gw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    gw.end_subblock(4, gfb);
    gw.end_subblock(2, gmb);
    let gs_bc = gw.finish();
    let gs_dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Geometry, 6, 0, &gs_bc);
    let gs_bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &gs_dxil_chunk)]);
    let mut gs_with_pos = parse_dxbc_container(&gs_bytes).expect("parse GS container");
    gs_with_pos
        .input_signature
        .push(crate::dxbc::DxbcSignatureElement {
            semantic_name: "SV_POSITION".to_owned(),
            semantic_index: 0,
            system_value_type: 1,
            component_type: 3,
            register: 0,
            mask: 0x0F,
            rw_mask: 0x0F,
        });
    let gs_spv =
        lower_dxil_container_to_spirv(&gs_with_pos, "dxil_gs_pos", WaveTarget::Wave32, None)
            .expect("lower DXIL GS with SV_Position");
    validate_spirv(&gs_spv.spirv.words).expect("valid DXIL GS SPIR-V");
    let mut saw_member_pos = false;
    let mut idx = 5usize;
    while idx < gs_spv.spirv.words.len() {
        let hdr = gs_spv.spirv.words[idx];
        let wc = ((hdr >> 16) as usize).max(1);
        let op = (hdr & 0xFFFF) as u16;
        if op == OP_MEMBER_DECORATE
            && wc >= 5
            && gs_spv.spirv.words[idx + 3] == DEC_BUILTIN
            && gs_spv.spirv.words[idx + 4] == BUILTIN_POSITION
        {
            saw_member_pos = true;
        }
        idx += wc;
    }
    assert!(
        saw_member_pos,
        "GS Input BuiltIn Position must use OpMemberDecorate on a Block struct"
    );
}

#[test]
fn dxil_ms_6_5_and_as_6_5_lower_to_valid_mesh_shader_spirv() {
    // 1. Amplification Shader (`as_6_5`, prog=14) exercising threadId, wavePrefixBitCount(136),
    //    waveAllBitCount(135), addrspace(3) payload promotion -> TaskPayloadWorkgroupEXT, and dispatchMesh(173).
    let mut aw = BitcodeWriter::new();
    let amb = aw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    aw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let atb = aw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    aw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    aw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    aw.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 1: i1
    aw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    aw.write_unabbrev(4, TYPE_CODE_ARRAY, &[32, 2]); // 3: [32 x i32]
    write_str_rec(&mut aw, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    aw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 3]); // 4: %struct.Payload
    aw.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 3]); // 5: %struct.Payload addrspace(3)*
    aw.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 3]); // 6: i32 addrspace(3)*
    aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void ()
    aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 8: i32 (i32, i32) [threadId]
    aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 1]); // 9: i32 (i32, i1) [waveBitCount]
    aw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 5]); // 10: void (i32,i32,i32,i32,Payload addrspace(3)*)
    aw.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 11: i8
    aw.end_subblock(4, atb);

    // Module values:
    // 0: s_Payload (global addrspace(3) %struct.Payload, flags = (3<<2)|2 = 14)
    aw.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[4, 14, 0, 0]);
    // 1: @main
    aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]);
    // 2: @dx.op.threadId.i32
    aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]);
    // 3: @dx.op.wavePrefixOp
    aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]);
    // 4: @dx.op.waveAllOp
    aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]);
    // 5: @dx.op.dispatchMesh.struct.Payload
    aw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]);

    let acb = aw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    aw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 6: 0
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 7: 1
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(93)]); // 8: 93
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(135)]); // 9: 135
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(136)]); // 10: 136
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(173)]); // 11: 173
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 12: 32
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(128)]); // 13: 128
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 14: 6
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 15: 5
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(10)]); // 16: 10
    aw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i1
    aw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 17: true
    aw.end_subblock(4, acb);

    let avst = aw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(vid, sname) in &[
        (0u64, "s_Payload"),
        (1, "main"),
        (2, "dx.op.threadId.i32"),
        (3, "dx.op.wavePrefixOp"),
        (4, "dx.op.waveAllOp"),
        (5, "dx.op.dispatchMesh.struct.Payload"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.bytes().map(u64::from));
        aw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    aw.end_subblock(4, avst);

    let afb = aw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    aw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut acur = 18usize;
    let arel = |c: usize, id: usize| (c - id) as u64;
    // 18: dtid = threadId(93, 0)
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, arel(acur, 2), arel(acur, 8), arel(acur, 6)],
    );
    let dtid = acur;
    acur += 1;
    // 19: prefix = wavePrefixOp(136, true)
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, arel(acur, 3), arel(acur, 10), arel(acur, 17)],
    );
    let prefix = acur;
    acur += 1;
    // 20: gep s_Payload, 0, 0, prefix
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[
            1,
            4,
            arel(acur, 0),
            arel(acur, 6),
            arel(acur, 6),
            arel(acur, prefix),
        ],
    );
    let p_slot = acur;
    acur += 1;
    // store dtid -> p_slot
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_STORE,
        &[arel(acur, p_slot), arel(acur, dtid), 0, 0],
    );
    // 21: total = waveAllOp(135, true)
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, arel(acur, 4), arel(acur, 9), arel(acur, 17)],
    );
    let total = acur;
    acur += 1;
    // dispatchMesh(173, total, 1, 1, s_Payload)
    aw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            arel(acur, 5),
            arel(acur, 11),
            arel(acur, total),
            arel(acur, 7),
            arel(acur, 7),
            arel(acur, 0),
        ],
    );
    aw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    aw.end_subblock(4, afb);

    // AS Metadata
    let amdb = aw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut aw, 4, METADATA_STRING, "as"); // md 0 (1-based)
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // md 1: i32 6
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // md 2: i32 5
    aw.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: !{"as", 6, 5}
    write_str_rec(&mut aw, 4, METADATA_STRING, "main"); // md 4
    aw.write_unabbrev(4, METADATA_VALUE, &[7, 1]); // md 5: @main
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // md 6: i32 32
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // md 7: i32 1
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // md 8: i32 10 (kDxilASStateTag)
    aw.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // md 9: i32 128
    aw.write_unabbrev(4, METADATA_NODE, &[7, 8, 8]); // md 10: !{32, 1, 1}
    aw.write_unabbrev(4, METADATA_NODE, &[11, 10]); // md 11: !{!{32,1,1}, 128}
    aw.write_unabbrev(4, METADATA_NODE, &[9, 12]); // md 12: !{10, md11}
    aw.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 0, 13]); // md 13: ep
    write_str_rec(&mut aw, 4, METADATA_NAME, "dx.shaderModel");
    aw.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut aw, 4, METADATA_NAME, "dx.entryPoints");
    aw.write_unabbrev(4, METADATA_NAMED_NODE, &[13]);
    aw.end_subblock(4, amdb);
    aw.end_subblock(2, amb);

    let as_bc = aw.finish();
    let as_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Amplification, 6, 5, &as_bc);
    let as_container_bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &as_chunk)]);
    let as_container = parse_dxbc_container(&as_container_bytes).expect("parse AS container");
    let as_spv =
        lower_dxil_container_to_spirv(&as_container, "dxil_as_6_5", WaveTarget::Wave32, None)
            .expect("lower DXIL as_6_5");
    assert_eq!(as_spv.stage, ShaderStage::Amplification);
    assert_eq!(as_spv.workgroup_size, [32, 1, 1]);
    validate_spirv(&as_spv.spirv.words).expect("valid DXIL as_6_5 SPIR-V");

    let mut saw_task_ep = false;
    let mut saw_mesh_cap = false;
    let mut saw_ballot_cnt = 0usize;
    let mut saw_task_payload_var = false;
    let mut saw_emit_tasks = false;
    let mut aidx = 5usize;
    while aidx < as_spv.spirv.words.len() {
        let hdr = as_spv.spirv.words[aidx];
        let wc = ((hdr >> 16) as usize).max(1);
        let op = (hdr & 0xFFFF) as u16;
        if op == OP_CAPABILITY && as_spv.spirv.words.get(aidx + 1) == Some(&CAP_MESH_SHADING_EXT) {
            saw_mesh_cap = true;
        } else if op == OP_ENTRY_POINT
            && as_spv.spirv.words.get(aidx + 1) == Some(&EXEC_MODEL_TASK_EXT)
        {
            saw_task_ep = true;
        } else if op == OP_VARIABLE
            && as_spv.spirv.words.get(aidx + 3) == Some(&SC_TASK_PAYLOAD_WORKGROUP_EXT)
        {
            saw_task_payload_var = true;
        } else if op == OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT {
            saw_ballot_cnt += 1;
        } else if op == OP_EMIT_MESH_TASKS_EXT {
            saw_emit_tasks = true;
        }
        aidx += wc;
    }
    assert!(saw_mesh_cap && saw_task_ep && saw_task_payload_var && saw_emit_tasks);
    assert_eq!(
        saw_ballot_cnt, 2,
        "must lower both WavePrefixBitCount and WaveAllBitCount"
    );

    // 2. Mesh Shader (`ms_6_5`, prog=13) with getMeshPayload(170), setMeshOutputCounts(168),
    //    storeVertexOutput(171) [SV_Position + Flat int COLOR0], storePrimitiveOutput(172) [PerPrimitive], emitIndices(169).
    let mut mw = BitcodeWriter::new();
    let mmb = mw.enter_subblock(2, MODULE_BLOCK_ID, 4);
    mw.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);
    let mtb = mw.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    mw.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[14]);
    mw.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    mw.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: float
    mw.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    mw.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    mw.write_unabbrev(4, TYPE_CODE_ARRAY, &[32, 2]); // 4: [32 x i32]
    write_str_rec(&mut mw, 4, TYPE_CODE_STRUCT_NAME, "struct.Payload");
    mw.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5: %struct.Payload
    mw.write_unabbrev(4, TYPE_CODE_POINTER, &[5, 0]); // 6: %struct.Payload*
    mw.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 0]); // 7: i32*
    mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8: void ()
    mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2]); // 9: %struct.Payload* (i32) [getMeshPayload]
    mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2]); // 10: void (i32, i32, i32) [setMeshOutputCounts]
    mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 2, 2]); // 11: void (i32,i32,i32,i32,i32) [emitIndices]
    mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 1, 2]); // 12: void (i32,i32,i32,i8,float,i32) [storeOutput.f32]
    mw.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2, 2, 3, 2, 2]); // 13: void (i32,i32,i32,i8,i32,i32) [storeOutput.i32]
    mw.end_subblock(4, mtb);

    mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]); // 0: @main
    mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 1: getMeshPayload
    mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 2: setMeshOutputCounts
    mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 3: emitIndices
    mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 4: storeVertexOutput.f32
    mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 5: storeVertexOutput.i32
    mw.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 6: storePrimitiveOutput.f32

    let mcb = mw.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    mw.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 7: 0
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 8: 1
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 9: 2
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 10: 3
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 11: 6
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 12: 5
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 13: 9 (kDxilMSStateTag / float comp)
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(64)]); // 14: 64
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(126)]); // 15: 126
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(128)]); // 16: 128
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(168)]); // 17: 168
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(169)]); // 18: 169
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(170)]); // 19: 170
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(171)]); // 20: 171
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(172)]); // 21: 172
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 22: 4 (interp / row)
    mw.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    mw.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 23: i8 0
    mw.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // float
    mw.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 24: 1.0f
    mw.end_subblock(4, mcb);

    let mvst = mw.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for &(vid, sname) in &[
        (0u64, "main"),
        (1, "dx.op.getMeshPayload.struct.Payload"),
        (2, "dx.op.setMeshOutputCounts"),
        (3, "dx.op.emitIndices"),
        (4, "dx.op.storeVertexOutput.f32"),
        (5, "dx.op.storeVertexOutput.i32"),
        (6, "dx.op.storePrimitiveOutput.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.bytes().map(u64::from));
        mw.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    mw.end_subblock(4, mvst);

    let mfb = mw.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    mw.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut mcur = 25usize;
    let mrel = |c: usize, id: usize| (c - id) as u64;
    // 25: payload = getMeshPayload(170)
    mw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, mrel(mcur, 1), mrel(mcur, 19)],
    );
    let pl = mcur;
    mcur += 1;
    // 26: elem_ptr = gep payload, 0, 0, 0
    mw.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[
            1,
            5,
            mrel(mcur, pl),
            mrel(mcur, 7),
            mrel(mcur, 7),
            mrel(mcur, 7),
        ],
    );
    let elem_ptr = mcur;
    mcur += 1;
    // 27: meshlet_idx = load elem_ptr
    mw.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[mrel(mcur, elem_ptr), 0, 0]);
    let m_idx = mcur;
    mcur += 1;
    // setMeshOutputCounts(168, 3, 1)
    mw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            mrel(mcur, 2),
            mrel(mcur, 17),
            mrel(mcur, 10),
            mrel(mcur, 8),
        ],
    );
    // storeVertexOutput.f32(171, sig=0[SV_Pos], row=0, col=0, val=1.0, vtx=0)
    mw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            mrel(mcur, 4),
            mrel(mcur, 20),
            mrel(mcur, 7),
            mrel(mcur, 7),
            mrel(mcur, 23),
            mrel(mcur, 24),
            mrel(mcur, 7),
        ],
    );
    // storeVertexOutput.i32(171, sig=1[COLOR0], row=0, col=0, val=m_idx, vtx=0)
    mw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            mrel(mcur, 5),
            mrel(mcur, 20),
            mrel(mcur, 8),
            mrel(mcur, 7),
            mrel(mcur, 23),
            mrel(mcur, m_idx),
            mrel(mcur, 7),
        ],
    );
    // storePrimitiveOutput.f32(172, sig=0[PRIMCOLOR], row=0, col=0, val=1.0, prim=0)
    mw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            mrel(mcur, 6),
            mrel(mcur, 21),
            mrel(mcur, 7),
            mrel(mcur, 7),
            mrel(mcur, 23),
            mrel(mcur, 24),
            mrel(mcur, 7),
        ],
    );
    // emitIndices(169, 0, 0, 1, 2)
    mw.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            mrel(mcur, 3),
            mrel(mcur, 18),
            mrel(mcur, 7),
            mrel(mcur, 7),
            mrel(mcur, 8),
            mrel(mcur, 9),
        ],
    );
    mw.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    mw.end_subblock(4, mfb);

    // MS Metadata including vertex sigs (SV_Position + uint COLOR0) & primitive sig (PRIMCOLOR) & kDxilMSStateTag(9)
    let mmdb = mw.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut mw, 4, METADATA_STRING, "ms"); // md 0 (1-based: 1)
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // md 1 (2): i32 6
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // md 2 (3): i32 5
    mw.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3 (4): !{"ms", 6, 5}
    write_str_rec(&mut mw, 4, METADATA_STRING, "main"); // md 4 (5)
    mw.write_unabbrev(4, METADATA_VALUE, &[8, 0]); // md 5 (6): @main
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // md 6 (7): i32 0
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // md 7 (8): i32 1
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // md 8 (9): i32 2
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // md 9 (10): i32 3
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // md 10 (11): i32 5 (U32 comp_type)
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 13]); // md 11 (12): i32 9 (F32 comp_type / MSStateTag)
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 22]); // md 12 (13): i32 4 (Flat / rows=4)
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // md 13 (14): i32 64
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // md 14 (15): i32 126
    mw.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // md 15 (16): i32 128
    write_str_rec(&mut mw, 4, METADATA_STRING, "SV_Position"); // md 16 (17)
    write_str_rec(&mut mw, 4, METADATA_STRING, "COLOR"); // md 17 (18)
    write_str_rec(&mut mw, 4, METADATA_STRING, "PRIMCOLOR"); // md 18 (19)
    mw.write_unabbrev(4, METADATA_NODE, &[7]); // md 19 (20): !{0} sem idx
                                               // sig 0: SV_Position: [sig=0(7), name=17, comp=9(12), semkind=3(10), idx={0}(20), interp=4(13), rows=1(8), cols=4(13), srow=0(7), scol=0(7)]
    mw.write_unabbrev(4, METADATA_NODE, &[7, 17, 12, 10, 20, 13, 8, 13, 7, 7]); // md 20 (21)
                                                                                // sig 1: COLOR0 (uint U32=5(11), start_row=1(8)):
    mw.write_unabbrev(4, METADATA_NODE, &[8, 18, 11, 7, 20, 8, 8, 8, 8, 7]); // md 21 (22)
                                                                             // prim sig 0: PRIMCOLOR (float F32=9(12), start_row=2(9)):
    mw.write_unabbrev(4, METADATA_NODE, &[7, 19, 12, 7, 20, 13, 8, 13, 9, 7]); // md 22 (23)
    mw.write_unabbrev(4, METADATA_NODE, &[21, 22]); // md 23 (24): vtx_out_list
    mw.write_unabbrev(4, METADATA_NODE, &[23]); // md 24 (25): prim_out_list
    mw.write_unabbrev(4, METADATA_NODE, &[0, 24, 25]); // md 25 (26): !{null, vtx, prim}
    mw.write_unabbrev(4, METADATA_NODE, &[16, 8, 8]); // md 26 (27): !{128, 1, 1}
    mw.write_unabbrev(4, METADATA_NODE, &[27, 14, 15, 9, 16]); // md 27 (28): !{!{128,1,1}, 64, 126, 2, 128}
    mw.write_unabbrev(4, METADATA_NODE, &[12, 28]); // md 28 (29): !{9, md27}
    mw.write_unabbrev(4, METADATA_NODE, &[6, 5, 26, 0, 29]); // md 29 (30): ep
    write_str_rec(&mut mw, 4, METADATA_NAME, "dx.shaderModel");
    mw.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut mw, 4, METADATA_NAME, "dx.entryPoints");
    mw.write_unabbrev(4, METADATA_NAMED_NODE, &[29]);
    mw.end_subblock(4, mmdb);
    mw.end_subblock(2, mmb);

    let ms_bc = mw.finish();
    let ms_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Mesh, 6, 5, &ms_bc);
    let ms_container_bytes = crate::dxbc::build_dxbc_container(&[(b"DXIL", &ms_chunk)]);
    let ms_container = parse_dxbc_container(&ms_container_bytes).expect("parse MS container");
    let ms_spv =
        lower_dxil_container_to_spirv(&ms_container, "dxil_ms_6_5", WaveTarget::Wave32, None)
            .expect("lower DXIL ms_6_5");
    assert_eq!(ms_spv.stage, ShaderStage::Mesh);
    assert_eq!(ms_spv.workgroup_size, [128, 1, 1]);
    validate_spirv(&ms_spv.spirv.words).expect("valid DXIL ms_6_5 SPIR-V");

    let mut saw_mesh_ep = false;
    let mut saw_set_outputs = false;
    let mut saw_per_prim = false;
    let mut saw_flat = false;
    let mut saw_tri_indices = false;
    let mut saw_payload_var = false;
    let mut midx = 5usize;
    while midx < ms_spv.spirv.words.len() {
        let hdr = ms_spv.spirv.words[midx];
        let wc = ((hdr >> 16) as usize).max(1);
        let op = (hdr & 0xFFFF) as u16;
        if op == OP_ENTRY_POINT && ms_spv.spirv.words.get(midx + 1) == Some(&EXEC_MODEL_MESH_EXT) {
            saw_mesh_ep = true;
        } else if op == OP_SET_MESH_OUTPUTS_EXT {
            saw_set_outputs = true;
        } else if op == OP_DECORATE
            && ms_spv.spirv.words.get(midx + 2) == Some(&DEC_PER_PRIMITIVE_EXT)
        {
            saw_per_prim = true;
        } else if op == OP_DECORATE && ms_spv.spirv.words.get(midx + 2) == Some(&DEC_FLAT) {
            saw_flat = true;
        } else if op == OP_DECORATE
            && ms_spv.spirv.words.get(midx + 2) == Some(&DEC_BUILTIN)
            && ms_spv.spirv.words.get(midx + 3) == Some(&BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT)
        {
            saw_tri_indices = true;
        } else if op == OP_VARIABLE
            && ms_spv.spirv.words.get(midx + 3) == Some(&SC_TASK_PAYLOAD_WORKGROUP_EXT)
        {
            saw_payload_var = true;
        }
        midx += wc;
    }
    assert!(
        saw_mesh_ep
            && saw_set_outputs
            && saw_per_prim
            && saw_flat
            && saw_tri_indices
            && saw_payload_var,
        "missing MeshEXT SPIR-V emission items: ep={saw_mesh_ep} set={saw_set_outputs} per_prim={saw_per_prim} flat={saw_flat} tri={saw_tri_indices} payload={saw_payload_var}"
    );
}

#[test]
fn dxil_sm6_quad_swap_and_quad_broadcast_emit_valid_spirv() {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[9]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2: i8
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 3: float
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 4: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 1, 1, 2, 1]); // 5: loadInput.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 3, 2]); // 6: quadOp.f32(i32, f32, i8)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 1, 3, 1]); // 7: quadReadLaneAt.f32(i32, f32, i32)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 2, 3]); // 8: storeOutput.f32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 0, 0]); // 0 ps_main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 1 loadInput.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 2 quadOp.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 3 quadReadLaneAt.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 4 storeOutput.f32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 6: i32 0
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "ps_main"),
        (1, "dx.op.loadInput.f32"),
        (2, "dx.op.quadOp.f32"),
        (3, "dx.op.quadReadLaneAt.f32"),
        (4, "dx.op.storeOutput.f32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "ps"); // 0 (1-based: 1)
    w.write_unabbrev(4, METADATA_VALUE, &[1, 5]); // 1 (2): i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // 2 (3): i32 0
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3 (4): {"ps", 6, 0}
    w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]); // 4 (5): entry tuple
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[4]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[5]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 7: LOAD_INPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 8: STORE_OUTPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(123)]); // 9: QUAD_OP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(122)]); // 10: QUAD_READ_LANE_AT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 11: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 12: i32 3 (lane 3)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 13: i8 0 (col / ReadAcrossX)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 14: i8 1 (ReadAcrossY)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 15: i8 2 (ReadAcrossDiagonal)
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Inst 16: x = loadInput(4, sig=0, row=0, col=0, vertex=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(16, 1),
            rel(16, 7),
            rel(16, 11),
            rel(16, 11),
            rel(16, 13),
            rel(16, 11),
        ],
    );
    // Inst 17: qx = quadOp(123, x, 0=Horizontal)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(17, 2), rel(17, 9), rel(17, 16), rel(17, 13)],
    );
    // Inst 18: qy = quadOp(123, qx, 1=Vertical)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(18, 2), rel(18, 9), rel(18, 17), rel(18, 14)],
    );
    // Inst 19: qd = quadOp(123, qy, 2=Diagonal)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(19, 2), rel(19, 9), rel(19, 18), rel(19, 15)],
    );
    // Inst 20: qb = quadReadLaneAt(122, qd, 3)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(20, 3), rel(20, 10), rel(20, 19), rel(20, 12)],
    );
    // Inst 21: storeOutput(5, sig=0, row=0, col=0, qb)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(21, 4),
            rel(21, 8),
            rel(21, 11),
            rel(21, 11),
            rel(21, 13),
            rel(21, 20),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let raw_bc = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, &raw_bc);
    let dxbc = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let (compiled, _) = compile_dxil_to_spirv(
        &dxbc,
        "sm6_quad_ps",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile SM6.0 quad intrinsics pixel shader");
    assert_eq!(compiled.stage, ShaderStage::Fragment);
    validate_spirv(&compiled.spirv.words).expect("valid SM6.0 quad SPIR-V");

    let mut saw_quad_cap = false;
    let mut quad_swap_count = 0usize;
    let mut quad_bcast_count = 0usize;
    let mut idx = 5usize;
    while idx < compiled.spirv.words.len() {
        let hdr = compiled.spirv.words[idx];
        let wc = ((hdr >> 16) as usize).max(1);
        let op = (hdr & 0xFFFF) as u16;
        if op == OP_CAPABILITY
            && compiled.spirv.words.get(idx + 1) == Some(&CAP_GROUP_NON_UNIFORM_QUAD)
        {
            saw_quad_cap = true;
        } else if op == OP_GROUP_NON_UNIFORM_QUAD_SWAP {
            quad_swap_count += 1;
        } else if op == OP_GROUP_NON_UNIFORM_QUAD_BROADCAST {
            quad_bcast_count += 1;
        }
        idx += wc;
    }
    assert!(
        saw_quad_cap && quad_swap_count == 3 && quad_bcast_count == 1,
        "expected Quad cap + 3 swaps + 1 broadcast: cap={saw_quad_cap} swaps={quad_swap_count} bcast={quad_bcast_count}"
    );
}

#[test]
fn dxil_sm6_switch_absolute_case_constants_with_relative_ids() {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]); // use_relative = true

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[6]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 2: i8
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 3: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 1, 2, 1]); // 4: loadInput.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 2, 1]); // 5: storeOutput.i32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[3, 0, 0, 0]); // 0 ps_main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[4, 0, 1, 0]); // 1 loadInput.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 1, 0]); // 2 storeOutput.i32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 3: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 4: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 5: case 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 6: case 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 7: case 9
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 8: LOAD_INPUT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(5)]); // 9: STORE_OUTPUT
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 10: i8 0
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "ps_main"),
        (1, "dx.op.loadInput.i32"),
        (2, "dx.op.storeOutput.i32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "ps");
    w.write_unabbrev(4, METADATA_VALUE, &[1, 3]);
    w.write_unabbrev(4, METADATA_VALUE, &[1, 4]);
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]);
    w.write_unabbrev(4, METADATA_NODE, &[0, 0, 0, 0]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[4]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[5]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[6]);
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Inst 11 (bb0): cond = loadInput(4, sig=0, row=0, col=0, undef=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(11, 1),
            rel(11, 8),
            rel(11, 4),
            rel(11, 4),
            rel(11, 10),
            rel(11, 4),
        ],
    );
    // Terminator (bb0): switch i32 %cond, label %bb4 [ i32 2 -> 1, i32 5 -> 2, i32 9 -> 3 ]
    // cond uses relative ID (cur_val_id=12 -> rel=1 -> 11); case constants use absolute IDs (5, 6, 7).
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_SWITCH,
        &[1, rel(12, 11), 4, 5, 1, 6, 2, 7, 3],
    );
    // bb1, bb2, bb3, bb4 -> br bb5
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[5]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[5]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[5]);
    w.write_unabbrev(4, FUNC_CODE_INST_BR, &[5]);
    // Inst 12 (bb5): %phi = phi [5, bb1], [6, bb2], [7, bb3], [4, bb4]
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_PHI,
        &[
            1,
            encode_signed_vbr((12isize - 5isize) as i64),
            1,
            encode_signed_vbr((12isize - 6isize) as i64),
            2,
            encode_signed_vbr((12isize - 7isize) as i64),
            3,
            encode_signed_vbr((12isize - 4isize) as i64),
            4,
        ],
    );
    // Inst 13 (bb5): storeOutput(5, sig=0, row=0, col=0, phi)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(13, 2),
            rel(13, 9),
            rel(13, 4),
            rel(13, 4),
            rel(13, 10),
            rel(13, 12),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let raw_bc = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, &raw_bc);
    let dxbc = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let (compiled, _) = compile_dxil_to_spirv(
        &dxbc,
        "sm6_switch_abs_cases_ps",
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile SM6.0 switch shader");
    validate_spirv(&compiled.spirv.words).expect("valid SM6.0 switch SPIR-V");

    let mut switch_literals: Vec<u32> = Vec::new();
    let mut idx = 5usize;
    while idx < compiled.spirv.words.len() {
        let hdr = compiled.spirv.words[idx];
        let wc = ((hdr >> 16) as usize).max(1);
        let op = (hdr & 0xFFFF) as u16;
        if op == OP_SWITCH && wc >= 3 {
            let pairs = &compiled.spirv.words[idx + 3..idx + wc];
            if pairs.len() == 6 {
                for chunk in pairs.chunks_exact(2) {
                    switch_literals.push(chunk[0]);
                }
            }
        }
        idx += wc;
    }
    assert_eq!(switch_literals, vec![2, 5, 9]);
}

#[test]
fn dxil_is_6_3_intersection_and_multi_payload_compile_and_validate() {
    let mut w = BitcodeWriter::new();
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types (0..24):
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[25]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 4: i1
    w.write_unabbrev(4, TYPE_CODE_VECTOR, &[3, 1]); // 5: <3 x f32>
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "struct.ProceduralPrimitiveAttributes",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.RayPayload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.ShadowRayPayload");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 8
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "struct.RaytracingAccelerationStructure",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 9
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[9, 0]); // 10: Scene*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[6, 0]); // 11: Attrib*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[5, 0]); // 12: <3 x f32>*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 0]); // 13: RayPayload*
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[8, 0]); // 14: ShadowRayPayload*
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 15
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 16: void()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 3]); // 17: f32(i32, i8)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 2, 2, 3]); // 18: f32(i32, i32, i8)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 19: i32(i32)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 2, 1, 2, 11]); // 20: reportHit
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 15, 2, 9]); // 21: createHandleForLib
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 15, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 13],
    ); // 22: traceRay RayPayload
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 0, 2, 15, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 14],
    ); // 23: traceRay ShadowRayPayload
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 13, 11]); // 24: chs(Payload*, Attrib*)
    w.end_subblock(4, tb);

    // Global (0) and functions (1..10):
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[10, 0, 0, 0, 0, 0]); // 0: @Scene
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 0, 0]); // 1: MyIntersectionShader
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[24, 0, 0, 0]); // 2: MyClosestHitRecursive
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[21, 0, 1, 0]); // 3: createHandleForLib
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 4: objectRayOrigin
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[17, 0, 1, 0]); // 5: objectRayDirection
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[18, 0, 1, 0]); // 6: objectToWorld
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[19, 0, 1, 0]); // 7: rayFlags
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[20, 0, 1, 0]); // 8: reportHit
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[22, 0, 1, 0]); // 9: traceRay RayPayload
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[23, 0, 1, 0]); // 10: traceRay ShadowRayPayload

    // Module constants (11..30):
    let cb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    for iv in [
        0i64, 1, 2, 3, 6, 8, 9, 10, 16, 144, 149, 150, 151, 157, 158, 160, 255,
    ] {
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(iv)]);
    }
    // 11:0, 12:1, 13:2, 14:3, 15:6, 16:8, 17:9, 18:10, 19:16, 20:144, 21:149, 22:150, 23:151, 24:157, 25:158, 26:160, 27:255
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 28: i8 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    for fv in [0.0f32, 1.0, 100.0] {
        w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(fv.to_bits())]);
    }
    // 29:0.0, 30:1.0, 31:100.0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[5]); // <3 x f32>
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 32: <3 x f32> undef
    w.end_subblock(4, cb);

    let is_mangled = "\u{1}?MyIntersectionShader@@YAXXZ";
    let ch_mangled =
        "\u{1}?MyClosestHitRecursive@@YAXURayPayload@@UProceduralPrimitiveAttributes@@@Z";
    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, sname) in [
        (0u64, "Scene"),
        (1, is_mangled),
        (2, ch_mangled),
        (
            3,
            "dx.op.createHandleForLib.struct.RaytracingAccelerationStructure",
        ),
        (4, "dx.op.objectRayOrigin.f32"),
        (5, "dx.op.objectRayDirection.f32"),
        (6, "dx.op.objectToWorld.f32"),
        (7, "dx.op.rayFlags.i32"),
        (8, "dx.op.reportHit.struct.ProceduralPrimitiveAttributes"),
        (9, "dx.op.traceRay.struct.RayPayload"),
        (10, "dx.op.traceRay.struct.ShadowRayPayload"),
    ] {
        let mut ops = vec![vid];
        ops.extend(sname.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let rel = |c: u64, id: u64| c - id;

    // Body 0: MyIntersectionShader (cur starts at 33)
    let fb0 = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = 33u64;
    w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[6, 5, 11, 3]); // 33: attr
    let attr_ptr = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 4), rel(cur, 21), rel(cur, 28)],
    ); // 34: objectRayOrigin
    let ox = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 5), rel(cur, 22), rel(cur, 28)],
    ); // 35: objectRayDirection
    let dx = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 6), rel(cur, 23), rel(cur, 11), rel(cur, 28)],
    ); // 36: objectToWorld
    let m00 = cur;
    cur += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(cur, 7), rel(cur, 20)]); // 37: rayFlags
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_INSERTELT,
        &[rel(cur, 32), rel(cur, ox), rel(cur, 11)],
    ); // 38
    let v1 = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_INSERTELT,
        &[rel(cur, v1), rel(cur, dx), rel(cur, 12)],
    ); // 39
    let v2 = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_INSERTELT,
        &[rel(cur, v2), rel(cur, m00), rel(cur, 13)],
    ); // 40
    let norm_v = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 6, rel(cur, attr_ptr), rel(cur, 11), rel(cur, 11)],
    ); // 41
    let field_ptr = cur;
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_STORE,
        &[rel(cur, field_ptr), rel(cur, norm_v), 0, 0],
    );
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 8),
            rel(cur, 25),
            rel(cur, 30),
            rel(cur, 11),
            rel(cur, attr_ptr),
        ],
    ); // 42: reportHit -> i1
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb0);

    // Body 1: MyClosestHitRecursive (args 33, 34; cur starts at 35)
    let fb1 = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur1 = 35u64;
    w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[7, 5, 13, 3]); // 35: RayPayload
    let rp = cur1;
    cur1 += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_ALLOCA, &[8, 2, 14, 3]); // 36: ShadowRayPayload
    let sp = cur1;
    cur1 += 1;
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(cur1, 0), 9, 0, 0]); // 37: @Scene
    let sc = cur1;
    cur1 += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur1, 3), rel(cur1, 26), rel(cur1, sc)],
    ); // 38: Handle
    let h_as = cur1;
    cur1 += 1;
    for (fn_id, pl_id) in [(9u64, rp), (10u64, sp)] {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(cur1, fn_id),
                rel(cur1, 24),
                rel(cur1, h_as),
                rel(cur1, 11),
                rel(cur1, 27),
                rel(cur1, 11),
                rel(cur1, 12),
                rel(cur1, 11),
                rel(cur1, 29),
                rel(cur1, 29),
                rel(cur1, 29),
                rel(cur1, 29),
                rel(cur1, 29),
                rel(cur1, 29),
                rel(cur1, 30),
                rel(cur1, 31),
                rel(cur1, pl_id),
            ],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb1);

    // Metadata (1-based MD node IDs)
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "lib"); // 0 (1)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 15]); // 1 (2): i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[2, 14]); // 2 (3): i32 3
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // 3 (4): dx.shaderModel
    w.write_unabbrev(4, METADATA_VALUE, &[10, 0]); // 4 (5): @Scene
    write_str_rec(&mut w, 4, METADATA_STRING, "Scene"); // 5 (6)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // 6 (7): i32 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 12]); // 7 (8): i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 19]); // 8 (9): i32 16 (RTAS)
    w.write_unabbrev(4, METADATA_NODE, &[7, 5, 6, 7, 7, 8, 9, 0]); // 9 (10): srv0
    w.write_unabbrev(4, METADATA_NODE, &[10]); // 10 (11): srvs
    w.write_unabbrev(4, METADATA_NODE, &[11, 0, 0, 0]); // 11 (12): res
    w.write_unabbrev(4, METADATA_VALUE, &[2, 16]); // 12 (13): i32 8 (ShaderKind & Intersection)
    w.write_unabbrev(4, METADATA_VALUE, &[2, 18]); // 13 (14): i32 10 (ClosestHit)
    w.write_unabbrev(4, METADATA_NODE, &[13, 13]); // 14 (15): is props {8, 8}
    w.write_unabbrev(4, METADATA_NODE, &[13, 14]); // 15 (16): ch props {8, 10}
    w.write_unabbrev(4, METADATA_VALUE, &[16, 1]); // 16 (17): fn MyIntersectionShader
    write_str_rec(&mut w, 4, METADATA_STRING, is_mangled); // 17 (18)
    w.write_unabbrev(4, METADATA_NODE, &[17, 18, 0, 12, 15]); // 18 (19): ep is
    w.write_unabbrev(4, METADATA_VALUE, &[24, 2]); // 19 (20): fn MyClosestHitRecursive
    write_str_rec(&mut w, 4, METADATA_STRING, ch_mangled); // 20 (21)
    w.write_unabbrev(4, METADATA_NODE, &[20, 21, 0, 12, 16]); // 21 (22): ep ch
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.resources");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[11]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[18, 21]);
    w.end_subblock(4, mdb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Library, 6, 3, &bitcode);
    let dxbc = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);

    let entries = inspect_dxil_library_entries(&dxbc).expect("inspect is_6_3 lib");
    assert_eq!(entries.len(), 2);

    let no_local = BTreeMap::new();
    let (is_comp, _) = compile_dxil_library_entry_to_spirv(
        &dxbc,
        "MyIntersectionShader",
        &no_local,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile MyIntersectionShader");
    assert_eq!(is_comp.stage, ShaderStage::Intersection);
    validate_spirv(&is_comp.spirv.words).expect("valid Intersection SPIR-V");

    let mut saw_is_ep = false;
    let mut saw_report = false;
    let mut saw_mat = false;
    let mut saw_obj_orig = false;
    let mut saw_obj_dir = false;
    let mut saw_obj_to_world = false;
    let mut saw_ray_flags = false;
    let mut saw_hit_attr = false;
    let mut idx = 5usize;
    while idx < is_comp.spirv.words.len() {
        let hdr = is_comp.spirv.words[idx];
        let wc = ((hdr >> 16) as usize).max(1);
        let op = (hdr & 0xFFFF) as u16;
        let ops = &is_comp.spirv.words[idx + 1..idx + wc];
        if op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_INTERSECTION_KHR) {
            saw_is_ep = true;
        } else if op == OP_REPORT_INTERSECTION_KHR {
            saw_report = true;
        } else if op == OP_TYPE_MATRIX {
            saw_mat = true;
        } else if op == OP_DECORATE && ops.get(1) == Some(&DEC_BUILTIN) {
            match ops.get(2) {
                Some(&v) if v == BUILTIN_OBJECT_RAY_ORIGIN_KHR => saw_obj_orig = true,
                Some(&v) if v == BUILTIN_OBJECT_RAY_DIRECTION_KHR => saw_obj_dir = true,
                Some(&v) if v == BUILTIN_OBJECT_TO_WORLD_KHR => saw_obj_to_world = true,
                Some(&v) if v == BUILTIN_INCOMING_RAY_FLAGS_KHR => saw_ray_flags = true,
                _ => {}
            }
        } else if op == OP_VARIABLE && ops.get(2) == Some(&SC_HIT_ATTRIBUTE_KHR) {
            saw_hit_attr = true;
        }
        idx += wc;
    }
    assert!(
        saw_is_ep
            && saw_report
            && saw_mat
            && saw_obj_orig
            && saw_obj_dir
            && saw_obj_to_world
            && saw_ray_flags
            && saw_hit_attr
    );

    let (ch_comp, _) = compile_dxil_library_entry_to_spirv(
        &dxbc,
        "MyClosestHitRecursive",
        &no_local,
        WaveTarget::Wave32,
        None,
        (0x10DE, 0x2803, 1),
        None,
    )
    .expect("compile MyClosestHitRecursive");
    assert_eq!(ch_comp.stage, ShaderStage::ClosestHit);
    validate_spirv(&ch_comp.spirv.words).expect("valid recursive ClosestHit SPIR-V");

    let mut payload_vars = Vec::new();
    let mut payload_locs = BTreeMap::new();
    let mut trace_count = 0usize;
    idx = 5;
    while idx < ch_comp.spirv.words.len() {
        let hdr = ch_comp.spirv.words[idx];
        let wc = ((hdr >> 16) as usize).max(1);
        let op = (hdr & 0xFFFF) as u16;
        let ops = &ch_comp.spirv.words[idx + 1..idx + wc];
        if op == OP_VARIABLE && ops.get(2) == Some(&SC_RAY_PAYLOAD_KHR) {
            if let Some(&vid) = ops.get(1) {
                payload_vars.push(vid);
            }
        } else if op == OP_DECORATE && ops.get(1) == Some(&DEC_LOCATION) {
            if let (Some(&vid), Some(&loc)) = (ops.first(), ops.get(2)) {
                payload_locs.insert(vid, loc);
            }
        } else if op == OP_TRACE_RAY_KHR {
            trace_count += 1;
        }
        idx += wc;
    }
    assert_eq!(trace_count, 2);
    assert_eq!(payload_vars.len(), 2);
    assert_eq!(payload_locs.get(&payload_vars[0]), Some(&0));
    assert_eq!(payload_locs.get(&payload_vars[1]), Some(&1));
}

#[test]
fn dxil_high_reg_and_nonzero_space_bindings_map_distinctly() {
    let types = vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(1),  // 1
        LlvmType::Integer(8),  // 2
        LlvmType::Integer(32), // 3
        LlvmType::Float,       // 4
    ];
    let values = vec![
        LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::Int(0),
            },
        },
        LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::Int(1),
            },
        },
        LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::Int(1_700_000_000),
            },
        },
        LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::Int(2),
            },
        },
        LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::Int(200_000),
            },
        },
        LlvmValue {
            ty: 1,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 1,
                val: LlvmConstant::Int(0),
            },
        },
        LlvmValue {
            ty: 3,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 3,
                val: LlvmConstant::Int(57),
            },
        },
    ];
    let entry = ParsedFunction {
        fn_val_id: 0,
        name: "main".to_owned(),
        fn_ty: 0,
        values,
        blocks: vec![vec![IrInstruction::Ret { val: None }]],
    };
    let mut module = ParsedDxilModule {
        stage: ShaderStage::Fragment,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        inputs: Vec::new(),
        outputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_TARGET".to_owned(),
            semantic_index: 0,
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        prim_outputs: Vec::new(),
        resources: vec![
            DxilResDesc {
                class: DxilResClass::Cbv,
                range_id: 0,
                global_val_id: None,
                reg: 0,
                space: 0,
                range_size: 1,
                shape: 13,
                elem_type: 9,
                stride_bytes: 64,
            },
            DxilResDesc {
                class: DxilResClass::Cbv,
                range_id: 1,
                global_val_id: None,
                reg: 1_700_000_000,
                space: 0,
                range_size: 1,
                shape: 13,
                elem_type: 9,
                stride_bytes: 64,
            },
            DxilResDesc {
                class: DxilResClass::Srv,
                range_id: 0,
                global_val_id: None,
                reg: 0,
                space: 2,
                range_size: 1,
                shape: 2,
                elem_type: 9,
                stride_bytes: 4,
            },
            DxilResDesc {
                class: DxilResClass::Uav,
                range_id: 0,
                global_val_id: None,
                reg: 200_000,
                space: 0,
                range_size: 1,
                shape: 11,
                elem_type: 9,
                stride_bytes: 4,
            },
        ],
        entry_function: Some(entry),
        patch_constant_function: None,
    };
    let bindings = collect_dxil_bindings(&module).expect("collect bindings");
    assert!(bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::ConstantBuffer
            && b.space == 0
            && b.register == 0
            && b.spirv_binding == 0));
    assert!(bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::ConstantBuffer
            && b.space == 0
            && b.register == 1_700_000_000
            && b.spirv_binding == 1000));
    assert!(bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::TextureSrv
            && b.space == 2
            && b.register == 0
            && b.spirv_binding == 2000));
    assert!(bindings
        .iter()
        .any(|b| b.kind == DxbcBindingKind::StructuredUav
            && b.space == 0
            && b.register == 200_000
            && b.spirv_binding == 3000));

    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func).expect("lower");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V");
    let spv_bindings: BTreeSet<u32> = decode_spv_insts(&words)
        .into_iter()
        .filter_map(|(op, ops)| {
            (op == OP_DECORATE && ops.get(1) == Some(&DEC_BINDING)).then(|| ops[2])
        })
        .collect();
    for b in &bindings {
        assert!(spv_bindings.contains(&b.spirv_binding));
    }
}

#[test]
fn dxil_non2d_textures_sample_grad_load_dims_atomics_and_viewid_validate() {
    let mut values = Vec::new();
    let mut push_int = |v: u64, ty: usize| -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Constant {
                ty,
                val: LlvmConstant::Int(v),
            },
        });
        id
    };
    let push_f32 = |vals: &mut Vec<LlvmValue>, f: f32| -> usize {
        let id = vals.len();
        vals.push(LlvmValue {
            ty: 4,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 4,
                val: LlvmConstant::FloatBits(f.to_bits()),
            },
        });
        id
    };
    let c_false = push_int(0, 1);
    let op_create = push_int(u64::from(DXOP_CREATE_HANDLE), 3);
    let op_sample = push_int(u64::from(DXOP_SAMPLE), 3);
    let op_grad = push_int(u64::from(DXOP_SAMPLE_GRAD), 3);
    let op_load = push_int(u64::from(DXOP_TEXTURE_LOAD), 3);
    let op_dims = push_int(u64::from(DXOP_GET_DIMENSIONS), 3);
    let op_atom = push_int(u64::from(DXOP_ATOMIC_BINOP), 3);
    let op_view = push_int(u64::from(DXOP_VIEW_ID), 3);
    let c0 = push_int(0, 3);
    let c1 = push_int(1, 3);
    let c2 = push_int(2, 3);
    let c3 = push_int(3, 3);
    let c8 = push_int(8, 3);
    let f_half = push_f32(&mut values, 0.5);
    let undef_i = values.len();
    values.push(LlvmValue {
        ty: 3,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 3,
            val: LlvmConstant::Undef,
        },
    });
    let types = vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(1),  // 1
        LlvmType::Integer(8),  // 2
        LlvmType::Integer(32), // 3
        LlvmType::Float,       // 4
        LlvmType::Struct {
            name: None,
            is_packed: false,
            fields: vec![4, 4, 4, 4, 3],
        }, // 5: ResRet.f32
        LlvmType::Struct {
            name: None,
            is_packed: false,
            fields: vec![3, 3, 3, 3, 3],
        }, // 6: ResRet.i32 / Dimensions
    ];
    let mut next_vid = values.len();
    let mut alloc_inst = |ty: usize| -> usize {
        let id = next_vid;
        next_vid += 1;
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
        id
    };
    let h_arr = alloc_inst(0);
    let h_cube = alloc_inst(0);
    let h_3d = alloc_inst(0);
    let h_smp = alloc_inst(0);
    let h_uav_buf = alloc_inst(0);
    let h_uav_img = alloc_inst(0);
    let r_samp = alloc_inst(5);
    let r_grad = alloc_inst(5);
    let r_load_srv = alloc_inst(6);
    let r_load_uav = alloc_inst(6);
    let r_dims = alloc_inst(6);
    let r_atom_buf = alloc_inst(3);
    let r_atom_img = alloc_inst(3);
    let r_view = alloc_inst(3);
    let call = |res_id: usize, ret_ty: usize, callee: &str, args: Vec<usize>| IrInstruction::Call {
        res_id: Some(res_id),
        ret_ty,
        callee_id: 0,
        callee_name: callee.to_owned(),
        args,
    };
    let blk = vec![
        call(
            h_arr,
            0,
            "dx.op.createHandle",
            vec![op_create, c0, c0, c0, c_false],
        ),
        call(
            h_cube,
            0,
            "dx.op.createHandle",
            vec![op_create, c0, c1, c1, c_false],
        ),
        call(
            h_3d,
            0,
            "dx.op.createHandle",
            vec![op_create, c0, c2, c2, c_false],
        ),
        call(
            h_smp,
            0,
            "dx.op.createHandle",
            vec![op_create, c3, c0, c0, c_false],
        ),
        call(
            h_uav_buf,
            0,
            "dx.op.createHandle",
            vec![op_create, c1, c0, c0, c_false],
        ),
        call(
            h_uav_img,
            0,
            "dx.op.createHandle",
            vec![op_create, c1, c1, c1, c_false],
        ),
        call(
            r_samp,
            5,
            "dx.op.sample.f32",
            vec![
                op_sample, h_arr, h_smp, f_half, f_half, f_half, undef_i, undef_i, undef_i,
                undef_i, undef_i,
            ],
        ),
        call(
            r_grad,
            5,
            "dx.op.sampleGrad.f32",
            vec![
                op_grad, h_cube, h_smp, f_half, f_half, f_half, undef_i, undef_i, undef_i, undef_i,
                f_half, f_half, f_half, f_half, f_half, f_half, undef_i,
            ],
        ),
        call(
            r_load_srv,
            6,
            "dx.op.textureLoad.i32",
            vec![
                op_load, h_3d, undef_i, c1, c1, c1, undef_i, undef_i, undef_i,
            ],
        ),
        call(
            r_load_uav,
            6,
            "dx.op.textureLoad.i32",
            vec![
                op_load, h_uav_img, undef_i, c1, c1, undef_i, undef_i, undef_i, undef_i,
            ],
        ),
        call(
            r_dims,
            6,
            "dx.op.getDimensions",
            vec![op_dims, h_arr, undef_i],
        ),
        call(
            r_atom_buf,
            3,
            "dx.op.atomicBinOp.i32",
            vec![op_atom, h_uav_buf, c0, c8, undef_i, undef_i, c1],
        ),
        call(
            r_atom_img,
            3,
            "dx.op.atomicBinOp.i32",
            vec![op_atom, h_uav_img, c8, c1, c1, undef_i, c2],
        ),
        call(r_view, 3, "dx.op.viewID.i32", vec![op_view]),
        IrInstruction::Ret { val: None },
    ];
    let mut module = ParsedDxilModule {
        stage: ShaderStage::Fragment,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        inputs: Vec::new(),
        outputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_TARGET".to_owned(),
            semantic_index: 0,
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        prim_outputs: Vec::new(),
        resources: vec![
            DxilResDesc {
                class: DxilResClass::Srv,
                range_id: 0,
                global_val_id: None,
                reg: 0,
                space: 0,
                range_size: 1,
                shape: 7,
                elem_type: 9,
                stride_bytes: 4,
            },
            DxilResDesc {
                class: DxilResClass::Srv,
                range_id: 1,
                global_val_id: None,
                reg: 1,
                space: 0,
                range_size: 1,
                shape: 5,
                elem_type: 9,
                stride_bytes: 4,
            },
            DxilResDesc {
                class: DxilResClass::Srv,
                range_id: 2,
                global_val_id: None,
                reg: 2,
                space: 0,
                range_size: 1,
                shape: 4,
                elem_type: 5,
                stride_bytes: 4,
            },
            DxilResDesc {
                class: DxilResClass::Sampler,
                range_id: 0,
                global_val_id: None,
                reg: 0,
                space: 0,
                range_size: 1,
                shape: 14,
                elem_type: 0,
                stride_bytes: 0,
            },
            DxilResDesc {
                class: DxilResClass::Uav,
                range_id: 0,
                global_val_id: None,
                reg: 0,
                space: 0,
                range_size: 1,
                shape: 11,
                elem_type: 5,
                stride_bytes: 4,
            },
            DxilResDesc {
                class: DxilResClass::Uav,
                range_id: 1,
                global_val_id: None,
                reg: 1,
                space: 0,
                range_size: 1,
                shape: 2,
                elem_type: 5,
                stride_bytes: 4,
            },
        ],
        patch_constant_function: None,
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 0,
            values,
            blocks: vec![blk],
        }),
    };
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func).expect("lower non-2d & new dxops");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V");
    let insts = decode_spv_insts(&words);
    for req_op in [
        OP_IMAGE_SAMPLE_IMPLICIT_LOD,
        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
        OP_IMAGE_FETCH,
        OP_IMAGE_READ,
        OP_IMAGE_QUERY_SIZE_LOD,
        OP_IMAGE_QUERY_LEVELS,
        OP_ATOMIC_I_ADD,
        OP_ATOMIC_EXCHANGE,
        OP_IMAGE_TEXEL_POINTER,
    ] {
        assert!(
            insts.iter().any(|(op, _)| *op == req_op),
            "missing opcode {req_op}"
        );
    }
}

fn build_dxil_fragment_test_base() -> (Vec<LlvmType>, Vec<LlvmValue>) {
    let types = vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(1),  // 1
        LlvmType::Integer(32), // 2
        LlvmType::Float,       // 3
        LlvmType::Function {
            is_vararg: false,
            ret: 0,
            params: Vec::new(),
        }, // 4
    ];
    let values = Vec::new();
    (types, values)
}

fn push_dxil_i32(values: &mut Vec<LlvmValue>, v: u64) -> usize {
    let id = values.len();
    values.push(LlvmValue {
        ty: 2,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 2,
            val: LlvmConstant::Int(v),
        },
    });
    id
}

fn push_dxil_f32(values: &mut Vec<LlvmValue>, v: f32) -> usize {
    let id = values.len();
    values.push(LlvmValue {
        ty: 3,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 3,
            val: LlvmConstant::FloatBits(v.to_bits()),
        },
    });
    id
}

fn push_dxil_inst(values: &mut Vec<LlvmValue>, ty: usize) -> usize {
    let id = values.len();
    values.push(LlvmValue {
        ty,
        name: None,
        kind: LlvmValueKind::Inst { ty },
    });
    id
}

#[test]
fn dxil_bool_bitwise_emits_logical_ops() {
    let (types, mut values) = build_dxil_fragment_test_base();
    let c0 = push_dxil_i32(&mut values, 0);
    let c1 = push_dxil_i32(&mut values, 1);
    let op_load = push_dxil_i32(&mut values, DXOP_LOAD_INPUT as u64);
    let op_store = push_dxil_i32(&mut values, DXOP_STORE_OUTPUT as u64);
    let f_half = push_dxil_f32(&mut values, 0.5);
    let f_one = push_dxil_f32(&mut values, 1.0);
    let f_zero = push_dxil_f32(&mut values, 0.0);

    let in0 = push_dxil_inst(&mut values, 3);
    let in1 = push_dxil_inst(&mut values, 3);
    let cmp0 = push_dxil_inst(&mut values, 1);
    let cmp1 = push_dxil_inst(&mut values, 1);
    let b_and = push_dxil_inst(&mut values, 1);
    let b_or = push_dxil_inst(&mut values, 1);
    let b_xor = push_dxil_inst(&mut values, 1);
    let b_final = push_dxil_inst(&mut values, 1);
    let sel_val = push_dxil_inst(&mut values, 3);

    let block = vec![
        IrInstruction::Call {
            res_id: Some(in0),
            ret_ty: 3,
            callee_id: 0,
            callee_name: "dx.op.loadInput.f32".to_owned(),
            args: vec![op_load, c0, c0, c0, c0],
        },
        IrInstruction::Call {
            res_id: Some(in1),
            ret_ty: 3,
            callee_id: 0,
            callee_name: "dx.op.loadInput.f32".to_owned(),
            args: vec![op_load, c0, c0, c1, c0],
        },
        IrInstruction::Cmp {
            res_id: cmp0,
            ty: 1,
            lhs: in0,
            rhs: f_half,
            pred: 1,
        },
        IrInstruction::Cmp {
            res_id: cmp1,
            ty: 1,
            lhs: in1,
            rhs: f_half,
            pred: 1,
        },
        IrInstruction::BinOp {
            res_id: b_and,
            ty: 1,
            op: 10,
            lhs: cmp0,
            rhs: cmp1,
        },
        IrInstruction::BinOp {
            res_id: b_or,
            ty: 1,
            op: 11,
            lhs: cmp0,
            rhs: cmp1,
        },
        IrInstruction::BinOp {
            res_id: b_xor,
            ty: 1,
            op: 12,
            lhs: b_and,
            rhs: b_or,
        },
        IrInstruction::BinOp {
            res_id: b_final,
            ty: 1,
            op: 11,
            lhs: b_xor,
            rhs: b_or,
        },
        IrInstruction::Select {
            res_id: sel_val,
            ty: 3,
            cond: b_final,
            t_val: f_one,
            f_val: f_zero,
        },
        IrInstruction::Call {
            res_id: None,
            ret_ty: 0,
            callee_id: 0,
            callee_name: "dx.op.storeOutput.f32".to_owned(),
            args: vec![op_store, c0, c0, c0, sel_val],
        },
        IrInstruction::Ret { val: None },
    ];

    let mut module = ParsedDxilModule {
        stage: ShaderStage::Fragment,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        inputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 2,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        outputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_TARGET".to_owned(),
            semantic_index: 0,
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        prim_outputs: Vec::new(),
        resources: Vec::new(),
        patch_constant_function: None,
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 4,
            values,
            blocks: vec![block],
        }),
    };

    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func).expect("lower bool binops");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for bool logical ops");

    let insts = decode_spv_insts(&words);
    for req_op in [OP_LOGICAL_AND, OP_LOGICAL_OR, OP_LOGICAL_NOT_EQUAL] {
        assert!(
            insts.iter().any(|(op, _)| *op == req_op),
            "expected boolean logical opcode {req_op}"
        );
    }
    for bad_op in [OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR] {
        assert!(
            !insts.iter().any(|(op, _)| *op == bad_op),
            "unexpected integer bitwise opcode {bad_op} on bools"
        );
    }
}

#[test]
fn dxil_fmin_fmax_saturate_use_nmin_nmax_nclamp_and_log_zero_neg_inf() {
    let (types, mut values) = build_dxil_fragment_test_base();
    let c0 = push_dxil_i32(&mut values, 0);
    let c1 = push_dxil_i32(&mut values, 1);
    let op_load = push_dxil_i32(&mut values, DXOP_LOAD_INPUT as u64);
    let op_store = push_dxil_i32(&mut values, DXOP_STORE_OUTPUT as u64);
    let op_fmin = push_dxil_i32(&mut values, DXOP_FMIN as u64);
    let op_fmax = push_dxil_i32(&mut values, DXOP_FMAX as u64);
    let op_sat = push_dxil_i32(&mut values, DXOP_SATURATE as u64);
    let op_log = push_dxil_i32(&mut values, DXOP_LOG as u64);

    let in0 = push_dxil_inst(&mut values, 3);
    let in1 = push_dxil_inst(&mut values, 3);
    let mn = push_dxil_inst(&mut values, 3);
    let mx = push_dxil_inst(&mut values, 3);
    let sat = push_dxil_inst(&mut values, 3);
    let lg = push_dxil_inst(&mut values, 3);

    let block = vec![
        IrInstruction::Call {
            res_id: Some(in0),
            ret_ty: 3,
            callee_id: 0,
            callee_name: "dx.op.loadInput.f32".to_owned(),
            args: vec![op_load, c0, c0, c0, c0],
        },
        IrInstruction::Call {
            res_id: Some(in1),
            ret_ty: 3,
            callee_id: 0,
            callee_name: "dx.op.loadInput.f32".to_owned(),
            args: vec![op_load, c0, c0, c1, c0],
        },
        IrInstruction::Call {
            res_id: Some(mn),
            ret_ty: 3,
            callee_id: 0,
            callee_name: "dx.op.binary.f32".to_owned(),
            args: vec![op_fmin, in0, in1],
        },
        IrInstruction::Call {
            res_id: Some(mx),
            ret_ty: 3,
            callee_id: 0,
            callee_name: "dx.op.binary.f32".to_owned(),
            args: vec![op_fmax, mn, in1],
        },
        IrInstruction::Call {
            res_id: Some(sat),
            ret_ty: 3,
            callee_id: 0,
            callee_name: "dx.op.unary.f32".to_owned(),
            args: vec![op_sat, mx],
        },
        IrInstruction::Call {
            res_id: Some(lg),
            ret_ty: 3,
            callee_id: 0,
            callee_name: "dx.op.unary.f32".to_owned(),
            args: vec![op_log, sat],
        },
        IrInstruction::Call {
            res_id: None,
            ret_ty: 0,
            callee_id: 0,
            callee_name: "dx.op.storeOutput.f32".to_owned(),
            args: vec![op_store, c0, c0, c0, lg],
        },
        IrInstruction::Ret { val: None },
    ];

    let mut module = ParsedDxilModule {
        stage: ShaderStage::Fragment,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        inputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 2,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        outputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_TARGET".to_owned(),
            semantic_index: 0,
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        prim_outputs: Vec::new(),
        resources: Vec::new(),
        patch_constant_function: None,
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 4,
            values,
            blocks: vec![block],
        }),
    };

    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func).expect("lower fmin/fmax/sat/log");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for fmin/fmax/saturate/log");

    let insts = decode_spv_insts(&words);
    for glsl_op in [GLSL_N_MIN, GLSL_N_MAX, GLSL_N_CLAMP] {
        assert!(
            insts
                .iter()
                .any(|(op, ops)| *op == OP_EXT_INST && ops.get(3) == Some(&glsl_op)),
            "missing GLSL.std.450 op {glsl_op}"
        );
    }
    assert!(
        insts.iter().any(|(op, _)| *op == OP_F_ORD_EQUAL),
        "expected log(0) zero check via OP_F_ORD_EQUAL"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_SELECT),
        "expected log(0) OP_SELECT"
    );
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_CONSTANT && ops.get(2) == Some(&0xFF80_0000)),
        "expected -Infinity float constant 0xFF800000 for log(0)"
    );
}

#[test]
fn dxil_depth_sample_and_sample_cmp_share_depth2_image_and_validate() {
    let mut values = Vec::<LlvmValue>::new();
    let mut push_int = |v: u64, ty: usize| -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Constant {
                ty,
                val: LlvmConstant::Int(v),
            },
        });
        id
    };
    let push_f32 = |vals: &mut Vec<LlvmValue>, f: f32| -> usize {
        let id = vals.len();
        vals.push(LlvmValue {
            ty: 4,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 4,
                val: LlvmConstant::FloatBits(f.to_bits()),
            },
        });
        id
    };
    let c_false = push_int(0, 1);
    let op_create = push_int(u64::from(DXOP_CREATE_HANDLE), 3);
    let op_sample = push_int(u64::from(DXOP_SAMPLE), 3);
    let op_cmp = push_int(u64::from(DXOP_SAMPLE_CMP), 3);
    let op_cmp_lz = push_int(u64::from(DXOP_SAMPLE_CMP_LZ), 3);
    let op_store = push_int(u64::from(DXOP_STORE_OUTPUT), 3);
    let c0 = push_int(0, 3);
    let c3 = push_int(3, 3);
    let f_half = push_f32(&mut values, 0.5);
    let undef_i = values.len();
    values.push(LlvmValue {
        ty: 3,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 3,
            val: LlvmConstant::Undef,
        },
    });
    let types = vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(1),  // 1
        LlvmType::Integer(8),  // 2
        LlvmType::Integer(32), // 3
        LlvmType::Float,       // 4
        LlvmType::Struct {
            name: None,
            is_packed: false,
            fields: vec![4, 4, 4, 4, 3],
        }, // 5: ResRet.f32
    ];
    let mut next_vid = values.len();
    let mut alloc_inst = |ty: usize| -> usize {
        let id = next_vid;
        next_vid += 1;
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
        id
    };
    let h_tex = alloc_inst(0);
    let h_smp_norm = alloc_inst(0);
    let h_smp_cmp = alloc_inst(0);
    let r_samp = alloc_inst(5);
    let r_cmp = alloc_inst(5);
    let r_cmp_lz = alloc_inst(5);
    let call = |res_id: Option<usize>, ret_ty: usize, callee: &str, args: Vec<usize>| {
        IrInstruction::Call {
            res_id,
            ret_ty,
            callee_id: 0,
            callee_name: callee.to_owned(),
            args,
        }
    };
    let blk = vec![
        call(
            Some(h_tex),
            0,
            "dx.op.createHandle",
            vec![op_create, c0, c0, c0, c_false],
        ),
        call(
            Some(h_smp_norm),
            0,
            "dx.op.createHandle",
            vec![op_create, c3, c0, c0, c_false],
        ),
        call(
            Some(h_smp_cmp),
            0,
            "dx.op.createHandle",
            vec![op_create, c3, c0, c0, c_false],
        ),
        call(
            Some(r_samp),
            5,
            "dx.op.sample.f32",
            vec![
                op_sample, h_tex, h_smp_norm, f_half, f_half, undef_i, undef_i, undef_i, undef_i,
                undef_i, undef_i,
            ],
        ),
        call(
            Some(r_cmp),
            5,
            "dx.op.sampleCmp.f32",
            vec![
                op_cmp, h_tex, h_smp_cmp, f_half, f_half, undef_i, undef_i, undef_i, undef_i,
                undef_i, f_half, undef_i,
            ],
        ),
        call(
            Some(r_cmp_lz),
            5,
            "dx.op.sampleCmpLevelZero.f32",
            vec![
                op_cmp_lz, h_tex, h_smp_cmp, f_half, f_half, undef_i, undef_i, undef_i, undef_i,
                undef_i, f_half,
            ],
        ),
        call(
            None,
            0,
            "dx.op.storeOutput.f32",
            vec![op_store, c0, c0, c0, f_half],
        ),
        IrInstruction::Ret { val: None },
    ];
    let mut module = ParsedDxilModule {
        stage: ShaderStage::Fragment,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        inputs: Vec::new(),
        outputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_TARGET".to_owned(),
            semantic_index: 0,
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        prim_outputs: Vec::new(),
        resources: vec![
            DxilResDesc {
                class: DxilResClass::Srv,
                range_id: 0,
                global_val_id: None,
                reg: 0,
                space: 0,
                range_size: 1,
                shape: 2, // Texture2D
                elem_type: 9,
                stride_bytes: 4,
            },
            DxilResDesc {
                class: DxilResClass::Sampler,
                range_id: 0,
                global_val_id: None,
                reg: 0,
                space: 0,
                range_size: 1,
                shape: 14,
                elem_type: 0,
                stride_bytes: 0,
            },
        ],
        patch_constant_function: None,
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 0,
            values,
            blocks: vec![blk],
        }),
    };
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower sample + sampleCmp + sampleCmpLevelZero");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for depth sampleCmp");

    let insts = decode_spv_insts(&words);
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.get(3) == Some(&2)),
        "expected sampled OpTypeImage Depth=2 for DXIL Texture2D"
    );
    for req_op in [
        OP_IMAGE_SAMPLE_IMPLICIT_LOD,
        OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
        OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
    ] {
        assert!(
            insts.iter().any(|(op, _)| *op == req_op),
            "missing DXIL shadow SPIR-V opcode {req_op}"
        );
    }
}

#[test]
fn dxil_sample_cmp_inside_non_uniform_selection_uses_explicit_lod() {
    let mut values = Vec::<LlvmValue>::new();
    let mut push_int = |v: u64, ty: usize| -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Constant {
                ty,
                val: LlvmConstant::Int(v),
            },
        });
        id
    };
    let push_f32 = |vals: &mut Vec<LlvmValue>, f: f32| -> usize {
        let id = vals.len();
        vals.push(LlvmValue {
            ty: 4,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 4,
                val: LlvmConstant::FloatBits(f.to_bits()),
            },
        });
        id
    };
    let c_false = push_int(0, 1);
    let op_create = push_int(u64::from(DXOP_CREATE_HANDLE), 3);
    let op_load_in = push_int(u64::from(DXOP_LOAD_INPUT), 3);
    let op_cmp = push_int(u64::from(DXOP_SAMPLE_CMP), 3);
    let op_store = push_int(u64::from(DXOP_STORE_OUTPUT), 3);
    let c0 = push_int(0, 3);
    let c3 = push_int(3, 3);
    let f_half = push_f32(&mut values, 0.5);
    let undef_i = values.len();
    values.push(LlvmValue {
        ty: 3,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 3,
            val: LlvmConstant::Undef,
        },
    });
    let types = vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(1),  // 1
        LlvmType::Integer(8),  // 2
        LlvmType::Integer(32), // 3
        LlvmType::Float,       // 4
        LlvmType::Struct {
            name: None,
            is_packed: false,
            fields: vec![4, 4, 4, 4, 3],
        }, // 5: ResRet.f32
    ];
    let mut next_vid = values.len();
    let mut alloc_inst = |ty: usize| -> usize {
        let id = next_vid;
        next_vid += 1;
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
        id
    };
    let v_in = alloc_inst(4);
    let v_cond = alloc_inst(1);
    let h_tex = alloc_inst(0);
    let h_smp_cmp = alloc_inst(0);
    let r_cmp = alloc_inst(5);
    let v_sample = alloc_inst(4);
    let v_phi = alloc_inst(4);
    let call = |res_id: Option<usize>, ret_ty: usize, callee: &str, args: Vec<usize>| {
        IrInstruction::Call {
            res_id,
            ret_ty,
            callee_id: 0,
            callee_name: callee.to_owned(),
            args,
        }
    };
    let bb0 = vec![
        call(
            Some(v_in),
            4,
            "dx.op.loadInput.f32",
            vec![op_load_in, c0, c0, c0, c0],
        ),
        IrInstruction::Cmp {
            res_id: v_cond,
            ty: 1,
            lhs: v_in,
            rhs: f_half,
            pred: 1,
        },
        call(
            Some(h_tex),
            0,
            "dx.op.createHandle",
            vec![op_create, c0, c0, c0, c_false],
        ),
        call(
            Some(h_smp_cmp),
            0,
            "dx.op.createHandle",
            vec![op_create, c3, c0, c0, c_false],
        ),
        IrInstruction::CondBr {
            true_bb: 1,
            false_bb: 2,
            cond: v_cond,
        },
    ];
    let bb1 = vec![
        call(
            Some(r_cmp),
            5,
            "dx.op.sampleCmp.f32",
            vec![
                op_cmp, h_tex, h_smp_cmp, f_half, f_half, undef_i, undef_i, undef_i, undef_i,
                undef_i, f_half, undef_i,
            ],
        ),
        IrInstruction::ExtractVal {
            res_id: v_sample,
            ty: 4,
            agg: r_cmp,
            indices: vec![0],
        },
        IrInstruction::Br { target_bb: 2 },
    ];
    let bb2 = vec![
        IrInstruction::Phi {
            res_id: v_phi,
            ty: 4,
            incoming: vec![(v_sample, 1), (f_half, 0)],
        },
        call(
            None,
            0,
            "dx.op.storeOutput.f32",
            vec![op_store, c0, c0, c0, v_phi],
        ),
        IrInstruction::Ret { val: None },
    ];
    let mut module = ParsedDxilModule {
        stage: ShaderStage::Fragment,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        inputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 1,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        outputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_TARGET".to_owned(),
            semantic_index: 0,
            sys_val_kind: 0,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        prim_outputs: Vec::new(),
        resources: vec![
            DxilResDesc {
                class: DxilResClass::Srv,
                range_id: 0,
                global_val_id: None,
                reg: 0,
                space: 0,
                range_size: 1,
                shape: 2,
                elem_type: 9,
                stride_bytes: 4,
            },
            DxilResDesc {
                class: DxilResClass::Sampler,
                range_id: 0,
                global_val_id: None,
                reg: 0,
                space: 0,
                range_size: 1,
                shape: 14,
                elem_type: 0,
                stride_bytes: 0,
            },
        ],
        patch_constant_function: None,
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 0,
            values,
            blocks: vec![bb0, bb1, bb2],
        }),
    };
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower sampleCmp inside non-uniform selection");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for non-uniform sampleCmp");

    let insts = decode_spv_insts(&words);
    assert!(
        insts
            .iter()
            .any(|(op, _)| *op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD),
        "expected explicit-LOD comparison sample inside non-uniform selection"
    );
    assert!(
        !insts
            .iter()
            .any(|(op, _)| *op == OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD),
        "must not emit implicit-LOD comparison sample inside non-uniform selection"
    );
}

#[test]
fn dxil_firstbit_hi_and_shi_invert_msb_to_leading_zero_count() {
    let mut values = Vec::<LlvmValue>::new();
    let mut push_int = |v: u64, ty: usize| -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Constant {
                ty,
                val: LlvmConstant::Int(v),
            },
        });
        id
    };
    let op_load_in = push_int(u64::from(DXOP_LOAD_INPUT), 3);
    let op_hi = push_int(u64::from(DXOP_FIRSTBIT_HI), 3);
    let op_shi = push_int(u64::from(DXOP_FIRSTBIT_SHI), 3);
    let op_store = push_int(u64::from(DXOP_STORE_OUTPUT), 3);
    let c0 = push_int(0, 3);
    let types = vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(1),  // 1
        LlvmType::Integer(8),  // 2
        LlvmType::Integer(32), // 3
    ];
    let mut next_vid = values.len();
    let mut alloc_inst = |ty: usize| -> usize {
        let id = next_vid;
        next_vid += 1;
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
        id
    };
    let v_in = alloc_inst(3);
    let v_hi = alloc_inst(3);
    let v_shi = alloc_inst(3);
    let v_sum = alloc_inst(3);
    let call = |res_id: Option<usize>, ret_ty: usize, callee: &str, args: Vec<usize>| {
        IrInstruction::Call {
            res_id,
            ret_ty,
            callee_id: 0,
            callee_name: callee.to_owned(),
            args,
        }
    };
    let blk = vec![
        call(
            Some(v_in),
            3,
            "dx.op.loadInput.i32",
            vec![op_load_in, c0, c0, c0, c0],
        ),
        call(Some(v_hi), 3, "dx.op.firstbitHi.i32", vec![op_hi, v_in]),
        call(Some(v_shi), 3, "dx.op.firstbitSHi.i32", vec![op_shi, v_in]),
        IrInstruction::BinOp {
            res_id: v_sum,
            ty: 3,
            op: 0,
            lhs: v_hi,
            rhs: v_shi,
        },
        call(
            None,
            0,
            "dx.op.storeOutput.i32",
            vec![op_store, c0, c0, c0, v_sum],
        ),
        IrInstruction::Ret { val: None },
    ];
    let mut module = ParsedDxilModule {
        stage: ShaderStage::Fragment,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        inputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "TEXCOORD".to_owned(),
            semantic_index: 0,
            sys_val_kind: 0,
            comp_type: 1,
            rows: 1,
            cols: 1,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        outputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_TARGET".to_owned(),
            semantic_index: 0,
            sys_val_kind: 0,
            comp_type: 1,
            rows: 1,
            cols: 1,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        prim_outputs: Vec::new(),
        resources: Vec::new(),
        patch_constant_function: None,
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 0,
            values,
            blocks: vec![blk],
        }),
    };
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower firstbitHi + firstbitSHi");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for firstbitHi/firstbitSHi");

    let insts = decode_spv_insts(&words);
    let ext_insts: Vec<u32> = insts
        .iter()
        .filter_map(|(op, ops)| (*op == OP_EXT_INST).then(|| ops.get(3).copied()).flatten())
        .collect();
    assert!(ext_insts.contains(&GLSL_FIND_U_MSB));
    assert!(ext_insts.contains(&GLSL_FIND_S_MSB));
    assert!(insts.iter().filter(|(op, _)| *op == OP_I_SUB).count() >= 2);
    assert!(insts.iter().filter(|(op, _)| *op == OP_SELECT).count() >= 2);
}

#[test]
fn dxil_fragment_is_front_face_lowers_to_builtin_front_facing() {
    assert_eq!(normalize_dxil_semantic_kind_to_d3d_name(13), 9);

    let mut values = Vec::<LlvmValue>::new();
    let mut push_int = |v: u64, ty: usize| -> usize {
        let id = values.len();
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Constant {
                ty,
                val: LlvmConstant::Int(v),
            },
        });
        id
    };
    let op_load_in = push_int(u64::from(DXOP_LOAD_INPUT), 3);
    let op_store = push_int(u64::from(DXOP_STORE_OUTPUT), 3);
    let c0 = push_int(0, 3);
    let types = vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(1),  // 1
        LlvmType::Integer(8),  // 2
        LlvmType::Integer(32), // 3
    ];
    let mut next_vid = values.len();
    let mut alloc_inst = |ty: usize| -> usize {
        let id = next_vid;
        next_vid += 1;
        values.push(LlvmValue {
            ty,
            name: None,
            kind: LlvmValueKind::Inst { ty },
        });
        id
    };
    let v_front_b = alloc_inst(1);
    let v_front_u = alloc_inst(3);
    let call = |res_id: Option<usize>, ret_ty: usize, callee: &str, args: Vec<usize>| {
        IrInstruction::Call {
            res_id,
            ret_ty,
            callee_id: 0,
            callee_name: callee.to_owned(),
            args,
        }
    };
    let blk = vec![
        call(
            Some(v_front_b),
            1,
            "dx.op.loadInput.i1",
            vec![op_load_in, c0, c0, c0, c0],
        ),
        call(
            Some(v_front_u),
            3,
            "dx.op.loadInput.i32",
            vec![op_load_in, c0, c0, c0, c0],
        ),
        call(
            None,
            0,
            "dx.op.storeOutput.i32",
            vec![op_store, c0, c0, c0, v_front_u],
        ),
        IrInstruction::Ret { val: None },
    ];
    let mut module = ParsedDxilModule {
        stage: ShaderStage::Fragment,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        inputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_IsFrontFace".to_owned(),
            semantic_index: 0,
            sys_val_kind: normalize_dxil_semantic_kind_to_d3d_name(13),
            comp_type: 1,
            rows: 1,
            cols: 1,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        outputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_TARGET".to_owned(),
            semantic_index: 0,
            sys_val_kind: 64,
            comp_type: 1,
            rows: 1,
            cols: 1,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        prim_outputs: Vec::new(),
        resources: Vec::new(),
        patch_constant_function: None,
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 0,
            values,
            blocks: vec![blk],
        }),
    };
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower SV_IsFrontFace input");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for SV_IsFrontFace");

    let insts = decode_spv_insts(&words);
    assert!(
        insts.iter().any(|(op, ops)| *op == OP_DECORATE
            && ops.get(1..) == Some(&[DEC_BUILTIN, BUILTIN_FRONT_FACING])),
        "expected OpDecorate BuiltIn FrontFacing (17)"
    );
}

fn spv_const_u32_map(insts: &[(u16, Vec<u32>)]) -> BTreeMap<u32, u32> {
    insts
        .iter()
        .filter(|(op, ops)| *op == OP_CONSTANT && ops.len() >= 3)
        .map(|(_, ops)| (ops[1], ops[2]))
        .collect()
}

fn spv_caps(insts: &[(u16, Vec<u32>)]) -> BTreeSet<u32> {
    insts
        .iter()
        .filter_map(|(op, ops)| {
            (*op == OP_CAPABILITY)
                .then(|| ops.first().copied())
                .flatten()
        })
        .collect()
}

fn spv_def_map(insts: &[(u16, Vec<u32>)]) -> BTreeMap<u32, (u16, Vec<u32>)> {
    let mut map = BTreeMap::new();
    for (op, ops) in insts {
        let rid = match *op {
            OP_TYPE_VOID
            | OP_TYPE_BOOL
            | OP_TYPE_INT
            | OP_TYPE_FLOAT
            | OP_TYPE_VECTOR
            | OP_TYPE_MATRIX
            | OP_TYPE_IMAGE
            | OP_TYPE_SAMPLER
            | OP_TYPE_SAMPLED_IMAGE
            | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY
            | OP_TYPE_STRUCT
            | OP_TYPE_POINTER
            | OP_TYPE_FUNCTION
            | OP_TYPE_RAY_QUERY_KHR
            | OP_TYPE_ACCELERATION_STRUCTURE_KHR
            | OP_LABEL => ops.first().copied(),
            OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_SPEC_CONSTANT
            | OP_VARIABLE
            | OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_ARRAY_LENGTH
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_SAMPLED_IMAGE
            | OP_IMAGE_SAMPLE_EXPLICIT_LOD
            | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            | OP_IMAGE_FETCH
            | OP_IMAGE_GATHER
            | OP_IMAGE_DREF_GATHER
            | OP_IMAGE_READ
            | OP_IMAGE_QUERY_SIZE_LOD
            | OP_IMAGE_QUERY_SIZE
            | OP_IMAGE_QUERY_LOD
            | OP_IMAGE_QUERY_LEVELS
            | OP_IMAGE_QUERY_SAMPLES
            | OP_IMAGE_TEXEL_POINTER
            | OP_BITCAST
            | OP_I_ADD
            | OP_F_ADD
            | OP_I_SUB
            | OP_F_SUB
            | OP_I_MUL
            | OP_F_MUL
            | OP_U_DIV
            | OP_SELECT
            | OP_I_EQUAL
            | OP_I_NOT_EQUAL
            | OP_LOGICAL_NOT
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_BITWISE_AND
            | OP_ATOMIC_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE
            | OP_ATOMIC_I_ADD
            | OP_ATOMIC_S_MIN
            | OP_ATOMIC_U_MIN
            | OP_ATOMIC_S_MAX
            | OP_ATOMIC_U_MAX
            | OP_ATOMIC_AND
            | OP_ATOMIC_OR
            | OP_ATOMIC_XOR
            | OP_GROUP_NON_UNIFORM_ELECT
            | OP_GROUP_NON_UNIFORM_ALL
            | OP_GROUP_NON_UNIFORM_ANY
            | OP_GROUP_NON_UNIFORM_ALL_EQUAL
            | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
            | OP_GROUP_NON_UNIFORM_BALLOT
            | OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
            | OP_GROUP_NON_UNIFORM_SHUFFLE
            | OP_GROUP_NON_UNIFORM_I_ADD
            | OP_GROUP_NON_UNIFORM_F_ADD
            | OP_GROUP_NON_UNIFORM_I_MUL
            | OP_GROUP_NON_UNIFORM_F_MUL
            | OP_GROUP_NON_UNIFORM_S_MIN
            | OP_GROUP_NON_UNIFORM_U_MIN
            | OP_GROUP_NON_UNIFORM_F_MIN
            | OP_GROUP_NON_UNIFORM_S_MAX
            | OP_GROUP_NON_UNIFORM_U_MAX
            | OP_GROUP_NON_UNIFORM_F_MAX
            | OP_GROUP_NON_UNIFORM_BITWISE_AND
            | OP_GROUP_NON_UNIFORM_BITWISE_OR
            | OP_GROUP_NON_UNIFORM_BITWISE_XOR
            | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
            | OP_GROUP_NON_UNIFORM_QUAD_SWAP
            | OP_RAY_QUERY_PROCEED_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
            | OP_RAY_QUERY_GET_RAY_TMIN_KHR
            | OP_RAY_QUERY_GET_RAY_FLAGS_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_T_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR
            | OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR
            | OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR => ops.get(1).copied(),
            _ => None,
        };
        if let Some(id) = rid {
            map.insert(id, (*op, ops.clone()));
        }
    }
    map
}

fn entry271_base_types() -> Vec<LlvmType> {
    vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(32), // 1: i32
        LlvmType::Integer(1),  // 2: i1
        LlvmType::Float,       // 3: f32
        LlvmType::Struct {
            name: Some("dx.types.Handle".to_owned()),
            fields: vec![1],
            is_packed: false,
        }, // 4: Handle
        LlvmType::Struct {
            name: Some("dx.types.ResRet.f32".to_owned()),
            fields: vec![3, 3, 3, 3, 1],
            is_packed: false,
        }, // 5: ResRet.f32
        LlvmType::Struct {
            name: Some("dx.types.Dimensions".to_owned()),
            fields: vec![1, 1, 1, 1],
            is_packed: false,
        }, // 6: Dimensions
        LlvmType::Struct {
            name: Some("dx.types.SamplePos".to_owned()),
            fields: vec![3, 3],
            is_packed: false,
        }, // 7: SamplePos
        LlvmType::Struct {
            name: Some("dx.types.fouri32".to_owned()),
            fields: vec![1, 1, 1, 1],
            is_packed: false,
        }, // 8: fouri32
        LlvmType::Struct {
            name: Some("dx.types.ResourceProperties".to_owned()),
            fields: vec![1, 1],
            is_packed: false,
        }, // 9: ResourceProperties
    ]
}

fn push_c_u32(values: &mut Vec<LlvmValue>, v: u32) -> usize {
    let id = values.len();
    values.push(LlvmValue {
        ty: 1,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 1,
            val: LlvmConstant::Int(u64::from(v)),
        },
    });
    id
}

fn push_c_i1(values: &mut Vec<LlvmValue>, v: bool) -> usize {
    let id = values.len();
    values.push(LlvmValue {
        ty: 2,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 2,
            val: LlvmConstant::Int(u64::from(v)),
        },
    });
    id
}

fn push_c_f32(values: &mut Vec<LlvmValue>, v: f32) -> usize {
    let id = values.len();
    values.push(LlvmValue {
        ty: 3,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 3,
            val: LlvmConstant::FloatBits(v.to_bits()),
        },
    });
    id
}

fn push_undef(values: &mut Vec<LlvmValue>, ty: usize) -> usize {
    let id = values.len();
    values.push(LlvmValue {
        ty,
        name: None,
        kind: LlvmValueKind::Constant {
            ty,
            val: LlvmConstant::Undef,
        },
    });
    id
}

fn push_inst_val(values: &mut Vec<LlvmValue>, ty: usize) -> usize {
    let id = values.len();
    values.push(LlvmValue {
        ty,
        name: None,
        kind: LlvmValueKind::Inst { ty },
    });
    id
}

fn mk_call(res_id: Option<usize>, ret_ty: usize, callee: &str, args: Vec<usize>) -> IrInstruction {
    IrInstruction::Call {
        res_id,
        ret_ty,
        callee_id: 0,
        callee_name: callee.to_owned(),
        args,
    }
}

fn mk_test_module(
    stage: ShaderStage,
    resources: Vec<DxilResDesc>,
    values: Vec<LlvmValue>,
    blocks: Vec<Vec<IrInstruction>>,
) -> ParsedDxilModule {
    ParsedDxilModule {
        stage,
        sm_major: 6,
        sm_minor: 6,
        shader_flags: 0,
        workgroup_size: [64, 1, 1],
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        types: entry271_base_types(),
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        prim_outputs: Vec::new(),
        resources,
        patch_constant_function: None,
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 0,
            values,
            blocks,
        }),
    }
}

#[test]
fn entry271_texture_gather_dyn_offset_calc_lod_and_msaa_queries() {
    let mut values = Vec::new();
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let c2 = push_c_u32(&mut values, 2);
    let c3 = push_c_u32(&mut values, 3);
    let c4 = push_c_u32(&mut values, 4);
    let c_neg1 = push_c_u32(&mut values, (-1i32) as u32);
    let cf0 = push_c_f32(&mut values, 0.25);
    let cf1 = push_c_f32(&mut values, 0.75);
    let cf_cmp = push_c_f32(&mut values, 0.5);
    let cb_true = push_c_i1(&mut values, true);
    let cb_false = push_c_i1(&mut values, false);
    let undef_f = push_undef(&mut values, 3);
    let undef_i = push_undef(&mut values, 1);

    let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
    let op_tid = push_c_u32(&mut values, DXOP_THREAD_ID);
    let op_gather = push_c_u32(&mut values, DXOP_TEXTURE_GATHER);
    let op_gather_cmp = push_c_u32(&mut values, DXOP_TEXTURE_GATHER_CMP);
    let op_load = push_c_u32(&mut values, DXOP_TEXTURE_LOAD);
    let op_dims = push_c_u32(&mut values, DXOP_GET_DIMENSIONS);
    let op_sample_grad = push_c_u32(&mut values, DXOP_SAMPLE_GRAD);
    let op_sample_cmp_lz = push_c_u32(&mut values, DXOP_SAMPLE_CMP_LZ);
    let op_calc_lod = push_c_u32(&mut values, DXOP_CALCULATE_LOD);
    let op_tex2dms_sp = push_c_u32(&mut values, DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION);
    let op_rt_sp = push_c_u32(&mut values, DXOP_RENDER_TARGET_GET_SAMPLE_POSITION);
    let op_rt_sc = push_c_u32(&mut values, DXOP_RENDER_TARGET_GET_SAMPLE_COUNT);
    let op_tex_store = push_c_u32(&mut values, DXOP_TEXTURE_STORE);

    let h_tex2d = push_inst_val(&mut values, 4); // t0
    let h_texms = push_inst_val(&mut values, 4); // t1
    let h_texarr = push_inst_val(&mut values, 4); // t2
    let h_tex3d = push_inst_val(&mut values, 4); // t3
    let h_texcube = push_inst_val(&mut values, 4); // t4
    let h_smp = push_inst_val(&mut values, 4); // s0
    let h_uav = push_inst_val(&mut values, 4); // u0

    let dyn_x = push_inst_val(&mut values, 1);
    let dyn_bool = push_inst_val(&mut values, 2);
    let r_g_const = push_inst_val(&mut values, 5);
    let r_g_dyn = push_inst_val(&mut values, 5);
    let r_g_cmp_dyn = push_inst_val(&mut values, 5);
    let r_ld_ms = push_inst_val(&mut values, 5);
    let r_ld_off = push_inst_val(&mut values, 5);
    let r_dim_ms = push_inst_val(&mut values, 6);
    let r_dim_arr = push_inst_val(&mut values, 6);
    let r_dim_3d = push_inst_val(&mut values, 6);
    let r_dim_cube = push_inst_val(&mut values, 6);
    let r_dim_uav = push_inst_val(&mut values, 6);
    let r_grad = push_inst_val(&mut values, 5);
    let r_cmp_lz = push_inst_val(&mut values, 5);
    let r_lod_c = push_inst_val(&mut values, 3);
    let r_lod_u = push_inst_val(&mut values, 3);
    let r_lod_dyn = push_inst_val(&mut values, 3);
    let r_ms_sp = push_inst_val(&mut values, 7);
    let r_rt_sp = push_inst_val(&mut values, 7);
    let r_rt_sc = push_inst_val(&mut values, 1);
    let r_ms_sp_x = push_inst_val(&mut values, 3);
    let r_rt_sp_y = push_inst_val(&mut values, 3);
    let r_ms_cnt = push_inst_val(&mut values, 1);
    let r_sum_lod = push_inst_val(&mut values, 3);

    let resources = vec![
        DxilResDesc {
            range_id: 0,
            class: DxilResClass::Srv,
            space: 0,
            reg: 0,
            range_size: 1,
            shape: 2,
            elem_type: 9,
            stride_bytes: 0,
            global_val_id: None,
        }, // Texture2D
        DxilResDesc {
            range_id: 1,
            class: DxilResClass::Srv,
            space: 0,
            reg: 1,
            range_size: 1,
            shape: 3,
            elem_type: 9,
            stride_bytes: 0,
            global_val_id: None,
        }, // Texture2DMS
        DxilResDesc {
            range_id: 2,
            class: DxilResClass::Srv,
            space: 0,
            reg: 2,
            range_size: 1,
            shape: 7,
            elem_type: 9,
            stride_bytes: 0,
            global_val_id: None,
        }, // Texture2DArray
        DxilResDesc {
            range_id: 3,
            class: DxilResClass::Srv,
            space: 0,
            reg: 3,
            range_size: 1,
            shape: 4,
            elem_type: 9,
            stride_bytes: 0,
            global_val_id: None,
        }, // Texture3D
        DxilResDesc {
            range_id: 4,
            class: DxilResClass::Srv,
            space: 0,
            reg: 4,
            range_size: 1,
            shape: 5,
            elem_type: 9,
            stride_bytes: 0,
            global_val_id: None,
        }, // TextureCube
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
            shape: 2,
            elem_type: 9,
            stride_bytes: 0,
            global_val_id: None,
        }, // RWTexture2D
    ];

    let blk = vec![
        mk_call(
            Some(h_tex2d),
            4,
            "dx.op.createHandle",
            vec![op_create, c0, c0, c0, cb_false],
        ),
        mk_call(
            Some(h_texms),
            4,
            "dx.op.createHandle",
            vec![op_create, c0, c1, c1, cb_false],
        ),
        mk_call(
            Some(h_texarr),
            4,
            "dx.op.createHandle",
            vec![op_create, c0, c2, c2, cb_false],
        ),
        mk_call(
            Some(h_tex3d),
            4,
            "dx.op.createHandle",
            vec![op_create, c0, c3, c3, cb_false],
        ),
        mk_call(
            Some(h_texcube),
            4,
            "dx.op.createHandle",
            vec![op_create, c0, c4, c4, cb_false],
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
        mk_call(Some(dyn_x), 1, "dx.op.threadId.i32", vec![op_tid, c0]),
        IrInstruction::Cmp {
            res_id: dyn_bool,
            ty: 2,
            lhs: dyn_x,
            rhs: c0,
            pred: 32,
        },
        // Gather const offset & dynamic offset
        mk_call(
            Some(r_g_const),
            5,
            "dx.op.textureGather.f32",
            vec![
                op_gather, h_tex2d, h_smp, cf0, cf1, undef_f, undef_f, c1, c_neg1, c2,
            ],
        ),
        mk_call(
            Some(r_g_dyn),
            5,
            "dx.op.textureGather.f32",
            vec![
                op_gather, h_tex2d, h_smp, cf0, cf1, undef_f, undef_f, dyn_x, c1, c0,
            ],
        ),
        mk_call(
            Some(r_g_cmp_dyn),
            5,
            "dx.op.textureGatherCmp.f32",
            vec![
                op_gather_cmp,
                h_tex2d,
                h_smp,
                cf0,
                cf1,
                undef_f,
                undef_f,
                dyn_x,
                c0,
                c0,
                cf_cmp,
            ],
        ),
        // TextureLoad MSAA sample index & offset
        mk_call(
            Some(r_ld_ms),
            5,
            "dx.op.textureLoad.f32",
            vec![
                op_load, h_texms, c2, dyn_x, c1, undef_i, c1, c_neg1, undef_i,
            ],
        ),
        mk_call(
            Some(r_ld_off),
            5,
            "dx.op.textureLoad.f32",
            vec![op_load, h_tex2d, c0, dyn_x, c1, undef_i, c1, c2, undef_i],
        ),
        // GetDimensions across shapes
        mk_call(
            Some(r_dim_ms),
            6,
            "dx.op.getDimensions",
            vec![op_dims, h_texms, undef_i],
        ),
        mk_call(
            Some(r_dim_arr),
            6,
            "dx.op.getDimensions",
            vec![op_dims, h_texarr, c0],
        ),
        mk_call(
            Some(r_dim_3d),
            6,
            "dx.op.getDimensions",
            vec![op_dims, h_tex3d, c0],
        ),
        mk_call(
            Some(r_dim_cube),
            6,
            "dx.op.getDimensions",
            vec![op_dims, h_texcube, c0],
        ),
        mk_call(
            Some(r_dim_uav),
            6,
            "dx.op.getDimensions",
            vec![op_dims, h_uav, undef_i],
        ),
        // SampleGrad & SampleCmpLevelZero
        mk_call(
            Some(r_grad),
            5,
            "dx.op.sampleGrad.f32",
            vec![
                op_sample_grad,
                h_tex2d,
                h_smp,
                cf0,
                cf1,
                undef_f,
                undef_f,
                c0,
                c0,
                undef_i,
                cf0,
                cf1,
                undef_f,
                cf1,
                cf0,
                undef_f,
            ],
        ),
        mk_call(
            Some(r_cmp_lz),
            5,
            "dx.op.sampleCmpLevelZero.f32",
            vec![
                op_sample_cmp_lz,
                h_tex2d,
                h_smp,
                cf0,
                cf1,
                undef_f,
                undef_f,
                c1,
                c0,
                undef_i,
                cf_cmp,
            ],
        ),
        // CalculateLOD (clamped, unclamped, dynamic)
        mk_call(
            Some(r_lod_c),
            3,
            "dx.op.calculateLOD.f32",
            vec![op_calc_lod, h_tex2d, h_smp, cf0, cf1, undef_f, cb_true],
        ),
        mk_call(
            Some(r_lod_u),
            3,
            "dx.op.calculateLOD.f32",
            vec![op_calc_lod, h_tex2d, h_smp, cf0, cf1, undef_f, cb_false],
        ),
        mk_call(
            Some(r_lod_dyn),
            3,
            "dx.op.calculateLOD.f32",
            vec![op_calc_lod, h_tex2d, h_smp, cf0, cf1, undef_f, dyn_bool],
        ),
        // Sample positions & count
        mk_call(
            Some(r_ms_sp),
            7,
            "dx.op.texture2DMSGetSamplePosition",
            vec![op_tex2dms_sp, h_texms, dyn_x],
        ),
        mk_call(
            Some(r_rt_sp),
            7,
            "dx.op.renderTargetGetSamplePosition",
            vec![op_rt_sp, dyn_x],
        ),
        mk_call(
            Some(r_rt_sc),
            1,
            "dx.op.renderTargetGetSampleCount",
            vec![op_rt_sc],
        ),
        IrInstruction::ExtractVal {
            res_id: r_ms_sp_x,
            ty: 3,
            agg: r_ms_sp,
            indices: vec![0],
        },
        IrInstruction::ExtractVal {
            res_id: r_rt_sp_y,
            ty: 3,
            agg: r_rt_sp,
            indices: vec![1],
        },
        IrInstruction::ExtractVal {
            res_id: r_ms_cnt,
            ty: 1,
            agg: r_dim_ms,
            indices: vec![3],
        },
        IrInstruction::BinOp {
            res_id: r_sum_lod,
            ty: 3,
            op: 0,
            lhs: r_lod_c,
            rhs: r_lod_u,
        },
        mk_call(
            None,
            0,
            "dx.op.textureStore.f32",
            vec![
                op_tex_store,
                h_uav,
                c0,
                c0,
                undef_i,
                r_sum_lod,
                r_ms_sp_x,
                r_rt_sp_y,
                r_lod_dyn,
                r_rt_sc,
            ],
        ),
        mk_call(
            None,
            0,
            "dx.op.textureStore.f32",
            vec![
                op_tex_store,
                h_uav,
                c1,
                c0,
                undef_i,
                r_g_const,
                r_g_dyn,
                r_g_cmp_dyn,
                r_ms_cnt,
                c0,
            ],
        ),
        IrInstruction::Ret { val: None },
    ];

    let mut module = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower SM6 texture/LOD/MSAA shader");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for SM6 texture/LOD/MSAA shader");

    let insts = decode_spv_insts(&words);
    let caps = spv_caps(&insts);
    assert!(caps.contains(&CAP_IMAGE_QUERY), "missing ImageQuery cap");
    assert!(
        caps.contains(&CAP_IMAGE_GATHER_EXTENDED),
        "missing ImageGatherExtended cap"
    );

    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_IMAGE_GATHER
                && ops.get(5) == Some(&IMAGE_OPERAND_CONST_OFFSET))
    );
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_IMAGE_GATHER && ops.get(5) == Some(&IMAGE_OPERAND_OFFSET)));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_IMAGE_DREF_GATHER && ops.get(5) == Some(&IMAGE_OPERAND_OFFSET)));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_IMAGE_FETCH && ops.get(4) == Some(&IMAGE_OPERAND_SAMPLE)));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD
            && (ops.get(4).copied().unwrap_or(0) & IMAGE_OPERAND_GRAD) != 0));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            && (ops.get(5).copied().unwrap_or(0) & IMAGE_OPERAND_LOD) != 0));
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_IMAGE_QUERY_LOD)
            .count(),
        3
    );
    assert!(insts.iter().filter(|(op, _)| *op == OP_IMAGE_QUERY_SAMPLES).count() >= 2, "expected OpImageQuerySamples for both GetDimensions(Texture2DMS) and Texture2DMSGetSamplePosition");
    assert!(insts.iter().any(|(op, _)| *op == OP_IMAGE_QUERY_SIZE));
    assert!(insts.iter().any(|(op, _)| *op == OP_IMAGE_QUERY_SIZE_LOD));
    assert!(insts.iter().any(|(op, _)| *op == OP_IMAGE_QUERY_LEVELS));
    assert!(insts.iter().any(|(op, _)| *op == OP_SPEC_CONSTANT));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_SPEC_ID)));

    // Trace ImageWrite operand back to real OpImageQueryLod, OpImageQuerySamples, and OpSpecConstant.
    let defs = spv_def_map(&insts);
    let img_writes: Vec<&Vec<u32>> = insts
        .iter()
        .filter_map(|(op, ops)| (*op == OP_IMAGE_WRITE).then_some(ops))
        .collect();
    assert_eq!(img_writes.len(), 2);
    let w0_texel = defs
        .get(&img_writes[0][2])
        .expect("texel composite construct");
    assert_eq!(w0_texel.0, OP_COMPOSITE_CONSTRUCT);
    let ch0 = defs
        .get(&w0_texel.1[2])
        .expect("sum of clamped and unclamped lod");
    assert_eq!(ch0.0, OP_F_ADD);
    let lod0_def = defs.get(&ch0.1[2]).expect("clamped lod extract");
    assert_eq!(lod0_def.0, OP_COMPOSITE_EXTRACT);
    assert_eq!(lod0_def.1[3], 0, "clamped LOD must extract component 0");
    let lod1_def = defs.get(&ch0.1[3]).expect("unclamped lod extract");
    assert_eq!(lod1_def.0, OP_COMPOSITE_EXTRACT);
    assert_eq!(lod1_def.1[3], 1, "unclamped LOD must extract component 1");
    assert_eq!(
        defs.get(&lod0_def.1[2]).map(|d| d.0),
        Some(OP_IMAGE_QUERY_LOD)
    );
    assert_eq!(
        defs.get(&lod1_def.1[2]).map(|d| d.0),
        Some(OP_IMAGE_QUERY_LOD)
    );
}

#[test]
fn entry271_wave_all_equal_and_sm6_wave_intrinsics_wave32_wave64() {
    let mut values = Vec::new();
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let c2 = push_c_u32(&mut values, 2);
    let c3 = push_c_u32(&mut values, 3);
    let cf1 = push_c_f32(&mut values, 1.5);
    let undef_i = push_undef(&mut values, 1);

    let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
    let op_tid = push_c_u32(&mut values, DXOP_THREAD_ID);
    let op_lane_idx = push_c_u32(&mut values, DXOP_WAVE_GET_LANE_INDEX);
    let op_lane_cnt = push_c_u32(&mut values, DXOP_WAVE_GET_LANE_COUNT);
    let op_all_eq = push_c_u32(&mut values, DXOP_WAVE_ACTIVE_ALL_EQUAL);
    let op_ballot = push_c_u32(&mut values, DXOP_WAVE_ACTIVE_BALLOT);
    let op_read_at = push_c_u32(&mut values, DXOP_WAVE_READ_LANE_AT);
    let op_read_first = push_c_u32(&mut values, DXOP_WAVE_READ_LANE_FIRST);
    let op_active_op = push_c_u32(&mut values, DXOP_WAVE_ACTIVE_OP);
    let op_active_bit = push_c_u32(&mut values, DXOP_WAVE_ACTIVE_BIT);
    let op_prefix_op = push_c_u32(&mut values, DXOP_WAVE_PREFIX_OP);
    let op_quad_at = push_c_u32(&mut values, DXOP_QUAD_READ_LANE_AT);
    let op_quad_op = push_c_u32(&mut values, DXOP_QUAD_OP);
    let op_buf_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

    let h_uav = push_inst_val(&mut values, 4);
    let tid = push_inst_val(&mut values, 1);
    let b_pred = push_inst_val(&mut values, 2);
    let lane_idx = push_inst_val(&mut values, 1);
    let lane_cnt = push_inst_val(&mut values, 1);
    let eq_i = push_inst_val(&mut values, 2);
    let eq_f = push_inst_val(&mut values, 2);
    let eq_b = push_inst_val(&mut values, 2);
    let ballot = push_inst_val(&mut values, 8);
    let ballot_hi = push_inst_val(&mut values, 1); // upper 32 bits for Wave64
    let rl_at = push_inst_val(&mut values, 1);
    let rl_first = push_inst_val(&mut values, 1);
    let w_sum = push_inst_val(&mut values, 1);
    let w_umin = push_inst_val(&mut values, 1);
    let w_and = push_inst_val(&mut values, 1);
    let w_or = push_inst_val(&mut values, 1);
    let w_xor = push_inst_val(&mut values, 1);
    let p_sum = push_inst_val(&mut values, 1);
    let p_prod = push_inst_val(&mut values, 3);
    let q_at = push_inst_val(&mut values, 1);
    let q_swap_x = push_inst_val(&mut values, 1);
    let q_swap_y = push_inst_val(&mut values, 1);
    let q_swap_d = push_inst_val(&mut values, 1);

    let resources = vec![DxilResDesc {
        range_id: 0,
        class: DxilResClass::Uav,
        space: 0,
        reg: 0,
        range_size: 1,
        shape: 11,
        elem_type: 5,
        stride_bytes: 0,
        global_val_id: None,
    }];
    let cb_false = push_c_i1(&mut values, false);
    let blk = vec![
        mk_call(
            Some(h_uav),
            4,
            "dx.op.createHandle",
            vec![op_create, c1, c0, c0, cb_false],
        ),
        mk_call(Some(tid), 1, "dx.op.threadId.i32", vec![op_tid, c0]),
        IrInstruction::Cmp {
            res_id: b_pred,
            ty: 2,
            lhs: tid,
            rhs: c0,
            pred: 32,
        },
        mk_call(
            Some(lane_idx),
            1,
            "dx.op.waveGetLaneIndex",
            vec![op_lane_idx],
        ),
        mk_call(
            Some(lane_cnt),
            1,
            "dx.op.waveGetLaneCount",
            vec![op_lane_cnt],
        ),
        mk_call(
            Some(eq_i),
            2,
            "dx.op.waveActiveAllEqual.i32",
            vec![op_all_eq, tid],
        ),
        mk_call(
            Some(eq_f),
            2,
            "dx.op.waveActiveAllEqual.f32",
            vec![op_all_eq, cf1],
        ),
        mk_call(
            Some(eq_b),
            2,
            "dx.op.waveActiveAllEqual.i1",
            vec![op_all_eq, b_pred],
        ),
        mk_call(
            Some(ballot),
            8,
            "dx.op.waveActiveBallot",
            vec![op_ballot, b_pred],
        ),
        IrInstruction::ExtractVal {
            res_id: ballot_hi,
            ty: 1,
            agg: ballot,
            indices: vec![1],
        },
        mk_call(
            Some(rl_at),
            1,
            "dx.op.waveReadLaneAt.i32",
            vec![op_read_at, tid, c1],
        ),
        mk_call(
            Some(rl_first),
            1,
            "dx.op.waveReadLaneFirst.i32",
            vec![op_read_first, tid],
        ),
        mk_call(
            Some(w_sum),
            1,
            "dx.op.waveActiveOp.i32",
            vec![op_active_op, tid, c0, c0],
        ),
        mk_call(
            Some(w_umin),
            1,
            "dx.op.waveActiveOp.i32",
            vec![op_active_op, tid, c2, c1],
        ),
        mk_call(
            Some(w_and),
            1,
            "dx.op.waveActiveBit.i32",
            vec![op_active_bit, tid, c0],
        ),
        mk_call(
            Some(w_or),
            1,
            "dx.op.waveActiveBit.i32",
            vec![op_active_bit, tid, c1],
        ),
        mk_call(
            Some(w_xor),
            1,
            "dx.op.waveActiveBit.i32",
            vec![op_active_bit, tid, c2],
        ),
        mk_call(
            Some(p_sum),
            1,
            "dx.op.wavePrefixOp.i32",
            vec![op_prefix_op, tid, c0, c0],
        ),
        mk_call(
            Some(p_prod),
            3,
            "dx.op.wavePrefixOp.f32",
            vec![op_prefix_op, cf1, c1, c0],
        ),
        mk_call(
            Some(q_at),
            1,
            "dx.op.quadReadLaneAt.i32",
            vec![op_quad_at, tid, c2],
        ),
        mk_call(
            Some(q_swap_x),
            1,
            "dx.op.quadOp.i32",
            vec![op_quad_op, tid, c0],
        ),
        mk_call(
            Some(q_swap_y),
            1,
            "dx.op.quadOp.i32",
            vec![op_quad_op, tid, c1],
        ),
        mk_call(
            Some(q_swap_d),
            1,
            "dx.op.quadOp.i32",
            vec![op_quad_op, tid, c2],
        ),
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.i32",
            vec![
                op_buf_store,
                h_uav,
                c0,
                undef_i,
                lane_idx,
                lane_cnt,
                ballot_hi,
                eq_i,
                c3,
            ],
        ),
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.i32",
            vec![
                op_buf_store,
                h_uav,
                c1,
                undef_i,
                rl_at,
                rl_first,
                w_sum,
                w_umin,
                c3,
            ],
        ),
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.i32",
            vec![
                op_buf_store,
                h_uav,
                c2,
                undef_i,
                w_and,
                w_or,
                w_xor,
                p_sum,
                c3,
            ],
        ),
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.i32",
            vec![
                op_buf_store,
                h_uav,
                c3,
                undef_i,
                q_at,
                q_swap_x,
                q_swap_y,
                q_swap_d,
                c3,
            ],
        ),
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.f32",
            vec![op_buf_store, h_uav, c0, undef_i, p_prod, eq_f, eq_b, c0, c1],
        ),
        IrInstruction::Ret { val: None },
    ];

    let mut module = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower SM6 wave/quad shader");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for SM6 wave/quad shader");

    let insts = decode_spv_insts(&words);
    let caps = spv_caps(&insts);
    for cap in [
        CAP_GROUP_NON_UNIFORM,
        CAP_GROUP_NON_UNIFORM_VOTE,
        CAP_GROUP_NON_UNIFORM_ARITHMETIC,
        CAP_GROUP_NON_UNIFORM_BALLOT,
        CAP_GROUP_NON_UNIFORM_SHUFFLE,
        CAP_GROUP_NON_UNIFORM_QUAD,
    ] {
        assert!(
            caps.contains(&cap),
            "missing GroupNonUniform capability {cap}"
        );
    }
    let consts = spv_const_u32_map(&insts);
    let all_eq_ops: Vec<&Vec<u32>> = insts
        .iter()
        .filter_map(|(op, ops)| (*op == OP_GROUP_NON_UNIFORM_ALL_EQUAL).then_some(ops))
        .collect();
    assert_eq!(
        all_eq_ops.len(),
        3,
        "expected 3 OpGroupNonUniformAllEqual instructions"
    );
    for ops in all_eq_ops {
        assert_eq!(consts.get(&ops[2]), Some(&SCOPE_SUBGROUP));
    }
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_I_ADD
            && consts.get(&ops[2]) == Some(&SCOPE_SUBGROUP)
            && ops[3] == GROUP_OP_EXCLUSIVE_SCAN));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_F_MUL
            && consts.get(&ops[2]) == Some(&SCOPE_SUBGROUP)
            && ops[3] == GROUP_OP_EXCLUSIVE_SCAN));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
            && consts.get(&ops[2]) == Some(&SCOPE_SUBGROUP)));
    assert_eq!(
        insts
            .iter()
            .filter(|(op, ops)| *op == OP_GROUP_NON_UNIFORM_QUAD_SWAP
                && consts.get(&ops[2]) == Some(&SCOPE_SUBGROUP))
            .count(),
        3
    );
    assert!(insts
        .iter()
        .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BITWISE_AND));
    assert!(insts
        .iter()
        .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BITWISE_OR));
    assert!(insts
        .iter()
        .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BITWISE_XOR));
    assert!(insts
        .iter()
        .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(insts
        .iter()
        .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST));
    assert!(insts
        .iter()
        .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_U_MIN));
    // Wave64 ballot lane extraction reads component 1 from v4u32 ballot.
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_COMPOSITE_EXTRACT && ops.get(3) == Some(&1)));
    assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
        && ops.get(1..) == Some(&[DEC_BUILTIN, BUILTIN_SUBGROUP_SIZE])));
    assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
        && ops.get(1..) == Some(&[DEC_BUILTIN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID])));
}

#[test]
fn entry271_dxr11_ray_query_full_intrinsics_and_operand_tracing() {
    let mut values = Vec::new();
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let c2 = push_c_u32(&mut values, 2);
    let c3 = push_c_u32(&mut values, 3);
    let c_mask = push_c_u32(&mut values, 0x1FF);
    let cf0 = push_c_f32(&mut values, 0.0);
    let cf1 = push_c_f32(&mut values, 1.0);
    let cf_tmin = push_c_f32(&mut values, 0.01);
    let cf_tmax = push_c_f32(&mut values, 100.0);
    let cb_false = push_c_i1(&mut values, false);
    let undef_i = push_undef(&mut values, 1);

    let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
    let op_alloc_rq = push_c_u32(&mut values, DXOP_ALLOCATE_RAY_QUERY);
    let op_trace = push_c_u32(&mut values, DXOP_RAY_QUERY_TRACE_RAY_INLINE);
    let op_proceed = push_c_u32(&mut values, DXOP_RAY_QUERY_PROCEED);
    let op_abort = push_c_u32(&mut values, DXOP_RAY_QUERY_ABORT);
    let op_commit_tri = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMIT_NON_OPAQUE_TRIANGLE_HIT);
    let op_commit_proc = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMIT_PROCEDURAL_PRIMITIVE_HIT);
    let op_c_stat = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_STATUS);
    let op_cand_ty = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_TYPE);
    let op_cand_o2w = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_OBJECT_TO_WORLD_3X4);
    let op_cand_w2o = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_WORLD_TO_OBJECT_3X4);
    let op_comm_o2w = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4);
    let op_comm_w2o = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_WORLD_TO_OBJECT_3X4);
    let op_non_op = push_c_u32(
        &mut values,
        DXOP_RAY_QUERY_CANDIDATE_PROCEDURAL_PRIMITIVE_NON_OPAQUE,
    );
    let op_cand_ff = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_FRONT_FACE);
    let op_comm_ff = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_TRIANGLE_FRONT_FACE);
    let op_cand_bary = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_BARYCENTRICS);
    let op_comm_bary = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS);
    let op_rflags = push_c_u32(&mut values, DXOP_RAY_QUERY_RAY_FLAGS);
    let op_worig = push_c_u32(&mut values, DXOP_RAY_QUERY_WORLD_RAY_ORIGIN);
    let op_wdir = push_c_u32(&mut values, DXOP_RAY_QUERY_WORLD_RAY_DIRECTION);
    let op_tmin = push_c_u32(&mut values, DXOP_RAY_QUERY_RAY_TMIN);
    let op_cand_t = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_TRIANGLE_RAY_T);
    let op_comm_t = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_RAY_T);
    let op_cand_iidx = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_INSTANCE_INDEX);
    let op_cand_iid = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_INSTANCE_ID);
    let op_cand_geo = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_GEOMETRY_INDEX);
    let op_cand_prim = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_PRIMITIVE_INDEX);
    let op_cand_oorig = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_ORIGIN);
    let op_cand_odir = push_c_u32(&mut values, DXOP_RAY_QUERY_CANDIDATE_OBJECT_RAY_DIRECTION);
    let op_comm_iidx = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_INSTANCE_INDEX);
    let op_comm_iid = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_INSTANCE_ID);
    let op_comm_geo = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_GEOMETRY_INDEX);
    let op_comm_prim = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_PRIMITIVE_INDEX);
    let op_comm_oorig = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_ORIGIN);
    let op_comm_odir = push_c_u32(&mut values, DXOP_RAY_QUERY_COMMITTED_OBJECT_RAY_DIRECTION);
    let op_cand_sbt = push_c_u32(
        &mut values,
        DXOP_RAY_QUERY_CANDIDATE_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX,
    );
    let op_comm_sbt = push_c_u32(
        &mut values,
        DXOP_RAY_QUERY_COMMITTED_INSTANCE_CONTRIBUTION_TO_HIT_GROUP_INDEX,
    );
    let op_buf_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

    let h_as = push_inst_val(&mut values, 4);
    let h_uav = push_inst_val(&mut values, 4);
    let rq = push_inst_val(&mut values, 1);
    let proceeded = push_inst_val(&mut values, 2);
    let v_ids: Vec<usize> = (0..31).map(|_| push_inst_val(&mut values, 3)).collect();

    let resources = vec![
        DxilResDesc {
            range_id: 0,
            class: DxilResClass::Srv,
            space: 0,
            reg: 0,
            range_size: 1,
            shape: 16,
            elem_type: 0,
            stride_bytes: 0,
            global_val_id: None,
        }, // AccelerationStructure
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

    // Put Proceed() loop across basic blocks to confirm RayQuery handle survives CFG lowering.
    let bb0 = vec![
        mk_call(
            Some(h_as),
            4,
            "dx.op.createHandle",
            vec![op_create, c0, c0, c0, cb_false],
        ),
        mk_call(
            Some(h_uav),
            4,
            "dx.op.createHandle",
            vec![op_create, c1, c0, c0, cb_false],
        ),
        mk_call(Some(rq), 1, "dx.op.allocateRayQuery", vec![op_alloc_rq, c0]),
        mk_call(
            None,
            0,
            "dx.op.rayQuery_TraceRayInline",
            vec![
                op_trace, rq, h_as, c0, c_mask, cf0, cf0, cf0, cf_tmin, cf0, cf0, cf1, cf_tmax,
            ],
        ),
        mk_call(
            Some(proceeded),
            2,
            "dx.op.rayQuery_Proceed",
            vec![op_proceed, rq],
        ),
        IrInstruction::CondBr {
            cond: proceeded,
            true_bb: 1,
            false_bb: 2,
        },
    ];
    let bb1 = vec![
        mk_call(
            Some(v_ids[0]),
            1,
            "dx.op.rayQuery_CandidateType",
            vec![op_cand_ty, rq],
        ),
        mk_call(
            Some(v_ids[1]),
            2,
            "dx.op.rayQuery_CandidateProceduralPrimitiveNonOpaque",
            vec![op_non_op, rq],
        ),
        mk_call(
            Some(v_ids[2]),
            2,
            "dx.op.rayQuery_CandidateTriangleFrontFace",
            vec![op_cand_ff, rq],
        ),
        mk_call(
            Some(v_ids[3]),
            3,
            "dx.op.rayQuery_CandidateTriangleBarycentrics",
            vec![op_cand_bary, rq, c1],
        ),
        mk_call(
            Some(v_ids[4]),
            3,
            "dx.op.rayQuery_CandidateObjectToWorld3x4",
            vec![op_cand_o2w, rq, c1, c3],
        ),
        mk_call(
            Some(v_ids[5]),
            3,
            "dx.op.rayQuery_CandidateWorldToObject3x4",
            vec![op_cand_w2o, rq, c2, c0],
        ),
        mk_call(
            Some(v_ids[6]),
            3,
            "dx.op.rayQuery_CandidateTriangleRayT",
            vec![op_cand_t, rq],
        ),
        mk_call(
            Some(v_ids[7]),
            1,
            "dx.op.rayQuery_CandidateInstanceIndex",
            vec![op_cand_iidx, rq],
        ),
        mk_call(
            Some(v_ids[8]),
            1,
            "dx.op.rayQuery_CandidateInstanceID",
            vec![op_cand_iid, rq],
        ),
        mk_call(
            Some(v_ids[9]),
            1,
            "dx.op.rayQuery_CandidateGeometryIndex",
            vec![op_cand_geo, rq],
        ),
        mk_call(
            Some(v_ids[10]),
            1,
            "dx.op.rayQuery_CandidatePrimitiveIndex",
            vec![op_cand_prim, rq],
        ),
        mk_call(
            Some(v_ids[11]),
            3,
            "dx.op.rayQuery_CandidateObjectRayOrigin",
            vec![op_cand_oorig, rq, c0],
        ),
        mk_call(
            Some(v_ids[12]),
            3,
            "dx.op.rayQuery_CandidateObjectRayDirection",
            vec![op_cand_odir, rq, c2],
        ),
        mk_call(
            Some(v_ids[13]),
            1,
            "dx.op.rayQuery_CandidateInstanceContributionToHitGroupIndex",
            vec![op_cand_sbt, rq],
        ),
        mk_call(
            None,
            0,
            "dx.op.rayQuery_CommitNonOpaqueTriangleHit",
            vec![op_commit_tri, rq],
        ),
        mk_call(
            None,
            0,
            "dx.op.rayQuery_CommitProceduralPrimitiveHit",
            vec![op_commit_proc, rq, v_ids[6]],
        ),
        mk_call(None, 0, "dx.op.rayQuery_Abort", vec![op_abort, rq]),
        IrInstruction::Br { target_bb: 2 },
    ];
    let bb2 = vec![
        mk_call(
            Some(v_ids[14]),
            1,
            "dx.op.rayQuery_CommittedStatus",
            vec![op_c_stat, rq],
        ),
        mk_call(
            Some(v_ids[15]),
            2,
            "dx.op.rayQuery_CommittedTriangleFrontFace",
            vec![op_comm_ff, rq],
        ),
        mk_call(
            Some(v_ids[16]),
            3,
            "dx.op.rayQuery_CommittedTriangleBarycentrics",
            vec![op_comm_bary, rq, c0],
        ),
        mk_call(
            Some(v_ids[17]),
            3,
            "dx.op.rayQuery_CommittedObjectToWorld3x4",
            vec![op_comm_o2w, rq, c0, c3],
        ),
        mk_call(
            Some(v_ids[18]),
            3,
            "dx.op.rayQuery_CommittedWorldToObject3x4",
            vec![op_comm_w2o, rq, c2, c1],
        ),
        mk_call(
            Some(v_ids[19]),
            1,
            "dx.op.rayQuery_RayFlags",
            vec![op_rflags, rq],
        ),
        mk_call(
            Some(v_ids[20]),
            3,
            "dx.op.rayQuery_WorldRayOrigin",
            vec![op_worig, rq, c1],
        ),
        mk_call(
            Some(v_ids[21]),
            3,
            "dx.op.rayQuery_WorldRayDirection",
            vec![op_wdir, rq, c2],
        ),
        mk_call(
            Some(v_ids[22]),
            3,
            "dx.op.rayQuery_RayTMin",
            vec![op_tmin, rq],
        ),
        mk_call(
            Some(v_ids[23]),
            3,
            "dx.op.rayQuery_CommittedRayT",
            vec![op_comm_t, rq],
        ),
        mk_call(
            Some(v_ids[24]),
            1,
            "dx.op.rayQuery_CommittedInstanceIndex",
            vec![op_comm_iidx, rq],
        ),
        mk_call(
            Some(v_ids[25]),
            1,
            "dx.op.rayQuery_CommittedInstanceID",
            vec![op_comm_iid, rq],
        ),
        mk_call(
            Some(v_ids[26]),
            1,
            "dx.op.rayQuery_CommittedGeometryIndex",
            vec![op_comm_geo, rq],
        ),
        mk_call(
            Some(v_ids[27]),
            1,
            "dx.op.rayQuery_CommittedPrimitiveIndex",
            vec![op_comm_prim, rq],
        ),
        mk_call(
            Some(v_ids[28]),
            3,
            "dx.op.rayQuery_CommittedObjectRayOrigin",
            vec![op_comm_oorig, rq, c1],
        ),
        mk_call(
            Some(v_ids[29]),
            3,
            "dx.op.rayQuery_CommittedObjectRayDirection",
            vec![op_comm_odir, rq, c0],
        ),
        mk_call(
            Some(v_ids[30]),
            1,
            "dx.op.rayQuery_CommittedInstanceContributionToHitGroupIndex",
            vec![op_comm_sbt, rq],
        ),
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.f32",
            vec![
                op_buf_store,
                h_uav,
                c0,
                undef_i,
                v_ids[16],
                v_ids[17],
                v_ids[18],
                v_ids[23],
                c3,
            ],
        ),
        IrInstruction::Ret { val: None },
    ];

    let mut module = mk_test_module(ShaderStage::Compute, resources, values, vec![bb0, bb1, bb2]);
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower DXR 1.1 RayQuery shader");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for DXR 1.1 RayQuery shader");

    let insts = decode_spv_insts(&words);
    let caps = spv_caps(&insts);
    assert!(caps.contains(&CAP_RAY_QUERY_KHR));
    assert!(!caps.contains(&CAP_RAY_TRACING_KHR));
    for req_op in [
        OP_TYPE_RAY_QUERY_KHR,
        OP_RAY_QUERY_INITIALIZE_KHR,
        OP_RAY_QUERY_PROCEED_KHR,
        OP_RAY_QUERY_TERMINATE_KHR,
        OP_RAY_QUERY_CONFIRM_INTERSECTION_KHR,
        OP_RAY_QUERY_GENERATE_INTERSECTION_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_WORLD_TO_OBJECT_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
        OP_RAY_QUERY_GET_RAY_FLAGS_KHR,
        OP_RAY_QUERY_GET_WORLD_RAY_ORIGIN_KHR,
        OP_RAY_QUERY_GET_WORLD_RAY_DIRECTION_KHR,
        OP_RAY_QUERY_GET_RAY_TMIN_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_ORIGIN_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_OBJECT_RAY_DIRECTION_KHR,
        OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_RECORD_OFFSET_KHR,
        OP_LOGICAL_NOT,
    ] {
        assert!(
            insts.iter().any(|(op, _)| *op == req_op),
            "missing RayQuery SPIR-V opcode {req_op}"
        );
    }
    // Verify AABB non-opaque inversion consumes CandidateAABBOpaqueKHR directly.
    let defs = spv_def_map(&insts);
    assert!(insts.iter().any(|(op, ops)| {
        *op == OP_LOGICAL_NOT
            && defs.get(&ops[2]).map(|d| d.0)
                == Some(OP_RAY_QUERY_GET_INTERSECTION_CANDIDATE_AABB_OPAQUE_KHR)
    }));
    // Verify committed ObjectToWorld3x4(row=0, col=3) extracts [col=3, row=0].
    assert!(insts.iter().any(|(op, ops)| {
        *op == OP_COMPOSITE_EXTRACT
            && ops.len() == 5
            && ops[3] == 3
            && ops[4] == 0
            && defs.get(&ops[2]).map(|d| d.0)
                == Some(OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR)
    }));
}

#[test]
fn entry271_atomic_binop_and_cmp_xchg_buffers_and_typed_uav() {
    let mut values = Vec::new();
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let c2 = push_c_u32(&mut values, 2);
    let c4 = push_c_u32(&mut values, 4);
    let c8 = push_c_u32(&mut values, 8);
    let c_cmp = push_c_u32(&mut values, 0x1111);
    let c_new = push_c_u32(&mut values, 0x2222);
    let cb_false = push_c_i1(&mut values, false);
    let undef_i = push_undef(&mut values, 1);

    let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
    let op_heap = push_c_u32(&mut values, DXOP_CREATE_HANDLE_FROM_HEAP);
    let op_ann = push_c_u32(&mut values, DXOP_ANNOTATE_HANDLE);
    let op_bin = push_c_u32(&mut values, DXOP_ATOMIC_BINOP);
    let op_cas = push_c_u32(&mut values, DXOP_ATOMIC_CMP_XCHG);
    let op_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

    // ResourceProperties for RWByteAddressBuffer (kind 11 = 11, stride 0)
    let rp_raw = values.len();
    values.push(LlvmValue {
        ty: 9,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 9,
            val: LlvmConstant::Aggregate(vec![c0, c0]),
        },
    });
    let c_rp_w0 = push_c_u32(&mut values, 11 | (1 << 12)); // raw buffer + UAV flag
    let rp_raw_uav = values.len();
    values.push(LlvmValue {
        ty: 9,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 9,
            val: LlvmConstant::Aggregate(vec![c_rp_w0, c0]),
        },
    });
    let _ = rp_raw;

    let h_raw = push_inst_val(&mut values, 4);
    let h_struct = push_inst_val(&mut values, 4);
    let h_img = push_inst_val(&mut values, 4);
    let h_heap = push_inst_val(&mut values, 4);
    let h_heap_ann = push_inst_val(&mut values, 4);
    let r0 = push_inst_val(&mut values, 1);
    let r1 = push_inst_val(&mut values, 1);
    let r2 = push_inst_val(&mut values, 1);
    let r3 = push_inst_val(&mut values, 1);
    let r4 = push_inst_val(&mut values, 1);

    let resources = vec![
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
        }, // RWByteAddressBuffer
        DxilResDesc {
            range_id: 1,
            class: DxilResClass::Uav,
            space: 0,
            reg: 1,
            range_size: 1,
            shape: 12,
            elem_type: 5,
            stride_bytes: 16,
            global_val_id: None,
        }, // RWStructuredBuffer
        DxilResDesc {
            range_id: 2,
            class: DxilResClass::Uav,
            space: 0,
            reg: 2,
            range_size: 1,
            shape: 2,
            elem_type: 5,
            stride_bytes: 0,
            global_val_id: None,
        }, // RWTexture2D<uint>
    ];
    let blk = vec![
        mk_call(
            Some(h_raw),
            4,
            "dx.op.createHandle",
            vec![op_create, c1, c0, c0, cb_false],
        ),
        mk_call(
            Some(h_struct),
            4,
            "dx.op.createHandle",
            vec![op_create, c1, c1, c1, cb_false],
        ),
        mk_call(
            Some(h_img),
            4,
            "dx.op.createHandle",
            vec![op_create, c1, c2, c2, cb_false],
        ),
        mk_call(
            Some(h_heap),
            4,
            "dx.op.createHandleFromHeap",
            vec![op_heap, c0, cb_false, cb_false],
        ),
        mk_call(
            Some(h_heap_ann),
            4,
            "dx.op.annotateHandle",
            vec![op_ann, h_heap, rp_raw_uav],
        ),
        mk_call(
            Some(r0),
            1,
            "dx.op.atomicCompareExchange.i32",
            vec![op_cas, h_raw, c8, undef_i, undef_i, c_cmp, c_new],
        ),
        mk_call(
            Some(r1),
            1,
            "dx.op.atomicCompareExchange.i32",
            vec![op_cas, h_struct, c1, c4, undef_i, c_cmp, c_new],
        ),
        mk_call(
            Some(r2),
            1,
            "dx.op.atomicCompareExchange.i32",
            vec![op_cas, h_img, c1, c2, undef_i, c_cmp, c_new],
        ),
        mk_call(
            Some(r3),
            1,
            "dx.op.atomicCompareExchange.i32",
            vec![op_cas, h_heap_ann, c4, undef_i, undef_i, c_cmp, c_new],
        ),
        mk_call(
            Some(r4),
            1,
            "dx.op.atomicBinOp.i32",
            vec![op_bin, h_raw, c0, c0, undef_i, undef_i, c1],
        ),
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.i32",
            vec![op_store, h_raw, c0, undef_i, r0, r1, r2, r3, c_cmp],
        ),
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.i32",
            vec![op_store, h_raw, c4, undef_i, r4, c0, c0, c0, c1],
        ),
        IrInstruction::Ret { val: None },
    ];
    let mut module = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower atomic CAS + BinOp shader");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for atomic CAS + BinOp shader");

    let insts = decode_spv_insts(&words);
    let consts = spv_const_u32_map(&insts);
    let cas_ops: Vec<&Vec<u32>> = insts
        .iter()
        .filter_map(|(op, ops)| (*op == OP_ATOMIC_COMPARE_EXCHANGE).then_some(ops))
        .collect();
    assert_eq!(
        cas_ops.len(),
        4,
        "expected 4 OpAtomicCompareExchange ops (raw, struct, img, bindless)"
    );
    for ops in cas_ops {
        // SPIR-V operand order: value (new = 0x2222) at index 6, comparator (cmp = 0x1111) at index 7.
        assert_eq!(
            consts.get(&ops[6]),
            Some(&0x2222),
            "value operand must be newValue"
        );
        assert_eq!(
            consts.get(&ops[7]),
            Some(&0x1111),
            "comparator operand must be compareValue"
        );
    }
    assert!(insts.iter().any(|(op, _)| *op == OP_IMAGE_TEXEL_POINTER));
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_TYPE_IMAGE && ops.get(7) == Some(&33)),
        "atomic RWTexture2D<uint> must use R32ui image format (33)"
    );
}

#[test]
fn entry271_bindless_buffer_get_dimensions() {
    let mut values = Vec::new();
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let c_stride = push_c_u32(&mut values, 16);
    let c_rp_struct = push_c_u32(&mut values, 12 | (1 << 12)); // StructuredBuffer UAV
    let c_rp_raw = push_c_u32(&mut values, 11 | (1 << 12)); // RawBuffer UAV
    let cb_false = push_c_i1(&mut values, false);
    let cb_true = push_c_i1(&mut values, true);
    let undef_i = push_undef(&mut values, 1);

    let rp_struct = values.len();
    values.push(LlvmValue {
        ty: 9,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 9,
            val: LlvmConstant::Aggregate(vec![c_rp_struct, c_stride]),
        },
    });
    let rp_raw = values.len();
    values.push(LlvmValue {
        ty: 9,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 9,
            val: LlvmConstant::Aggregate(vec![c_rp_raw, c0]),
        },
    });

    let op_heap = push_c_u32(&mut values, DXOP_CREATE_HANDLE_FROM_HEAP);
    let op_ann = push_c_u32(&mut values, DXOP_ANNOTATE_HANDLE);
    let op_dims = push_c_u32(&mut values, DXOP_GET_DIMENSIONS);
    let op_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

    let h0 = push_inst_val(&mut values, 4);
    let h_struct = push_inst_val(&mut values, 4);
    let h1 = push_inst_val(&mut values, 4);
    let h_raw = push_inst_val(&mut values, 4);
    let d_struct = push_inst_val(&mut values, 6);
    let d_raw = push_inst_val(&mut values, 6);
    let n_structs = push_inst_val(&mut values, 1);
    let stride_out = push_inst_val(&mut values, 1);
    let raw_bytes = push_inst_val(&mut values, 1);

    let blk = vec![
        mk_call(
            Some(h0),
            4,
            "dx.op.createHandleFromHeap",
            vec![op_heap, c0, cb_false, cb_true],
        ),
        mk_call(
            Some(h_struct),
            4,
            "dx.op.annotateHandle",
            vec![op_ann, h0, rp_struct],
        ),
        mk_call(
            Some(h1),
            4,
            "dx.op.createHandleFromHeap",
            vec![op_heap, c1, cb_false, cb_false],
        ),
        mk_call(
            Some(h_raw),
            4,
            "dx.op.annotateHandle",
            vec![op_ann, h1, rp_raw],
        ),
        mk_call(
            Some(d_struct),
            6,
            "dx.op.getDimensions",
            vec![op_dims, h_struct, undef_i],
        ),
        mk_call(
            Some(d_raw),
            6,
            "dx.op.getDimensions",
            vec![op_dims, h_raw, undef_i],
        ),
        IrInstruction::ExtractVal {
            res_id: n_structs,
            ty: 1,
            agg: d_struct,
            indices: vec![0],
        },
        IrInstruction::ExtractVal {
            res_id: stride_out,
            ty: 1,
            agg: d_struct,
            indices: vec![1],
        },
        IrInstruction::ExtractVal {
            res_id: raw_bytes,
            ty: 1,
            agg: d_raw,
            indices: vec![0],
        },
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.i32",
            vec![
                op_store, h_raw, c0, undef_i, n_structs, stride_out, raw_bytes, c0, c1,
            ],
        ),
        IrInstruction::Ret { val: None },
    ];
    let mut module = mk_test_module(ShaderStage::Compute, Vec::new(), values, vec![blk]);
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower bindless buffer GetDimensions");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for bindless buffer GetDimensions");

    let insts = decode_spv_insts(&words);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_ARRAY_LENGTH)
            .count(),
        2
    );
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&DEC_NON_UNIFORM)));
}

#[test]
fn entry271_malformed_operands_rejected() {
    let lower_one =
        |resources: Vec<DxilResDesc>, values: Vec<LlvmValue>, blk: Vec<IrInstruction>| {
            let mut m = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
            let f = m.entry_function.take().unwrap();
            let mut ctx = DxilSpirvCtx::new(&m);
            ctx.lower_function(&f)
        };

    // Missing arg for texture2DMSGetSamplePosition
    {
        let mut v = Vec::new();
        let op = push_c_u32(&mut v, DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION);
        let res = push_inst_val(&mut v, 7);
        assert!(lower_one(
            Vec::new(),
            v,
            vec![
                mk_call(Some(res), 7, "dx.op.texture2DMSGetSamplePosition", vec![op]),
                IrInstruction::Ret { val: None }
            ]
        )
        .is_err());
    }
    // Non-MSAA texture passed to texture2DMSGetSamplePosition
    {
        let mut v = Vec::new();
        let c0 = push_c_u32(&mut v, 0);
        let cb = push_c_i1(&mut v, false);
        let op_c = push_c_u32(&mut v, DXOP_CREATE_HANDLE);
        let op_sp = push_c_u32(&mut v, DXOP_TEXTURE2DMS_GET_SAMPLE_POSITION);
        let h = push_inst_val(&mut v, 4);
        let res = push_inst_val(&mut v, 7);
        let r = vec![DxilResDesc {
            range_id: 0,
            class: DxilResClass::Srv,
            space: 0,
            reg: 0,
            range_size: 1,
            shape: 2,
            elem_type: 9,
            stride_bytes: 0,
            global_val_id: None,
        }];
        assert!(lower_one(
            r,
            v,
            vec![
                mk_call(Some(h), 4, "dx.op.createHandle", vec![op_c, c0, c0, c0, cb]),
                mk_call(
                    Some(res),
                    7,
                    "dx.op.texture2DMSGetSamplePosition",
                    vec![op_sp, h, c0]
                ),
                IrInstruction::Ret { val: None }
            ]
        )
        .is_err());
    }
    // Missing arg for calculateLOD
    {
        let mut v = Vec::new();
        let op = push_c_u32(&mut v, DXOP_CALCULATE_LOD);
        let res = push_inst_val(&mut v, 3);
        assert!(lower_one(
            Vec::new(),
            v,
            vec![
                mk_call(Some(res), 3, "dx.op.calculateLOD.f32", vec![op]),
                IrInstruction::Ret { val: None }
            ]
        )
        .is_err());
    }
    // Missing arg for atomicCompareExchange
    {
        let mut v = Vec::new();
        let op = push_c_u32(&mut v, DXOP_ATOMIC_CMP_XCHG);
        let res = push_inst_val(&mut v, 1);
        assert!(lower_one(
            Vec::new(),
            v,
            vec![
                mk_call(Some(res), 1, "dx.op.atomicCompareExchange.i32", vec![op]),
                IrInstruction::Ret { val: None }
            ]
        )
        .is_err());
    }
    // Missing arg for waveActiveAllEqual
    {
        let mut v = Vec::new();
        let op = push_c_u32(&mut v, DXOP_WAVE_ACTIVE_ALL_EQUAL);
        let res = push_inst_val(&mut v, 2);
        assert!(lower_one(
            Vec::new(),
            v,
            vec![
                mk_call(Some(res), 2, "dx.op.waveActiveAllEqual.i32", vec![op]),
                IrInstruction::Ret { val: None }
            ]
        )
        .is_err());
    }
    // Unresolved RayQuery handle
    {
        let mut v = Vec::new();
        let op = push_c_u32(&mut v, DXOP_RAY_QUERY_PROCEED);
        let bogus = push_c_u32(&mut v, 99);
        let res = push_inst_val(&mut v, 2);
        assert!(lower_one(
            Vec::new(),
            v,
            vec![
                mk_call(Some(res), 2, "dx.op.rayQuery_Proceed", vec![op, bogus]),
                IrInstruction::Ret { val: None }
            ]
        )
        .is_err());
    }
    // Out-of-range matrix row=3 on rayQuery_CommittedObjectToWorld3x4
    {
        let mut v = Vec::new();
        let c0 = push_c_u32(&mut v, 0);
        let c3 = push_c_u32(&mut v, 3);
        let op_a = push_c_u32(&mut v, DXOP_ALLOCATE_RAY_QUERY);
        let op_m = push_c_u32(&mut v, DXOP_RAY_QUERY_COMMITTED_OBJECT_TO_WORLD_3X4);
        let rq = push_inst_val(&mut v, 1);
        let res = push_inst_val(&mut v, 3);
        assert!(lower_one(
            Vec::new(),
            v,
            vec![
                mk_call(Some(rq), 1, "dx.op.allocateRayQuery", vec![op_a, c0]),
                mk_call(
                    Some(res),
                    3,
                    "dx.op.rayQuery_CommittedObjectToWorld3x4",
                    vec![op_m, rq, c3, c0]
                ),
                IrInstruction::Ret { val: None }
            ]
        )
        .is_err());
    }
    // Out-of-range barycentric component=2 on rayQuery_CommittedTriangleBarycentrics
    {
        let mut v = Vec::new();
        let c0 = push_c_u32(&mut v, 0);
        let c2 = push_c_u32(&mut v, 2);
        let op_a = push_c_u32(&mut v, DXOP_ALLOCATE_RAY_QUERY);
        let op_b = push_c_u32(&mut v, DXOP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS);
        let rq = push_inst_val(&mut v, 1);
        let res = push_inst_val(&mut v, 3);
        assert!(lower_one(
            Vec::new(),
            v,
            vec![
                mk_call(Some(rq), 1, "dx.op.allocateRayQuery", vec![op_a, c0]),
                mk_call(
                    Some(res),
                    3,
                    "dx.op.rayQuery_CommittedTriangleBarycentrics",
                    vec![op_b, rq, c2]
                ),
                IrInstruction::Ret { val: None }
            ]
        )
        .is_err());
    }
    // Missing args for rayQuery_TraceRayInline
    {
        let mut v = Vec::new();
        let op = push_c_u32(&mut v, DXOP_RAY_QUERY_TRACE_RAY_INLINE);
        assert!(lower_one(
            Vec::new(),
            v,
            vec![
                mk_call(None, 0, "dx.op.rayQuery_TraceRayInline", vec![op]),
                IrInstruction::Ret { val: None }
            ]
        )
        .is_err());
    }
}

#[test]
fn entry293_dxil_hull_skips_output_shadows_and_never_emits_whole_array_opstore() {
    let types = vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(32), // 1
        LlvmType::Integer(8),  // 2
        LlvmType::Float,       // 3
        LlvmType::Function {
            is_vararg: false,
            ret: 0,
            params: Vec::new(),
        }, // 4
    ];
    let mut values = Vec::new();
    let op_store = push_c_u32(&mut values, DXOP_STORE_OUTPUT);
    let op_ocp = push_c_u32(&mut values, DXOP_OUTPUT_CONTROL_POINT_ID);
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let c_one_f = values.len();
    values.push(LlvmValue {
        ty: 3,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 3,
            val: LlvmConstant::FloatBits(1.0f32.to_bits()),
        },
    });
    let ocp_id = push_inst_val(&mut values, 1);
    let module = ParsedDxilModule {
        stage: ShaderStage::Hull,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        gs_state: None,
        hs_state: Some(DxilHsState {
            input_cp_count: 4,
            output_cp_count: 4,
            domain: 3, // quad
            partitioning: 1,
            output_primitive: 3,
            max_tess_factor: 64.0,
            patch_const_fn_val_id: None,
        }),
        ds_state: None,
        ms_state: None,
        as_state: None,
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        inputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_POSITION".into(),
            semantic_index: 0,
            sys_val_kind: 1,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        outputs: vec![
            DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_POSITION".into(),
                semantic_index: 0,
                sys_val_kind: 1,
                comp_type: 3,
                rows: 1,
                cols: 4,
                start_row: 0,
                start_col: 0,
                interp_mode: 0,
                stream: 0,
            },
            DxilSigElem {
                sig_id: 1,
                semantic_name: "TEXCOORD".into(),
                semantic_index: 0,
                sys_val_kind: 0,
                comp_type: 3,
                rows: 1,
                cols: 4,
                start_row: 1,
                start_col: 0,
                interp_mode: 0,
                stream: 0,
            },
        ],
        prim_outputs: Vec::new(),
        resources: Vec::new(),
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "hs_main".into(),
            fn_ty: 4,
            values,
            blocks: vec![vec![
                mk_call(
                    Some(ocp_id),
                    1,
                    "dx.op.outputControlPointID.i32",
                    vec![op_ocp],
                ),
                mk_call(
                    None,
                    0,
                    "dx.op.storeOutput.f32",
                    vec![op_store, c0, c0, c0, c_one_f],
                ),
                mk_call(
                    None,
                    0,
                    "dx.op.storeOutput.f32",
                    vec![op_store, c1, c0, c0, c_one_f],
                ),
                IrInstruction::Ret { val: None },
            ]],
        }),
        patch_constant_function: None,
    };
    let mut ctx = DxilSpirvCtx::new(&module);
    let func = module.entry_function.as_ref().unwrap();
    ctx.lower_function(func).expect("lower hs_6_0");
    assert!(
        ctx.out_shadows.is_empty(),
        "Hull stage must never allocate non-arrayed output shadows"
    );
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("hs_6_0 SPIR-V must pass strict validate_spirv");
    let insts = decode_spv_insts(&words);
    // Collect array type IDs and Output variable IDs; assert no OpStore targets an arrayed Output var.
    let mut arr_types = BTreeSet::new();
    let mut ptr_to_pointee = BTreeMap::new();
    let mut var_to_ty = BTreeMap::new();
    for &(op, ref a) in &insts {
        if op == OP_TYPE_ARRAY && !a.is_empty() {
            arr_types.insert(a[0]);
        } else if op == OP_TYPE_POINTER && a.len() >= 3 {
            ptr_to_pointee.insert(a[0], a[2]);
        } else if op == OP_VARIABLE && a.len() >= 3 && a[2] == SC_OUTPUT {
            var_to_ty.insert(a[1], a[0]);
        }
    }
    for &(op, ref a) in &insts {
        if op == OP_STORE && !a.is_empty() {
            if let Some(pt) = var_to_ty.get(&a[0]).and_then(|p| ptr_to_pointee.get(p)) {
                assert!(
                    !arr_types.contains(pt),
                    "invalid whole-array OpStore emitted to Hull Output var %{}",
                    a[0]
                );
            }
        }
    }
}

#[test]
fn entry293_dxil_gs_multistream_instanced_and_primitive_id_validate() {
    let types = vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(32), // 1
        LlvmType::Integer(8),  // 2
        LlvmType::Float,       // 3
        LlvmType::Function {
            is_vararg: false,
            ret: 0,
            params: Vec::new(),
        }, // 4
    ];
    let mut values = Vec::new();
    let op_gs_inst = push_c_u32(&mut values, DXOP_GS_INSTANCE_ID);
    let op_prim_id = push_c_u32(&mut values, DXOP_PRIMITIVE_ID);
    let op_store = push_c_u32(&mut values, DXOP_STORE_OUTPUT);
    let op_emit = push_c_u32(&mut values, DXOP_EMIT_STREAM);
    let op_cut = push_c_u32(&mut values, DXOP_CUT_STREAM);
    let op_emit_cut = push_c_u32(&mut values, DXOP_EMIT_THEN_CUT_STREAM);
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let gsi = push_inst_val(&mut values, 1);
    let pid = push_inst_val(&mut values, 1);
    let sum = push_inst_val(&mut values, 1);
    let fsum = push_inst_val(&mut values, 3);
    let module = ParsedDxilModule {
        stage: ShaderStage::Geometry,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        gs_state: Some(DxilGsState {
            input_primitive: 1, // point
            max_vertex_count: 4,
            active_stream_mask: 0x3, // streams 0 and 1
            output_topology: 1,      // points (required for multi-stream GS)
            instance_count: 2,
        }),
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        inputs: Vec::new(),
        outputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_POSITION".into(),
            semantic_index: 0,
            sys_val_kind: 1,
            comp_type: 3,
            rows: 1,
            cols: 4,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        prim_outputs: Vec::new(),
        resources: Vec::new(),
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "gs_main".into(),
            fn_ty: 4,
            values,
            blocks: vec![vec![
                mk_call(Some(gsi), 1, "dx.op.gsInstanceID.i32", vec![op_gs_inst]),
                mk_call(Some(pid), 1, "dx.op.primitiveID.i32", vec![op_prim_id]),
                IrInstruction::BinOp {
                    res_id: sum,
                    ty: 1,
                    op: 0,
                    lhs: gsi,
                    rhs: pid,
                },
                IrInstruction::Cast {
                    res_id: fsum,
                    val: sum,
                    dst_ty: 3,
                    op: 4, // UIToFP
                },
                mk_call(
                    None,
                    0,
                    "dx.op.storeOutput.f32",
                    vec![op_store, c0, c0, c0, fsum],
                ),
                mk_call(None, 0, "dx.op.emitStream", vec![op_emit, c0]),
                mk_call(None, 0, "dx.op.cutStream", vec![op_cut, c0]),
                mk_call(None, 0, "dx.op.emitThenCutStream", vec![op_emit_cut, c1]),
                IrInstruction::Ret { val: None },
            ]],
        }),
        patch_constant_function: None,
    };
    let mut ctx = DxilSpirvCtx::new(&module);
    let func = module.entry_function.as_ref().unwrap();
    ctx.lower_function(func).expect("lower multi-stream gs_6_0");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("multi-stream gs_6_0 SPIR-V must validate");
    let insts = decode_spv_insts(&words);
    assert!(insts
        .iter()
        .any(|&(op, ref a)| op == OP_CAPABILITY && a.first() == Some(&CAP_GEOMETRY_STREAMS)));
    assert!(insts.iter().any(|&(op, ref a)| op == OP_EXECUTION_MODE
        && a.get(1) == Some(&EXEC_MODE_INVOCATIONS)
        && a.get(2) == Some(&2)));
    assert!(insts.iter().any(|&(op, ref a)| op == OP_DECORATE
        && a.get(1) == Some(&DEC_BUILTIN)
        && a.get(2) == Some(&BUILTIN_INVOCATION_ID)));
    assert!(insts.iter().any(|&(op, ref a)| op == OP_DECORATE
        && a.get(1) == Some(&DEC_BUILTIN)
        && a.get(2) == Some(&BUILTIN_PRIMITIVE_ID)));
    assert_eq!(
        insts
            .iter()
            .filter(|&&(op, _)| op == OP_EMIT_STREAM_VERTEX)
            .count(),
        2
    );
    assert_eq!(
        insts
            .iter()
            .filter(|&&(op, _)| op == OP_END_STREAM_PRIMITIVE)
            .count(),
        2
    );
    assert!(!insts.iter().any(|&(op, _)| op == OP_EMIT_VERTEX));
    assert!(!insts.iter().any(|&(op, _)| op == OP_END_PRIMITIVE));
}

#[test]
fn entry293_dxil_compute_groupshared_atomic_rmw_cmpxchg_and_barriers_validate() {
    let types = vec![
        LlvmType::Void,                       // 0
        LlvmType::Integer(32),                // 1
        LlvmType::Integer(1),                 // 2
        LlvmType::Array { len: 16, elem: 1 }, // 3: [16 x i32]
        LlvmType::Pointer {
            pointee: 3,
            addr_space: 3,
        }, // 4: [16 x i32] addrspace(3)*
        LlvmType::Pointer {
            pointee: 1,
            addr_space: 3,
        }, // 5: i32 addrspace(3)*
        LlvmType::Struct {
            name: None,
            is_packed: false,
            fields: vec![1, 2],
        }, // 6: { i32, i1 }
        LlvmType::Function {
            is_vararg: false,
            ret: 0,
            params: Vec::new(),
        }, // 7
    ];
    let mut values = Vec::new();
    let g_arr = values.len();
    values.push(LlvmValue {
        ty: 4,
        name: Some("g_shared".into()),
        kind: LlvmValueKind::GlobalVar { ty: 4, init: None },
    });
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let c7 = push_c_u32(&mut values, 7);
    let op_barrier = push_c_u32(&mut values, DXOP_BARRIER);
    let m_tgsm_sync = push_c_u32(&mut values, 0x9); // TGSMFence | SyncThreadGroup
    let m_uav_global_sync = push_c_u32(&mut values, 0x3); // UAVFenceGlobal | SyncThreadGroup
    let m_all_mem = push_c_u32(&mut values, 0xA); // UAVFenceGlobal | TGSMFence
    let elem_ptr = push_inst_val(&mut values, 5);
    let rmw_old = push_inst_val(&mut values, 1);
    let cas_res = push_inst_val(&mut values, 6);
    let cas_old = push_inst_val(&mut values, 1);
    let cas_ok = push_inst_val(&mut values, 2);
    let module = ParsedDxilModule {
        stage: ShaderStage::Compute,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [64, 1, 1],
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        prim_outputs: Vec::new(),
        resources: Vec::new(),
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "cs_main".into(),
            fn_ty: 7,
            values,
            blocks: vec![vec![
                IrInstruction::Gep {
                    res_id: elem_ptr,
                    ptr_ty: 4,
                    base: g_arr,
                    indices: vec![c0, c1],
                },
                IrInstruction::AtomicRmw {
                    res_id: rmw_old,
                    ty: 1,
                    op: 1, // add
                    ptr: elem_ptr,
                    val: c1,
                },
                IrInstruction::AtomicCmpXchg {
                    res_id: cas_res,
                    elem_ty: 1,
                    ptr: elem_ptr,
                    cmp: rmw_old,
                    val: c7,
                },
                IrInstruction::ExtractVal {
                    res_id: cas_old,
                    ty: 1,
                    agg: cas_res,
                    indices: vec![0],
                },
                IrInstruction::ExtractVal {
                    res_id: cas_ok,
                    ty: 2,
                    agg: cas_res,
                    indices: vec![1],
                },
                mk_call(None, 0, "dx.op.barrier", vec![op_barrier, m_tgsm_sync]),
                mk_call(
                    None,
                    0,
                    "dx.op.barrier",
                    vec![op_barrier, m_uav_global_sync],
                ),
                mk_call(None, 0, "dx.op.barrier", vec![op_barrier, m_all_mem]),
                IrInstruction::Ret { val: None },
            ]],
        }),
        patch_constant_function: None,
    };
    let mut ctx = DxilSpirvCtx::new(&module);
    let func = module.entry_function.as_ref().unwrap();
    ctx.lower_function(func)
        .expect("lower compute groupshared atomics + barriers");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("compute groupshared SPIR-V must validate");
    let insts = decode_spv_insts(&words);
    assert!(insts
        .iter()
        .any(|&(op, ref a)| op == OP_VARIABLE && a.get(2) == Some(&SC_WORKGROUP)));
    let const_u32_map: BTreeMap<u32, u32> = insts
        .iter()
        .filter(|&&(op, ref a)| op == OP_CONSTANT && a.len() >= 3)
        .map(|(_, a)| (a[1], a[2]))
        .collect();
    let rmw = insts
        .iter()
        .find(|&&(op, _)| op == OP_ATOMIC_I_ADD)
        .expect("expected OpAtomicIAdd on Workgroup pointer");
    assert_eq!(const_u32_map.get(&rmw.1[3]), Some(&SCOPE_WORKGROUP));
    let cas = insts
        .iter()
        .find(|&&(op, _)| op == OP_ATOMIC_COMPARE_EXCHANGE)
        .expect("expected OpAtomicCompareExchange on Workgroup pointer");
    assert_eq!(const_u32_map.get(&cas.1[3]), Some(&SCOPE_WORKGROUP));
    let ctrl_barriers: Vec<(Option<u32>, Option<u32>, Option<u32>)> = insts
        .iter()
        .filter(|&&(op, _)| op == OP_CONTROL_BARRIER)
        .map(|(_, a)| {
            (
                const_u32_map.get(&a[0]).copied(),
                const_u32_map.get(&a[1]).copied(),
                const_u32_map.get(&a[2]).copied(),
            )
        })
        .collect();
    assert!(ctrl_barriers.contains(&(
        Some(SCOPE_WORKGROUP),
        Some(SCOPE_WORKGROUP),
        Some(SEMANTICS_ACQUIRE_RELEASE | SEMANTICS_WORKGROUP_MEMORY),
    )));
    assert!(ctrl_barriers.contains(&(
        Some(SCOPE_WORKGROUP),
        Some(SCOPE_DEVICE),
        Some(SEMANTICS_ACQUIRE_RELEASE | SEMANTICS_UNIFORM_MEMORY | SEMANTICS_IMAGE_MEMORY),
    )));
    let mem_barriers: Vec<(Option<u32>, Option<u32>)> = insts
        .iter()
        .filter(|&&(op, _)| op == OP_MEMORY_BARRIER)
        .map(|(_, a)| {
            (
                const_u32_map.get(&a[0]).copied(),
                const_u32_map.get(&a[1]).copied(),
            )
        })
        .collect();
    assert!(mem_barriers.contains(&(
        Some(SCOPE_DEVICE),
        Some(
            SEMANTICS_ACQUIRE_RELEASE
                | SEMANTICS_UNIFORM_MEMORY
                | SEMANTICS_WORKGROUP_MEMORY
                | SEMANTICS_IMAGE_MEMORY
        ),
    )));
}

#[test]
fn entry296_dxil_dual_source_blending_emits_location0_index0_and_index1() {
    let ps_bytes = build_m8_dxil_pixel_dxbc();
    let parsed = crate::dxbc::parse_dxbc_container(&ps_bytes).expect("parse m8 dxil ps");
    let bitcode = extract_dxil_bitcode_slice(&parsed).expect("extract bitcode");
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, bitcode);
    let isgn = parsed
        .chunks
        .iter()
        .find(|c| &c.fourcc == b"ISGN")
        .map(|c| c.payload.clone())
        .unwrap_or_default();
    let osgn = crate::dxbc::encode_dxbc_signature_chunk(&[
        ("SV_Target", 0, 0, 3, 0, 0x0F),
        ("SV_Target", 1, 0, 3, 1, 0x0F),
    ]);
    let dxbc = crate::dxbc::build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"DXIL", &dxil_chunk),
    ]);
    let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse dual-src dxil ps");

    let std_out =
        lower_dxil_container_to_spirv(&container, "dxil_ps_std", WaveTarget::Wave32, None)
            .expect("lower standard dxil ps");
    let std_insts = decode_spv_insts(&std_out.spirv.words);
    assert!(std_insts
        .iter()
        .all(|&(op, ref a)| !(op == OP_DECORATE && a.get(1) == Some(&DEC_INDEX))));

    let dual_out = lower_dxil_container_to_spirv_with_options(
        &container,
        "dxil_ps_dual",
        WaveTarget::Wave32,
        DxilLowerOptions {
            dual_source_blending: true,
        },
        None,
    )
    .expect("lower dual-source dxil ps");
    validate_spirv(&dual_out.spirv.words).expect("dual-source dxil ps SPIR-V must validate");
    let dual_insts = decode_spv_insts(&dual_out.spirv.words);
    let mut loc_by_var = BTreeMap::new();
    let mut idx_by_var = BTreeMap::new();
    for &(op, ref a) in &dual_insts {
        if op == OP_DECORATE && a.len() == 3 {
            if a[1] == DEC_LOCATION {
                loc_by_var.insert(a[0], a[2]);
            } else if a[1] == DEC_INDEX {
                idx_by_var.insert(a[0], a[2]);
            }
        }
    }
    assert_eq!(
        idx_by_var.len(),
        2,
        "expected 2 dual-source outputs with Index"
    );
    let mut seen_indices = BTreeSet::new();
    for (&var, &idx) in &idx_by_var {
        assert_eq!(loc_by_var.get(&var).copied(), Some(0));
        seen_indices.insert(idx);
    }
    assert_eq!(seen_indices, BTreeSet::from([0, 1]));
}

#[test]
fn entry296_dxil_sm62_native_f16_and_i16_types_casts_and_math() {
    let mut w = BitcodeWriter::new();
    let mod_pos = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Type table:
    // 0: void
    // 1: f32
    // 2: half (f16)
    // 3: i32
    // 4: i16
    // 5: fn void ()
    let t_pos = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[6]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 2: f16
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 3: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]); // 4: i16
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: void()
    w.end_subblock(4, t_pos);

    // Function decl 0: @main : void()
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]);

    // Module constants:
    // val 0: f32 2.0
    // val 1: f16 1.0 (0x3C00)
    // val 2: i32 42
    // val 3: i16 5
    // val 4: i16 2
    let c_pos = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.0f32.to_bits())]); // 1 (after func 0)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_FLOAT, &[0x3C00]); // 2: 1.0h
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[84]); // 3: signed 42 (sign-rotated vbr: 42 << 1 = 84)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[10]); // 4: signed 5
    w.write_unabbrev(4, CST_CODE_INTEGER, &[4]); // 5: signed 2
    w.end_subblock(4, c_pos);

    let vt_pos = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    let mut vst = vec![0u64];
    vst.extend(b"main".iter().map(|&b| u64::from(b)));
    w.write_unabbrev(4, VST_CODE_ENTRY, &vst);
    w.end_subblock(4, vt_pos);

    // Function body (absolute IDs: func 0, consts 1..=5, insts start at 6):
    // 6: fptrunc f32(1) -> f16 (cast op 7)
    // 7: fadd f16(6), f16(2) (binop 0)
    // 8: fmul f16(7), f16(2) (binop 2)
    // 9: fpext f16(8) -> f32 (cast op 8)
    // 10: trunc i32(3) -> i16 (cast op 0)
    // 11: add i16(10), i16(4) (binop 0)
    // 12: udiv i16(11), i16(5) (binop 3)
    // 13: sext i16(12) -> i32 (cast op 2)
    // 14: zext i16(12) -> i32 (cast op 1)
    // 15: bitcast f16(8) -> i16 (cast op 11)
    let f_pos = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let rel = |cur: u64, id: u64| cur - id;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(6, 1), 2, 7]); // 6: fptrunc f32 -> f16
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(7, 6), rel(7, 2), 0]); // 7: fadd f16
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(8, 7), rel(8, 2), 2]); // 8: fmul f16
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(9, 8), 1, 8]); // 9: fpext f16 -> f32
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(10, 3), 4, 0]); // 10: trunc i32 -> i16
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(11, 10), rel(11, 4), 0]); // 11: add i16
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(12, 11), rel(12, 5), 3]); // 12: udiv i16
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(13, 12), 3, 2]); // 13: sext i16 -> i32
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(14, 12), 3, 1]); // 14: zext i16 -> i32
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(15, 8), 4, 11]); // 15: bitcast f16 -> i16
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, f_pos);

    // Metadata for SM 6.2 compute entry point
    let md_pos = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
    w.write_unabbrev(4, METADATA_VALUE, &[3, 6]); // 1 (dummy)
    w.write_unabbrev(4, METADATA_NODE, &[1]); // 2
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // 3
    w.write_unabbrev(4, METADATA_VALUE, &[5, 0]); // 4: @main
    w.write_unabbrev(4, METADATA_VALUE, &[3, 3]); // 5: i32 42
    write_str_rec(&mut w, 4, METADATA_STRING, "dx.valver"); // 6
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 3]); // 7: entry
    w.write_unabbrev(
        4,
        METADATA_NAME,
        &b"dx.entryPoints"
            .iter()
            .map(|&b| u64::from(b))
            .collect::<Vec<_>>(),
    );
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[7]);
    w.end_subblock(4, md_pos);

    w.end_subblock(2, mod_pos);
    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 2, &bitcode);
    let dxbc = crate::dxbc::build_dxbc_container(&[(b"DXIL", &dxil_chunk)]);
    let container = crate::dxbc::parse_dxbc_container(&dxbc).expect("parse SM 6.2 DXIL container");
    let module = parse_dxil_module(
        extract_dxil_bitcode_slice(&container).unwrap(),
        Some((ShaderStage::Compute, 6, 2)),
        &[],
        &[],
    )
    .expect("parse SM 6.2 module");
    let entry = module.entry_function.as_ref().expect("entry fn");
    let mut ctx = DxilSpirvCtx::new_with_options(
        &module,
        false,
        &BTreeMap::new(),
        DxilLowerOptions::default(),
    );
    ctx.lower_function(entry).expect("lower SM 6.2 f16/i16");
    let raw_words = ctx.spv.finish();
    validate_spirv(&raw_words).expect("raw SM 6.2 f16/i16 SPIR-V must validate");

    let insts = decode_spv_insts(&raw_words);
    assert!(insts
        .iter()
        .any(|&(op, ref a)| op == OP_CAPABILITY && a.as_slice() == [CAP_FLOAT16]));
    assert!(insts
        .iter()
        .any(|&(op, ref a)| op == OP_CAPABILITY && a.as_slice() == [CAP_INT16]));
    let f16_ty = insts
        .iter()
        .find_map(|&(op, ref a)| (op == OP_TYPE_FLOAT && a.get(1) == Some(&16)).then_some(a[0]))
        .expect("OpTypeFloat 16 emitted");
    assert!(insts
        .iter()
        .any(|&(op, ref a)| op == OP_TYPE_INT && a.get(1) == Some(&16)));
    assert!(insts
        .iter()
        .any(|&(op, ref a)| op == OP_CONSTANT && a.len() == 3 && a[0] == f16_ty && a[2] == 0x3C00));
    assert!(insts.iter().any(|&(op, _)| op == OP_F_CONVERT));
    assert!(insts.iter().any(|&(op, _)| op == OP_S_CONVERT));
    assert!(insts.iter().any(|&(op, _)| op == OP_U_CONVERT));
    assert!(insts.iter().any(|&(op, _)| op == OP_BITCAST));

    let opt_words = crate::spv_opt::optimize_spirv(raw_words).expect("optimize SM 6.2 SPIR-V");
    validate_spirv(&opt_words).expect("optimized SM 6.2 f16/i16 SPIR-V must validate");
}

#[test]
fn entry300_dxil_quad_wave_match_and_multi_prefix_f16_sum_product() {
    let mut values = Vec::new();
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let c2 = push_c_u32(&mut values, 2);
    let c4 = push_c_u32(&mut values, 4);
    let c_mask = push_c_u32(&mut values, 0xFFFF_FFFF);
    let cf_val = push_c_f32(&mut values, 2.5);
    let cb_true = push_c_i1(&mut values, true);
    let cb_false = push_c_i1(&mut values, false);

    // Extra type index 10 = half (f16)
    let ty_f16 = 10usize;
    let c_h1 = values.len();
    values.push(LlvmValue {
        ty: ty_f16,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: ty_f16,
            val: LlvmConstant::HalfBits(0x3C00), // 1.0h
        },
    });

    let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
    let op_tid = push_c_u32(&mut values, DXOP_THREAD_ID);
    let op_all_eq = push_c_u32(&mut values, DXOP_WAVE_ACTIVE_ALL_EQUAL);
    let op_match = push_c_u32(&mut values, DXOP_WAVE_MATCH);
    let op_mp_op = push_c_u32(&mut values, DXOP_WAVE_MULTI_PREFIX_OP);
    let op_mp_cnt = push_c_u32(&mut values, DXOP_WAVE_MULTI_PREFIX_BIT_COUNT);
    let op_quad_at = push_c_u32(&mut values, DXOP_QUAD_READ_LANE_AT);
    let op_quad_op = push_c_u32(&mut values, DXOP_QUAD_OP);
    let op_buf_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

    let h_uav = push_inst_val(&mut values, 4);
    let tid = push_inst_val(&mut values, 1);
    let eq_f = push_inst_val(&mut values, 2);
    let m_u32 = push_inst_val(&mut values, 8);
    let m_f16 = push_inst_val(&mut values, 8);
    let m_u32_x = push_inst_val(&mut values, 1);
    let mp_sum_f32 = push_inst_val(&mut values, 3);
    let mp_prod_f32 = push_inst_val(&mut values, 3);
    let mp_sum_f16 = push_inst_val(&mut values, ty_f16);
    let mp_prod_f16 = push_inst_val(&mut values, ty_f16);
    let mp_sum_u32 = push_inst_val(&mut values, 1);
    let mp_cnt = push_inst_val(&mut values, 1);
    let q_bcast = push_inst_val(&mut values, 1);
    let q_x = push_inst_val(&mut values, 1);
    let q_y = push_inst_val(&mut values, 1);
    let q_d = push_inst_val(&mut values, 1);

    let resources = vec![DxilResDesc {
        range_id: 0,
        class: DxilResClass::Uav,
        space: 0,
        reg: 0,
        range_size: 1,
        shape: 11,
        elem_type: 5,
        stride_bytes: 0,
        global_val_id: None,
    }];

    let blk = vec![
        mk_call(
            Some(h_uav),
            4,
            "dx.op.createHandle",
            vec![op_create, c1, c0, c0, cb_false],
        ),
        mk_call(Some(tid), 1, "dx.op.threadId.i32", vec![op_tid, c0]),
        mk_call(
            Some(eq_f),
            2,
            "dx.op.waveActiveAllEqual.f32",
            vec![op_all_eq, cf_val],
        ),
        mk_call(Some(m_u32), 8, "dx.op.waveMatch.i32", vec![op_match, tid]),
        mk_call(Some(m_f16), 8, "dx.op.waveMatch.f16", vec![op_match, c_h1]),
        IrInstruction::ExtractVal {
            res_id: m_u32_x,
            ty: 1,
            agg: m_u32,
            indices: vec![0],
        },
        mk_call(
            Some(mp_sum_f32),
            3,
            "dx.op.waveMultiPrefixOp.f32",
            vec![op_mp_op, cf_val, c_mask, c0, c0, c0, c0],
        ),
        mk_call(
            Some(mp_prod_f32),
            3,
            "dx.op.waveMultiPrefixOp.f32",
            vec![op_mp_op, cf_val, c_mask, c0, c0, c0, c4],
        ),
        mk_call(
            Some(mp_sum_f16),
            ty_f16,
            "dx.op.waveMultiPrefixOp.f16",
            vec![op_mp_op, c_h1, c_mask, c0, c0, c0, c0],
        ),
        mk_call(
            Some(mp_prod_f16),
            ty_f16,
            "dx.op.waveMultiPrefixOp.f16",
            vec![op_mp_op, c_h1, c_mask, c0, c0, c0, c4],
        ),
        mk_call(
            Some(mp_sum_u32),
            1,
            "dx.op.waveMultiPrefixOp.i32",
            vec![op_mp_op, tid, c_mask, c0, c0, c0, c0],
        ),
        mk_call(
            Some(mp_cnt),
            1,
            "dx.op.waveMultiPrefixBitCount",
            vec![op_mp_cnt, cb_true, c_mask, c0, c0, c0],
        ),
        mk_call(
            Some(q_bcast),
            1,
            "dx.op.quadReadLaneAt.i32",
            vec![op_quad_at, tid, c2],
        ),
        mk_call(Some(q_x), 1, "dx.op.quadOp.i32", vec![op_quad_op, tid, c0]),
        mk_call(Some(q_y), 1, "dx.op.quadOp.i32", vec![op_quad_op, tid, c1]),
        mk_call(Some(q_d), 1, "dx.op.quadOp.i32", vec![op_quad_op, tid, c2]),
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.i32",
            vec![
                op_buf_store,
                h_uav,
                c0,
                c0,
                m_u32_x,
                mp_sum_u32,
                mp_cnt,
                q_bcast,
                push_c_u32(&mut values, 0xF),
                c4,
            ],
        ),
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.i32",
            vec![
                op_buf_store,
                h_uav,
                c4,
                c0,
                q_x,
                q_y,
                q_d,
                mp_sum_f32,
                push_c_u32(&mut values, 0xF),
                c4,
            ],
        ),
        IrInstruction::Ret { val: None },
    ];

    let mut module = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
    module.types.push(LlvmType::Half); // index 10
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower SM 6.5/6.6 quad + waveMatch + waveMultiPrefix(f16/f32/u32)");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for SM 6.5/6.6 wave/quad shader");

    let insts = decode_spv_insts(&words);
    let caps = spv_caps(&insts);
    assert!(caps.contains(&CAP_GROUP_NON_UNIFORM));
    assert!(caps.contains(&CAP_GROUP_NON_UNIFORM_VOTE));
    assert!(caps.contains(&CAP_GROUP_NON_UNIFORM_BALLOT));
    assert!(caps.contains(&CAP_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(caps.contains(&CAP_GROUP_NON_UNIFORM_QUAD));
    assert!(caps.contains(&CAP_FLOAT16));

    assert!(insts
        .iter()
        .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_ALL_EQUAL));
    assert!(insts
        .iter()
        .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST_FIRST));
    assert!(insts
        .iter()
        .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_QUAD_BROADCAST));
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_QUAD_SWAP)
            .count(),
        3
    );
    // f16 WaveMultiPrefixSum/Product must promote via OpFConvert and run float add/mul.
    assert!(insts.iter().filter(|(op, _)| *op == OP_F_CONVERT).count() >= 4);
    assert!(insts.iter().filter(|(op, _)| *op == OP_F_ADD).count() >= 2);
    assert!(insts.iter().filter(|(op, _)| *op == OP_F_MUL).count() >= 2);
}

#[test]
fn entry300_dxil_gather_cmp_and_sample_cmp_lz_const_offsets() {
    let mut values = Vec::new();
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let c2 = push_c_u32(&mut values, 2);
    let c_neg1 = push_c_u32(&mut values, (-1i32) as u32);
    let c3 = push_c_u32(&mut values, 3);
    let c_neg4 = push_c_u32(&mut values, (-4i32) as u32);
    let c4 = push_c_u32(&mut values, 4);
    let cf_half = push_c_f32(&mut values, 0.5);
    let cf_ref = push_c_f32(&mut values, 0.75);
    let undef_f = push_undef(&mut values, 3);
    let undef_i = push_undef(&mut values, 1);
    let cb_false = push_c_i1(&mut values, false);

    let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
    let op_gather_cmp = push_c_u32(&mut values, DXOP_TEXTURE_GATHER_CMP);
    let op_sample_cmp_lz = push_c_u32(&mut values, DXOP_SAMPLE_CMP_LZ);
    let op_buf_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

    let h_tex2d = push_inst_val(&mut values, 4);
    let h_tex2d_arr = push_inst_val(&mut values, 4);
    let h_smp = push_inst_val(&mut values, 4);
    let h_uav = push_inst_val(&mut values, 4);
    let gc_2d = push_inst_val(&mut values, 5);
    let gc_arr = push_inst_val(&mut values, 5);
    let sc_2d = push_inst_val(&mut values, 5);
    let sc_arr = push_inst_val(&mut values, 5);
    let g0 = push_inst_val(&mut values, 3);
    let s0 = push_inst_val(&mut values, 3);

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
            range_id: 1,
            class: DxilResClass::Srv,
            space: 0,
            reg: 1,
            range_size: 1,
            shape: 7, // Texture2DArray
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
            Some(h_tex2d_arr),
            4,
            "dx.op.createHandle",
            vec![op_create, c0, c1, c1, cb_false],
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
        // Texture2D.GatherCmp with signed ConstOffset (-1, 2)
        mk_call(
            Some(gc_2d),
            5,
            "dx.op.textureGatherCmp.f32",
            vec![
                op_gather_cmp,
                h_tex2d,
                h_smp,
                cf_half,
                cf_half,
                undef_f,
                undef_f,
                c_neg1,
                c2,
                c0,
                cf_ref,
            ],
        ),
        // Texture2DArray.GatherCmp with signed ConstOffset (3, -4)
        mk_call(
            Some(gc_arr),
            5,
            "dx.op.textureGatherCmp.f32",
            vec![
                op_gather_cmp,
                h_tex2d_arr,
                h_smp,
                cf_half,
                cf_half,
                cf_half,
                undef_f,
                c3,
                c_neg4,
                c0,
                cf_ref,
            ],
        ),
        // Texture2D.SampleCmpLevelZero with signed ConstOffset (-1, 2)
        mk_call(
            Some(sc_2d),
            5,
            "dx.op.sampleCmpLevelZero.f32",
            vec![
                op_sample_cmp_lz,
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
            ],
        ),
        // Texture2DArray.SampleCmpLevelZero with signed ConstOffset (3, -4)
        mk_call(
            Some(sc_arr),
            5,
            "dx.op.sampleCmpLevelZero.f32",
            vec![
                op_sample_cmp_lz,
                h_tex2d_arr,
                h_smp,
                cf_half,
                cf_half,
                cf_half,
                undef_f,
                c3,
                c_neg4,
                undef_i,
                cf_ref,
            ],
        ),
        IrInstruction::ExtractVal {
            res_id: g0,
            ty: 3,
            agg: gc_2d,
            indices: vec![0],
        },
        IrInstruction::ExtractVal {
            res_id: s0,
            ty: 3,
            agg: sc_2d,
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
                g0,
                s0,
                g0,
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
        .expect("lower GatherCmp and SampleCmpLevelZero with ConstOffset");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for GatherCmp/SampleCmpLevelZero ConstOffset");

    let insts = decode_spv_insts(&words);
    let dref_gather_const_offs: Vec<u32> = insts
        .iter()
        .filter(|(op, ops)| {
            *op == OP_IMAGE_DREF_GATHER && ops.get(5) == Some(&IMAGE_OPERAND_CONST_OFFSET)
        })
        .map(|(_, ops)| ops[6])
        .collect();
    assert_eq!(
        dref_gather_const_offs.len(),
        2,
        "expected 2 OpImageDrefGather with ConstOffset"
    );

    let dref_sample_const_offs: Vec<u32> = insts
        .iter()
        .filter(|(op, ops)| {
            *op == OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                && ops.get(5) == Some(&(IMAGE_OPERAND_LOD | IMAGE_OPERAND_CONST_OFFSET))
        })
        .map(|(_, ops)| ops[7])
        .collect();
    assert_eq!(
        dref_sample_const_offs.len(),
        2,
        "expected 2 OpImageSampleDrefExplicitLod with Lod|ConstOffset"
    );

    // Verify signed integer constant composite values (-1, 2) and (3, -4).
    let const_i32_by_id: BTreeMap<u32, i32> = insts
        .iter()
        .filter(|(op, ops)| *op == OP_CONSTANT && ops.len() == 3)
        .map(|(_, ops)| (ops[1], ops[2] as i32))
        .collect();
    let decode_off_pairs = |ids: &[u32]| -> Vec<(i32, i32)> {
        ids.iter()
            .filter_map(|&cid| {
                insts.iter().find_map(|(op, ops)| {
                    (*op == OP_CONSTANT_COMPOSITE && ops.len() == 4 && ops[1] == cid)
                        .then(|| (const_i32_by_id[&ops[2]], const_i32_by_id[&ops[3]]))
                })
            })
            .collect()
    };
    assert_eq!(
        decode_off_pairs(&dref_gather_const_offs),
        vec![(-1, 2), (3, -4)]
    );
    assert_eq!(
        decode_off_pairs(&dref_sample_const_offs),
        vec![(-1, 2), (3, -4)]
    );
}

#[test]
fn entry304_dxil_sm66_int64_atomics_buffers_bindless_and_workgroup() {
    // Part 1: Raw UAV, Structured UAV, and Bindless heap 64-bit integer atomics.
    let mut values = Vec::new();
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let c8 = push_c_u32(&mut values, 8);
    let c16 = push_c_u32(&mut values, 16);
    let cb_false = push_c_i1(&mut values, false);
    let undef_i = push_undef(&mut values, 1);

    let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
    let op_heap = push_c_u32(&mut values, DXOP_CREATE_HANDLE_FROM_HEAP);
    let op_ann = push_c_u32(&mut values, DXOP_ANNOTATE_HANDLE);
    let op_bin = push_c_u32(&mut values, DXOP_ATOMIC_BINOP);
    let op_cas = push_c_u32(&mut values, DXOP_ATOMIC_CMP_XCHG);
    let op_store = push_c_u32(&mut values, DXOP_RAW_BUFFER_STORE);

    // Add i64 type at index = types.len()
    let mut types = entry271_base_types();
    let t_i64 = types.len();
    types.push(LlvmType::Integer(64));

    let push_c_i64 = |vals: &mut Vec<LlvmValue>, v: u64| -> usize {
        let id = vals.len();
        vals.push(LlvmValue {
            ty: t_i64,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: t_i64,
                val: LlvmConstant::Int(v),
            },
        });
        id
    };

    let c64_add = push_c_i64(&mut values, 0x0000_0001_0000_0005);
    let c64_cmp = push_c_i64(&mut values, 0x0000_0002_1111_2222);
    let c64_new = push_c_i64(&mut values, 0x0000_0003_DEAD_BEEF);

    // Atomic binop opcodes: Add=0, And=1, Or=2, Xor=3, IMin=4, IMax=5, UMin=6, UMax=7, Xchg=8
    let c_op_and = push_c_u32(&mut values, 1);
    let c_op_or = push_c_u32(&mut values, 2);
    let c_op_xor = push_c_u32(&mut values, 3);
    let c_op_smin = push_c_u32(&mut values, 4);
    let c_op_smax = push_c_u32(&mut values, 5);
    let c_op_umin = push_c_u32(&mut values, 6);
    let c_op_umax = push_c_u32(&mut values, 7);
    let c_op_xchg = push_c_u32(&mut values, 8);

    let c_rp_w0 = push_c_u32(&mut values, 11 | (1 << 12)); // raw UAV
    let rp_raw_uav = values.len();
    values.push(LlvmValue {
        ty: 9,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 9,
            val: LlvmConstant::Aggregate(vec![c_rp_w0, c0]),
        },
    });

    let h_raw = push_inst_val(&mut values, 4);
    let h_struct = push_inst_val(&mut values, 4);
    let h_heap = push_inst_val(&mut values, 4);
    let h_heap_ann = push_inst_val(&mut values, 4);
    let r_add = push_inst_val(&mut values, t_i64);
    let r_and = push_inst_val(&mut values, t_i64);
    let r_or = push_inst_val(&mut values, t_i64);
    let r_xor = push_inst_val(&mut values, t_i64);
    let r_smin = push_inst_val(&mut values, t_i64);
    let r_smax = push_inst_val(&mut values, t_i64);
    let r_umin = push_inst_val(&mut values, t_i64);
    let r_umax = push_inst_val(&mut values, t_i64);
    let r_xchg = push_inst_val(&mut values, t_i64);
    let r_cas_raw = push_inst_val(&mut values, t_i64);
    let r_cas_struct = push_inst_val(&mut values, t_i64);
    let r_cas_bindless = push_inst_val(&mut values, t_i64);
    let t_low = push_inst_val(&mut values, 1);

    let resources = vec![
        DxilResDesc {
            range_id: 0,
            class: DxilResClass::Uav,
            space: 0,
            reg: 0,
            range_size: 1,
            shape: 11, // RWByteAddressBuffer
            elem_type: 5,
            stride_bytes: 0,
            global_val_id: None,
        },
        DxilResDesc {
            range_id: 1,
            class: DxilResClass::Uav,
            space: 0,
            reg: 1,
            range_size: 1,
            shape: 12, // RWStructuredBuffer
            elem_type: 5,
            stride_bytes: 16,
            global_val_id: None,
        },
    ];

    let blk = vec![
        mk_call(
            Some(h_raw),
            4,
            "dx.op.createHandle",
            vec![op_create, c1, c0, c0, cb_false],
        ),
        mk_call(
            Some(h_struct),
            4,
            "dx.op.createHandle",
            vec![op_create, c1, c1, c1, cb_false],
        ),
        mk_call(
            Some(h_heap),
            4,
            "dx.op.createHandleFromHeap",
            vec![op_heap, c0, cb_false, cb_false],
        ),
        mk_call(
            Some(h_heap_ann),
            4,
            "dx.op.annotateHandle",
            vec![op_ann, h_heap, rp_raw_uav],
        ),
        mk_call(
            Some(r_add),
            t_i64,
            "dx.op.atomicBinOp.i64",
            vec![op_bin, h_raw, c0, c8, undef_i, undef_i, c64_add],
        ),
        mk_call(
            Some(r_and),
            t_i64,
            "dx.op.atomicBinOp.i64",
            vec![op_bin, h_raw, c_op_and, c8, undef_i, undef_i, c64_add],
        ),
        mk_call(
            Some(r_or),
            t_i64,
            "dx.op.atomicBinOp.i64",
            vec![op_bin, h_raw, c_op_or, c8, undef_i, undef_i, c64_add],
        ),
        mk_call(
            Some(r_xor),
            t_i64,
            "dx.op.atomicBinOp.i64",
            vec![op_bin, h_raw, c_op_xor, c8, undef_i, undef_i, c64_add],
        ),
        mk_call(
            Some(r_smin),
            t_i64,
            "dx.op.atomicBinOp.i64",
            vec![op_bin, h_struct, c_op_smin, c1, c8, undef_i, c64_add],
        ),
        mk_call(
            Some(r_smax),
            t_i64,
            "dx.op.atomicBinOp.i64",
            vec![op_bin, h_struct, c_op_smax, c1, c8, undef_i, c64_add],
        ),
        mk_call(
            Some(r_umin),
            t_i64,
            "dx.op.atomicBinOp.i64",
            vec![
                op_bin, h_heap_ann, c_op_umin, c16, undef_i, undef_i, c64_add,
            ],
        ),
        mk_call(
            Some(r_umax),
            t_i64,
            "dx.op.atomicBinOp.i64",
            vec![
                op_bin, h_heap_ann, c_op_umax, c16, undef_i, undef_i, c64_add,
            ],
        ),
        mk_call(
            Some(r_xchg),
            t_i64,
            "dx.op.atomicBinOp.i64",
            vec![op_bin, h_raw, c_op_xchg, c8, undef_i, undef_i, c64_new],
        ),
        mk_call(
            Some(r_cas_raw),
            t_i64,
            "dx.op.atomicCompareExchange.i64",
            vec![op_cas, h_raw, c8, undef_i, undef_i, c64_cmp, c64_new],
        ),
        mk_call(
            Some(r_cas_struct),
            t_i64,
            "dx.op.atomicCompareExchange.i64",
            vec![op_cas, h_struct, c1, c8, undef_i, c64_cmp, c64_new],
        ),
        mk_call(
            Some(r_cas_bindless),
            t_i64,
            "dx.op.atomicCompareExchange.i64",
            vec![op_cas, h_heap_ann, c16, undef_i, undef_i, c64_cmp, c64_new],
        ),
        IrInstruction::Cast {
            res_id: t_low,
            dst_ty: 1,
            op: 0, // Trunc i64 -> i32
            val: r_cas_bindless,
        },
        mk_call(
            None,
            0,
            "dx.op.rawBufferStore.i32",
            vec![op_store, h_raw, c0, undef_i, t_low, c0, c0, c0, c1],
        ),
        IrInstruction::Ret { val: None },
    ];
    let mut module = mk_test_module(ShaderStage::Compute, resources, values, vec![blk]);
    module.types = types;
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower SM 6.6 Int64Atomics buffer shader");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for SM 6.6 Int64Atomics buffers");
    let insts = decode_spv_insts(&words);

    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_INT64)));
    assert!(insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_INT64_ATOMICS)));
    // Verify ArrayStride 8 exists for u64 SSBO runtime array.
    assert!(insts.iter().any(|(op, ops)| *op == OP_DECORATE
        && ops.get(1) == Some(&DEC_ARRAY_STRIDE)
        && ops.get(2) == Some(&8)));
    // Verify full 64-bit constant encoding (low & high 32-bit words preserved).
    let const_u64s: BTreeSet<(u32, u32)> = insts
        .iter()
        .filter(|(op, ops)| *op == OP_CONSTANT && ops.len() == 4)
        .map(|(_, ops)| (ops[2], ops[3]))
        .collect();
    assert!(const_u64s.contains(&(0x0000_0005, 0x0000_0001)));
    assert!(const_u64s.contains(&(0x1111_2222, 0x0000_0002)));
    assert!(const_u64s.contains(&(0xDEAD_BEEF, 0x0000_0003)));
    // Verify every atomic opcode emitted uses 64-bit int result type.
    let i64_types: BTreeSet<u32> = insts
        .iter()
        .filter(|(op, ops)| *op == OP_TYPE_INT && ops.get(1) == Some(&64))
        .map(|(_, ops)| ops[0])
        .collect();
    assert!(!i64_types.is_empty());
    for req_op in [
        OP_ATOMIC_I_ADD,
        OP_ATOMIC_AND,
        OP_ATOMIC_OR,
        OP_ATOMIC_XOR,
        OP_ATOMIC_S_MIN,
        OP_ATOMIC_S_MAX,
        OP_ATOMIC_U_MIN,
        OP_ATOMIC_U_MAX,
        OP_ATOMIC_EXCHANGE,
        OP_ATOMIC_COMPARE_EXCHANGE,
    ] {
        let matched: Vec<&Vec<u32>> = insts
            .iter()
            .filter_map(|(op, ops)| (*op == req_op).then_some(ops))
            .collect();
        assert!(!matched.is_empty(), "missing atomic opcode {req_op}");
        for ops in matched {
            assert!(
                i64_types.contains(&ops[0]),
                "atomic opcode {req_op} must have 64-bit result type"
            );
        }
    }

    // Part 2: Workgroup (groupshared) uint64_t AtomicRmw + AtomicCmpXchg.
    let mut wg_types = entry271_base_types();
    let wt_i64 = wg_types.len();
    wg_types.push(LlvmType::Integer(64));
    let wt_ptr_i64 = wg_types.len();
    wg_types.push(LlvmType::Pointer {
        pointee: wt_i64,
        addr_space: 3,
    });
    let wt_cas_pair = wg_types.len();
    wg_types.push(LlvmType::Struct {
        name: None,
        is_packed: false,
        fields: vec![wt_i64, 2],
    });
    let mut wg_vals = Vec::new();
    let wg_g = wg_vals.len();
    wg_vals.push(LlvmValue {
        ty: wt_ptr_i64,
        name: Some("g_atomic64".to_owned()),
        kind: LlvmValueKind::GlobalVar {
            ty: wt_ptr_i64,
            init: None,
        },
    });
    let wg_c_add = wg_vals.len();
    wg_vals.push(LlvmValue {
        ty: wt_i64,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: wt_i64,
            val: LlvmConstant::Int(0x0000_0007_0000_0009),
        },
    });
    let wg_rmw = push_inst_val(&mut wg_vals, wt_i64);
    let wg_cas = push_inst_val(&mut wg_vals, wt_cas_pair);
    let wg_old = push_inst_val(&mut wg_vals, wt_i64);
    let wg_ok = push_inst_val(&mut wg_vals, 2);
    let mut wg_mod = mk_test_module(
        ShaderStage::Compute,
        Vec::new(),
        wg_vals.clone(),
        vec![vec![
            IrInstruction::AtomicRmw {
                res_id: wg_rmw,
                ty: wt_i64,
                op: 1, // Add
                ptr: wg_g,
                val: wg_c_add,
            },
            IrInstruction::AtomicCmpXchg {
                res_id: wg_cas,
                elem_ty: wt_i64,
                ptr: wg_g,
                cmp: wg_rmw,
                val: wg_c_add,
            },
            IrInstruction::ExtractVal {
                res_id: wg_old,
                ty: wt_i64,
                agg: wg_cas,
                indices: vec![0],
            },
            IrInstruction::ExtractVal {
                res_id: wg_ok,
                ty: 2,
                agg: wg_cas,
                indices: vec![1],
            },
            IrInstruction::Ret { val: None },
        ]],
    );
    wg_mod.types = wg_types;
    wg_mod.module_values = wg_vals;
    let wg_func = wg_mod.entry_function.take().unwrap();
    let mut wg_ctx = DxilSpirvCtx::new(&wg_mod);
    wg_ctx
        .lower_function(&wg_func)
        .expect("lower workgroup 64-bit atomics");
    let wg_words = wg_ctx.spv.finish();
    validate_spirv(&wg_words).expect("valid SPIR-V for workgroup 64-bit atomics");
    let wg_insts = decode_spv_insts(&wg_words);
    assert!(wg_insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_INT64_ATOMICS)));
    let wg_i64_types: BTreeSet<u32> = wg_insts
        .iter()
        .filter(|(op, ops)| *op == OP_TYPE_INT && ops.get(1) == Some(&64))
        .map(|(_, ops)| ops[0])
        .collect();
    assert!(wg_insts
        .iter()
        .any(|(op, ops)| *op == OP_ATOMIC_I_ADD && wg_i64_types.contains(&ops[0])));
    assert!(wg_insts
        .iter()
        .any(|(op, ops)| *op == OP_ATOMIC_COMPARE_EXCHANGE && wg_i64_types.contains(&ops[0])));
}

#[test]
fn entry304_dxil_sm66_minlod_sample_bias_grad_cmp_and_explicit_lod_fallback() {
    let build_minlod_module = |stage: ShaderStage, with_clamp: bool| -> Vec<u32> {
        let mut values = Vec::new();
        let c0 = push_c_u32(&mut values, 0);
        let c1 = push_c_u32(&mut values, 1);
        let c2 = push_c_u32(&mut values, 2);
        let c_neg1 = push_c_u32(&mut values, (-1i32) as u32);
        let cf_half = push_c_f32(&mut values, 0.5);
        let cf_bias = push_c_f32(&mut values, 0.25);
        let cf_dx = push_c_f32(&mut values, 0.125);
        let cf_dy = push_c_f32(&mut values, 0.0625);
        let cf_ref = push_c_f32(&mut values, 0.75);
        let cf_clamp = push_c_f32(&mut values, 2.5);
        let undef_f = push_undef(&mut values, 3);
        let undef_i = push_undef(&mut values, 1);
        let cb_false = push_c_i1(&mut values, false);
        let clamp_arg = if with_clamp { cf_clamp } else { undef_f };

        let op_create = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
        let op_sample = push_c_u32(&mut values, DXOP_SAMPLE);
        let op_bias = push_c_u32(&mut values, DXOP_SAMPLE_BIAS);
        let op_grad = push_c_u32(&mut values, DXOP_SAMPLE_GRAD);
        let op_cmp = push_c_u32(&mut values, DXOP_SAMPLE_CMP);

        let h_tex = push_inst_val(&mut values, 4);
        let h_smp = push_inst_val(&mut values, 4);
        let s0 = push_inst_val(&mut values, 5);
        let s1 = push_inst_val(&mut values, 5);
        let s2 = push_inst_val(&mut values, 5);
        let s3 = push_inst_val(&mut values, 5);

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
                range_id: 1,
                class: DxilResClass::Sampler,
                space: 0,
                reg: 0,
                range_size: 1,
                shape: 14,
                elem_type: 0,
                stride_bytes: 0,
                global_val_id: None,
            },
        ];
        let blk = vec![
            mk_call(
                Some(h_tex),
                4,
                "dx.op.createHandle",
                vec![op_create, c0, c0, c0, cb_false],
            ),
            mk_call(
                Some(h_smp),
                4,
                "dx.op.createHandle",
                vec![op_create, c2, c1, c0, cb_false],
            ),
            mk_call(
                Some(s0),
                5,
                "dx.op.sample.f32",
                vec![
                    op_sample, h_tex, h_smp, cf_half, cf_half, undef_f, undef_f, c_neg1, c2,
                    undef_i, clamp_arg,
                ],
            ),
            mk_call(
                Some(s1),
                5,
                "dx.op.sampleBias.f32",
                vec![
                    op_bias, h_tex, h_smp, cf_half, cf_half, undef_f, undef_f, c_neg1, c2, undef_i,
                    cf_bias, clamp_arg,
                ],
            ),
            mk_call(
                Some(s2),
                5,
                "dx.op.sampleGrad.f32",
                vec![
                    op_grad, h_tex, h_smp, cf_half, cf_half, undef_f, undef_f, c_neg1, c2, undef_i,
                    cf_dx, cf_dx, undef_f, cf_dy, cf_dy, undef_f, clamp_arg,
                ],
            ),
            mk_call(
                Some(s3),
                5,
                "dx.op.sampleCmp.f32",
                vec![
                    op_cmp, h_tex, h_smp, cf_half, cf_half, undef_f, undef_f, c_neg1, c2, undef_i,
                    cf_ref, clamp_arg,
                ],
            ),
            IrInstruction::Ret { val: None },
        ];
        let mut module = mk_test_module(stage, resources, values, vec![blk]);
        let func = module.entry_function.take().unwrap();
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(&func).expect("lower MinLod module");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("valid SPIR-V for MinLod module");
        words
    };

    // Fragment with undef clamp: MUST NOT emit CAP_MIN_LOD or IMAGE_OPERAND_MIN_LOD.
    let no_clamp_words = build_minlod_module(ShaderStage::Fragment, false);
    let no_clamp_insts = decode_spv_insts(&no_clamp_words);
    assert!(!no_clamp_insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_MIN_LOD)));

    // Fragment with clamp=2.5: all 4 sample ops carry MinLod (0x80) in exact bit order.
    let frag_words = build_minlod_module(ShaderStage::Fragment, true);
    let frag_insts = decode_spv_insts(&frag_words);
    assert!(frag_insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&CAP_MIN_LOD)));
    let const_f32_map: BTreeMap<u32, u32> = frag_insts
        .iter()
        .filter(|(op, ops)| *op == OP_CONSTANT && ops.len() == 3)
        .map(|(_, ops)| (ops[1], ops[2]))
        .collect();
    let defs = spv_def_map(&frag_insts);
    let resolve_f32_bits = |id: u32| -> Option<u32> {
        if let Some(&b) = const_f32_map.get(&id) {
            return Some(b);
        }
        if let Some((OP_BITCAST, ops)) = defs.get(&id) {
            return ops.get(2).and_then(|src| const_f32_map.get(src)).copied();
        }
        None
    };
    let expected_clamp_bits = 2.5f32.to_bits();

    // Sample: ConstOffset | MinLod (mask at ops[4], co at ops[5], min_lod at ops[6]).
    assert!(frag_insts.iter().any(|(op, ops)| {
        *op == OP_IMAGE_SAMPLE_IMPLICIT_LOD
            && ops.get(4) == Some(&(IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD))
            && resolve_f32_bits(ops[6]) == Some(expected_clamp_bits)
    }));
    // SampleBias: Bias | ConstOffset | MinLod (mask at ops[4], bias at ops[5], co at ops[6], min_lod at ops[7]).
    assert!(frag_insts.iter().any(|(op, ops)| {
        *op == OP_IMAGE_SAMPLE_IMPLICIT_LOD
            && ops.get(4)
                == Some(&(IMAGE_OPERAND_BIAS | IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD))
            && resolve_f32_bits(ops[7]) == Some(expected_clamp_bits)
    }));
    // SampleGrad: Grad | ConstOffset | MinLod (mask at ops[4], dx ops[5], dy ops[6], co ops[7], min_lod ops[8]).
    assert!(frag_insts.iter().any(|(op, ops)| {
        *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD
            && ops.get(4)
                == Some(&(IMAGE_OPERAND_GRAD | IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD))
            && resolve_f32_bits(ops[8]) == Some(expected_clamp_bits)
    }));
    // SampleCmp: ConstOffset | MinLod (mask at ops[5], co at ops[6], min_lod at ops[7]).
    assert!(frag_insts.iter().any(|(op, ops)| {
        *op == OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
            && ops.get(5) == Some(&(IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD))
            && resolve_f32_bits(ops[7]) == Some(expected_clamp_bits)
    }));

    // Compute stage fallback: only SampleGrad uses MinLod; Sample/Bias/Cmp fall back to Lod without MinLod.
    let cs_words = build_minlod_module(ShaderStage::Compute, true);
    let cs_insts = decode_spv_insts(&cs_words);
    assert!(cs_insts.iter().any(|(op, ops)| {
        *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD
            && ops.get(4)
                == Some(&(IMAGE_OPERAND_GRAD | IMAGE_OPERAND_CONST_OFFSET | IMAGE_OPERAND_MIN_LOD))
    }));
    assert!(!cs_insts.iter().any(|(op, ops)| {
        matches!(
            *op,
            OP_IMAGE_SAMPLE_EXPLICIT_LOD | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        ) && {
            let mi = if *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD {
                4
            } else {
                5
            };
            ops.get(mi)
                .is_some_and(|&m| (m & IMAGE_OPERAND_LOD) != 0 && (m & IMAGE_OPERAND_MIN_LOD) != 0)
        }
    }));
}

#[test]
fn entry304_spv_opt_real_sm5_and_dxil_metrics() {
    // 1. Real DXIL pixel shader (M8 textured pixel shader)
    let ps_dxbc = build_m8_dxil_pixel_dxbc();
    let ps_container =
        crate::dxbc::parse_dxbc_container(&ps_dxbc).expect("parse DXIL PS container");
    let ps_bitcode = extract_dxil_bitcode_slice(&ps_container).expect("extract DXIL PS bitcode");
    let ps_hint = ps_container.dxil_info.as_ref().and_then(|i| {
        i.program_stage
            .to_shader_stage()
            .ok()
            .map(|st| (st, i.sm_major, i.sm_minor))
    });
    let ps_mod = parse_dxil_module(
        ps_bitcode,
        ps_hint,
        &ps_container.input_signature,
        &ps_container.output_signature,
    )
    .expect("parse DXIL PS module");
    let mut ps_ctx = DxilSpirvCtx::new(&ps_mod);
    ps_ctx
        .lower_function(ps_mod.entry_function.as_ref().unwrap())
        .expect("lower DXIL PS");
    let ps_raw = ps_ctx.spv.finish();
    validate_spirv(&ps_raw).expect("valid raw DXIL PS SPIR-V");
    let (ps_opt, ps_stats) =
        crate::spv_opt::optimize_spirv_with_stats(ps_raw).expect("opt DXIL PS");
    validate_spirv(&ps_opt).expect("valid opt DXIL PS SPIR-V");
    assert!(ps_stats.insts_after <= ps_stats.insts_before);

    // 2. Real DXIL compute shader (M8 compute shader)
    let cs_dxbc = build_m8_dxil_compute_dxbc();
    let cs_container =
        crate::dxbc::parse_dxbc_container(&cs_dxbc).expect("parse DXIL CS container");
    let cs_bitcode = extract_dxil_bitcode_slice(&cs_container).expect("extract DXIL CS bitcode");
    let cs_hint = cs_container.dxil_info.as_ref().and_then(|i| {
        i.program_stage
            .to_shader_stage()
            .ok()
            .map(|st| (st, i.sm_major, i.sm_minor))
    });
    let cs_mod = parse_dxil_module(
        cs_bitcode,
        cs_hint,
        &cs_container.input_signature,
        &cs_container.output_signature,
    )
    .expect("parse DXIL CS module");
    let mut cs_ctx = DxilSpirvCtx::new(&cs_mod);
    cs_ctx
        .lower_function(cs_mod.entry_function.as_ref().unwrap())
        .expect("lower DXIL CS");
    let cs_raw = cs_ctx.spv.finish();
    validate_spirv(&cs_raw).expect("valid raw DXIL CS SPIR-V");
    let (cs_opt, cs_stats) =
        crate::spv_opt::optimize_spirv_with_stats(cs_raw).expect("opt DXIL CS");
    validate_spirv(&cs_opt).expect("valid opt DXIL CS SPIR-V");
    assert!(cs_stats.insts_after <= cs_stats.insts_before);

    // 3. Real HLSL -> SM5 pixel & compute shaders via compile_hlsl_to_dxbc + lower_sm5_dxbc_to_spirv
    let ps_hlsl = r#"
Texture2D<float4> t0 : register(t0);
SamplerState s0 : register(s0);
struct PsIn { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };
float4 main(PsIn i) : SV_Target {
    float4 c = t0.Sample(s0, i.uv);
    float4 a = c * 1.0 + 0.0;
    float4 b = a * 0.5 + a * 0.5;
    return b;
}
"#;
    let ps_opts = crate::hlsl::HlslCompileOptions {
        source_name: "entry304_ps.hlsl",
        entry_point: "main",
        target: "ps_5_0",
        defines: &[],
        flags: 0,
    };
    let ps_sm5_dxbc =
        crate::hlsl::compile_hlsl_to_dxbc(ps_hlsl, &ps_opts).expect("compile SM5 PS HLSL");
    let ps_sm5_container =
        crate::dxbc::parse_dxbc_container(&ps_sm5_dxbc).expect("parse SM5 PS container");
    let ps_sm5_spv = crate::sm5_spirv::lower_sm5_dxbc_to_spirv(
        &ps_sm5_container,
        "entry304_ps",
        WaveTarget::Wave32,
        None,
    )
    .expect("lower SM5 PS");
    validate_spirv(&ps_sm5_spv.spirv.words).expect("valid opt SM5 PS SPIR-V");
    let (ps_sm5_reopt, ps_sm5_stats) =
        crate::spv_opt::optimize_spirv_with_stats(ps_sm5_spv.spirv.words.clone())
            .expect("reopt SM5 PS");
    validate_spirv(&ps_sm5_reopt).expect("valid reopt SM5 PS SPIR-V");
    assert_eq!(ps_sm5_stats.insts_after, ps_sm5_stats.insts_before);

    let cs_hlsl = r#"
RWStructuredBuffer<float> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    float x = (float)dtid.x;
    float y = x * 1.0;
    float z = y + y;
    buf[dtid.x] = z + (x - x) * 0.0;
}
"#;
    let cs_opts = crate::hlsl::HlslCompileOptions {
        source_name: "entry304_cs.hlsl",
        entry_point: "main",
        target: "cs_5_0",
        defines: &[],
        flags: 0,
    };
    let cs_sm5_dxbc =
        crate::hlsl::compile_hlsl_to_dxbc(cs_hlsl, &cs_opts).expect("compile SM5 CS HLSL");
    let cs_sm5_container =
        crate::dxbc::parse_dxbc_container(&cs_sm5_dxbc).expect("parse SM5 CS container");
    let cs_sm5_spv = crate::sm5_spirv::lower_sm5_dxbc_to_spirv(
        &cs_sm5_container,
        "entry304_cs",
        WaveTarget::Wave32,
        None,
    )
    .expect("lower SM5 CS");
    validate_spirv(&cs_sm5_spv.spirv.words).expect("valid opt SM5 CS SPIR-V");
    let (cs_sm5_reopt, cs_sm5_stats) =
        crate::spv_opt::optimize_spirv_with_stats(cs_sm5_spv.spirv.words.clone())
            .expect("reopt SM5 CS");
    validate_spirv(&cs_sm5_reopt).expect("valid reopt SM5 CS SPIR-V");
    assert_eq!(cs_sm5_stats.insts_after, cs_sm5_stats.insts_before);

    eprintln!(
        "ENTRY304_SPV_OPT_METRICS dxil_ps={ps_stats:?} dxil_cs={cs_stats:?} sm5_ps_opt_words={} sm5_cs_opt_words={}",
        ps_sm5_spv.spirv.words.len(),
        cs_sm5_spv.spirv.words.len()
    );
}

#[test]
fn entry306_dxil_sm66_compute_mesh_amp_shader_derivatives() {
    let build_deriv_module = |stage: ShaderStage, deriv_op: u32, deriv_name: &str| {
        let mut module = parse_dxil_module(
            &structured_array_bitcode(false),
            Some((stage, 6, 6)),
            &[],
            &[],
        )
        .unwrap();
        module.workgroup_size = [8, 8, 1];
        module.resources.clear();
        if stage == ShaderStage::Mesh {
            module.ms_state = Some(DxilMsState {
                max_vertex_count: 3,
                max_primitive_count: 1,
                output_topology: 2,
                ..Default::default()
            });
        }
        let f32_ty = module.types.len();
        module.types.push(LlvmType::Float);
        let f = module.entry_function.as_mut().unwrap();
        let op_id = f.values.len();
        f.values.push(LlvmValue {
            ty: 1,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 1,
                val: LlvmConstant::Int(deriv_op as u64),
            },
        });
        let arg_id = f.values.len();
        f.values.push(LlvmValue {
            ty: f32_ty,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: f32_ty,
                val: LlvmConstant::FloatBits(1.0f32.to_bits()),
            },
        });
        let res_id = f.values.len();
        f.values.push(LlvmValue {
            ty: f32_ty,
            name: None,
            kind: LlvmValueKind::Inst { ty: f32_ty },
        });
        f.blocks = vec![vec![
            IrInstruction::Call {
                res_id: Some(res_id),
                ret_ty: f32_ty,
                callee_id: 0,
                callee_name: deriv_name.to_string(),
                args: vec![op_id, arg_id],
            },
            IrInstruction::Ret { val: None },
        ]];
        module
    };

    for (stage, deriv_op, deriv_name, expected_spv_op) in [
        (
            ShaderStage::Compute,
            DXOP_DERIV_COARSE_X,
            "dx.op.derivCoarseX.f32",
            OP_DPDX_COARSE,
        ),
        (
            ShaderStage::Compute,
            DXOP_DERIV_FINE_Y,
            "dx.op.derivFineY.f32",
            OP_DPDY_FINE,
        ),
        (
            ShaderStage::Mesh,
            DXOP_DERIV_FINE_X,
            "dx.op.derivFineX.f32",
            OP_DPDX_FINE,
        ),
        (
            ShaderStage::Amplification,
            DXOP_DERIV_COARSE_Y,
            "dx.op.derivCoarseY.f32",
            OP_DPDY_COARSE,
        ),
    ] {
        let module = build_deriv_module(stage, deriv_op, deriv_name);
        let mut ctx = DxilSpirvCtx::new(&module);
        ctx.lower_function(module.entry_function.as_ref().unwrap())
            .expect("lower compute/mesh/amp deriv shader");
        let words = ctx.spv.finish();
        validate_spirv(&words).expect("validate compute/mesh/amp deriv SPIR-V");
        let insts = decode_spv_insts(&words);
        let expected_ext = encode_spv_str("SPV_KHR_compute_shader_derivatives");
        assert!(
            insts
                .iter()
                .any(|(op, a)| *op == OP_EXTENSION && a.as_slice() == expected_ext.as_slice()),
            "{stage:?} must emit OpExtension SPV_KHR_compute_shader_derivatives"
        );
        assert!(
            insts
                .iter()
                .any(|(op, a)| *op == OP_CAPABILITY && a.first() == Some(&5288)),
            "{stage:?} must emit OpCapability ComputeDerivativeGroupQuadsKHR (5288)"
        );
        assert!(
            insts
                .iter()
                .any(|(op, a)| *op == OP_EXECUTION_MODE && a.get(1) == Some(&5289)),
            "{stage:?} must emit OpExecutionMode DerivativeGroupQuadsKHR (5289)"
        );
        assert!(
            insts.iter().any(|(op, _)| *op == expected_spv_op),
            "{stage:?} must emit derivative op {expected_spv_op}"
        );
    }

    // Fragment shader must NOT emit SPV_KHR_compute_shader_derivatives or DerivativeGroupQuadsKHR.
    let ps_mod = build_deriv_module(
        ShaderStage::Fragment,
        DXOP_DERIV_COARSE_X,
        "dx.op.derivCoarseX.f32",
    );
    let mut ps_ctx = DxilSpirvCtx::new(&ps_mod);
    ps_ctx
        .lower_function(ps_mod.entry_function.as_ref().unwrap())
        .expect("lower fragment deriv shader");
    let ps_words = ps_ctx.spv.finish();
    validate_spirv(&ps_words).expect("validate fragment deriv SPIR-V");
    let ps_insts = decode_spv_insts(&ps_words);
    assert!(ps_insts
        .iter()
        .all(|(op, a)| !(*op == OP_CAPABILITY && a.first() == Some(&5288))));
    assert!(ps_insts
        .iter()
        .all(|(op, a)| !(*op == OP_EXECUTION_MODE && a.get(1) == Some(&5289))));
}

#[test]
fn entry338_dxil_typed_buffer_and_tex2d_array_offset_hardening() {
    let mut module = parse_dxil_module(
        &structured_array_bitcode(false),
        Some((ShaderStage::Compute, 6, 6)),
        &[],
        &[],
    )
    .unwrap();
    module.workgroup_size = [1, 1, 1];
    let tmpl = module.resources[0].clone();
    module.resources.clear();
    // reg 0: TypedBuffer (shape = 10), reg 1: Texture2DArray (shape = 7)
    module.resources.push(DxilResDesc {
        class: DxilResClass::Srv,
        range_id: 0,
        reg: 0,
        space: 0,
        range_size: 1,
        shape: 10,
        elem_type: 9, // f32
        stride_bytes: 4,
        ..tmpl.clone()
    });
    module.resources.push(DxilResDesc {
        class: DxilResClass::Srv,
        range_id: 1,
        reg: 1,
        space: 0,
        range_size: 1,
        shape: 7,
        elem_type: 9, // f32
        stride_bytes: 4,
        ..tmpl
    });

    let f = module.entry_function.as_mut().unwrap();
    let mut values = Vec::new();
    let c0 = push_c_u32(&mut values, 0);
    let c1 = push_c_u32(&mut values, 1);
    let c2 = push_c_u32(&mut values, 2);
    let c5 = push_c_u32(&mut values, 5);
    let cb_false = push_c_i1(&mut values, false);
    let undef_i = push_undef(&mut values, 1);
    let op_ch = push_c_u32(&mut values, DXOP_CREATE_HANDLE);
    let op_ld = push_c_u32(&mut values, DXOP_TEXTURE_LOAD);
    let op_dim = push_c_u32(&mut values, DXOP_GET_DIMENSIONS);

    let h_tbuf = push_inst_val(&mut values, 4);
    let h_tarr = push_inst_val(&mut values, 4);
    let ld_tbuf = push_inst_val(&mut values, 5);
    let dim_tbuf = push_inst_val(&mut values, 6);
    let ld_tarr = push_inst_val(&mut values, 5);

    f.values = values;
    f.blocks = vec![vec![
        mk_call(
            Some(h_tbuf),
            4,
            "dx.op.createHandle",
            vec![op_ch, c0, c0, c0, cb_false],
        ),
        mk_call(
            Some(h_tarr),
            4,
            "dx.op.createHandle",
            vec![op_ch, c0, c1, c0, cb_false],
        ),
        // TypedBuffer load must emit OpImageFetch without Lod operand.
        mk_call(
            Some(ld_tbuf),
            5,
            "dx.op.textureLoad.f32",
            vec![
                op_ld, h_tbuf, undef_i, c5, undef_i, undef_i, undef_i, undef_i, undef_i,
            ],
        ),
        // TypedBuffer getDimensions uses OpArrayLength via srv_buf_vars (never OpImageQuerySizeLod/Levels).
        mk_call(
            Some(dim_tbuf),
            6,
            "dx.op.getDimensions",
            vec![op_dim, h_tbuf, undef_i],
        ),
        // Texture2DArray load with non-zero offset2 must ignore offset2 on the array slice.
        mk_call(
            Some(ld_tarr),
            5,
            "dx.op.textureLoad.f32",
            vec![op_ld, h_tarr, c0, c1, c2, c5, c1, c1, c5],
        ),
        IrInstruction::Ret { val: None },
    ]];

    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(module.entry_function.as_ref().unwrap())
        .expect("lower TypedBuffer + Texture2DArray DXIL shader");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("validate TypedBuffer + Texture2DArray SPIR-V");
    let insts = decode_spv_insts(&words);
    // TypedBuffer getDimensions must emit OpArrayLength (68), and must NOT emit
    // OpImageQuerySizeLod (103) or OpImageQueryLevels (106).
    assert!(
        insts.iter().any(|(op, _)| *op == 68),
        "expected OpArrayLength for TypedBuffer"
    );
    assert!(!insts.iter().any(|(op, _)| *op == 103));
    assert!(!insts.iter().any(|(op, _)| *op == 106));
    // Texture2DArray offset must only apply to x and y (2 OpIAdd ops), NEVER to array slice z.
    let iadd_count = insts.iter().filter(|(op, _)| *op == 128).count();
    assert_eq!(
        iadd_count, 2,
        "offset2 must not be added to Texture2DArray slice index"
    );
    // Must have OpImageFetch (95) emitted cleanly for the Texture2DArray load.
    assert!(insts.iter().any(|(op, _)| *op == 95));
}

#[test]
fn entry348_dxil_interp_msaa_sv_and_eval_intrinsics() {
    use crate::spv_opt::optimize_spirv_with_stats;

    let types = vec![
        LlvmType::Void,        // 0
        LlvmType::Integer(1),  // 1
        LlvmType::Integer(8),  // 2
        LlvmType::Integer(32), // 3
        LlvmType::Float,       // 4
    ];
    let mk_c_i32 = |v: i32| LlvmValue {
        ty: 3,
        name: None,
        kind: LlvmValueKind::Constant {
            ty: 3,
            val: LlvmConstant::Int(v as u32 as u64),
        },
    };
    let mk_inst = |ty: usize| LlvmValue {
        ty,
        name: None,
        kind: LlvmValueKind::Inst { ty },
    };
    let values = vec![
        mk_c_i32(0),                             // 0: 0
        mk_c_i32(1),                             // 1: 1
        mk_c_i32(2),                             // 2: 2
        mk_c_i32(3),                             // 3: 3
        mk_c_i32(-4),                            // 4: -4
        mk_c_i32(5),                             // 5: 5
        mk_c_i32(DXOP_LOAD_INPUT as i32),        // 6
        mk_c_i32(DXOP_STORE_OUTPUT as i32),      // 7
        mk_c_i32(DXOP_SAMPLE_INDEX as i32),      // 8
        mk_c_i32(DXOP_COVERAGE as i32),          // 9
        mk_c_i32(DXOP_EVAL_CENTROID as i32),     // 10
        mk_c_i32(DXOP_EVAL_SAMPLE_INDEX as i32), // 11
        mk_c_i32(DXOP_EVAL_SNAPPED as i32),      // 12
        mk_inst(4),                              // 13: eval_c
        mk_inst(4),                              // 14: eval_s
        mk_inst(4),                              // 15: eval_o
        mk_inst(3),                              // 16: sid
        mk_inst(3),                              // 17: cov
        mk_inst(4),                              // 18: bary_x
        mk_inst(1),                              // 19: ff
        mk_inst(3),                              // 20: unused
        mk_inst(4),                              // 21: ld_uv
        mk_inst(3),                              // 22: ld_flat_u
    ];
    let call = |res_id: Option<usize>, ret_ty: usize, callee_name: &str, args: Vec<usize>| {
        IrInstruction::Call {
            res_id,
            ret_ty,
            callee_id: 0,
            callee_name: callee_name.to_owned(),
            args,
        }
    };
    let blk = vec![
        call(Some(13), 4, "dx.op.evalCentroid.f32", vec![10, 0, 0, 0]),
        call(
            Some(14),
            4,
            "dx.op.evalSampleIndex.f32",
            vec![11, 1, 0, 0, 1],
        ),
        call(
            Some(15),
            4,
            "dx.op.evalSnapped.f32",
            vec![12, 2, 0, 0, 4, 3],
        ),
        call(Some(16), 3, "dx.op.sampleIndex.i32", vec![8]),
        call(Some(17), 3, "dx.op.coverage.i32", vec![9]),
        call(Some(18), 4, "dx.op.loadInput.f32", vec![6, 7, 0, 0, 0]),
        call(Some(19), 1, "dx.op.loadInput.i1", vec![6, 8, 0, 0, 0]),
        call(Some(21), 4, "dx.op.loadInput.f32", vec![6, 3, 0, 0, 0]),
        call(Some(22), 3, "dx.op.loadInput.i32", vec![6, 4, 0, 0, 0]),
        call(None, 0, "dx.op.storeOutput.f32", vec![7, 0, 0, 0, 13]),
        call(None, 0, "dx.op.storeOutput.f32", vec![7, 0, 0, 1, 14]),
        call(None, 0, "dx.op.storeOutput.f32", vec![7, 0, 0, 2, 15]),
        call(None, 0, "dx.op.storeOutput.f32", vec![7, 0, 0, 3, 18]),
        call(None, 0, "dx.op.storeOutput.f32", vec![7, 1, 0, 0, 21]), // SV_DepthGreaterEqual
        call(None, 0, "dx.op.storeOutput.i32", vec![7, 2, 0, 0, 17]), // SV_Coverage
        call(None, 0, "dx.op.storeOutput.i32", vec![7, 3, 0, 0, 16]), // SV_StencilRef
        IrInstruction::Ret { val: None },
    ];
    let mk_in = |sig_id, sem: &str, sv_dxil, comp, row, interp| DxilSigElem {
        sig_id,
        semantic_name: sem.to_owned(),
        semantic_index: sig_id,
        sys_val_kind: normalize_dxil_semantic_kind_to_d3d_name(sv_dxil),
        comp_type: comp,
        rows: 1,
        cols: 4,
        start_row: row,
        start_col: 0,
        interp_mode: interp,
        stream: 0,
    };
    let mut module = ParsedDxilModule {
        stage: ShaderStage::Fragment,
        sm_major: 6,
        sm_minor: 5,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        inputs: vec![
            mk_in(0, "TEXCOORD", 0, 3, 0, 3), // linear centroid
            mk_in(1, "TEXCOORD", 0, 3, 1, 4), // noperspective
            mk_in(2, "TEXCOORD", 0, 3, 2, 5), // noperspective centroid
            mk_in(3, "TEXCOORD", 0, 3, 3, 6), // sample
            mk_in(4, "TEXCOORD", 0, 1, 4, 1), // constant (flat) uint
            mk_in(5, "TEXCOORD", 0, 3, 5, 7), // noperspective sample
            mk_in(6, "SV_SampleIndex", 12, 1, 6, 1),
            mk_in(7, "SV_Barycentrics", 28, 3, 7, 4), // noperspective bary
            mk_in(8, "SV_IsFrontFace", 13, 1, 8, 1),
            mk_in(9, "SV_Coverage", 14, 1, 9, 1),
        ],
        outputs: vec![
            DxilSigElem {
                sig_id: 0,
                semantic_name: "SV_TARGET".to_owned(),
                semantic_index: 0,
                sys_val_kind: 64,
                comp_type: 3,
                rows: 1,
                cols: 4,
                start_row: 0,
                start_col: 0,
                interp_mode: 0,
                stream: 0,
            },
            DxilSigElem {
                sig_id: 1,
                semantic_name: "SV_DepthGreaterEqual".to_owned(),
                semantic_index: 0,
                sys_val_kind: normalize_dxil_semantic_kind_to_d3d_name(19),
                comp_type: 3,
                rows: 1,
                cols: 1,
                start_row: 1,
                start_col: 0,
                interp_mode: 0,
                stream: 0,
            },
            DxilSigElem {
                sig_id: 2,
                semantic_name: "SV_Coverage".to_owned(),
                semantic_index: 0,
                sys_val_kind: normalize_dxil_semantic_kind_to_d3d_name(14),
                comp_type: 1,
                rows: 1,
                cols: 1,
                start_row: 2,
                start_col: 0,
                interp_mode: 0,
                stream: 0,
            },
            DxilSigElem {
                sig_id: 3,
                semantic_name: "SV_StencilRef".to_owned(),
                semantic_index: 0,
                sys_val_kind: normalize_dxil_semantic_kind_to_d3d_name(20),
                comp_type: 1,
                rows: 1,
                cols: 1,
                start_row: 3,
                start_col: 0,
                interp_mode: 0,
                stream: 0,
            },
        ],
        prim_outputs: Vec::new(),
        resources: Vec::new(),
        patch_constant_function: None,
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 0,
            values,
            blocks: vec![blk],
        }),
    };
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func).expect("lower entry348 DXIL PS");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for entry348 DXIL PS");
    let (opt, _) = optimize_spirv_with_stats(words.clone()).expect("spv_opt entry348 DXIL PS");
    validate_spirv(&opt).expect("valid optimized SPIR-V for entry348 DXIL PS");

    let insts = decode_spv_insts(&opt);
    // Capabilities
    for cap in [
        CAP_SAMPLE_RATE_SHADING,
        CAP_INTERPOLATION_FUNCTION,
        CAP_STENCIL_EXPORT_EXT,
        CAP_FRAGMENT_BARYCENTRIC_KHR,
    ] {
        assert!(
            insts
                .iter()
                .any(|(op, a)| *op == 17 && a.first() == Some(&cap)),
            "missing OpCapability {cap}"
        );
    }
    // Execution modes
    for mode in [
        EXEC_MODE_DEPTH_REPLACING,
        EXEC_MODE_DEPTH_GREATER,
        EXEC_MODE_STENCIL_REF_REPLACING_EXT,
    ] {
        assert!(
            insts
                .iter()
                .any(|(op, a)| *op == 16 && a.get(1) == Some(&mode)),
            "missing OpExecutionMode {mode}"
        );
    }
    // Decorations: Flat(14), NoPerspective(13), Centroid(16), Sample(17)
    for dec in [DEC_FLAT, DEC_NO_PERSPECTIVE, DEC_CENTROID, DEC_SAMPLE] {
        assert!(
            insts
                .iter()
                .any(|(op, a)| *op == 71 && a.get(1) == Some(&dec)),
            "missing OpDecorate {dec}"
        );
    }
    // BuiltIns: FrontFacing(17), SampleId(18), SampleMask(20), FragDepth(22), FragStencilRefEXT(5014), BaryCoordKHR(5286)
    for bi in [
        BUILTIN_FRONT_FACING,
        BUILTIN_SAMPLE_ID,
        BUILTIN_SAMPLE_MASK,
        BUILTIN_FRAG_DEPTH,
        BUILTIN_FRAG_STENCIL_REF_EXT,
        BUILTIN_BARY_COORD_KHR,
    ] {
        assert!(
            insts.iter().any(|(op, a)| *op == 71
                && a.get(1) == Some(&DEC_BUILTIN)
                && a.get(2) == Some(&bi)),
            "missing BuiltIn {bi}"
        );
    }
    // GLSL.std.450 InterpolateAtCentroid(76), InterpolateAtSample(77), InterpolateAtOffset(78)
    for glsl_op in [
        GLSL_INTERPOLATE_AT_CENTROID,
        GLSL_INTERPOLATE_AT_SAMPLE,
        GLSL_INTERPOLATE_AT_OFFSET,
    ] {
        assert!(
            insts
                .iter()
                .any(|(op, a)| *op == 12 && a.get(3) == Some(&glsl_op)),
            "missing GLSL.std.450 InterpolateAt opcode {glsl_op}"
        );
    }
}

#[test]
fn entry348_dxil_depth_less_equal_emits_depth_less() {
    let types = vec![LlvmType::Void, LlvmType::Integer(32), LlvmType::Float];
    let values = vec![
        LlvmValue {
            ty: 1,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 1,
                val: LlvmConstant::Int(0),
            },
        },
        LlvmValue {
            ty: 1,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 1,
                val: LlvmConstant::Int(u64::from(DXOP_STORE_OUTPUT)),
            },
        },
        LlvmValue {
            ty: 2,
            name: None,
            kind: LlvmValueKind::Constant {
                ty: 2,
                val: LlvmConstant::FloatBits(0.25f32.to_bits()),
            },
        },
    ];
    let blk = vec![
        IrInstruction::Call {
            res_id: None,
            ret_ty: 0,
            callee_id: 0,
            callee_name: "dx.op.storeOutput.f32".to_owned(),
            args: vec![1, 0, 0, 0, 2],
        },
        IrInstruction::Ret { val: None },
    ];
    let mut module = ParsedDxilModule {
        stage: ShaderStage::Fragment,
        sm_major: 6,
        sm_minor: 0,
        shader_flags: 0,
        workgroup_size: [1, 1, 1],
        types,
        module_values: Vec::new(),
        metadata: Vec::new(),
        named_metadata: BTreeMap::new(),
        gs_state: None,
        hs_state: None,
        ds_state: None,
        ms_state: None,
        as_state: None,
        inputs: Vec::new(),
        outputs: vec![DxilSigElem {
            sig_id: 0,
            semantic_name: "SV_DepthLessEqual".to_owned(),
            semantic_index: 0,
            sys_val_kind: normalize_dxil_semantic_kind_to_d3d_name(18),
            comp_type: 3,
            rows: 1,
            cols: 1,
            start_row: 0,
            start_col: 0,
            interp_mode: 0,
            stream: 0,
        }],
        prim_outputs: Vec::new(),
        resources: Vec::new(),
        patch_constant_function: None,
        entry_function: Some(ParsedFunction {
            fn_val_id: 0,
            name: "main".to_owned(),
            fn_ty: 0,
            values,
            blocks: vec![blk],
        }),
    };
    let func = module.entry_function.take().unwrap();
    let mut ctx = DxilSpirvCtx::new(&module);
    ctx.lower_function(&func)
        .expect("lower SV_DepthLessEqual DXIL PS");
    let words = ctx.spv.finish();
    validate_spirv(&words).expect("valid SPIR-V for SV_DepthLessEqual");
    let insts = decode_spv_insts(&words);
    assert!(insts
        .iter()
        .any(|(op, a)| *op == 16 && a.get(1) == Some(&EXEC_MODE_DEPTH_REPLACING)));
    assert!(insts
        .iter()
        .any(|(op, a)| *op == 16 && a.get(1) == Some(&EXEC_MODE_DEPTH_LESS)));
}

include!("dxil_mesh_sm66_tests.rs");
include!("dxil_sm66_dxr_tests.rs");
include!("dxil_wave_rawbuf_tests.rs");
