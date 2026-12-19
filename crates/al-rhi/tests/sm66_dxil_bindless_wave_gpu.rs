use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ShaderContainerKind, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::{
    build_dxbc_container, wrap_bitcode_as_dxil_chunk, BitcodeWriter, DxbcBindingKind,
    DxbcProgramStage, DxbcSpirvBinding, WaveTarget,
};

// Spec: https://llvm.org/docs/BitCodeFormat.html
const BLOCKINFO_BLOCK_ID: u32 = 0;
const MODULE_BLOCK_ID: u32 = 8;
const TYPE_BLOCK_ID_NEW: u32 = 17;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;

const BLOCKINFO_CODE_SETBID: u32 = 1;
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_AGGREGATE: u32 = 7;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CALL: u32 = 34;

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v) as u64) << 1 | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abw: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abw, code, &ops);
}

fn binding_kind_code(kind: DxbcBindingKind) -> u32 {
    match kind {
        DxbcBindingKind::ConstantBuffer => 0,
        DxbcBindingKind::TextureSrv => 1,
        DxbcBindingKind::StructuredSrv => 2,
        DxbcBindingKind::Sampler => 3,
        DxbcBindingKind::StructuredUav => 4,
        DxbcBindingKind::BindlessTextureArray => 5,
        DxbcBindingKind::BindlessStorageBufferArray => 6,
        DxbcBindingKind::BindlessSamplerArray => 7,
        DxbcBindingKind::TextureSrvArray => 8,
        DxbcBindingKind::UavCounter => 9,
        DxbcBindingKind::StorageImage => 10,
        DxbcBindingKind::AccelerationStructure => 11,
        DxbcBindingKind::TexelBufferSrv => 12,
        DxbcBindingKind::TexelBufferUav => 13,
    }
}

fn to_exec_bindings(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
    bindings
        .iter()
        .map(|b| D3d12ExecShaderBindingSpec {
            kind: binding_kind_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding,
        })
        .collect()
}

/// Builds an SM6.6 Compute Shader DXIL container (`[numthreads(32, 1, 1)]`) calling
/// `WaveGetLaneIndex`, `WaveGetLaneCount`, `WaveActiveOp(Sum)`, and `WavePrefixOp(Sum)`
/// and storing `(lane_idx, lane_cnt, active_sum, prefix_sum)` per thread into `u0`.
// Spec: https://github.com/microsoft/DirectXShaderCompiler/blob/main/include/dxc/DXIL/DxilConstants.h
fn build_sm66_wave_intrinsics_cs_dxbc() -> Vec<u8> {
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
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 4
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[5, 0]); // 6: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1]); // 7: threadId
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1]); // 8: waveGetLaneIndex / waveGetLaneCount
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 1, 3, 3]); // 9: waveActiveOp / wavePrefixOp
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 3, 1, 1, 2]); // 10: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 3]); // 11: rawBufferStore
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 1: dx.op.threadId.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 2: dx.op.waveGetLaneIndex
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3: dx.op.waveGetLaneCount
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 4: dx.op.waveActiveOp.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 5: dx.op.wavePrefixOp.i32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 6: dx.op.createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 7: dx.op.rawBufferStore.i32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 8: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 9: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 10: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(32)]); // 11: i32 32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 12: i32 4
    w.end_subblock(4, mcb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.threadId.i32"),
        (2, "dx.op.waveGetLaneIndex"),
        (3, "dx.op.waveGetLaneCount"),
        (4, "dx.op.waveActiveOp.i32"),
        (5, "dx.op.wavePrefixOp.i32"),
        (6, "dx.op.createHandle"),
        (7, "dx.op.rawBufferStore.i32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // md 2: {"cs", 6, 6}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 3
    w.write_unabbrev(4, METADATA_VALUE, &[6, 0]); // md 4: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // md 5: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 11]); // md 6: i32 32
    w.write_unabbrev(4, METADATA_VALUE, &[1, 12]); // md 7: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[7, 6, 6]); // md 8: !{32, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[8, 9]); // md 9: props !{4, !{32, 1, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 0, 0, 10]); // md 10: entry point tuple
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[10]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 13: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(93)]); // 14: THREAD_ID
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(111)]); // 15: WAVE_GET_LANE_INDEX
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(112)]); // 16: WAVE_GET_LANE_COUNT
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(119)]); // 17: WAVE_ACTIVE_OP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(121)]); // 18: WAVE_PREFIX_OP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 19: RAW_BUFFER_STORE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 20: stride 16 bytes
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 21: i8 0 (Sum / Signed)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 22: i8 1 (UAV class)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // 23: i8 15 (mask 0xF)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 24: i1 0
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Inst 25: uav = createHandle(57, UAV=1, 0, 0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(25, 6),
            rel(25, 13),
            rel(25, 22),
            rel(25, 9),
            rel(25, 9),
            rel(25, 24),
        ],
    );
    // Inst 26: tid = threadId(93, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(26, 1), rel(26, 14), rel(26, 9)],
    );
    // Inst 27: lane_idx = waveGetLaneIndex(111)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(27, 2), rel(27, 15)]);
    // Inst 28: lane_cnt = waveGetLaneCount(112)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(28, 3), rel(28, 16)]);
    // Inst 29: active_sum = waveActiveOp(119, lane_idx, Sum=0, Signed=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(29, 4),
            rel(29, 17),
            rel(29, 27),
            rel(29, 21),
            rel(29, 21),
        ],
    );
    // Inst 30: prefix_sum = wavePrefixOp(121, lane_idx, Sum=0, Signed=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(30, 5),
            rel(30, 18),
            rel(30, 27),
            rel(30, 21),
            rel(30, 21),
        ],
    );
    // Inst 31: byte_off = mul(tid, 16)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(31, 26), rel(31, 20), 2]);
    // Void Inst: rawBufferStore(140, uav, byte_off, 0, lane_idx, lane_cnt, active_sum, prefix_sum, mask=15)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(32, 7),
            rel(32, 19),
            rel(32, 25),
            rel(32, 31),
            rel(32, 9),
            rel(32, 27),
            rel(32, 28),
            rel(32, 29),
            rel(32, 30),
            rel(32, 23),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Builds an SM6.6 Compute Shader DXIL container (`[numthreads(4, 1, 1)]`) calling
/// `dx.op.createHandleFromHeap` (218) + `dx.op.annotateHandle` (216) to dynamically index
/// `ResourceDescriptorHeap[tid]` across multiple textures and buffers + `SamplerDescriptorHeap[0]`,
/// writing `(tex.r + buf.x, tex.g, tex.b, buf.x)` per thread into `u0`.
fn build_sm66_bindless_heap_cs_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.write_abbrev_string_def(3, u64::from(METADATA_STRING));
    w.end_subblock(3, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[17]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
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
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8: void()
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[8, 0]); // 9: void()*
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 10: threadId
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 4, 2, 2, 3]); // 11: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 12: createHandleFromHeap
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 7]); // 13: annotateHandle
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2, 1],
    ); // 14: sampleLevel
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2, 2]); // 15: rawBufferLoad.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 1, 1, 1, 1, 4]); // 16: rawBufferStore.f32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 1: threadId
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 2: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 3: createHandleFromHeap
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 4: annotateHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 5: sampleLevel.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[15, 0, 1, 0]); // 6: rawBufferLoad.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[16, 0, 1, 0]); // 7: rawBufferStore.f32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 8: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 9: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 10: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 11: i32 4 (numthreads.x & tag 4)
    w.end_subblock(4, mcb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.threadId.i32"),
        (2, "dx.op.createHandle"),
        (3, "dx.op.createHandleFromHeap"),
        (4, "dx.op.annotateHandle"),
        (5, "dx.op.sampleLevel.f32"),
        (6, "dx.op.rawBufferLoad.f32"),
        (7, "dx.op.rawBufferStore.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // md 2: {"cs", 6, 6}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 3
    w.write_unabbrev(4, METADATA_VALUE, &[9, 0]); // md 4: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // md 5: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // md 6: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[7, 6, 6]); // md 7: !{4, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[7, 8]); // md 8: props !{4, !{4, 1, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 0, 0, 9]); // md 9: entry point
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[9]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]); // 12: CREATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(218)]); // 13: CREATE_HANDLE_FROM_HEAP
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(216)]); // 14: ANNOTATE_HANDLE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(62)]); // 15: SAMPLE_LEVEL
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(139)]); // 16: RAW_BUFFER_LOAD
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]); // 17: RAW_BUFFER_STORE
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(93)]); // 18: THREAD_ID
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]); // 19: stride 16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 20: Tex2D prop
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(12)]); // 21: StructuredBuffer prop
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(14)]); // 22: Sampler prop
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 23: i1 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 24: i1 1
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 25: i8 1 (UAV class)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]); // 26: i8 15 (mask 0xF)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 27: 0.5
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]); // 28: 0.0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]); // ResourceProperties
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[20, 9]); // 29: Tex2D {2, 0}
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[21, 9]); // 30: Buf {12, 0}
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[22, 9]); // 31: Sampler {14, 0}
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Inst 32: tid = threadId(93, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(32, 1), rel(32, 18), rel(32, 9)],
    );
    // Inst 33: uav = createHandle(57, UAV=1, 0, 0, false)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(33, 2),
            rel(33, 12),
            rel(33, 25),
            rel(33, 9),
            rel(33, 9),
            rel(33, 23),
        ],
    );
    // Inst 34: raw_tex = createHandleFromHeap(218, idx=tid, isSampler=0, nonUniform=1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(34, 3),
            rel(34, 13),
            rel(34, 32),
            rel(34, 23),
            rel(34, 24),
        ],
    );
    // Inst 35: h_tex = annotateHandle(216, raw_tex, props_tex)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(35, 4), rel(35, 14), rel(35, 34), rel(35, 29)],
    );
    // Inst 36: raw_smp = createHandleFromHeap(218, idx=0, isSampler=1, nonUniform=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(36, 3),
            rel(36, 13),
            rel(36, 9),
            rel(36, 24),
            rel(36, 23),
        ],
    );
    // Inst 37: h_smp = annotateHandle(216, raw_smp, props_smp)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(37, 4), rel(37, 14), rel(37, 36), rel(37, 31)],
    );
    // Inst 38: raw_buf = createHandleFromHeap(218, idx=tid, isSampler=0, nonUniform=1)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(38, 3),
            rel(38, 13),
            rel(38, 32),
            rel(38, 23),
            rel(38, 24),
        ],
    );
    // Inst 39: h_buf = annotateHandle(216, raw_buf, props_buf)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(39, 4), rel(39, 14), rel(39, 38), rel(39, 30)],
    );
    // Inst 40: smp_ret = sampleLevel(62, h_tex, h_smp, 0.5, 0.5, 0.0, 0.0, 0, 0, 0, 0.0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(40, 5),
            rel(40, 15),
            rel(40, 35),
            rel(40, 37),
            rel(40, 27),
            rel(40, 27),
            rel(40, 28),
            rel(40, 28),
            rel(40, 9),
            rel(40, 9),
            rel(40, 9),
            rel(40, 28),
        ],
    );
    // Inst 41: buf_ret = rawBufferLoad(139, h_buf, 0, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(41, 6),
            rel(41, 16),
            rel(41, 39),
            rel(41, 9),
            rel(41, 9),
        ],
    );
    // Inst 42..44: tex_r, tex_g, tex_b
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(42, 40), 0]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(43, 40), 1]);
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(44, 40), 2]);
    // Inst 45: buf_x
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(45, 41), 0]);
    // Inst 46: sum_r = fadd(tex_r, buf_x)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(46, 42), rel(46, 45), 0]);
    // Inst 47: byte_off = mul(tid, 16)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(47, 32), rel(47, 19), 2]);
    // Void Inst: rawBufferStore(140, uav, byte_off, 0, sum_r, tex_g, tex_b, buf_x, mask=15)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(48, 7),
            rel(48, 17),
            rel(48, 33),
            rel(48, 47),
            rel(48, 9),
            rel(48, 46),
            rel(48, 43),
            rel(48, 44),
            rel(48, 45),
            rel(48, 26),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/wavegetlanecount
// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/waveallsum
fn expected_wave_active_sum(lane_count: u32, group_threads: u32) -> u32 {
    // With lane = tid % lane_count, this 32-thread group fills each smaller
    // wave. On Wave64 only lanes 0..31 contribute to WaveActiveSum.
    let active_lanes = lane_count.min(group_threads);
    active_lanes * (active_lanes - 1) / 2
}

#[test]
fn wave_active_sum_for_32_threads() {
    for (width, expected) in [(4, 6), (8, 28), (16, 120), (32, 496), (64, 496)] {
        assert_eq!(expected_wave_active_sum(width, 32), expected, "Wave{width}");
    }
}

#[test]
fn sm66_dxil_wave_intrinsics_execute_live_on_vulkan_gpu() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[sm66_dxil_wave_gpu] skipped: no Vulkan hardware device");
        return;
    };
    let info = vk_dev.adapter_info().clone();
    let wave_target = if info.capabilities.subgroup_size == 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor");

    let dxbc = build_sm66_wave_intrinsics_cs_dxbc();
    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "sm66_wave_intrinsics_gpu_cs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile SM6.6 wave DXIL");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);
    assert_eq!(cs.workgroup_size, [32, 1, 1]);
    assert!(cs.spirv.validation.uses_subgroup_ops);

    let pso = D3d12ExecComputePsoSpec {
        id: 1,
        cs_spirv: cs.spirv.words,
        bindings: to_exec_bindings(&cs.bindings),
    };

    let uav_bytes = 32 * 16u64;
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 10,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: uav_bytes,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 11,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: uav_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(11, uav_bytes as usize)],
            &[],
            &[pso],
            &[
                D3d12ExecCommand::Dispatch {
                    pso_id: 1,
                    bindings: vec![D3d12ExecBoundSlot {
                        spirv_binding: al_shader::spirv_binding_for_uav(0),
                        kind: 4,
                        stages: 0x20,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 10,
                            offset: 0,
                            size: uav_bytes,
                        },
                    }],
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: 11,
                    dst_offset: 0,
                    src_id: 10,
                    src_offset: 0,
                    num_bytes: uav_bytes,
                },
            ],
            None,
        )
        .expect("execute live SM6.6 wave compute batch");

    let (_, raw) = batch
        .readback_buffers
        .into_iter()
        .next()
        .expect("wave readback buffer");
    assert_eq!(raw.len(), uav_bytes as usize);

    let lane0_cnt = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    assert!(
        (4..=64).contains(&lane0_cnt) && lane0_cnt.is_power_of_two(),
        "unexpected WaveGetLaneCount: {lane0_cnt}"
    );
    let expected_active_sum = expected_wave_active_sum(lane0_cnt, cs.workgroup_size[0]);
    for tid in 0..32u32 {
        let base = (tid as usize) * 16;
        let lane_idx = u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
        let lane_cnt = u32::from_le_bytes(raw[base + 4..base + 8].try_into().unwrap());
        let active_sum = u32::from_le_bytes(raw[base + 8..base + 12].try_into().unwrap());
        let prefix_sum = u32::from_le_bytes(raw[base + 12..base + 16].try_into().unwrap());

        let exp_lane = tid % lane0_cnt;
        let exp_prefix = exp_lane * (exp_lane.saturating_sub(1)) / 2;
        assert_eq!(lane_idx, exp_lane, "tid={tid} WaveGetLaneIndex mismatch");
        assert_eq!(lane_cnt, lane0_cnt, "tid={tid} WaveGetLaneCount mismatch");
        assert_eq!(
            active_sum, expected_active_sum,
            "tid={tid} WaveActiveSum mismatch"
        );
        assert_eq!(prefix_sum, exp_prefix, "tid={tid} WavePrefixSum mismatch");
    }

    eprintln!(
        "[sm66_wave_gpu] device=`{}` subgroup_size={lane0_cnt} WaveActiveSum={expected_active_sum} lane31_prefix={} PASS",
        info.device_name,
        u32::from_le_bytes(raw[31 * 16 + 12..31 * 16 + 16].try_into().unwrap())
    );
}

#[test]
fn sm66_dxil_bindless_heap_textures_and_buffers_execute_live_on_vulkan_gpu() {
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("[sm66_bindless_gpu] skipped: no Vulkan hardware device");
        return;
    };
    let info = vk_dev.adapter_info().clone();
    if !info.capabilities.descriptor_indexing {
        eprintln!("[sm66_bindless_gpu] skipped: descriptor_indexing unsupported");
        return;
    }
    let wave_target = if info.capabilities.subgroup_size == 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("D3d12VkExecutor");

    let dxbc = build_sm66_bindless_heap_cs_dxbc();
    let (kind, cs, _) = compile_shader_container_to_spirv(
        &dxbc,
        "sm66_bindless_heap_gpu_cs",
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile SM6.6 bindless DXIL");
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);
    assert_eq!(cs.workgroup_size, [4, 1, 1]);
    assert!(cs.spirv.validation.uses_bindless_descriptors);

    let pso = D3d12ExecComputePsoSpec {
        id: 2,
        cs_spirv: cs.spirv.words,
        bindings: to_exec_bindings(&cs.bindings),
    };

    // 4 distinct solid 4x4 RGBA8 textures + 4 distinct storage buffers in ResourceDescriptorHeap[]
    let tex_colors: [[u8; 4]; 4] = [
        [255, 51, 0, 255],   // ~ (1.0, 0.2, 0.0, 1.0)
        [0, 255, 102, 255],  // ~ (0.0, 1.0, 0.4, 1.0)
        [51, 102, 255, 255], // ~ (0.2, 0.4, 1.0, 1.0)
        [153, 204, 51, 255], // ~ (0.6, 0.8, 0.2, 1.0)
    ];
    let buf_floats: [f32; 4] = [10.0, 20.5, 30.25, 40.75];

    let mut resources = Vec::new();
    let mut uploads: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut copy_cmds = Vec::new();
    let mut tex_array_slots = Vec::new();
    let mut buf_array_slots = Vec::new();

    for i in 0..4u64 {
        let up_tex_id = 100 + i;
        let tex_id = 200 + i;
        let buf_id = 300 + i;

        let mut tex_bytes = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            tex_bytes.extend_from_slice(&tex_colors[i as usize]);
        }
        uploads.push((up_tex_id, tex_bytes));

        let mut buf_bytes = Vec::with_capacity(64);
        for _ in 0..4 {
            buf_bytes.extend_from_slice(&buf_floats[i as usize].to_le_bytes());
        }
        buf_bytes.resize(256, 0);
        uploads.push((buf_id, buf_bytes));

        resources.push(D3d12ExecResourceSpec {
            id: up_tex_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: tex_id,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        });
        resources.push(D3d12ExecResourceSpec {
            id: buf_id,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        });

        copy_cmds.push(D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: tex_id,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: up_tex_id,
            src_offset: 0,
            row_pitch: 16,
            width: 4,
            height: 4,
            depth: 1,
        });
        tex_array_slots.push((
            i as u32,
            D3d12ExecResolvedBinding::texture_srv_2d(tex_id, 0, 1),
        ));
        buf_array_slots.push((
            i as u32,
            D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: buf_id,
                offset: 0,
                size: 256,
            },
        ));
    }

    // Output UAV + readback buffer
    let uav_bytes = 4 * 16u64;
    resources.push(D3d12ExecResourceSpec {
        id: 400,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: uav_bytes,
            is_upload: false,
            is_readback: false,
        },
        placed_heap: None,
    });
    resources.push(D3d12ExecResourceSpec {
        id: 401,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: uav_bytes,
            is_upload: false,
            is_readback: true,
        },
        placed_heap: None,
    });

    let upload_refs: Vec<(u64, &[u8])> =
        uploads.iter().map(|(id, v)| (*id, v.as_slice())).collect();

    let mut cmds = copy_cmds;
    cmds.push(D3d12ExecCommand::Dispatch {
        pso_id: 2,
        bindings: vec![
            D3d12ExecBoundSlot {
                spirv_binding: al_shader::spirv_binding_for_uav(0),
                kind: 4,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 400,
                    offset: 0,
                    size: uav_bytes,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: al_shader::SPIRV_BINDING_BINDLESS_TEX_ARRAY,
                kind: 5,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::DescriptorArray(tex_array_slots),
            },
            D3d12ExecBoundSlot {
                spirv_binding: al_shader::SPIRV_BINDING_BINDLESS_BUF_ARRAY,
                kind: 6,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::DescriptorArray(buf_array_slots),
            },
            D3d12ExecBoundSlot {
                spirv_binding: al_shader::SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY,
                kind: 7,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::DescriptorArray(vec![(
                    0,
                    D3d12ExecResolvedBinding::Sampler {
                        filter: 0, // point filter
                        address_u: 3,
                        address_v: 3,
                        address_w: 3,
                        mip_lod_bias: 0.0,
                        max_anisotropy: 1,
                        comparison_func: 1,
                        border_color: 0,
                        custom_border_rgba: None,
                        min_lod: 0.0,
                        max_lod: 0.0,
                    },
                )]),
            },
        ],
        x: 1,
        y: 1,
        z: 1,
    });
    cmds.push(D3d12ExecCommand::CopyBufferRegion {
        dst_id: 401,
        dst_offset: 0,
        src_id: 400,
        src_offset: 0,
        num_bytes: uav_bytes,
    });

    let batch = exec
        .execute_batch(
            &resources,
            &upload_refs,
            &[(401, uav_bytes as usize)],
            &[],
            &[pso],
            &cmds,
            None,
        )
        .expect("execute live SM6.6 bindless heap compute batch");

    let (_, raw) = batch
        .readback_buffers
        .into_iter()
        .next()
        .expect("bindless readback buffer");
    assert_eq!(raw.len(), uav_bytes as usize);

    for i in 0..4usize {
        let base = i * 16;
        let out_r = f32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
        let out_g = f32::from_le_bytes(raw[base + 4..base + 8].try_into().unwrap());
        let out_b = f32::from_le_bytes(raw[base + 8..base + 12].try_into().unwrap());
        let out_buf = f32::from_le_bytes(raw[base + 12..base + 16].try_into().unwrap());

        let exp_r = f32::from(tex_colors[i][0]) / 255.0 + buf_floats[i];
        let exp_g = f32::from(tex_colors[i][1]) / 255.0;
        let exp_b = f32::from(tex_colors[i][2]) / 255.0;

        assert!(
            (out_r - exp_r).abs() < 0.01,
            "idx={i} out_r={out_r} expected={exp_r}"
        );
        assert!(
            (out_g - exp_g).abs() < 0.01,
            "idx={i} out_g={out_g} expected={exp_g}"
        );
        assert!(
            (out_b - exp_b).abs() < 0.01,
            "idx={i} out_b={out_b} expected={exp_b}"
        );
        assert!(
            (out_buf - buf_floats[i]).abs() < 1e-5,
            "idx={i} out_buf={out_buf} expected={}",
            buf_floats[i]
        );
    }

    eprintln!(
        "[sm66_bindless_gpu] device=`{}` verified 4 dynamic ResourceDescriptorHeap textures+buffers -> r=[{:.3},{:.3},{:.3},{:.3}] PASS",
        info.device_name,
        f32::from_le_bytes(raw[0..4].try_into().unwrap()),
        f32::from_le_bytes(raw[16..20].try_into().unwrap()),
        f32::from_le_bytes(raw[32..36].try_into().unwrap()),
        f32::from_le_bytes(raw[48..52].try_into().unwrap()),
    );
}

/// Builds an SM 6.6 Compute Shader DXIL container (`[numthreads(2, 1, 1)]`) that obtains an
/// `RWTexture2D<float4>` dynamically from `ResourceDescriptorHeap[tid.x]` (Set 0 binding 83,
/// non-uniform) and writes distinct RGBA float values into texel `(0, 0)` of each image.
fn build_sm66_rwtex2d_write_dxbc() -> Vec<u8> {
    const FUNC_CODE_INST_CMP2: u32 = 28;
    const FUNC_CODE_INST_VSELECT: u32 = 29;
    const DXIL_RP_FLAG_IS_UAV: i64 = 1 << 12;
    const DXOP_THREAD_ID: i64 = 93;
    const DXOP_CREATE_HANDLE_FROM_HEAP: i64 = 218;
    const DXOP_ANNOTATE_HANDLE: i64 = 216;
    const DXOP_TEXTURE_STORE: i64 = 67;

    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5: Handle
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "dx.types.ResourceProperties",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2]); // 6: ResourceProperties
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 8: threadId
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 9: createHandleFromHeap
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 6]); // 10: annotateHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 1, 1, 1, 1, 4]); // 11: textureStore
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: threadId
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: createHandleFromHeap
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: annotateHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: textureStore

    // Global constants (5..=9)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 5: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 6: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 7: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 8: i32 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 9: i32 4 (numthreads tag)
    w.end_subblock(4, mcb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.threadId.i32"),
        (2, "dx.op.createHandleFromHeap"),
        (3, "dx.op.annotateHandle"),
        (4, "dx.op.textureStore.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 5]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // md 2: {"cs", 6, 6}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 3
    w.write_unabbrev(4, METADATA_VALUE, &[7, 0]); // md 4: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // md 5: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // md 6: i32 2
    w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // md 7: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[7, 6, 6]); // md 8: {2, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[8, 9]); // md 9: props
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 0, 0, 10]); // md 10: entry point
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[10]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_op_tid = 10usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_THREAD_ID)]);
    let c_op_heap = 11usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_CREATE_HANDLE_FROM_HEAP)],
    );
    let c_op_ann = 12usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_ANNOTATE_HANDLE)],
    );
    let c_op_tstore = 13usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(DXOP_TEXTURE_STORE)],
    );
    let c_rp_rwtex_w0 = 14usize;
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_signed_vbr(2 | DXIL_RP_FLAG_IS_UAV)],
    );
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let c_b0 = 15usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_b1 = 16usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    let c_mask = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let c_f025 = 18usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.25f32.to_bits())]);
    let c_f05 = 19usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]);
    let c_f075 = 20usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.75f32.to_bits())]);
    let c_f1 = 21usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[6]); // ResourceProperties
    let c_rp_rwtex = 22usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_rp_rwtex_w0 as u64, 6]); // {2 | IS_UAV, 0}
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut cur = 23usize;
    // tid = threadId(93, 0)
    let tid = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 1), rel(cur, c_op_tid), rel(cur, 6)],
    );
    cur += 1;
    // raw_uav = createHandleFromHeap(218, tid, false, true)
    let raw_uav = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, c_op_heap),
            rel(cur, tid),
            rel(cur, c_b0),
            rel(cur, c_b1),
        ],
    );
    cur += 1;
    // h_uav = annotateHandle(216, raw_uav, c_rp_rwtex)
    let h_uav = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, c_op_ann),
            rel(cur, raw_uav),
            rel(cur, c_rp_rwtex),
        ],
    );
    cur += 1;
    // is0 = icmp eq tid, 0
    let is0 = cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(cur, tid), rel(cur, 6), 32]);
    cur += 1;
    // r = is0 ? 0.25 : 0.75
    let r = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(cur, c_f025), rel(cur, c_f075), rel(cur, is0)],
    );
    cur += 1;
    // b = is0 ? 0.75 : 0.25
    let b = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(cur, c_f075), rel(cur, c_f025), rel(cur, is0)],
    );
    cur += 1;
    // textureStore(67, h_uav, 0, 0, 0, r, 0.5, b, 1.0, 0xF)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, c_op_tstore),
            rel(cur, h_uav),
            rel(cur, 6),
            rel(cur, 6),
            rel(cur, 6),
            rel(cur, r),
            rel(cur, c_f05),
            rel(cur, b),
            rel(cur, c_f1),
            rel(cur, c_mask),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

/// Builds an SM 6.6 Compute Shader DXIL container (`[numthreads(2, 1, 1)]`) that samples
/// `ResourceDescriptorHeap[tid.x]` (`Texture2D`, binding 80, non-uniform) with
/// `SamplerDescriptorHeap[0]` (binding 82) and writes all 4 RGBA floats to `u0`.
fn build_sm66_heap_sample_to_buf_dxbc() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[15]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1: f32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4: i8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4]); // 5: Handle
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1, 1, 1, 1, 2]); // 6: ResRet.f32
    write_str_rec(
        &mut w,
        4,
        TYPE_CODE_STRUCT_NAME,
        "dx.types.ResourceProperties",
    );
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2]); // 7: ResourceProperties
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8: void ()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 9: threadId
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 4, 2, 2, 3]); // 10: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 2, 3, 3]); // 11: createHandleFromHeap
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 7]); // 12: annotateHandle
    w.write_unabbrev(
        4,
        TYPE_CODE_FUNCTION,
        &[0, 6, 2, 5, 5, 1, 1, 1, 1, 2, 2, 2, 1],
    ); // 13: sampleLevel
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 1, 1, 1, 1, 4, 2]); // 14: rawBufferStore.f32
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 1: threadId
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 2: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 3: createHandleFromHeap
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 4: annotateHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[13, 0, 1, 0]); // 5: sampleLevel
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[14, 0, 1, 0]); // 6: rawBufferStore.f32

    // Global constants (7..=11)
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 7: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 8: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 9: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 10: i32 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 11: i32 4
    w.end_subblock(4, mcb);

    let vst = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0u64, "main"),
        (1, "dx.op.threadId.i32"),
        (2, "dx.op.createHandle"),
        (3, "dx.op.createHandleFromHeap"),
        (4, "dx.op.annotateHandle"),
        (5, "dx.op.sampleLevel.f32"),
        (6, "dx.op.rawBufferStore.f32"),
    ] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, vst);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, 7]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // md 2: {"cs", 6, 6}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 3
    w.write_unabbrev(4, METADATA_VALUE, &[8, 0]); // md 4: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // md 5: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // md 6: i32 2
    w.write_unabbrev(4, METADATA_VALUE, &[2, 11]); // md 7: i32 4
    w.write_unabbrev(4, METADATA_NODE, &[7, 6, 6]); // md 8: {2, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[8, 9]); // md 9: props
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 0, 0, 10]); // md 10: entry point
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[10]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let c_op_create = 12usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(57)]);
    let c_op_heap = 13usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(218)]);
    let c_op_ann = 14usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(216)]);
    let c_op_sample = 15usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(62)]);
    let c_op_rbstore = 16usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(140)]);
    let c_op_tid = 17usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(93)]);
    let c_stride16 = 18usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(16)]);
    let c_rp_tex = 19usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]);
    let c_rp_smp = 20usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(14)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let c_b0 = 21usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
    let c_b1 = 22usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    let c_uav_cls = 23usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    let c_mask = 24usize;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    let c_f05 = 25usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]);
    let c_f0 = 26usize;
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[7]); // ResourceProperties
    let c_agg_tex = 27usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_rp_tex as u64, 8]);
    let c_agg_smp = 28usize;
    w.write_unabbrev(4, CST_CODE_AGGREGATE, &[c_rp_smp as u64, 8]);
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    let mut cur = 29usize;
    let tid = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 1), rel(cur, c_op_tid), rel(cur, 8)],
    );
    cur += 1;
    let uav = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 2),
            rel(cur, c_op_create),
            rel(cur, c_uav_cls),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, c_b0),
        ],
    );
    cur += 1;
    let raw_tex = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, c_op_heap),
            rel(cur, tid),
            rel(cur, c_b0),
            rel(cur, c_b1),
        ],
    );
    cur += 1;
    let h_tex = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, c_op_ann),
            rel(cur, raw_tex),
            rel(cur, c_agg_tex),
        ],
    );
    cur += 1;
    let raw_smp = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 3),
            rel(cur, c_op_heap),
            rel(cur, 8),
            rel(cur, c_b1),
            rel(cur, c_b0),
        ],
    );
    cur += 1;
    let h_smp = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 4),
            rel(cur, c_op_ann),
            rel(cur, raw_smp),
            rel(cur, c_agg_smp),
        ],
    );
    cur += 1;
    let smp_ret = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 5),
            rel(cur, c_op_sample),
            rel(cur, h_tex),
            rel(cur, h_smp),
            rel(cur, c_f05),
            rel(cur, c_f05),
            rel(cur, c_f0),
            rel(cur, c_f0),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, 8),
            rel(cur, c_f0),
        ],
    );
    cur += 1;
    let mut rgba = [0usize; 4];
    for (ch, slot) in rgba.iter_mut().enumerate() {
        *slot = cur;
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_EXTRACTVAL,
            &[rel(cur, smp_ret), ch as u64],
        );
        cur += 1;
    }
    let byte_off = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_BINOP,
        &[rel(cur, tid), rel(cur, c_stride16), 2], // MUL
    );
    cur += 1;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 6),
            rel(cur, c_op_rbstore),
            rel(cur, uav),
            rel(cur, byte_off),
            rel(cur, 8),
            rel(cur, rgba[0]),
            rel(cur, rgba[1]),
            rel(cur, rgba[2]),
            rel(cur, rgba[3]),
            rel(cur, c_mask),
            rel(cur, 11), // align 4
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bitcode = w.finish();
    let dxil_chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil_chunk)])
}

#[test]
fn e2e_sm66_resource_descriptor_heap_rwtexture2d_write_then_sample_live() {
    let Ok(dev) = VulkanDevice::new_best_hardware(None) else {
        eprintln!("[sm66_rwtex2d_gpu] skipped: no Vulkan device available");
        return;
    };
    let info = dev.adapter_info().clone();
    if !info.capabilities.descriptor_indexing
        || !info.capabilities.runtime_descriptor_array
        || !info.capabilities.partially_bound
    {
        eprintln!(
            "[sm66_rwtex2d_gpu] skipped: `{}` lacks required descriptor indexing features",
            info.device_name
        );
        return;
    }

    let write_dxbc = build_sm66_rwtex2d_write_dxbc();
    let sample_dxbc = build_sm66_heap_sample_to_buf_dxbc();
    let (_, write_spv, _) = compile_shader_container_to_spirv(
        &write_dxbc,
        "sm66_rwtex2d_write_cs",
        WaveTarget::Wave32,
        None,
        (info.vendor_id, info.device_id, info.driver_version),
        None,
    )
    .expect("compile SM 6.6 RWTexture2D heap writer DXIL");
    let (_, sample_spv, _) = compile_shader_container_to_spirv(
        &sample_dxbc,
        "sm66_heap_sample_cs",
        WaveTarget::Wave32,
        None,
        (info.vendor_id, info.device_id, info.driver_version),
        None,
    )
    .expect("compile SM 6.6 Texture2D+Sampler heap reader DXIL");

    assert!(
        write_spv
            .bindings
            .iter()
            .any(|b| b.spirv_binding == al_shader::SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY),
        "writer must reflect binding 83 (SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY), got {:?}",
        write_spv.bindings
    );
    assert!(
        sample_spv
            .bindings
            .iter()
            .any(|b| b.spirv_binding == al_shader::SPIRV_BINDING_BINDLESS_TEX_ARRAY),
        "reader must reflect binding 80 (SPIRV_BINDING_BINDLESS_TEX_ARRAY), got {:?}",
        sample_spv.bindings
    );
    assert!(
        sample_spv
            .bindings
            .iter()
            .any(|b| b.spirv_binding == al_shader::SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY),
        "reader must reflect binding 82 (SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY), got {:?}",
        sample_spv.bindings
    );

    const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
    let out_bytes = 32u64; // 2 * vec4<f32>
    let resources = vec![
        D3d12ExecResourceSpec {
            id: 500,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 1,
                height: 1,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 501,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 1,
                height: 1,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 510,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: out_bytes,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 511,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: out_bytes,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let psos = vec![
        D3d12ExecComputePsoSpec {
            id: 28701,
            cs_spirv: write_spv.spirv.words,
            bindings: to_exec_bindings(&write_spv.bindings),
        },
        D3d12ExecComputePsoSpec {
            id: 28702,
            cs_spirv: sample_spv.spirv.words,
            bindings: to_exec_bindings(&sample_spv.bindings),
        },
    ];

    let cmds = vec![
        // Pass 1: SM 6.6 ResourceDescriptorHeap RWTexture2D write (binding 83, non-uniform).
        D3d12ExecCommand::Dispatch {
            pso_id: 28701,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: al_shader::SPIRV_BINDING_BINDLESS_STORAGE_IMG_ARRAY,
                kind: 10,
                stages: 0x20,
                payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
                    (
                        0,
                        D3d12ExecResolvedBinding::StorageImage {
                            resource_id: 500,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: 4, // TEXTURE2D
                        },
                    ),
                    (
                        1,
                        D3d12ExecResolvedBinding::StorageImage {
                            resource_id: 501,
                            mip_slice: 0,
                            first_array_slice: 0,
                            array_size: 1,
                            view_dimension: 4,
                        },
                    ),
                ]),
            }],
            x: 1,
            y: 1,
            z: 1,
        },
        // Pass 2: SM 6.6 ResourceDescriptorHeap Texture2D (binding 80) + SamplerDescriptorHeap (binding 82).
        D3d12ExecCommand::Dispatch {
            pso_id: 28702,
            bindings: vec![
                D3d12ExecBoundSlot {
                    spirv_binding: al_shader::spirv_binding_for_uav(0),
                    kind: 4,
                    stages: 0x20,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: 510,
                        offset: 0,
                        size: out_bytes,
                    },
                },
                D3d12ExecBoundSlot {
                    spirv_binding: al_shader::SPIRV_BINDING_BINDLESS_TEX_ARRAY,
                    kind: 5,
                    stages: 0x20,
                    payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
                        (0, D3d12ExecResolvedBinding::texture_srv_2d(500, 0, 1)),
                        (1, D3d12ExecResolvedBinding::texture_srv_2d(501, 0, 1)),
                    ]),
                },
                D3d12ExecBoundSlot {
                    spirv_binding: al_shader::SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY,
                    kind: 7,
                    stages: 0x20,
                    payload: D3d12ExecResolvedBinding::DescriptorArray(vec![(
                        0,
                        D3d12ExecResolvedBinding::Sampler {
                            filter: 0, // point filter so texel (0,0) samples cleanly
                            address_u: 3,
                            address_v: 3,
                            address_w: 3,
                            mip_lod_bias: 0.0,
                            max_anisotropy: 1,
                            comparison_func: 1,
                            border_color: 0,
                            custom_border_rgba: None,
                            min_lod: 0.0,
                            max_lod: 0.0,
                        },
                    )]),
                },
            ],
            x: 1,
            y: 1,
            z: 1,
        },
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 511,
            dst_offset: 0,
            src_id: 510,
            src_offset: 0,
            num_bytes: out_bytes,
        },
    ];

    let mut exec = D3d12VkExecutor::new(dev).expect("executor init");
    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(511, out_bytes as usize)],
            &[],
            &psos,
            &cmds,
            None,
        )
        .expect("execute SM 6.6 RWTexture2D write -> Texture2D sample batch");

    let (_, raw) = batch
        .readback_buffers
        .into_iter()
        .next()
        .expect("readback buffer");
    assert_eq!(raw.len(), out_bytes as usize);
    let read_vec4 = |idx: usize| -> [f32; 4] {
        let base = idx * 16;
        [
            f32::from_le_bytes(raw[base..base + 4].try_into().unwrap()),
            f32::from_le_bytes(raw[base + 4..base + 8].try_into().unwrap()),
            f32::from_le_bytes(raw[base + 8..base + 12].try_into().unwrap()),
            f32::from_le_bytes(raw[base + 12..base + 16].try_into().unwrap()),
        ]
    };
    let p0 = read_vec4(0);
    let p1 = read_vec4(1);
    eprintln!(
        "[sm66_rwtex2d_gpu] device=`{}` p0={p0:?} p1={p1:?}",
        info.device_name
    );
    assert_eq!(p0, [0.25, 0.5, 0.75, 1.0], "slot 0 RGBA mismatch: {p0:?}");
    assert_eq!(p1, [0.75, 0.5, 0.25, 1.0], "slot 1 RGBA mismatch: {p1:?}");
}
