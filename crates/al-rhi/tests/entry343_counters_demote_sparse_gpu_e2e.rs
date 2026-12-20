//! Live Vulkan GPU end-to-end tests for Entry #343 covering Entry #340 `al-shader` lowering:
//! 1. SM5 `AppendStructuredBuffer` / `ConsumeStructuredBuffer` (`IMM_ATOMIC_ALLOC` and
//!    `IMM_ATOMIC_CONSUME`) via hidden UAV counter bindings (`spirv_binding_for_uav_counter` = 84,
//!    `DxbcBindingKind::UavCounter` -> exec kind `9`), compiled through `al-shader` (with `spv_opt`
//!    enabled) and executed live on GPU asserting exact post-increment / pre-decrement counter
//!    values and written/consumed elements.
//! 2. DXIL Fragment shader using `IsHelperLane` (`OpIsHelperInvocationEXT`) + `discard`
//!    (`OpDemoteToHelperInvocation`) + quad derivative (`ddx` coarse and `QuadReadAcrossX` /
//!    `OpGroupNonUniformQuadSwap`), compiled through `al-shader` (with `spv_opt` enabled) and
//!    executed live on GPU asserting exact pixel output on surviving even pixels and untouched
//!    clear sentinels on demoted odd pixels.
//! 3. DXIL shader using `CheckAccessFullyMapped` (`OpImageSparseFetch` +
//!    `OpImageSparseTexelsResident`) against a live sparse/tiled 2D image with 1 bound tile and
//!    1 unbound tile via `vkQueueBindSparse`, verifying exact resident (`1`) vs non-resident (`0`)
//!    readback on GPU (plus dynamic flip after rebinding!).
//!
//! Runs on both native RTX 4060 Ti and WSL Mesa Lavapipe.
//! Gracefully skips on headless CI runners without Vulkan or when an adapter lacks the required
//! feature (`shaderDemoteToHelperInvocation`, `sparseResidencyImage2D`, or
//! `shaderResourceResidency`).

use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ExecTileCoordinate,
    D3d12ExecTileRange, D3d12ExecTileRangeFlag, D3d12ExecTileRegion, D3d12VkExecutor,
    D3D12_STANDARD_TILE_SIZE_BYTES,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::{
    build_dxbc_container, spirv_binding_for_uav_counter, wrap_bitcode_as_dxil_chunk, BitcodeWriter,
    DxbcBindingKind, DxbcProgramStage, DxbcSpirvBinding, WaveTarget,
};

// LLVM 3.7 bitcode constants (https://llvm.org/docs/BitCodeFormat.html)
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
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_UNDEF: u32 = 2;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;

// DXIL opcodes
const DXOP_LOAD_INPUT: u32 = 4;
const DXOP_STORE_OUTPUT: u32 = 5;
const DXOP_CREATE_HANDLE: u32 = 57;
const DXOP_TEXTURE_LOAD: u32 = 66;
const DXOP_CHECK_ACCESS_FULLY_MAPPED: u32 = 71;
const DXOP_DISCARD: u32 = 82;
const DXOP_DERIV_COARSE_X: u32 = 83;
const DXOP_THREAD_ID: u32 = 93;
const DXOP_QUAD_OP: u32 = 123;
const DXOP_RAW_BUFFER_STORE: u32 = 140;
const DXOP_IS_HELPER_LANE: u32 = 221;

// DXGI formats
const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;

// SPIR-V opcodes & constants
const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;
const OP_CAPABILITY: u16 = 17;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_DPDX_COARSE: u16 = 207;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;

const CAP_SHADER: u32 = 1;
const EXEC_MODEL_VERTEX: u32 = 0;
const SC_OUTPUT: u32 = 3;
const DEC_BUILTIN: u32 = 11;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const SC_INPUT: u32 = 1;

fn open_live_device() -> Option<VulkanDevice> {
    match VulkanDevice::new_best_hardware(None) {
        Ok(d) => Some(d),
        Err(err) => {
            eprintln!("[entry343] skipping live GPU test (no Vulkan adapter: {err})");
            None
        }
    }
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

fn to_binding_specs(bindings: &[DxbcSpirvBinding]) -> Vec<D3d12ExecShaderBindingSpec> {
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

fn decode_spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    assert!(words.len() >= 5, "SPIR-V too short");
    assert_eq!(words[0], SPV_MAGIC, "bad SPIR-V magic");
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let hdr = words[i];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len(), "truncated SPIR-V inst");
        out.push((op, words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    out
}

fn count_op(insts: &[(u16, Vec<u32>)], target: u16) -> usize {
    insts.iter().filter(|(op, _)| *op == target).count()
}

fn encode_svbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev_w: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev_w, code, &ops);
}

fn write_metadata_header(w: &mut BitcodeWriter) {
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(3, bi);
}

/// Builds a fullscreen triangle vertex shader in raw SPIR-V 1.5 using `SV_VertexID` (0, 1, 2):
///   v0: (-1, -1, 0, 1)
///   v1: ( 3, -1, 0, 1)
///   v2: (-1,  3, 0, 1)
/// Covers the entire viewport cleanly with zero vertex buffer required.
fn build_fullscreen_triangle_vs_spirv() -> Vec<u32> {
    let mut next_id = 1u32;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };
    let mut caps = Vec::new();
    let mut eps = Vec::new();
    let mut decs = Vec::new();
    let mut types = Vec::new();
    let mut body = Vec::new();

    let emit = |buf: &mut Vec<u32>, op: u16, ops: &[u32]| {
        buf.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        buf.extend_from_slice(ops);
    };

    emit(&mut caps, OP_CAPABILITY, &[CAP_SHADER]);

    let t_void = alloc();
    let t_fn = alloc();
    let t_u32 = alloc();
    let t_i32 = alloc();
    let t_f32 = alloc();
    let t_v4f = alloc();
    let t_p_in_u32 = alloc();
    let t_p_out_v4f = alloc();
    let t_p_fn_v4f = alloc();
    let t_arr_v4f = alloc();
    let t_p_fn_arr = alloc();
    let c_3 = alloc();
    let c_0 = alloc();
    let c_m1 = alloc();
    let c_1 = alloc();
    let c_3f = alloc();
    let c_0f = alloc();
    let c_p0 = alloc();
    let c_p1 = alloc();
    let c_p2 = alloc();
    let c_arr = alloc();
    let v_vid = alloc();
    let v_pos = alloc();
    let fn_main = alloc();
    let lbl = alloc();
    let var_arr = alloc();
    let vid_val = alloc();
    let vid_i = alloc();
    let ptr_p = alloc();
    let p_val = alloc();

    let c_main = 0x6E69_616D_u32;
    emit(
        &mut eps,
        15,
        &[EXEC_MODEL_VERTEX, fn_main, c_main, 0, v_vid, v_pos],
    );
    emit(&mut decs, 71, &[v_vid, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
    emit(&mut decs, 71, &[v_pos, DEC_BUILTIN, BUILTIN_POSITION]);

    emit(&mut types, 19, &[t_void]);
    emit(&mut types, 33, &[t_fn, t_void]);
    emit(&mut types, 21, &[t_u32, 32, 0]);
    emit(&mut types, 21, &[t_i32, 32, 1]);
    emit(&mut types, 22, &[t_f32, 32]);
    emit(&mut types, 23, &[t_v4f, t_f32, 4]);
    emit(&mut types, 32, &[t_p_in_u32, SC_INPUT, t_u32]);
    emit(&mut types, 32, &[t_p_out_v4f, SC_OUTPUT, t_v4f]);
    emit(&mut types, 32, &[t_p_fn_v4f, 7, t_v4f]); // Function storage class = 7
    emit(&mut types, 43, &[t_u32, c_3, 3]);
    emit(&mut types, 43, &[t_i32, c_0, 0]);
    emit(&mut types, 28, &[t_arr_v4f, t_v4f, c_3]);
    emit(&mut types, 32, &[t_p_fn_arr, 7, t_arr_v4f]);
    emit(&mut types, 43, &[t_f32, c_m1, (-1.0f32).to_bits()]);
    emit(&mut types, 43, &[t_f32, c_1, 1.0f32.to_bits()]);
    emit(&mut types, 43, &[t_f32, c_3f, 3.0f32.to_bits()]);
    emit(&mut types, 43, &[t_f32, c_0f, 0.0f32.to_bits()]);
    emit(&mut types, 44, &[t_v4f, c_p0, c_m1, c_m1, c_0f, c_1]);
    emit(&mut types, 44, &[t_v4f, c_p1, c_3f, c_m1, c_0f, c_1]);
    emit(&mut types, 44, &[t_v4f, c_p2, c_m1, c_3f, c_0f, c_1]);
    emit(&mut types, 44, &[t_arr_v4f, c_arr, c_p0, c_p1, c_p2]);
    emit(&mut types, 59, &[t_p_in_u32, v_vid, SC_INPUT]);
    emit(&mut types, 59, &[t_p_out_v4f, v_pos, SC_OUTPUT]);

    emit(&mut body, 54, &[t_void, fn_main, 0, t_fn]);
    emit(&mut body, 248, &[lbl]);
    emit(&mut body, 59, &[t_p_fn_arr, var_arr, 7, c_arr]);
    emit(&mut body, 61, &[t_u32, vid_val, v_vid]);
    emit(&mut body, 124, &[t_i32, vid_i, vid_val]); // OpBitcast
    emit(&mut body, 65, &[t_p_fn_v4f, ptr_p, var_arr, vid_i]);
    emit(&mut body, 61, &[t_v4f, p_val, ptr_p]);
    emit(&mut body, 62, &[v_pos, p_val]);
    emit(&mut body, 253, &[]);
    emit(&mut body, 56, &[]);

    let mut out = vec![SPV_MAGIC, SPV_VERSION_1_5, 0, next_id, 0];
    out.extend_from_slice(&caps);
    emit(&mut out, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
    out.extend_from_slice(&eps);
    out.extend_from_slice(&decs);
    out.extend_from_slice(&types);
    out.extend_from_slice(&body);
    out
}

/// Helper to build a minimal SM5 `cs_5_0` Append (`imm_atomic_alloc`) shader:
/// `numthreads(8, 1, 1)`:
///   r0.x = imm_atomic_alloc u0   (post-increment: returns old counter value)
///   r1.x = vThreadID.x + 100
///   store_structured u0, r0.x, l(0), r1.x
///   store_structured u1, vThreadID.x, l(0), r0.x
fn build_sm5_append_cs() -> Vec<u8> {
    let words: Vec<u32> = vec![
        0x0005_0050, // cs_5_0
        0,           // length placeholder
        0x0400_009B, // dcl_thread_group 8, 1, 1
        8,
        1,
        1,
        0x0200_005F, // dcl_input vThreadID.x
        0x0002_0012,
        0x0400_009E, // dcl_uav_structured u0, 4
        0x0011_E000,
        0,
        4,
        0x0400_009E, // dcl_uav_structured u1, 4
        0x0011_E000,
        1,
        4,
        0x0200_0068, // dcl_temps 2
        2,
        // imm_atomic_alloc r0.x, u0
        0x0500_00B2,
        0x0010_0012,
        0,
        0x0011_E000,
        0,
        // iadd r1.x, vThreadID.x, l(100)
        0x0600_001E,
        0x0010_0012,
        1,
        0x0002_000A,
        0x0000_4001,
        100,
        // store_structured u0.x, r0.x, l(0), r1.x
        0x0900_00A8,
        0x0011_E012,
        0,
        0x0010_000A,
        0,
        0x0000_4001,
        0,
        0x0010_000A,
        1,
        // store_structured u1.x, vThreadID.x, l(0), r0.x
        0x0800_00A8,
        0x0011_E012,
        1,
        0x0002_000A,
        0x0000_4001,
        0,
        0x0010_000A,
        0,
        // ret
        0x0100_003E,
    ];
    let mut patched = words;
    patched[1] = patched.len() as u32;
    let mut shex = Vec::with_capacity(patched.len() * 4);
    for w in patched {
        shex.extend_from_slice(&w.to_le_bytes());
    }
    build_dxbc_container(&[(b"SHEX", &shex)])
}

/// Helper to build a minimal SM5 `cs_5_0` Consume (`imm_atomic_consume`) shader:
/// `numthreads(4, 1, 1)`:
///   r0.x = imm_atomic_consume u0 (pre-decrement: returns old - 1)
///   ld_structured r1.x, r0.x, l(0), u0
///   store_structured u1, vThreadID.x, l(0), r0.x   (consumed index)
///   store_structured u2, vThreadID.x, l(0), r1.x   (consumed payload)
fn build_sm5_consume_cs() -> Vec<u8> {
    let words: Vec<u32> = vec![
        0x0005_0050, // cs_5_0
        0,           // length placeholder
        0x0400_009B, // dcl_thread_group 4, 1, 1
        4,
        1,
        1,
        0x0200_005F, // dcl_input vThreadID.x
        0x0002_0012,
        0x0400_009E, // dcl_uav_structured u0, 4
        0x0011_E000,
        0,
        4,
        0x0400_009E, // dcl_uav_structured u1, 4
        0x0011_E000,
        1,
        4,
        0x0400_009E, // dcl_uav_structured u2, 4
        0x0011_E000,
        2,
        4,
        0x0200_0068, // dcl_temps 2
        2,
        // imm_atomic_consume r0.x, u0
        0x0500_00B3,
        0x0010_0012,
        0,
        0x0011_E000,
        0,
        // ld_structured r1.x, r0.x, l(0), u0.xxxx
        0x0900_00A7,
        0x0010_0012,
        1,
        0x0010_000A,
        0,
        0x0000_4001,
        0,
        0x0011_E00A,
        0,
        // store_structured u1.x, vThreadID.x, l(0), r0.x
        0x0800_00A8,
        0x0011_E012,
        1,
        0x0002_000A,
        0x0000_4001,
        0,
        0x0010_000A,
        0,
        // store_structured u2.x, vThreadID.x, l(0), r1.x
        0x0800_00A8,
        0x0011_E012,
        2,
        0x0002_000A,
        0x0000_4001,
        0,
        0x0010_000A,
        1,
        // ret
        0x0100_003E,
    ];
    let mut patched = words;
    patched[1] = patched.len() as u32;
    let mut shex = Vec::with_capacity(patched.len() * 4);
    for w in patched {
        shex.extend_from_slice(&w.to_le_bytes());
    }
    build_dxbc_container(&[(b"SHEX", &shex)])
}

/// Builds a DXIL `ps_6_0` shader exercising:
/// - `h_before = isHelperLane()` (false for active pixels)
/// - `is_odd = (int(floor(SV_Position.x)) & 1) != 0`
/// - `discard(is_odd)` -> `OpDemoteToHelperInvocation` (keeps helper lane alive in quad!)
/// - `h_after = isHelperLane()` (false on even pixels, true on demoted odd pixels!)
/// - `my_tag = h_after ? 77.0 : 10.0`
/// - `peer_tag = quadOp(my_tag, 0 /* ReadAcrossX */)` -> even pixels read 77.0 from demoted odd neighbor!
/// - `dx = derivCoarseX(my_tag)` -> 77.0 - 10.0 = 67.0 on even pixels!
/// - Output `(h_before ? 1.0 : 0.0, h_after ? 1.0 : 0.0, peer_tag, dx)`
fn build_dxil_demote_helper_quad_ps() -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_metadata_header(&mut w);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4: f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 5: main()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 1, 1, 3, 1]); // 6: loadInput.f32(op, sig, row, col, gs)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1]); // 7: isHelperLane(op) -> i1
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 2]); // 8: discard(op, cond)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 4, 1]); // 9: quadOp.f32(op, val, dir)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 4, 1, 4]); // 10: derivCoarseX.f32(op, val)
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 1, 1, 3, 4]); // 11: storeOutput.f32(op, sig, row, col, val)
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[5, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[6, 0, 1, 0]); // 1: loadInput
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 1, 0]); // 2: isHelperLane
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 3: discard
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 4: quadOp
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 5: derivCoarseX
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 6: storeOutput

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 7: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(1)]); // 8: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(2)]); // 9: i32 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(3)]); // 10: i32 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(4)]); // 11: i32 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(6)]); // 12: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(9)]); // 13: i32 9 (f32 comp type)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(16)]); // 14: i32 16 (Target)
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "main"),
        (1, "dx.op.loadInput.f32"),
        (2, "dx.op.isHelperLane"),
        (3, "dx.op.discard"),
        (4, "dx.op.quadOp.f32"),
        (5, "dx.op.derivCoarseX.f32"),
        (6, "dx.op.storeOutput.f32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    // Metadata (1-based IDs; METADATA_NAME / METADATA_NAMED_NODE do not consume IDs)
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "ps"); // md 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 12]); // md 2: i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // md 3: i32 0
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 4: !{"ps", 6, 0}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[4]);
    w.write_unabbrev(4, METADATA_NODE, &[2, 3]); // md 5: !{i32 6, i32 0}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.version");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[5]);
    w.write_unabbrev(4, METADATA_VALUE, &[5, 0]); // md 6: ptr @main
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 7
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 8: i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // md 9: i32 2
    w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // md 10: i32 3
    w.write_unabbrev(4, METADATA_VALUE, &[1, 11]); // md 11: i32 4
    w.write_unabbrev(4, METADATA_VALUE, &[1, 13]); // md 12: i32 9
    w.write_unabbrev(4, METADATA_VALUE, &[1, 14]); // md 13: i32 16
    write_str_rec(&mut w, 4, METADATA_STRING, "SV_Position"); // md 14
    write_str_rec(&mut w, 4, METADATA_STRING, "SV_Target"); // md 15
    w.write_unabbrev(4, METADATA_NODE, &[3]); // md 16: !{0}
                                              // md 17: input sig elem 0: SV_Position (sys_val=3, comp=9 f32, rows=1, cols=4, start_row=0, start_col=0)
    w.write_unabbrev(4, METADATA_NODE, &[3, 14, 12, 10, 16, 9, 8, 11, 3, 3]);
    // md 18: output sig elem 0: SV_Target (sys_val=16, comp=9 f32, rows=1, cols=4, start_row=0, start_col=0)
    w.write_unabbrev(4, METADATA_NODE, &[3, 15, 12, 13, 16, 3, 8, 11, 3, 3]);
    w.write_unabbrev(4, METADATA_NODE, &[17]); // md 19: inputs list
    w.write_unabbrev(4, METADATA_NODE, &[18]); // md 20: outputs list
    w.write_unabbrev(4, METADATA_NODE, &[19, 20, 0]); // md 21: sigs {in, out, prim}
    w.write_unabbrev(4, METADATA_NODE, &[6, 7, 21, 0, 0]); // md 22 (0-based idx 21): entry point
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[21]); // 0-based index of md 22
    w.end_subblock(4, mdb);

    // Function body
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(DXOP_LOAD_INPUT as i64)]); // 15
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_svbr(DXOP_IS_HELPER_LANE as i64)],
    ); // 16
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(DXOP_DISCARD as i64)]); // 17
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(DXOP_QUAD_OP as i64)]); // 18
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_svbr(DXOP_DERIV_COARSE_X as i64)],
    ); // 19
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_svbr(DXOP_STORE_OUTPUT as i64)],
    ); // 20
    w.write_unabbrev(4, CST_CODE_UNDEF, &[]); // 21: undef i32
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 22: i8 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(1)]); // 23: i8 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(2)]); // 24: i8 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(3)]); // 25: i8 3
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.0f32.to_bits())]); // 26: 0.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(1.0f32.to_bits())]); // 27: 1.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(10.0f32.to_bits())]); // 28: 10.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(77.0f32.to_bits())]); // 29: 77.0
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 30: pos_x = loadInput.f32(4, 0, 0, i8 0, undef)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(30, 1),
            rel(30, 15),
            rel(30, 7),
            rel(30, 7),
            rel(30, 22),
            rel(30, 21),
        ],
    );
    // 31: xi = fptosi f32 pos_x to i32 (LLVM bitcode cast op 4 = FPToSI)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(31, 30), 1, 4]);
    // 32: odd_bit = and i32 xi, 1 (LLVM bitcode binop 10 = And)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(32, 31), rel(32, 8), 10]);
    // 33: is_odd = icmp ne odd_bit, 0 (pred 33 = ICMP_NE)
    w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(33, 32), rel(33, 7), 33]);
    // 34: h_before = isHelperLane(221)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(34, 2), rel(34, 16)]);
    // void call: discard(82, is_odd) -> does NOT consume value ID in LLVM 3.7 bitcode
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(35, 3), rel(35, 17), rel(35, 33)],
    );
    // 35: h_after = isHelperLane(221)
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &[0, 0, rel(35, 2), rel(35, 16)]);
    // 36: my_tag = select h_after, 77.0, 10.0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(36, 29), rel(36, 28), rel(36, 35)],
    );
    // 37: peer_tag = quadOp(123, my_tag, 0 /* Horizontal X */)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(37, 4), rel(37, 18), rel(37, 36), rel(37, 7)],
    );
    // 38: dx = derivCoarseX(83, my_tag)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(38, 5), rel(38, 19), rel(38, 36)],
    );
    // 39: hb_f = select h_before, 1.0, 0.0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(39, 27), rel(39, 26), rel(39, 34)],
    );
    // 40: ha_f = select h_after, 1.0, 0.0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(40, 27), rel(40, 26), rel(40, 35)],
    );
    // storeOutput(5, 0, 0, col, val) for col 0..3 (void calls, no value IDs)
    for (col_id, val_id) in [(22usize, 39usize), (23, 40), (24, 37), (25, 38)] {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[
                0,
                0,
                rel(41, 6),
                rel(41, 20),
                rel(41, 7),
                rel(41, 7),
                rel(41, col_id),
                rel(41, val_id),
            ],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bc = w.finish();
    let dxil = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, &bc); // ps_6_0
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

/// Builds a DXIL `cs_6_0` shader that fetches from sparse `Texture2D<float4> t0` at
/// `(tid.x * tile_w + 4, 4)` using `dx.op.textureLoad.f32` (`OpImageSparseFetch`), checks
/// residency via `dx.op.checkAccessFullyMapped` (`OpImageSparseTexelsResident`), and stores:
///   u0[tid.x * 8 + 0] = resident ? 1 : 0
///   u0[tid.x * 8 + 4] = int(texel.r * 255.0 + 0.5)
fn build_dxil_sparse_fetch_cs(tile_w: u32) -> Vec<u8> {
    let mut w = BitcodeWriter::new();
    write_metadata_header(&mut w);
    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    // Types
    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[14]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0: void
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 1: i32
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 2: i1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 3: i8
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 4: f32
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 1]); // 5: Handle
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.f32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 4, 4, 4, 4, 1]); // 6: ResRet.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7: main()
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 1, 1, 3]); // 8: threadId(op, comp) -> i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 1, 3, 1, 1, 2]); // 9: createHandle
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 1, 5, 1, 1, 1, 1, 1, 1, 1]); // 10: textureLoad.f32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 1, 1]); // 11: checkAccessFullyMapped
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 3, 1]); // 12: rawBufferStore.i32
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 13: unused placeholder
    w.end_subblock(4, tb);

    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[7, 0, 0, 0]); // 0: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[8, 0, 1, 0]); // 1: threadId
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[9, 0, 1, 0]); // 2: createHandle
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[10, 0, 1, 0]); // 3: textureLoad.f32
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 1, 0]); // 4: checkAccessFullyMapped
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 5: rawBufferStore.i32

    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(6)]); // 6: i32 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(2)]); // 7: i32 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(1)]); // 8: i32 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 9: i32 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(4)]); // 10: i32 4 (kDxilNumThreadsTag)
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [
        (0usize, "main"),
        (1, "dx.op.threadId"),
        (2, "dx.op.createHandle"),
        (3, "dx.op.textureLoad.f32"),
        (4, "dx.op.checkAccessFullyMapped"),
        (5, "dx.op.rawBufferStore.i32"),
    ] {
        let mut ops = vec![vid as u64];
        ops.extend(name.bytes().map(u64::from));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    // Metadata with numthreads = (2, 1, 1) (1-based refs in METADATA_NODE, 0-based in METADATA_NAMED_NODE)
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 1 (idx 0)
    w.write_unabbrev(4, METADATA_VALUE, &[1, 6]); // md 2 (idx 1): i32 6
    w.write_unabbrev(4, METADATA_VALUE, &[1, 9]); // md 3 (idx 2): i32 0
    w.write_unabbrev(4, METADATA_VALUE, &[1, 8]); // md 4 (idx 3): i32 1
    w.write_unabbrev(4, METADATA_VALUE, &[1, 7]); // md 5 (idx 4): i32 2
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 6 (idx 5): !{"cs", 6, 0}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[5]);
    w.write_unabbrev(4, METADATA_NODE, &[2, 3]); // md 7 (idx 6): !{6, 0}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.version");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[6]);
    w.write_unabbrev(4, METADATA_VALUE, &[7, 0]); // md 8 (idx 7): ptr @main
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 9 (idx 8)
    w.write_unabbrev(4, METADATA_VALUE, &[1, 10]); // md 10 (idx 9): i32 4 (kDxilNumThreadsTag)
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 4]); // md 11 (idx 10): numthreads !{2, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[10, 11]); // md 12 (idx 11): props !{4, !{2, 1, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[8, 9, 0, 0, 12]); // md 13 (idx 12): entry point
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[12]);
    w.end_subblock(4, mdb);

    // Function body (all value IDs shifted +1 because constant 10 = i32 4 was added)
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(DXOP_THREAD_ID as i64)]); // 11
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_svbr(DXOP_CREATE_HANDLE as i64)],
    ); // 12
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_svbr(DXOP_TEXTURE_LOAD as i64)],
    ); // 13
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_svbr(DXOP_CHECK_ACCESS_FULLY_MAPPED as i64)],
    ); // 14
    w.write_unabbrev(
        4,
        CST_CODE_INTEGER,
        &[encode_svbr(DXOP_RAW_BUFFER_STORE as i64)],
    ); // 15
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(i64::from(tile_w))]); // 16: tile_w
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(4)]); // 17: offset 4
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(8)]); // 18: stride 8 bytes
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 19: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(1)]); // 20: 1
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 21: i1 0
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(0)]); // 22: i8 0 (SRV)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_svbr(1)]); // 23: i8 1 (UAV / mask 1)
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(255.0f32.to_bits())]); // 24: 255.0
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(0.5f32.to_bits())]); // 25: 0.5
    w.end_subblock(4, fcb);

    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // 26: tid_x = threadId(93, i8 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(26, 1), rel(26, 11), rel(26, 22)],
    );
    // 27: tex_h = createHandle(57, SRV=0, range=0, idx=0, nu=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(27, 2),
            rel(27, 12),
            rel(27, 22),
            rel(27, 19),
            rel(27, 19),
            rel(27, 21),
        ],
    );
    // 28: uav_h = createHandle(57, UAV=1, range=0, idx=0, nu=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(28, 2),
            rel(28, 12),
            rel(28, 23),
            rel(28, 19),
            rel(28, 19),
            rel(28, 21),
        ],
    );
    // 29: tile_off = mul tid_x, tile_w (binop 2 = Mul)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(29, 26), rel(29, 16), 2]);
    // 30: coord_x = add tile_off, 4 (binop 0 = Add)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(30, 29), rel(30, 17), 0]);
    // 31: res = textureLoad.f32(66, tex_h, mip=0, coord_x, coord_y=4, 0, 0, 0, 0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(31, 3),
            rel(31, 13),
            rel(31, 27),
            rel(31, 19),
            rel(31, 30),
            rel(31, 17),
            rel(31, 19),
            rel(31, 19),
            rel(31, 19),
            rel(31, 19),
        ],
    );
    // 32: r_val = extractvalue res, 0
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(32, 31), 0]);
    // 33: status = extractvalue res, 4
    w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(33, 31), 4]);
    // 34: mapped = checkAccessFullyMapped(71, status)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(34, 4), rel(34, 14), rel(34, 33)],
    );
    // 35: mapped_u = select mapped, 1, 0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_VSELECT,
        &[rel(35, 20), rel(35, 19), rel(35, 34)],
    );
    // 36: r_scaled = fmul r_val, 255.0 (LLVM bitcode binop 2 = FMul)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(36, 32), rel(36, 24), 2]);
    // 37: r_rounded = fadd r_scaled, 0.5 (LLVM bitcode binop 0 = FAdd)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(37, 36), rel(37, 25), 0]);
    // 38: r_u8 = fptoui r_rounded to i32 (LLVM bitcode cast op 3 = FPToUI)
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(38, 37), 1, 3]);
    // 39: base_off = mul tid_x, 8 (binop 2 = Mul)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(39, 26), rel(39, 18), 2]);
    // 40: val_off = add base_off, 4 (binop 0 = Add)
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(40, 39), rel(40, 17), 0]);
    // rawBufferStore(140, uav_h, base_off, 0, mapped_u, 0, 0, 0, mask=1, align=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(41, 5),
            rel(41, 15),
            rel(41, 28),
            rel(41, 39),
            rel(41, 19),
            rel(41, 35),
            rel(41, 19),
            rel(41, 19),
            rel(41, 19),
            rel(41, 23),
            rel(41, 19),
        ],
    );
    // rawBufferStore(140, uav_h, val_off, 0, r_u8, 0, 0, 0, mask=1, align=0)
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(41, 5),
            rel(41, 15),
            rel(41, 28),
            rel(41, 40),
            rel(41, 19),
            rel(41, 38),
            rel(41, 19),
            rel(41, 19),
            rel(41, 19),
            rel(41, 23),
            rel(41, 19),
        ],
    );
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);

    let bc = w.finish();
    let dxil = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc); // cs_6_0
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

#[test]
fn sm5_append_consume_structured_buffer_counters_gpu_e2e() {
    let Some(vk_dev) = open_live_device() else {
        return;
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry343] test1 adapter={} demote={} residency={} sparse_img2d={}",
        info.device_name,
        vk_dev.supports_shader_demote_to_helper_invocation(),
        vk_dev.supports_shader_resource_residency(),
        vk_dev.supports_sparse_residency_image_2d(),
    );

    let append_dxbc = build_sm5_append_cs();
    let consume_dxbc = build_sm5_consume_cs();
    let device_ids = (info.vendor_id, info.device_id, 1u32);

    let (_, append_compiled, _) = compile_shader_container_to_spirv(
        &append_dxbc,
        "entry343_append_cs",
        WaveTarget::Wave32,
        None,
        device_ids,
        None,
    )
    .expect("compile SM5 append CS through al-shader");
    let (_, consume_compiled, _) = compile_shader_container_to_spirv(
        &consume_dxbc,
        "entry343_consume_cs",
        WaveTarget::Wave32,
        None,
        device_ids,
        None,
    )
    .expect("compile SM5 consume CS through al-shader");

    // Verify hidden UAV counter binding metadata and post-spv_opt atomic opcode.
    let expected_ctr_binding = spirv_binding_for_uav_counter(0);
    assert_eq!(expected_ctr_binding, 84);
    assert!(
        append_compiled.bindings.iter().any(|b| {
            b.kind == DxbcBindingKind::UavCounter
                && b.register == 0
                && b.spirv_binding == expected_ctr_binding
        }),
        "append CS missing UavCounter binding at {expected_ctr_binding}: {:?}",
        append_compiled.bindings
    );
    assert!(
        consume_compiled.bindings.iter().any(|b| {
            b.kind == DxbcBindingKind::UavCounter
                && b.register == 0
                && b.spirv_binding == expected_ctr_binding
        }),
        "consume CS missing UavCounter binding at {expected_ctr_binding}: {:?}",
        consume_compiled.bindings
    );
    assert!(
        count_op(
            &decode_spv_insts(&append_compiled.spirv.words),
            OP_ATOMIC_I_ADD
        ) >= 1
    );
    assert!(
        count_op(
            &decode_spv_insts(&consume_compiled.spirv.words),
            OP_ATOMIC_I_ADD
        ) >= 1
    );

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("create D3d12VkExecutor");

    // Resources:
    // 1: Structured UAV u0 (32 u32 elements = 128 bytes)
    // 2: Hidden UAV counter buffer for u0 (16 bytes, initialized to 5)
    // 3: Append returned indices u1 (8 u32 elements = 32 bytes)
    // 4: Consume returned indices u1 (4 u32 elements = 16 bytes)
    // 5: Consume returned payloads u2 (4 u32 elements = 16 bytes)
    let buf_spec = |id, bytes| D3d12ExecResourceSpec {
        id,
        kind: D3d12ExecResourceKind::Buffer {
            size_bytes: bytes,
            is_upload: true,
            is_readback: true,
        },
        placed_heap: None,
    };
    let resources = vec![
        buf_spec(1, 128),
        buf_spec(2, 16),
        buf_spec(3, 32),
        buf_spec(4, 16),
        buf_spec(5, 16),
    ];
    let init_u0 = vec![0u8; 128];
    let init_counter = 5u32.to_le_bytes().to_vec();
    let init_zero_32 = vec![0u8; 32];
    let init_zero_16 = vec![0u8; 16];
    let uploads: Vec<(u64, &[u8])> = vec![
        (1u64, init_u0.as_slice()),
        (2u64, init_counter.as_slice()),
        (3u64, init_zero_32.as_slice()),
        (4u64, init_zero_16.as_slice()),
        (5u64, init_zero_16.as_slice()),
    ];

    let append_pso = D3d12ExecComputePsoSpec {
        id: 34301,
        cs_spirv: append_compiled.spirv.words.clone(),
        bindings: to_binding_specs(&append_compiled.bindings),
    };
    let consume_pso = D3d12ExecComputePsoSpec {
        id: 34302,
        cs_spirv: consume_compiled.spirv.words.clone(),
        bindings: to_binding_specs(&consume_compiled.bindings),
    };

    let append_bindings = vec![
        D3d12ExecBoundSlot {
            kind: 4,
            spirv_binding: 64,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 1,
                offset: 0,
                size: 128,
            },
        },
        D3d12ExecBoundSlot {
            kind: 9,
            spirv_binding: expected_ctr_binding,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 2,
                offset: 0,
                size: 16,
            },
        },
        D3d12ExecBoundSlot {
            kind: 4,
            spirv_binding: 65,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 3,
                offset: 0,
                size: 32,
            },
        },
    ];

    let consume_bindings = vec![
        D3d12ExecBoundSlot {
            kind: 4,
            spirv_binding: 64,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 1,
                offset: 0,
                size: 128,
            },
        },
        D3d12ExecBoundSlot {
            kind: 9,
            spirv_binding: expected_ctr_binding,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 2,
                offset: 0,
                size: 16,
            },
        },
        D3d12ExecBoundSlot {
            kind: 4,
            spirv_binding: 65,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 4,
                offset: 0,
                size: 16,
            },
        },
        D3d12ExecBoundSlot {
            kind: 4,
            spirv_binding: 66,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 5,
                offset: 0,
                size: 16,
            },
        },
    ];

    // Phase 1: Append 8 elements starting from counter = 5 -> counter becomes 13.
    let append_cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 34301,
        bindings: append_bindings,
        x: 1,
        y: 1,
        z: 1,
    }];
    let out1 = exec
        .execute_batch(
            &resources,
            &uploads,
            &[(1, 128), (2, 16), (3, 32)],
            &[],
            &[append_pso],
            &append_cmds,
            None,
        )
        .expect("execute SM5 AppendStructuredBuffer pass");

    let read_u32s = |out: &al_rhi::d3d12_vk_exec::D3d12ExecBatchResult, id: u64| -> Vec<u32> {
        let bytes = &out
            .readback_buffers
            .iter()
            .find(|(bid, _)| *bid == id)
            .expect("missing readback buffer")
            .1;
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let u0_after_append = read_u32s(&out1, 1);
    let ctr_after_append = read_u32s(&out1, 2)[0];
    let app_indices = read_u32s(&out1, 3);
    eprintln!(
        "[entry343] append: counter={ctr_after_append} indices={app_indices:?} u0[5..13]={:?}",
        &u0_after_append[5..13]
    );
    assert_eq!(
        ctr_after_append, 13,
        "append post-increment counter must be 5 + 8 = 13"
    );

    let mut sorted_app = app_indices.clone();
    sorted_app.sort_unstable();
    assert_eq!(
        sorted_app,
        vec![5, 6, 7, 8, 9, 10, 11, 12],
        "imm_atomic_alloc must return unique post-increment indices 5..13"
    );
    for (tid, &idx) in app_indices.iter().enumerate() {
        assert_eq!(
            u0_after_append[idx as usize],
            (tid as u32) + 100,
            "u0[{idx}] must hold value written by thread {tid}"
        );
    }

    // Phase 2: Consume 4 elements starting from counter = 13 -> counter becomes 9.
    let consume_cmds = vec![D3d12ExecCommand::Dispatch {
        pso_id: 34302,
        bindings: consume_bindings,
        x: 1,
        y: 1,
        z: 1,
    }];
    let out2 = exec
        .execute_batch(
            &[],
            &[],
            &[(2, 16), (4, 16), (5, 16)],
            &[],
            &[consume_pso],
            &consume_cmds,
            None,
        )
        .expect("execute SM5 ConsumeStructuredBuffer pass");

    let ctr_after_consume = read_u32s(&out2, 2)[0];
    let con_indices = read_u32s(&out2, 4);
    let con_vals = read_u32s(&out2, 5);
    eprintln!(
        "[entry343] consume: counter={ctr_after_consume} indices={con_indices:?} vals={con_vals:?}"
    );
    assert_eq!(
        ctr_after_consume, 9,
        "consume pre-decrement counter must be 13 - 4 = 9"
    );
    let mut sorted_con = con_indices.clone();
    sorted_con.sort_unstable();
    assert_eq!(
        sorted_con,
        vec![9, 10, 11, 12],
        "imm_atomic_consume must return unique pre-decrement indices 9..13"
    );
    for i in 0..4 {
        let idx = con_indices[i] as usize;
        assert_eq!(
            con_vals[i], u0_after_append[idx],
            "consumed value at slot {idx} must match appended payload"
        );
    }
}

#[test]
fn dxil_helper_lane_demote_and_quad_derivative_gpu_e2e() {
    let Some(vk_dev) = open_live_device() else {
        return;
    };
    if !vk_dev.supports_shader_demote_to_helper_invocation() {
        eprintln!(
            "[entry343] skipping demote/helper-lane test: adapter {} lacks shaderDemoteToHelperInvocation",
            vk_dev.adapter_info().device_name
        );
        return;
    }

    let info = vk_dev.adapter_info();
    let device_ids = (info.vendor_id, info.device_id, 1u32);
    let ps_dxil = build_dxil_demote_helper_quad_ps();
    let (_, ps_compiled, _) = compile_shader_container_to_spirv(
        &ps_dxil,
        "entry343_demote_quad_ps",
        WaveTarget::Wave32,
        None,
        device_ids,
        None,
    )
    .expect("compile DXIL demote/helper-lane/quad PS through al-shader");

    // Verify all required instructions survived spv_opt.
    let ps_insts = decode_spv_insts(&ps_compiled.spirv.words);
    assert!(
        count_op(&ps_insts, OP_DEMOTE_TO_HELPER_INVOCATION) >= 1,
        "expected OpDemoteToHelperInvocation after spv_opt"
    );
    assert!(
        count_op(&ps_insts, OP_IS_HELPER_INVOCATION_EXT) >= 2,
        "expected both before/after OpIsHelperInvocationEXT after spv_opt"
    );
    assert!(
        count_op(&ps_insts, OP_GROUP_NON_UNIFORM_QUAD_SWAP) >= 1,
        "expected OpGroupNonUniformQuadSwap after spv_opt"
    );
    assert!(
        count_op(&ps_insts, OP_DPDX_COARSE) >= 1,
        "expected OpDPdxCoarse after spv_opt"
    );

    let vs_spirv = build_fullscreen_triangle_vs_spirv();
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("create D3d12VkExecutor");

    const W: u32 = 4;
    const H: u32 = 4;
    const ROW_PITCH: u32 = 256;
    const RB_BYTES: u64 = (ROW_PITCH * H) as u64;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Texture2D {
                width: W,
                height: H,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: RB_BYTES,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pso = D3d12ExecGraphicsPsoSpec {
        id: 34310,
        vs_spirv,
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(ps_compiled.spirv.words.clone()),
        bindings: Vec::new(),
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: 3, // Solid
        cull_mode: 1, // None
        front_ccw: false,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_enable: false,
        depth_write: false,
        depth_func: 8,
        depth_bounds_test_enable: false,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count: 1,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    };

    let clear_rgba = [-1.0f32, -2.0, -3.0, -4.0];
    let cmds = vec![
        D3d12ExecCommand::ClearRtv {
            resource_id: 1,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: clear_rgba,
            rects: Vec::new(),
        },
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(1, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, W as f32, H as f32, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, W as i32, H as i32]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 34310,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 2,
            dst_offset: 0,
            row_pitch: ROW_PITCH,
            width: W,
            height: H,
            src_tex_id: 1,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[],
            &[(2, RB_BYTES as usize)],
            &[pso],
            &[],
            &cmds,
            None,
        )
        .expect("execute demote/helper-lane/quad fullscreen draw");

    let rb = &batch
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 2)
        .expect("missing RT readback")
        .1;

    for y in 0..H {
        for x in 0..W {
            let off = (y * ROW_PITCH + x * 16) as usize;
            let px = [
                f32::from_le_bytes(rb[off..off + 4].try_into().unwrap()),
                f32::from_le_bytes(rb[off + 4..off + 8].try_into().unwrap()),
                f32::from_le_bytes(rb[off + 8..off + 12].try_into().unwrap()),
                f32::from_le_bytes(rb[off + 12..off + 16].try_into().unwrap()),
            ];
            if x % 2 == 0 {
                assert_eq!(
                    px,
                    [0.0, 0.0, 77.0, 67.0],
                    "even pixel ({x},{y}) must observe active self, demoted odd neighbor tag 77.0, and ddx 67.0, got {px:?}"
                );
            } else {
                assert_eq!(
                    px, clear_rgba,
                    "demoted odd pixel ({x},{y}) must leave clear sentinel untouched, got {px:?}"
                );
            }
        }
    }
    eprintln!(
        "[entry343] test2 PASS: all 16 pixels verified (even=[0,0,77,67], odd=[-1,-2,-3,-4])"
    );
}

#[test]
fn dxil_sparse_residency_check_access_fully_mapped_gpu_e2e() {
    let Some(vk_dev) = open_live_device() else {
        return;
    };
    if !vk_dev.supports_sparse_residency_image_2d() || !vk_dev.supports_shader_resource_residency()
    {
        eprintln!(
            "[entry343] skipping sparse residency test: adapter {} sparse_img2d={} shader_residency={}",
            vk_dev.adapter_info().device_name,
            vk_dev.supports_sparse_residency_image_2d(),
            vk_dev.supports_shader_resource_residency()
        );
        return;
    }

    let info = vk_dev.adapter_info();
    let device_ids = (info.vendor_id, info.device_id, 1u32);
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("create D3d12VkExecutor");

    // Probe native sparse 2D tile granularity for R8G8B8A8_UNORM.
    let probe_kind = D3d12ExecResourceKind::Texture2D {
        width: 512,
        height: 256,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: false,
    };
    let probe_tiling = exec
        .create_reserved_resource(34320, &probe_kind)
        .expect("create probe sparse 2D image");
    let tile_w = probe_tiling.tile_shape.width_in_texels.max(1);
    let tile_h = probe_tiling.tile_shape.height_in_texels.max(1);
    exec.destroy_resource(34320);

    // Create a 2x1-tile sparse 2D image so tile (0,0) and tile (1,0) are cleanly disjoint.
    let img_w = tile_w * 2;
    let img_h = tile_h;
    let sparse_kind = D3d12ExecResourceKind::Texture2D {
        width: img_w,
        height: img_h,
        mip_levels: 1,
        dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        is_depth: false,
        is_rtv: false,
    };
    let tiling = exec
        .create_reserved_resource(34321, &sparse_kind)
        .expect("create 2-tile sparse 2D image");
    assert!(
        exec.reserved_resource_is_gpu_backed(34321),
        "sparse 2D image must be GPU-backed when sparseResidencyImage2D is enabled"
    );
    eprintln!(
        "[entry343] sparse image {img_w}x{img_h}: tile_shape={tile_w}x{tile_h} total_tiles={}",
        tiling.num_tiles_for_entire_resource
    );

    // Allocate 2-tile GPU heap and bind ONLY tile (0, 0) via vkQueueBindSparse.
    exec.create_heap(D3d12ExecHeapSpec {
        id: 34322,
        size_bytes: D3D12_STANDARD_TILE_SIZE_BYTES * 2,
        host_visible: false,
    })
    .expect("create sparse heap");

    let one_tile = D3d12ExecTileRegion {
        num_tiles: 1,
        use_box: true,
        width: 1,
        height: 1,
        depth: 1,
    };
    let tile0 = D3d12ExecTileCoordinate {
        x: 0,
        y: 0,
        z: 0,
        subresource: 0,
    };
    let tile1 = D3d12ExecTileCoordinate {
        x: 1,
        y: 0,
        z: 0,
        subresource: 0,
    };
    exec.update_tile_mappings(
        34321,
        &[(tile0, one_tile)],
        Some(34322),
        &[D3d12ExecTileRange {
            flag: D3d12ExecTileRangeFlag::None,
            heap_tile_offset: 0,
            tile_count: 1,
        }],
    )
    .expect("bind tile (0,0) via vkQueueBindSparse");

    let cs_dxil = build_dxil_sparse_fetch_cs(tile_w);
    let (_, cs_compiled, _) = compile_shader_container_to_spirv(
        &cs_dxil,
        "entry343_sparse_fetch_cs",
        WaveTarget::Wave32,
        None,
        device_ids,
        None,
    )
    .expect("compile DXIL sparse fetch CS through al-shader");

    let cs_insts = decode_spv_insts(&cs_compiled.spirv.words);
    assert!(
        count_op(&cs_insts, OP_IMAGE_SPARSE_FETCH) >= 1,
        "expected OpImageSparseFetch after spv_opt"
    );
    assert!(
        count_op(&cs_insts, OP_IMAGE_SPARSE_TEXELS_RESIDENT) >= 1,
        "expected OpImageSparseTexelsResident after spv_opt"
    );

    // Upload a solid RGBA8 color (0x7B, 0x33, 0x55, 0xFF) strictly into bound tile (0, 0).
    let upload_row_pitch = (tile_w * 4).div_ceil(256) * 256;
    let upload_bytes_len = (upload_row_pitch * tile_h) as usize;
    let mut tile_pixels = vec![0u8; upload_bytes_len];
    for y in 0..tile_h {
        for x in 0..tile_w {
            let off = (y * upload_row_pitch + x * 4) as usize;
            tile_pixels[off] = 0x7B;
            tile_pixels[off + 1] = 0x33;
            tile_pixels[off + 2] = 0x55;
            tile_pixels[off + 3] = 0xFF;
        }
    }

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 34323,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: upload_bytes_len as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 34324,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 32,
                is_upload: true,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let pso = D3d12ExecComputePsoSpec {
        id: 34325,
        cs_spirv: cs_compiled.spirv.words.clone(),
        bindings: to_binding_specs(&cs_compiled.bindings),
    };
    let bindings = vec![
        D3d12ExecBoundSlot {
            kind: 1,
            spirv_binding: 16,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::TextureSrv {
                resource_id: 34321,
                most_detailed_mip: 0,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: 4,                  // Texture2D
                shader_4_component_mapping: 0x1688, // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
                first_array_slice: 0,
                array_size: 1,
            },
        },
        D3d12ExecBoundSlot {
            kind: 4,
            spirv_binding: 64,
            stages: 0x20,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 34324,
                offset: 0,
                size: 32,
            },
        },
    ];

    let cmds_initial = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 34321,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: 0,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 34323,
            src_offset: 0,
            row_pitch: upload_row_pitch,
            width: tile_w,
            height: tile_h,
            depth: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 34325,
            bindings: bindings.clone(),
            x: 1,
            y: 1,
            z: 1,
        },
    ];

    let zero32 = [0u8; 32];
    let out1 = exec
        .execute_batch(
            &resources,
            &[(34323, tile_pixels.as_slice()), (34324, zero32.as_slice())],
            &[(34324, 16)],
            &[],
            std::slice::from_ref(&pso),
            &cmds_initial,
            None,
        )
        .expect("execute sparse residency check pass 1");

    let parse_words = |out: &al_rhi::d3d12_vk_exec::D3d12ExecBatchResult| -> Vec<u32> {
        let b = &out
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 34324)
            .expect("missing sparse readback")
            .1;
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let w1 = parse_words(&out1);
    eprintln!("[entry343] sparse pass1 (tile0=bound, tile1=unbound): {w1:?}");
    assert_eq!(w1[0], 1, "bound tile (0,0) must report resident == 1");
    assert_eq!(
        w1[1], 0x7B,
        "bound tile (0,0) must return uploaded R channel 0x7B"
    );
    assert_eq!(w1[2], 0, "unbound tile (1,0) must report resident == 0");

    // Flip mappings: unbind tile (0,0), bind tile (1,0), upload 0x42 to tile (1,0), re-dispatch!
    exec.update_tile_mappings(
        34321,
        &[(tile0, one_tile)],
        None,
        &[D3d12ExecTileRange {
            flag: D3d12ExecTileRangeFlag::Null,
            heap_tile_offset: 0,
            tile_count: 1,
        }],
    )
    .expect("unbind tile (0,0)");
    exec.update_tile_mappings(
        34321,
        &[(tile1, one_tile)],
        Some(34322),
        &[D3d12ExecTileRange {
            flag: D3d12ExecTileRangeFlag::None,
            heap_tile_offset: 1,
            tile_count: 1,
        }],
    )
    .expect("bind tile (1,0)");
    eprintln!(
        "[entry343] sparse after flip: align={:?} tail={:?} map0={:?} map1={:?}",
        exec.reserved_resource_mem_alignment(34321),
        exec.reserved_resource_mip_tail_info(34321),
        exec.reserved_resource_tile_mapping(34321, 0),
        exec.reserved_resource_tile_mapping(34321, 1),
    );

    for y in 0..tile_h {
        for x in 0..tile_w {
            let off = (y * upload_row_pitch + x * 4) as usize;
            tile_pixels[off] = 0x42;
            tile_pixels[off + 1] = 0x10;
            tile_pixels[off + 2] = 0x20;
            tile_pixels[off + 3] = 0xFF;
        }
    }
    let cmds_flipped = vec![
        D3d12ExecCommand::CopyBufferToTexture {
            dst_tex_id: 34321,
            dst_mip: 0,
            dst_array_slice: 0,
            dst_x: tile_w,
            dst_y: 0,
            dst_z: 0,
            src_buf_id: 34323,
            src_offset: 0,
            row_pitch: upload_row_pitch,
            width: tile_w,
            height: tile_h,
            depth: 1,
        },
        D3d12ExecCommand::Dispatch {
            pso_id: 34325,
            bindings: bindings.clone(),
            x: 1,
            y: 1,
            z: 1,
        },
    ];
    let out2 = exec
        .execute_batch(
            &[],
            &[(34323, tile_pixels.as_slice()), (34324, zero32.as_slice())],
            &[(34324, 16)],
            &[],
            &[],
            &cmds_flipped,
            None,
        )
        .expect("execute sparse residency check pass 2 (flipped)");

    let w2 = parse_words(&out2);
    eprintln!("[entry343] sparse pass2 (tile0=unbound, tile1=bound): {w2:?}");
    assert_eq!(w2[0], 0, "unbound tile (0,0) must now report resident == 0");
    assert_eq!(w2[2], 1, "bound tile (1,0) must now report resident == 1");
    assert_eq!(
        w2[3], 0x42,
        "bound tile (1,0) must return uploaded R channel 0x42"
    );
}
