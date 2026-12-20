//! Live Mesa Lavapipe E2E verification for Entry #329:
//! 1. Real DXIL SM 6.6 compute shaders compiled through `al-shader` exercising
//!    `WaveActiveBitAnd/Or/Xor`, `WaveReadLaneFirst`, `WaveReadLaneAt`, and `WaveIsFirstLane`
//!    (both 32-bit and 64-bit paths) with exact per-lane readback.
//! 2. Real DXIL SM 6.6 compute shaders exercising `RawBufferLoad` and `RawBufferStore` across
//!    16-bit (`i16`), 32-bit (`i32`), and 64-bit (`i64`) widths with multi-component / sparse masks
//!    and non-zero byte offsets (including sub-dword offset 2 for 16-bit RMW packing).
//! 3. Coalesced multi-resource image + buffer barrier chains (mixed `EnhancedBarriers` and
//!    `ResourceBarrier` commands) in a live Copy -> Compute -> Graphics pass with exact telemetry
//!    and pixel readback checks.
//!
//! Every live Vulkan test gracefully skips when no Vulkan ICD is present (or when an optional
//! adapter capability such as `shader_int64` / `shader_int16` is unavailable).

use al_rhi::d3d12_vk_exec::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedBufferBarrier, D3d12ExecEnhancedGlobalBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec, D3d12ExecRenderTarget,
    D3d12ExecResolvedBinding, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12VkExecutor,
};
use al_rhi::enhanced_barriers::{D3d12BarrierAccess, D3d12BarrierLayout, D3d12BarrierSync};
use al_rhi::vulkan::{
    VulkanDevice, VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, VK_SUBGROUP_FEATURE_BALLOT_BIT,
    VK_SUBGROUP_FEATURE_BASIC_BIT, VK_SUBGROUP_FEATURE_SHUFFLE_BIT,
};
use al_shader::{
    build_dxbc_container, wrap_bitcode_as_dxil_chunk, BitcodeWriter, DxbcProgramStage, WaveTarget,
};
use std::sync::Mutex;

static TEST_GPU_LOCK: Mutex<()> = Mutex::new(());

fn lock_gpu() -> std::sync::MutexGuard<'static, ()> {
    TEST_GPU_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

// LLVM bitcode / DXIL constants.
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
const CST_CODE_INTEGER: u32 = 4;

const VST_CODE_ENTRY: u32 = 1;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_SELECT: u32 = 29;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CALL: u32 = 34;

// Minimal SPIR-V builder constants for the Graphics pass in test 3.
const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_5: u32 = 0x0001_0500;
const CAP_SHADER: u32 = 1;
const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
const VK_SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;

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

fn rel(cur: usize, target: usize) -> u64 {
    (cur - target) as u64
}

fn find_uav_binding(bindings: &[D3d12ExecShaderBindingSpec], reg: u32) -> u32 {
    bindings
        .iter()
        .find(|b| b.kind == 4 && b.register == reg && b.space == 0)
        .map(|b| b.spirv_binding)
        .unwrap_or_else(|| panic!("missing UAV binding u{reg} in {bindings:?}"))
}

fn uav_slot(spirv_binding: u32, resource_id: u64, size: u64) -> D3d12ExecBoundSlot {
    D3d12ExecBoundSlot {
        spirv_binding,
        kind: 4, // StructUAV
        stages: VK_SHADER_STAGE_COMPUTE_BIT,
        payload: D3d12ExecResolvedBinding::StorageBuffer {
            resource_id,
            offset: 0,
            size,
        },
    }
}

fn emit_cs_dxil_with_numthreads(
    numthreads: [i64; 3],
    build_types: impl FnOnce(&mut BitcodeWriter),
    i32_type_idx: u64,
    fn_type_idx: u64,
    func_type_indices: &[u64],
    sym_names: &[&str],
    build_fn_body: impl FnOnce(&mut BitcodeWriter, usize),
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

    // Global i32 constants: 6, 4, numthreads[0..3]
    let g_base = func_type_indices.len();
    let gcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[i32_type_idx]);
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // g_base + 0: 6
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // g_base + 1: 4 (numthreads tag)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(numthreads[0])]); // g_base + 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(numthreads[1])]); // g_base + 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(numthreads[2])]); // g_base + 4
    w.end_subblock(4, gcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in sym_names.iter().enumerate() {
        let mut ops = vec![vid as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[i32_type_idx, g_base as u64]); // md 1: i32 6
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 2]); // md 2: {"cs", 6, 6}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[2]);
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 3
    w.write_unabbrev(4, METADATA_VALUE, &[fn_type_idx, 0]); // md 4: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[i32_type_idx, (g_base + 1) as u64]); // md 5: i32 4
    w.write_unabbrev(4, METADATA_VALUE, &[i32_type_idx, (g_base + 2) as u64]); // md 6: nx
    w.write_unabbrev(4, METADATA_VALUE, &[i32_type_idx, (g_base + 3) as u64]); // md 7: ny
    w.write_unabbrev(4, METADATA_VALUE, &[i32_type_idx, (g_base + 4) as u64]); // md 8: nz
    w.write_unabbrev(4, METADATA_NODE, &[7, 8, 9]); // md 9: !{nx, ny, nz}
    w.write_unabbrev(4, METADATA_NODE, &[6, 10]); // md 10: !{4, !{nx, ny, nz}}
    w.write_unabbrev(4, METADATA_NODE, &[5, 4, 0, 0, 11]); // md 11: entry point tuple
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[11]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    build_fn_body(&mut w, g_base + 5);
    w.end_subblock(4, fb);

    w.end_subblock(2, mb);
    w.finish()
}

fn wrap_dxil_container(bitcode: &[u8]) -> Vec<u8> {
    let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 6, bitcode);
    build_dxbc_container(&[(b"DXIL", &chunk)])
}

/// Builds a DXIL SM 6.6 compute shader `[numthreads(num_threads, 1, 1)]` exercising:
/// - `rawBufferLoad.i32` (u0, input at offset `tid * 4`)
/// - `waveActiveBit.i32` (And=0, Or=1, Xor=2)
/// - `waveReadLaneFirst.i32`
/// - `waveReadLaneAt.i32` (reading from `(lane + 1) & (lane_count - 1)`)
/// - `waveIsFirstLane`
/// - `waveGetLaneIndex` & `waveGetLaneCount`
fn build_wave_i32_dxil_cs(num_threads: u32) -> Vec<u8> {
    let bitcode = emit_cs_dxil_with_numthreads(
        [i64::from(num_threads), 1, 1],
        |w| {
            w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[16]);
            w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
            w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
            write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
            w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
            write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i32");
            w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2, 2]); // 6
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 4, 2, 2, 3]); // 8
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 9
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 10
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 3, 2]); // 11
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 4]); // 12
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2, 2]); // 13
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2, 2, 4, 2]); // 14
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 4, 2]);
            // 15
        },
        2,
        7,
        &[7, 8, 9, 10, 10, 11, 12, 9, 13, 14, 15],
        &[
            "main",                        // 0
            "dx.op.createHandle",          // 1
            "dx.op.threadId.i32",          // 2
            "dx.op.waveGetLaneIndex",      // 3
            "dx.op.waveGetLaneCount",      // 4
            "dx.op.waveIsFirstLane",       // 5
            "dx.op.waveActiveBit.i32",     // 6
            "dx.op.waveReadLaneFirst.i32", // 7
            "dx.op.waveReadLaneAt.i32",    // 8
            "dx.op.rawBufferLoad.i32",     // 9
            "dx.op.rawBufferStore.i32",    // 10
        ],
        |w, c0| {
            let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
            w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
            let i32_consts = [
                57i64, 93, 111, 112, 110, 120, 118, 117, 139, 140, 0, 1, 4, 16, 32,
            ];
            for v in i32_consts {
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
            }
            let c_57 = c0;
            let c_93 = c0 + 1;
            let c_111 = c0 + 2;
            let c_112 = c0 + 3;
            let c_110 = c0 + 4;
            let c_120 = c0 + 5;
            let c_118 = c0 + 6;
            let c_117 = c0 + 7;
            let c_139 = c0 + 8;
            let c_140 = c0 + 9;
            let c_i32_0 = c0 + 10;
            let c_i32_1 = c0 + 11;
            let c_i32_4 = c0 + 12;
            let c_i32_16 = c0 + 13;
            let c_i32_32 = c0 + 14;

            w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
            for v in [0i64, 1, 2, 15] {
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
            }
            let c_i8_0 = c0 + 15;
            let c_i8_1 = c0 + 16;
            let c_i8_2 = c0 + 17;
            let c_i8_15 = c0 + 18;

            w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
            w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
            let c_i1_0 = c0 + 19;
            w.end_subblock(4, fcb);

            let mut cur = c0 + 20;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 1),
                    rel(cur, c_57),
                    rel(cur, c_i8_1),
                    rel(cur, c_i32_0),
                    rel(cur, c_i32_0),
                    rel(cur, c_i1_0),
                ],
            );
            let uav_in = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 1),
                    rel(cur, c_57),
                    rel(cur, c_i8_1),
                    rel(cur, c_i32_1),
                    rel(cur, c_i32_1),
                    rel(cur, c_i1_0),
                ],
            );
            let uav_out = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 2), rel(cur, c_93), rel(cur, c_i32_0)],
            );
            let tid = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 3), rel(cur, c_111)],
            );
            let lane = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 4), rel(cur, c_112)],
            );
            let lcnt = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 5), rel(cur, c_110)],
            );
            let is_first_b = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_SELECT,
                &[rel(cur, c_i32_1), rel(cur, c_i32_0), rel(cur, is_first_b)],
            );
            let is_first_i32 = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, tid), rel(cur, c_i32_4), 2],
            );
            let in_off = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 9),
                    rel(cur, c_139),
                    rel(cur, uav_in),
                    rel(cur, in_off),
                    rel(cur, c_i32_0),
                    rel(cur, c_i8_1),
                    rel(cur, c_i32_4),
                ],
            );
            let rr = cur;
            cur += 1;
            w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, rr), 0]);
            let val = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 6),
                    rel(cur, c_120),
                    rel(cur, val),
                    rel(cur, c_i8_0),
                ],
            );
            let band = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 6),
                    rel(cur, c_120),
                    rel(cur, val),
                    rel(cur, c_i8_1),
                ],
            );
            let bor = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 6),
                    rel(cur, c_120),
                    rel(cur, val),
                    rel(cur, c_i8_2),
                ],
            );
            let bxor = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 7), rel(cur, c_118), rel(cur, val)],
            );
            let bcast_first = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, lane), rel(cur, c_i32_1), 0],
            );
            let lane_p1 = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, lcnt), rel(cur, c_i32_1), 1],
            );
            let lmask = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, lane_p1), rel(cur, lmask), 10], // BINOP_AND = 10
            );
            let target_lane = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 8),
                    rel(cur, c_117),
                    rel(cur, val),
                    rel(cur, target_lane),
                ],
            );
            let shuffle_next = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, tid), rel(cur, c_i32_32), 2],
            );
            let out_off0 = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, out_off0), rel(cur, c_i32_16), 0],
            );
            let out_off1 = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 10),
                    rel(cur, c_140),
                    rel(cur, uav_out),
                    rel(cur, out_off0),
                    rel(cur, c_i32_0),
                    rel(cur, band),
                    rel(cur, bor),
                    rel(cur, bxor),
                    rel(cur, bcast_first),
                    rel(cur, c_i8_15),
                    rel(cur, c_i32_4),
                ],
            );
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 10),
                    rel(cur, c_140),
                    rel(cur, uav_out),
                    rel(cur, out_off1),
                    rel(cur, c_i32_0),
                    rel(cur, shuffle_next),
                    rel(cur, is_first_i32),
                    rel(cur, lane),
                    rel(cur, lcnt),
                    rel(cur, c_i8_15),
                    rel(cur, c_i32_4),
                ],
            );
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        },
    );
    wrap_dxil_container(&bitcode)
}

/// Builds a DXIL SM 6.6 compute shader `[numthreads(num_threads, 1, 1)]` exercising 64-bit
/// `waveActiveBit.i64` (And/Or/Xor), `waveReadLaneFirst.i64`, and `waveReadLaneAt.i64`.
fn build_wave_i64_dxil_cs(num_threads: u32) -> Vec<u8> {
    let bitcode = emit_cs_dxil_with_numthreads(
        [i64::from(num_threads), 1, 1],
        |w| {
            w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[18]);
            w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
            w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]); // 5
            write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
            w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 6
            write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i64");
            w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5, 5, 5, 5, 2]); // 7
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2, 3]); // 9
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 10
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2]); // 11
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 4]); // 12
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5]); // 13
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 5, 2]); // 14
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 6, 2, 2, 4, 2]); // 15
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 5, 5, 5, 5, 4, 2]); // 16
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 2, 2, 2, 2, 4, 2]);
            // 17
        },
        2,
        8,
        &[8, 9, 10, 11, 11, 12, 13, 14, 15, 16, 17],
        &[
            "main",                        // 0
            "dx.op.createHandle",          // 1
            "dx.op.threadId.i32",          // 2
            "dx.op.waveGetLaneIndex",      // 3
            "dx.op.waveGetLaneCount",      // 4
            "dx.op.waveActiveBit.i64",     // 5
            "dx.op.waveReadLaneFirst.i64", // 6
            "dx.op.waveReadLaneAt.i64",    // 7
            "dx.op.rawBufferLoad.i64",     // 8
            "dx.op.rawBufferStore.i64",    // 9
            "dx.op.rawBufferStore.i32",    // 10
        ],
        |w, c0| {
            let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
            w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
            for v in [
                57i64, 93, 111, 112, 120, 118, 117, 139, 140, 0, 1, 4, 8, 32, 48, 64,
            ] {
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
            }
            let c_57 = c0;
            let c_93 = c0 + 1;
            let c_111 = c0 + 2;
            let c_112 = c0 + 3;
            let c_120 = c0 + 4;
            let c_118 = c0 + 5;
            let c_117 = c0 + 6;
            let c_139 = c0 + 7;
            let c_140 = c0 + 8;
            let c_i32_0 = c0 + 9;
            let c_i32_1 = c0 + 10;
            let c_i32_4 = c0 + 11;
            let c_i32_8 = c0 + 12;
            let c_i32_32 = c0 + 13;
            let c_i32_48 = c0 + 14;
            let c_i32_64 = c0 + 15;

            w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
            for v in [0i64, 1, 2, 15] {
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
            }
            let c_i8_0 = c0 + 16;
            let c_i8_1 = c0 + 17;
            let c_i8_2 = c0 + 18;
            let c_i8_15 = c0 + 19;

            w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
            w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
            let c_i1_0 = c0 + 20;
            w.end_subblock(4, fcb);

            let mut cur = c0 + 21;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 1),
                    rel(cur, c_57),
                    rel(cur, c_i8_1),
                    rel(cur, c_i32_0),
                    rel(cur, c_i32_0),
                    rel(cur, c_i1_0),
                ],
            );
            let uav_in = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 1),
                    rel(cur, c_57),
                    rel(cur, c_i8_1),
                    rel(cur, c_i32_1),
                    rel(cur, c_i32_1),
                    rel(cur, c_i1_0),
                ],
            );
            let uav_out = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 2), rel(cur, c_93), rel(cur, c_i32_0)],
            );
            let tid = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 3), rel(cur, c_111)],
            );
            let lane = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 4), rel(cur, c_112)],
            );
            let lcnt = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, tid), rel(cur, c_i32_8), 2],
            );
            let in_off = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 8),
                    rel(cur, c_139),
                    rel(cur, uav_in),
                    rel(cur, in_off),
                    rel(cur, c_i32_0),
                    rel(cur, c_i8_1),
                    rel(cur, c_i32_8),
                ],
            );
            let rr = cur;
            cur += 1;
            w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, rr), 0]);
            let val = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 5),
                    rel(cur, c_120),
                    rel(cur, val),
                    rel(cur, c_i8_0),
                ],
            );
            let band = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 5),
                    rel(cur, c_120),
                    rel(cur, val),
                    rel(cur, c_i8_1),
                ],
            );
            let bor = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 5),
                    rel(cur, c_120),
                    rel(cur, val),
                    rel(cur, c_i8_2),
                ],
            );
            let bxor = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[0, 0, rel(cur, 6), rel(cur, c_118), rel(cur, val)],
            );
            let bfirst = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, lane), rel(cur, c_i32_1), 0],
            );
            let lp1 = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, lcnt), rel(cur, c_i32_1), 1],
            );
            let lm = cur;
            cur += 1;
            w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(cur, lp1), rel(cur, lm), 10]); // BINOP_AND = 10
            let next_lane = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 7),
                    rel(cur, c_117),
                    rel(cur, val),
                    rel(cur, next_lane),
                ],
            );
            let shuf = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, tid), rel(cur, c_i32_64), 2],
            );
            let out_base = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, out_base), rel(cur, c_i32_32), 0],
            );
            let out_32 = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, out_base), rel(cur, c_i32_48), 0],
            );
            let out_48 = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 9),
                    rel(cur, c_140),
                    rel(cur, uav_out),
                    rel(cur, out_base),
                    rel(cur, c_i32_0),
                    rel(cur, band),
                    rel(cur, bor),
                    rel(cur, bxor),
                    rel(cur, bfirst),
                    rel(cur, c_i8_15),
                    rel(cur, c_i32_8),
                ],
            );
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 9),
                    rel(cur, c_140),
                    rel(cur, uav_out),
                    rel(cur, out_32),
                    rel(cur, c_i32_0),
                    rel(cur, shuf),
                    rel(cur, shuf),
                    rel(cur, shuf),
                    rel(cur, shuf),
                    rel(cur, c_i8_1),
                    rel(cur, c_i32_8),
                ],
            );
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 10),
                    rel(cur, c_140),
                    rel(cur, uav_out),
                    rel(cur, out_48),
                    rel(cur, c_i32_0),
                    rel(cur, lane),
                    rel(cur, lcnt),
                    rel(cur, c_i32_0),
                    rel(cur, c_i32_0),
                    rel(cur, c_i8_15),
                    rel(cur, c_i32_4),
                ],
            );
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        },
    );
    wrap_dxil_container(&bitcode)
}

/// Builds a single-thread DXIL SM 6.6 compute shader performing `rawBufferLoad` + `rawBufferStore`
/// for a specified element type (`"i16"`, `"i32"`, `"i64"`), non-zero byte offsets, and masks.
fn build_rawbuf_copy_dxil_cs(
    elem_kind: &str,
    load_byte_off: i64,
    load_mask: i64,
    store_byte_off: i64,
    store_mask: i64,
    align_bytes: i64,
) -> Vec<u8> {
    let bitcode = emit_cs_dxil_with_numthreads(
        [1, 1, 1],
        |w| {
            w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[12]);
            w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
            w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
            match elem_kind {
                "i16" => w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]), // 5
                "i64" => w.write_unabbrev(4, TYPE_CODE_INTEGER, &[64]), // 5
                _ => w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]),     // 5
            }
            write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
            w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 6
            let rr_name = format!("dx.types.ResRet.{elem_kind}");
            write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, &rr_name);
            w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 5, 5, 5, 5, 2]); // 7
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 8
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 4, 2, 2, 3]); // 9
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 6, 2, 2, 4, 2]); // 10
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 6, 2, 2, 5, 5, 5, 5, 4, 2]);
            // 11
        },
        2,
        8,
        &[8, 9, 10, 11],
        &[
            "main",
            "dx.op.createHandle",
            &format!("dx.op.rawBufferLoad.{elem_kind}"),
            &format!("dx.op.rawBufferStore.{elem_kind}"),
        ],
        |w, c0| {
            let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
            w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
            for v in [
                57i64,
                139,
                140,
                0,
                load_byte_off,
                store_byte_off,
                align_bytes,
            ] {
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
            }
            let c_57 = c0;
            let c_139 = c0 + 1;
            let c_140 = c0 + 2;
            let c_0 = c0 + 3;
            let c_loff = c0 + 4;
            let c_soff = c0 + 5;
            let c_align = c0 + 6;
            w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
            for v in [1i64, load_mask, store_mask] {
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
            }
            let c_uav = c0 + 7;
            let c_lmask = c0 + 8;
            let c_smask = c0 + 9;
            w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
            w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
            let c_false = c0 + 10;
            w.end_subblock(4, fcb);

            let mut cur = c0 + 11;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 1),
                    rel(cur, c_57),
                    rel(cur, c_uav),
                    rel(cur, c_0),
                    rel(cur, c_0),
                    rel(cur, c_false),
                ],
            );
            let uav = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 2),
                    rel(cur, c_139),
                    rel(cur, uav),
                    rel(cur, c_loff),
                    rel(cur, c_0),
                    rel(cur, c_lmask),
                    rel(cur, c_align),
                ],
            );
            let rr = cur;
            cur += 1;
            let mut ev = [0usize; 4];
            for (c, slot) in ev.iter_mut().enumerate() {
                w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, rr), c as u64]);
                *slot = cur;
                cur += 1;
            }
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 3),
                    rel(cur, c_140),
                    rel(cur, uav),
                    rel(cur, c_soff),
                    rel(cur, c_0),
                    rel(cur, ev[0]),
                    rel(cur, ev[1]),
                    rel(cur, ev[2]),
                    rel(cur, ev[3]),
                    rel(cur, c_smask),
                    rel(cur, c_align),
                ],
            );
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        },
    );
    wrap_dxil_container(&bitcode)
}

/// Builds a DXIL SM 6.6 compute shader that reads u32 from u0[0] and writes `val + 0x01020304` to u0[16].
fn build_compute_tint_dxil_cs() -> Vec<u8> {
    let bitcode = emit_cs_dxil_with_numthreads(
        [1, 1, 1],
        |w| {
            w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[11]);
            w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
            w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
            w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
            write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
            w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 5
            write_str_rec(w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i32");
            w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2, 2]); // 6
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 7
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 5, 2, 4, 2, 2, 3]); // 8
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 6, 2, 5, 2, 2, 4, 2]); // 9
            w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 5, 2, 2, 2, 2, 2, 2, 4, 2]);
            // 10
        },
        2,
        7,
        &[7, 8, 9, 10],
        &[
            "main",
            "dx.op.createHandle",
            "dx.op.rawBufferLoad.i32",
            "dx.op.rawBufferStore.i32",
        ],
        |w, c0| {
            let fcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
            w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
            for v in [57i64, 139, 140, 0, 16, 4, 0x0102_0304] {
                w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(v)]);
            }
            let c_57 = c0;
            let c_139 = c0 + 1;
            let c_140 = c0 + 2;
            let c_0 = c0 + 3;
            let c_16 = c0 + 4;
            let c_4 = c0 + 5;
            let c_delta = c0 + 6;
            w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
            w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
            let c_uav = c0 + 7;
            w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
            w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]);
            let c_false = c0 + 8;
            w.end_subblock(4, fcb);

            let mut cur = c0 + 9;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 1),
                    rel(cur, c_57),
                    rel(cur, c_uav),
                    rel(cur, c_0),
                    rel(cur, c_0),
                    rel(cur, c_false),
                ],
            );
            let uav = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 2),
                    rel(cur, c_139),
                    rel(cur, uav),
                    rel(cur, c_0),
                    rel(cur, c_0),
                    rel(cur, c_uav),
                    rel(cur, c_4),
                ],
            );
            let rr = cur;
            cur += 1;
            w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(cur, rr), 0]);
            let v0 = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_BINOP,
                &[rel(cur, v0), rel(cur, c_delta), 0],
            );
            let sum = cur;
            cur += 1;
            w.write_unabbrev(
                4,
                FUNC_CODE_INST_CALL,
                &[
                    0,
                    0,
                    rel(cur, 3),
                    rel(cur, c_140),
                    rel(cur, uav),
                    rel(cur, c_16),
                    rel(cur, c_0),
                    rel(cur, sum),
                    rel(cur, sum),
                    rel(cur, sum),
                    rel(cur, sum),
                    rel(cur, c_uav),
                    rel(cur, c_4),
                ],
            );
            w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
        },
    );
    wrap_dxil_container(&bitcode)
}

// Minimal SPIR-V emitter helpers for the fullscreen triangle graphics pass.
struct SpvBuilder {
    bound: u32,
    caps: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    decorations: Vec<u32>,
    types: Vec<u32>,
    globals: Vec<u32>,
    funcs: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            bound: 1,
            caps: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types: Vec::new(),
            globals: Vec::new(),
            funcs: Vec::new(),
        }
    }
    fn id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }
    fn push(v: &mut Vec<u32>, op: u16, ops: &[u32]) {
        v.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        v.extend_from_slice(ops);
    }
    fn encode_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    fn finish(self) -> Vec<u32> {
        let mut w = vec![SPV_MAGIC, SPV_VERSION_1_5, 0, self.bound, 0];
        w.extend(self.caps);
        Self::push(&mut w, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
        w.extend(self.entry_points);
        w.extend(self.exec_modes);
        w.extend(self.decorations);
        w.extend(self.types);
        w.extend(self.globals);
        w.extend(self.funcs);
        w
    }
}

fn build_fullscreen_vs_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    SpvBuilder::push(&mut b.caps, 17, &[CAP_SHADER]);
    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_v4 = b.id();
    let t_i32 = b.id();
    let t_pi = b.id();
    let t_pv4 = b.id();
    let t_bool = b.id();
    let c_neg1 = b.id();
    let c_3 = b.id();
    let c_0 = b.id();
    let c_1 = b.id();
    let c_i1 = b.id();
    let c_i2 = b.id();
    let v_vi = b.id();
    let v_pos = b.id();
    let fn_id = b.id();
    let lbl = b.id();

    let mut ep = vec![EXEC_MODEL_VERTEX, fn_id];
    ep.extend(SpvBuilder::encode_str("main"));
    ep.extend([v_vi, v_pos]);
    SpvBuilder::push(&mut b.entry_points, 15, &ep);
    SpvBuilder::push(
        &mut b.decorations,
        71,
        &[v_vi, DEC_BUILTIN, BUILTIN_VERTEX_INDEX],
    );
    SpvBuilder::push(
        &mut b.decorations,
        71,
        &[v_pos, DEC_BUILTIN, BUILTIN_POSITION],
    );

    SpvBuilder::push(&mut b.types, 19, &[t_void]);
    SpvBuilder::push(&mut b.types, 33, &[t_fn, t_void]);
    SpvBuilder::push(&mut b.types, 22, &[t_f32, 32]);
    SpvBuilder::push(&mut b.types, 23, &[t_v4, t_f32, 4]);
    SpvBuilder::push(&mut b.types, 21, &[t_i32, 32, 1]);
    SpvBuilder::push(&mut b.types, 32, &[t_pi, SC_INPUT, t_i32]);
    SpvBuilder::push(&mut b.types, 32, &[t_pv4, SC_OUTPUT, t_v4]);
    SpvBuilder::push(&mut b.types, 20, &[t_bool]);

    SpvBuilder::push(&mut b.globals, 43, &[t_f32, c_neg1, (-1.0f32).to_bits()]);
    SpvBuilder::push(&mut b.globals, 43, &[t_f32, c_3, (3.0f32).to_bits()]);
    SpvBuilder::push(&mut b.globals, 43, &[t_f32, c_0, (0.0f32).to_bits()]);
    SpvBuilder::push(&mut b.globals, 43, &[t_f32, c_1, (1.0f32).to_bits()]);
    SpvBuilder::push(&mut b.globals, 43, &[t_i32, c_i1, 1]);
    SpvBuilder::push(&mut b.globals, 43, &[t_i32, c_i2, 2]);
    SpvBuilder::push(&mut b.globals, 59, &[t_pi, v_vi, SC_INPUT]);
    SpvBuilder::push(&mut b.globals, 59, &[t_pv4, v_pos, SC_OUTPUT]);

    let r_vi = b.id();
    let r_eq1 = b.id();
    let r_eq2 = b.id();
    let r_x = b.id();
    let r_y = b.id();
    let r_p = b.id();
    SpvBuilder::push(&mut b.funcs, 54, &[t_void, fn_id, 0, t_fn]);
    SpvBuilder::push(&mut b.funcs, 248, &[lbl]);
    SpvBuilder::push(&mut b.funcs, 61, &[t_i32, r_vi, v_vi]);
    SpvBuilder::push(&mut b.funcs, 170, &[t_bool, r_eq1, r_vi, c_i1]);
    SpvBuilder::push(&mut b.funcs, 170, &[t_bool, r_eq2, r_vi, c_i2]);
    SpvBuilder::push(&mut b.funcs, 169, &[t_f32, r_x, r_eq1, c_3, c_neg1]);
    SpvBuilder::push(&mut b.funcs, 169, &[t_f32, r_y, r_eq2, c_3, c_neg1]);
    SpvBuilder::push(&mut b.funcs, 80, &[t_v4, r_p, r_x, r_y, c_0, c_1]);
    SpvBuilder::push(&mut b.funcs, 62, &[v_pos, r_p]);
    SpvBuilder::push(&mut b.funcs, 253, &[]);
    SpvBuilder::push(&mut b.funcs, 56, &[]);
    b.finish()
}

fn build_constant_color_fs_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    SpvBuilder::push(&mut b.caps, 17, &[CAP_SHADER]);
    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_v4 = b.id();
    let t_u32 = b.id();
    let t_s = b.id();
    let t_ps = b.id();
    let t_puv = b.id();
    let t_pv4 = b.id();
    let c_0 = b.id();
    let v_ubo = b.id();
    let v_out = b.id();
    let fn_id = b.id();
    let lbl = b.id();
    let p_col = b.id();
    let r_col = b.id();

    let mut ep = vec![EXEC_MODEL_FRAGMENT, fn_id];
    ep.extend(SpvBuilder::encode_str("main"));
    ep.extend([v_ubo, v_out]);
    SpvBuilder::push(&mut b.entry_points, 15, &ep);
    SpvBuilder::push(&mut b.exec_modes, 16, &[fn_id, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    SpvBuilder::push(&mut b.decorations, 71, &[t_s, DEC_BLOCK]);
    SpvBuilder::push(&mut b.decorations, 72, &[t_s, 0, DEC_OFFSET, 0]);
    SpvBuilder::push(&mut b.decorations, 71, &[v_ubo, DEC_DESCRIPTOR_SET, 0]);
    SpvBuilder::push(&mut b.decorations, 71, &[v_ubo, DEC_BINDING, 0]);
    SpvBuilder::push(&mut b.decorations, 71, &[v_out, DEC_LOCATION, 0]);

    SpvBuilder::push(&mut b.types, 19, &[t_void]);
    SpvBuilder::push(&mut b.types, 33, &[t_fn, t_void]);
    SpvBuilder::push(&mut b.types, 22, &[t_f32, 32]);
    SpvBuilder::push(&mut b.types, 23, &[t_v4, t_f32, 4]);
    SpvBuilder::push(&mut b.types, 21, &[t_u32, 32, 0]);
    SpvBuilder::push(&mut b.types, 30, &[t_s, t_v4]);
    SpvBuilder::push(&mut b.types, 32, &[t_ps, SC_UNIFORM, t_s]);
    SpvBuilder::push(&mut b.types, 32, &[t_puv, SC_UNIFORM, t_v4]);
    SpvBuilder::push(&mut b.types, 32, &[t_pv4, SC_OUTPUT, t_v4]);

    SpvBuilder::push(&mut b.globals, 43, &[t_u32, c_0, 0]);
    SpvBuilder::push(&mut b.globals, 59, &[t_ps, v_ubo, SC_UNIFORM]);
    SpvBuilder::push(&mut b.globals, 59, &[t_pv4, v_out, SC_OUTPUT]);

    SpvBuilder::push(&mut b.funcs, 54, &[t_void, fn_id, 0, t_fn]);
    SpvBuilder::push(&mut b.funcs, 248, &[lbl]);
    SpvBuilder::push(&mut b.funcs, 65, &[t_puv, p_col, v_ubo, c_0]);
    SpvBuilder::push(&mut b.funcs, 61, &[t_v4, r_col, p_col]);
    SpvBuilder::push(&mut b.funcs, 62, &[v_out, r_col]);
    SpvBuilder::push(&mut b.funcs, 253, &[]);
    SpvBuilder::push(&mut b.funcs, 56, &[]);
    b.finish()
}

#[test]
fn entry329_wave_bitwise_broadcast_elect_dxil_lavapipe_e2e() {
    let _gpu_guard = lock_gpu();
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!(
            "skipping entry329_wave_bitwise_broadcast_elect_dxil_lavapipe_e2e: no Vulkan ICD"
        );
        return;
    };
    let req_ops = VK_SUBGROUP_FEATURE_BASIC_BIT
        | VK_SUBGROUP_FEATURE_BALLOT_BIT
        | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
        | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    let sg_ops = vk_dev.subgroup_supported_operations();
    if (sg_ops & req_ops) != req_ops {
        eprintln!(
            "skipping wave bitwise/broadcast E2E: subgroup ops {sg_ops:#x} missing {req_ops:#x}"
        );
        return;
    }
    let info = vk_dev.adapter_info().clone();
    let has_i64 =
        vk_dev.supports_shader_int64() && vk_dev.supports_shader_subgroup_extended_types();
    // Size the workgroup to at least 64 threads (and at least the adapter's reported
    // subgroup size, rounded up to a power of two) so every subgroup across 4/8/16/32/64-lane
    // hardware is completely full and `(lane + 1) & (lane_count - 1)` always reads an active lane.
    let n_threads = (vk_dev.subgroup_size() as usize)
        .max(64)
        .next_power_of_two();

    let dxil_i32 = build_wave_i32_dxil_cs(n_threads as u32);
    let (c_pso_i32, _) = D3d12ExecComputePsoSpec::from_shader_container(
        32901,
        &dxil_i32,
        WaveTarget::Wave32,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile wave i32 DXIL");
    let u0_b = find_uav_binding(&c_pso_i32.bindings, 0);
    let u1_b = find_uav_binding(&c_pso_i32.bindings, 1);

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
    let mut in_bytes = Vec::with_capacity(n_threads * 4);
    let mut input_vals = Vec::with_capacity(n_threads);
    for i in 0..n_threads {
        let v = (0x5A00_00F0u32 ^ ((i as u32) << 8) ^ ((i as u32) * 0x0001_0003)) | 0x0000_0003;
        input_vals.push(v);
        in_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let out_size = n_threads * 32;
    let resources = [
        D3d12ExecResourceSpec {
            id: 32910,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: in_bytes.len() as u64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 32911,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: out_size as u64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let res = exec
        .execute_batch(
            &resources,
            &[(32910, in_bytes.as_slice())],
            &[(32911, out_size)],
            &[],
            &[c_pso_i32],
            &[D3d12ExecCommand::Dispatch {
                pso_id: 32901,
                bindings: vec![
                    uav_slot(u0_b, 32910, in_bytes.len() as u64),
                    uav_slot(u1_b, 32911, out_size as u64),
                ],
                x: 1,
                y: 1,
                z: 1,
            }],
            None,
        )
        .expect("execute wave i32 dispatch");
    let raw = &res.readback_buffers[0].1;
    let mut rows = Vec::with_capacity(n_threads);
    for t in 0..n_threads {
        let base = t * 32;
        let r = |idx: usize| -> u32 {
            let o = base + idx * 4;
            u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]])
        };
        rows.push([r(0), r(1), r(2), r(3), r(4), r(5), r(6), r(7)]);
    }
    let lane_count = rows[0][7] as usize;
    assert!(
        (1..=n_threads).contains(&lane_count) && lane_count.is_power_of_two(),
        "unexpected live subgroup size: {lane_count} (workgroup size {n_threads})"
    );
    let mut wave_start = 0usize;
    while wave_start < n_threads {
        let wave_end = (wave_start + lane_count).min(n_threads);
        let mut expected_and = u32::MAX;
        let mut expected_or = 0u32;
        let mut expected_xor = 0u32;
        for &v in &input_vals[wave_start..wave_end] {
            expected_and &= v;
            expected_or |= v;
            expected_xor ^= v;
        }
        let expected_first = input_vals[wave_start];
        for (t, &row) in rows.iter().enumerate().take(wave_end).skip(wave_start) {
            let lane = t - wave_start;
            assert_eq!(
                row[0], expected_and,
                "tid {t}: WaveActiveBitAnd.i32 mismatch"
            );
            assert_eq!(row[1], expected_or, "tid {t}: WaveActiveBitOr.i32 mismatch");
            assert_eq!(
                row[2], expected_xor,
                "tid {t}: WaveActiveBitXor.i32 mismatch"
            );
            assert_eq!(
                row[3], expected_first,
                "tid {t}: WaveReadLaneFirst.i32 mismatch"
            );
            let next_tid = wave_start + ((lane + 1) & (lane_count - 1));
            assert_eq!(
                row[4], input_vals[next_tid],
                "tid {t}: WaveReadLaneAt.i32 mismatch"
            );
            assert_eq!(
                row[5],
                u32::from(lane == 0),
                "tid {t}: WaveIsFirstLane mismatch"
            );
            assert_eq!(row[6], lane as u32, "tid {t}: WaveGetLaneIndex mismatch");
            assert_eq!(
                row[7], lane_count as u32,
                "tid {t}: WaveGetLaneCount mismatch"
            );
        }
        wave_start = wave_end;
    }

    if has_i64 {
        let n64 = n_threads;
        let dxil_i64 = build_wave_i64_dxil_cs(n64 as u32);
        let (c_pso_i64, _) = D3d12ExecComputePsoSpec::from_shader_container(
            32902,
            &dxil_i64,
            WaveTarget::Wave32,
            None,
            (info.vendor_id, info.device_id, 1),
            None,
        )
        .expect("compile wave i64 DXIL");
        let u0_64 = find_uav_binding(&c_pso_i64.bindings, 0);
        let u1_64 = find_uav_binding(&c_pso_i64.bindings, 1);
        let mut in64_vals = Vec::with_capacity(n64);
        let mut in64_bytes = Vec::with_capacity(n64 * 8);
        for i in 0..n64 {
            let v = (0xA5A5_0000_0000_F00Du64 ^ ((i as u64) * 0x0101_0000_0003_0001))
                | 0x0000_0001_0000_0001;
            in64_vals.push(v);
            in64_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let out64_size = n64 * 64;
        let res64_specs = [
            D3d12ExecResourceSpec {
                id: 32920,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: in64_bytes.len() as u64,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 32921,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: out64_size as u64,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];
        let r64 = exec
            .execute_batch(
                &res64_specs,
                &[(32920, in64_bytes.as_slice())],
                &[(32921, out64_size)],
                &[],
                &[c_pso_i64],
                &[D3d12ExecCommand::Dispatch {
                    pso_id: 32902,
                    bindings: vec![
                        uav_slot(u0_64, 32920, in64_bytes.len() as u64),
                        uav_slot(u1_64, 32921, out64_size as u64),
                    ],
                    x: 1,
                    y: 1,
                    z: 1,
                }],
                None,
            )
            .expect("execute wave i64 dispatch");
        let buf = &r64.readback_buffers[0].1;
        let read_u64 = |off: usize| -> u64 {
            u64::from_le_bytes([
                buf[off],
                buf[off + 1],
                buf[off + 2],
                buf[off + 3],
                buf[off + 4],
                buf[off + 5],
                buf[off + 6],
                buf[off + 7],
            ])
        };
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let lc64 = read_u32(52) as usize;
        assert!(
            (1..=n64).contains(&lc64) && lc64.is_power_of_two(),
            "unexpected live i64 subgroup size: {lc64} (workgroup size {n64})"
        );
        let mut ws = 0usize;
        while ws < n64 {
            let we = (ws + lc64).min(n64);
            let mut e_and = u64::MAX;
            let mut e_or = 0u64;
            let mut e_xor = 0u64;
            for &v in &in64_vals[ws..we] {
                e_and &= v;
                e_or |= v;
                e_xor ^= v;
            }
            for t in ws..we {
                let b = t * 64;
                let lane = t - ws;
                assert_eq!(read_u64(b), e_and, "tid {t}: WaveActiveBitAnd.i64");
                assert_eq!(read_u64(b + 8), e_or, "tid {t}: WaveActiveBitOr.i64");
                assert_eq!(read_u64(b + 16), e_xor, "tid {t}: WaveActiveBitXor.i64");
                assert_eq!(
                    read_u64(b + 24),
                    in64_vals[ws],
                    "tid {t}: WaveReadLaneFirst.i64"
                );
                let nt = ws + ((lane + 1) & (lc64 - 1));
                assert_eq!(
                    read_u64(b + 32),
                    in64_vals[nt],
                    "tid {t}: WaveReadLaneAt.i64"
                );
                assert_eq!(read_u32(b + 48), lane as u32, "tid {t}: i64 lane index");
            }
            ws = we;
        }
        eprintln!(
            "entry329_wave_bitwise_broadcast_elect_dxil_lavapipe_e2e: PASS (i32 subgroup={lane_count}, i64 subgroup={lc64})"
        );
    } else {
        eprintln!(
            "entry329_wave_bitwise_broadcast_elect_dxil_lavapipe_e2e: PASS (i32 subgroup={lane_count}; i64 skipped)"
        );
    }
}

#[test]
fn entry329_rawbuf_multi_width_dxil_lavapipe_e2e() {
    let _gpu_guard = lock_gpu();
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!("skipping entry329_rawbuf_multi_width_dxil_lavapipe_e2e: no Vulkan ICD");
        return;
    };
    let info = vk_dev.adapter_info().clone();
    let has_i16 = vk_dev.supports_shader_int16();
    let has_i64 = vk_dev.supports_shader_int64();
    let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

    // 1. 16-bit RawBufferLoad/Store with sub-dword byte offset 2, load mask 0xF, sparse store mask 0x5.
    if has_i16 {
        let dxil_16 = build_rawbuf_copy_dxil_cs("i16", 2, 0xF, 18, 0x5, 2);
        let (c_pso_16, _) = D3d12ExecComputePsoSpec::from_shader_container(
            32931,
            &dxil_16,
            WaveTarget::Wave32,
            None,
            (info.vendor_id, info.device_id, 1),
            None,
        )
        .expect("compile rawbuf i16 DXIL");
        let u0_16 = find_uav_binding(&c_pso_16.bindings, 0);
        let mut init = vec![0xA5u8; 64];
        init[2..4].copy_from_slice(&0x1122u16.to_le_bytes());
        init[4..6].copy_from_slice(&0x3344u16.to_le_bytes());
        init[6..8].copy_from_slice(&0x5566u16.to_le_bytes());
        init[8..10].copy_from_slice(&0x7788u16.to_le_bytes());
        let res = exec
            .execute_batch(
                &[D3d12ExecResourceSpec {
                    id: 32930,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 64,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                }],
                &[(32930, init.as_slice())],
                &[(32930, 64)],
                &[],
                &[c_pso_16],
                &[D3d12ExecCommand::Dispatch {
                    pso_id: 32931,
                    bindings: vec![uav_slot(u0_16, 32930, 64)],
                    x: 1,
                    y: 1,
                    z: 1,
                }],
                None,
            )
            .expect("execute rawbuf i16 dispatch");
        let out = &res.readback_buffers[0].1;
        assert_eq!(&out[16..18], &[0xA5, 0xA5], "i16 RMW lo sentinel preserved");
        assert_eq!(u16::from_le_bytes([out[18], out[19]]), 0x1122, "i16 lane 0");
        assert_eq!(&out[20..22], &[0xA5, 0xA5], "i16 skipped lane 1 preserved");
        assert_eq!(u16::from_le_bytes([out[22], out[23]]), 0x5566, "i16 lane 2");
        assert_eq!(&out[24..26], &[0xA5, 0xA5], "i16 skipped lane 3 preserved");
    }

    // 2. 32-bit RawBufferLoad/Store with non-zero byte offset 16 -> 32, sparse mask 0xA (y, w).
    {
        let dxil_32 = build_rawbuf_copy_dxil_cs("i32", 16, 0xF, 32, 0xA, 4);
        let (c_pso_32, _) = D3d12ExecComputePsoSpec::from_shader_container(
            32941,
            &dxil_32,
            WaveTarget::Wave32,
            None,
            (info.vendor_id, info.device_id, 1),
            None,
        )
        .expect("compile rawbuf i32 DXIL");
        let u0_32 = find_uav_binding(&c_pso_32.bindings, 0);
        let mut init = vec![0xCCu8; 64];
        for (i, val) in [0x1020_3040u32, 0x2233_4455, 0x3344_5566, 0x7788_99AA]
            .into_iter()
            .enumerate()
        {
            init[16 + i * 4..20 + i * 4].copy_from_slice(&val.to_le_bytes());
        }
        let res = exec
            .execute_batch(
                &[D3d12ExecResourceSpec {
                    id: 32940,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 64,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                }],
                &[(32940, init.as_slice())],
                &[(32940, 64)],
                &[],
                &[c_pso_32],
                &[D3d12ExecCommand::Dispatch {
                    pso_id: 32941,
                    bindings: vec![uav_slot(u0_32, 32940, 64)],
                    x: 1,
                    y: 1,
                    z: 1,
                }],
                None,
            )
            .expect("execute rawbuf i32 dispatch");
        let out = &res.readback_buffers[0].1;
        let read_u32 = |o: usize| u32::from_le_bytes([out[o], out[o + 1], out[o + 2], out[o + 3]]);
        assert_eq!(read_u32(32), 0xCCCC_CCCC, "i32 masked lane 0 preserved");
        assert_eq!(read_u32(36), 0x2233_4455, "i32 lane 1 (y) mismatch");
        assert_eq!(read_u32(40), 0xCCCC_CCCC, "i32 masked lane 2 preserved");
        assert_eq!(read_u32(44), 0x7788_99AA, "i32 lane 3 (w) mismatch");
    }

    // 3. 64-bit RawBufferLoad/Store with non-zero byte offset 4 -> 32, load mask 0x3, store mask 0x5.
    if has_i64 {
        let dxil_64 = build_rawbuf_copy_dxil_cs("i64", 4, 0x3, 32, 0x5, 4);
        let (c_pso_64, _) = D3d12ExecComputePsoSpec::from_shader_container(
            32951,
            &dxil_64,
            WaveTarget::Wave32,
            None,
            (info.vendor_id, info.device_id, 1),
            None,
        )
        .expect("compile rawbuf i64 DXIL");
        let u0_64 = find_uav_binding(&c_pso_64.bindings, 0);
        let mut init = vec![0x5Au8; 96];
        let v0 = 0x0123_4567_89AB_CDEFu64;
        let v1 = 0xFEDC_BA98_7654_3210u64;
        init[4..12].copy_from_slice(&v0.to_le_bytes());
        init[12..20].copy_from_slice(&v1.to_le_bytes());
        let res = exec
            .execute_batch(
                &[D3d12ExecResourceSpec {
                    id: 32950,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 96,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                }],
                &[(32950, init.as_slice())],
                &[(32950, 96)],
                &[],
                &[c_pso_64],
                &[D3d12ExecCommand::Dispatch {
                    pso_id: 32951,
                    bindings: vec![uav_slot(u0_64, 32950, 96)],
                    x: 1,
                    y: 1,
                    z: 1,
                }],
                None,
            )
            .expect("execute rawbuf i64 dispatch");
        let out = &res.readback_buffers[0].1;
        let read_u64 = |o: usize| {
            u64::from_le_bytes([
                out[o],
                out[o + 1],
                out[o + 2],
                out[o + 3],
                out[o + 4],
                out[o + 5],
                out[o + 6],
                out[o + 7],
            ])
        };
        assert_eq!(read_u64(32), v0, "i64 lane 0 mismatch");
        assert_eq!(
            read_u64(40),
            0x5A5A_5A5A_5A5A_5A5Au64,
            "i64 skipped lane 1 preserved"
        );
        assert_eq!(read_u64(48), 0, "i64 lane 2 zero-filled from load mask 0x3");
        assert_eq!(
            read_u64(56),
            0x5A5A_5A5A_5A5A_5A5Au64,
            "i64 skipped lane 3 preserved"
        );
    }
    eprintln!("entry329_rawbuf_multi_width_dxil_lavapipe_e2e: PASS (i16={has_i16}, i32=true, i64={has_i64})");
}

#[test]
fn entry329_coalesced_barrier_chain_copy_compute_graphics_lavapipe_e2e() {
    let _gpu_guard = lock_gpu();
    let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
        eprintln!(
            "skipping entry329_coalesced_barrier_chain_copy_compute_graphics_lavapipe_e2e: no Vulkan ICD"
        );
        return;
    };
    let info = vk_dev.adapter_info().clone();
    let dxil_cs = build_compute_tint_dxil_cs();
    let (c_pso, _) = D3d12ExecComputePsoSpec::from_shader_container(
        32970,
        &dxil_cs,
        WaveTarget::Wave32,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .expect("compile compute tint DXIL");
    let cs_u0 = find_uav_binding(&c_pso.bindings, 0);

    let g_pso = D3d12ExecGraphicsPsoSpec {
        id: 32971,
        vs_spirv: build_fullscreen_vs_spirv(),
        gs_spirv: None,
        as_spirv: None,
        ms_spirv: None,
        ps_spirv: Some(build_constant_color_fs_spirv()),
        bindings: vec![D3d12ExecShaderBindingSpec {
            kind: 0, // CBV
            register: 0,
            space: 0,
            spirv_binding: 0,
        }],
        vs_inputs: Vec::new(),
        input_elements: Vec::new(),
        fill_mode: 3, // SOLID
        cull_mode: 1, // NONE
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
        src_blend: [1; 8],
        dst_blend: [0; 8],
        blend_op: [1; 8],
        src_blend_alpha: [1; 8],
        dst_blend_alpha: [0; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
        num_rts: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
    };

    let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
    let resources = [
        D3d12ExecResourceSpec {
            id: 32960,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 64,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 32961,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 64,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 32962,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 32963,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 32964,
            kind: D3d12ExecResourceKind::Texture2D {
                width: 4,
                height: 4,
                mip_levels: 1,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                is_depth: false,
                is_rtv: true,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 32965,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256 * 4,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];
    let mut src_data = vec![0u8; 64];
    src_data[0..4].copy_from_slice(&0x1020_3040u32.to_le_bytes());
    let mut color_cb = vec![0u8; 256];
    for (i, f) in [0.25f32, 0.50, 0.75, 1.0].into_iter().enumerate() {
        color_cb[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }

    // Warm up resource creation & PSOs so telemetry measures strictly the Copy->Compute->Graphics batch.
    exec.execute_batch(
        &resources,
        &[(32960, src_data.as_slice()), (32962, color_cb.as_slice())],
        &[],
        std::slice::from_ref(&g_pso),
        std::slice::from_ref(&c_pso),
        &[],
        None,
    )
    .expect("warmup resources and psos");
    exec.reset_barrier_telemetry();

    let all_subres = [u32::MAX, 0, 0, 0, 0, 0];
    let commands = vec![
        // 1. Copy pass
        D3d12ExecCommand::CopyBufferRegion {
            dst_id: 32961,
            dst_offset: 0,
            src_id: 32960,
            src_offset: 0,
            num_bytes: 64,
        },
        // 2. Run of 4 consecutive mixed barriers (Enhanced Global + Buffer + Texture + Legacy Buffer)
        //    MUST coalesce into 1 vkCmdPipelineBarrier2 call.
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Global(
            D3d12ExecEnhancedGlobalBarrier {
                sync_before: D3d12BarrierSync::COPY.0,
                sync_after: D3d12BarrierSync::COMPUTE_SHADING.0,
                access_before: D3d12BarrierAccess::COPY_DEST.0,
                access_after: D3d12BarrierAccess::UNORDERED_ACCESS.0,
            },
        )]),
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Buffer(
            D3d12ExecEnhancedBufferBarrier {
                resource_id: 32961,
                offset: 0,
                size: 64,
                sync_before: D3d12BarrierSync::COPY.0,
                sync_after: D3d12BarrierSync::COMPUTE_SHADING.0,
                access_before: D3d12BarrierAccess::COPY_DEST.0,
                access_after: D3d12BarrierAccess::UNORDERED_ACCESS.0,
            },
        )]),
        D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
            D3d12ExecEnhancedTextureBarrier {
                resource_id: 32964,
                sync_before: D3d12BarrierSync::ALL.0,
                sync_after: D3d12BarrierSync::COMPUTE_SHADING.0,
                access_before: D3d12BarrierAccess::NO_ACCESS.0,
                access_after: D3d12BarrierAccess::SHADER_RESOURCE.0,
                layout_before: D3d12BarrierLayout::UNDEFINED.0,
                layout_after: D3d12BarrierLayout::SHADER_RESOURCE.0,
                subresources: all_subres,
                flags: 0,
            },
        )]),
        D3d12ExecCommand::ResourceBarrier {
            resource_id: 32961,
            before: 0x0000_0400, // COPY_DEST
            after: 0x0000_0008,  // UNORDERED_ACCESS
        },
        // 3. Compute pass (reads 0x10203040 at [0], writes 0x11223344 at [16])
        D3d12ExecCommand::Dispatch {
            pso_id: 32970,
            bindings: vec![uav_slot(cs_u0, 32961, 64)],
            x: 1,
            y: 1,
            z: 1,
        },
        // 4. Run of 3 consecutive mixed barriers with sequential image chain on 32963
        //    (UNDEFINED -> COPY_DEST -> RENDER_TARGET) + UAV barrier on 32961.
        //    MUST fold the image chain and coalesce into 1 vkCmdPipelineBarrier2 call.
        D3d12ExecCommand::ResourceBarrier {
            resource_id: 32961,
            before: 0x0000_0008, // UNORDERED_ACCESS
            after: 0x0000_0008,  // UAV barrier
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: 32963,
            before: 0,          // COMMON
            after: 0x0000_0400, // COPY_DEST
        },
        D3d12ExecCommand::ResourceBarrier {
            resource_id: 32963,
            before: 0x0000_0400, // COPY_DEST
            after: 0x0000_0004,  // RENDER_TARGET
        },
        // 5. Graphics pass rendering constant RGBA (0.25, 0.50, 0.75, 1.0) into 32963.
        D3d12ExecCommand::SetRenderTargets {
            rtvs: vec![D3d12ExecRenderTarget::mip(32963, 0)],
            dsv: None,
        },
        D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
        D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
        D3d12ExecCommand::DrawInstanced {
            pso_id: 32971,
            bindings: vec![D3d12ExecBoundSlot {
                spirv_binding: 0,
                kind: 0, // CBV
                stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 32962,
                    offset: 0,
                    size: 256,
                },
            }],
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        // 6. Readback RT 32963 -> buffer 32965
        D3d12ExecCommand::CopyTextureToBuffer {
            dst_buf_id: 32965,
            dst_offset: 0,
            row_pitch: 256,
            width: 4,
            height: 4,
            src_tex_id: 32963,
            src_mip: 0,
            src_array_slice: 0,
        },
    ];

    let res = exec
        .execute_batch(
            &resources,
            &[],
            &[(32961, 64), (32965, 256 * 4)],
            &[g_pso],
            &[c_pso],
            &commands,
            None,
        )
        .expect("execute coalesced copy->compute->graphics batch");

    let t = exec.barrier_telemetry();
    eprintln!("entry329 barrier telemetry: {t:?}");
    assert_eq!(
        t.input_barrier_commands, 7,
        "expected 4 + 3 explicit barrier commands in telemetry"
    );
    assert!(
        t.consecutive_runs_coalesced >= 2,
        "expected both consecutive runs to be coalesced, got {}",
        t.consecutive_runs_coalesced
    );
    assert!(
        t.pipeline_barrier_calls < t.input_barrier_commands,
        "expected fewer vkCmdPipelineBarrier2 calls ({}) than input barrier commands ({})",
        t.pipeline_barrier_calls,
        t.input_barrier_commands
    );
    assert!(
        t.image_chain_folds >= 1,
        "expected COPY_DEST -> RENDER_TARGET chain fold, got {}",
        t.image_chain_folds
    );

    let buf_out = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 32961)
        .unwrap()
        .1;
    let computed = u32::from_le_bytes([buf_out[16], buf_out[17], buf_out[18], buf_out[19]]);
    assert_eq!(
        computed, 0x1122_3344,
        "Copy -> Compute barrier ordering/visibility failed"
    );

    let px = &res
        .readback_buffers
        .iter()
        .find(|(id, _)| *id == 32965)
        .unwrap()
        .1[0..4];
    assert!(
        (62..=66).contains(&px[0])
            && (126..=130).contains(&px[1])
            && (189..=193).contains(&px[2])
            && px[3] == 255,
        "unexpected graphics RT pixel {px:?}"
    );
    eprintln!(
        "entry329_coalesced_barrier_chain_copy_compute_graphics_lavapipe_e2e: PASS (calls={} vs input_cmds={}, folds={}, px={px:?})",
        t.pipeline_barrier_calls, t.input_barrier_commands, t.image_chain_folds
    );
}
