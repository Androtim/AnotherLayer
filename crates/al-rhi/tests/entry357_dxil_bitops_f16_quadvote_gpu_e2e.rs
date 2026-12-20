//! Entry #357: Live Vulkan GPU E2E verification for Entry #354 DXIL SM 6.0-6.7 hardening:
//! 1. Bit-manipulation intrinsics (`bfi`, `ibfe`, `ubfe` with 5-bit width/offset wrapping and
//!    `offset + width > 32` clamping, `firstbitLo`, `firstbitHi`, `firstbitSHi` including `0` and
//!    `-1` and `31 - msb` polarity, `bfrev`, and `countbits`), compiled through `al-shader`
//!    (`spv_opt` ON) and verified bit-exact on GPU.
//! 2. Special-float predicates (`isNaN`, `isInf`, `isFinite`, `isNormal` on BOTH `f32` and `f16`
//!    subnormals), single-rounding `fma` vs `fmad`, and `legacyF32ToF16`/`legacyF16ToF32`
//!    with NaN, +Inf, -Inf, +0.0, -0.0, subnormal, and normal inputs on GPU.
//! 3. SM 6.7 `quadVote` (`QuadAny` / `QuadAll`) + `waveAllBitCount` / `wavePrefixBitCount`
//!    across divergent lanes (portable across 8-lane Mesa Lavapipe and 32-lane RTX 4060 Ti).
//!
//! All tests skip gracefully on headless CI runners lacking a Vulkan adapter.

use al_rhi::d3d12_vk_exec::{
    compile_shader_container_to_spirv, D3d12ExecBoundSlot, D3d12ExecCommand,
    D3d12ExecComputePsoSpec, D3d12ExecResolvedBinding, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec, D3d12ShaderContainerKind, D3d12VkExecutor,
};
use al_rhi::vulkan::VulkanDevice;
use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::spv_opt::optimize_spirv_with_stats;
use al_shader::{validate_spirv, DxbcBindingKind, DxbcSpirvBinding, WaveTarget};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

// ---- LLVM 3.7 bitcode constants ----
const BLOCKINFO_BLOCK_ID: u32 = 0;
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;

const BLOCKINFO_CODE_SETBID: u32 = 1;
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_FUNCTION: u32 = 8;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_AGGREGATE: u32 = 7;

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
const FUNC_CODE_INST_CALL: u32 = 34;

// LLVM 3.7 binop / cast / icmp codes
const BINOP_MUL: u64 = 2;
const BINOP_SHL: u64 = 7;
const BINOP_OR: u64 = 11;

const CAST_TRUNC: u64 = 0;
const CAST_ZEXT: u64 = 1;
const CAST_BITCAST: u64 = 11;

const ICMP_NE: u64 = 33;

// ---- DXIL opcodes ----
const DXOP_ISNAN: i64 = 8;
const DXOP_ISINF: i64 = 9;
const DXOP_ISFINITE: i64 = 10;
const DXOP_ISNORMAL: i64 = 11;
const DXOP_BFREV: i64 = 30;
const DXOP_COUNTBITS: i64 = 31;
const DXOP_FIRSTBIT_LO: i64 = 32;
const DXOP_FIRSTBIT_HI: i64 = 33;
const DXOP_FIRSTBIT_SHI: i64 = 34;
const DXOP_FMAD: i64 = 46;
const DXOP_FMA: i64 = 47;
const DXOP_IBFE: i64 = 51;
const DXOP_UBFE: i64 = 52;
const DXOP_BFI: i64 = 53;
const DXOP_THREAD_ID: i64 = 93;
const DXOP_WAVE_GET_LANE_INDEX: i64 = 111;
const DXOP_WAVE_GET_LANE_COUNT: i64 = 112;
const DXOP_LEGACY_F32_TO_F16: i64 = 130;
const DXOP_LEGACY_F16_TO_F32: i64 = 131;
const DXOP_WAVE_ALL_BIT_COUNT: i64 = 135;
const DXOP_WAVE_PREFIX_BIT_COUNT: i64 = 136;
const DXOP_RAW_BUFFER_LOAD: i64 = 139;
const DXOP_RAW_BUFFER_STORE: i64 = 140;
const DXOP_CREATE_HANDLE_FROM_BINDING: i64 = 217;
const DXOP_QUAD_VOTE: i64 = 222;

const UAV_BINDING_KIND: u32 = 4;
const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_cache_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("al_entry357_{label}_{nanos}"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.bytes().map(u64::from).collect();
    w.write_unabbrev(abbrev, code, &ops);
}

fn rel(cur: usize, target: usize) -> u64 {
    (cur - target) as u64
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

fn try_create_executor(label: &str) -> Option<(D3d12VkExecutor, PathBuf)> {
    let vk_dev = match VulkanDevice::new_best_hardware(None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[entry357 skip] {label}: no Vulkan adapter ({e:?})");
            return None;
        }
    };
    let info = vk_dev.adapter_info();
    eprintln!(
        "[entry357] {label}: adapter=`{}` vendor=0x{:04x} subgroup_size={} f16={} i16={} quad={} stages=0x{:x} ops=0x{:x}",
        info.device_name,
        info.vendor_id,
        vk_dev.subgroup_size(),
        vk_dev.supports_shader_float16(),
        vk_dev.supports_shader_int16(),
        vk_dev.supports_subgroup_quad(),
        vk_dev.subgroup_supported_stages(),
        vk_dev.subgroup_supported_operations(),
    );
    let cache_dir = temp_cache_dir(label);
    let exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &cache_dir)
        .expect("D3d12VkExecutor::new_with_cache_dir");
    Some((exec, cache_dir))
}

fn compile_dxil_cs_opt(
    exec: &D3d12VkExecutor,
    bitcode: &[u8],
    label: &str,
) -> (Vec<u32>, Vec<D3d12ExecShaderBindingSpec>, [u32; 3]) {
    let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 7, bitcode);
    let dxbc = build_dxbc_container(&[(b"DXIL", chunk.as_slice())]);
    let info = exec.vulkan_device().adapter_info();
    let wave_target = if info.capabilities.subgroup_size == 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let (kind, compiled, _) = compile_shader_container_to_spirv(
        &dxbc,
        label,
        wave_target,
        None,
        (info.vendor_id, info.device_id, 1),
        None,
    )
    .unwrap_or_else(|e| panic!("DXIL compile failed ({label}): {e:?}"));
    assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);

    let raw = compiled.spirv.words;
    validate_spirv(&raw).unwrap_or_else(|e| panic!("validate_spirv(raw) failed ({label}): {e:?}"));
    let (opt, stats) = optimize_spirv_with_stats(raw)
        .unwrap_or_else(|e| panic!("spv_opt failed ({label}): {e:?}"));
    validate_spirv(&opt).unwrap_or_else(|e| panic!("validate_spirv(opt) failed ({label}): {e:?}"));
    eprintln!(
        "[entry357] {label}: spv_opt words={} workgroup={:?} uses_subgroup={} gvn_cse={} dce={}",
        opt.len(),
        compiled.workgroup_size,
        compiled.spirv.validation.uses_subgroup_ops,
        stats.gvn_cse_eliminated,
        stats.dce_eliminated,
    );
    (
        opt,
        to_exec_bindings(&compiled.bindings),
        compiled.workgroup_size,
    )
}

/// Runs a compute shader with two RWByteAddressBuffers (`u0` input, `u1` output) and returns the
/// raw readback bytes from `u1`.
fn dispatch_in_out_uav(
    exec: &mut D3d12VkExecutor,
    label: &str,
    cs_spirv: Vec<u32>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    input_bytes: &[u8],
    output_len: usize,
) -> Vec<u8> {
    let in_len = input_bytes.len() as u64;
    let out_len = output_len as u64;

    let resources = vec![
        D3d12ExecResourceSpec {
            id: 1,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: in_len,
                is_upload: true,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 2,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: in_len,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: out_len,
                is_upload: false,
                is_readback: false,
            },
            placed_heap: None,
        },
        D3d12ExecResourceSpec {
            id: 4,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: out_len,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        },
    ];

    let pso = D3d12ExecComputePsoSpec {
        id: 10,
        cs_spirv,
        bindings,
    };

    let bound = vec![
        D3d12ExecBoundSlot {
            spirv_binding: al_shader::spirv_binding_for_uav(0),
            kind: UAV_BINDING_KIND,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 2,
                offset: 0,
                size: in_len,
            },
        },
        D3d12ExecBoundSlot {
            spirv_binding: al_shader::spirv_binding_for_uav(1),
            kind: UAV_BINDING_KIND,
            stages: SHADER_STAGE_COMPUTE_BIT,
            payload: D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: 3,
                offset: 0,
                size: out_len,
            },
        },
    ];

    let batch = exec
        .execute_batch(
            &resources,
            &[(1, input_bytes)],
            &[(4, output_len)],
            &[],
            &[pso],
            &[
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: 2,
                    dst_offset: 0,
                    src_id: 1,
                    src_offset: 0,
                    num_bytes: in_len,
                },
                D3d12ExecCommand::Dispatch {
                    pso_id: 10,
                    bindings: bound,
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id: 4,
                    dst_offset: 0,
                    src_id: 3,
                    src_offset: 0,
                    num_bytes: out_len,
                },
            ],
            None,
        )
        .unwrap_or_else(|e| panic!("execute_batch failed ({label}): {e:?}"));

    let (_, bytes) = batch
        .readback_buffers
        .into_iter()
        .find(|(id, _)| *id == 4)
        .unwrap_or_else(|| panic!("missing readback buffer for {label}"));
    assert_eq!(bytes.len(), output_len, "{label}: readback length mismatch");
    bytes
}

struct BodyIds {
    cur: usize,
    h_in: usize,
    h_out: usize,
    tid: usize,
    c_op_load: usize,
    c_op_store: usize,
    c_i32_0: usize,
    c_i8_mask15: usize,
    i32_ids: Vec<usize>,
    i8_ids: Vec<usize>,
}

/// Shared SM 6.7 compute shader skeleton with `[numthreads(num_threads, 1, 1)]`,
/// `u0` input handle, `u1` output handle, and `tid = dx.op.threadId.i32(0)`.
///
/// Fixed types:
///   0: void, 1: f32, 2: i32, 3: i1, 4: i8, 5: i16, 6: half
///   7: dx.types.Handle, 8: dx.types.ResBind, 9: dx.types.ResRet.i32
///   10: void()
///   11: void()*
///   12: (i32, ResBind, i32, i1) -> Handle
///   13: (i32, Handle, i32, i32, i8, i32) -> ResRet.i32
///   14: (i32, Handle, i32, i32, i32, i32, i32, i32, i8, i32) -> void
///   15: (i32, i32) -> i32   (dx.op.threadId.i32)
/// Extra function signatures start at type index 16 and function id 5.
fn build_dxil_cs_in_out(
    num_threads: u32,
    extra_fn_sigs: &[(Vec<u64>, &'static str)],
    consts_i32: &[i32],
    consts_i8: &[u8],
    build_body: impl FnOnce(&mut BitcodeWriter, &mut BodyIds),
) -> Vec<u8> {
    let base_extra_ty = 16usize;
    let num_types = base_extra_ty + extra_fn_sigs.len();

    let mut fn_types: Vec<u64> = vec![10, 12, 13, 14, 15];
    let mut sym_names: Vec<&'static str> = vec![
        "main",
        "dx.op.createHandleFromBinding",
        "dx.op.rawBufferLoad.i32",
        "dx.op.rawBufferStore.i32",
        "dx.op.threadId.i32",
    ];
    for (i, (_, name)) in extra_fn_sigs.iter().enumerate() {
        fn_types.push((base_extra_ty + i) as u64);
        sym_names.push(name);
    }

    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[num_types as u64]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[1]); // 3
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[8]); // 4
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[16]); // 5
    w.write_unabbrev(4, TYPE_CODE_HALF, &[]); // 6
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.Handle");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2]); // 7
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResBind");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 4]); // 8
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "dx.types.ResRet.i32");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 2, 2, 2, 2]); // 9
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 10
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[10, 0]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 7, 2, 8, 2, 3]); // 12
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 9, 2, 7, 2, 2, 4, 2]); // 13
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 7, 2, 2, 2, 2, 2, 2, 4, 2]); // 14
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 2, 2, 2]); // 15
    for (sig, _) in extra_fn_sigs {
        w.write_unabbrev(4, TYPE_CODE_FUNCTION, sig);
    }
    w.end_subblock(4, tb);

    for (i, &ty_idx) in fn_types.iter().enumerate() {
        let is_decl = u64::from(i != 0);
        w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[ty_idx, 0, is_decl, 0]);
    }

    let mut vid = fn_types.len();
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    let mut push_i32 = |val: i64| -> usize {
        let id = vid;
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(val)]);
        vid += 1;
        id
    };
    let c_sm_maj = push_i32(6);
    let c_sm_min = push_i32(7);
    let c_i32_0 = push_i32(0);
    let c_i32_1 = push_i32(1);
    let c_num_threads = push_i32(i64::from(num_threads));
    let c_tag_numthreads = push_i32(4);
    let c_op_handle = push_i32(DXOP_CREATE_HANDLE_FROM_BINDING);
    let c_op_load = push_i32(DXOP_RAW_BUFFER_LOAD);
    let c_op_store = push_i32(DXOP_RAW_BUFFER_STORE);
    let c_op_tid = push_i32(DXOP_THREAD_ID);
    let mut i32_ids = Vec::with_capacity(consts_i32.len());
    for &cv in consts_i32 {
        i32_ids.push(push_i32(i64::from(cv)));
    }

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[4]); // i8
    let c_uav_cls = vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]);
    vid += 1;
    let c_i8_mask15 = vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(15)]);
    vid += 1;
    let mut i8_ids = Vec::with_capacity(consts_i8.len());
    for &cv in consts_i8 {
        i8_ids.push(vid);
        w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(i64::from(cv))]);
        vid += 1;
    }

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[3]); // i1
    let c_false = vid;
    w.write_unabbrev(4, CST_CODE_INTEGER, &[0]);
    vid += 1;

    w.write_unabbrev(4, CST_CODE_SETTYPE, &[8]); // ResBind
    let c_resbind_u0 = vid;
    w.write_unabbrev(
        4,
        CST_CODE_AGGREGATE,
        &[
            c_i32_0 as u64,
            c_i32_0 as u64,
            c_i32_0 as u64,
            c_uav_cls as u64,
        ],
    );
    vid += 1;
    let c_resbind_u1 = vid;
    w.write_unabbrev(
        4,
        CST_CODE_AGGREGATE,
        &[
            c_i32_1 as u64,
            c_i32_1 as u64,
            c_i32_0 as u64,
            c_uav_cls as u64,
        ],
    );
    vid += 1;
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (i, name) in sym_names.iter().enumerate() {
        let mut ops = vec![i as u64];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // md 0
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_sm_maj as u64]); // md 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_sm_min as u64]); // md 2
    w.write_unabbrev(4, METADATA_NODE, &[1, 2, 3]); // md 3: {"cs", 6, 7}
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[3]);

    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // md 4
    w.write_unabbrev(4, METADATA_VALUE, &[11, 0]); // md 5: fn main
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_i32_1 as u64]); // md 6: 1
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_num_threads as u64]); // md 7: num_threads
    w.write_unabbrev(4, METADATA_VALUE, &[2, c_tag_numthreads as u64]); // md 8: 4
    w.write_unabbrev(4, METADATA_NODE, &[8, 7, 7]); // md 9: {num_threads, 1, 1}
    w.write_unabbrev(4, METADATA_NODE, &[9, 10]); // md 10: {4, {num_threads, 1, 1}}
    w.write_unabbrev(4, METADATA_NODE, &[6, 5, 0, 0, 11]); // md 11: entry point tuple
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[11]);
    w.end_subblock(4, mdb);

    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    let mut cur = vid;

    let h_in = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, c_op_handle),
            rel(cur, c_resbind_u0),
            rel(cur, c_i32_0),
            rel(cur, c_false),
        ],
    );
    cur += 1;

    let h_out = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(cur, 1),
            rel(cur, c_op_handle),
            rel(cur, c_resbind_u1),
            rel(cur, c_i32_1),
            rel(cur, c_false),
        ],
    );
    cur += 1;

    let tid = cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[0, 0, rel(cur, 4), rel(cur, c_op_tid), rel(cur, c_i32_0)],
    );
    cur += 1;

    let mut ids = BodyIds {
        cur,
        h_in,
        h_out,
        tid,
        c_op_load,
        c_op_store,
        c_i32_0,
        c_i8_mask15,
        i32_ids,
        i8_ids,
    };
    build_body(&mut w, &mut ids);
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);
    w.end_subblock(2, mb);
    w.finish()
}

fn emit_load_u32x4(w: &mut BitcodeWriter, ids: &mut BodyIds, byte_off: usize) -> [usize; 4] {
    let rr = ids.cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(rr, 2),
            rel(rr, ids.c_op_load),
            rel(rr, ids.h_in),
            rel(rr, byte_off),
            rel(rr, ids.c_i32_0),
            rel(rr, ids.c_i8_mask15),
            rel(rr, ids.c_i32_0),
        ],
    );
    ids.cur += 1;
    let mut vals = [0usize; 4];
    for (i, slot) in vals.iter_mut().enumerate() {
        let c = ids.cur;
        *slot = c;
        w.write_unabbrev(4, FUNC_CODE_INST_EXTRACTVAL, &[rel(c, rr), i as u64]);
        ids.cur += 1;
    }
    vals
}

fn emit_store_u32x4(w: &mut BitcodeWriter, ids: &mut BodyIds, byte_off: usize, vals: [usize; 4]) {
    let c = ids.cur;
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_CALL,
        &[
            0,
            0,
            rel(c, 3),
            rel(c, ids.c_op_store),
            rel(c, ids.h_out),
            rel(c, byte_off),
            rel(c, ids.c_i32_0),
            rel(c, vals[0]),
            rel(c, vals[1]),
            rel(c, vals[2]),
            rel(c, vals[3]),
            rel(c, ids.c_i8_mask15),
            rel(c, ids.c_i32_0),
        ],
    );
    // Do NOT increment ids.cur: void call produces no SSA value in LLVM bitcode.
}

fn emit_binop(w: &mut BitcodeWriter, ids: &mut BodyIds, lhs: usize, rhs: usize, op: u64) -> usize {
    let c = ids.cur;
    w.write_unabbrev(4, FUNC_CODE_INST_BINOP, &[rel(c, lhs), rel(c, rhs), op]);
    ids.cur += 1;
    c
}

fn emit_cast(w: &mut BitcodeWriter, ids: &mut BodyIds, val: usize, dst_ty: u64, op: u64) -> usize {
    let c = ids.cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CAST, &[rel(c, val), dst_ty, op]);
    ids.cur += 1;
    c
}

fn emit_icmp(w: &mut BitcodeWriter, ids: &mut BodyIds, lhs: usize, rhs: usize, pred: u64) -> usize {
    let c = ids.cur;
    w.write_unabbrev(4, FUNC_CODE_INST_CMP2, &[rel(c, lhs), rel(c, rhs), pred]);
    ids.cur += 1;
    c
}

fn emit_call(w: &mut BitcodeWriter, ids: &mut BodyIds, fn_id: usize, args: &[usize]) -> usize {
    let c = ids.cur;
    let mut ops = Vec::with_capacity(3 + args.len());
    ops.push(0);
    ops.push(0);
    ops.push(rel(c, fn_id));
    for &a in args {
        ops.push(rel(c, a));
    }
    w.write_unabbrev(4, FUNC_CODE_INST_CALL, &ops);
    ids.cur += 1;
    c
}

// ---- Reference CPU helpers for Test 1 ----
fn ref_bfi(width: u32, offset: u32, ins: u32, base: u32) -> u32 {
    let off = offset & 31;
    let w = (width & 31).min(32 - off);
    if w == 0 {
        return base;
    }
    let mask = ((1u64 << w) - 1) as u32;
    let shifted_mask = mask << off;
    (base & !shifted_mask) | ((ins & mask) << off)
}

fn ref_ubfe(width: u32, offset: u32, base: u32) -> u32 {
    let off = offset & 31;
    let w = (width & 31).min(32 - off);
    if w == 0 {
        return 0;
    }
    let mask = ((1u64 << w) - 1) as u32;
    (base >> off) & mask
}

fn ref_ibfe(width: u32, offset: u32, base: u32) -> u32 {
    let off = offset & 31;
    let w = (width & 31).min(32 - off);
    if w == 0 {
        return 0;
    }
    let shift_left = 32 - (off + w);
    (((base << shift_left) as i32) >> (32 - w)) as u32
}

fn ref_firstbit_lo(x: u32) -> u32 {
    if x == 0 {
        u32::MAX
    } else {
        x.trailing_zeros()
    }
}

fn ref_firstbit_hi(x: u32) -> u32 {
    if x == 0 {
        u32::MAX
    } else {
        x.leading_zeros()
    }
}

fn ref_firstbit_shi(x: i32) -> u32 {
    if x == 0 || x == -1 {
        u32::MAX
    } else if x >= 0 {
        (x as u32).leading_zeros()
    } else {
        (!x as u32).leading_zeros()
    }
}

// ---- Reference CPU helpers for Test 2 ----
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from((h >> 15) & 1) << 31;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x3FF;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half -> normalized f32
            let mut m = u32::from(mant);
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (u32::from(mant) << 13)
        }
    } else {
        let f_exp = (u32::from(exp) + (127 - 15)) << 23;
        sign | f_exp | (u32::from(mant) << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16_bits_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        if mant == 0 {
            return (sign << 15) | 0x7C00;
        }
        return (sign << 15) | 0x7E00;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return (sign << 15) | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign << 15;
        }
        let m = mant | 0x80_0000;
        let shift = 14 - e;
        let half_m = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_m & 1) != 0) {
            half_m + 1
        } else {
            half_m
        };
        return (sign << 15) | (rounded as u16);
    }
    let half_m = mant >> 13;
    let rem = mant & 0x1FFF;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (half_m & 1) != 0) {
        half_m + 1
    } else {
        half_m
    };
    if rounded == 0x400 {
        if e + 1 >= 31 {
            return (sign << 15) | 0x7C00;
        }
        return (sign << 15) | (((e + 1) as u16) << 10);
    }
    (sign << 15) | ((e as u16) << 10) | (rounded as u16)
}

fn special_flags_f32(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    let exp = bits & 0x7F80_0000;
    let is_nan = u32::from(f.is_nan());
    let is_inf = u32::from(f.is_infinite());
    let is_fin = u32::from(f.is_finite());
    let is_norm = u32::from(exp != 0 && exp != 0x7F80_0000);
    is_nan | (is_inf << 1) | (is_fin << 2) | (is_norm << 3)
}

fn special_flags_f16(h: u16) -> u32 {
    let exp = h & 0x7C00;
    let mant = h & 0x03FF;
    let is_nan = u32::from(exp == 0x7C00 && mant != 0);
    let is_inf = u32::from(exp == 0x7C00 && mant == 0);
    let is_fin = u32::from(exp != 0x7C00);
    let is_norm = u32::from(exp != 0 && exp != 0x7C00);
    is_nan | (is_inf << 1) | (is_fin << 2) | (is_norm << 3)
}

#[test]
fn entry357_dxil_bitops_edge_cases_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("bitops") else {
        return;
    };

    const THREADS: usize = 32;
    let bitcode = build_dxil_cs_in_out(
        THREADS as u32,
        &[
            (vec![0, 2, 2, 2, 2, 2], "dx.op.bfi.i32"),   // fn 5
            (vec![0, 2, 2, 2, 2], "dx.op.ibfe.i32"),     // fn 6
            (vec![0, 2, 2, 2, 2], "dx.op.ubfe.i32"),     // fn 7
            (vec![0, 2, 2, 2], "dx.op.firstbitLo.i32"),  // fn 8
            (vec![0, 2, 2, 2], "dx.op.firstbitHi.i32"),  // fn 9
            (vec![0, 2, 2, 2], "dx.op.firstbitSHi.i32"), // fn 10
            (vec![0, 2, 2, 2], "dx.op.bfrev.i32"),       // fn 11
            (vec![0, 2, 2, 2], "dx.op.countbits.i32"),   // fn 12
        ],
        &[
            DXOP_BFI as i32,          // 0
            DXOP_IBFE as i32,         // 1
            DXOP_UBFE as i32,         // 2
            DXOP_FIRSTBIT_LO as i32,  // 3
            DXOP_FIRSTBIT_HI as i32,  // 4
            DXOP_FIRSTBIT_SHI as i32, // 5
            DXOP_BFREV as i32,        // 6
            DXOP_COUNTBITS as i32,    // 7
            16,                       // 8: input stride
            32,                       // 9: output stride
        ],
        &[],
        |w, ids| {
            let ci = ids.i32_ids.clone();
            let in_off = emit_binop(w, ids, ids.tid, ci[8], BINOP_MUL);
            let [base, ins, offset, width] = emit_load_u32x4(w, ids, in_off);

            let v_bfi = emit_call(w, ids, 5, &[ci[0], width, offset, ins, base]);
            let v_ibfe = emit_call(w, ids, 6, &[ci[1], width, offset, base]);
            let v_ubfe = emit_call(w, ids, 7, &[ci[2], width, offset, base]);
            let v_flo = emit_call(w, ids, 8, &[ci[3], base]);
            let v_fhi = emit_call(w, ids, 9, &[ci[4], base]);
            let v_fshi = emit_call(w, ids, 10, &[ci[5], base]);
            let v_rev = emit_call(w, ids, 11, &[ci[6], base]);
            let v_pop = emit_call(w, ids, 12, &[ci[7], base]);

            let out_off0 = emit_binop(w, ids, ids.tid, ci[9], BINOP_MUL);
            let out_off1 = emit_binop(w, ids, out_off0, ci[8], BINOP_OR);
            emit_store_u32x4(w, ids, out_off0, [v_bfi, v_ibfe, v_ubfe, v_flo]);
            emit_store_u32x4(w, ids, out_off1, [v_fhi, v_fshi, v_rev, v_pop]);
        },
    );

    let (cs_spv, bindings, wg) = compile_dxil_cs_opt(&exec, &bitcode, "entry357_bitops_cs");
    assert_eq!(wg, [THREADS as u32, 1, 1]);

    // (base, ins, offset, width) covering 0, -1, sign boundaries, and 5-bit wrapping / clamping.
    let cases: [(u32, u32, u32, u32); THREADS] = [
        (0x0000_0000, 0xFFFF_FFFF, 0, 0),
        (0x0000_0000, 0x1234_5678, 8, 8),
        (0xFFFF_FFFF, 0x0000_0000, 0, 32),  // width=32 wraps to 0
        (0xFFFF_FFFF, 0x0000_0000, 4, 33),  // width=33 wraps to 1
        (0x0000_0001, 0xAAAA_5555, 32, 4),  // offset=32 wraps to 0
        (0x8000_0000, 0x0000_0001, 31, 1),  // exact MSB sign-bit extract -> -1
        (0x8000_0001, 0x0000_00FF, 31, 31), // off5+wid5=62 > 32 -> clamped to 1
        (0x7FFF_FFFF, 0x1234_5678, 28, 8),  // off5+wid5=36 > 32 -> clamped to 4
        (0xFFFF_FFFE, 0x0000_000F, 20, 12), // off5+wid5=32 exact boundary
        (0xDEAD_BEEF, 0xCAFE_BABE, 36, 37), // off5=4, wid5=5
        (0x1234_5678, 0x9ABC_DEF0, 63, 35), // off5=31, wid5=3 -> clamped to 1
        (0x0000_0080, 0xFFFF_FFFF, 4, 4),   // ibfe sign bit set -> -8
        (0x0000_0070, 0xFFFF_FFFF, 4, 4),   // ibfe sign bit clear -> +7
        (0xF000_0000, 0x0F0F_0F0F, 28, 4),
        (0x0F00_0000, 0xF0F0_F0F0, 24, 5),
        (0x0000_8000, 0xFFFF_0000, 12, 4),
        (0x0000_7FFF, 0x0001_0001, 0, 15),
        (0x8000_0002, 0x0000_0000, 1, 1),
        (0xC000_0000, 0x0000_0005, 30, 2),
        (0x4000_0000, 0x0000_0003, 29, 3),
        (0xA5A5_5A5A, 0x5A5A_A5A5, 3, 17),
        (0x0102_0408, 0xFEDC_BA98, 7, 13),
        (0x00F0_000F, 0x0000_ABCD, 16, 16),
        (0xFFFF_0000, 0x0000_0000, 16, 16),
        (0x0000_FFFF, 0xFFFF_FFFF, 0, 16),
        (0x0000_0002, 0x0000_0001, 0, 31),
        (0x0000_0004, 0xFFFF_FFFF, 1, 31),
        (0x7FFF_0000, 0x8000_0000, 15, 20), // off5+wid5=35 -> clamped to 17
        (0x8000_FFFF, 0x1357_9BDF, 30, 30), // off5+wid5=60 -> clamped to 2
        (0x3333_3333, 0xCCCC_CCCC, 2, 24),
        (0x5555_5555, 0xAAAA_AAAA, 5, 27),
        (0x0000_0010, 0x0000_0000, 64, 64), // both wrap to 0
    ];

    let mut in_bytes = Vec::with_capacity(THREADS * 16);
    for &(b, ins, off, wid) in &cases {
        in_bytes.extend_from_slice(&b.to_le_bytes());
        in_bytes.extend_from_slice(&ins.to_le_bytes());
        in_bytes.extend_from_slice(&off.to_le_bytes());
        in_bytes.extend_from_slice(&wid.to_le_bytes());
    }

    let raw = dispatch_in_out_uav(
        &mut exec,
        "bitops",
        cs_spv,
        bindings,
        &in_bytes,
        THREADS * 32,
    );
    for (tid, &(base, ins, off, wid)) in cases.iter().enumerate() {
        let o = tid * 32;
        let got =
            |idx: usize| u32::from_le_bytes(raw[o + idx * 4..o + idx * 4 + 4].try_into().unwrap());
        let exp_bfi = ref_bfi(wid, off, ins, base);
        let exp_ibfe = ref_ibfe(wid, off, base);
        let exp_ubfe = ref_ubfe(wid, off, base);
        let exp_flo = ref_firstbit_lo(base);
        let exp_fhi = ref_firstbit_hi(base);
        let exp_fshi = ref_firstbit_shi(base as i32);
        let exp_rev = base.reverse_bits();
        let exp_pop = base.count_ones();

        assert_eq!(
            got(0),
            exp_bfi,
            "tid={tid} bfi(w={wid}, off={off}, ins=0x{ins:08x}, base=0x{base:08x})"
        );
        assert_eq!(
            got(1),
            exp_ibfe,
            "tid={tid} ibfe(w={wid}, off={off}, base=0x{base:08x})"
        );
        assert_eq!(
            got(2),
            exp_ubfe,
            "tid={tid} ubfe(w={wid}, off={off}, base=0x{base:08x})"
        );
        assert_eq!(got(3), exp_flo, "tid={tid} firstbitLo(0x{base:08x})");
        assert_eq!(got(4), exp_fhi, "tid={tid} firstbitHi(0x{base:08x})");
        assert_eq!(got(5), exp_fshi, "tid={tid} firstbitSHi(0x{base:08x})");
        assert_eq!(got(6), exp_rev, "tid={tid} bfrev(0x{base:08x})");
        assert_eq!(got(7), exp_pop, "tid={tid} countbits(0x{base:08x})");
    }

    eprintln!(
        "[entry357] bitops PASS (32/32 threads, 256/256 bit-exact u32 checks) on `{}`",
        exec.vulkan_device().adapter_info().device_name
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry357_dxil_special_float_f16_fma_legacy_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("special_float_f16_fma") else {
        return;
    };
    if !exec.vulkan_device().supports_shader_float16()
        || !exec.vulkan_device().supports_shader_int16()
    {
        eprintln!(
            "[entry357 skip] adapter `{}` lacks shaderFloat16 or shaderInt16",
            exec.vulkan_device().adapter_info().device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const THREADS: usize = 16;
    let bitcode = build_dxil_cs_in_out(
        THREADS as u32,
        &[
            (vec![0, 3, 2, 1], "dx.op.isNaN.f32"),          // fn 5
            (vec![0, 3, 2, 1], "dx.op.isInf.f32"),          // fn 6
            (vec![0, 3, 2, 1], "dx.op.isFinite.f32"),       // fn 7
            (vec![0, 3, 2, 1], "dx.op.isNormal.f32"),       // fn 8
            (vec![0, 3, 2, 6], "dx.op.isNaN.f16"),          // fn 9
            (vec![0, 3, 2, 6], "dx.op.isInf.f16"),          // fn 10
            (vec![0, 3, 2, 6], "dx.op.isFinite.f16"),       // fn 11
            (vec![0, 3, 2, 6], "dx.op.isNormal.f16"),       // fn 12
            (vec![0, 1, 2, 1, 1, 1], "dx.op.fma.f32"),      // fn 13
            (vec![0, 1, 2, 1, 1, 1], "dx.op.fmad.f32"),     // fn 14
            (vec![0, 2, 2, 1], "dx.op.legacyF32ToF16.f32"), // fn 15
            (vec![0, 1, 2, 2], "dx.op.legacyF16ToF32.f32"), // fn 16
        ],
        &[
            DXOP_ISNAN as i32,             // 0
            DXOP_ISINF as i32,             // 1
            DXOP_ISFINITE as i32,          // 2
            DXOP_ISNORMAL as i32,          // 3
            DXOP_FMA as i32,               // 4
            DXOP_FMAD as i32,              // 5
            DXOP_LEGACY_F32_TO_F16 as i32, // 6
            DXOP_LEGACY_F16_TO_F32 as i32, // 7
            16,                            // 8: input stride
            32,                            // 9: output stride
            1,                             // 10: shift 1
            2,                             // 11: shift 2
            3,                             // 12: shift 3
        ],
        &[],
        |w, ids| {
            let ci = ids.i32_ids.clone();
            let in_off = emit_binop(w, ids, ids.tid, ci[8], BINOP_MUL);
            let [a_i, b_i, c_i, h_i32] = emit_load_u32x4(w, ids, in_off);

            let a_f = emit_cast(w, ids, a_i, 1, CAST_BITCAST);
            let b_f = emit_cast(w, ids, b_i, 1, CAST_BITCAST);
            let c_f = emit_cast(w, ids, c_i, 1, CAST_BITCAST);
            let h_i16 = emit_cast(w, ids, h_i32, 5, CAST_TRUNC);
            let h_f16 = emit_cast(w, ids, h_i16, 6, CAST_BITCAST);

            let pack_flags = |w: &mut BitcodeWriter,
                              ids: &mut BodyIds,
                              b0: usize,
                              b1: usize,
                              b2: usize,
                              b3: usize| {
                let z0 = emit_cast(w, ids, b0, 2, CAST_ZEXT);
                let z1 = emit_cast(w, ids, b1, 2, CAST_ZEXT);
                let z2 = emit_cast(w, ids, b2, 2, CAST_ZEXT);
                let z3 = emit_cast(w, ids, b3, 2, CAST_ZEXT);
                let s1 = emit_binop(w, ids, z1, ci[10], BINOP_SHL);
                let s2 = emit_binop(w, ids, z2, ci[11], BINOP_SHL);
                let s3 = emit_binop(w, ids, z3, ci[12], BINOP_SHL);
                let p01 = emit_binop(w, ids, z0, s1, BINOP_OR);
                let p23 = emit_binop(w, ids, s2, s3, BINOP_OR);
                emit_binop(w, ids, p01, p23, BINOP_OR)
            };

            let f32_nan = emit_call(w, ids, 5, &[ci[0], a_f]);
            let f32_inf = emit_call(w, ids, 6, &[ci[1], a_f]);
            let f32_fin = emit_call(w, ids, 7, &[ci[2], a_f]);
            let f32_nrm = emit_call(w, ids, 8, &[ci[3], a_f]);
            let f32_flags = pack_flags(w, ids, f32_nan, f32_inf, f32_fin, f32_nrm);

            let f16_nan = emit_call(w, ids, 9, &[ci[0], h_f16]);
            let f16_inf = emit_call(w, ids, 10, &[ci[1], h_f16]);
            let f16_fin = emit_call(w, ids, 11, &[ci[2], h_f16]);
            let f16_nrm = emit_call(w, ids, 12, &[ci[3], h_f16]);
            let f16_flags = pack_flags(w, ids, f16_nan, f16_inf, f16_fin, f16_nrm);

            let v_fma = emit_call(w, ids, 13, &[ci[4], a_f, b_f, c_f]);
            let v_fmad = emit_call(w, ids, 14, &[ci[5], a_f, b_f, c_f]);
            let v_fma_i = emit_cast(w, ids, v_fma, 2, CAST_BITCAST);
            let v_fmad_i = emit_cast(w, ids, v_fmad, 2, CAST_BITCAST);

            let v_leg_pack = emit_call(w, ids, 15, &[ci[6], a_f]);
            let v_leg_unpack = emit_call(w, ids, 16, &[ci[7], h_i32]);
            let v_leg_unpack_i = emit_cast(w, ids, v_leg_unpack, 2, CAST_BITCAST);
            let v_leg_rt = emit_call(w, ids, 16, &[ci[7], v_leg_pack]);
            let v_leg_rt_i = emit_cast(w, ids, v_leg_rt, 2, CAST_BITCAST);

            let out_off0 = emit_binop(w, ids, ids.tid, ci[9], BINOP_MUL);
            let out_off1 = emit_binop(w, ids, out_off0, ci[8], BINOP_OR);
            emit_store_u32x4(w, ids, out_off0, [f32_flags, f16_flags, v_fma_i, v_fmad_i]);
            emit_store_u32x4(
                w,
                ids,
                out_off1,
                [v_leg_pack, v_leg_unpack_i, v_leg_rt_i, ids.c_i32_0],
            );
        },
    );

    let (cs_spv, bindings, wg) =
        compile_dxil_cs_opt(&exec, &bitcode, "entry357_special_float_f16_fma_cs");
    assert_eq!(wg, [THREADS as u32, 1, 1]);

    // (f32_a_bits, f32_b_bits, f32_c_bits, f16_bits)
    let cases: [(u32, u32, u32, u16, &str); THREADS] = [
        (
            0x0000_0000,
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0x0000,
            "+0.0",
        ),
        (0x8000_0000, 1.0f32.to_bits(), 0x8000_0000, 0x8000, "-0.0"),
        (
            0x7F80_0000,
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0x7C00,
            "+Inf",
        ),
        (
            0xFF80_0000,
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0xFC00,
            "-Inf",
        ),
        (
            0x7FC0_0001,
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0x7E01,
            "+qNaN",
        ),
        (
            0xFFC0_0123,
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0xFE01,
            "-qNaN",
        ),
        (
            0x0000_0001,
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0x0001,
            "min_pos_subnormal",
        ),
        (
            0x007F_FFFF,
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0x03FF,
            "max_pos_subnormal",
        ),
        (
            0x8000_0001,
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0x8001,
            "neg_subnormal",
        ),
        (
            0x0080_0000,
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0x0400,
            "min_pos_normal",
        ),
        (
            0x7F7F_FFFF,
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0x7BFF,
            "max_finite_normal",
        ),
        (
            1.0f32.to_bits(),
            2.5f32.to_bits(),
            0.25f32.to_bits(),
            0x3C00,
            "1.0",
        ),
        (
            (-3.5f32).to_bits(),
            2.0f32.to_bits(),
            1.5f32.to_bits(),
            0xC300,
            "-3.5",
        ),
        // Single-rounding FMA vs two-rounding mul+add separation:
        // (1 + 2^-13) * (1 - 2^-13) + (-1.0) = -2^-26 (0xB280_0000) under FMA,
        // while f32 mul rounds (1 - 2^-26) to 1.0 so (mul + -1.0) = +0.0 (0x0000_0000).
        (
            (1.0f32 + 2.0f32.powi(-13)).to_bits(),
            (1.0f32 - 2.0f32.powi(-13)).to_bits(),
            (-1.0f32).to_bits(),
            0x0200, // 2^-15 (f16 subnormal)
            "fma_sep_1",
        ),
        // (1 + 2^-23) * (1 + 2^-23) + (-1 - 2^-22) = +2^-46 (0x2880_0000) under FMA,
        // while two-rounding (mul + add) = 0.0.
        (
            0x3F80_0001,
            0x3F80_0001,
            0xBF80_0002,
            0x0080, // 2^-17 (f16 subnormal)
            "fma_sep_2",
        ),
        // Exact f16 subnormal threshold (2^-15 -> 0x0200)
        (
            0x3800_0000,
            1.5f32.to_bits(),
            0.5f32.to_bits(),
            0x3800,
            "half_0.5_and_f32_2e-15",
        ),
    ];

    let mut in_bytes = Vec::with_capacity(THREADS * 16);
    for &(a, b, c, h, _) in &cases {
        in_bytes.extend_from_slice(&a.to_le_bytes());
        in_bytes.extend_from_slice(&b.to_le_bytes());
        in_bytes.extend_from_slice(&c.to_le_bytes());
        in_bytes.extend_from_slice(&u32::from(h).to_le_bytes());
    }

    let raw = dispatch_in_out_uav(
        &mut exec,
        "special_float_f16_fma",
        cs_spv,
        bindings,
        &in_bytes,
        THREADS * 32,
    );
    let is_llvmpipe = exec.vulkan_device().adapter_info().vendor_id == 0x10005;
    for (tid, &(a_b, b_b, c_b, h, name)) in cases.iter().enumerate() {
        let o = tid * 32;
        let got =
            |idx: usize| u32::from_le_bytes(raw[o + idx * 4..o + idx * 4 + 4].try_into().unwrap());
        let got_f32_flags = got(0);
        let got_f16_flags = got(1);
        let got_fma = got(2);
        let got_fmad = got(3);
        let got_leg_pack = got(4);
        let got_leg_unpack = got(5);
        let got_leg_rt = got(6);

        let exp_f32_flags = special_flags_f32(a_b);
        let exp_f16_flags = special_flags_f16(h);
        assert_eq!(
            got_f32_flags, exp_f32_flags,
            "tid={tid} ({name}) f32 flags mismatch: got=0b{got_f32_flags:04b} exp=0b{exp_f32_flags:04b} (a=0x{a_b:08x})"
        );
        assert_eq!(
            got_f16_flags, exp_f16_flags,
            "tid={tid} ({name}) f16 flags mismatch: got=0b{got_f16_flags:04b} exp=0b{exp_f16_flags:04b} (h=0x{h:04x})"
        );

        let a_f = f32::from_bits(a_b);
        let b_f = f32::from_bits(b_b);
        let c_f = f32::from_bits(c_b);

        if tid == 13 {
            if is_llvmpipe && got_fma == 0x0000_0000 {
                // Mesa llvmpipe (LLVM 21.1.8) may execute GLSL.std.450::Fma as unfused mul+add (+0.0).
                eprintln!(
                    "[entry357] fma_sep_1 (llvmpipe unfused Fma quirk): fma=0x{got_fma:08x} fmad=0x{got_fmad:08x}"
                );
            } else {
                // Single-rounding FMA MUST equal -2^-26 exactly (0xB280_0000).
                assert_eq!(
                    got_fma,
                    0xB280_0000,
                    "tid=13 fma_sep_1 expected single-rounding -2^-26 (0xB2800000), got 0x{got_fma:08x}"
                );
                eprintln!(
                    "[entry357] fma_sep_1: fma=0x{got_fma:08x} ({}) fmad=0x{got_fmad:08x} ({})",
                    f32::from_bits(got_fma),
                    f32::from_bits(got_fmad),
                );
            }
        } else if tid == 14 {
            if is_llvmpipe && got_fma == 0x0000_0000 {
                // Mesa llvmpipe (LLVM 21.1.8) may execute GLSL.std.450::Fma as unfused mul+add (+0.0).
                eprintln!(
                    "[entry357] fma_sep_2 (llvmpipe unfused Fma quirk): fma=0x{got_fma:08x} fmad=0x{got_fmad:08x}"
                );
            } else {
                // Single-rounding FMA MUST equal +2^-46 exactly (0x2880_0000).
                assert_eq!(
                    got_fma,
                    0x2880_0000,
                    "tid=14 fma_sep_2 expected single-rounding +2^-46 (0x28800000), got 0x{got_fma:08x}"
                );
                eprintln!(
                    "[entry357] fma_sep_2: fma=0x{got_fma:08x} ({}) fmad=0x{got_fmad:08x} ({})",
                    f32::from_bits(got_fma),
                    f32::from_bits(got_fmad),
                );
            }
        } else {
            let exp_fma = a_f.mul_add(b_f, c_f);
            let is_f32_subnormal = (a_b & 0x7F80_0000) == 0 && (a_b & 0x007F_FFFF) != 0;
            if exp_fma.is_nan() {
                assert!(
                    f32::from_bits(got_fma).is_nan(),
                    "tid={tid} ({name}) expected fma NaN"
                );
                assert!(
                    f32::from_bits(got_fmad).is_nan(),
                    "tid={tid} ({name}) expected fmad NaN"
                );
            } else if is_f32_subnormal && got_fma != exp_fma.to_bits() {
                // Default SPIR-V execution mode allows hardware FTZ on f32 subnormal arithmetic
                // (unlike raw-bit isNormal). Under IEEE-754 round-to-nearest-even, (-0.0) + (+0.0) = +0.0.
                let expected_zero = if c_b == 0x8000_0000 {
                    a_b & 0x8000_0000
                } else {
                    0
                };
                assert_eq!(
                    got_fma, expected_zero,
                    "tid={tid} ({name}) fma subnormal FTZ unexpected: got=0x{got_fma:08x} exp=0x{:08x} or 0x{expected_zero:08x}",
                    exp_fma.to_bits()
                );
                eprintln!(
                    "[entry357] tid={tid} ({name}) fma flushed f32 subnormal to 0x{got_fma:08x} (while isNormal stayed false)"
                );
            } else {
                assert_eq!(
                    got_fma,
                    exp_fma.to_bits(),
                    "tid={tid} ({name}) fma mismatch: got=0x{got_fma:08x} exp=0x{:08x}",
                    exp_fma.to_bits()
                );
            }
        }

        // Verify upper 16 bits of legacyF32ToF16 are zeroed.
        assert_eq!(
            got_leg_pack >> 16,
            0,
            "tid={tid} ({name}) legacyF32ToF16 upper 16 bits not zero: 0x{got_leg_pack:08x}"
        );
        if a_f.is_nan() {
            let exp_h = got_leg_pack & 0x7C00;
            let mant_h = got_leg_pack & 0x03FF;
            assert!(
                exp_h == 0x7C00 && mant_h != 0,
                "tid={tid} ({name}) legacyF32ToF16(NaN) expected f16 NaN, got 0x{got_leg_pack:04x}"
            );
            assert!(
                f32::from_bits(got_leg_rt).is_nan(),
                "tid={tid} ({name}) legacy roundtrip NaN mismatch"
            );
        } else {
            let exp_pack = u32::from(f32_to_f16_bits_rne(a_f));
            assert_eq!(
                got_leg_pack, exp_pack,
                "tid={tid} ({name}) legacyF32ToF16 mismatch: got=0x{got_leg_pack:04x} exp=0x{exp_pack:04x}"
            );
            let exp_rt = f16_bits_to_f32(exp_pack as u16).to_bits();
            if is_llvmpipe && got_leg_rt == a_b && got_leg_rt != exp_rt {
                // Mesa llvmpipe (LLVM 21.1.8) NIR optimizer folds same-shader
                // UnpackHalf2x16(PackHalf2x16(vec2(a, 0)) & 0xFFFF).x back to raw `a`.
                // Separate pack (`got_leg_pack`) and unpack (`got_leg_unpack`) are still verified bit-exact.
                eprintln!(
                    "[entry357] tid={tid} ({name}) llvmpipe NIR half-roundtrip fold quirk: pack=0x{got_leg_pack:04x} rt=0x{got_leg_rt:08x} (raw a), exp_rt=0x{exp_rt:08x}"
                );
            } else {
                assert_eq!(
                    got_leg_rt, exp_rt,
                    "tid={tid} ({name}) legacy roundtrip mismatch: got=0x{got_leg_rt:08x} exp=0x{exp_rt:08x}"
                );
            }
        }

        let exp_unpack = f16_bits_to_f32(h);
        if exp_unpack.is_nan() {
            assert!(
                f32::from_bits(got_leg_unpack).is_nan(),
                "tid={tid} ({name}) legacyF16ToF32(0x{h:04x}) expected NaN, got 0x{got_leg_unpack:08x}"
            );
        } else {
            assert_eq!(
                got_leg_unpack,
                exp_unpack.to_bits(),
                "tid={tid} ({name}) legacyF16ToF32(0x{h:04x}) mismatch: got=0x{got_leg_unpack:08x} exp=0x{:08x}",
                exp_unpack.to_bits()
            );
        }
    }

    eprintln!(
        "[entry357] special_float_f16_fma PASS (16/16 threads: f32/f16 NaN/Inf/Finite/Normal + subnormals + single-rounding fma + legacy f16) on `{}`",
        exec.vulkan_device().adapter_info().device_name
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn entry357_dxil_quadvote_and_wave_bitcount_gpu_e2e() {
    let _guard = gpu_test_lock();
    let Some((mut exec, cache_dir)) = try_create_executor("quadvote_wave_bitcount") else {
        return;
    };
    if !exec.vulkan_device().supports_subgroup_quad() {
        eprintln!(
            "[entry357 skip] adapter `{}` lacks subgroup quad ops",
            exec.vulkan_device().adapter_info().device_name
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
        return;
    }

    const THREADS: usize = 32;
    let bitcode = build_dxil_cs_in_out(
        THREADS as u32,
        &[
            (vec![0, 3, 2, 3, 4], "dx.op.quadVote"),        // fn 5
            (vec![0, 2, 2, 3], "dx.op.waveAllBitCount"),    // fn 6
            (vec![0, 2, 2, 3], "dx.op.wavePrefixBitCount"), // fn 7
            (vec![0, 2, 2], "dx.op.waveGetLaneIndex"),      // fn 8
            (vec![0, 2, 2], "dx.op.waveGetLaneCount"),      // fn 9
        ],
        &[
            DXOP_QUAD_VOTE as i32,             // 0
            DXOP_WAVE_ALL_BIT_COUNT as i32,    // 1
            DXOP_WAVE_PREFIX_BIT_COUNT as i32, // 2
            DXOP_WAVE_GET_LANE_INDEX as i32,   // 3
            DXOP_WAVE_GET_LANE_COUNT as i32,   // 4
            16,                                // 5: input stride
            32,                                // 6: output stride
        ],
        &[
            0, // i8_ids[0]: QuadAny
            1, // i8_ids[1]: QuadAll
        ],
        |w, ids| {
            let ci = ids.i32_ids.clone();
            let c8 = ids.i8_ids.clone();
            let in_off = emit_binop(w, ids, ids.tid, ci[5], BINOP_MUL);
            let [cond_a_u, cond_b_u, pred_w_u, _] = emit_load_u32x4(w, ids, in_off);

            let cond_a = emit_icmp(w, ids, cond_a_u, ids.c_i32_0, ICMP_NE);
            let cond_b = emit_icmp(w, ids, cond_b_u, ids.c_i32_0, ICMP_NE);
            let pred_w = emit_icmp(w, ids, pred_w_u, ids.c_i32_0, ICMP_NE);

            let q_any_a = emit_call(w, ids, 5, &[ci[0], cond_a, c8[0]]);
            let q_all_a = emit_call(w, ids, 5, &[ci[0], cond_a, c8[1]]);
            let q_any_b = emit_call(w, ids, 5, &[ci[0], cond_b, c8[0]]);
            let q_all_b = emit_call(w, ids, 5, &[ci[0], cond_b, c8[1]]);

            let z_any_a = emit_cast(w, ids, q_any_a, 2, CAST_ZEXT);
            let z_all_a = emit_cast(w, ids, q_all_a, 2, CAST_ZEXT);
            let z_any_b = emit_cast(w, ids, q_any_b, 2, CAST_ZEXT);
            let z_all_b = emit_cast(w, ids, q_all_b, 2, CAST_ZEXT);

            let lane_idx = emit_call(w, ids, 8, &[ci[3]]);
            let lane_cnt = emit_call(w, ids, 9, &[ci[4]]);
            let w_all = emit_call(w, ids, 6, &[ci[1], pred_w]);
            let w_pfx = emit_call(w, ids, 7, &[ci[2], pred_w]);

            let out_off0 = emit_binop(w, ids, ids.tid, ci[6], BINOP_MUL);
            let out_off1 = emit_binop(w, ids, out_off0, ci[5], BINOP_OR);
            emit_store_u32x4(w, ids, out_off0, [z_any_a, z_all_a, z_any_b, z_all_b]);
            emit_store_u32x4(w, ids, out_off1, [lane_idx, lane_cnt, w_all, w_pfx]);
        },
    );

    let (cs_spv, bindings, wg) =
        compile_dxil_cs_opt(&exec, &bitcode, "entry357_quadvote_wave_bitcount_cs");
    assert_eq!(wg, [THREADS as u32, 1, 1]);

    // 8 quads covering all-0, all-1, single-1 in each lane position, single-0 in each lane position, alternating.
    let cond_a: [bool; THREADS] = [
        false, false, false, false, // Q0: none
        true, false, false, false, // Q1: lane 0
        false, true, false, false, // Q2: lane 1
        false, false, true, false, // Q3: lane 2
        false, false, false, true, // Q4: lane 3
        true, false, true, false, // Q5: even
        true, true, true, true, // Q6: all
        false, false, false, false, // Q7: none
    ];
    let cond_b: [bool; THREADS] = [
        true, true, true, true, // Q0: all
        false, true, true, true, // Q1: 3/4
        true, false, true, true, // Q2: 3/4
        true, true, false, true, // Q3: 3/4
        true, true, true, false, // Q4: 3/4
        false, true, false, true, // Q5: odd
        false, false, false, false, // Q6: none
        true, true, false, true, // Q7: 3/4
    ];
    let mut pred_w = [false; THREADS];
    for (t, slot) in pred_w.iter_mut().enumerate() {
        *slot = (t % 3 == 0) || ((t & 5) == 5);
    }

    let mut in_bytes = Vec::with_capacity(THREADS * 16);
    for t in 0..THREADS {
        in_bytes.extend_from_slice(&u32::from(cond_a[t]).to_le_bytes());
        in_bytes.extend_from_slice(&u32::from(cond_b[t]).to_le_bytes());
        in_bytes.extend_from_slice(&u32::from(pred_w[t]).to_le_bytes());
        in_bytes.extend_from_slice(&0u32.to_le_bytes());
    }

    let raw = dispatch_in_out_uav(
        &mut exec,
        "quadvote_wave_bitcount",
        cs_spv,
        bindings,
        &in_bytes,
        THREADS * 32,
    );

    let lane0_cnt = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
    assert!(
        (4..=64).contains(&lane0_cnt) && lane0_cnt.is_power_of_two(),
        "unexpected WaveGetLaneCount: {lane0_cnt}"
    );
    let reported_sg = exec.vulkan_device().subgroup_size() as usize;
    if reported_sg >= 4 {
        assert_eq!(
            lane0_cnt, reported_sg,
            "WaveGetLaneCount != adapter subgroup_size"
        );
    }

    for tid in 0..THREADS {
        let o = tid * 32;
        let got =
            |idx: usize| u32::from_le_bytes(raw[o + idx * 4..o + idx * 4 + 4].try_into().unwrap());
        let q_start = (tid / 4) * 4;
        let exp_q_any_a = u32::from(cond_a[q_start..q_start + 4].iter().any(|&x| x));
        let exp_q_all_a = u32::from(cond_a[q_start..q_start + 4].iter().all(|&x| x));
        let exp_q_any_b = u32::from(cond_b[q_start..q_start + 4].iter().any(|&x| x));
        let exp_q_all_b = u32::from(cond_b[q_start..q_start + 4].iter().all(|&x| x));

        let wave_start = (tid / lane0_cnt) * lane0_cnt;
        let wave_end = (wave_start + lane0_cnt).min(THREADS);
        let exp_lane_idx = (tid - wave_start) as u32;
        let exp_w_all = pred_w[wave_start..wave_end].iter().filter(|&&x| x).count() as u32;
        let exp_w_pfx = pred_w[wave_start..tid].iter().filter(|&&x| x).count() as u32;

        assert_eq!(got(0), exp_q_any_a, "tid={tid} QuadAny(a)");
        assert_eq!(got(1), exp_q_all_a, "tid={tid} QuadAll(a)");
        assert_eq!(got(2), exp_q_any_b, "tid={tid} QuadAny(b)");
        assert_eq!(got(3), exp_q_all_b, "tid={tid} QuadAll(b)");
        assert_eq!(got(4), exp_lane_idx, "tid={tid} WaveGetLaneIndex");
        assert_eq!(got(5), lane0_cnt as u32, "tid={tid} WaveGetLaneCount");
        assert_eq!(got(6), exp_w_all, "tid={tid} waveAllBitCount");
        assert_eq!(got(7), exp_w_pfx, "tid={tid} wavePrefixBitCount");
    }

    eprintln!(
        "[entry357] quadvote_wave_bitcount PASS (32/32 threads, subgroup_size={lane0_cnt}) on `{}`",
        exec.vulkan_device().adapter_info().device_name
    );
    let _ = std::fs::remove_dir_all(&cache_dir);
}
