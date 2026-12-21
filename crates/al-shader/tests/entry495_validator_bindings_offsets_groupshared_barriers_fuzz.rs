//! Entry #495 integration tests:
//! 1. Binding & Block-Offset decoration hygiene in `validate_spirv` (positive and negative tests
//!    for module-scope `Uniform`, `StorageBuffer`, and `UniformConstant` variables missing
//!    `DescriptorSet`/`Binding`, `Block`/`BufferBlock` structs missing member `Offset`,
//!    `BuiltIn` interface blocks like `gl_PerVertex`, mixed `BuiltIn` + regular structs, and
//!    `PushConstant` blocks).
//! 2. Parity tests for `groupshared` 2D arrays (`tile[8][8]`), `groupshared` structs
//!    (`sharedBuf[16]`), and all 6 barrier intrinsics (`GroupMemoryBarrier`,
//!    `GroupMemoryBarrierWithGroupSync`, `DeviceMemoryBarrier`,
//!    `DeviceMemoryBarrierWithGroupSync`, `AllMemoryBarrier`, `AllMemoryBarrierWithGroupSync`)
//!    across SM5 (`cs_5_0`), DX12U (`cs_6_6`, `ms_6_5`, `as_6_5`), and binary DXIL (`cs_6_0`).
//! 3. 2,640 deterministic fuzz cases (528 per stage across `cs_6_6`, `ps_6_6`, `ms_6_5`,
//!    `as_6_5`, and `lib_6_5`: pre-opt valid, post-opt valid, double-opt idempotent, 0 panics).

use std::collections::BTreeMap;

use al_shader::dxbc::{build_dxbc_container, DxbcProgramStage};
use al_shader::dxil::{compile_dxil_to_spirv, wrap_bitcode_as_dxil_chunk, BitcodeWriter};
use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::passes::WaveTarget;
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv_with_stats;

// SPIR-V header & opcodes
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

// SPIR-V capabilities, storage classes, models, modes, decorations, builtins
const CAP_SHADER: u32 = 1;
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_STORAGE_BUFFER: u32 = 12;

const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_POINT_SIZE: u32 = 1;

const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SEM_ACQUIRE_RELEASE: u32 = 0x0008;
const SEM_UNIFORM_MEMORY: u32 = 0x0040;
const SEM_WORKGROUP_MEMORY: u32 = 0x0100;
const SEM_IMAGE_MEMORY: u32 = 0x0800;

// LLVM 3.7 bitcode constants for synthetic binary DXIL compute shader
const BLOCKINFO_BLOCK_ID: u32 = 0;
const BLOCKINFO_CODE_SETBID: u32 = 1;
const MODULE_BLOCK_ID: u32 = 8;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const METADATA_BLOCK_ID: u32 = 15;
const TYPE_BLOCK_ID_NEW: u32 = 17;
const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_GLOBALVAR: u32 = 7;
const MODULE_CODE_FUNCTION: u32 = 8;
const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_ARRAY: u32 = 11;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;
const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const VST_CODE_ENTRY: u32 = 1;
const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;
const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_ATOMICRMW: u32 = 38;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;
const DXOP_BARRIER: i64 = 80;

fn push_spv_inst(out: &mut Vec<u32>, op: u16, ops: &[u32]) {
    let wc = (ops.len() + 1) as u32;
    out.push((wc << 16) | u32::from(op));
    out.extend_from_slice(ops);
}

fn encode_spv_str(s: &str) -> Vec<u32> {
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

fn spv_header(bound: u32) -> Vec<u32> {
    vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, bound, 0]
}

fn iter_spv(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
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

fn const_u32_table(insts: &[(u16, &[u32])]) -> BTreeMap<u32, u32> {
    insts
        .iter()
        .filter(|&&(op, ops)| op == OP_CONSTANT && ops.len() >= 3)
        .map(|&(_, ops)| (ops[1], ops[2]))
        .collect()
}

fn collect_mem_barriers(insts: &[(u16, &[u32])]) -> Vec<(u32, u32)> {
    let consts = const_u32_table(insts);
    insts
        .iter()
        .filter(|&&(op, _)| op == OP_MEMORY_BARRIER)
        .map(|&(_, ops)| {
            (
                *consts.get(&ops[0]).expect("mem barrier scope const"),
                *consts.get(&ops[1]).expect("mem barrier semantics const"),
            )
        })
        .collect()
}

fn collect_ctrl_barriers(insts: &[(u16, &[u32])]) -> Vec<(u32, u32, u32)> {
    let consts = const_u32_table(insts);
    insts
        .iter()
        .filter(|&&(op, _)| op == OP_CONTROL_BARRIER)
        .map(|&(_, ops)| {
            (
                *consts.get(&ops[0]).expect("ctrl barrier exec scope const"),
                *consts.get(&ops[1]).expect("ctrl barrier mem scope const"),
                *consts.get(&ops[2]).expect("ctrl barrier semantics const"),
            )
        })
        .collect()
}

fn check_spirv_and_double_opt(words: &[u32], label: &str) -> Vec<u32> {
    validate_spirv(words).unwrap_or_else(|e| panic!("[{label}] pre-opt invalid: {e}"));
    let (opt1, _) = optimize_spirv_with_stats(words.to_vec())
        .unwrap_or_else(|e| panic!("[{label}] opt pass 1 failed: {e}"));
    validate_spirv(&opt1).unwrap_or_else(|e| panic!("[{label}] post-opt invalid: {e}"));
    let (opt2, _) = optimize_spirv_with_stats(opt1.clone())
        .unwrap_or_else(|e| panic!("[{label}] opt pass 2 failed: {e}"));
    validate_spirv(&opt2).unwrap_or_else(|e| panic!("[{label}] double-opt invalid: {e}"));
    assert_eq!(opt1, opt2, "[{label}] optimizer must be idempotent");
    opt1
}

fn build_descriptor_module(
    sc: u32,
    has_set: bool,
    has_binding: bool,
    extra_dec_ops: Option<(u32, &[u32])>,
) -> Vec<u32> {
    let mut w = spv_header(20);
    push_spv_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    push_spv_inst(&mut w, OP_MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, 1];
    ep.extend(encode_spv_str("main"));
    ep.push(9);
    push_spv_inst(&mut w, OP_ENTRY_POINT, &ep);
    push_spv_inst(
        &mut w,
        OP_EXECUTION_MODE,
        &[1, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
    );

    if has_set {
        push_spv_inst(&mut w, OP_DECORATE, &[9, DEC_DESCRIPTOR_SET, 0]);
    }
    if has_binding {
        push_spv_inst(&mut w, OP_DECORATE, &[9, DEC_BINDING, 2]);
    }
    if let Some((dec, extra)) = extra_dec_ops {
        let mut ops = vec![9, dec];
        ops.extend_from_slice(extra);
        push_spv_inst(&mut w, OP_DECORATE, &ops);
    }

    if sc != SC_UNIFORM_CONSTANT {
        push_spv_inst(&mut w, OP_DECORATE, &[7, DEC_BLOCK]);
        push_spv_inst(&mut w, OP_MEMBER_DECORATE, &[7, 0, DEC_OFFSET, 0]);
    }

    push_spv_inst(&mut w, OP_TYPE_VOID, &[2]);
    push_spv_inst(&mut w, OP_TYPE_FUNCTION, &[3, 2]);
    push_spv_inst(&mut w, OP_TYPE_FLOAT, &[4, 32]);

    if sc == SC_UNIFORM_CONSTANT {
        // OpTypeImage(f32, Dim2D=1, depth=0, arrayed=0, MS=0, sampled=1, fmt=0)
        push_spv_inst(&mut w, OP_TYPE_IMAGE, &[6, 4, 1, 0, 0, 0, 1, 0]);
        push_spv_inst(&mut w, OP_TYPE_SAMPLED_IMAGE, &[7, 6]);
    } else {
        push_spv_inst(&mut w, OP_TYPE_STRUCT, &[7, 4]);
    }
    push_spv_inst(&mut w, OP_TYPE_POINTER, &[8, sc, 7]);
    push_spv_inst(&mut w, OP_VARIABLE, &[8, 9, sc]);

    push_spv_inst(&mut w, OP_FUNCTION, &[2, 1, 0, 3]);
    push_spv_inst(&mut w, OP_LABEL, &[10]);
    push_spv_inst(&mut w, OP_RETURN, &[]);
    push_spv_inst(&mut w, OP_FUNCTION_END, &[]);
    w
}

fn build_block_struct_module(
    sc: u32,
    block_dec: u32,
    member_offsets: &[Option<u32>],
    builtin_members: &[(u32, u32)],
    include_desc_decs: bool,
) -> Vec<u32> {
    let mut w = spv_header(20);
    push_spv_inst(&mut w, OP_CAPABILITY, &[CAP_SHADER]);
    push_spv_inst(&mut w, OP_MEMORY_MODEL, &[0, 1]);
    let model = if sc == SC_OUTPUT {
        EXEC_MODEL_VERTEX
    } else {
        EXEC_MODEL_GL_COMPUTE
    };
    let mut ep = vec![model, 1];
    ep.extend(encode_spv_str("main"));
    ep.push(9);
    push_spv_inst(&mut w, OP_ENTRY_POINT, &ep);
    if model == EXEC_MODEL_GL_COMPUTE {
        push_spv_inst(
            &mut w,
            OP_EXECUTION_MODE,
            &[1, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
    }

    push_spv_inst(&mut w, OP_DECORATE, &[7, block_dec]);
    for (m_idx, off_opt) in member_offsets.iter().enumerate() {
        if let Some(off) = off_opt {
            push_spv_inst(
                &mut w,
                OP_MEMBER_DECORATE,
                &[7, m_idx as u32, DEC_OFFSET, *off],
            );
        }
    }
    for &(m_idx, bi) in builtin_members {
        push_spv_inst(&mut w, OP_MEMBER_DECORATE, &[7, m_idx, DEC_BUILTIN, bi]);
    }
    if include_desc_decs {
        push_spv_inst(&mut w, OP_DECORATE, &[9, DEC_DESCRIPTOR_SET, 0]);
        push_spv_inst(&mut w, OP_DECORATE, &[9, DEC_BINDING, 0]);
    }

    push_spv_inst(&mut w, OP_TYPE_VOID, &[2]);
    push_spv_inst(&mut w, OP_TYPE_FUNCTION, &[3, 2]);
    push_spv_inst(&mut w, OP_TYPE_FLOAT, &[4, 32]);
    push_spv_inst(&mut w, OP_TYPE_VECTOR, &[5, 4, 4]);
    let mut st = vec![7];
    for i in 0..member_offsets.len() {
        st.push(if i == 0 && !builtin_members.is_empty() {
            5
        } else {
            4
        });
    }
    push_spv_inst(&mut w, OP_TYPE_STRUCT, &st);
    push_spv_inst(&mut w, OP_TYPE_POINTER, &[8, sc, 7]);
    push_spv_inst(&mut w, OP_VARIABLE, &[8, 9, sc]);

    push_spv_inst(&mut w, OP_FUNCTION, &[2, 1, 0, 3]);
    push_spv_inst(&mut w, OP_LABEL, &[10]);
    push_spv_inst(&mut w, OP_RETURN, &[]);
    push_spv_inst(&mut w, OP_FUNCTION_END, &[]);
    w
}

#[test]
fn entry495_validator_binding_decorations_pos_and_neg() {
    for (sc, name) in [
        (SC_UNIFORM, "Uniform"),
        (SC_STORAGE_BUFFER, "StorageBuffer"),
        (SC_UNIFORM_CONSTANT, "UniformConstant"),
    ] {
        validate_spirv(&build_descriptor_module(sc, true, true, None))
            .unwrap_or_else(|e| panic!("{name} with set+binding must validate: {e}"));

        let err_no_set = validate_spirv(&build_descriptor_module(sc, false, true, None))
            .expect_err(&format!("{name} missing DescriptorSet must fail"));
        assert!(
            err_no_set.message().contains("DescriptorSet"),
            "unexpected error for {name} missing set: {}",
            err_no_set.message()
        );

        let err_no_bind = validate_spirv(&build_descriptor_module(sc, true, false, None))
            .expect_err(&format!("{name} missing Binding must fail"));
        assert!(
            err_no_bind.message().contains("Binding"),
            "unexpected error for {name} missing binding: {}",
            err_no_bind.message()
        );
    }

    // PushConstant requires neither DescriptorSet nor Binding.
    validate_spirv(&build_block_struct_module(
        SC_PUSH_CONSTANT,
        DEC_BLOCK,
        &[Some(0), Some(4)],
        &[],
        false,
    ))
    .expect("PushConstant Block with Offsets must validate without DescriptorSet/Binding");

    // Malformed DescriptorSet / Binding operand counts must be rejected.
    let err_bad_set = validate_spirv(&build_descriptor_module(
        SC_UNIFORM,
        false,
        true,
        Some((DEC_DESCRIPTOR_SET, &[])),
    ))
    .expect_err("truncated DescriptorSet decoration must fail");
    assert!(err_bad_set
        .message()
        .contains("DescriptorSet requires 3 operands"));
    let err_bad_bind = validate_spirv(&build_descriptor_module(
        SC_UNIFORM,
        true,
        false,
        Some((DEC_BINDING, &[1, 2])),
    ))
    .expect_err("oversized Binding decoration must fail");
    assert!(err_bad_bind
        .message()
        .contains("Binding requires 3 operands"));
}

#[test]
fn entry495_validator_block_member_offsets_pos_and_neg() {
    // Valid Block & BufferBlock structs with explicit offsets on every member.
    validate_spirv(&build_block_struct_module(
        SC_UNIFORM,
        DEC_BLOCK,
        &[Some(0), Some(4)],
        &[],
        true,
    ))
    .expect("Block with all Offsets must validate");
    validate_spirv(&build_block_struct_module(
        SC_STORAGE_BUFFER,
        DEC_BUFFER_BLOCK,
        &[Some(0), Some(4)],
        &[],
        true,
    ))
    .expect("BufferBlock with all Offsets must validate");

    // Missing member 0 or member 1 Offset on Block / BufferBlock must fail.
    let err_m0 = validate_spirv(&build_block_struct_module(
        SC_UNIFORM,
        DEC_BLOCK,
        &[None, Some(4)],
        &[],
        true,
    ))
    .expect_err("Block missing member 0 Offset must fail");
    assert!(err_m0
        .message()
        .contains("member 0 is missing OpMemberDecorate Offset"));

    let err_m1 = validate_spirv(&build_block_struct_module(
        SC_STORAGE_BUFFER,
        DEC_BUFFER_BLOCK,
        &[Some(0), None],
        &[],
        true,
    ))
    .expect_err("BufferBlock missing member 1 Offset must fail");
    assert!(err_m1
        .message()
        .contains("member 1 is missing OpMemberDecorate Offset"));

    // PushConstant Block missing member Offset must also fail.
    let err_pc = validate_spirv(&build_block_struct_module(
        SC_PUSH_CONSTANT,
        DEC_BLOCK,
        &[Some(0), None],
        &[],
        false,
    ))
    .expect_err("PushConstant Block missing member 1 Offset must fail");
    assert!(err_pc
        .message()
        .contains("member 1 is missing OpMemberDecorate Offset"));

    // BuiltIn gl_PerVertex interface block without Offsets must pass cleanly.
    validate_spirv(&build_block_struct_module(
        SC_OUTPUT,
        DEC_BLOCK,
        &[None, None],
        &[(0, BUILTIN_POSITION), (1, BUILTIN_POINT_SIZE)],
        false,
    ))
    .expect("BuiltIn gl_PerVertex Block without Offsets must validate");

    // Mixed BuiltIn + non-BuiltIn Block where the regular member omits Offset must fail.
    let err_mixed = validate_spirv(&build_block_struct_module(
        SC_OUTPUT,
        DEC_BLOCK,
        &[None, None],
        &[(0, BUILTIN_POSITION)],
        false,
    ))
    .expect_err("Block with non-BuiltIn member missing Offset must fail");
    assert!(err_mixed
        .message()
        .contains("member 1 is missing OpMemberDecorate Offset"));
}

fn assert_all_six_barriers(words: &[u32], label: &str) {
    let insts = iter_spv(words);
    let mem = collect_mem_barriers(&insts);
    let ctrl = collect_ctrl_barriers(&insts);

    let sem_wg = SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY;
    let sem_dev = SEM_ACQUIRE_RELEASE | SEM_UNIFORM_MEMORY | SEM_IMAGE_MEMORY;
    let sem_all =
        SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY | SEM_UNIFORM_MEMORY | SEM_IMAGE_MEMORY;

    assert!(
        mem.contains(&(SCOPE_WORKGROUP, sem_wg)),
        "[{label}] missing GroupMemoryBarrier (Workgroup, AcqRel|WorkgroupMem); got {mem:?}"
    );
    assert!(
        mem.contains(&(SCOPE_DEVICE, sem_dev)),
        "[{label}] missing DeviceMemoryBarrier (Device, AcqRel|UniformMem|ImageMem); got {mem:?}"
    );
    assert!(
        mem.contains(&(SCOPE_DEVICE, sem_all)),
        "[{label}] missing AllMemoryBarrier (Device, AcqRel|WorkgroupMem|UniformMem|ImageMem); got {mem:?}"
    );

    assert!(
        ctrl.contains(&(SCOPE_WORKGROUP, SCOPE_WORKGROUP, sem_wg)),
        "[{label}] missing GroupMemoryBarrierWithGroupSync; got {ctrl:?}"
    );
    assert!(
        ctrl.contains(&(SCOPE_WORKGROUP, SCOPE_DEVICE, sem_dev)),
        "[{label}] missing DeviceMemoryBarrierWithGroupSync; got {ctrl:?}"
    );
    assert!(
        ctrl.contains(&(SCOPE_WORKGROUP, SCOPE_DEVICE, sem_all)),
        "[{label}] missing AllMemoryBarrierWithGroupSync; got {ctrl:?}"
    );
}

#[test]
fn entry495_sm5_and_dx12u_groupshared_2d_struct_and_six_barriers() {
    let cs_src = r#"
struct MyStruct {
    uint count;
    float weight;
    float2 uv;
};

RWStructuredBuffer<float> gOut : register(u0);
groupshared float tile[8][8];
groupshared MyStruct sharedBuf[16];

[numthreads(8, 8, 1)]
void CSMain(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
    tile[gtid.y][gtid.x] = (float)(gtid.y * 8u + gtid.x);
    GroupMemoryBarrier();
    GroupMemoryBarrierWithGroupSync();

    if (gidx < 16u) {
        sharedBuf[gidx].count = gidx + 1u;
        sharedBuf[gidx].weight = tile[gidx & 7u][(gidx + 1u) & 7u];
        sharedBuf[gidx].uv = float2((float)gtid.x, (float)gtid.y);
    }
    DeviceMemoryBarrier();
    DeviceMemoryBarrierWithGroupSync();

    AllMemoryBarrier();
    AllMemoryBarrierWithGroupSync();

    uint slot = gidx & 15u;
    float sum = tile[gtid.x][gtid.y] + sharedBuf[slot].weight + (float)sharedBuf[slot].count + sharedBuf[slot].uv.x;
    gOut[gidx] = sum;
}
"#;

    // SM5 compute
    let sm5 = compile_hlsl_to_spirv(
        cs_src,
        &HlslCompileOptions {
            source_name: "e495_cs_sm5.hlsl",
            entry_point: "CSMain",
            target: "cs_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("SM5 cs_5_0 compile failed");
    let sm5_opt = check_spirv_and_double_opt(&sm5.spirv.words, "e495_sm5_cs");
    assert_all_six_barriers(&sm5_opt, "e495_sm5_cs");
    assert!(
        iter_spv(&sm5_opt)
            .iter()
            .any(|&(op, ops)| op == OP_VARIABLE && ops.get(2) == Some(&SC_WORKGROUP)),
        "SM5 must declare Workgroup storage-class variables"
    );

    // DX12U compute (cs_6_6)
    let cs66 = compile_hlsl_to_spirv(
        cs_src,
        &HlslCompileOptions {
            source_name: "e495_cs_66.hlsl",
            entry_point: "CSMain",
            target: "cs_6_6",
            defines: &[],
            flags: 0,
        },
    )
    .expect("DX12U cs_6_6 compile failed");
    let cs66_opt = check_spirv_and_double_opt(&cs66.spirv.words, "e495_dx12u_cs66");
    assert_all_six_barriers(&cs66_opt, "e495_dx12u_cs66");
    assert!(
        iter_spv(&cs66_opt)
            .iter()
            .filter(|&&(op, ops)| op == OP_VARIABLE && ops.get(2) == Some(&SC_WORKGROUP))
            .count()
            >= 2,
        "DX12U cs_6_6 must declare both tile[8][8] and sharedBuf[16] in Workgroup storage class"
    );

    // DX12U mesh shader (ms_6_5)
    let ms_src = r#"
struct MyStruct {
    uint count;
    float weight;
};
struct MVert {
    float4 pos : SV_Position;
    float val : TEXCOORD0;
};
RWStructuredBuffer<float> gOut : register(u0);
groupshared float tile[8][8];
groupshared MyStruct sharedBuf[16];

[outputtopology("triangle")]
[numthreads(16, 1, 1)]
void MSMain(uint gtid : SV_GroupIndex, out vertices MVert verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    tile[gtid & 7u][(gtid >> 1u) & 7u] = (float)gtid;
    sharedBuf[gtid].count = gtid;
    sharedBuf[gtid].weight = (float)gtid * 0.5;
    GroupMemoryBarrier();
    GroupMemoryBarrierWithGroupSync();
    DeviceMemoryBarrier();
    DeviceMemoryBarrierWithGroupSync();
    AllMemoryBarrier();
    AllMemoryBarrierWithGroupSync();
    float v = tile[gtid & 7u][(gtid >> 1u) & 7u] + sharedBuf[gtid].weight + (float)sharedBuf[gtid].count;
    gOut[gtid] = v;
    if (gtid < 3u) {
        verts[gtid].pos = float4((float)gtid, 0.0, 0.0, 1.0);
        verts[gtid].val = v;
    }
    if (gtid == 0u) {
        tris[0] = uint3(0u, 1u, 2u);
    }
}
"#;
    let ms65 = compile_hlsl_to_spirv(
        ms_src,
        &HlslCompileOptions {
            source_name: "e495_ms_65.hlsl",
            entry_point: "MSMain",
            target: "ms_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect("DX12U ms_6_5 compile failed");
    let ms65_opt = check_spirv_and_double_opt(&ms65.spirv.words, "e495_dx12u_ms65");
    assert_all_six_barriers(&ms65_opt, "e495_dx12u_ms65");

    // DX12U amplification shader (as_6_5) with separate payload + tile[8][8] + sharedBuf[16]
    let as_src = r#"
struct Payload {
    uint total;
};
struct MyStruct {
    uint count;
    float weight;
};
RWStructuredBuffer<float> gOut : register(u0);
groupshared Payload gPay;
groupshared float tile[8][8];
groupshared MyStruct sharedBuf[16];

[numthreads(16, 1, 1)]
void ASMain(uint gtid : SV_GroupIndex) {
    tile[gtid & 7u][gtid & 7u] = (float)gtid;
    sharedBuf[gtid].count = gtid;
    sharedBuf[gtid].weight = 1.0;
    GroupMemoryBarrier();
    GroupMemoryBarrierWithGroupSync();
    DeviceMemoryBarrier();
    DeviceMemoryBarrierWithGroupSync();
    AllMemoryBarrier();
    AllMemoryBarrierWithGroupSync();
    uint sum = (uint)tile[gtid & 7u][gtid & 7u] + sharedBuf[gtid].count;
    gOut[gtid] = (float)sum + sharedBuf[gtid].weight;
    if (gtid == 0u) {
        gPay.total = sum;
    }
    DispatchMesh(1, 1, 1, gPay);
}
"#;
    let as65 = compile_hlsl_to_spirv(
        as_src,
        &HlslCompileOptions {
            source_name: "e495_as_65.hlsl",
            entry_point: "ASMain",
            target: "as_6_5",
            defines: &[],
            flags: 0,
        },
    )
    .expect("DX12U as_6_5 compile failed");
    let as65_opt = check_spirv_and_double_opt(&as65.spirv.words, "e495_dx12u_as65");
    assert_all_six_barriers(&as65_opt, "e495_dx12u_as65");
    assert!(
        iter_spv(&as65_opt)
            .iter()
            .filter(|&&(op, ops)| op == OP_VARIABLE && ops.get(2) == Some(&SC_WORKGROUP))
            .count()
            >= 2,
        "DX12U as_6_5 must keep tile[8][8] and sharedBuf[16] in Workgroup storage class"
    );
}

fn encode_signed_vbr(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn write_str_rec(w: &mut BitcodeWriter, abbrev_width: u32, code: u32, s: &str) {
    let ops: Vec<u64> = s.as_bytes().iter().map(|&b| u64::from(b)).collect();
    w.write_unabbrev(abbrev_width, code, &ops);
}

fn build_dxil_cs_groupshared_and_six_barriers() -> Vec<u8> {
    let rel = |cur: usize, target: usize| -> u64 { (cur - target) as u64 };
    // Types:
    //  0: void
    //  1: f32
    //  2: i32
    //  3: [8 x f32]
    //  4: [8 x [8 x f32]]
    //  5: [8 x [8 x f32]] addrspace(3)*
    //  6: %struct.MyStruct { i32, f32 }
    //  7: [16 x %struct.MyStruct]
    //  8: [16 x %struct.MyStruct] addrspace(3)*
    //  9: f32 addrspace(3)*
    // 10: i32 addrspace(3)*
    // 11: () -> void
    // 12: (i32, i32) -> void (dx.op.barrier)
    let mut w = BitcodeWriter::new();
    let bi = w.enter_subblock(2, BLOCKINFO_BLOCK_ID, 3);
    w.write_unabbrev(3, BLOCKINFO_CODE_SETBID, &[u64::from(METADATA_BLOCK_ID)]);
    w.end_subblock(2, bi);

    let mb = w.enter_subblock(2, MODULE_BLOCK_ID, 4);
    w.write_unabbrev(4, MODULE_CODE_VERSION, &[1]);

    let tb = w.enter_subblock(4, TYPE_BLOCK_ID_NEW, 4);
    w.write_unabbrev(4, TYPE_CODE_NUMENTRY, &[13]);
    w.write_unabbrev(4, TYPE_CODE_VOID, &[]); // 0
    w.write_unabbrev(4, TYPE_CODE_FLOAT, &[]); // 1
    w.write_unabbrev(4, TYPE_CODE_INTEGER, &[32]); // 2
    w.write_unabbrev(4, TYPE_CODE_ARRAY, &[8, 1]); // 3: [8 x f32]
    w.write_unabbrev(4, TYPE_CODE_ARRAY, &[8, 3]); // 4: [8 x [8 x f32]]
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[4, 3]); // 5
    write_str_rec(&mut w, 4, TYPE_CODE_STRUCT_NAME, "struct.MyStruct");
    w.write_unabbrev(4, TYPE_CODE_STRUCT_NAMED, &[0, 2, 1]); // 6
    w.write_unabbrev(4, TYPE_CODE_ARRAY, &[16, 6]); // 7: [16 x %MyStruct]
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[7, 3]); // 8
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[1, 3]); // 9
    w.write_unabbrev(4, TYPE_CODE_POINTER, &[2, 3]); // 10
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0]); // 11
    w.write_unabbrev(4, TYPE_CODE_FUNCTION, &[0, 0, 2, 2]); // 12
    w.end_subblock(4, tb);

    // Global values 0..=1, functions 2..=3:
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[5, 0, 0]); // 0: @tile
    w.write_unabbrev(4, MODULE_CODE_GLOBALVAR, &[8, 0, 0]); // 1: @sharedBuf
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[11, 0, 0, 0]); // 2: main
    w.write_unabbrev(4, MODULE_CODE_FUNCTION, &[12, 0, 1, 0]); // 3: dx.op.barrier

    // Module constants 4..=14:
    let mcb = w.enter_subblock(4, CONSTANTS_BLOCK_ID, 4);
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[2]); // i32
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0)]); // 4: 0
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(1)]); // 5: 1
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(2)]); // 6: 2
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(3)]); // 7: 3
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(4)]); // 8: 4 (kDxilNumThreadsTag)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(6)]); // 9: 6 (SM major)
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(8)]); // 10: 8
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(9)]); // 11: 9
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xA)]); // 12: 0xA
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(0xB)]); // 13: 0xB
    w.write_unabbrev(4, CST_CODE_INTEGER, &[encode_signed_vbr(DXOP_BARRIER)]); // 14: DXOP_BARRIER
    w.write_unabbrev(4, CST_CODE_SETTYPE, &[1]); // f32
    w.write_unabbrev(4, CST_CODE_FLOAT, &[u64::from(2.5f32.to_bits())]); // 15: 2.5f
    w.end_subblock(4, mcb);

    let st = w.enter_subblock(4, VALUE_SYMTAB_BLOCK_ID, 4);
    for (vid, name) in [(2u64, "main"), (3, "dx.op.barrier")] {
        let mut ops = vec![vid];
        ops.extend(name.as_bytes().iter().map(|&b| u64::from(b)));
        w.write_unabbrev(4, VST_CODE_ENTRY, &ops);
    }
    w.end_subblock(4, st);

    // Function body (values start at 16):
    let fb = w.enter_subblock(4, FUNCTION_BLOCK_ID, 4);
    w.write_unabbrev(4, FUNC_CODE_DECLAREBLOCKS, &[1]);
    // 16: gep inbounds [8 x [8 x f32]], @tile, i32 0, i32 2, i32 3
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 4, rel(16, 0), rel(16, 4), rel(16, 6), rel(16, 7)],
    );
    // store f32 2.5, %16
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(17, 16), rel(17, 15), 0, 0]);
    // 17: load f32, %16
    w.write_unabbrev(4, FUNC_CODE_INST_LOAD, &[rel(17, 16), 1, 0, 0]);
    // 18: gep inbounds [16 x %MyStruct], @sharedBuf, i32 0, i32 3, i32 0
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 7, rel(18, 1), rel(18, 4), rel(18, 7), rel(18, 4)],
    );
    // 19: atomicrmw add i32* %18, i32 1
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_ATOMICRMW,
        &[rel(19, 18), rel(19, 5), 1, 0, 0, 0],
    );
    // 20: gep inbounds [16 x %MyStruct], @sharedBuf, i32 0, i32 3, i32 1
    w.write_unabbrev(
        4,
        FUNC_CODE_INST_GEP,
        &[1, 7, rel(20, 1), rel(20, 4), rel(20, 7), rel(20, 5)],
    );
    // store f32 %17, %20
    w.write_unabbrev(4, FUNC_CODE_INST_STORE, &[rel(21, 20), rel(21, 17), 0, 0]);
    // All 6 DXIL barrier modes:
    //   0x8 = GroupMemoryBarrier
    //   0x9 = GroupMemoryBarrierWithGroupSync
    //   0x2 = DeviceMemoryBarrier
    //   0x3 = DeviceMemoryBarrierWithGroupSync
    //   0xA = AllMemoryBarrier
    //   0xB = AllMemoryBarrierWithGroupSync
    for mode_vid in [10usize, 11, 6, 7, 12, 13] {
        w.write_unabbrev(
            4,
            FUNC_CODE_INST_CALL,
            &[0, 0, rel(21, 3), rel(21, 14), rel(21, mode_vid)],
        );
    }
    w.write_unabbrev(4, FUNC_CODE_INST_RET, &[]);
    w.end_subblock(4, fb);

    // Metadata block
    let mdb = w.enter_subblock(4, METADATA_BLOCK_ID, 4);
    let mut md = 0u64;
    write_str_rec(&mut w, 4, METADATA_STRING, "cs"); // 0
    let md_cs = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[2, 4]); // 1: i32 0
    let md_0 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[2, 5]); // 2: i32 1
    let md_1 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[2, 8]); // 3: i32 4 (kDxilNumThreadsTag)
    let md_4 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[2, 9]); // 4: i32 6 (SM major)
    let md_6 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[2, 10]); // 5: i32 8
    let md_8 = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_cs + 1, md_6 + 1, md_0 + 1]); // 6: !{"cs", 6, 0}
    let md_sm = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_8 + 1, md_8 + 1, md_1 + 1]); // 7: !{8, 8, 1}
    let md_nt = md;
    md += 1;
    w.write_unabbrev(4, METADATA_NODE, &[md_4 + 1, md_nt + 1]); // 8: props !{4, !{8,8,1}}
    let md_props = md;
    md += 1;
    w.write_unabbrev(4, METADATA_VALUE, &[11, 2]); // 9: fn main
    let md_main_fn = md;
    md += 1;
    write_str_rec(&mut w, 4, METADATA_STRING, "main"); // 10
    let md_main_name = md;
    md += 1;
    w.write_unabbrev(
        4,
        METADATA_NODE,
        &[md_main_fn + 1, md_main_name + 1, 0, 0, md_props + 1],
    ); // 11
    let md_ep = md;
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.shaderModel");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_sm]);
    write_str_rec(&mut w, 4, METADATA_NAME, "dx.entryPoints");
    w.write_unabbrev(4, METADATA_NAMED_NODE, &[md_ep]);
    w.end_subblock(4, mdb);

    w.end_subblock(2, mb);

    let bc = w.finish();
    let dxil = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Compute, 6, 0, &bc);
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

#[test]
fn entry495_binary_dxil_groupshared_2d_struct_and_six_barriers() {
    let dxbc = build_dxil_cs_groupshared_and_six_barriers();
    let (res, _) = compile_dxil_to_spirv(
        &dxbc,
        "e495_dxil_cs",
        WaveTarget::Wave32,
        None,
        (0, 0, 0),
        None,
    )
    .expect("binary DXIL compute compile failed");
    let opt = check_spirv_and_double_opt(&res.spirv.words, "e495_dxil_cs");
    let insts = iter_spv(&opt);
    let wg_vars = insts
        .iter()
        .filter(|&&(op, ops)| op == OP_VARIABLE && ops.get(2) == Some(&SC_WORKGROUP))
        .count();
    assert_eq!(
        wg_vars, 2,
        "binary DXIL must declare both tile[8][8] and sharedBuf[16] in Workgroup storage class"
    );
    assert_all_six_barriers(&opt, "e495_dxil_cs");
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

fn wrap_fuzz_stage(target: &str, decls: &str, body: &str, case_i: usize) -> (&'static str, String) {
    match target {
        "cs_6_6" => (
            "CSMain",
            format!(
                "{decls}\ngroupshared float gTile[8][8];\ngroupshared GSRec gRec[16];\n[numthreads(8, 8, 1)]\nvoid CSMain(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {{\n    uint idx = gidx;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n}}\n"
            ),
        ),
        "ps_6_6" => (
            "PSMain",
            format!(
                "{decls}\nfloat4 PSMain(float4 pos : SV_Position) : SV_Target0 {{\n    uint idx = (uint)pos.x & 15u;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n    return outv;\n}}\n"
            ),
        ),
        "ms_6_5" => (
            "MSMain",
            format!(
                "{decls}\ngroupshared float gTile[8][8];\ngroupshared GSRec gRec[16];\nstruct MVert {{ float4 pos : SV_Position; }};\n[outputtopology(\"triangle\")]\n[numthreads(16, 1, 1)]\nvoid MSMain(uint gtid : SV_GroupIndex, out vertices MVert verts[3], out indices uint3 tris[1]) {{\n    SetMeshOutputCounts(3, 1);\n    uint idx = gtid;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n    if (gtid < 3u) {{\n        verts[gtid].pos = outv;\n    }}\n    if (gtid == 0u) {{\n        tris[0] = uint3(0u, 1u, 2u);\n    }}\n}}\n"
            ),
        ),
        "as_6_5" => (
            "ASMain",
            format!(
                "{decls}\nstruct Pay {{ uint v; }};\ngroupshared Pay gPay;\ngroupshared float gTile[8][8];\ngroupshared GSRec gRec[16];\n[numthreads(16, 1, 1)]\nvoid ASMain(uint gtid : SV_GroupIndex) {{\n    uint idx = gtid;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n    if (gtid == 0u) {{\n        gPay.v = (uint)outv.x;\n    }}\n    DispatchMesh(1, 1, 1, gPay);\n}}\n"
            ),
        ),
        _ => {
            if case_i % 2 == 0 {
                (
                    "RayGen",
                    format!(
                        "{decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    uint idx = 0u;\n    float4 outv = float4(0.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n}}\n"
                    ),
                )
            } else {
                (
                    "RayGen",
                    format!(
                        "{decls}\n[shader(\"raygeneration\")]\nvoid RayGen() {{\n    uint idx = 1u;\n    float4 outv = float4(1.0, 0.0, 0.0, 1.0);\n{body}\n    gOut[idx] = outv;\n}}\n"
                    ),
                )
            }
        }
    }
}

#[test]
fn entry495_deterministic_fuzz_2640_cases() {
    let stages = ["cs_6_6", "ps_6_6", "ms_6_5", "as_6_5", "lib_6_5"];
    let cases_per_stage = 528usize;
    let mut rng = SplitMix64(0xE495_2026_1221_4950);
    let mut total = 0usize;

    let decls = r#"
struct GSRec {
    uint count;
    float weight;
};
cbuffer Params : register(b0) {
    float4 gScale;
};
StructuredBuffer<float4> gIn : register(t0);
RWStructuredBuffer<float4> gOut : register(u0);
"#;
    let barriers = [
        "GroupMemoryBarrier();",
        "GroupMemoryBarrierWithGroupSync();",
        "DeviceMemoryBarrier();",
        "DeviceMemoryBarrierWithGroupSync();",
        "AllMemoryBarrier();",
        "AllMemoryBarrierWithGroupSync();",
    ];
    let swizzles = ["xyzw", "wzyx", "yxwz", "xxyy", "zzww", "ywxz"];

    for target in stages {
        let has_groupshared = matches!(target, "cs_6_6" | "ms_6_5" | "as_6_5");
        for case_i in 0..cases_per_stage {
            let mode = rng.pick(6);
            let b_stmt = barriers[rng.pick(barriers.len())];
            let swz = swizzles[rng.pick(swizzles.len())];
            let k = (1 + rng.pick(7)) as u32;
            let body = if has_groupshared {
                match mode {
                    0 => format!(
                        "    uint r = idx & 7u;\n    uint c = (idx + {k}u) & 7u;\n    gTile[r][c] = gIn[idx].x * gScale.x;\n    {b_stmt}\n    outv = float4(gTile[r][c], gScale.y, gScale.z, 1.0);"
                    ),
                    1 => format!(
                        "    uint s = idx & 15u;\n    gRec[s].count = idx + {k}u;\n    gRec[s].weight = gIn[idx].y + gScale.w;\n    {b_stmt}\n    outv = float4((float)gRec[s].count, gRec[s].weight, 0.0, 1.0);"
                    ),
                    2 => format!(
                        "    uint r = idx & 7u;\n    uint s = idx & 15u;\n    gTile[r][r] = gIn[idx].z;\n    gRec[s].weight = gIn[idx].w;\n    {b_stmt}\n    if ((idx & {k}u) != 0u) {{\n        outv = gIn[idx].{swz} + float4(gTile[r][r], gRec[s].weight, 0.0, 0.0);\n    }} else {{\n        outv = gScale.{swz};\n    }}"
                    ),
                    3 => format!(
                        "    uint prev = 0u;\n    uint s = idx & 15u;\n    gRec[s].count = 0u;\n    GroupMemoryBarrierWithGroupSync();\n    InterlockedAdd(gRec[s].count, {k}u, prev);\n    {b_stmt}\n    outv = float4((float)prev, (float)gRec[s].count, gScale.x, 1.0);"
                    ),
                    4 => format!(
                        "    float4 v = gIn[idx].{swz};\n    [loop] for (uint j = 0u; j < 2u; ++j) {{\n        v = v + gScale * 0.25;\n    }}\n    gTile[idx & 7u][0u] = v.x;\n    {b_stmt}\n    outv = float4(gTile[idx & 7u][0u], v.y, v.z, v.w);"
                    ),
                    _ => format!(
                        "    float4 v = gIn[idx].{swz} * gScale;\n    gRec[idx & 15u].weight = v.x + v.y;\n    {b_stmt}\n    outv = float4(gRec[idx & 15u].weight, v.y, v.z, 1.0);"
                    ),
                }
            } else {
                match mode {
                    0 | 1 => format!(
                        "    float4 v = gIn[idx].{swz} * gScale;\n    outv = v + float4((float){k}u, 0.0, 0.0, 1.0);"
                    ),
                    2 | 3 => format!(
                        "    float4 v = gIn[idx].{swz};\n    if ((idx & {k}u) != 0u) {{\n        outv = v + gScale;\n    }} else {{\n        outv = v.wzyx * gScale;\n    }}"
                    ),
                    _ => format!(
                        "    float4 v = gIn[idx];\n    [loop] for (uint j = 0u; j < 2u; ++j) {{\n        v = v.{swz} + gScale * 0.5;\n    }}\n    outv = v;"
                    ),
                }
            };
            let (entry, src) = wrap_fuzz_stage(target, decls, &body, case_i);
            let label = format!("e495_fuzz_{target}_{case_i}");
            let compiled = compile_hlsl_to_spirv(
                &src,
                &HlslCompileOptions {
                    source_name: &label,
                    entry_point: entry,
                    target,
                    defines: &[],
                    flags: 0,
                },
            )
            .unwrap_or_else(|e| panic!("[{label}] compile failed: {e}"));
            let _ = check_spirv_and_double_opt(&compiled.spirv.words, &label);
            total += 1;
        }
    }

    assert_eq!(total, 2640, "expected exactly 2,640 fuzz cases");
}
