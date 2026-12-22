#![forbid(unsafe_code)]

use std::panic::{catch_unwind, AssertUnwindSafe};

use al_shader::dxbc::{
    build_dxbc_container, build_m8_3d_pixel_dxbc, build_m8_3d_vertex_dxbc,
    build_m8_compute_mad_dxbc, encode_dxbc_rdef_chunk, encode_dxbc_signature_chunk,
    lower_dxbc_to_spirv, parse_dxbc_container,
};
use al_shader::ir::ShaderStage;
use al_shader::spirv::{validate_spirv, SPIRV_MAGIC};
use al_shader::WaveTarget;

// SPIR-V 1.5 opcodes and enums (unified spec).
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_ARRAY: u16 = 28;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;

const CAP_GEOMETRY: u32 = 2;
const CAP_TESSELLATION: u32 = 3;
const CAP_MULTI_VIEWPORT: u32 = 57;

const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
const EXEC_MODEL_GEOMETRY: u32 = 3;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

const EXEC_MODE_INVOCATIONS: u32 = 0;
const EXEC_MODE_SPACING_EQUAL: u32 = 1;
const EXEC_MODE_SPACING_FRACTIONAL_EVEN: u32 = 2;
const EXEC_MODE_SPACING_FRACTIONAL_ODD: u32 = 3;
const EXEC_MODE_VERTEX_ORDER_CW: u32 = 4;
const EXEC_MODE_VERTEX_ORDER_CCW: u32 = 5;
const EXEC_MODE_POINT_MODE: u32 = 10;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_INPUT_POINTS: u32 = 19;
const EXEC_MODE_INPUT_LINES: u32 = 20;
const EXEC_MODE_INPUT_LINES_ADJACENCY: u32 = 21;
const EXEC_MODE_TRIANGLES: u32 = 22;
const EXEC_MODE_INPUT_TRIANGLES_ADJACENCY: u32 = 23;
const EXEC_MODE_QUADS: u32 = 24;
const EXEC_MODE_ISOLINES: u32 = 25;
const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
const EXEC_MODE_OUTPUT_POINTS: u32 = 27;
const EXEC_MODE_OUTPUT_LINE_STRIP: u32 = 28;
const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;

const SC_WORKGROUP: u32 = 4;

const DEC_BUILTIN: u32 = 11;
const BUILTIN_LAYER: u32 = 9;
const BUILTIN_VIEWPORT_INDEX: u32 = 10;
const BUILTIN_TESS_LEVEL_OUTER: u32 = 11;
const BUILTIN_TESS_LEVEL_INNER: u32 = 12;
const BUILTIN_TESS_COORD: u32 = 13;

const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;

// SM5 opcode constants used to assemble test SHEX payloads.
const SM5_OP_CUT: u32 = 0x09;
const SM5_OP_EMIT: u32 = 0x13;
const SM5_OP_EMIT_THEN_CUT: u32 = 0x14;
const SM5_OP_MOV: u32 = 0x36;
const SM5_OP_RET: u32 = 0x3E;
const SM5_OP_DCL_OUTPUT_TOPOLOGY: u32 = 0x5C;
const SM5_OP_DCL_INPUT_PRIMITIVE: u32 = 0x5D;
const SM5_OP_DCL_MAX_OUTPUT_VERTEX_COUNT: u32 = 0x5E;
const SM5_OP_DCL_INPUT: u32 = 0x5F;
const SM5_OP_DCL_INPUT_SIV: u32 = 0x61;
const SM5_OP_DCL_OUTPUT_SIV: u32 = 0x67;
const SM5_OP_DCL_TEMPS: u32 = 0x68;
const SM5_OP_HS_DECLS: u32 = 0x71;
const SM5_OP_HS_CONTROL_POINT_PHASE: u32 = 0x72;
const SM5_OP_HS_FORK_PHASE: u32 = 0x73;
const SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT: u32 = 0x93;
const SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT: u32 = 0x94;
const SM5_OP_DCL_TESS_DOMAIN: u32 = 0x95;
const SM5_OP_DCL_TESS_PARTITIONING: u32 = 0x96;
const SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE: u32 = 0x97;
const SM5_OP_DCL_THREAD_GROUP: u32 = 0x9B;
const SM5_OP_DCL_UAV_RAW: u32 = 0x9D;
const SM5_OP_DCL_UAV_STRUCTURED: u32 = 0x9E;
const SM5_OP_DCL_TGSM_RAW: u32 = 0x9F;
const SM5_OP_DCL_TGSM_STRUCTURED: u32 = 0xA0;
const SM5_OP_LD_RAW: u32 = 0xA5;
const SM5_OP_STORE_RAW: u32 = 0xA6;
const SM5_OP_LD_STRUCTURED: u32 = 0xA7;
const SM5_OP_STORE_STRUCTURED: u32 = 0xA8;
const SM5_OP_ATOMIC_CMP_STORE: u32 = 0xAC;
const SM5_OP_ATOMIC_IADD: u32 = 0xAD;
const SM5_OP_IMM_ATOMIC_IADD: u32 = 0xB4;
const SM5_OP_IMM_ATOMIC_EXCH: u32 = 0xB8;
const SM5_OP_IMM_ATOMIC_CMP_EXCH: u32 = 0xB9;
const SM5_OP_IMM_ATOMIC_IMAX: u32 = 0xBA;
const SM5_OP_IMM_ATOMIC_IMIN: u32 = 0xBB;
const SM5_OP_IMM_ATOMIC_UMAX: u32 = 0xBC;
const SM5_OP_IMM_ATOMIC_UMIN: u32 = 0xBD;
const SM5_OP_SYNC: u32 = 0xBE;
const SM5_OP_DCL_GS_INSTANCE_COUNT: u32 = 0xCE;

// SM5 shader stage version tokens.
const VER_GS_5_0: u32 = 0x0002_0050;
const VER_HS_5_0: u32 = 0x0003_0050;
const VER_DS_5_0: u32 = 0x0004_0050;
const VER_CS_5_0: u32 = 0x0005_0050;

fn shex_op(len: u32, opcode: u32) -> u32 {
    (len << 24) | (opcode & 0x7FF)
}

fn pack_shex(version: u32, body: &[u32]) -> Vec<u8> {
    let total_dwords = 2u32 + body.len() as u32;
    let mut out = Vec::with_capacity(total_dwords as usize * 4);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&total_dwords.to_le_bytes());
    for &w in body {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn spv_instructions(words: &[u32]) -> Vec<(u16, &[u32])> {
    assert!(words.len() >= 5, "SPIR-V shorter than header");
    assert_eq!(words[0], SPIRV_MAGIC, "bad SPIR-V magic");
    let mut out = Vec::new();
    let mut pc = 5usize;
    while pc < words.len() {
        let head = words[pc];
        let wc = (head >> 16) as usize;
        let op = (head & 0xFFFF) as u16;
        assert!(
            wc >= 1 && pc + wc <= words.len(),
            "malformed SPIR-V word count"
        );
        out.push((op, &words[pc + 1..pc + wc]));
        pc += wc;
    }
    out
}

fn has_exec_mode(insts: &[(u16, &[u32])], mode: u32, arg: Option<u32>) -> bool {
    insts.iter().any(|&(op, ops)| {
        if op != OP_EXECUTION_MODE || ops.get(1) != Some(&mode) {
            return false;
        }
        match arg {
            Some(v) => ops.get(2) == Some(&v),
            None => true,
        }
    })
}

fn has_builtin_decoration(insts: &[(u16, &[u32])], builtin: u32) -> bool {
    insts.iter().any(|&(op, ops)| {
        op == OP_DECORATE && ops.get(1) == Some(&DEC_BUILTIN) && ops.get(2) == Some(&builtin)
    })
}

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn range(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }
}

fn build_gs_dxbc(
    input_prim: u32,
    input_verts: u32,
    output_topo: u32,
    max_verts: u32,
    instance_count: Option<u32>,
    with_layer_and_viewport: bool,
    use_emit_then_cut: bool,
) -> Vec<u8> {
    let isgn = encode_dxbc_signature_chunk(&[("SV_POSITION", 0, 1, 3, 0, 0xF)]);
    let osgn = if with_layer_and_viewport {
        encode_dxbc_signature_chunk(&[
            ("SV_POSITION", 0, 1, 3, 0, 0xF),
            ("SV_RenderTargetArrayIndex", 0, 4, 1, 1, 0x1),
            ("SV_ViewportArrayIndex", 0, 5, 1, 2, 0x1),
        ])
    } else {
        encode_dxbc_signature_chunk(&[("SV_POSITION", 0, 1, 3, 0, 0xF)])
    };

    let mut body = vec![
        shex_op(1, SM5_OP_DCL_INPUT_PRIMITIVE) | (input_prim << 11),
        shex_op(1, SM5_OP_DCL_OUTPUT_TOPOLOGY) | (output_topo << 11),
        shex_op(2, SM5_OP_DCL_MAX_OUTPUT_VERTEX_COUNT),
        max_verts,
    ];
    if let Some(cnt) = instance_count {
        body.extend_from_slice(&[shex_op(2, SM5_OP_DCL_GS_INSTANCE_COUNT), cnt]);
    }
    // dcl_input_siv v[input_verts][0].xyzw, position (1)
    body.extend_from_slice(&[
        shex_op(5, SM5_OP_DCL_INPUT_SIV),
        0x0020_10F2,
        input_verts,
        0,
        1,
    ]);
    // dcl_output_siv o0.xyzw, position (1)
    body.extend_from_slice(&[shex_op(4, SM5_OP_DCL_OUTPUT_SIV), 0x0010_20F2, 0, 1]);
    if with_layer_and_viewport {
        // dcl_output_siv o1.x, render_target_array_index (4)
        body.extend_from_slice(&[shex_op(4, SM5_OP_DCL_OUTPUT_SIV), 0x0010_2012, 1, 4]);
        // dcl_output_siv o2.x, viewport_array_index (5)
        body.extend_from_slice(&[shex_op(4, SM5_OP_DCL_OUTPUT_SIV), 0x0010_2012, 2, 5]);
    }
    // mov o0.xyzw, v[0][0].xyzw
    body.extend_from_slice(&[shex_op(6, SM5_OP_MOV), 0x0010_20F2, 0, 0x0020_1E46, 0, 0]);
    if with_layer_and_viewport {
        // mov o1.x, l(1)
        body.extend_from_slice(&[shex_op(5, SM5_OP_MOV), 0x0010_2012, 1, 0x0000_4001, 1]);
        // mov o2.x, l(2)
        body.extend_from_slice(&[shex_op(5, SM5_OP_MOV), 0x0010_2012, 2, 0x0000_4001, 2]);
    }
    if use_emit_then_cut {
        body.push(shex_op(1, SM5_OP_EMIT_THEN_CUT));
    } else {
        body.push(shex_op(1, SM5_OP_EMIT));
        body.push(shex_op(1, SM5_OP_CUT));
    }
    body.push(shex_op(1, SM5_OP_RET));

    let shex = pack_shex(VER_GS_5_0, &body);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn build_hs_dxbc(domain: u32, partitioning: u32, out_prim: u32, cp_count: u32) -> Vec<u8> {
    let isgn = encode_dxbc_signature_chunk(&[("SV_POSITION", 0, 1, 3, 0, 0xF)]);
    let osgn = encode_dxbc_signature_chunk(&[("SV_POSITION", 0, 1, 3, 0, 0xF)]);
    // pcsg: finalTriUeq0EdgeTessFactor=17, Veq0=18, Weq0=19, Inside=20; for quad: 11..16.
    let pcsg = if domain == 3 {
        encode_dxbc_signature_chunk(&[
            ("SV_TessFactor", 0, 11, 3, 0, 0x1),
            ("SV_TessFactor", 1, 12, 3, 1, 0x1),
            ("SV_TessFactor", 2, 13, 3, 2, 0x1),
            ("SV_TessFactor", 3, 14, 3, 3, 0x1),
            ("SV_InsideTessFactor", 0, 15, 3, 4, 0x1),
            ("SV_InsideTessFactor", 1, 16, 3, 5, 0x1),
        ])
    } else {
        encode_dxbc_signature_chunk(&[
            ("SV_TessFactor", 0, 17, 3, 0, 0x1),
            ("SV_TessFactor", 1, 18, 3, 1, 0x1),
            ("SV_TessFactor", 2, 19, 3, 2, 0x1),
            ("SV_InsideTessFactor", 0, 20, 3, 3, 0x1),
        ])
    };

    let mut body = vec![
        shex_op(1, SM5_OP_HS_DECLS),
        shex_op(1, SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT) | (cp_count << 11),
        shex_op(1, SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT) | (cp_count << 11),
        shex_op(1, SM5_OP_DCL_TESS_DOMAIN) | (domain << 11),
        shex_op(1, SM5_OP_DCL_TESS_PARTITIONING) | (partitioning << 11),
        shex_op(1, SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE) | (out_prim << 11),
        // Control point pass-through phase
        shex_op(1, SM5_OP_HS_CONTROL_POINT_PHASE),
        shex_op(5, SM5_OP_DCL_INPUT_SIV),
        0x0021_90F2,
        cp_count,
        0,
        1,
        shex_op(4, SM5_OP_DCL_OUTPUT_SIV),
        0x0010_20F2,
        0,
        1,
        // mov o0.xyzw, vicp[0][0].xyzw
        shex_op(6, SM5_OP_MOV),
        0x0010_20F2,
        0,
        0x0021_9E46,
        0,
        0,
        shex_op(1, SM5_OP_RET),
        // Fork phase for tessellation factors
        shex_op(1, SM5_OP_HS_FORK_PHASE),
    ];

    if domain == 3 {
        for i in 0..4u32 {
            body.extend_from_slice(&[shex_op(4, SM5_OP_DCL_OUTPUT_SIV), 0x0010_2012, i, 11 + i]);
            body.extend_from_slice(&[
                shex_op(5, SM5_OP_MOV),
                0x0010_2012,
                i,
                0x0000_4001,
                4.0f32.to_bits(),
            ]);
        }
        for i in 0..2u32 {
            body.extend_from_slice(&[
                shex_op(4, SM5_OP_DCL_OUTPUT_SIV),
                0x0010_2012,
                4 + i,
                15 + i,
            ]);
            body.extend_from_slice(&[
                shex_op(5, SM5_OP_MOV),
                0x0010_2012,
                4 + i,
                0x0000_4001,
                2.0f32.to_bits(),
            ]);
        }
    } else {
        for i in 0..3u32 {
            body.extend_from_slice(&[shex_op(4, SM5_OP_DCL_OUTPUT_SIV), 0x0010_2012, i, 17 + i]);
            body.extend_from_slice(&[
                shex_op(5, SM5_OP_MOV),
                0x0010_2012,
                i,
                0x0000_4001,
                4.0f32.to_bits(),
            ]);
        }
        body.extend_from_slice(&[shex_op(4, SM5_OP_DCL_OUTPUT_SIV), 0x0010_2012, 3, 20]);
        body.extend_from_slice(&[
            shex_op(5, SM5_OP_MOV),
            0x0010_2012,
            3,
            0x0000_4001,
            2.0f32.to_bits(),
        ]);
    }
    body.push(shex_op(1, SM5_OP_RET));

    let shex = pack_shex(VER_HS_5_0, &body);
    build_dxbc_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"PCSG", &pcsg),
        (b"SHEX", &shex),
    ])
}

fn build_ds_dxbc(domain: u32, partitioning: u32, out_prim: u32, cp_count: u32) -> Vec<u8> {
    let isgn = encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 0, 3, 0xF)]);
    let osgn = encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 0, 3, 0xF)]);
    let body = vec![
        shex_op(1, SM5_OP_DCL_TESS_DOMAIN) | (domain << 11),
        shex_op(1, SM5_OP_DCL_TESS_PARTITIONING) | (partitioning << 11),
        shex_op(1, SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE) | (out_prim << 11),
        shex_op(1, SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT) | (cp_count << 11),
        shex_op(2, SM5_OP_DCL_TEMPS),
        1,
        // dcl_input vicp[cp_count][0].xyzw
        shex_op(4, SM5_OP_DCL_INPUT),
        0x0021_90F2,
        cp_count,
        0,
        // dcl_input vDomain.xyz
        shex_op(2, SM5_OP_DCL_INPUT),
        0x0001_C072,
        // dcl_output_siv o0.xyzw, position
        shex_op(4, SM5_OP_DCL_OUTPUT_SIV),
        0x0010_20F2,
        0,
        1,
        // mov o0.xyz, vDomain.xyz
        shex_op(4, SM5_OP_MOV),
        0x0010_2072,
        0,
        (28u32 << 12) | 0x0000_0246,
        // mov o0.w, vicp[0][0].w
        shex_op(6, SM5_OP_MOV),
        0x0010_2082,
        0,
        0x0021_9FF6,
        0,
        0,
        shex_op(1, SM5_OP_RET),
    ];
    let shex = pack_shex(VER_DS_5_0, &body);
    build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &shex)])
}

fn build_cs_atomics_and_barriers_dxbc() -> Vec<u8> {
    let body = vec![
        // dcl_temps 2
        shex_op(2, SM5_OP_DCL_TEMPS),
        2,
        // dcl_uav_raw u0
        shex_op(3, SM5_OP_DCL_UAV_RAW),
        0x0011_E000,
        0,
        // dcl_uav_structured u1, 16
        shex_op(4, SM5_OP_DCL_UAV_STRUCTURED),
        0x0011_E000,
        1,
        16,
        // dcl_tgsm_raw g0, 64
        shex_op(4, SM5_OP_DCL_TGSM_RAW),
        0x0011_F000,
        0,
        64,
        // dcl_tgsm_structured g1, 4, 16
        shex_op(5, SM5_OP_DCL_TGSM_STRUCTURED),
        0x0011_F000,
        1,
        4,
        16,
        // dcl_thread_group 8, 4, 1
        shex_op(4, SM5_OP_DCL_THREAD_GROUP),
        8,
        4,
        1,
        // ld_raw r0.x, l(0), u0.x
        shex_op(7, SM5_OP_LD_RAW),
        0x0010_0012,
        0,
        0x0000_4001,
        0,
        0x0011_E00A,
        0,
        // store_raw u0.x, l(4), r0.x
        shex_op(7, SM5_OP_STORE_RAW),
        0x0011_E012,
        0,
        0x0000_4001,
        4,
        0x0010_000A,
        0,
        // ld_structured r0.y, l(0), l(4), u1.x
        shex_op(9, SM5_OP_LD_STRUCTURED),
        0x0010_0022,
        0,
        0x0000_4001,
        0,
        0x0000_4001,
        4,
        0x0011_E00A,
        1,
        // store_structured u1.x, l(0), l(8), r0.y
        shex_op(9, SM5_OP_STORE_STRUCTURED),
        0x0011_E012,
        1,
        0x0000_4001,
        0,
        0x0000_4001,
        8,
        0x0010_055A,
        0,
        // imm_atomic_iadd r1.x, u0, l(0), l(1)
        shex_op(9, SM5_OP_IMM_ATOMIC_IADD),
        0x0010_0012,
        1,
        0x0011_E000,
        0,
        0x0000_4001,
        0,
        0x0000_4001,
        1,
        // imm_atomic_imin r1.y, u0, l(4), r1.x
        shex_op(9, SM5_OP_IMM_ATOMIC_IMIN),
        0x0010_0022,
        1,
        0x0011_E000,
        0,
        0x0000_4001,
        4,
        0x0010_000A,
        1,
        // imm_atomic_imax r1.z, u0, l(8), r1.x
        shex_op(9, SM5_OP_IMM_ATOMIC_IMAX),
        0x0010_0042,
        1,
        0x0011_E000,
        0,
        0x0000_4001,
        8,
        0x0010_000A,
        1,
        // imm_atomic_umin r1.w, u0, l(12), r1.x
        shex_op(9, SM5_OP_IMM_ATOMIC_UMIN),
        0x0010_0082,
        1,
        0x0011_E000,
        0,
        0x0000_4001,
        12,
        0x0010_000A,
        1,
        // imm_atomic_umax r0.z, g0, l(0), l(5)
        shex_op(9, SM5_OP_IMM_ATOMIC_UMAX),
        0x0010_0042,
        0,
        0x0011_F000,
        0,
        0x0000_4001,
        0,
        0x0000_4001,
        5,
        // imm_atomic_exch r0.w, g1, l(0, 0, 0, 0), l(9)
        shex_op(12, SM5_OP_IMM_ATOMIC_EXCH),
        0x0010_0082,
        0,
        0x0011_F000,
        1,
        0x0000_4002,
        0,
        0,
        0,
        0,
        0x0000_4001,
        9,
        // imm_atomic_cmp_exch r0.x, u1, l(0, 0, 0, 0), r1.x, l(42)
        shex_op(14, SM5_OP_IMM_ATOMIC_CMP_EXCH),
        0x0010_0012,
        0,
        0x0011_E000,
        1,
        0x0000_4002,
        0,
        0,
        0,
        0,
        0x0010_000A,
        1,
        0x0000_4001,
        42,
        // atomic_iadd u0, l(16), l(1)
        shex_op(7, SM5_OP_ATOMIC_IADD),
        0x0011_E000,
        0,
        0x0000_4001,
        16,
        0x0000_4001,
        1,
        // atomic_cmp_store u0, l(20), l(0), l(7)
        shex_op(9, SM5_OP_ATOMIC_CMP_STORE),
        0x0011_E000,
        0,
        0x0000_4001,
        20,
        0x0000_4001,
        0,
        0x0000_4001,
        7,
        // sync_g (flags = 0x2 -> OpMemoryBarrier)
        shex_op(1, SM5_OP_SYNC) | (0x2 << 11),
        // sync_g_t (flags = 0x3 -> OpControlBarrier Workgroup)
        shex_op(1, SM5_OP_SYNC) | (0x3 << 11),
        // sync_uglobal_t (flags = 0x9 -> OpControlBarrier Device)
        shex_op(1, SM5_OP_SYNC) | (0x9 << 11),
        // ret
        shex_op(1, SM5_OP_RET),
    ];
    let shex = pack_shex(VER_CS_5_0, &body);
    build_dxbc_container(&[(b"SHEX", &shex)])
}

#[test]
fn gs_50_modes_emit_cut_and_layer_viewport_builtins_validate() {
    let prim_cases = [
        (1u32, 1u32, EXEC_MODE_INPUT_POINTS),
        (2u32, 2u32, EXEC_MODE_INPUT_LINES),
        (3u32, 3u32, EXEC_MODE_TRIANGLES),
        (6u32, 4u32, EXEC_MODE_INPUT_LINES_ADJACENCY),
        (7u32, 6u32, EXEC_MODE_INPUT_TRIANGLES_ADJACENCY),
    ];
    let topo_cases = [
        (1u32, EXEC_MODE_OUTPUT_POINTS),
        (3u32, EXEC_MODE_OUTPUT_LINE_STRIP),
        (5u32, EXEC_MODE_OUTPUT_TRIANGLE_STRIP),
    ];

    for (in_prim, in_verts, expected_in_mode) in prim_cases {
        for (out_topo, expected_out_mode) in topo_cases {
            let max_verts = 6;
            let dxbc = build_gs_dxbc(
                in_prim,
                in_verts,
                out_topo,
                max_verts,
                Some(2),
                true,
                in_prim % 2 == 0,
            );
            let container = parse_dxbc_container(&dxbc).expect("parse gs_5_0 DXBC");
            let lowered = lower_dxbc_to_spirv(&container, "entry625_gs", WaveTarget::Wave32, None)
                .expect("lower gs_5_0 to SPIR-V");
            assert_eq!(lowered.stage, ShaderStage::Geometry);
            validate_spirv(&lowered.spirv.words).expect("validate gs_5_0 SPIR-V");

            let insts = spv_instructions(&lowered.spirv.words);
            assert!(insts
                .iter()
                .any(|&(op, ops)| op == OP_CAPABILITY && ops == [CAP_GEOMETRY]));
            assert!(insts
                .iter()
                .any(|&(op, ops)| op == OP_CAPABILITY && ops == [CAP_MULTI_VIEWPORT]));
            assert!(insts.iter().any(
                |&(op, ops)| op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_GEOMETRY)
            ));
            assert!(has_exec_mode(&insts, expected_in_mode, None));
            assert!(has_exec_mode(&insts, expected_out_mode, None));
            assert!(has_exec_mode(
                &insts,
                EXEC_MODE_OUTPUT_VERTICES,
                Some(max_verts)
            ));
            assert!(has_exec_mode(&insts, EXEC_MODE_INVOCATIONS, Some(2)));
            assert!(insts.iter().any(|&(op, _)| op == OP_EMIT_VERTEX));
            assert!(insts.iter().any(|&(op, _)| op == OP_END_PRIMITIVE));
            assert!(has_builtin_decoration(&insts, BUILTIN_LAYER));
            assert!(has_builtin_decoration(&insts, BUILTIN_VIEWPORT_INDEX));
        }
    }
}

#[test]
fn hs_50_and_ds_50_tessellation_modes_and_builtins_validate() {
    let hs_cases = [
        // domain: tri=2, quad=3; partitioning: integer=1, frac_odd=3, frac_even=4; out_prim: point=1, cw=3, ccw=4
        (2u32, 1u32, 3u32, 3u32),
        (3u32, 4u32, 4u32, 4u32),
    ];
    for (domain, part, out_prim, cp_count) in hs_cases {
        let dxbc = build_hs_dxbc(domain, part, out_prim, cp_count);
        let container = parse_dxbc_container(&dxbc).expect("parse hs_5_0 DXBC");
        let lowered = lower_dxbc_to_spirv(&container, "entry625_hs", WaveTarget::Wave32, None)
            .expect("lower hs_5_0 to SPIR-V");
        assert_eq!(lowered.stage, ShaderStage::Hull);
        validate_spirv(&lowered.spirv.words).expect("validate hs_5_0 SPIR-V");

        let insts = spv_instructions(&lowered.spirv.words);
        assert!(insts
            .iter()
            .any(|&(op, ops)| op == OP_CAPABILITY && ops == [CAP_TESSELLATION]));
        assert!(insts.iter().any(|&(op, ops)| op == OP_ENTRY_POINT
            && ops.first() == Some(&EXEC_MODEL_TESSELLATION_CONTROL)));
        assert!(has_exec_mode(
            &insts,
            EXEC_MODE_OUTPUT_VERTICES,
            Some(cp_count)
        ));
        assert!(has_builtin_decoration(&insts, BUILTIN_TESS_LEVEL_OUTER));
        assert!(has_builtin_decoration(&insts, BUILTIN_TESS_LEVEL_INNER));
    }

    let ds_cases = [
        // (domain, expected_dom, part, expected_spacing, out_prim, expected_prim, cp_count)
        (
            1u32,
            EXEC_MODE_ISOLINES,
            1u32,
            EXEC_MODE_SPACING_EQUAL,
            2u32,
            None,
            2u32,
        ),
        (
            2u32,
            EXEC_MODE_TRIANGLES,
            3u32,
            EXEC_MODE_SPACING_FRACTIONAL_ODD,
            3u32,
            Some(EXEC_MODE_VERTEX_ORDER_CW),
            3u32,
        ),
        (
            3u32,
            EXEC_MODE_QUADS,
            4u32,
            EXEC_MODE_SPACING_FRACTIONAL_EVEN,
            4u32,
            Some(EXEC_MODE_VERTEX_ORDER_CCW),
            4u32,
        ),
        (
            2u32,
            EXEC_MODE_TRIANGLES,
            1u32,
            EXEC_MODE_SPACING_EQUAL,
            1u32,
            Some(EXEC_MODE_POINT_MODE),
            3u32,
        ),
    ];
    for (domain, exp_dom, part, exp_spacing, out_prim, exp_prim, cp_count) in ds_cases {
        let dxbc = build_ds_dxbc(domain, part, out_prim, cp_count);
        let container = parse_dxbc_container(&dxbc).expect("parse ds_5_0 DXBC");
        let lowered = lower_dxbc_to_spirv(&container, "entry625_ds", WaveTarget::Wave32, None)
            .expect("lower ds_5_0 to SPIR-V");
        assert_eq!(lowered.stage, ShaderStage::Domain);
        validate_spirv(&lowered.spirv.words).expect("validate ds_5_0 SPIR-V");

        let insts = spv_instructions(&lowered.spirv.words);
        assert!(insts
            .iter()
            .any(|&(op, ops)| op == OP_CAPABILITY && ops == [CAP_TESSELLATION]));
        assert!(insts.iter().any(|&(op, ops)| op == OP_ENTRY_POINT
            && ops.first() == Some(&EXEC_MODEL_TESSELLATION_EVALUATION)));
        assert!(has_exec_mode(&insts, exp_dom, None));
        assert!(has_exec_mode(&insts, exp_spacing, None));
        if let Some(pm) = exp_prim {
            assert!(has_exec_mode(&insts, pm, None));
        }
        assert!(has_builtin_decoration(&insts, BUILTIN_TESS_COORD));
    }
}

#[test]
fn cs_50_groupshared_barriers_atomics_and_raw_structured_buffers_validate() {
    let dxbc = build_cs_atomics_and_barriers_dxbc();
    let container = parse_dxbc_container(&dxbc).expect("parse cs_5_0 DXBC");
    let lowered = lower_dxbc_to_spirv(&container, "entry625_cs", WaveTarget::Wave32, None)
        .expect("lower cs_5_0 to SPIR-V");
    assert_eq!(lowered.stage, ShaderStage::Compute);
    assert_eq!(lowered.workgroup_size, [8, 4, 1]);
    validate_spirv(&lowered.spirv.words).expect("validate cs_5_0 SPIR-V");

    let insts = spv_instructions(&lowered.spirv.words);
    assert!(insts
        .iter()
        .any(|&(op, ops)| op == OP_ENTRY_POINT && ops.first() == Some(&EXEC_MODEL_GL_COMPUTE)));
    assert!(has_exec_mode(&insts, EXEC_MODE_LOCAL_SIZE, Some(8)));

    // Confirm Workgroup (groupshared) variables and array types were emitted.
    let wg_vars = insts
        .iter()
        .filter(|&&(op, ops)| op == OP_VARIABLE && ops.get(2) == Some(&SC_WORKGROUP))
        .count();
    assert!(
        wg_vars >= 2,
        "expected at least 2 groupshared Workgroup variables"
    );
    assert!(insts.iter().any(|&(op, _)| op == OP_TYPE_ARRAY));

    // Confirm all expected atomic opcodes are present.
    for expected_op in [
        OP_ATOMIC_I_ADD,
        OP_ATOMIC_S_MIN,
        OP_ATOMIC_S_MAX,
        OP_ATOMIC_U_MIN,
        OP_ATOMIC_U_MAX,
        OP_ATOMIC_EXCHANGE,
        OP_ATOMIC_COMPARE_EXCHANGE,
    ] {
        assert!(
            insts.iter().any(|&(op, _)| op == expected_op),
            "missing expected atomic opcode {expected_op}"
        );
    }

    // Confirm both OpMemoryBarrier and OpControlBarrier are emitted.
    assert!(insts.iter().any(|&(op, _)| op == OP_MEMORY_BARRIER));
    assert!(
        insts
            .iter()
            .filter(|&&(op, _)| op == OP_CONTROL_BARRIER)
            .count()
            >= 2,
        "expected both workgroup and device control barriers"
    );

    // Confirm SCOPE_DEVICE and SCOPE_WORKGROUP constants match the SPIR-V spec.
    const {
        assert!(SCOPE_DEVICE == 1 && SCOPE_WORKGROUP == 2);
    }
}

#[test]
fn deterministic_adversarial_dxbc_and_spirv_fuzz_2500_cases_no_panics() {
    let gs_seed = build_gs_dxbc(3, 3, 5, 6, Some(2), true, false);
    let hs_seed = build_hs_dxbc(2, 1, 3, 3);
    let ds_seed = build_ds_dxbc(2, 3, 3, 3);
    let cs_seed = build_cs_atomics_and_barriers_dxbc();
    let vs_seed = build_m8_3d_vertex_dxbc();
    let ps_seed = build_m8_3d_pixel_dxbc();
    let mad_seed = build_m8_compute_mad_dxbc();

    let seeds: Vec<&[u8]> = vec![
        &gs_seed, &hs_seed, &ds_seed, &cs_seed, &vs_seed, &ps_seed, &mad_seed,
    ];

    let mut valid_spv_seeds = Vec::new();
    for &seed in &seeds {
        if let Ok(c) = parse_dxbc_container(seed) {
            if let Ok(l) = lower_dxbc_to_spirv(&c, "seed", WaveTarget::Wave32, None) {
                if validate_spirv(&l.spirv.words).is_ok() {
                    valid_spv_seeds.push(l.spirv.words);
                }
            }
        }
    }
    assert!(valid_spv_seeds.len() >= 5, "expected valid SPIR-V seeds");

    let mut rng = Rng::new(0x0625_A15A_DEAD_BEEF);
    let mut parsed_ok = 0usize;
    let mut lowered_ok = 0usize;
    let mut parse_err = 0usize;

    // 1,600 mutated/truncated DXBC container cases across SHEX/SHDR/ISGN/OSGN/RDEF.
    for i in 0..1600usize {
        let mut buf = if i % 8 == 0 {
            let isgn = encode_dxbc_signature_chunk(&[("POS", 0, 0, 3, 0, 0xF)]);
            let osgn = encode_dxbc_signature_chunk(&[("SV_POS", 0, 1, 3, 0, 0xF)]);
            let rdef = encode_dxbc_rdef_chunk(&[], &[], 5, "fuzz625");
            let mut bad_shex = pack_shex(VER_CS_5_0, &[shex_op(1, SM5_OP_RET)]);
            let m = rng.next_u32();
            let pos = rng.range(bad_shex.len());
            bad_shex[pos] ^= m as u8;
            let tag = match i % 3 {
                0 => b"SHEX",
                1 => b"SHDR",
                _ => b"SHEX",
            };
            build_dxbc_container(&[
                (b"ISGN", &isgn),
                (b"OSGN", &osgn),
                (b"RDEF", &rdef),
                (tag, &bad_shex),
            ])
        } else {
            seeds[rng.range(seeds.len())].to_vec()
        };

        let mode = rng.range(6);
        match mode {
            0 => {
                // Truncate at random offset.
                let new_len = rng.range(buf.len().max(1));
                buf.truncate(new_len);
            }
            1 => {
                // Bit-flip 1..=6 bytes.
                let flips = 1 + rng.range(6);
                for _ in 0..flips {
                    if !buf.is_empty() {
                        let idx = rng.range(buf.len());
                        buf[idx] ^= 1u8 << (rng.range(8) as u32);
                    }
                }
            }
            2 => {
                // Overwrite a random dword with an adversarial value (0, u32::MAX, bad length).
                if buf.len() >= 4 {
                    let off = (rng.range(buf.len() / 4)) * 4;
                    let val = match rng.range(5) {
                        0 => 0u32,
                        1 => u32::MAX,
                        2 => 0xFFFF_0000,
                        3 => 0x0000_FFFF,
                        _ => rng.next_u32(),
                    };
                    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            3 => {
                // Append garbage tail.
                let extra = 1 + rng.range(32);
                for _ in 0..extra {
                    buf.push(rng.next_u32() as u8);
                }
            }
            4 => {
                // Corrupt header declared total_size.
                if buf.len() >= 28 {
                    let fake_size = rng.next_u32();
                    buf[24..28].copy_from_slice(&fake_size.to_le_bytes());
                }
            }
            _ => {
                // Corrupt chunk offsets/sizes past the container header.
                if buf.len() >= 36 {
                    let off = 28 + (rng.range((buf.len() - 28).min(64) / 4)) * 4;
                    if off + 4 <= buf.len() {
                        buf[off..off + 4].copy_from_slice(&rng.next_u32().to_le_bytes());
                    }
                }
            }
        }

        let res = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(container) = parse_dxbc_container(&buf) {
                parsed_ok += 1;
                if let Ok(lowered) =
                    lower_dxbc_to_spirv(&container, "fuzz625", WaveTarget::Wave32, None)
                {
                    lowered_ok += 1;
                    let _ = validate_spirv(&lowered.spirv.words);
                }
            } else {
                parse_err += 1;
            }
        }));
        assert!(res.is_ok(), "panic on DXBC fuzz case {i} (mode={mode})");
    }

    assert!(
        parse_err > 100,
        "expected malformed DXBC inputs to return Err"
    );
    let _ = (parsed_ok, lowered_ok);

    // 900 mutated/truncated SPIR-V validator cases built from valid GS/HS/DS/CS/VS/PS binaries.
    let mut spv_err = 0usize;
    for i in 0..900usize {
        let mut words = valid_spv_seeds[rng.range(valid_spv_seeds.len())].clone();
        match rng.range(5) {
            0 => {
                let new_len = rng.range(words.len().max(1));
                words.truncate(new_len);
            }
            1 => {
                if !words.is_empty() {
                    let idx = rng.range(words.len());
                    words[idx] ^= 1u32 << (rng.range(32) as u32);
                }
            }
            2 => {
                // Corrupt header bound or version.
                if words.len() >= 5 {
                    let h = 1 + rng.range(4);
                    words[h] = rng.next_u32();
                }
            }
            3 => {
                // Corrupt an instruction word count.
                if words.len() > 8 {
                    let idx = 5 + rng.range(words.len() - 5);
                    words[idx] = (words[idx] & 0xFFFF) | ((rng.next_u32() & 0xFFFF) << 16);
                }
            }
            _ => {
                words.push(rng.next_u32());
            }
        }
        let res = catch_unwind(AssertUnwindSafe(|| validate_spirv(&words)));
        assert!(res.is_ok(), "panic on SPIR-V fuzz case {i}");
        if res.unwrap().is_err() {
            spv_err += 1;
        }
    }
    assert!(
        spv_err > 100,
        "expected malformed SPIR-V inputs to be rejected"
    );
}
