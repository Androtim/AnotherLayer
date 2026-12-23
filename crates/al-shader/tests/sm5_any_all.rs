use std::collections::BTreeMap;

use al_shader::dxbc::{parse_dxbc_container, Sm5Opcode, Sm5Operand, Sm5Program, Sm5RegType};
use al_shader::hlsl::{compile_hlsl_to_dxbc, HlslCompileOptions};

fn plain_register(operand: &Sm5Operand) -> u32 {
    assert!(!operand.abs && !operand.negate && operand.rel_index.is_none());
    assert_eq!(operand.indices.len(), 1);
    operand.indices[0]
}

struct ReductionShader {
    program: Sm5Program,
    input_slots: BTreeMap<u32, usize>,
    output_register: u32,
    temp_count: usize,
}

fn compile_reduction(source: &str, input_count: usize, input_mask: u8) -> ReductionShader {
    let dxbc = compile_hlsl_to_dxbc(
        source,
        &HlslCompileOptions {
            source_name: "sm5_any_all.hlsl",
            entry_point: "main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .unwrap_or_else(|error| {
        panic!("SM5 to DXBC compilation failed\n{error}\nGenerated HLSL\n{source}")
    });
    let container = parse_dxbc_container(&dxbc).expect("decode generated DXBC");
    let mut input_slots = BTreeMap::new();
    assert_eq!(container.input_signature.len(), input_count);
    for input in &container.input_signature {
        assert!(input.semantic_name.eq_ignore_ascii_case("TEXCOORD"));
        assert_eq!(input.mask, input_mask);
        let slot = input.semantic_index as usize;
        assert!(slot < input_count);
        assert!(!input_slots.values().any(|&old_slot| old_slot == slot));
        assert!(input_slots.insert(input.register, slot).is_none());
    }
    let [output] = container.output_signature.as_slice() else {
        panic!("expected exactly one output signature entry");
    };
    assert!(output.semantic_name.eq_ignore_ascii_case("SV_Target"));
    assert_eq!(output.semantic_index, 0);
    assert_ne!(output.mask & 1, 0);
    let program = container.sm5_program.expect("SM5 program in DXBC");
    assert_eq!((program.sm_major, program.sm_minor), (5, 0));
    let temp_count = program
        .instructions
        .iter()
        .find(|insn| insn.opcode == Sm5Opcode::DclTemps)
        .expect("temporary register declaration")
        .scalar_args[0] as usize;
    ReductionShader {
        program,
        input_slots,
        output_register: output.register,
        temp_count,
    }
}

// Evaluate only the straight-line instructions used by these reduction shaders.
impl ReductionShader {
    fn evaluate(&self, inputs: &[[u32; 4]], cbuffer: &[[u32; 4]], scratch: u32) -> u32 {
        assert_eq!(inputs.len(), self.input_slots.len());
        let mut temps = vec![[scratch; 4]; self.temp_count];
        let mut output_x = None;
        for insn in &self.program.instructions {
            use Sm5Opcode::*;
            assert!(!insn.saturate);
            match insn.opcode {
                DclGlobalFlags | DclTemps | DclInputPs | DclOutput => continue,
                DclConstantBuffer => {
                    let [buffer] = insn.operands.as_slice() else {
                        panic!("expected one constant-buffer declaration operand");
                    };
                    assert_eq!(buffer.reg_type, Sm5RegType::ConstantBuffer);
                    assert_eq!(buffer.indices, [0, cbuffer.len() as u32]);
                    continue;
                }
                Ret => return output_x.expect("shader wrote a scalar output"),
                _ => {}
            }
            let (dst, args) = insn.operands.split_first().expect("destination operand");
            let dst_reg = plain_register(dst);
            let read = |src: &Sm5Operand, lane: usize| {
                let lane = usize::from(src.swizzle[lane]);
                match src.reg_type {
                    Sm5RegType::Temp => temps[plain_register(src) as usize][lane],
                    Sm5RegType::Input => inputs[self.input_slots[&plain_register(src)]][lane],
                    Sm5RegType::ConstantBuffer => {
                        assert!(!src.abs && !src.negate && src.rel_index.is_none());
                        let [0, register] = src.indices.as_slice() else {
                            panic!("expected an SM5.0 read from cbuffer b0");
                        };
                        cbuffer[*register as usize][lane]
                    }
                    Sm5RegType::Immediate32 => {
                        assert!(!src.abs && !src.negate && src.indices.is_empty());
                        src.imm32[lane]
                    }
                    other => panic!("unexpected source register {other:?}"),
                }
            };
            let mut written = [0; 4];
            for (lane, value) in written.iter_mut().enumerate() {
                if dst.write_mask & (1 << lane) == 0 {
                    continue;
                }
                *value = match (insn.opcode, args) {
                    (Mov, [src]) => read(src, lane),
                    (Movc, [condition, yes, no]) => {
                        read(if read(condition, lane) != 0 { yes } else { no }, lane)
                    }
                    (Ne, [a, b]) => {
                        if f32::from_bits(read(a, lane)) != f32::from_bits(read(b, lane)) {
                            u32::MAX
                        } else {
                            0
                        }
                    }
                    (op @ (Ieq | Ine), [a, b]) => {
                        if (read(a, lane) == read(b, lane)) == (op == Ieq) {
                            u32::MAX
                        } else {
                            0
                        }
                    }
                    (And, [a, b]) => read(a, lane) & read(b, lane),
                    (Or, [a, b]) => read(a, lane) | read(b, lane),
                    other => panic!("unexpected reduction instruction {other:?}"),
                };
            }
            match dst.reg_type {
                Sm5RegType::Temp => {
                    let reg = &mut temps[dst_reg as usize];
                    for (lane, value) in written.into_iter().enumerate() {
                        if dst.write_mask & (1 << lane) != 0 {
                            reg[lane] = value;
                        }
                    }
                }
                Sm5RegType::Output => {
                    assert_eq!(dst_reg, self.output_register);
                    assert_ne!(dst.write_mask & 1, 0);
                    output_x = Some(written[0]);
                }
                other => panic!("unexpected destination register {other:?}"),
            }
        }
        panic!("shader ended without ret");
    }
}

fn reduce_matrix_dxbc(intrinsic: &str, rows: [[f32; 3]; 2]) -> [u32; 2] {
    let source = format!(
        "uint main(float3 row0 : TEXCOORD0, float3 row1 : TEXCOORD1) : SV_Target {{
            float2x3 value = float2x3(row0, row1);
            return (uint){intrinsic}(value);
        }}"
    );
    let shader = compile_reduction(&source, 2, 0b0111);
    // Exercise both initial scratch values so a read of an unwritten lane cannot
    // accidentally pass only because that lane starts with a convenient value.
    evaluate_float_rows(&shader, rows)
}

fn evaluate_float_rows(shader: &ReductionShader, rows: [[f32; 3]; 2]) -> [u32; 2] {
    [0, u32::MAX].map(|scratch| {
        let inputs = rows.map(|row| {
            let [x, y, z] = row.map(f32::to_bits);
            [x, y, z, scratch]
        });
        shader.evaluate(&inputs, &[], scratch)
    })
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-any
#[test]
fn sm5_any_all_any_uses_last_matrix_element() {
    let rows = [[0.0, 0.0, 0.0], [0.0, 0.0, -2.0]];
    let expected = u32::from(rows.iter().flatten().any(|&value| value != 0.0));
    assert_eq!(reduce_matrix_dxbc("any", rows), [expected; 2]);
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-all
#[test]
fn sm5_any_all_all_uses_last_matrix_element() {
    let rows = [[1.0, -2.0, 3.0], [-4.0, 5.0, 0.0]];
    let expected = u32::from(rows.iter().flatten().all(|&value| value != 0.0));
    assert_eq!(reduce_matrix_dxbc("all", rows), [expected; 2]);
}

fn check_zero_patterns(element: &str, shape: &str, components: usize) {
    let input_type = if element == "float" {
        "float4"
    } else {
        "nointerpolation int4"
    };
    let input_count = components.div_ceil(4);
    let params = (0..input_count)
        .map(|index| format!("{input_type} input{index} : TEXCOORD{index}"))
        .collect::<Vec<_>>()
        .join(", ");
    let args = (0..components)
        .map(|index| {
            let lane = char::from(b"xyzw"[index % 4]);
            format!("input{}.{lane}", index / 4)
        })
        .collect::<Vec<_>>()
        .join(", ");
    let ty = format!("{element}{shape}");
    for intrinsic in ["any", "all"] {
        let source = format!(
            "uint main({params}) : SV_Target {{
                {ty} value = {ty}({args});
                return (uint){intrinsic}(value);
            }}"
        );
        let shader = compile_reduction(&source, input_count, 0b1111);
        for pattern in 0..(1u32 << components) {
            let nonzero = |index| pattern & (1u32 << index) != 0;
            let expected = match intrinsic {
                "any" => (0..components).any(nonzero),
                "all" => (0..components).all(nonzero),
                _ => unreachable!(),
            };
            for scratch in [0, u32::MAX] {
                let mut inputs = [[scratch; 4]; 4];
                for index in 0..components {
                    let negative = (index % 2 == 0) == (scratch == 0);
                    inputs[index / 4][index % 4] = match (element, nonzero(index), negative) {
                        ("float", false, false) => 0.0f32.to_bits(),
                        ("float", false, true) => (-0.0f32).to_bits(),
                        ("float", true, false) => 1.0f32.to_bits(),
                        ("float", true, true) => (-2.0f32).to_bits(),
                        (_, false, _) => 0,
                        (_, true, false) => 1,
                        (_, true, true) => (-2i32) as u32,
                    };
                }
                assert_eq!(
                    shader.evaluate(&inputs[..input_count], &[], scratch),
                    u32::from(expected),
                    "{intrinsic}({ty}), nonzero mask {pattern:#x}, scratch {scratch:#x}"
                );
            }
        }
    }
}

#[test]
fn sm5_any_all_scalars_and_vectors() {
    for element in ["float", "int", "bool"] {
        check_zero_patterns(element, "", 1);
        for lanes in 2..=4 {
            check_zero_patterns(element, &lanes.to_string(), lanes);
        }
    }
}

#[test]
fn sm5_any_all_float_matrices() {
    for rows in 2..=4 {
        for cols in 2..=4 {
            check_zero_patterns("float", &format!("{rows}x{cols}"), rows * cols);
        }
    }
}

#[test]
fn sm5_any_all_int_and_bool_matrices() {
    for element in ["int", "bool"] {
        check_zero_patterns(element, "2x3", 6);
        check_zero_patterns(element, "3x2", 6);
    }
}

fn check_cbuffer_bool_equality(intrinsic: &str) {
    let source = format!(
        "cbuffer InputFlags : register(b0) {{ row_major bool2x3 flags; }};
         uint main() : SV_Target {{ return (uint)({intrinsic}(flags) == true); }}"
    );
    let shader = compile_reduction(&source, 0, 0);
    // Run the canonical true and false controls as well as a raw HLSL bool word of 1.
    let results = [u32::MAX, 0, 1].map(|last| {
        let earlier = if intrinsic == "any" { 0 } else { last.max(1) };
        [0, u32::MAX].map(|scratch| {
            let rows = [
                [earlier, earlier, earlier, scratch],
                [earlier, earlier, last, scratch],
            ];
            shader.evaluate(&[], &rows, scratch)
        })
    });
    assert_eq!(
        results,
        [[1; 2], [0; 2], [1; 2]],
        "{intrinsic}(flags) == true with canonical, false and raw bool words"
    );

    if intrinsic == "all" {
        // AnotherLayer treats each nonzero raw bool word as true. The raw words
        // 1 and 2 have no common set bit, so each must be normalized before AND.
        let results = [0, u32::MAX].map(|scratch| {
            let rows = [[1, 2, 1, scratch], [1, 1, 1, scratch]];
            shader.evaluate(&[], &rows, scratch)
        });
        assert_eq!(results, [1; 2], "all(flags) with mixed raw nonzero words");
    }
}

#[test]
fn sm5_any_all_any_cbuffer_bool_equality() {
    check_cbuffer_bool_equality("any");
}

#[test]
fn sm5_any_all_all_cbuffer_bool_equality() {
    check_cbuffer_bool_equality("all");
}

fn check_reduction_overload(intrinsic: &str) {
    let float_overload = "uint pick(float value) { return 7u; }";
    let bool_overload = "uint pick(bool value) { return (uint)value; }";
    let (earlier, true_last, false_last) = if intrinsic == "any" {
        (0.0, -2.0, 0.0)
    } else {
        (1.0, -2.0, 0.0)
    };

    let results = [
        (float_overload, bool_overload),
        (bool_overload, float_overload),
    ]
    .map(|(first, second)| {
        let source = format!(
            "{first}
                 {second}
                 uint main(float3 row0 : TEXCOORD0, float3 row1 : TEXCOORD1) : SV_Target {{
                     return pick({intrinsic}(float2x3(row0, row1)));
                 }}"
        );
        let shader = compile_reduction(&source, 2, 0b0111);
        [true_last, false_last]
            .map(|last| evaluate_float_rows(&shader, [[earlier; 3], [earlier, earlier, last]]))
    });
    assert_eq!(
        results,
        [[[1; 2], [0; 2]]; 2],
        "pick({intrinsic}(...)) with float-first and bool-first declarations"
    );
}

#[test]
fn sm5_any_all_any_selects_bool_overload() {
    check_reduction_overload("any");
}

#[test]
fn sm5_any_all_all_selects_bool_overload() {
    check_reduction_overload("all");
}
