use std::collections::BTreeMap;

use al_shader::dxbc::{parse_dxbc_container, Sm5Opcode, Sm5Operand, Sm5RegType};
use al_shader::hlsl::{compile_hlsl_to_dxbc, HlslCompileOptions};

fn plain_register(operand: &Sm5Operand) -> u32 {
    assert!(!operand.abs && !operand.negate && operand.rel_index.is_none());
    assert_eq!(operand.indices.len(), 1);
    operand.indices[0]
}

fn reduce_matrix_dxbc(intrinsic: &str, rows: [[f32; 3]; 2]) -> [u32; 2] {
    let source = format!(
        "uint main(float3 row0 : TEXCOORD0, float3 row1 : TEXCOORD1) : SV_Target {{
            float2x3 value = float2x3(row0, row1);
            return (uint){intrinsic}(value);
        }}"
    );
    let dxbc = compile_hlsl_to_dxbc(
        &source,
        &HlslCompileOptions {
            source_name: "sm5_any_all.hlsl",
            entry_point: "main",
            target: "ps_5_0",
            defines: &[],
            flags: 0,
        },
    )
    .expect("compile the SM5 matrix reduction");
    let container = parse_dxbc_container(&dxbc).expect("decode generated DXBC");
    let inputs: BTreeMap<_, _> = container
        .input_signature
        .iter()
        .map(|element| {
            assert_eq!(element.mask, 0b0111);
            let row = rows[element.semantic_index as usize].map(f32::to_bits);
            (element.register, [row[0], row[1], row[2], 0])
        })
        .collect();
    assert_eq!(inputs.len(), 2);
    assert_eq!(container.output_signature.len(), 1);
    let output = &container.output_signature[0];
    let program = container.sm5_program.expect("SM5 program in DXBC");

    // Exercise both initial scratch values so a read of an unwritten lane cannot
    // accidentally pass only because that lane starts with a convenient value.
    [0, u32::MAX].map(|scratch| {
        let mut temps = BTreeMap::<u32, [u32; 4]>::new();
        let mut output_x = None;
        for insn in &program.instructions {
            use Sm5Opcode::*;
            assert!(!insn.saturate);
            match insn.opcode {
                DclGlobalFlags | DclTemps | DclInputPs | DclOutput => continue,
                Ret => return output_x.expect("shader wrote a scalar output"),
                _ => {}
            }
            let (dst, args) = insn.operands.split_first().expect("destination operand");
            let dst_reg = plain_register(dst);
            let read = |src: &Sm5Operand, lane: usize| {
                let lane = usize::from(src.swizzle[lane]);
                match src.reg_type {
                    Sm5RegType::Temp => temps
                        .get(&plain_register(src))
                        .map_or(scratch, |reg| reg[lane]),
                    Sm5RegType::Input => inputs[&plain_register(src)][lane],
                    Sm5RegType::Immediate32 => src.imm32[lane],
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
                    (And, [a, b]) => read(a, lane) & read(b, lane),
                    (Or, [a, b]) => read(a, lane) | read(b, lane),
                    other => panic!("unexpected reduction instruction {other:?}"),
                };
            }
            match dst.reg_type {
                Sm5RegType::Temp => {
                    let reg = temps.entry(dst_reg).or_insert([scratch; 4]);
                    for (lane, value) in written.into_iter().enumerate() {
                        if dst.write_mask & (1 << lane) != 0 {
                            reg[lane] = value;
                        }
                    }
                }
                Sm5RegType::Output => {
                    assert_eq!(dst_reg, output.register);
                    assert_ne!(dst.write_mask & 1, 0);
                    output_x = Some(written[0]);
                }
                other => panic!("unexpected destination register {other:?}"),
            }
        }
        panic!("shader ended without ret");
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
