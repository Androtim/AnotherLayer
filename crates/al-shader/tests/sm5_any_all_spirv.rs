use std::collections::BTreeSet;

use al_shader::hlsl::{compile_hlsl_to_spirv, HlslCompileOptions};
use al_shader::spirv::validate_spirv;
use al_shader::spv_opt::optimize_spirv;

// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
const OP_TYPE_BOOL: u16 = 20;
const OP_CONSTANT: u16 = 43;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_DECORATE: u16 = 71;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_SELECT: u16 = 169;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;
const STORAGE_CLASS_INPUT: u32 = 1;
const STORAGE_CLASS_OUTPUT: u32 = 3;
const DECORATION_LOCATION: u32 = 30;

fn instructions(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut result = Vec::new();
    let mut offset = 5;
    while offset < words.len() {
        let header = words[offset];
        let end = offset + (header >> 16) as usize;
        assert!(end > offset && end <= words.len());
        result.push((header as u16, &words[offset + 1..end]));
        offset = end;
    }
    result
}

fn assert_reduction(words: &[u32], combine_op: u16, shape: (u32, u32), context: &str) {
    let insts = instructions(words);
    let definition = |opcode, id| {
        insts.iter().find_map(|&(op, operands)| {
            (op == opcode && operands.get(1) == Some(&id)).then_some(operands)
        })
    };
    let Some(&[bool_type]) = insts
        .iter()
        .find_map(|&(op, operands)| (op == OP_TYPE_BOOL).then_some(operands))
    else {
        panic!("{context}: expected a scalar OpTypeBool");
    };
    let mut output_values = insts.iter().filter_map(|&(op, operands)| {
        let (OP_STORE, &[target, value, ..]) = (op, operands) else {
            return None;
        };
        matches!(
            definition(OP_VARIABLE, target),
            Some([_, _, STORAGE_CLASS_OUTPUT, ..])
        )
        .then_some(value)
    });
    let color = output_values
        .next()
        .unwrap_or_else(|| panic!("{context}: missing shader output store"));
    assert!(
        output_values.next().is_none(),
        "{context}: multiple shader output stores"
    );
    let Some([_, _, first_channel, ..]) = definition(OP_COMPOSITE_CONSTRUCT, color) else {
        panic!("{context}: expected a fragment color");
    };
    let Some([_, _, condition, on_true, on_false]) = definition(OP_SELECT, *first_channel) else {
        panic!("{context}: the reduction must select the first output channel");
    };
    let constant_bits = |id| {
        let Some(&[_, _, bits]) = definition(OP_CONSTANT, id) else {
            panic!("{context}: expected a scalar constant");
        };
        bits
    };
    assert_eq!(constant_bits(*on_true), 1.0f32.to_bits(), "{context}");
    assert_eq!(constant_bits(*on_false), 0.0f32.to_bits(), "{context}");

    // Trace only the boolean feeding the output. Inputs extracted for unused
    // output channels do not count towards the reduction.
    let mut pending = vec![*condition];
    let mut visited = BTreeSet::new();
    let mut components = Vec::new();
    while let Some(boolean) = pending.pop() {
        assert!(
            visited.insert(boolean),
            "{context}: repeated reduction node"
        );
        if let Some(&[ty, _, left, right]) = definition(combine_op, boolean) {
            assert_eq!(ty, bool_type, "{context}");
            pending.extend([left, right]);
            continue;
        }
        let Some(&[ty, _, input, zero]) = definition(OP_F_UNORD_NOT_EQUAL, boolean) else {
            panic!("{context}: expected a logical reduction of nonzero comparisons");
        };
        assert_eq!(ty, bool_type, "{context}");
        assert_eq!(constant_bits(zero), 0.0f32.to_bits(), "{context}");
        let Some(&[_, _, row, lane]) = definition(OP_COMPOSITE_EXTRACT, input) else {
            panic!("{context}: expected a component of a shader input");
        };
        let Some(&[_, _, variable]) = definition(OP_LOAD, row) else {
            panic!("{context}: expected to load an input location");
        };
        assert!(matches!(
            definition(OP_VARIABLE, variable),
            Some([_, _, STORAGE_CLASS_INPUT])
        ));
        let location = insts
            .iter()
            .find_map(|&(op, operands)| match (op, operands) {
                (OP_DECORATE, &[target, DECORATION_LOCATION, location]) if target == variable => {
                    Some(location)
                }
                _ => None,
            })
            .expect("shader input location");
        components.push((location, lane));
    }

    components.sort_unstable();
    let (rows, cols) = shape;
    let expected: Vec<_> = (0..rows)
        .flat_map(|location| (0..cols).map(move |lane| (location, lane)))
        .collect();
    assert_eq!(components, expected, "{context}: wrong input components");
}

fn check_reduction(intrinsic: &str, inputs: &str, value: &str, shape: (u32, u32)) {
    let source = format!(
        "float main({inputs}) : SV_Target {{
            return (float){intrinsic}({value});
        }}"
    );
    let options = HlslCompileOptions {
        source_name: "sm5_any_all_spirv.hlsl",
        entry_point: "main",
        target: "ps_5_0",
        defines: &[],
        flags: 0,
    };
    let compiled = compile_hlsl_to_spirv(&source, &options).unwrap_or_else(|error| {
        panic!("SM5 to SPIR-V compilation failed\n{error}\nGenerated HLSL\n{source}")
    });
    let words = compiled.spirv.words;
    let combine_op = if intrinsic == "any" {
        OP_LOGICAL_OR
    } else {
        OP_LOGICAL_AND
    };
    // The SM5 translator already optimizes its output. Check that the module
    // and reduction survive another pass through the public optimizer.
    let optimized = optimize_spirv(words.clone()).expect("optimize translated SPIR-V");
    for (stage, words) in [("translated", words), ("reoptimized", optimized)] {
        let context = format!("{stage} {intrinsic}({value}), shape {shape:?}");
        validate_spirv(&words).unwrap_or_else(|err| panic!("{context}: {err}"));
        assert_reduction(&words, combine_op, shape, &context);
    }
}

#[test]
fn sm5_any_all_spirv_scalar_and_vector() {
    for intrinsic in ["any", "all"] {
        check_reduction(intrinsic, "float x : TEXCOORD0", "x", (1, 1));
        check_reduction(intrinsic, "float3 x : TEXCOORD0", "x", (1, 3));
    }
}

#[test]
fn sm5_any_all_spirv_rectangular_matrices() {
    for intrinsic in ["any", "all"] {
        check_reduction(
            intrinsic,
            "float3 x : TEXCOORD0, float3 y : TEXCOORD1",
            "float2x3(x, y)",
            (2, 3),
        );
        check_reduction(
            intrinsic,
            "float2 x : TEXCOORD0, float2 y : TEXCOORD1, float2 z : TEXCOORD2",
            "float3x2(x, y, z)",
            (3, 2),
        );
    }
}
