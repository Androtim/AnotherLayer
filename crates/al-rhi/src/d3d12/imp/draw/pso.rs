//! Single-target, vertex-buffer-free graphics PSO layout.
use super::*;
use crate::oracle::{CullMode, OraclePipelineDesc, WindingOrder};
use shader::Shaders;

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_shader_bytecode
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_cached_pipeline_state
#[repr(C)]
#[derive(Default, Copy, Clone)]
struct Bytes {
    ptr: *const u8,
    len: usize,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_stream_output_desc
#[repr(C)]
#[derive(Default)]
struct StreamOutput {
    entries: *const c_void,
    count: u32,
    strides: *const u32,
    stride_count: u32,
    rasterized_stream: u32,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_render_target_blend_desc
#[repr(C)]
#[derive(Copy, Clone)]
struct TargetBlend {
    enabled: i32,
    logic_enabled: i32,
    src: u32,
    dst: u32,
    op: u32,
    src_alpha: u32,
    dst_alpha: u32,
    alpha_op: u32,
    logic_op: u32,
    mask: u8,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_blend_desc
#[repr(C)]
struct Blend {
    alpha_to_coverage: i32,
    independent: i32,
    targets: [TargetBlend; 8],
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_rasterizer_desc
#[repr(C)]
#[derive(Default)]
struct Rasterizer {
    fill: u32,
    cull: u32,
    front_ccw: i32,
    depth_bias: i32,
    bias_clamp: f32,
    slope_bias: f32,
    depth_clip: i32,
    multisample: i32,
    aa_line: i32,
    forced_samples: u32,
    conservative: u32,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_depth_stencilop_desc
#[repr(C)]
#[derive(Copy, Clone)]
struct StencilOp {
    fail: u32,
    depth_fail: u32,
    pass: u32,
    compare: u32,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_depth_stencil_desc
#[repr(C)]
struct DepthStencil {
    depth_enable: i32,
    write: u32,
    depth_func: u32,
    stencil_enable: i32,
    read_mask: u8,
    write_mask: u8,
    faces: [StencilOp; 2],
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_input_layout_desc
#[repr(C)]
#[derive(Default)]
struct InputLayout {
    elements: *const c_void,
    count: u32,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_graphics_pipeline_state_desc
#[repr(C)]
pub(super) struct GraphicsDesc {
    root: *mut ComObj,
    vs: Bytes,
    ps: Bytes,
    unused_stages: [Bytes; 3],
    stream: StreamOutput,
    blend: Blend,
    sample_mask: u32,
    rasterizer: Rasterizer,
    depth: DepthStencil,
    input: InputLayout,
    strip_cut: u32,
    topology: u32,
    target_count: u32,
    formats: [u32; 8],
    depth_format: u32,
    sample: DxgiSampleDesc,
    node: u32,
    cached: Bytes,
    flags: u32,
}

// Spec: https://learn.microsoft.com/en-us/cpp/build/x64-software-conventions#x64-type-and-storage-layout
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_graphics_pipeline_state_desc
#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<GraphicsDesc>() == 656);
    assert!(offset_of!(GraphicsDesc, blend) == 120);
    assert!(offset_of!(GraphicsDesc, rasterizer) == 452);
    assert!(offset_of!(GraphicsDesc, depth) == 496);
    assert!(offset_of!(GraphicsDesc, input) == 552);
    assert!(offset_of!(GraphicsDesc, cached) == 632);
};

pub(super) fn describe(
    root: *mut ComObj,
    shaders: &Shaders,
    pipeline: &OraclePipelineDesc,
) -> GraphicsDesc {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_blend
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_blend_op
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_logic_op
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_color_write_enable
    let opaque = TargetBlend {
        enabled: 0,
        logic_enabled: 0,
        src: 2,
        dst: 1,
        op: 1,
        src_alpha: 2,
        dst_alpha: 1,
        alpha_op: 1,
        logic_op: 4,
        mask: 15,
    };
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_fill_mode
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_cull_mode
    let rasterizer = Rasterizer {
        fill: 3,
        cull: match pipeline.cull_mode {
            CullMode::None => 1,
            CullMode::Front => 2,
            CullMode::Back => 3,
        },
        front_ccw: i32::from(pipeline.front_face == WindingOrder::CounterClockwise),
        depth_clip: 1,
        ..Default::default()
    };
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_stencil_op
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_comparison_func
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_depth_write_mask
    let depth = DepthStencil {
        depth_enable: 0,
        write: 0,
        depth_func: 2,
        stencil_enable: 0,
        read_mask: 255,
        write_mask: 255,
        faces: [StencilOp {
            fail: 1,
            depth_fail: 1,
            pass: 1,
            compare: 8,
        }; 2],
    };
    let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
    formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let bytes = |data: &[u8]| Bytes {
        ptr: data.as_ptr(),
        len: data.len(),
    };
    GraphicsDesc {
        root,
        vs: bytes(&shaders.vs),
        ps: bytes(&shaders.ps),
        unused_stages: [Bytes::default(); 3],
        stream: StreamOutput::default(),
        blend: Blend {
            alpha_to_coverage: 0,
            independent: 0,
            targets: [opaque; 8],
        },
        sample_mask: u32::MAX,
        rasterizer,
        depth,
        input: InputLayout::default(),
        strip_cut: 0,
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_primitive_topology_type
        topology: 3,
        target_count: 1,
        formats,
        depth_format: DXGI_FORMAT_UNKNOWN,
        sample: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        node: 0,
        cached: Bytes::default(),
        flags: 0,
    }
}

#[test]
fn gradient_uses_hardware_culling() {
    use crate::oracle::{build_oracle_gradient_triangle, CommandOp};
    let scene = build_oracle_gradient_triangle();
    let CommandOp::SetPipeline { pipeline } = &scene.ops[1] else {
        panic!("missing pipeline")
    };
    let shaders = Shaders {
        root: vec![],
        vs: vec![],
        ps: vec![],
    };
    let desc = describe(ptr::null_mut(), &shaders, pipeline);
    assert_eq!(desc.rasterizer.cull, 3);
    assert_eq!(desc.rasterizer.front_ccw, 1);
    assert_eq!(desc.blend.targets[0].mask, 15);
}
