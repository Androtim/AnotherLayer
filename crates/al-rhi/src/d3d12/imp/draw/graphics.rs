use super::*;
use crate::oracle::{CommandOp, OraclePipelineDesc, ViewportRect};

// Spec: https://microsoft.github.io/DirectX-Specs/d3d/SerializedRootSignatures.html
// Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L874-L879
const ROOT: Guid = guid(
    0xc54a_6b66,
    0x72df,
    0x4ee8,
    [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
);
// Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3526-L3531
const PSO: Guid = guid(
    0x765a_30f3,
    0xf624,
    0x4c6f,
    [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
);

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_viewport
#[repr(C)]
struct Viewport {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    min: f32,
    max: f32,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/windef/ns-windef-rect
#[repr(C)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/direct3d12/using-constants-directly-in-the-root-signature
type Vertices = [[f32; 4]; 12];

fn position(view: ViewportRect, [x, y]: [f32; 2]) -> [f32; 4] {
    // Invert the viewport transform for the oracle's Y-down pixel coordinates.
    // Spec: https://learn.microsoft.com/en-us/windows/win32/direct3d11/d3d10-graphics-programming-guide-rasterizer-stage-getting-started
    [
        2.0 * (x - view.x as f32) / view.width as f32 - 1.0,
        1.0 - 2.0 * (y - view.y as f32) / view.height as f32,
        0.5,
        1.0,
    ]
}

fn gradient(ops: &[CommandOp], view: ViewportRect) -> Result<Vertices, AlError> {
    let mut data = [[0.0; 4]; 12];
    if ops.len() != 2 {
        return Err(failure("Expected front and back triangles"));
    }
    for (triangle, op) in data.chunks_exact_mut(6).zip(ops) {
        let CommandOp::DrawIndexedTriangle { vertices, indices } = op else {
            return Err(failure("Expected indexed triangle"));
        };
        for (pair, &index) in triangle.chunks_exact_mut(2).zip(indices) {
            let vertex = vertices
                .get(usize::from(index))
                .ok_or_else(|| failure("Invalid triangle index"))?;
            pair[0] = position(view, vertex.position_px);
            pair[1] = vertex.color_rgba8.map(|value| f32::from(value) / 255.0);
        }
    }
    Ok(data)
}

fn quad(ops: &[CommandOp], view: ViewportRect) -> Result<Vertices, AlError> {
    use crate::oracle::ResourceState;
    let [CommandOp::Barrier {
        resource_id,
        before: ResourceState::CopyDest,
        after: ResourceState::ShaderResource,
    }, CommandOp::DrawTexturedQuad {
        rect,
        texture,
        uv_min,
        uv_max,
        tint,
    }] = ops
    else {
        return Err(failure("Expected texture transition and quad"));
    };
    if *texture != texture::HANDLE || *resource_id != texture.0 || *tint != [1.0; 4] {
        return Err(failure("Unsupported oracle texture binding or tint"));
    }
    let mut data = [[0.; 4]; 12];
    let corners = [
        (false, false),
        (false, true),
        (true, false),
        (true, false),
        (false, true),
        (true, true),
    ];
    for (pair, (right, bottom)) in data.chunks_exact_mut(2).zip(corners) {
        let x = rect.x + if right { rect.width } else { 0 };
        let y = rect.y + if bottom { rect.height } else { 0 };
        pair[0] = position(view, [x as f32, y as f32]);
        pair[1] = [
            if right { uv_max[0] } else { uv_min[0] },
            if bottom { uv_max[1] } else { uv_min[1] },
            0.,
            0.,
        ];
    }
    Ok(data)
}

fn bind_pipeline(
    objects: &mut Objects,
    device: *mut ComObj,
    list: *mut ComObj,
    pipeline: &OraclePipelineDesc,
    shaders: &shader::Shaders,
) -> Result<(), AlError> {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-createrootsignature
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L4049-L4108
    let root = objects.create("CreateRootSignature", |out| {
        // SAFETY: Live device and standalone serialized signature, matching IID and output.
        unsafe {
            let create: unsafe extern "system" fn(
                *mut ComObj,
                u32,
                *const c_void,
                usize,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult = vtbl_slot(device, 16);
            create(
                device,
                0,
                shaders.root.as_ptr().cast(),
                shaders.root.len(),
                &ROOT,
                out,
            )
        }
    })?;
    let desc = pso::describe(root, shaders, pipeline);
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-creategraphicspipelinestate
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L4049-L4072
    let state = objects.create("CreateGraphicsPipelineState", |out| {
        // SAFETY: All pointers in desc refer to the live root and shader bytes
        // or are null for unused fields. Creation consumes the description synchronously.
        unsafe {
            let create: unsafe extern "system" fn(
                *mut ComObj,
                *const pso::GraphicsDesc,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult = vtbl_slot(device, 10);
            create(device, &desc, &PSO, out)
        }
    })?;
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-setgraphicsrootsignature
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-setpipelinestate
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3573-L3693
    // SAFETY: Both objects belong to this list's device and are retained through completion.
    unsafe {
        let set_state: unsafe extern "system" fn(*mut ComObj, *mut ComObj) = vtbl_slot(list, 25);
        let set_root: unsafe extern "system" fn(*mut ComObj, *mut ComObj) = vtbl_slot(list, 30);
        set_state(list, state);
        set_root(list, root);
    }
    Ok(())
}

pub(super) fn record(
    objects: &mut Objects,
    device: *mut ComObj,
    list: *mut ComObj,
    rtv: D3d12CpuDescriptorHandle,
    pipeline: &OraclePipelineDesc,
    ops: &[CommandOp],
) -> Result<(), AlError> {
    let view = pipeline.viewport;
    let clip = pipeline
        .scissor
        .ok_or_else(|| failure("Missing oracle scissor"))?;
    let viewport = Viewport {
        x: view.x as f32,
        y: view.y as f32,
        width: view.width as f32,
        height: view.height as f32,
        min: 0.0,
        max: 1.0,
    };
    let scissor = Rect {
        left: clip.x as i32,
        top: clip.y as i32,
        right: (clip.x + clip.width) as i32,
        bottom: (clip.y + clip.height) as i32,
    };
    let textured = matches!(ops.first(), Some(CommandOp::Barrier { .. }));
    let (vertices, shaders) = if textured {
        (
            quad(ops, view)?,
            shader::Shaders::build(texture::LAYOUT, texture::PIXEL)?,
        )
    } else {
        (
            gradient(ops, view)?,
            shader::Shaders::build("", shader::GRADIENT)?,
        )
    };
    bind_pipeline(objects, device, list, pipeline, &shaders)?;
    if textured {
        texture::bind(objects, device, list)?;
    }
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-rssetviewports
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-rssetscissorrects
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-omsetrendertargets
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3573-L3787
    // SAFETY: Each count is one with matching local storage. The retained target
    // is in RENDER_TARGET and its descriptor is copied during command recording.
    unsafe {
        let viewports: unsafe extern "system" fn(*mut ComObj, u32, *const Viewport) =
            vtbl_slot(list, 21);
        let scissors: unsafe extern "system" fn(*mut ComObj, u32, *const Rect) =
            vtbl_slot(list, 22);
        let targets: unsafe extern "system" fn(
            *mut ComObj,
            u32,
            *const D3d12CpuDescriptorHandle,
            i32,
            *const D3d12CpuDescriptorHandle,
        ) = vtbl_slot(list, 46);
        viewports(list, 1, &viewport);
        scissors(list, 1, &scissor);
        targets(list, 1, &rtv, 0, ptr::null());
    }
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-setgraphicsroot32bitconstants
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-iasetprimitivetopology
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3dcommon/ne-d3dcommon-d3d_primitive_topology
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-drawinstanced
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3573-L3732
    // SAFETY: Slot 0 takes exactly 48 contiguous DWORDs, copied immediately.
    // TRIANGLELIST consumes six SV_VertexIDs with one instance and no vertex buffers.
    unsafe {
        let constants: unsafe extern "system" fn(*mut ComObj, u32, u32, *const c_void, u32) =
            vtbl_slot(list, 36);
        let topology: unsafe extern "system" fn(*mut ComObj, u32) = vtbl_slot(list, 20);
        let draw: unsafe extern "system" fn(*mut ComObj, u32, u32, u32, u32) = vtbl_slot(list, 12);
        constants(list, 0, 48, vertices.as_ptr().cast(), 0);
        topology(list, 4);
        draw(list, 6, 1, 0, 0);
    }
    Ok(())
}

#[test]
fn gradient_passes_both_windings_to_rasterizer() {
    let scene = crate::oracle::build_oracle_gradient_triangle();
    let CommandOp::SetPipeline { pipeline } = &scene.ops[1] else {
        panic!("missing pipeline")
    };
    let data = gradient(&scene.ops[2..], pipeline.viewport).unwrap();
    assert_eq!(data[0], [0., 0.8125, 0.5, 1.]);
    assert_eq!(data[6], [-0.625, 0.625, 0.5, 1.]);
    assert_eq!(data[7], [1.; 4]);
}

#[test]
fn quad_checks_binding_and_covers_uv_range() {
    use crate::oracle::{build_oracle_textured_quad, OracleTextureHandle};
    let scene = build_oracle_textured_quad(texture::HANDLE);
    let CommandOp::SetPipeline { pipeline } = &scene.ops[1] else {
        panic!("missing pipeline")
    };
    let data = quad(&scene.ops[2..], pipeline.viewport).unwrap();
    assert_eq!(data[0], [-0.75, 0.75, 0.5, 1.]);
    assert_eq!(data[11], [1., 1., 0., 0.]);
    let invalid = build_oracle_textured_quad(OracleTextureHandle(2));
    assert!(quad(&invalid.ops[2..], pipeline.viewport).is_err());
}
